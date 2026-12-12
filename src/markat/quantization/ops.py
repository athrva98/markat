# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Quantized Linear & Conv2d inference modules supporting packed buffers and ONNX QDQ lowering."""

from __future__ import annotations

from contextlib import contextmanager
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from markat.calibration.profiler import ActivationCalibrator, LayerActivationStats
from markat.config import QuantScheme
from markat.quantization.gptq import (
    GPTQ_BLOCK_SIZE,
    GPTQ_DAMP_PERCENT,
    gptq_fp8_codes,
    gptq_groupwise_codes,
    gptq_per_row_codes,
)


# Internal dequantization/quantization block size. Chunked paths keep at most a
# few of these alive at once so evaluating a multi-gigabyte weight does not
# materialize two full float copies. A small block also bounds overlap with the
# retained selected-quantized module and the half-precision candidate.
_DEQUANT_CHUNK_BYTES = 2 * 1024 * 1024


def _quant_budget() -> int:
    """Construction blocks are smaller because quantization keeps several temporaries alive."""
    return max(_DEQUANT_CHUNK_BYTES // 2, 1)


def _chunk_rows(
    out_features: int, row_elems: int, element_size: int = 4, budget: int | None = None
) -> int:
    """Number of output rows whose dequantized block stays within the budget."""
    if out_features <= 0:
        return 1
    limit = _DEQUANT_CHUNK_BYTES if budget is None else budget
    row_bytes = max(int(row_elems) * int(element_size), 1)
    return max(1, min(int(out_features), int(limit) // row_bytes))


def _per_out_channel_absmax(weight: torch.Tensor) -> torch.Tensor:
    """Per-output-channel ``max |w|`` computed one row block at a time."""
    out_features = weight.shape[0]
    row_elems = weight.numel() // out_features if out_features else 0
    rows = _chunk_rows(out_features, row_elems, budget=_quant_budget())
    maxima: list[torch.Tensor] = []
    for start in range(0, out_features, rows):
        end = min(start + rows, out_features)
        block = weight[start:end].detach().float()
        maxima.append(block.abs().amax(dim=tuple(range(1, block.dim()))))
    if not maxima:
        return torch.empty(0, device=weight.device, dtype=torch.float32)
    return torch.cat(maxima)


def _max_adjacent_pair_abs_sum(matrix: torch.Tensor) -> torch.Tensor:
    """Per-row ``max_k |w[2k] + w[2k+1]|`` over complete adjacent pairs of a 2-D tensor.

    Combined with ``max_k |w[k]|``, this equals the per-row maximum of
    ``|w[2k]| + |w[2k+1]|`` over same-sign adjacent pairs: opposite-sign pairs
    satisfy ``|w[2k] + w[2k+1]| <= max(|w[2k]|, |w[2k+1]|)``, and a trailing odd
    element paired with zero padding has ``|w[K-1] + 0| = |w[K-1]|``.
    """
    even_cols = (matrix.shape[1] // 2) * 2
    if even_cols == 0:
        return torch.zeros(matrix.shape[0], device=matrix.device, dtype=matrix.dtype)
    return (matrix[:, 0:even_cols:2] + matrix[:, 1:even_cols:2]).abs().amax(dim=1)


def _per_out_channel_qdq_weight_amax(weight: torch.Tensor) -> torch.Tensor:
    """Per-output-channel effective ``amax`` keeping x86 AVX2 ``vpmaddubsw`` saturation-free.

    On x86-64 hosts, ONNX Runtime's ``QDQS8ToU8Transformer`` rewrites signed
    ``INT8 (zp=0)`` activation Q/DQ pairs into ``UINT8 (zp=128)`` so fused
    ``QLinearConv``/``QGemm``/``QLinearMatMul`` nodes execute as ``U8S8``
    (and asymmetric ``UINT8`` dialects start in ``U8S8`` directly). On CPUs
    without AVX-VNNI / AVX512-VNNI (such as AMD Zen 3), MLAS dispatches
    ``U8S8`` kernels to ``vpmaddubsw``, which accumulates adjacent byte pairs
    ``u[2k]*s[2k] + u[2k+1]*s[2k+1]`` into signed ``int16`` with saturation at
    ``[-32768, 32767]`` before widening to ``int32``.

    Because ``u in [0, 255]`` is non-negative, opposite-sign weight pairs stay
    within ``[-32385, 32385]``, while same-sign pairs peak at
    ``255 * (|s[2k]| + |s[2k+1]|)``. Enforcing ``(|w[2k]| + |w[2k+1]|) / scale <= 127``
    keeps every rounded same-sign pair sum ``<= 128`` (``255 * 128 = 32640 <= 32767``),
    making AVX2 ``vpmaddubsw`` accumulation bit-identical to 32-bit VNNI /
    TensorCore accumulation. For 4-D ``Conv2d`` weights, adjacent pairs are
    bounded across NCHW ``im2col``, NHWC ``im2col``, and per-tap
    ``MlasConvSymPackW`` channel orderings, one output-channel block at a time.
    """
    out_features = weight.shape[0]
    if out_features == 0:
        return torch.empty(0, device=weight.device, dtype=torch.float32)
    row_elems = weight.numel() // out_features
    if row_elems == 0:
        return torch.zeros(out_features, device=weight.device, dtype=torch.float32)
    rows = _chunk_rows(out_features, row_elems, budget=_quant_budget())
    maxima: list[torch.Tensor] = []
    for start in range(0, out_features, rows):
        end = min(start + rows, out_features)
        block = weight[start:end].detach().float()
        batch = end - start
        flat = block.reshape(batch, row_elems)
        bound = torch.maximum(flat.abs().amax(dim=1), _max_adjacent_pair_abs_sum(flat))
        if block.dim() == 4:
            nhwc = block.permute(0, 2, 3, 1).contiguous()
            bound = torch.maximum(
                bound, _max_adjacent_pair_abs_sum(nhwc.reshape(batch, row_elems))
            )
            per_tap = _max_adjacent_pair_abs_sum(nhwc.reshape(-1, block.shape[1]))
            bound = torch.maximum(bound, per_tap.reshape(batch, -1).amax(dim=1))
        maxima.append(bound)
    return torch.cat(maxima)


def _quantize_per_out_channel(
    weight: torch.Tensor, scales: torch.Tensor, qmin: int, qmax: int
) -> torch.Tensor:
    """Quantize ``weight`` per output channel, one row block at a time, into int8."""
    out_features = weight.shape[0]
    row_elems = weight.numel() // out_features if out_features else 0
    rows = _chunk_rows(out_features, row_elems, budget=_quant_budget())
    quantized = torch.empty(weight.shape, dtype=torch.int8, device=weight.device)
    for start in range(0, out_features, rows):
        end = min(start + rows, out_features)
        block = weight[start:end].detach().float()
        scale = scales[start:end].reshape((-1,) + (1,) * (block.dim() - 1))
        # ``block / scale`` is a fresh tensor; round/clamp in place to avoid two
        # additional full-block temporaries.
        scaled = block / scale
        scaled.round_()
        scaled.clamp_(qmin, qmax)
        quantized[start:end] = scaled.to(torch.int8)
    return quantized


def _global_absmax(weight: torch.Tensor) -> float:
    """Scalar ``max |w|`` computed one row block at a time."""
    out_features = weight.shape[0]
    row_elems = weight.numel() // out_features if out_features else 0
    rows = _chunk_rows(out_features, row_elems, budget=_quant_budget())
    peak = 0.0
    for start in range(0, out_features, rows):
        end = min(start + rows, out_features)
        block = weight[start:end].detach().float()
        peak = max(peak, float(block.abs().max().item()))
    return peak


def _quantize_to_fp8(weight: torch.Tensor, scale: float) -> torch.Tensor:
    """Quantize ``weight`` to E4M3 one row block at a time."""
    out_features = weight.shape[0]
    row_elems = weight.numel() // out_features if out_features else 0
    rows = _chunk_rows(out_features, row_elems, budget=_quant_budget())
    quantized = torch.empty(weight.shape, dtype=torch.float8_e4m3fn, device=weight.device)
    for start in range(0, out_features, rows):
        end = min(start + rows, out_features)
        block = weight[start:end].detach().float()
        scaled = block / scale
        scaled.clamp_(-448.0, 448.0)
        quantized[start:end] = scaled.to(torch.float8_e4m3fn)
    return quantized


def _chunked_linear(
    x: torch.Tensor,
    out_features: int,
    dequant_rows,
    bias: torch.Tensor | None,
    post=None,
) -> torch.Tensor:
    """Apply a Linear one output-row block at a time and concatenate on the last axis."""
    if out_features == 0:
        # ``F.linear`` accepts a zero-row weight and returns an empty trailing
        # axis; slicing keeps the (possibly symbolic) leading dims exactly.
        return x[..., :0]
    rows = _chunk_rows(out_features, x.shape[-1], 4)
    outputs: list[torch.Tensor] = []
    for start in range(0, out_features, rows):
        end = min(start + rows, out_features)
        block_bias = None if bias is None else bias[start:end]
        block = F.linear(x, dequant_rows(start, end), block_bias)
        outputs.append(block if post is None else post(block))
    if len(outputs) == 1:
        return outputs[0]
    return torch.cat(outputs, dim=-1)


def _conv2d_spatial_extent(
    size: int, kernel: int, stride: int, padding: int | str, dilation: int
) -> int | None:
    """One spatial output extent of the 2-D window scan ``F.conv2d`` performs.

    Shared by the FLOP estimate and the degenerate zero-output-channel branch so
    the two cannot drift; ``"same"`` padding keeps the input extent rounded up
    to the stride, ``"valid"`` pads nothing. Any other string is rejected with
    ``None``: a misspelled mode must price as unknown rather than silently as
    unpadded.
    """
    if isinstance(padding, str):
        if padding == "same":
            return -(-size // stride)
        if padding == "valid":
            return (size - dilation * (kernel - 1) - 1) // stride + 1
        return None
    return (size + 2 * padding - dilation * (kernel - 1) - 1) // stride + 1


def _chunked_conv2d(
    x: torch.Tensor,
    out_channels: int,
    dequant_channels,
    bias: torch.Tensor | None,
    stride,
    padding,
    dilation,
    groups: int,
    kernel_size: tuple[int, int],
    post=None,
) -> torch.Tensor:
    """Apply a Conv2d one output-channel block at a time, concatenating on dim 1.

    Grouped convolutions run one output-channel block *within* each group so a
    whole group's weights never dequantize at once: the per-step budget must
    hold for a 512-group conv just as it does for a plain one.
    """
    if out_channels == 0:
        # Degenerate zero-channel layer. ``F.conv2d`` rejects a weight with no
        # output channels, so the empty result is derived here instead of
        # delegating: batch and the real spatial extents are kept, and the
        # channel axis is empty. This is the shape callers shape against; it is
        # not what ``F.conv2d`` would return, because ``F.conv2d`` raises.
        strides = stride if isinstance(stride, tuple) else (stride, stride)
        paddings = padding if isinstance(padding, tuple) else (padding, padding)
        dilations = dilation if isinstance(dilation, tuple) else (dilation, dilation)
        height = _conv2d_spatial_extent(
            x.shape[2], kernel_size[0], strides[0], paddings[0], dilations[0]
        )
        width = _conv2d_spatial_extent(
            x.shape[3], kernel_size[1], strides[1], paddings[1], dilations[1]
        )
        if height is None or width is None:
            # An unrecognised padding spelling has no derivable extent; inventing
            # one would hand callers a silently wrong shape.
            raise ValueError(
                f"Unsupported conv2d padding {padding!r}: expected an int, "
                f"'same', or 'valid'."
            )
        return torch.empty(
            (x.shape[0], 0, height, width), dtype=x.dtype, device=x.device
        )
    kernel_elems = kernel_size[0] * kernel_size[1]
    in_per_group = x.shape[1] // groups
    outputs: list[torch.Tensor] = []
    if groups > 1:
        out_per_group = out_channels // groups
        rows = _chunk_rows(out_per_group, in_per_group * kernel_elems, 4)
        for group in range(groups):
            group_start = group * out_per_group
            for start in range(group_start, group_start + out_per_group, rows):
                end = min(start + rows, group_start + out_per_group)
                block_bias = None if bias is None else bias[start:end]
                block = F.conv2d(
                    x[:, group * in_per_group : (group + 1) * in_per_group],
                    dequant_channels(start, end),
                    block_bias,
                    stride,
                    padding,
                    dilation,
                    groups=1,
                )
                outputs.append(block if post is None else post(block))
    else:
        rows = _chunk_rows(out_channels, in_per_group * kernel_elems, 4)
        for start in range(0, out_channels, rows):
            end = min(start + rows, out_channels)
            block_bias = None if bias is None else bias[start:end]
            block = F.conv2d(
                x,
                dequant_channels(start, end),
                block_bias,
                stride,
                padding,
                dilation,
                groups=groups,
            )
            outputs.append(block if post is None else post(block))
    if len(outputs) == 1:
        return outputs[0]
    return torch.cat(outputs, dim=1)


def _evaluate_quantized(module: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Run a quantized module through its memory-bounded path when available."""
    chunked = getattr(module, "forward_chunked", None)
    if callable(chunked) and type(module).__module__ == __name__:
        return chunked(x)
    return module(x)


@contextmanager
def chunked_quantized_forwards(root: nn.Module):
    """Temporarily route quantized leaves through ``forward_chunked``.

    The module ``forward`` methods (and therefore ONNX export graphs) are never
    modified; this only affects internal evaluation inside the ``with`` block.
    """
    patched: list[nn.Module] = []
    for submodule in root.modules():
        chunked = getattr(submodule, "forward_chunked", None)
        if (
            callable(chunked)
            and type(submodule).__module__ == __name__
            and "forward" not in submodule.__dict__
        ):
            submodule.__dict__["forward"] = chunked
            patched.append(submodule)
    try:
        yield root
    finally:
        for submodule in patched:
            del submodule.__dict__["forward"]


def _emulate_bf16_on_cpu(x: torch.Tensor, dtype: torch.dtype) -> bool:
    """Whether a BF16 layer must be evaluated through FP32 accumulation.

    PyTorch's native CPU BF16 GEMM/Conv dispatch executes instructions that some
    x86 hosts lack (``STATUS_ILLEGAL_INSTRUCTION``, ``0xc000001d``, observed on a
    Windows CI runner with ``torch==2.13.0+cpu``). Eager CPU evaluation of these
    half-precision layers therefore never hands a ``bfloat16`` tensor to ATen's
    GEMM/Conv when the caller supplies FP32 activations: inputs, weights and the
    output are rounded to BF16 with the same rounding points the native kernel
    uses, and the contraction runs in FP32, which is also what the BF16 kernels
    accumulate in (on hosts with a native BF16 reduction the FP32 reduction order
    can differ in the last bits before the output rounding — at most one BF16
    ulp). Tracing, scripting and export (fake tensors, ``torch.jit``,
    ``torch.compile``) keep the native BF16 graph so the exported ONNX still
    contains a BF16 ``Gemm``.
    """
    if dtype is not torch.bfloat16 or x.device.type != "cpu":
        return False
    if torch.jit.is_scripting():
        # TorchScript cannot represent the eager-only type test, and a scripted
        # model is not executed here anyway: keep the native BF16 graph.
        return False
    if torch.compiler.is_compiling() or torch.jit.is_tracing():
        return False
    return isinstance(x, torch.Tensor)


def _bf16_round(tensor: torch.Tensor) -> torch.Tensor:
    """Round to BF16 and return the exactly representable FP32 value."""
    return tensor.to(torch.bfloat16).to(torch.float32)


class HalfPrecisionLinear(nn.Module):
    """FP16 or BF16 Linear projection that preserves caller activation dtype at boundaries."""

    _markat_is_leaf = True

    def __init__(self, linear: nn.Linear, scheme: QuantScheme = QuantScheme.BF16) -> None:
        super().__init__()
        assert scheme in (QuantScheme.BF16, QuantScheme.FP16)
        self.scheme = scheme
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        target_dtype = torch.bfloat16 if scheme == QuantScheme.BF16 else torch.float16

        self.register_buffer("qweight", linear.weight.detach().to(dtype=target_dtype).contiguous())
        if linear.bias is not None:
            self.register_buffer("bias", linear.bias.detach().to(dtype=target_dtype).contiguous())
        else:
            self.bias = None

    def effective_parameter_bytes(self) -> int:
        b = self.qweight.numel() * 2
        if self.bias is not None:
            b += self.bias.numel() * 2
        return b

    def estimate_flops(self, in_shapes: list[tuple[int, ...]]) -> float:
        tokens = math.prod(in_shapes[0][:-1]) if in_shapes else 1
        return 2.0 * tokens * self.in_features * self.out_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        if _emulate_bf16_on_cpu(x, self.qweight.dtype):
            bias = None if self.bias is None else _bf16_round(self.bias)
            out = F.linear(_bf16_round(x), _bf16_round(self.qweight), bias)
            return _bf16_round(out).to(dtype=orig_dtype)
        return self._native_forward(x)

    def _native_forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_half = x.to(dtype=self.qweight.dtype)
        out = F.linear(x_half, self.qweight, self.bias)
        return out.to(dtype=orig_dtype)

    def forward_chunked(self, x: torch.Tensor) -> torch.Tensor:
        """Memory-bounded evaluation; identical math to :meth:`forward`.

        ``chunked_quantized_forwards`` installs this method as the instance
        ``forward``, so the non-emulated path must not call ``self.forward``.
        """
        if not _emulate_bf16_on_cpu(x, self.qweight.dtype):
            return self._native_forward(x)
        orig_dtype = x.dtype
        bias = None if self.bias is None else _bf16_round(self.bias)

        def _dequant_rows(start: int, end: int) -> torch.Tensor:
            return _bf16_round(self.qweight[start:end])

        out = _chunked_linear(
            _bf16_round(x), self.out_features, _dequant_rows, bias, post=_bf16_round
        )
        return out.to(dtype=orig_dtype)


class HalfPrecisionConv2d(nn.Module):
    """FP16 or BF16 Conv2d module preserving boundary activation dtype."""

    _markat_is_leaf = True

    def __init__(self, conv: nn.Conv2d, scheme: QuantScheme = QuantScheme.BF16) -> None:
        super().__init__()
        assert scheme in (QuantScheme.BF16, QuantScheme.FP16)
        self.scheme = scheme
        self.in_channels = conv.in_channels
        self.out_channels = conv.out_channels
        self.kernel_size = conv.kernel_size
        self.stride = conv.stride
        self.padding = conv.padding
        self.dilation = conv.dilation
        self.groups = conv.groups
        target_dtype = torch.bfloat16 if scheme == QuantScheme.BF16 else torch.float16

        self.register_buffer("qweight", conv.weight.detach().to(dtype=target_dtype).contiguous())
        if conv.bias is not None:
            self.register_buffer("bias", conv.bias.detach().to(dtype=target_dtype).contiguous())
        else:
            self.bias = None

    def effective_parameter_bytes(self) -> int:
        b = self.qweight.numel() * 2
        if self.bias is not None:
            b += self.bias.numel() * 2
        return b

    def estimate_flops(self, in_shapes: list[tuple[int, ...]]) -> float:
        if not in_shapes or len(in_shapes[0]) != 4:
            return float(self.qweight.numel() * 64)
        bsz, _, h, w = in_shapes[0]
        kh, kw = self.kernel_size
        sh, sw = self.stride
        ph, pw = self.padding if isinstance(self.padding, tuple) else (self.padding, self.padding)
        dh, dw = self.dilation
        hout = _conv2d_spatial_extent(h, kh, sh, ph, dh)
        wout = _conv2d_spatial_extent(w, kw, sw, pw, dw)
        if hout is None or wout is None:
            # Unknown window arithmetic: keep the same conservative fallback the
            # rank-mismatch branch uses instead of pricing an unpadded extent.
            return float(self.qweight.numel() * 64)
        return 2.0 * bsz * self.out_channels * hout * wout * (self.in_channels // self.groups) * kh * kw

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        if _emulate_bf16_on_cpu(x, self.qweight.dtype):
            bias = None if self.bias is None else _bf16_round(self.bias)
            out = F.conv2d(
                _bf16_round(x),
                _bf16_round(self.qweight),
                bias,
                stride=self.stride,
                padding=self.padding,
                dilation=self.dilation,
                groups=self.groups,
            )
            return _bf16_round(out).to(orig_dtype)
        return self._native_forward(x)

    def _native_forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        out = F.conv2d(
            x.to(self.qweight.dtype),
            self.qweight,
            self.bias,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            groups=self.groups,
        )
        return out.to(orig_dtype)

    def forward_chunked(self, x: torch.Tensor) -> torch.Tensor:
        """Memory-bounded evaluation; identical math to :meth:`forward`.

        Installed as the instance ``forward`` by ``chunked_quantized_forwards``,
        so the non-emulated path must not call ``self.forward``.
        """
        if not _emulate_bf16_on_cpu(x, self.qweight.dtype):
            return self._native_forward(x)
        orig_dtype = x.dtype
        bias = None if self.bias is None else _bf16_round(self.bias)

        def _dequant_channels(start: int, end: int) -> torch.Tensor:
            return _bf16_round(self.qweight[start:end])

        out = _chunked_conv2d(
            _bf16_round(x),
            self.out_channels,
            _dequant_channels,
            bias,
            self.stride,
            self.padding,
            self.dilation,
            self.groups,
            self.kernel_size,
            post=_bf16_round,
        )
        return out.to(orig_dtype)


def _calibrated_activation_grid(
    percentile_abs: float,
    max_abs: float,
    min_activation: float,
    max_activation: float,
    asymmetric: bool,
    calibrated_amax: float = 0.0,
    calibrated_asym_min: float = 0.0,
    calibrated_asym_max: float = 0.0,
    calibrator: ActivationCalibrator = ActivationCalibrator.PERCENTILE,
) -> tuple[float, int, int, int]:
    """Return ``(scale, zero_point, qmin, qmax)`` for an observed activation range.

    The same rule calibrates the layer input grid and the layer output grid, so
    an amplifying layer gets an output grid sized for its own activations
    instead of clipping them to the input range. Explicitly selected
    streaming-histogram calibrators (``MSE_GRID`` / ``ENTROPY_KL``, MKT-304)
    win when their range is present: the symmetric grid uses the clip
    magnitude and the asymmetric grid the ``calibrated_asym_*`` endpoints.
    The default ``PERCENTILE`` calibrator and hand-built stats keep the
    legacy percentile/max rule bit-for-bit, so existing pipelines (notably
    the residual-rotation acceptance measurements, whose gate was tuned
    around the near-max legacy grid) are unchanged unless a caller opts in.
    """
    use_calibrated = calibrated_amax > 0 and calibrator is not ActivationCalibrator.PERCENTILE
    if asymmetric:
        lo = calibrated_asym_min if use_calibrated else min_activation
        hi = calibrated_asym_max if use_calibrated else max_activation
        span = max(hi - lo, 1e-6)
        scale = float(span / 255.0)
        zp = int(max(0, min(255, round(-lo / scale))))
        return scale, zp, 0, 255
    amax = calibrated_amax if use_calibrated else max(percentile_abs, max_abs * 0.98, 1e-6)
    # TensorRT INT8 is signed 2's complement with an implicit zero point:
    # the activation grid stays [-128, 127]/zp=0.
    return float(amax / 127.0), 0, -128, 127


class StaticINT8QDQLinear(nn.Module):
    """Calibrated Static INT8 QDQ Linear lowering directly to ONNX `QuantizeLinear`/`DequantizeLinear`!

    Supports TensorRT symmetric INT8 (``[-128, 127]``, ``zp=0``) and Qualcomm QNN
    asymmetric UINT8 (``[0, 255]``). Each layer also emits a calibrated *output*
    Q/DQ so the provider can fuse the whole boundary into one quantized kernel.
    """

    _markat_is_leaf = True
    scheme = QuantScheme.INT8_STATIC_QDQ

    def __init__(
        self,
        linear: nn.Linear,
        stats: LayerActivationStats | None = None,
        asymmetric_activation: bool = False,
        hessian: torch.Tensor | None = None,
        gptq_damp_percent: float = GPTQ_DAMP_PERCENT,
        gptq_block_size: int = GPTQ_BLOCK_SIZE,
        gptq_act_order: bool = False,
    ) -> None:
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.asymmetric_activation = asymmetric_activation

        w_max = _per_out_channel_qdq_weight_amax(linear.weight).clamp(min=1e-8)
        w_scales = (w_max / 127.0).contiguous()
        if hessian is not None:
            qw = gptq_per_row_codes(
                linear.weight, hessian, w_scales, -127, 127,
                damp_percent=gptq_damp_percent, block_size=gptq_block_size,
                act_order=gptq_act_order,
            )
        else:
            qw = _quantize_per_out_channel(linear.weight, w_scales, -127, 127)

        # Calibrate static activation scale & zero-point from the observed
        # inputs; fall back to the documented default range when no stats exist.
        if stats is not None and stats.max_abs_activation > 0:
            self.act_scale, self.act_zp, self.act_qmin, self.act_qmax = _calibrated_activation_grid(
                stats.percentile_999_abs,
                stats.max_abs_activation,
                stats.min_activation,
                stats.max_activation,
                asymmetric_activation,
                calibrated_amax=stats.calibrated_amax_activation,
                calibrated_asym_min=stats.calibrated_asym_min_activation,
                calibrated_asym_max=stats.calibrated_asym_max_activation,
                calibrator=stats.calibrator,
            )
        else:
            self.act_scale, self.act_zp, self.act_qmin, self.act_qmax = _calibrated_activation_grid(
                4.0, 4.0, -4.0, 4.0, asymmetric_activation
            )

        dev = linear.weight.device
        self.register_buffer("qweight", qw.to(dev).contiguous())
        self.register_buffer("w_scales", w_scales.to(dtype=torch.float32, device=dev))
        self.register_buffer("w_zero_points", torch.zeros(self.out_features, dtype=torch.int32, device=dev))
        # Output Q/DQ boundary. The output grid is calibrated on the layer's
        # observed output activations (same rule as the input grid) so layers
        # that amplify their input are not clipped. Only when output statistics
        # are absent does it mirror the calibrated input range, which keeps the
        # legacy boundary shape for hand-built stats. Emitting the boundary
        # lets ONNX Runtime/TensorRT fuse Linear into a single QLinearMatMul.
        if stats is not None and stats.out_max_abs_activation > 0:
            out_scale, out_zp, _, _ = _calibrated_activation_grid(
                stats.out_percentile_999_abs,
                stats.out_max_abs_activation,
                stats.out_min_activation,
                stats.out_max_activation,
                asymmetric_activation,
                calibrated_amax=stats.out_calibrated_amax_activation,
                calibrated_asym_min=stats.out_calibrated_asym_min_activation,
                calibrated_asym_max=stats.out_calibrated_asym_max_activation,
                calibrator=stats.calibrator,
            )
        else:
            out_scale, out_zp = float(self.act_scale), int(self.act_zp)
        self.register_buffer(
            "out_scale", torch.tensor(float(out_scale), dtype=torch.float32, device=dev)
        )
        self.register_buffer(
            "out_zp", torch.tensor(int(out_zp), dtype=torch.int32, device=dev)
        )
        if linear.bias is not None:
            self.register_buffer("bias", linear.bias.detach().clone().contiguous())
        else:
            self.bias = None

    def effective_parameter_bytes(self) -> int:
        b = self.qweight.numel() * 1 + self.w_scales.numel() * 4
        if self.bias is not None:
            b += self.bias.numel() * self.bias.element_size()
        return b

    def estimate_flops(self, in_shapes: list[tuple[int, ...]]) -> float:
        tokens = math.prod(in_shapes[0][:-1]) if in_shapes else 1
        return 2.0 * tokens * self.in_features * self.out_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xq = torch.fake_quantize_per_tensor_affine(
            x.float(), self.act_scale, self.act_zp, self.act_qmin, self.act_qmax
        )
        # Dequantize pre-quantized int8 weight via per-channel fake_quantize on float view for clean ONNX QDQ export!
        w_float = self.qweight.float() * self.w_scales.unsqueeze(1)
        wq = torch.fake_quantize_per_channel_affine(
            w_float, self.w_scales, self.w_zero_points, 0, -128, 127
        )
        bias = self.bias.float() if self.bias is not None else None
        out = F.linear(xq, wq, bias)
        out = torch.fake_quantize_per_tensor_affine(
            out, self.out_scale, self.out_zp, self.act_qmin, self.act_qmax
        )
        return out.to(orig_dtype)

    def forward_chunked(self, x: torch.Tensor) -> torch.Tensor:
        """Memory-bounded evaluation matching :meth:`forward`, except at zero outputs.

        A zero-row weight makes ``forward`` raise inside the per-channel fake
        quantizer, while the chunked path returns the empty trailing axis
        ``F.linear`` itself produces. Every non-empty shape matches ``forward``.
        """
        orig_dtype = x.dtype
        xq = torch.fake_quantize_per_tensor_affine(
            x.float(), self.act_scale, self.act_zp, self.act_qmin, self.act_qmax
        )
        bias = self.bias.float() if self.bias is not None else None

        def _dequant_rows(start: int, end: int) -> torch.Tensor:
            w_float = self.qweight[start:end].float()
            w_float.mul_(self.w_scales[start:end].unsqueeze(1))
            return torch.fake_quantize_per_channel_affine(
                w_float,
                self.w_scales[start:end],
                self.w_zero_points[start:end],
                0,
                -128,
                127,
            )

        def _quantize_out(block: torch.Tensor) -> torch.Tensor:
            return torch.fake_quantize_per_tensor_affine(
                block, self.out_scale, self.out_zp, self.act_qmin, self.act_qmax
            )

        return _chunked_linear(
            xq, self.out_features, _dequant_rows, bias, post=_quantize_out
        ).to(orig_dtype)


class StaticINT8QDQConv2d(nn.Module):
    """Calibrated Static INT8 QDQ Conv2d lowering directly to ONNX `QuantizeLinear`/`DequantizeLinear` + `Conv`!

    Supports TensorRT symmetric INT8 (``[-128, 127]``, ``zp=0``) and QNN
    asymmetric activation quantization. Once ONNX Runtime sees a calibrated
    *output* Q/DQ around this Conv it can lower the whole boundary to one
    ``QLinearConv``.
    """

    _markat_is_leaf = True
    scheme = QuantScheme.INT8_STATIC_QDQ

    def __init__(
        self,
        conv: nn.Conv2d,
        stats: LayerActivationStats | None = None,
        asymmetric_activation: bool = False,
        hessian: torch.Tensor | None = None,
        gptq_damp_percent: float = GPTQ_DAMP_PERCENT,
        gptq_block_size: int = GPTQ_BLOCK_SIZE,
        gptq_act_order: bool = False,
    ) -> None:
        super().__init__()
        self.in_channels = conv.in_channels
        self.out_channels = conv.out_channels
        self.kernel_size = conv.kernel_size
        self.stride = conv.stride
        self.padding = conv.padding
        self.dilation = conv.dilation
        self.groups = conv.groups
        self.asymmetric_activation = asymmetric_activation

        w_max = _per_out_channel_qdq_weight_amax(conv.weight).clamp(min=1e-8)
        w_scales = (w_max / 127.0).contiguous()
        # Grouped convs have no single unfolded Hessian; they stay RTN.
        if hessian is not None and conv.groups == 1:
            qw = gptq_per_row_codes(
                conv.weight, hessian, w_scales, -127, 127,
                damp_percent=gptq_damp_percent, block_size=gptq_block_size,
                act_order=gptq_act_order,
            )
        else:
            qw = _quantize_per_out_channel(conv.weight, w_scales, -127, 127)

        # Calibrate static activation scale & zero-point from the observed
        # inputs; fall back to the documented default range when no stats exist.
        if stats is not None and stats.max_abs_activation > 0:
            self.act_scale, self.act_zp, self.act_qmin, self.act_qmax = _calibrated_activation_grid(
                stats.percentile_999_abs,
                stats.max_abs_activation,
                stats.min_activation,
                stats.max_activation,
                asymmetric_activation,
                calibrated_amax=stats.calibrated_amax_activation,
                calibrated_asym_min=stats.calibrated_asym_min_activation,
                calibrated_asym_max=stats.calibrated_asym_max_activation,
                calibrator=stats.calibrator,
            )
        else:
            self.act_scale, self.act_zp, self.act_qmin, self.act_qmax = _calibrated_activation_grid(
                4.0, 4.0, -4.0, 4.0, asymmetric_activation
            )

        dev = conv.weight.device
        self.register_buffer("qweight", qw.to(dev).contiguous())
        self.register_buffer("w_scales", w_scales.to(dtype=torch.float32, device=dev))
        self.register_buffer("w_zero_points", torch.zeros(self.out_channels, dtype=torch.int32, device=dev))
        # Output Q/DQ boundary (see StaticINT8QDQLinear): calibrated on the
        # observed output activations, falling back to the input grid only when
        # no output statistics were captured.
        if stats is not None and stats.out_max_abs_activation > 0:
            out_scale, out_zp, _, _ = _calibrated_activation_grid(
                stats.out_percentile_999_abs,
                stats.out_max_abs_activation,
                stats.out_min_activation,
                stats.out_max_activation,
                asymmetric_activation,
                calibrated_amax=stats.out_calibrated_amax_activation,
                calibrated_asym_min=stats.out_calibrated_asym_min_activation,
                calibrated_asym_max=stats.out_calibrated_asym_max_activation,
                calibrator=stats.calibrator,
            )
        else:
            out_scale, out_zp = float(self.act_scale), int(self.act_zp)
        self.register_buffer(
            "out_scale", torch.tensor(float(out_scale), dtype=torch.float32, device=dev)
        )
        self.register_buffer(
            "out_zp", torch.tensor(int(out_zp), dtype=torch.int32, device=dev)
        )
        if conv.bias is not None:
            self.register_buffer("bias", conv.bias.detach().clone().contiguous())
        else:
            self.bias = None

    def effective_parameter_bytes(self) -> int:
        b = self.qweight.numel() * 1 + self.w_scales.numel() * 4
        if self.bias is not None:
            b += self.bias.numel() * self.bias.element_size()
        return b

    def estimate_flops(self, in_shapes: list[tuple[int, ...]]) -> float:
        if not in_shapes or len(in_shapes[0]) != 4:
            return float(self.qweight.numel() * 64)
        bsz, _, h, w = in_shapes[0]
        kh, kw = self.kernel_size
        sh, sw = self.stride
        ph, pw = self.padding if isinstance(self.padding, tuple) else (self.padding, self.padding)
        dh, dw = self.dilation
        hout = _conv2d_spatial_extent(h, kh, sh, ph, dh)
        wout = _conv2d_spatial_extent(w, kw, sw, pw, dw)
        if hout is None or wout is None:
            # Unknown window arithmetic: keep the same conservative fallback the
            # rank-mismatch branch uses instead of pricing an unpadded extent.
            return float(self.qweight.numel() * 64)
        return 2.0 * bsz * self.out_channels * hout * wout * (self.in_channels // self.groups) * kh * kw

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xq = torch.fake_quantize_per_tensor_affine(
            x.float(), self.act_scale, self.act_zp, self.act_qmin, self.act_qmax
        )
        w_float = self.qweight.float() * self.w_scales.view(-1, 1, 1, 1)
        wq = torch.fake_quantize_per_channel_affine(
            w_float, self.w_scales, self.w_zero_points, 0, -128, 127
        )
        bias = self.bias.float() if self.bias is not None else None
        out = F.conv2d(
            xq,
            wq,
            bias,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            groups=self.groups,
        )
        out = torch.fake_quantize_per_tensor_affine(
            out, self.out_scale, self.out_zp, self.act_qmin, self.act_qmax
        )
        return out.to(orig_dtype)

    def forward_chunked(self, x: torch.Tensor) -> torch.Tensor:
        """Memory-bounded evaluation matching :meth:`forward`, except at zero outputs.

        ``F.conv2d`` rejects a weight with no output channels, so ``forward``
        raises for that degenerate layer while the chunked path synthesizes the
        empty result with real window extents. Every non-empty layer matches
        ``forward``.
        """
        orig_dtype = x.dtype
        xq = torch.fake_quantize_per_tensor_affine(
            x.float(), self.act_scale, self.act_zp, self.act_qmin, self.act_qmax
        )
        bias = self.bias.float() if self.bias is not None else None

        def _dequant_channels(start: int, end: int) -> torch.Tensor:
            w_float = self.qweight[start:end].float()
            w_float.mul_(self.w_scales[start:end].view(-1, 1, 1, 1))
            return torch.fake_quantize_per_channel_affine(
                w_float,
                self.w_scales[start:end],
                self.w_zero_points[start:end],
                0,
                -128,
                127,
            )

        def _quantize_out(block: torch.Tensor) -> torch.Tensor:
            return torch.fake_quantize_per_tensor_affine(
                block, self.out_scale, self.out_zp, self.act_qmin, self.act_qmax
            )

        out = _chunked_conv2d(
            xq,
            self.out_channels,
            _dequant_channels,
            bias,
            self.stride,
            self.padding,
            self.dilation,
            self.groups,
            self.kernel_size,
            post=_quantize_out,
        )
        return out.to(orig_dtype)


class FP8E4M3QDQLinear(nn.Module):
    """Calibrated FP8 (E4M3) Linear for Blackwell / Thor TensorCores (`[-448, 448]`)."""

    _markat_is_leaf = True
    scheme = QuantScheme.FP8_E4M3_QDQ

    def __init__(
        self,
        linear: nn.Linear,
        stats: LayerActivationStats | None = None,
        hessian: torch.Tensor | None = None,
        gptq_damp_percent: float = GPTQ_DAMP_PERCENT,
        gptq_block_size: int = GPTQ_BLOCK_SIZE,
        gptq_act_order: bool = False,
    ) -> None:
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features

        w_scale = max(_global_absmax(linear.weight), 1e-8) / 448.0
        if hessian is not None:
            qw_fp8 = gptq_fp8_codes(
                linear.weight, hessian, w_scale,
                damp_percent=gptq_damp_percent, block_size=gptq_block_size,
                act_order=gptq_act_order,
            )
        else:
            qw_fp8 = _quantize_to_fp8(linear.weight, w_scale)

        amax = stats.max_abs_activation if (stats is not None and stats.max_abs_activation > 0) else 4.0
        self.act_scale = float(max(amax, 1e-6) / 448.0)
        self.w_scale = w_scale

        self.register_buffer("qweight_fp8", qw_fp8.to(linear.weight.device).contiguous())
        if linear.bias is not None:
            self.register_buffer("bias", linear.bias.detach().clone().contiguous())
        else:
            self.bias = None

    def effective_parameter_bytes(self) -> int:
        b = self.qweight_fp8.numel() * 1 + 8
        if self.bias is not None:
            b += self.bias.numel() * self.bias.element_size()
        return b

    def estimate_flops(self, in_shapes: list[tuple[int, ...]]) -> float:
        tokens = math.prod(in_shapes[0][:-1]) if in_shapes else 1
        return 2.0 * tokens * self.in_features * self.out_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_fp8 = (x.float() / self.act_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        x_deq = x_fp8.float() * self.act_scale
        w_deq = self.qweight_fp8.float() * self.w_scale
        bias = self.bias.float() if self.bias is not None else None
        return F.linear(x_deq, w_deq, bias).to(orig_dtype)

    def forward_chunked(self, x: torch.Tensor) -> torch.Tensor:
        """Memory-bounded evaluation; identical math to :meth:`forward`."""
        orig_dtype = x.dtype
        x_fp8 = (x.float() / self.act_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        x_deq = x_fp8.float() * self.act_scale
        bias = self.bias.float() if self.bias is not None else None

        def _dequant_rows(start: int, end: int) -> torch.Tensor:
            w_float = self.qweight_fp8[start:end].float()
            w_float.mul_(self.w_scale)
            return w_float

        return _chunked_linear(x_deq, self.out_features, _dequant_rows, bias).to(orig_dtype)


class INT8WeightOnlyLinear(nn.Module):
    """Per-channel symmetric INT8 weight-only Linear (`qweight: int8`, ~4x compression)."""

    _markat_is_leaf = True
    scheme = QuantScheme.INT8_WEIGHT_ONLY

    def __init__(
        self,
        linear: nn.Linear,
        hessian: torch.Tensor | None = None,
        gptq_damp_percent: float = GPTQ_DAMP_PERCENT,
        gptq_block_size: int = GPTQ_BLOCK_SIZE,
        gptq_act_order: bool = False,
    ) -> None:
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features

        max_abs = _per_out_channel_absmax(linear.weight).clamp(min=1e-8)
        scales = (max_abs / 127.0).unsqueeze(1)
        if hessian is not None:
            qw = gptq_per_row_codes(
                linear.weight, hessian, scales.squeeze(1), -127, 127,
                damp_percent=gptq_damp_percent, block_size=gptq_block_size,
                act_order=gptq_act_order,
            )
        else:
            qw = _quantize_per_out_channel(linear.weight, scales, -127, 127)

        self.register_buffer("qweight", qw.to(device=linear.weight.device).contiguous())
        self.register_buffer(
            "scales", scales.to(dtype=torch.float32, device=linear.weight.device).contiguous()
        )
        if linear.bias is not None:
            self.register_buffer("bias", linear.bias.detach().clone().contiguous())
        else:
            self.bias = None

    def effective_parameter_bytes(self) -> int:
        b = self.qweight.numel() * 1 + self.scales.numel() * 4
        if self.bias is not None:
            b += self.bias.numel() * self.bias.element_size()
        return b

    def estimate_flops(self, in_shapes: list[tuple[int, ...]]) -> float:
        tokens = math.prod(in_shapes[0][:-1]) if in_shapes else 1
        return 2.0 * tokens * self.in_features * self.out_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_deq = self.qweight.to(dtype=x.dtype) * self.scales.to(dtype=x.dtype)
        bias = self.bias.to(dtype=x.dtype) if self.bias is not None else None
        return F.linear(x, w_deq, bias)

    def forward_chunked(self, x: torch.Tensor) -> torch.Tensor:
        """Memory-bounded evaluation; identical math to :meth:`forward`."""
        bias = self.bias.to(dtype=x.dtype) if self.bias is not None else None

        def _dequant_rows(start: int, end: int) -> torch.Tensor:
            w_deq = self.qweight[start:end].to(dtype=x.dtype)
            w_deq.mul_(self.scales[start:end].to(dtype=x.dtype))
            return w_deq

        return _chunked_linear(x, self.out_features, _dequant_rows, bias)


class INT8DynamicLinear(nn.Module):
    """W8A8 Dynamic INT8 Linear: per-channel INT8 weights + dynamic per-token INT8 activations."""

    _markat_is_leaf = True
    scheme = QuantScheme.INT8_DYNAMIC

    def __init__(self, linear: nn.Linear) -> None:
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features

        w_max = _per_out_channel_absmax(linear.weight).clamp(min=1e-8)
        w_scales = (w_max / 127.0).unsqueeze(1)
        qw = _quantize_per_out_channel(linear.weight, w_scales, -127, 127)

        self.register_buffer("qweight", qw.to(device=linear.weight.device).contiguous())
        self.register_buffer(
            "scales",
            w_scales.squeeze(1).to(dtype=torch.float32, device=linear.weight.device).contiguous(),
        )
        if linear.bias is not None:
            self.register_buffer("bias", linear.bias.detach().clone().contiguous())
        else:
            self.bias = None

    def effective_parameter_bytes(self) -> int:
        b = self.qweight.numel() * 1 + self.scales.numel() * 4
        if self.bias is not None:
            b += self.bias.numel() * self.bias.element_size()
        return b

    def estimate_flops(self, in_shapes: list[tuple[int, ...]]) -> float:
        tokens = math.prod(in_shapes[0][:-1]) if in_shapes else 1
        return 2.0 * tokens * self.in_features * self.out_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        x_max = xf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
        x_scale = x_max / 127.0
        x_q = torch.clamp(torch.round(xf / x_scale), -127, 127)

        acc = F.linear(x_q, self.qweight.float())
        out = acc * (x_scale * self.scales.unsqueeze(0))
        if self.bias is not None:
            out = out + self.bias.float()
        return out.to(dtype=orig_dtype)

    def forward_chunked(self, x: torch.Tensor) -> torch.Tensor:
        """Memory-bounded evaluation; identical math to :meth:`forward`."""
        orig_dtype = x.dtype
        xf = x.float()
        x_max = xf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
        x_scale = x_max / 127.0
        x_q = torch.clamp(torch.round(xf / x_scale), -127, 127)
        bias = self.bias.float() if self.bias is not None else None
        rows = _chunk_rows(self.out_features, self.in_features, 4)
        outputs: list[torch.Tensor] = []
        for start in range(0, self.out_features, rows):
            end = min(start + rows, self.out_features)
            acc = F.linear(x_q, self.qweight[start:end].float())
            part = acc * (x_scale * self.scales[start:end].unsqueeze(0))
            if bias is not None:
                part = part + bias[start:end]
            outputs.append(part)
        out = outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=-1)
        return out.to(dtype=orig_dtype)


class INT4GroupwiseLinear(nn.Module):
    """True bit-packed 4-bit Group-Wise Symmetric Weight-Only Linear (`uint8` 2x4-bit nibbles)."""

    _markat_is_leaf = True
    scheme = QuantScheme.INT4_GROUPWISE

    def __init__(
        self,
        linear: nn.Linear,
        group_size: int = 64,
        hessian: torch.Tensor | None = None,
        gptq_damp_percent: float = GPTQ_DAMP_PERCENT,
        gptq_block_size: int = GPTQ_BLOCK_SIZE,
        gptq_act_order: bool = False,
    ) -> None:
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.group_size = min(group_size, linear.in_features)
        self.num_groups = math.ceil(self.in_features / self.group_size)
        self.padded_in = self.num_groups * self.group_size
        if self.padded_in % 2 != 0:
            self.padded_in += 1

        out_features = self.out_features
        rows = _chunk_rows(out_features, linear.in_features, budget=_quant_budget())
        packed = torch.empty(
            (out_features, self.padded_in // 2), dtype=torch.uint8, device=linear.weight.device
        )
        scales_all = torch.empty(
            (out_features, self.num_groups), dtype=torch.float16, device=linear.weight.device
        )
        if hessian is not None:
            # GPTQ codes are computed whole-matrix (the compensation is
            # inherently cross-column); packing below is identical to RTN.
            gptq_codes, group_scales = gptq_groupwise_codes(
                linear.weight.detach(), hessian, self.group_size,
                damp_percent=gptq_damp_percent, block_size=gptq_block_size,
                act_order=gptq_act_order,
            )
            scales_all = group_scales.to(dtype=torch.float16, device=linear.weight.device)
            q_flat = gptq_codes
            if q_flat.shape[1] < self.padded_in:
                q_flat = F.pad(q_flat, (0, self.padded_in - q_flat.shape[1]))
            q_u8 = (q_flat + 8).to(torch.uint8)
            packed = (q_u8[:, 0::2] & 0x0F) | ((q_u8[:, 1::2] & 0x0F) << 4)
        # RTN packing loop (skipped when GPTQ filled `packed` above).
        for start in (range(0, out_features, rows) if hessian is None else ()):
            end = min(start + rows, out_features)
            block = linear.weight[start:end].detach().float()
            if self.padded_in > self.in_features:
                block = F.pad(block, (0, self.padded_in - self.in_features))
            num_rows = end - start
            w_groups = block[:, : self.num_groups * self.group_size].view(
                num_rows, self.num_groups, self.group_size
            )
            g_max = w_groups.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
            scales = g_max / 7.0
            q_signed = torch.clamp(torch.round(w_groups / scales), -8, 7).to(torch.int8)
            q_flat = q_signed.reshape(num_rows, -1)
            if q_flat.shape[1] < self.padded_in:
                q_flat = F.pad(q_flat, (0, self.padded_in - q_flat.shape[1]))

            q_u8 = (q_flat + 8).to(torch.uint8)
            low_nibble = q_u8[:, 0::2] & 0x0F
            high_nibble = (q_u8[:, 1::2] & 0x0F) << 4
            packed[start:end] = low_nibble | high_nibble
            scales_all[start:end] = scales.squeeze(-1).to(dtype=torch.float16)

        self.register_buffer("packed_weight", packed)
        self.register_buffer("scales", scales_all)
        if linear.bias is not None:
            self.register_buffer("bias", linear.bias.detach().clone().contiguous())
        else:
            self.bias = None

    def unpack_dequantize(self, target_dtype: torch.dtype) -> torch.Tensor:
        # Cast the packed bytes to int32 once and extract both nibbles in that
        # single dtype. ONNX has no mixed-type bitwise operands: the uint8
        # mask scalar bound against an int8 initializer is rejected by ORT at
        # type inference. Masking after the shift keeps the extraction exact
        # for every byte value under either zero- (uint8) or sign-extension
        # (int8 initializer) of the packed storage.
        packed = self.packed_weight.to(torch.int32)
        low = (packed & 0x0F) - 8
        high = ((packed >> 4) & 0x0F) - 8
        unpacked = torch.stack((low, high), dim=-1).reshape(self.out_features, self.padded_in)
        valid_g = unpacked[:, : self.num_groups * self.group_size].view(
            self.out_features, self.num_groups, self.group_size
        )
        deq = (valid_g.to(target_dtype) * self.scales.to(target_dtype).unsqueeze(-1)).reshape(
            self.out_features, self.num_groups * self.group_size
        )
        return deq[:, : self.in_features]

    def _unpack_dequantize_rows(
        self, start: int, end: int, target_dtype: torch.dtype
    ) -> torch.Tensor:
        """Row-range slice of :meth:`unpack_dequantize` for chunked evaluation."""
        # Single-dtype int32 nibble extraction (see unpack_dequantize); the
        # shifted-out nibble is masked, so every byte value is exact.
        packed = self.packed_weight[start:end].to(torch.int32)
        rows = end - start
        # Reassemble nibbles into one int8 block, then upcast once and scale in
        # place; the stack/intermediate variants doubled the transient footprint.
        unpacked = torch.empty((rows, self.padded_in), dtype=torch.int8, device=packed.device)
        unpacked[:, 0::2] = ((packed & 0x0F) - 8).to(torch.int8)
        unpacked[:, 1::2] = (((packed >> 4) & 0x0F) - 8).to(torch.int8)
        valid_g = unpacked[:, : self.num_groups * self.group_size].view(
            rows, self.num_groups, self.group_size
        )
        deq = valid_g.to(target_dtype)
        deq.mul_(self.scales[start:end].to(target_dtype).unsqueeze(-1))
        return deq.reshape(rows, self.num_groups * self.group_size)[:, : self.in_features]

    def effective_parameter_bytes(self) -> int:
        b = self.packed_weight.numel() * 1 + self.scales.numel() * 2
        if self.bias is not None:
            b += self.bias.numel() * self.bias.element_size()
        return b

    def estimate_flops(self, in_shapes: list[tuple[int, ...]]) -> float:
        tokens = math.prod(in_shapes[0][:-1]) if in_shapes else 1
        return 2.0 * tokens * self.in_features * self.out_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_deq = self.unpack_dequantize(x.dtype)
        bias = self.bias.to(dtype=x.dtype) if self.bias is not None else None
        return F.linear(x, w_deq, bias)

    def forward_chunked(self, x: torch.Tensor) -> torch.Tensor:
        """Memory-bounded evaluation; identical math to :meth:`forward`."""
        bias = self.bias.to(dtype=x.dtype) if self.bias is not None else None

        def _dequant_rows(start: int, end: int) -> torch.Tensor:
            return self._unpack_dequantize_rows(start, end, x.dtype)

        return _chunked_linear(x, self.out_features, _dequant_rows, bias)


def build_quantized_module(
    mod: nn.Module,
    scheme: QuantScheme,
    int4_group_size: int = 64,
    stats: LayerActivationStats | None = None,
    asymmetric_activation: bool = False,
    hessian: torch.Tensor | None = None,
    gptq_damp_percent: float = GPTQ_DAMP_PERCENT,
    gptq_block_size: int = GPTQ_BLOCK_SIZE,
    gptq_act_order: bool = False,
) -> nn.Module | None:
    """Instantiate the quantized replacement module for a Linear or Conv2d layer, or None if unsupported.

    ``hessian`` (the calibration profiler's per-layer Hessian) is forwarded
    only to schemes with a fixed weight code grid GPTQ can round onto;
    half-precision and dynamic schemes ignore it and round as before.
    """
    if scheme == QuantScheme.FP32:
        return mod

    gptq_kwargs = {
        "hessian": hessian,
        "gptq_damp_percent": gptq_damp_percent,
        "gptq_block_size": gptq_block_size,
        "gptq_act_order": gptq_act_order,
    }
    if isinstance(mod, nn.Linear):
        if scheme in (QuantScheme.BF16, QuantScheme.FP16):
            return HalfPrecisionLinear(mod, scheme=scheme)
        if scheme == QuantScheme.INT8_STATIC_QDQ:
            return StaticINT8QDQLinear(
                mod, stats=stats, asymmetric_activation=asymmetric_activation, **gptq_kwargs
            )
        if scheme == QuantScheme.FP8_E4M3_QDQ:
            return FP8E4M3QDQLinear(mod, stats=stats, **gptq_kwargs)
        if scheme == QuantScheme.INT8_WEIGHT_ONLY:
            return INT8WeightOnlyLinear(mod, **gptq_kwargs)
        if scheme == QuantScheme.INT8_DYNAMIC:
            return INT8DynamicLinear(mod)
        if scheme == QuantScheme.INT4_GROUPWISE:
            return INT4GroupwiseLinear(mod, group_size=int4_group_size, **gptq_kwargs)

    elif isinstance(mod, nn.Conv2d):
        if scheme in (QuantScheme.BF16, QuantScheme.FP16):
            return HalfPrecisionConv2d(mod, scheme=scheme)
        if scheme == QuantScheme.INT8_STATIC_QDQ:
            return StaticINT8QDQConv2d(
                mod, stats=stats, asymmetric_activation=asymmetric_activation, **gptq_kwargs
            )

    return None
