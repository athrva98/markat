# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Quantized Linear & Conv2d inference modules supporting packed buffers and ONNX QDQ lowering."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from markat.calibration.profiler import LayerActivationStats
from markat.config import QuantScheme


class HalfPrecisionLinear(nn.Module):
    """FP16 or BF16 Linear projection that preserves caller activation dtype at boundaries."""

    _markat_is_leaf = True

    def __init__(self, linear: nn.Linear, scheme: QuantScheme = QuantScheme.BF16) -> None:
        super().__init__()
        assert scheme in (QuantScheme.BF16, QuantScheme.FP16)
        self.scheme = scheme
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.compute_speedup_factor = scheme.compute_speedup_factor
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
        x_half = x.to(dtype=self.qweight.dtype)
        out = F.linear(x_half, self.qweight, self.bias)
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
        self.compute_speedup_factor = scheme.compute_speedup_factor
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
        hout = (h + 2 * ph - dh * (kh - 1) - 1) // sh + 1
        wout = (w + 2 * pw - dw * (kw - 1) - 1) // sw + 1
        return 2.0 * bsz * self.out_channels * hout * wout * (self.in_channels // self.groups) * kh * kw

    def forward(self, x: torch.Tensor) -> torch.Tensor:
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


class StaticINT8QDQLinear(nn.Module):
    """Calibrated Static INT8 QDQ Linear lowering directly to ONNX `QuantizeLinear`/`DequantizeLinear`!

    Supports both TensorRT symmetric INT8 (`[-128, 127]`, `zp=0`) and Qualcomm QNN asymmetric UINT8 (`[0, 255]`).
    """

    _markat_is_leaf = True
    scheme = QuantScheme.INT8_STATIC_QDQ
    compute_speedup_factor = QuantScheme.INT8_STATIC_QDQ.compute_speedup_factor

    def __init__(
        self,
        linear: nn.Linear,
        stats: LayerActivationStats | None = None,
        asymmetric_activation: bool = False,
    ) -> None:
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.asymmetric_activation = asymmetric_activation

        w = linear.weight.detach().float()
        w_max = w.abs().amax(dim=1).clamp(min=1e-8)
        w_scales = (w_max / 127.0).contiguous()
        qw = torch.clamp(torch.round(w / w_scales.unsqueeze(1)), -128, 127).to(torch.int8)

        # Calibrate static activation scale & zero-point
        if stats is not None and stats.max_abs_activation > 0:
            amax = max(stats.percentile_999_abs, stats.max_abs_activation * 0.98, 1e-6)
            vmin, vmax = stats.min_activation, stats.max_activation
        else:
            amax = 4.0
            vmin, vmax = -4.0, 4.0

        if asymmetric_activation:
            span = max(vmax - vmin, 1e-6)
            self.act_scale = float(span / 255.0)
            self.act_zp = int(max(0, min(255, round(-vmin / self.act_scale))))
            self.act_qmin, self.act_qmax = 0, 255
        else:
            self.act_scale = float(amax / 127.0)
            self.act_zp = 0
            self.act_qmin, self.act_qmax = -128, 127

        dev = linear.weight.device
        self.register_buffer("qweight", qw.to(dev).contiguous())
        self.register_buffer("w_scales", w_scales.to(dtype=torch.float32, device=dev))
        self.register_buffer("w_zero_points", torch.zeros(self.out_features, dtype=torch.int32, device=dev))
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
        return F.linear(xq, wq, bias).to(orig_dtype)


class StaticINT8QDQConv2d(nn.Module):
    """Calibrated Static INT8 QDQ Conv2d lowering directly to ONNX `QuantizeLinear`/`DequantizeLinear` + `Conv`!"""

    _markat_is_leaf = True
    scheme = QuantScheme.INT8_STATIC_QDQ
    compute_speedup_factor = QuantScheme.INT8_STATIC_QDQ.compute_speedup_factor

    def __init__(
        self,
        conv: nn.Conv2d,
        stats: LayerActivationStats | None = None,
        asymmetric_activation: bool = False,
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

        w = conv.weight.detach().float()
        w_max = w.reshape(self.out_channels, -1).abs().amax(dim=1).clamp(min=1e-8)
        w_scales = (w_max / 127.0).contiguous()
        qw = torch.clamp(torch.round(w / w_scales.view(-1, 1, 1, 1)), -128, 127).to(torch.int8)

        if stats is not None and stats.max_abs_activation > 0:
            amax = max(stats.percentile_999_abs, stats.max_abs_activation * 0.98, 1e-6)
            vmin, vmax = stats.min_activation, stats.max_activation
        else:
            amax = 4.0
            vmin, vmax = -4.0, 4.0

        if asymmetric_activation:
            span = max(vmax - vmin, 1e-6)
            self.act_scale = float(span / 255.0)
            self.act_zp = int(max(0, min(255, round(-vmin / self.act_scale))))
            self.act_qmin, self.act_qmax = 0, 255
        else:
            self.act_scale = float(amax / 127.0)
            self.act_zp = 0
            self.act_qmin, self.act_qmax = -128, 127

        dev = conv.weight.device
        self.register_buffer("qweight", qw.to(dev).contiguous())
        self.register_buffer("w_scales", w_scales.to(dtype=torch.float32, device=dev))
        self.register_buffer("w_zero_points", torch.zeros(self.out_channels, dtype=torch.int32, device=dev))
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
        hout = (h + 2 * ph - dh * (kh - 1) - 1) // sh + 1
        wout = (w + 2 * pw - dw * (kw - 1) - 1) // sw + 1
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
        return out.to(orig_dtype)


class FP8E4M3QDQLinear(nn.Module):
    """Calibrated FP8 (E4M3) Linear for Blackwell / Thor TensorCores (`[-448, 448]`)."""

    _markat_is_leaf = True
    scheme = QuantScheme.FP8_E4M3_QDQ
    compute_speedup_factor = QuantScheme.FP8_E4M3_QDQ.compute_speedup_factor

    def __init__(
        self,
        linear: nn.Linear,
        stats: LayerActivationStats | None = None,
    ) -> None:
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features

        w = linear.weight.detach().float()
        w_scale = float(w.abs().max().clamp(min=1e-8).item() / 448.0)
        qw_fp8 = (w / w_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)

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


class INT8WeightOnlyLinear(nn.Module):
    """Per-channel symmetric INT8 weight-only Linear (`qweight: int8`, ~4x compression)."""

    _markat_is_leaf = True
    scheme = QuantScheme.INT8_WEIGHT_ONLY
    compute_speedup_factor = QuantScheme.INT8_WEIGHT_ONLY.compute_speedup_factor

    def __init__(self, linear: nn.Linear) -> None:
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features

        w = linear.weight.detach().float()
        max_abs = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
        scales = max_abs / 127.0
        qw = torch.clamp(torch.round(w / scales), -127, 127).to(torch.int8)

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


class INT8DynamicLinear(nn.Module):
    """W8A8 Dynamic INT8 Linear: per-channel INT8 weights + dynamic per-token INT8 activations."""

    _markat_is_leaf = True
    scheme = QuantScheme.INT8_DYNAMIC
    compute_speedup_factor = QuantScheme.INT8_DYNAMIC.compute_speedup_factor

    def __init__(self, linear: nn.Linear) -> None:
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features

        w = linear.weight.detach().float()
        w_max = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
        w_scales = w_max / 127.0
        qw = torch.clamp(torch.round(w / w_scales), -127, 127).to(torch.int8)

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


class INT4GroupwiseLinear(nn.Module):
    """True bit-packed 4-bit Group-Wise Symmetric Weight-Only Linear (`uint8` 2x4-bit nibbles)."""

    _markat_is_leaf = True
    scheme = QuantScheme.INT4_GROUPWISE
    compute_speedup_factor = QuantScheme.INT4_GROUPWISE.compute_speedup_factor

    def __init__(self, linear: nn.Linear, group_size: int = 64) -> None:
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.group_size = min(group_size, linear.in_features)
        self.num_groups = math.ceil(self.in_features / self.group_size)
        self.padded_in = self.num_groups * self.group_size
        if self.padded_in % 2 != 0:
            self.padded_in += 1

        w = linear.weight.detach().float()
        if self.padded_in > self.in_features:
            w_pad = F.pad(w, (0, self.padded_in - self.in_features))
        else:
            w_pad = w

        w_groups = w_pad[:, : self.num_groups * self.group_size].view(
            self.out_features, self.num_groups, self.group_size
        )
        g_max = w_groups.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
        scales = g_max / 7.0
        q_signed = torch.clamp(torch.round(w_groups / scales), -8, 7).to(torch.int8)
        q_flat = q_signed.reshape(self.out_features, -1)
        if q_flat.shape[1] < self.padded_in:
            q_flat = F.pad(q_flat, (0, self.padded_in - q_flat.shape[1]))

        q_u8 = (q_flat + 8).to(torch.uint8)
        low_nibble = q_u8[:, 0::2] & 0x0F
        high_nibble = (q_u8[:, 1::2] & 0x0F) << 4
        packed = (low_nibble | high_nibble).contiguous()

        self.register_buffer("packed_weight", packed.to(device=linear.weight.device))
        self.register_buffer(
            "scales",
            scales.squeeze(-1).to(dtype=torch.float16, device=linear.weight.device).contiguous(),
        )
        if linear.bias is not None:
            self.register_buffer("bias", linear.bias.detach().clone().contiguous())
        else:
            self.bias = None

    def unpack_dequantize(self, target_dtype: torch.dtype) -> torch.Tensor:
        low = (self.packed_weight & 0x0F).to(torch.int8) - 8
        high = ((self.packed_weight >> 4) & 0x0F).to(torch.int8) - 8
        unpacked = torch.stack((low, high), dim=-1).reshape(self.out_features, self.padded_in)
        valid_g = unpacked[:, : self.num_groups * self.group_size].view(
            self.out_features, self.num_groups, self.group_size
        )
        deq = (valid_g.to(target_dtype) * self.scales.to(target_dtype).unsqueeze(-1)).reshape(
            self.out_features, self.num_groups * self.group_size
        )
        return deq[:, : self.in_features]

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


def build_quantized_module(
    mod: nn.Module,
    scheme: QuantScheme,
    int4_group_size: int = 64,
    stats: LayerActivationStats | None = None,
    asymmetric_activation: bool = False,
) -> nn.Module | None:
    """Instantiate the quantized replacement module for a Linear or Conv2d layer, or None if unsupported."""
    if scheme == QuantScheme.FP32:
        return mod

    if isinstance(mod, nn.Linear):
        if scheme in (QuantScheme.BF16, QuantScheme.FP16):
            return HalfPrecisionLinear(mod, scheme=scheme)
        if scheme == QuantScheme.INT8_STATIC_QDQ:
            return StaticINT8QDQLinear(mod, stats=stats, asymmetric_activation=asymmetric_activation)
        if scheme == QuantScheme.FP8_E4M3_QDQ:
            return FP8E4M3QDQLinear(mod, stats=stats)
        if scheme == QuantScheme.INT8_WEIGHT_ONLY:
            return INT8WeightOnlyLinear(mod)
        if scheme == QuantScheme.INT8_DYNAMIC:
            return INT8DynamicLinear(mod)
        if scheme == QuantScheme.INT4_GROUPWISE:
            return INT4GroupwiseLinear(mod, group_size=int4_group_size)

    elif isinstance(mod, nn.Conv2d):
        if scheme in (QuantScheme.BF16, QuantScheme.FP16):
            return HalfPrecisionConv2d(mod, scheme=scheme)
        if scheme == QuantScheme.INT8_STATIC_QDQ:
            return StaticINT8QDQConv2d(mod, stats=stats, asymmetric_activation=asymmetric_activation)

    return None
