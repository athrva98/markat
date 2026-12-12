"""Unit tests for quantized inference modules, packing, and scheme dispatch."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from markat.calibration.profiler import LayerActivationStats
from markat.config import QuantScheme
from markat.quantization import ops as quant_ops
from markat.quantization.ops import (
    FP8E4M3QDQLinear,
    HalfPrecisionConv2d,
    HalfPrecisionLinear,
    INT4GroupwiseLinear,
    INT8DynamicLinear,
    INT8WeightOnlyLinear,
    StaticINT8QDQConv2d,
    StaticINT8QDQLinear,
    build_quantized_module,
)


def _stats(sample: torch.Tensor, amax: float) -> LayerActivationStats:
    return LayerActivationStats(
        sample_inputs=sample,
        output_energy=1.0,
        max_abs_activation=amax,
        percentile_999_abs=amax * 0.95,
        min_activation=-amax,
        max_activation=amax,
        outlier_ratio=8.0,
    )


def _stats_with_output(
    sample: torch.Tensor, in_amax: float, out_amax: float
) -> LayerActivationStats:
    """Stats carrying observed output activations, so the output grid is calibrated."""
    return LayerActivationStats(
        sample_inputs=sample,
        output_energy=1.0,
        max_abs_activation=in_amax,
        percentile_999_abs=in_amax,
        min_activation=-in_amax,
        max_activation=in_amax,
        outlier_ratio=8.0,
        out_sample_inputs=torch.full((1, 1), float(out_amax)),
        out_max_abs_activation=out_amax,
        out_min_activation=-out_amax,
        out_max_activation=out_amax,
        out_percentile_999_abs=out_amax,
    )


def _assert_close(ref: torch.Tensor, out: torch.Tensor, min_cosine: float = 0.99) -> None:
    assert out.shape == ref.shape
    cos = torch.nn.functional.cosine_similarity(
        ref.detach().flatten().float(), out.detach().flatten().float(), dim=0
    )
    assert float(cos) >= min_cosine


@pytest.mark.parametrize("scheme", [QuantScheme.BF16, QuantScheme.FP16])
def test_half_precision_linear_preserves_boundary_dtype(scheme: QuantScheme) -> None:
    torch.manual_seed(50)
    lin = nn.Linear(64, 32)
    q = HalfPrecisionLinear(lin, scheme=scheme)
    expected_dtype = torch.bfloat16 if scheme == QuantScheme.BF16 else torch.float16
    assert q.qweight.dtype is expected_dtype

    x = torch.randn(4, 64)
    out = q(x)
    assert out.dtype == torch.float32
    _assert_close(lin(x), out, min_cosine=0.999)
    assert q.effective_parameter_bytes() == 64 * 32 * 2 + 32 * 2
    assert q.estimate_flops([(4, 64)]) == 2.0 * 4 * 64 * 32
    assert q.estimate_flops([]) == 2.0 * 1 * 64 * 32

    no_bias = HalfPrecisionLinear(nn.Linear(64, 32, bias=False), scheme=scheme)
    assert no_bias.bias is None
    assert no_bias.effective_parameter_bytes() == 64 * 32 * 2


def test_half_precision_conv2d_forward_and_flops() -> None:
    torch.manual_seed(51)
    conv = nn.Conv2d(8, 16, kernel_size=3, stride=2, padding=1)
    q = HalfPrecisionConv2d(conv, scheme=QuantScheme.FP16)
    x = torch.randn(2, 8, 16, 16)
    out = q(x)
    assert out.shape == (2, 16, 8, 8)
    assert out.dtype == torch.float32
    _assert_close(conv(x), out, min_cosine=0.999)

    expected = 2.0 * 2 * 16 * 8 * 8 * 8 * 3 * 3
    assert q.estimate_flops([(2, 8, 16, 16)]) == expected
    assert q.estimate_flops([(2, 8)]) == float(q.qweight.numel() * 64)
    assert q.effective_parameter_bytes() == 16 * 8 * 3 * 3 * 2 + 16 * 2

    no_bias = HalfPrecisionConv2d(nn.Conv2d(8, 16, 3, bias=False))
    assert no_bias.bias is None
    assert no_bias.effective_parameter_bytes() == 16 * 8 * 3 * 3 * 2


def test_static_int8_linear_symmetric_and_asymmetric() -> None:
    torch.manual_seed(52)
    lin = nn.Linear(128, 64)
    cal = torch.randn(16, 128) * 4.0

    sym = StaticINT8QDQLinear(lin, stats=_stats(cal, 5.0))
    out = sym(cal)
    assert out.dtype == torch.float32
    _assert_close(lin(cal), out, min_cosine=0.96)
    assert sym.act_zp == 0 and (sym.act_qmin, sym.act_qmax) == (-128, 127)
    assert sym.effective_parameter_bytes() == 128 * 64 * 1 + 64 * 4 + 64 * 4
    assert sym.estimate_flops([(16, 128)]) == 2.0 * 16 * 128 * 64

    asym = StaticINT8QDQLinear(lin, stats=_stats(cal, 5.0), asymmetric_activation=True)
    assert 0 < asym.act_zp < 255 and (asym.act_qmin, asym.act_qmax) == (0, 255)
    assert asym.act_scale == pytest.approx(10.0 / 255.0)
    _assert_close(lin(cal), asym(cal), min_cosine=0.96)

    default = StaticINT8QDQLinear(nn.Linear(128, 64, bias=False))
    assert default.bias is None
    assert default.act_scale == pytest.approx(4.0 / 127.0)
    assert default.act_zp == 0
    assert default.effective_parameter_bytes() == 128 * 64 * 1 + 64 * 4
    assert default.estimate_flops([]) == 2.0 * 128 * 64


def test_static_int8_conv2d_forward_and_flops() -> None:
    torch.manual_seed(53)
    conv = nn.Conv2d(8, 16, kernel_size=3, padding=1)
    cal = torch.randn(2, 8, 16, 16) * 2.0
    q = StaticINT8QDQConv2d(conv, stats=_stats(cal, 3.0), asymmetric_activation=True)
    out = q(cal)
    assert out.shape == conv(cal).shape
    _assert_close(conv(cal), out, min_cosine=0.96)
    assert (q.act_qmin, q.act_qmax) == (0, 255)
    assert q.effective_parameter_bytes() == 16 * 8 * 3 * 3 * 1 + 16 * 4 + 16 * 4
    assert q.estimate_flops([(2, 8, 16, 16)]) == 2.0 * 2 * 16 * 16 * 16 * 8 * 9
    assert q.estimate_flops([(2,)]) == float(q.qweight.numel() * 64)

    default = StaticINT8QDQConv2d(nn.Conv2d(8, 16, 3, bias=False))
    assert default.bias is None
    assert default.act_zp == 0 and (default.act_qmin, default.act_qmax) == (-128, 127)
    assert default.effective_parameter_bytes() == 16 * 8 * 3 * 3 * 1 + 16 * 4


def test_static_int8_output_qdq_mirrors_and_clips_to_activation_range() -> None:
    torch.manual_seed(60)
    lin = nn.Linear(16, 8, bias=False)
    with torch.no_grad():
        lin.weight.copy_(torch.eye(8, 16) * 10.0)
    cal = torch.randn(4, 16)  # |x| may exceed 1; amax=4
    module = StaticINT8QDQLinear(lin, stats=_stats(cal, 4.0))

    assert module.out_scale == pytest.approx(module.act_scale)
    assert module.out_zp == module.act_zp
    step = float(module.out_scale)
    assert step > 0.0

    x = torch.full((1, 16), 3.0)  # in range, output ~30, outside the calibrated grid
    out = module(x)
    assert float(out.abs().max()) <= 127.0 * step + 1e-5
    # The output grid is the calibrated input grid, so the clipped result is an
    # exact multiple of the step.
    ratio = out.detach() / step
    assert torch.allclose(ratio, ratio.round(), atol=1e-4)


def test_static_int8_linear_output_grid_uses_observed_output_range() -> None:
    torch.manual_seed(61)
    lin = nn.Linear(8, 512, bias=False)
    with torch.no_grad():
        lin.weight.mul_(50.0)
    cal = torch.randn(16, 8)
    stats = _stats_with_output(cal, 4.0, 200.0)

    module = StaticINT8QDQLinear(lin, stats=stats)
    # The symmetric output grid follows the same rule as the input grid but is
    # sized from the observed output: max(p999, max_abs * 0.98) / 127.
    assert module.out_scale == pytest.approx(200.0 / 127.0)
    assert module.out_scale != module.act_scale
    assert module.out_zp == 0
    assert (module.act_qmin, module.act_qmax) == (-128, 127)

    asym = StaticINT8QDQLinear(lin, stats=stats, asymmetric_activation=True)
    assert asym.out_scale == pytest.approx(400.0 / 255.0)
    assert asym.out_zp == 128

    # Without output statistics the boundary keeps the legacy mirror-of-input
    # grid so hand-built stats keep their previous exported shape.
    fallback = StaticINT8QDQLinear(lin, stats=_stats(cal, 4.0))
    assert fallback.out_scale == fallback.act_scale
    assert fallback.out_zp == fallback.act_zp

    no_stats = StaticINT8QDQLinear(lin)
    assert no_stats.out_scale == no_stats.act_scale


def test_static_int8_conv_output_grid_uses_observed_output_range() -> None:
    torch.manual_seed(62)
    conv = nn.Conv2d(4, 6, 3, padding=1, bias=False)
    with torch.no_grad():
        conv.weight.mul_(20.0)
    cal = torch.randn(2, 4, 8, 8)
    stats = _stats_with_output(cal, 4.0, 150.0)

    module = StaticINT8QDQConv2d(conv, stats=stats)
    assert module.out_scale == pytest.approx(150.0 / 127.0)
    assert module.out_scale != module.act_scale
    assert module.out_zp == 0

    fallback = StaticINT8QDQConv2d(conv, stats=_stats(cal, 4.0))
    assert fallback.out_scale == fallback.act_scale
    assert fallback.out_zp == fallback.act_zp


def test_static_int8_output_zero_point_is_int32_in_every_grid_mode() -> None:
    """MKT-1315: ``fake_quantize_per_tensor_affine`` requires an Int zero-point.

    Strict PyTorch builds reject a Long (int64) zero-point tensor with
    ``RuntimeError: expected scalar type Int but found Long``; the output
    zp buffer must be int32 in the symmetric, asymmetric, observed-output,
    mirrored-fallback, and no-stats grid modes, with values unchanged.
    """
    torch.manual_seed(64)
    lin = nn.Linear(8, 6, bias=False)
    cal = torch.randn(4, 8)
    out_stats = _stats_with_output(cal, 4.0, 200.0)
    linear_cases = [
        StaticINT8QDQLinear(lin, stats=out_stats),
        StaticINT8QDQLinear(lin, stats=out_stats, asymmetric_activation=True),
        StaticINT8QDQLinear(lin, stats=_stats(cal, 4.0)),
        StaticINT8QDQLinear(lin),
    ]
    conv = nn.Conv2d(4, 6, 3, padding=1, bias=False)
    conv_cal = torch.randn(2, 4, 8, 8)
    conv_out_stats = _stats_with_output(conv_cal, 4.0, 150.0)
    conv_cases = [
        StaticINT8QDQConv2d(conv, stats=conv_out_stats),
        StaticINT8QDQConv2d(conv, stats=conv_out_stats, asymmetric_activation=True),
        StaticINT8QDQConv2d(conv, stats=_stats(conv_cal, 4.0)),
        StaticINT8QDQConv2d(conv),
    ]
    for module in (*linear_cases, *conv_cases):
        assert module.out_zp.dtype == torch.int32
        assert module.w_zero_points.dtype == torch.int32
        assert module.out_zp.shape == ()
    assert int(linear_cases[0].out_zp) == 0
    assert int(linear_cases[1].out_zp) == 128
    assert int(conv_cases[0].out_zp) == 0
    assert int(conv_cases[1].out_zp) == 128
    # Chunked evaluation routes the output grid through _quantize_out, the
    # exact call site from the MKT-1315 traceback, and must match forward.
    module = linear_cases[1]
    x = torch.randn(3, 8)
    assert torch.equal(module.forward_chunked(x), module(x))


def test_static_int8_output_grid_does_not_clip_amplified_output() -> None:
    torch.manual_seed(63)
    # Identity weights scaled by 10: real output range is 10x the input range.
    lin = nn.Linear(16, 16, bias=False)
    with torch.no_grad():
        lin.weight.copy_(torch.eye(16) * 10.0)
    # 0.4 input amax -> 4.0 true output amax. The old mirrored output grid had
    # a step of 0.4/127, so anything beyond ~0.4 was clipped.
    cal = torch.randn(8, 16) * 0.4
    stats = _stats_with_output(cal, 0.4, 4.0)
    input_scale = 0.4 / 127.0
    # Integer input grid points map exactly to integer output grid points, so
    # any nonzero error is clipping rather than quantization noise.
    grid = torch.arange(-127, 128, 2, dtype=torch.float32).reshape(8, 16)
    x = grid * input_scale

    module = StaticINT8QDQLinear(lin, stats=stats).eval()
    out = module(x)
    ref = lin(x)

    assert float(out.abs().max()) == pytest.approx(4.0, rel=1e-5)
    assert torch.allclose(out, ref, atol=1e-5)
    # The old mirrored grid would clamp the peak at the input-range edge.
    mirrored_step = float(module.act_scale)
    assert float(out.abs().max()) > 127.0 * mirrored_step


def test_fp8_linear_forward_and_metadata() -> None:
    torch.manual_seed(54)
    lin = nn.Linear(128, 64)
    cal = torch.randn(8, 128)
    q = FP8E4M3QDQLinear(lin, stats=_stats(cal, 4.0))

    out = q(cal)
    assert out.dtype == torch.float32
    assert out.shape == lin(cal).shape
    assert torch.nn.functional.cosine_similarity(
        lin(cal).flatten(), out.flatten(), dim=0
    ) > 0.99
    assert q.effective_parameter_bytes() == 128 * 64 + 8 + 64 * 4
    assert q.estimate_flops([(8, 128)]) == 2.0 * 8 * 128 * 64
    assert q.estimate_flops([]) == 2.0 * 128 * 64

    no_bias = FP8E4M3QDQLinear(nn.Linear(128, 64, bias=False))
    assert no_bias.bias is None
    assert no_bias.act_scale == pytest.approx(4.0 / 448.0)
    assert no_bias.effective_parameter_bytes() == 128 * 64 + 8


def test_int8_weight_only_forward() -> None:
    torch.manual_seed(55)
    lin = nn.Linear(96, 48)
    q = INT8WeightOnlyLinear(lin)
    x = torch.randn(4, 96)
    _assert_close(lin(x), q(x), min_cosine=0.999)
    assert q.effective_parameter_bytes() == 96 * 48 * 1 + 48 * 4 + 48 * 4
    assert q.estimate_flops([(4, 96)]) == 2.0 * 4 * 96 * 48

    no_bias = INT8WeightOnlyLinear(nn.Linear(96, 48, bias=False))
    assert no_bias.bias is None
    assert no_bias.effective_parameter_bytes() == 96 * 48 * 1 + 48 * 4


def test_int8_dynamic_forward() -> None:
    torch.manual_seed(56)
    lin = nn.Linear(96, 48)
    q = INT8DynamicLinear(lin)
    x = torch.randn(4, 96)
    _assert_close(lin(x), q(x), min_cosine=0.99)
    assert q.effective_parameter_bytes() == 96 * 48 * 1 + 48 * 4 + 48 * 4
    assert q.estimate_flops([(4, 96)]) == 2.0 * 4 * 96 * 48

    no_bias = INT8DynamicLinear(nn.Linear(96, 48, bias=False))
    assert no_bias.bias is None
    assert no_bias.effective_parameter_bytes() == 96 * 48 * 1 + 48 * 4


def test_int4_groupwise_padding_and_unpacking() -> None:
    torch.manual_seed(57)
    # 65 inputs with group size 64 forces weight padding to 128 columns.
    lin = nn.Linear(65, 32)
    q = INT4GroupwiseLinear(lin, group_size=64)
    assert q.padded_in == 128
    x = torch.randn(8, 65)
    _assert_close(lin(x), q(x), min_cosine=0.99)
    assert q.effective_parameter_bytes() == 32 * (128 // 2) + 32 * 2 * 2 + 32 * 4
    assert q.estimate_flops([(8, 65)]) == 2.0 * 8 * 65 * 32

    # 7 inputs with group size 3 gives an odd padded width that needs one extra column.
    lin_small = nn.Linear(7, 4, bias=False)
    small = INT4GroupwiseLinear(lin_small, group_size=3)
    assert small.group_size == 3
    assert small.padded_in == 10
    y = torch.randn(5, 7)
    _assert_close(lin_small(y), small(y), min_cosine=0.95)
    assert small.bias is None
    assert small.effective_parameter_bytes() == 4 * (10 // 2) + 4 * 3 * 2


def test_build_quantized_module_dispatch() -> None:
    lin = nn.Linear(32, 16)
    conv = nn.Conv2d(8, 16, 3, padding=1)
    stats = _stats(torch.randn(4, 32), 3.0)

    assert build_quantized_module(lin, QuantScheme.FP32) is lin
    assert isinstance(build_quantized_module(lin, QuantScheme.BF16), HalfPrecisionLinear)
    assert isinstance(build_quantized_module(lin, QuantScheme.FP16), HalfPrecisionLinear)
    assert isinstance(
        build_quantized_module(lin, QuantScheme.INT8_STATIC_QDQ, stats=stats), StaticINT8QDQLinear
    )
    assert isinstance(build_quantized_module(lin, QuantScheme.FP8_E4M3_QDQ, stats=stats), FP8E4M3QDQLinear)
    assert isinstance(build_quantized_module(lin, QuantScheme.INT8_WEIGHT_ONLY), INT8WeightOnlyLinear)
    assert isinstance(build_quantized_module(lin, QuantScheme.INT8_DYNAMIC), INT8DynamicLinear)
    assert isinstance(
        build_quantized_module(lin, QuantScheme.INT4_GROUPWISE, int4_group_size=16), INT4GroupwiseLinear
    )

    assert isinstance(build_quantized_module(conv, QuantScheme.BF16), HalfPrecisionConv2d)
    assert isinstance(
        build_quantized_module(conv, QuantScheme.INT8_STATIC_QDQ, stats=stats),
        StaticINT8QDQConv2d,
    )
    # Unsupported combinations fall back to the caller.
    assert build_quantized_module(lin, QuantScheme.INT4_GROUPWISE) is not None
    assert build_quantized_module(conv, QuantScheme.FP8_E4M3_QDQ) is None
    assert build_quantized_module(nn.Conv1d(4, 4, 1), QuantScheme.INT8_STATIC_QDQ) is None
    assert build_quantized_module(nn.ReLU(), QuantScheme.BF16) is None


def test_chunked_linear_forward_matches_forward(monkeypatch: pytest.MonkeyPatch) -> None:
    # A tiny budget forces one-row dequantization chunks.
    monkeypatch.setattr(quant_ops, "_DEQUANT_CHUNK_BYTES", 32)
    torch.manual_seed(77)
    lin = nn.Linear(16, 12)
    x = torch.randn(5, 16)
    stats = _stats(x, 3.0)

    for scheme in (
        QuantScheme.INT8_STATIC_QDQ,
        QuantScheme.FP8_E4M3_QDQ,
        QuantScheme.INT8_WEIGHT_ONLY,
        QuantScheme.INT8_DYNAMIC,
        QuantScheme.INT4_GROUPWISE,
    ):
        module = build_quantized_module(lin, scheme, int4_group_size=8, stats=stats)
        assert module is not None
        reference = module(x)
        chunked = module.forward_chunked(x)  # type: ignore[attr-defined]
        assert chunked.dtype == reference.dtype
        assert chunked.shape == reference.shape
        assert torch.allclose(reference, chunked, atol=1e-6, rtol=1e-5), scheme


def test_chunked_conv2d_forward_matches_forward(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(quant_ops, "_DEQUANT_CHUNK_BYTES", 32)
    torch.manual_seed(78)
    x = torch.randn(2, 8, 8, 8)
    stats = _stats(x, 3.0)

    for conv in (
        nn.Conv2d(8, 12, 3, padding=1),
        nn.Conv2d(8, 12, 3, padding=1, groups=4),
    ):
        module = build_quantized_module(conv, QuantScheme.INT8_STATIC_QDQ, stats=stats)
        assert isinstance(module, StaticINT8QDQConv2d)
        reference = module(x)
        chunked = module.forward_chunked(x)
        assert chunked.dtype == reference.dtype
        assert chunked.shape == reference.shape
        assert torch.allclose(reference, chunked, atol=1e-6, rtol=1e-5)


def test_chunked_linear_with_zero_out_features_returns_empty_last_axis() -> None:
    """A zero-output Linear is degenerate, not an error, in the chunked path."""
    x = torch.randn(3, 8)
    module = build_quantized_module(
        nn.Linear(8, 0), QuantScheme.INT8_STATIC_QDQ, stats=_stats(x, 3.0)
    )
    assert isinstance(module, StaticINT8QDQLinear)
    # No exception escapes and the leading dims are preserved with an empty
    # trailing axis, which is the shape F.linear produces for this weight.
    out = module.forward_chunked(x)
    assert out.shape == (3, 0)
    assert out.dtype is x.dtype


def test_chunked_conv2d_with_zero_out_channels_keeps_real_spatial_extents() -> None:
    """The zero-output conv guard derives the window extents, not the input ones."""
    x = torch.randn(2, 4, 8, 8)
    conv = nn.Conv2d(4, 0, 3, stride=2, padding=1)
    module = build_quantized_module(
        conv, QuantScheme.INT8_STATIC_QDQ, stats=_stats(x, 3.0)
    )
    assert isinstance(module, StaticINT8QDQConv2d)
    # F.conv2d rejects a zero-output-channel weight, so the empty result is
    # synthesized: stride 2 / padding 1 on 8x8 halves to 4x4, matching the
    # arithmetic estimate_flops prices. No exception escapes.
    out = module.forward_chunked(x)
    assert out.shape == (2, 0, 4, 4)
    assert out.dtype is x.dtype
    # The FLOP estimate and the guard share the same window arithmetic.
    assert module.estimate_flops([tuple(x.shape)]) == 0.0


def test_conv2d_spatial_extent_covers_every_padding_spelling() -> None:
    """The shared conv window formula handles int and string padding."""
    assert quant_ops._conv2d_spatial_extent(8, 3, 1, "same", 1) == 8
    assert quant_ops._conv2d_spatial_extent(8, 3, 1, "valid", 1) == 6
    assert quant_ops._conv2d_spatial_extent(8, 3, 2, 1, 1) == 4
    assert quant_ops._conv2d_spatial_extent(8, 3, 1, 0, 2) == 4
    # An unrecognised spelling is unknown, not silently unpadded: "sam" would
    # otherwise be priced as if padding were 0 and yield 6 here.
    assert quant_ops._conv2d_spatial_extent(8, 3, 1, "sam", 1) is None


def test_conv2d_unknown_padding_prices_as_unknown() -> None:
    """A misspelled padding mode falls back to the conservative FLOP estimate."""
    x = torch.randn(2, 4, 8, 8)
    module = build_quantized_module(
        nn.Conv2d(4, 6, 3), QuantScheme.INT8_STATIC_QDQ, stats=_stats(x, 3.0)
    )
    assert isinstance(module, StaticINT8QDQConv2d)
    module.padding = "sam"  # type: ignore[assignment]
    assert module.estimate_flops([tuple(x.shape)]) == float(
        module.qweight.numel() * 64
    )

    half = quant_ops.HalfPrecisionConv2d(nn.Conv2d(4, 6, 3), QuantScheme.BF16)
    half.padding = "sam"  # type: ignore[assignment]
    assert half.estimate_flops([tuple(x.shape)]) == float(half.qweight.numel() * 64)


def test_chunked_conv2d_rejects_unknown_padding_for_zero_out_channels() -> None:
    """The zero-channel guard refuses to invent an extent it cannot derive."""
    x = torch.randn(2, 4, 8, 8)
    module = build_quantized_module(
        nn.Conv2d(4, 0, 3), QuantScheme.INT8_STATIC_QDQ, stats=_stats(x, 3.0)
    )
    assert isinstance(module, StaticINT8QDQConv2d)
    module.padding = "sam"  # type: ignore[assignment]
    with pytest.raises(ValueError, match="padding"):
        module.forward_chunked(x)


def test_chunked_grouped_conv2d_subchunks_within_group_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    # A full group (4 out x 4 in x 3 x 3 = 144 bytes/row) exceeds the 320-byte
    # budget, so the chunked path must dequantize at most 2 channels per step
    # instead of materializing the whole group.
    monkeypatch.setattr(quant_ops, "_DEQUANT_CHUNK_BYTES", 320)
    torch.manual_seed(80)
    conv = nn.Conv2d(8, 8, 3, padding=1, groups=2)
    x = torch.randn(2, 8, 8, 8)
    module = build_quantized_module(conv, QuantScheme.INT8_STATIC_QDQ, stats=_stats(x, 3.0))
    assert isinstance(module, StaticINT8QDQConv2d)

    calls: list[tuple[int, int]] = []
    real_chunked = quant_ops._chunked_conv2d

    def counting_chunked(x_, out_channels_, dequant_channels, *args, **kwargs):
        def counted(start: int, end: int):
            calls.append((start, end))
            return dequant_channels(start, end)

        return real_chunked(x_, out_channels_, counted, *args, **kwargs)

    monkeypatch.setattr(quant_ops, "_chunked_conv2d", counting_chunked)
    chunked = module.forward_chunked(x)

    rows = quant_ops._chunk_rows(4, 4 * 9, 4)
    assert rows == 2
    # Group 0 channels 0..3 and group 1 channels 4..7, each in 2-channel steps.
    assert calls == [(0, 2), (2, 4), (4, 6), (6, 8)]
    assert torch.allclose(module(x), chunked, atol=1e-6, rtol=1e-5)


def test_chunked_int8_construction_matches_full_quantization(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(quant_ops, "_DEQUANT_CHUNK_BYTES", 32)
    torch.manual_seed(79)
    lin = nn.Linear(16, 12)
    weight = lin.weight.detach().float()

    scales = (weight.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 127.0).squeeze(1)
    signed = torch.clamp(torch.round(weight / scales.unsqueeze(1)), -127, 127).to(torch.int8)
    asymmetric = torch.clamp(torch.round(weight / scales.unsqueeze(1)), -128, 127).to(torch.int8)

    dynamic = INT8DynamicLinear(lin)
    assert torch.equal(dynamic.qweight, signed)
    assert torch.equal(dynamic.scales, scales)

    weight_only = INT8WeightOnlyLinear(lin)
    assert torch.equal(weight_only.qweight, signed)
    assert torch.equal(weight_only.scales, scales.unsqueeze(1))

    static = StaticINT8QDQLinear(lin, stats=_stats(torch.randn(4, 16), 3.0))
    lin_pair = (weight[:, 0::2] + weight[:, 1::2]).abs().amax(dim=1)
    lin_qdq_scales = (
        torch.maximum(weight.abs().amax(dim=1), lin_pair).clamp(min=1e-8) / 127.0
    ).contiguous()
    lin_qdq_qw = torch.clamp(
        torch.round(weight / lin_qdq_scales.unsqueeze(1)), -127, 127
    ).to(torch.int8)
    assert torch.equal(static.qweight, lin_qdq_qw)
    assert torch.equal(static.w_scales, lin_qdq_scales)

    fp8 = FP8E4M3QDQLinear(lin, stats=_stats(torch.randn(4, 16), 3.0))
    fp8_scale = float(weight.abs().max().clamp(min=1e-8).item() / 448.0)
    fp8_reference = (weight / fp8_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    assert fp8.w_scale == fp8_scale
    assert torch.equal(fp8.qweight_fp8.float(), fp8_reference.float())

    conv = nn.Conv2d(4, 8, 2, bias=False)
    conv_weight = conv.weight.detach().float()
    conv_nchw = conv_weight.reshape(8, -1)
    conv_nhwc = conv_weight.permute(0, 2, 3, 1).contiguous()
    conv_nhwc_flat = conv_nhwc.reshape(8, -1)
    conv_tap = conv_nhwc.reshape(8 * 4, 4)
    conv_eff = torch.maximum(
        conv_nchw.abs().amax(dim=1),
        torch.maximum(
            (conv_nchw[:, 0::2] + conv_nchw[:, 1::2]).abs().amax(dim=1),
            torch.maximum(
                (conv_nhwc_flat[:, 0::2] + conv_nhwc_flat[:, 1::2]).abs().amax(dim=1),
                (conv_tap[:, 0::2] + conv_tap[:, 1::2]).abs().amax(dim=1).reshape(8, 4).amax(dim=1),
            ),
        ),
    )
    conv_scales = (conv_eff.clamp(min=1e-8) / 127.0).contiguous()
    conv_qw = (
        torch.clamp(torch.round(conv_weight / conv_scales.view(-1, 1, 1, 1)), -127, 127)
        .to(torch.int8)
        .contiguous()
    )
    conv_static = StaticINT8QDQConv2d(conv, stats=_stats(torch.randn(2, 4, 8, 8), 3.0))
    assert torch.equal(conv_static.qweight, conv_qw)
    assert torch.equal(conv_static.w_scales, conv_scales)

    int4_lin = nn.Linear(7, 4, bias=False)
    int4 = INT4GroupwiseLinear(int4_lin, group_size=3)
    int4_weight = F.pad(int4_lin.weight.detach().float(), (0, int4.padded_in - 7))
    int4_groups = int4_weight[:, : int4.num_groups * int4.group_size].view(
        4, int4.num_groups, int4.group_size
    )
    int4_scales = int4_groups.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 7.0
    int4_q = torch.clamp(torch.round(int4_groups / int4_scales), -8, 7).to(torch.int8)
    int4_flat = F.pad(
        int4_q.reshape(4, -1), (0, int4.padded_in - int4.num_groups * int4.group_size)
    )
    int4_u8 = (int4_flat + 8).to(torch.uint8)
    int4_packed = ((int4_u8[:, 0::2] & 0x0F) | ((int4_u8[:, 1::2] & 0x0F) << 4)).contiguous()
    assert torch.equal(int4.packed_weight, int4_packed)
    assert torch.equal(int4.scales, int4_scales.squeeze(-1).to(torch.float16))


def test_chunk_helpers_handle_zero_output_channels() -> None:
    empty = torch.empty(0, 4)
    assert quant_ops._chunk_rows(0, 4) == 1
    assert quant_ops._per_out_channel_absmax(empty).numel() == 0
    assert quant_ops._per_out_channel_qdq_weight_amax(empty).numel() == 0
    assert torch.equal(
        quant_ops._per_out_channel_qdq_weight_amax(torch.empty(4, 0)),
        torch.zeros(4),
    )
    assert torch.equal(
        quant_ops._max_adjacent_pair_abs_sum(torch.ones(3, 1)),
        torch.zeros(3),
    )
    assert quant_ops._quantize_per_out_channel(empty, torch.empty(0), -127, 127).shape == (0, 4)
    assert quant_ops._global_absmax(empty) == 0.0
    assert quant_ops._quantize_to_fp8(empty, 1.0).shape == (0, 4)


def test_qdq_weight_scales_prevent_vpmaddubsw_int16_saturation() -> None:
    """Static INT8 QDQ weights never saturate x86 AVX2 ``vpmaddubsw`` at ``u = 255``."""
    # Row 0: worst-case positive pairs; Row 1: worst-case negative pairs;
    # Row 2: alternating opposite-sign extremes (must keep full +-127 range);
    # Odd in_features=15 also exercises trailing unpadded element handling.
    lin = nn.Linear(15, 3, bias=False)
    with torch.no_grad():
        lin.weight[0].fill_(5.0)
        lin.weight[1].fill_(-5.0)
        lin.weight[2] = torch.tensor([10.0 if i % 2 == 0 else -10.0 for i in range(15)])
    qlin = StaticINT8QDQLinear(lin, stats=_stats(torch.randn(2, 15), 3.0))
    q_i32 = qlin.qweight.to(torch.int32)
    # Worst-case unsigned activation u = 255 in vpmaddubsw: 255 * (s[2k] + s[2k+1])
    lin_pairs = 255 * (q_i32[:, 0:14:2] + q_i32[:, 1:14:2])
    assert int(lin_pairs.max()) <= 32767
    assert int(lin_pairs.min()) >= -32768
    # Opposite-sign row keeps full 8-bit dynamic range without scale inflation.
    assert qlin.w_scales[2].item() == pytest.approx(10.0 / 127.0)
    assert int(q_i32[2].abs().max()) == 127

    # Single-feature Linear (K=1 -> even_cols=0) and 1x1 depthwise Conv (IC/g=1)
    lin_k1 = StaticINT8QDQLinear(nn.Linear(1, 4, bias=False))
    assert int(lin_k1.qweight.to(torch.int32).abs().max()) == 127
    dw_conv = StaticINT8QDQConv2d(nn.Conv2d(4, 4, kernel_size=1, groups=4, bias=False))
    assert int(dw_conv.qweight.to(torch.int32).abs().max()) == 127

    # RGB 3-channel Conv2d (odd IC=3): MlasConvSymPackW pairs (c0, c1) per spatial tap
    # even where flat NHWC im2col shifts alignment on odd taps.
    conv = nn.Conv2d(3, 2, kernel_size=3, padding=1, bias=False)
    with torch.no_grad():
        conv.weight[0].fill_(4.0)
        conv.weight[1].fill_(-4.0)
    qconv = StaticINT8QDQConv2d(conv, stats=_stats(torch.randn(1, 3, 8, 8), 2.0))
    cw = qconv.qweight.to(torch.int32)
    for mat in (
        cw.reshape(2, -1),
        cw.permute(0, 2, 3, 1).reshape(2, -1),
        cw.permute(0, 2, 3, 1).reshape(2 * 9, 3),
    ):
        even = (mat.shape[1] // 2) * 2
        pair_acc = 255 * (mat[:, 0:even:2] + mat[:, 1:even:2])
        assert int(pair_acc.max()) <= 32767
        assert int(pair_acc.min()) >= -32768


def test_chunked_quantized_forwards_restores_forwards_on_exception() -> None:
    """An exception mid-run must still restore every original class forward."""
    q = INT8WeightOnlyLinear(nn.Linear(4, 4))
    root = nn.Sequential()
    root.add_module("leaf", q)

    sentinel = torch.full((1, 4), 42.0)

    def fake_chunked(x: torch.Tensor) -> torch.Tensor:
        return sentinel

    q.forward_chunked = fake_chunked

    with pytest.raises(RuntimeError):
        with quant_ops.chunked_quantized_forwards(root) as yielded:
            assert yielded is root
            assert q.__dict__["forward"] is q.forward_chunked
            assert q(torch.zeros(1, 4)) is sentinel
            raise RuntimeError("evaluation failed mid-run")

    # The finally block deleted the injected entry, so the class forward,
    # not the chunked stand-in, serves calls after the context.
    assert "forward" not in q.__dict__
    assert q(torch.zeros(1, 4)) is not sentinel


def test_chunked_quantized_forwards_skips_non_markat_modules() -> None:
    """Classes defined outside markat.quantization.ops are never patched."""
    foreign_calls: list[torch.Tensor] = []

    class ForeignChunked(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            foreign_calls.append(x)
            return x + 1.0

        def forward_chunked(self, x: torch.Tensor) -> torch.Tensor:
            return x + 2.0

    foreign = ForeignChunked()
    q = INT8WeightOnlyLinear(nn.Linear(4, 4))
    root = nn.Sequential()
    root.add_module("foreign", foreign)
    root.add_module("leaf", q)

    with quant_ops.chunked_quantized_forwards(root):
        assert "forward" not in foreign.__dict__
        assert float(foreign(torch.zeros(1))) == 1.0
        assert "forward" in q.__dict__
    assert foreign_calls  # the foreign forward, never forward_chunked, served the call
    assert "forward" not in foreign.__dict__
    assert "forward" not in q.__dict__


def test_chunked_quantized_forwards_preserves_instance_forward_override() -> None:
    """An instance-level forward override wins over forward_chunked and survives the block."""
    q = INT8WeightOnlyLinear(nn.Linear(4, 4))
    root = nn.Sequential()
    root.add_module("leaf", q)
    calls: list[torch.Tensor] = []

    def override(x: torch.Tensor) -> torch.Tensor:
        calls.append(x)
        return torch.zeros(1, 4)

    q.forward = override  # instance attribute shadowing the class method

    with quant_ops.chunked_quantized_forwards(root):
        # The guard refuses to overwrite an existing instance forward.
        assert q.__dict__["forward"] is override
        q(torch.ones(1, 4))
    assert calls
    assert q.__dict__["forward"] is override


def test_chunked_quantized_forwards_processes_shared_leaf_once() -> None:
    """A leaf referenced from two parents is patched once, so exit never double-deletes."""
    q = INT8WeightOnlyLinear(nn.Linear(4, 4))
    root = nn.Sequential()
    root.add_module("first", q)
    root.add_module("second", q)

    sentinel = torch.full((1, 4), 7.0)

    def fake_chunked(x: torch.Tensor) -> torch.Tensor:
        return sentinel

    q.forward_chunked = fake_chunked

    with quant_ops.chunked_quantized_forwards(root):
        assert q.__dict__["forward"] is q.forward_chunked
        # Both Sequential slots route through the shared leaf's chunked path.
        assert root(torch.zeros(1, 4)) is sentinel
    # Patching twice would install two list entries and the second
    # restoration would raise KeyError; a clean exit proves dedup.
    assert "forward" not in q.__dict__


# ---------------------------------------------------------------------------
# CPU BF16 evaluation must never reach ATen's BF16 GEMM/Conv dispatch
# (STATUS_ILLEGAL_INSTRUCTION, 0xc000001d, on some Windows CI CPUs).
# ---------------------------------------------------------------------------


def _reference_bf16_linear(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None
) -> torch.Tensor:
    """FP32 contraction of BF16-rounded operands, output rounded to BF16."""
    rounded = lambda t: t.to(torch.bfloat16).to(torch.float32)  # noqa: E731
    out = F.linear(rounded(x), rounded(weight), None if bias is None else rounded(bias))
    return rounded(out)


def _forbid_bf16_kernels(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Replace ``F.linear``/``F.conv2d`` with wrappers that reject BF16 operands."""
    calls: list[str] = []
    real_linear, real_conv = F.linear, F.conv2d

    def guard(name: str, real):
        def wrapped(*args, **kwargs):
            for value in (*args, *kwargs.values()):
                if isinstance(value, torch.Tensor):
                    assert value.dtype is not torch.bfloat16, f"{name} received bfloat16"
            calls.append(name)
            return real(*args, **kwargs)

        return wrapped

    monkeypatch.setattr(F, "linear", guard("linear", real_linear))
    monkeypatch.setattr(F, "conv2d", guard("conv2d", real_conv))
    return calls


@pytest.mark.parametrize("bias", [True, False])
@pytest.mark.parametrize("in_dtype", [torch.float32, torch.bfloat16])
def test_bf16_linear_cpu_forward_never_dispatches_bf16_gemm(
    monkeypatch: pytest.MonkeyPatch, bias: bool, in_dtype: torch.dtype
) -> None:
    torch.manual_seed(60)
    lin = nn.Linear(48, 24, bias=bias)
    q = HalfPrecisionLinear(lin, scheme=QuantScheme.BF16)
    x = torch.randn(2, 5, 48).to(in_dtype)
    calls = _forbid_bf16_kernels(monkeypatch)

    out = q(x)

    assert calls == ["linear"]
    assert out.dtype is in_dtype
    expected = _reference_bf16_linear(x, q.qweight, q.bias).to(in_dtype)
    assert torch.equal(out, expected)
    _assert_close(lin(x.float()), out, min_cosine=0.99)


def test_bf16_linear_forward_chunked_matches_forward_in_blocks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(61)
    q = HalfPrecisionLinear(nn.Linear(32, 40), scheme=QuantScheme.BF16)
    x = torch.randn(3, 32)
    whole = q(x)
    # 32 inputs * 4 bytes = 128 B per row; a 512 B budget forces 4-row blocks.
    monkeypatch.setattr(quant_ops, "_DEQUANT_CHUNK_BYTES", 512)
    calls = _forbid_bf16_kernels(monkeypatch)

    chunked = q.forward_chunked(x)

    assert len(calls) == 10
    assert chunked.dtype is torch.float32
    assert torch.equal(chunked, whole)

    zero_rows = HalfPrecisionLinear(nn.Linear(32, 0), scheme=QuantScheme.BF16)
    assert zero_rows.forward_chunked(x).shape == (3, 0)


def test_bf16_conv2d_cpu_forward_never_dispatches_bf16_conv(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(62)
    conv = nn.Conv2d(8, 16, kernel_size=3, stride=2, padding=1)
    q = HalfPrecisionConv2d(conv, scheme=QuantScheme.BF16)
    x = torch.randn(2, 8, 12, 12)
    calls = _forbid_bf16_kernels(monkeypatch)

    out = q(x)

    assert calls == ["conv2d"]
    assert out.dtype is torch.float32
    rounded = lambda t: t.to(torch.bfloat16).to(torch.float32)  # noqa: E731
    expected = rounded(
        F.conv2d(
            rounded(x),
            rounded(q.qweight),
            rounded(q.bias),
            stride=q.stride,
            padding=q.padding,
            dilation=q.dilation,
            groups=q.groups,
        )
    )
    assert torch.equal(out, expected)
    _assert_close(conv(x), out, min_cosine=0.99)


@pytest.mark.parametrize("groups", [1, 4])
def test_bf16_conv2d_forward_chunked_matches_forward_in_blocks(
    monkeypatch: pytest.MonkeyPatch, groups: int
) -> None:
    torch.manual_seed(63)
    conv = nn.Conv2d(8, 16, kernel_size=3, padding=1, groups=groups, bias=False)
    q = HalfPrecisionConv2d(conv, scheme=QuantScheme.BF16)
    x = torch.randn(2, 8, 6, 6)
    whole = q(x)
    monkeypatch.setattr(quant_ops, "_DEQUANT_CHUNK_BYTES", 256)
    calls = _forbid_bf16_kernels(monkeypatch)

    chunked = q.forward_chunked(x)

    assert len(calls) > 1
    assert torch.equal(chunked, whole)


def test_bf16_zero_output_channels_keep_the_chunked_shape() -> None:
    conv = nn.Conv2d(4, 4, kernel_size=3, padding=1)
    q = HalfPrecisionConv2d(conv, scheme=QuantScheme.BF16)
    q.out_channels = 0
    q.qweight = q.qweight[:0]
    q.bias = None
    out = q.forward_chunked(torch.randn(1, 4, 5, 5))
    assert out.shape == (1, 0, 5, 5)
    assert out.dtype is torch.float32


@pytest.mark.parametrize("tracing_flag", ["compile", "jit_trace"])
def test_bf16_export_and_trace_paths_keep_native_bf16(
    monkeypatch: pytest.MonkeyPatch, tracing_flag: str
) -> None:
    """Export/trace keeps the BF16 graph; the stub means no native BF16 kernel runs."""
    seen: list[tuple[str, torch.dtype]] = []

    def record(name: str):
        def stub(x, weight, *args, **kwargs):
            seen.append((name, weight.dtype))
            return torch.zeros(1)

        return stub

    monkeypatch.setattr(F, "linear", record("linear"))
    monkeypatch.setattr(F, "conv2d", record("conv2d"))
    if tracing_flag == "compile":
        monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    else:
        monkeypatch.setattr(torch.jit, "is_tracing", lambda: True)

    lin = HalfPrecisionLinear(nn.Linear(4, 4), scheme=QuantScheme.BF16)
    conv = HalfPrecisionConv2d(nn.Conv2d(2, 2, 1), scheme=QuantScheme.BF16)
    lin(torch.randn(1, 4))
    lin.forward_chunked(torch.randn(1, 4))
    conv(torch.randn(1, 2, 3, 3))
    conv.forward_chunked(torch.randn(1, 2, 3, 3))

    assert seen == [
        ("linear", torch.bfloat16),
        ("linear", torch.bfloat16),
        ("conv2d", torch.bfloat16),
        ("conv2d", torch.bfloat16),
    ]


def test_fp16_forward_chunked_delegates_to_forward() -> None:
    torch.manual_seed(64)
    q = HalfPrecisionLinear(nn.Linear(16, 8), scheme=QuantScheme.FP16)
    conv = HalfPrecisionConv2d(nn.Conv2d(2, 4, 3), scheme=QuantScheme.FP16)
    x = torch.randn(2, 16)
    img = torch.randn(1, 2, 5, 5)
    assert torch.equal(q.forward_chunked(x), q(x))
    assert torch.equal(conv.forward_chunked(img), conv(img))


def test_bf16_planned_model_remains_torch_scriptable() -> None:
    """``torch.jit.script`` of a BF16-planned model must keep working.

    The eager emulation predicate uses runtime checks that TorchScript cannot
    represent (``type(x) is torch.Tensor`` raised ``builtin cannot be used as a
    value``); scripting is a supported ingestion surface, so a scripted BF16
    module must keep the native BF16 ``aten::linear`` in its module graph.
    """
    torch.manual_seed(77)
    lin = nn.Linear(16, 8)
    q = HalfPrecisionLinear(lin, scheme=QuantScheme.BF16)
    scripted = torch.jit.script(q)
    x = torch.randn(4, 16)
    with torch.no_grad():
        ref = q(x)
        out = scripted(x)
    torch.testing.assert_close(out, ref)
    # The scripted module's live branch is the native BF16 linear (scripted
    # execution happens on hosts where the native kernel is valid).
    assert "aten::linear" in str(scripted.graph)
