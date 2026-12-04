"""Unit tests for quantized inference modules, packing, and scheme dispatch."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from markat.calibration.profiler import LayerActivationStats
from markat.config import QuantScheme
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
    if scheme == QuantScheme.FP16:
        out = q(x)
        assert out.dtype == torch.float32
        _assert_close(lin(x), out, min_cosine=0.999)
    else:
        # Do not execute a CPU BF16 GEMM. PyTorch's BF16 kernel dispatch traps
        # with STATUS_ILLEGAL_INSTRUCTION on some CI runner CPUs. The forward
        # implementation is dtype-agnostic and is exercised by the FP16 case.
        assert q.qweight.dtype is torch.bfloat16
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
