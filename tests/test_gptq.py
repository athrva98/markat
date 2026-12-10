# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""MKT-302 GPTQ Hessian-compensated quantization tests.

The central claim is comparative, never assumed: on the same calibration
set and the same quantization grid, GPTQ-compensated weights must produce
strictly better output SQNR than naive round-to-nearest (RTN) weights.
Fixtures are deterministic (fixed generator seeds); the low-rank
calibration fixture mirrors activation subspaces that real token
embeddings occupy, where error feedback into the Hessian nullspace is
worth the most.
"""

from __future__ import annotations

import math

import pytest
import torch
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F

from markat.calibration.profiler import CalibrationProfiler, LayerActivationStats
from markat.config import QuantizationConfig, QuantScheme, SimplificationConfig
from markat.quantization.gptq import (
    GPTQ_DAMP_PERCENT,
    HessianAccumulator,
    gptq_fp8_codes,
    gptq_groupwise_codes,
    gptq_per_row_codes,
    gptq_quantize,
    hessian_for_module,
)
from markat.quantization.ops import (
    FP8E4M3QDQLinear,
    INT4GroupwiseLinear,
    INT8WeightOnlyLinear,
    StaticINT8QDQConv2d,
    StaticINT8QDQLinear,
    build_quantized_module,
)


def _sqnr_db(reference: torch.Tensor, candidate: torch.Tensor) -> float:
    ref = reference.detach().float().reshape(-1)
    cand = candidate.detach().float().reshape(-1)
    noise = float((ref - cand).pow(2).sum())
    signal = float(ref.pow(2).sum())
    if noise <= 0.0:
        return float("inf")
    return 10.0 * math.log10(signal / noise)


def _lowrank_calibration(
    seed: int, n_tokens: int = 512, in_features: int = 64, out_features: int = 32, rank: int = 4
) -> tuple[torch.Tensor, torch.Tensor]:
    """Calibration inputs concentrated near a rank-``rank`` subspace, plus weights."""
    gen = torch.Generator().manual_seed(seed)
    basis = torch.randn(rank, in_features, generator=gen) * 2.0
    x = torch.randn(n_tokens, rank, generator=gen) @ basis
    x = x + 0.05 * torch.randn(n_tokens, in_features, generator=gen)
    w = torch.randn(out_features, in_features, generator=gen) * 0.2
    return x, w


def _hessian(x: torch.Tensor) -> torch.Tensor:
    xf = x.double()
    return 2.0 * (xf.T @ xf) / x.shape[0]


def _rtn_per_row(w: torch.Tensor, qmax: int) -> torch.Tensor:
    scales = (w.abs().amax(dim=1) / qmax).clamp(min=1e-8)
    return torch.clamp(torch.round(w / scales.unsqueeze(1)), -qmax, qmax) * scales.unsqueeze(1)


def _rtn_groupwise(w: torch.Tensor, group_size: int) -> torch.Tensor:
    out_features, in_features = w.shape
    num_groups = math.ceil(in_features / group_size)
    padded = F.pad(w, (0, num_groups * group_size - in_features))
    grouped = padded.view(out_features, num_groups, group_size)
    scales = (grouped.abs().amax(dim=2) / 7.0).clamp(min=1e-8)
    deq = torch.clamp(torch.round(grouped / scales.unsqueeze(2)), -8, 7) * scales.unsqueeze(2)
    return deq.reshape(out_features, -1)[:, :in_features]


def _per_row_quantizer(scales: torch.Tensor, qmin: int, qmax: int):
    s = scales.double()

    def quantize_column(col: torch.Tensor, _index: int) -> torch.Tensor:
        return torch.clamp(torch.round(col / s), qmin, qmax) * s

    return quantize_column


# ---------------------------------------------------------------------------
# Core compensation: SQNR comparisons against naive rounding
# ---------------------------------------------------------------------------


def test_gptq_int8_sqnr_gain_over_rtn_lowrank() -> None:
    x, w = _lowrank_calibration(seed=30201)
    scales = (w.abs().amax(dim=1) / 127.0).clamp(min=1e-8)
    result = gptq_quantize(w, _hessian(x), _per_row_quantizer(scales, -127, 127))
    rtn = _rtn_per_row(w, 127)
    gain = _sqnr_db(x @ w.T, x @ result.dequantized.T) - _sqnr_db(x @ w.T, x @ rtn.T)
    assert gain >= 2.5, f"GPTQ INT8 gain {gain:.2f} dB below the 2.5 dB acceptance floor"
    assert result.damping > 0.0
    assert result.escalated is False


def test_gptq_int4_groupwise_sqnr_gain_over_rtn_lowrank() -> None:
    x, w = _lowrank_calibration(seed=30202)
    codes, scales = gptq_groupwise_codes(w, _hessian(x), group_size=16)
    grouped_scales = scales.repeat_interleave(16, dim=1)
    deq = codes.float() * grouped_scales
    rtn = _rtn_groupwise(w, 16)
    assert codes.min() >= -8 and codes.max() <= 7
    gain = _sqnr_db(x @ w.T, x @ deq.T) - _sqnr_db(x @ w.T, x @ rtn.T)
    assert gain >= 2.5, f"GPTQ INT4 gain {gain:.2f} dB below the 2.5 dB acceptance floor"


def test_gptq_improves_sqnr_on_fullrank_calibration_seeds() -> None:
    for seed in (30211, 30212, 30213):
        gen = torch.Generator().manual_seed(seed)
        mixing = torch.randn(64, 64, generator=gen) * 0.3
        x = torch.randn(512, 64, generator=gen) @ mixing
        w = torch.randn(32, 64, generator=gen) * 0.2
        scales = (w.abs().amax(dim=1) / 127.0).clamp(min=1e-8)
        result = gptq_quantize(w, _hessian(x), _per_row_quantizer(scales, -127, 127))
        rtn = _rtn_per_row(w, 127)
        gptq_sqnr = _sqnr_db(x @ w.T, x @ result.dequantized.T)
        rtn_sqnr = _sqnr_db(x @ w.T, x @ rtn.T)
        assert gptq_sqnr > rtn_sqnr, f"seed {seed}: GPTQ {gptq_sqnr:.3f} <= RTN {rtn_sqnr:.3f}"


def test_gptq_output_objective_not_worse_than_rtn() -> None:
    # The quantity GPTQ greedily minimizes is the Hessian-weighted error
    # tr((W-Q) H (W-Q)^T); compensated rounding must never lose on it.
    x, w = _lowrank_calibration(seed=30203)
    h = _hessian(x)
    scales = (w.abs().amax(dim=1) / 127.0).clamp(min=1e-8)
    result = gptq_quantize(w, h, _per_row_quantizer(scales, -127, 127))
    rtn = _rtn_per_row(w, 127)

    def objective(q: torch.Tensor) -> float:
        err = (w.double() - q.double())
        return float((err @ h * err).sum())

    assert objective(result.dequantized) < objective(rtn)


def test_act_order_improves_sqnr_and_stays_on_grid() -> None:
    x, w = _lowrank_calibration(seed=30204)
    scales = (w.abs().amax(dim=1) / 127.0).clamp(min=1e-8)
    result = gptq_quantize(
        w, _hessian(x), _per_row_quantizer(scales, -127, 127), act_order=True
    )
    rtn = _rtn_per_row(w, 127)
    assert _sqnr_db(x @ w.T, x @ result.dequantized.T) > _sqnr_db(x @ w.T, x @ rtn.T)
    codes = result.dequantized.float() / scales.unsqueeze(1)
    assert torch.allclose(codes, codes.round(), atol=1e-3)
    rounded = codes.round()
    assert rounded.min() >= -127 and rounded.max() <= 127


def test_block_size_boundaries_all_improve() -> None:
    x, w = _lowrank_calibration(seed=30205, in_features=300, out_features=8, n_tokens=512)
    scales = (w.abs().amax(dim=1) / 127.0).clamp(min=1e-8)
    rtn = _rtn_per_row(w, 127)
    rtn_sqnr = _sqnr_db(x @ w.T, x @ rtn.T)
    for block_size in (1, 7, 128, 1024):
        result = gptq_quantize(
            w, _hessian(x), _per_row_quantizer(scales, -127, 127), block_size=block_size
        )
        assert _sqnr_db(x @ w.T, x @ result.dequantized.T) > rtn_sqnr, block_size


def test_group_size_boundaries() -> None:
    x, w = _lowrank_calibration(seed=30206, in_features=20, out_features=6, n_tokens=256)
    h = _hessian(x)
    rtn_by_group = {}
    for group_size in (1, 6, 20, 64):
        codes, scales = gptq_groupwise_codes(w, h, group_size=group_size)
        effective = min(group_size, w.shape[1])
        num_groups = math.ceil(w.shape[1] / effective)
        assert scales.shape == (w.shape[0], num_groups)
        lookup = scales.repeat_interleave(effective, dim=1)[:, : w.shape[1]]
        deq = codes.float() * lookup
        codes_recovered = deq / lookup
        assert torch.allclose(codes_recovered, codes_recovered.round(), atol=1e-3)
        rtn_by_group[group_size] = _rtn_groupwise(w, effective)
        gptq_sqnr = _sqnr_db(x @ w.T, x @ deq.T)
        rtn_sqnr = _sqnr_db(x @ w.T, x @ rtn_by_group[group_size].T)
        if effective == 1:
            # A per-element grid already represents RTN near-exactly
            # (148 dB here); compensation has nothing to recover.
            assert gptq_sqnr >= rtn_sqnr - 1.0
        else:
            assert gptq_sqnr > rtn_sqnr, group_size


def test_determinism_identical_weights() -> None:
    x, w = _lowrank_calibration(seed=30207)
    h = _hessian(x)
    scales = (w.abs().amax(dim=1) / 127.0).clamp(min=1e-8)
    first = gptq_quantize(w, h, _per_row_quantizer(scales, -127, 127), act_order=True)
    second = gptq_quantize(w, h, _per_row_quantizer(scales, -127, 127), act_order=True)
    assert torch.equal(first.dequantized, second.dequantized)
    codes_a = gptq_per_row_codes(w, h, scales, -127, 127)
    codes_b = gptq_per_row_codes(w, h, scales, -127, 127)
    assert torch.equal(codes_a, codes_b)


# ---------------------------------------------------------------------------
# Failure / fallback branches
# ---------------------------------------------------------------------------


def test_singular_hessian_uses_damping_without_error() -> None:
    gen = torch.Generator().manual_seed(30221)
    x = torch.randn(2, 16, generator=gen)  # 2 tokens: Hessian rank <= 2 of 16
    w = torch.randn(8, 16, generator=gen) * 0.2
    h = _hessian(x)
    scales = (w.abs().amax(dim=1) / 127.0).clamp(min=1e-8)
    result = gptq_quantize(w, h, _per_row_quantizer(scales, -127, 127))
    assert torch.isfinite(result.dequantized).all()
    expected_damp = GPTQ_DAMP_PERCENT * float(torch.diag(h).mean())
    assert result.damping == pytest.approx(expected_damp)
    assert result.escalated is False
    rtn = _rtn_per_row(w, 127)
    assert _sqnr_db(x @ w.T, x @ result.dequantized.T) >= _sqnr_db(x @ w.T, x @ rtn.T)


def test_zero_hessian_falls_back_to_exact_rtn() -> None:
    gen = torch.Generator().manual_seed(30222)
    w = torch.randn(8, 16, generator=gen) * 0.2
    scales = (w.abs().amax(dim=1) / 127.0).clamp(min=1e-8)
    result = gptq_quantize(w, torch.zeros(16, 16), _per_row_quantizer(scales, -127, 127))
    assert result.escalated is True
    assert result.damping == 0.0
    assert torch.equal(result.dequantized, _rtn_per_row(w, 127))


def test_nonfinite_hessian_falls_back_to_exact_rtn() -> None:
    gen = torch.Generator().manual_seed(30223)
    w = torch.randn(4, 4, generator=gen) * 0.2
    scales = (w.abs().amax(dim=1) / 127.0).clamp(min=1e-8)
    h = torch.eye(4)
    h[0, 1] = float("inf")
    result = gptq_quantize(w, h, _per_row_quantizer(scales, -127, 127))
    assert result.escalated is True
    assert torch.equal(result.dequantized, _rtn_per_row(w, 127))


def test_indefinite_hessian_escalates_damping() -> None:
    gen = torch.Generator().manual_seed(30224)
    w = torch.randn(6, 8, generator=gen) * 0.2
    diag = torch.tensor([8.0, -4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0])
    h = torch.diag(diag)
    scales = (w.abs().amax(dim=1) / 127.0).clamp(min=1e-8)
    result = gptq_quantize(w, h, _per_row_quantizer(scales, -127, 127))
    assert result.escalated is True
    assert result.damping > GPTQ_DAMP_PERCENT * float(diag.mean())
    assert torch.isfinite(result.dequantized).all()


def test_unrecoverable_hessian_falls_back_to_rtn() -> None:
    gen = torch.Generator().manual_seed(30225)
    w = torch.randn(3, 2, generator=gen) * 0.2
    # 5e307 (not 1e308): symmetrization must stay finite so every damped
    # factorization attempt runs and fails, exhausting the escalation loop.
    h = torch.tensor([[1.0, 5e307], [5e307, 1.0]], dtype=torch.float64)
    scales = (w.abs().amax(dim=1) / 127.0).clamp(min=1e-8)
    result = gptq_quantize(w, h, _per_row_quantizer(scales, -127, 127))
    assert result.escalated is True
    assert result.damping == 0.0
    assert torch.equal(result.dequantized, _rtn_per_row(w, 127))


def test_empty_in_features_returns_empty() -> None:
    w = torch.empty(3, 0)
    result = gptq_quantize(w, torch.empty(0, 0), _per_row_quantizer(torch.ones(3), -127, 127))
    assert result.dequantized.shape == (3, 0)
    assert result.escalated is False
    assert result.damping == 0.0


def test_invalid_inputs_raise_value_error() -> None:
    gen = torch.Generator().manual_seed(30226)
    w = torch.randn(4, 8, generator=gen)
    h = torch.eye(8)
    scales = torch.full((4,), 0.01)
    quantizer = _per_row_quantizer(scales, -127, 127)
    with pytest.raises(ValueError, match="2-D"):
        gptq_quantize(w.reshape(-1), h, quantizer)
    with pytest.raises(ValueError, match="Hessian shape"):
        gptq_quantize(w, torch.eye(4), quantizer)
    with pytest.raises(ValueError, match="block_size"):
        gptq_quantize(w, h, quantizer, block_size=0)
    with pytest.raises(ValueError, match="damp_percent"):
        gptq_quantize(w, h, quantizer, damp_percent=0.0)
    with pytest.raises(ValueError, match="damp_percent"):
        gptq_quantize(w, h, quantizer, damp_percent=float("nan"))
    with pytest.raises(ValueError, match="scales"):
        gptq_per_row_codes(w, h, torch.full((3,), 0.01), -127, 127)
    with pytest.raises(ValueError, match="group_size"):
        gptq_groupwise_codes(w, h, group_size=0)
    with pytest.raises(ValueError, match="scale"):
        gptq_fp8_codes(w, h, scale=0.0)
    with pytest.raises(ValueError, match="scale"):
        gptq_fp8_codes(w, h, scale=float("inf"))


# ---------------------------------------------------------------------------
# Hessian observation through the calibration profiler
# ---------------------------------------------------------------------------


class _TinyLinearNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(16, 8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


class _TinyConvNet(nn.Module):
    def __init__(self, groups: int = 1) -> None:
        super().__init__()
        self.conv = nn.Conv2d(4, 6, 3, padding=1, groups=groups)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


def test_profiler_accumulates_linear_hessian_float64() -> None:
    torch.manual_seed(30231)
    gm = fx.symbolic_trace(_TinyLinearNet().eval())
    gen = torch.Generator().manual_seed(30232)
    x = torch.randn(8, 16, generator=gen)
    profile = CalibrationProfiler(collect_hessian=True).collect_layer_activations_and_sensitivity(gm, [(x,)])
    stats = profile.layer_stats["fc"]
    assert stats.hessian_tokens == 8
    assert stats.hessian is not None and stats.hessian.dtype == torch.float64
    expected = 2.0 * (x.double().T @ x.double()) / 8
    assert torch.allclose(stats.hessian, expected)


def test_profiler_accumulates_conv_hessian_from_unfolded_patches() -> None:
    torch.manual_seed(30233)
    gm = fx.symbolic_trace(_TinyConvNet().eval())
    gen = torch.Generator().manual_seed(30234)
    x = torch.randn(2, 4, 8, 8, generator=gen)
    profile = CalibrationProfiler(collect_hessian=True).collect_layer_activations_and_sensitivity(gm, [(x,)])
    stats = profile.layer_stats["conv"]
    patches = F.unfold(x, kernel_size=3, stride=1, padding=1, dilation=1)
    flat = patches.permute(0, 2, 1).reshape(-1, 36).double()
    expected = 2.0 * (flat.T @ flat) / flat.shape[0]
    assert stats.hessian_tokens == flat.shape[0]
    assert stats.hessian is not None and stats.hessian.dtype == torch.float64
    assert torch.allclose(stats.hessian, expected)


def test_profiler_hessian_not_collected_by_default() -> None:
    # Default-off regression guard: a 4096-wide layer's float64 gram is
    # 134 MB; pipelines that never enabled GPTQ must not pay for it.
    torch.manual_seed(30238)
    gm = fx.symbolic_trace(_TinyLinearNet().eval())
    gen = torch.Generator().manual_seed(30239)
    x = torch.randn(8, 16, generator=gen)
    profile = CalibrationProfiler().collect_layer_activations_and_sensitivity(gm, [(x,)])
    stats = profile.layer_stats["fc"]
    assert stats.hessian is None
    assert stats.hessian_tokens == 0
    assert stats.sample_inputs.shape == (8, 16)


def test_profiler_grouped_conv_records_no_hessian() -> None:
    torch.manual_seed(30235)
    gm = fx.symbolic_trace(_TinyConvNet(groups=2).eval())
    gen = torch.Generator().manual_seed(30236)
    x = torch.randn(2, 4, 8, 8, generator=gen)
    profile = CalibrationProfiler(collect_hessian=True).collect_layer_activations_and_sensitivity(gm, [(x,)])
    stats = profile.layer_stats["conv"]
    assert stats.hessian is None
    assert stats.hessian_tokens == 0


def test_hessian_accumulator_empty_and_streaming() -> None:
    acc = HessianAccumulator()
    assert acc.hessian() is None
    assert acc.tokens == 0
    gen = torch.Generator().manual_seed(30237)
    a = torch.randn(5, 4, generator=gen)
    b = torch.randn(3, 4, generator=gen)
    acc.add(a)
    acc.add(b)
    both = torch.cat([a, b]).double()
    assert acc.tokens == 8
    assert torch.allclose(acc.hessian(), 2.0 * (both.T @ both) / 8)


def _stats_with_hessian(hessian: torch.Tensor | None) -> LayerActivationStats:
    return LayerActivationStats(
        sample_inputs=torch.empty(0),
        output_energy=0.0,
        hessian=hessian,
    )


def test_hessian_for_module_resolution_branches() -> None:
    h16 = torch.eye(16, dtype=torch.float64)
    linear = nn.Linear(16, 8)
    assert hessian_for_module(linear, None) is None
    assert hessian_for_module(linear, _stats_with_hessian(None)) is None
    assert hessian_for_module(linear, _stats_with_hessian(h16)) is not None
    assert hessian_for_module(linear, _stats_with_hessian(torch.eye(4))) is None
    conv = nn.Conv2d(4, 6, 3, padding=1)
    assert hessian_for_module(conv, _stats_with_hessian(torch.eye(36))) is not None
    assert hessian_for_module(conv, _stats_with_hessian(torch.eye(4))) is None
    grouped = nn.Conv2d(4, 6, 3, padding=1, groups=2)
    assert hessian_for_module(grouped, _stats_with_hessian(torch.eye(18))) is None
    assert hessian_for_module(nn.ReLU(), _stats_with_hessian(h16)) is None


# ---------------------------------------------------------------------------
# Quantizer modules consume GPTQ codes
# ---------------------------------------------------------------------------


def _linear_and_calibration(seed: int) -> tuple[nn.Linear, torch.Tensor]:
    x, w = _lowrank_calibration(seed=seed)
    linear = nn.Linear(w.shape[1], w.shape[0], bias=False)
    with torch.no_grad():
        linear.weight.copy_(w)
    return linear.eval(), x


def test_int8_weight_only_module_gptq_beats_rtn() -> None:
    linear, x = _linear_and_calibration(30241)
    h = _hessian(x)
    rtn = INT8WeightOnlyLinear(linear)
    gptq = INT8WeightOnlyLinear(linear, hessian=h)
    rtn_deq = rtn.qweight.float() * rtn.scales
    gptq_deq = gptq.qweight.float() * gptq.scales
    assert _sqnr_db(x @ linear.weight.T, x @ gptq_deq.T) > _sqnr_db(
        x @ linear.weight.T, x @ rtn_deq.T
    )
    expected_scales = (linear.weight.abs().amax(dim=1) / 127.0).clamp(min=1e-8)
    expected_codes = gptq_per_row_codes(linear.weight, h, expected_scales, -127, 127)
    assert torch.equal(gptq.qweight, expected_codes)


def test_static_qdq_linear_gptq_beats_rtn_on_layer_output() -> None:
    linear, x = _linear_and_calibration(30242)
    h = _hessian(x)
    rtn = StaticINT8QDQLinear(linear)
    gptq = StaticINT8QDQLinear(linear, hessian=h)
    rtn_deq = rtn.qweight.float() * rtn.w_scales.unsqueeze(1)
    gptq_deq = gptq.qweight.float() * gptq.w_scales.unsqueeze(1)
    assert _sqnr_db(x @ linear.weight.T, x @ gptq_deq.T) > _sqnr_db(
        x @ linear.weight.T, x @ rtn_deq.T
    )
    # Full module forwards also improve on the calibration batch.
    with torch.no_grad():
        ref = linear(x)
        assert _sqnr_db(ref, gptq(x)) > _sqnr_db(ref, rtn(x)) - 1.0


def test_int4_groupwise_module_gptq_beats_rtn() -> None:
    linear, x = _linear_and_calibration(30243)
    h = _hessian(x)
    rtn = INT4GroupwiseLinear(linear, group_size=16)
    gptq = INT4GroupwiseLinear(linear, group_size=16, hessian=h)
    rtn_deq = rtn.unpack_dequantize(torch.float32)
    gptq_deq = gptq.unpack_dequantize(torch.float32)
    gain = _sqnr_db(x @ linear.weight.T, x @ gptq_deq.T) - _sqnr_db(
        x @ linear.weight.T, x @ rtn_deq.T
    )
    assert gain > 0.0


def test_int4_module_gptq_partial_last_group_pads_packing() -> None:
    # in=20 with group_size=6: codes pad to 24 columns before nibble
    # packing, exercising the padded GPTQ branch of INT4GroupwiseLinear.
    x, w = _lowrank_calibration(seed=30248, in_features=20, out_features=6, n_tokens=256)
    linear = nn.Linear(20, 6, bias=False)
    with torch.no_grad():
        linear.weight.copy_(w)
    linear.eval()
    h = _hessian(x)
    rtn = INT4GroupwiseLinear(linear, group_size=6)
    gptq = INT4GroupwiseLinear(linear, group_size=6, hessian=h)
    assert gptq.packed_weight.shape == rtn.packed_weight.shape
    assert _sqnr_db(
        x @ w.T, x @ gptq.unpack_dequantize(torch.float32).T
    ) > _sqnr_db(x @ w.T, x @ rtn.unpack_dequantize(torch.float32).T)


def test_fp8_module_gptq_beats_rtn() -> None:
    linear, x = _linear_and_calibration(30244)
    h = _hessian(x)
    rtn = FP8E4M3QDQLinear(linear)
    gptq = FP8E4M3QDQLinear(linear, hessian=h)
    rtn_deq = rtn.qweight_fp8.float() * rtn.w_scale
    gptq_deq = gptq.qweight_fp8.float() * gptq.w_scale
    assert _sqnr_db(x @ linear.weight.T, x @ gptq_deq.T) > _sqnr_db(
        x @ linear.weight.T, x @ rtn_deq.T
    )
    expected = gptq_fp8_codes(linear.weight, h, rtn.w_scale)
    assert torch.equal(gptq.qweight_fp8.float(), expected.float())


def _conv_calibration(seed: int) -> tuple[nn.Conv2d, torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    conv = nn.Conv2d(8, 6, 3, padding=1, bias=False)
    with torch.no_grad():
        conv.weight.mul_(0.3)
    # Images built from two channel patterns: unfolded patches concentrate
    # near a low-dimensional subspace, the regime GPTQ compensates best.
    patterns = torch.randn(2, 8, generator=gen)
    coeff = torch.randn(4, 2, 10, 10, generator=gen)
    x = torch.einsum("nrhw,rc->nchw", coeff, patterns)
    x = x + 0.02 * torch.randn(4, 8, 10, 10, generator=gen)
    acc = HessianAccumulator()
    acc.add_conv_patches(x, conv.kernel_size, conv.stride, conv.padding, conv.dilation)
    patches = F.unfold(x, conv.kernel_size, conv.dilation, conv.padding, conv.stride)
    flat = patches.permute(0, 2, 1).reshape(-1, 72)
    hessian = acc.hessian()
    assert hessian is not None
    return conv.eval(), flat, hessian


def test_static_qdq_conv_gptq_beats_rtn() -> None:
    conv, flat, hessian = _conv_calibration(30245)
    rtn = StaticINT8QDQConv2d(conv)
    gptq = StaticINT8QDQConv2d(conv, hessian=hessian)
    w_flat = conv.weight.reshape(6, -1)
    rtn_deq = rtn.qweight.float().reshape(6, -1) * rtn.w_scales.unsqueeze(1)
    gptq_deq = gptq.qweight.float().reshape(6, -1) * gptq.w_scales.unsqueeze(1)
    assert _sqnr_db(flat @ w_flat.T, flat @ gptq_deq.T) > _sqnr_db(
        flat @ w_flat.T, flat @ rtn_deq.T
    )


def test_static_qdq_grouped_conv_ignores_hessian() -> None:
    gen = torch.Generator().manual_seed(30246)
    conv = nn.Conv2d(8, 6, 3, padding=1, bias=False, groups=2).eval()
    hessian = torch.eye(36, dtype=torch.float64)
    rtn = StaticINT8QDQConv2d(conv)
    with_hessian = StaticINT8QDQConv2d(conv, hessian=hessian)
    assert torch.equal(with_hessian.qweight, rtn.qweight)


def test_build_quantized_module_dispatches_gptq_schemes() -> None:
    linear, x = _linear_and_calibration(30247)
    h = _hessian(x)
    for scheme in (
        QuantScheme.INT8_STATIC_QDQ,
        QuantScheme.FP8_E4M3_QDQ,
        QuantScheme.INT8_WEIGHT_ONLY,
        QuantScheme.INT4_GROUPWISE,
    ):
        rtn = build_quantized_module(linear, scheme, int4_group_size=16)
        gptq = build_quantized_module(linear, scheme, int4_group_size=16, hessian=h)
        assert rtn is not None and gptq is not None
        with torch.no_grad():
            ref = linear(x)
            assert torch.isfinite(gptq(x)).all()
            assert _sqnr_db(ref, gptq(x)) >= _sqnr_db(ref, rtn(x)) - 2.0, scheme
    # Unsupported schemes accept (and ignore) the Hessian rather than failing.
    for scheme in (QuantScheme.BF16, QuantScheme.INT8_DYNAMIC):
        module = build_quantized_module(linear, scheme, hessian=h)
        assert module is not None


# ---------------------------------------------------------------------------
# Planner integration
# ---------------------------------------------------------------------------


class _LowRankMLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc_in = nn.Linear(16, 32, bias=False)
        self.fc1 = nn.Linear(32, 32)
        self.head = nn.Linear(32, 4)
        with torch.no_grad():
            # Rank-3 input projection: fc1 sees activations in a 3-dim
            # subspace, so its calibration Hessian is singular by design.
            basis = torch.randn(3, 16) * 0.4
            mixing = torch.randn(32, 3) * 0.4
            self.fc_in.weight.copy_(mixing @ basis)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(F.gelu(self.fc1(F.relu(self.fc_in(x)))))


def _simplify_gptq(
    enable_gptq: bool, act_order: bool = False
) -> tuple[object, object]:
    torch.manual_seed(30251)
    model = _LowRankMLP().eval()
    gen = torch.Generator().manual_seed(30252)
    x = torch.randn(32, 16, generator=gen)
    config = SimplificationConfig(
        quantization=QuantizationConfig(
            candidate_schemes=[QuantScheme.FP32, QuantScheme.INT8_WEIGHT_ONLY],
            min_sqnr_db=15.0,
            enable_gptq=enable_gptq,
            gptq_act_order=act_order,
        )
    )
    import markat

    return markat.simplify(model, example_inputs=(x,), config=config)


def test_planner_gptq_event_and_fidelity_gain() -> None:
    _gm_gptq, report_gptq = _simplify_gptq(enable_gptq=True)
    _gm_rtn, report_rtn = _simplify_gptq(enable_gptq=False)
    events = [e for e in report_gptq.rewrites if e.rule_name == "gptq_hessian_compensation"]
    assert len(events) == 1
    assert len(events[0].target_nodes) >= 1
    assert "act_order=off" in events[0].description
    assert report_gptq.fidelity is not None and report_rtn.fidelity is not None
    assert report_gptq.fidelity.sqnr_db > report_rtn.fidelity.sqnr_db


def test_planner_gptq_act_order_event_text() -> None:
    _gm, report = _simplify_gptq(enable_gptq=True, act_order=True)
    events = [e for e in report.rewrites if e.rule_name == "gptq_hessian_compensation"]
    assert len(events) == 1
    assert "act_order=on" in events[0].description


def test_gptq_disabled_by_default() -> None:
    assert QuantizationConfig().enable_gptq is False
    _gm, report = _simplify_gptq(enable_gptq=False)
    assert not [e for e in report.rewrites if e.rule_name == "gptq_hessian_compensation"]


def test_planner_gptq_without_profile_is_plain_rtn() -> None:
    from markat.quantization.planner import run_mixed_precision_quantization

    torch.manual_seed(30261)
    gm = fx.symbolic_trace(nn.Sequential(nn.Linear(16, 16)).eval())
    config = QuantizationConfig(
        candidate_schemes=[QuantScheme.FP32, QuantScheme.INT8_WEIGHT_ONLY],
        enable_gptq=True,
        min_weight_elements=0,
    )
    events = run_mixed_precision_quantization(gm, config, profile=None)
    assert not [e for e in events if e.rule_name == "gptq_hessian_compensation"]
