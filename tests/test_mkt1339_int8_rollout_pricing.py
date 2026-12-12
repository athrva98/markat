"""MKT-1339: INT8-static QDQ rollout distortion pricing (MKT-1338 residual).

Same fixture class as MKT-1338 (residual velocity model, gain 2.2, 10-step
Euler rollout, single-batch calibration; builders reused from
``test_mkt1338_fp8_rollout_pricing``). Measured on this fixture (pre-fix):
INT8-static single-step SQNR is ~31 dB but its 10-step rollout SQNR is
10.7 dB on the canonical seed -- rollout/single distortion-energy ratio
125.4x, vs FP8's 12.5x on the same seed. The difference is quantitative,
not qualitative: INT8-static's in-range error is far smaller (per-tensor
8-bit grid + per-channel weights, SQNR ~31 dB vs FP8 ~21 dB single-step)
while saturated rollout SQNR lands at the same ~11 dB, because its
per-tensor calibrated activation scale (``amax / 127``) and calibrated
output Q/DQ boundary clip drifted activations exactly as FP8's scale
does -- per-out-channel weight scales do not protect the activation clip.
Across seeds 1339/42/7/2024/123 the ratio measures 33.0x / 37.2x / 10.5x /
142.0x / 91.9x; oracle recalibration on the reference rollout states
recovers 34-64x of the rollout error, so calibration drift dominates and
compounding alone does not explain it. INT8-static candidates are
therefore priced at 150x isolated distortion -- conservative against
every measured seed, within 2x of the canonical measurement. Latency
pricing is unchanged (the 1338 (1, 2) QDQ overhead sweeps still apply);
only distortion moves. No wall-clock assertions.
"""

from __future__ import annotations

import copy
import math

import pytest
import torch
import torch.fx as fx
import torch.nn as nn

from markat.calibration.profiler import (
    CalibrationProfile,
    CalibrationProfiler,
    LayerActivationStats,
)
from markat.config import HardwareProfile, QuantizationConfig, QuantScheme
from markat.quantization.ops import _evaluate_quantized, build_quantized_module
from markat.quantization.planner import (
    _INT8_STATIC_DISTORTION_INFLATION,
    _evaluate_layer_candidates,
    run_mixed_precision_quantization,
)
from test_mkt1338_fp8_rollout_pricing import (
    _Velocity,
    _fixture,
    _profile,
    _rollout_states,
    _sqnr,
    _swap_all,
)


def _int8_planner_config() -> QuantizationConfig:
    return QuantizationConfig(
        candidate_schemes=[
            QuantScheme.FP32,
            QuantScheme.FP16,
            QuantScheme.INT8_STATIC_QDQ,
            QuantScheme.FP8_E4M3_QDQ,
        ],
        min_weight_elements=0,
        protected_module_patterns=[],
        enable_smoothquant=False,
        verify_end_to_end=True,
        min_sqnr_db=26.0,
        max_relative_l2_error=0.05,
    )


def _errors(model: nn.Module, quant: nn.Module, s0: torch.Tensor):
    ref_traj = _rollout_states(model, s0)
    q_traj = _rollout_states(quant, s0)
    with torch.no_grad():
        single_err = float((model(s0) - quant(s0)).pow(2).sum()) / s0.shape[0]
    rollout_err = float((ref_traj[1:] - q_traj[1:]).pow(2).sum()) / (
        s0.shape[0] * 10
    )
    return single_err, rollout_err, ref_traj


def _seeded_fixture(seed: int):
    torch.manual_seed(seed)
    model = _Velocity().eval()
    return model, torch.randn(8, 32)


def test_fixture_reproduces_int8_rollout_divergence_class() -> None:
    model, s0 = _fixture()
    profile = _profile(model, s0)
    ref_traj = _rollout_states(model, s0)
    # Same drift predicate as MKT-1338: rollout states leave calibration behind.
    assert float(ref_traj[-1].abs().max()) > 3.0 * float(
        profile.layer_stats["b0.fc1"].max_abs_activation
    )
    int8_all = _swap_all(model, QuantScheme.INT8_STATIC_QDQ, profile)
    with torch.no_grad():
        single = _sqnr(model(s0), int8_all(s0))
    rollout = _sqnr(ref_traj, _rollout_states(int8_all, s0))
    # INT8-static looks comfortably above the 26 dB floor single-step
    # (measured ~30.7 dB) but collapses in rollout (measured ~10.7 dB).
    assert single > 26.0
    assert rollout < 26.0
    assert single - rollout > 5.0
    fp16_all = _swap_all(model, QuantScheme.FP16, profile)
    assert _sqnr(ref_traj, _rollout_states(fp16_all, s0)) > 50.0


def test_int8_distortion_inflation_matches_measured_rollout_ratio() -> None:
    model, s0 = _fixture()
    profile = _profile(model, s0)
    config = _int8_planner_config()
    int8_all = _swap_all(model, QuantScheme.INT8_STATIC_QDQ, profile)
    single_err, rollout_err, _ = _errors(model, int8_all, s0)
    measured_ratio = rollout_err / single_err
    # Stated tolerance: the canonical-seed ratio measures 125.4x; the
    # adopted inflation is conservative against it by less than 2x.
    assert 80.0 <= measured_ratio <= 170.0
    assert (
        measured_ratio
        <= _INT8_STATIC_DISTORTION_INFLATION
        <= 2.0 * measured_ratio
    )

    # The planner's INT8 distortion is exactly the raw isolated distortion
    # (recomputed independently here) times the inflation factor, and its
    # reported SQNR drops by the same factor in dB.
    name = "b1.fc1"
    mod = dict(model.named_modules())[name]
    stats = profile.layer_stats[name]
    _, candidates = _evaluate_layer_candidates(name, mod, config, profile)
    cand = next(c for c in candidates if c.scheme == QuantScheme.INT8_STATIC_QDQ)
    raw_mod = build_quantized_module(mod, QuantScheme.INT8_STATIC_QDQ, stats=stats)
    x_eval = stats.sample_inputs
    with torch.no_grad():
        err_energy = float(
            (mod(x_eval).float() - _evaluate_quantized(raw_mod, x_eval).float())
            .pow(2)
            .sum()
        )
    raw_distortion = (
        err_energy
        * (1.0 / max(x_eval.shape[0], 1))
        * (stats.amplification_factor**2)
    )
    assert cand.distortion == pytest.approx(
        raw_distortion * _INT8_STATIC_DISTORTION_INFLATION, rel=1e-9
    )
    with torch.no_grad():
        ref_energy = float(mod(x_eval).float().pow(2).sum())
    raw_sqnr = 10.0 * math.log10(max(ref_energy, 1e-12) / err_energy)
    assert cand.sqnr_db == pytest.approx(
        raw_sqnr - 10.0 * math.log10(_INT8_STATIC_DISTORTION_INFLATION),
        rel=1e-9,
    )


def test_int8_rollout_ratio_multi_seed_and_oracle_decomposition() -> None:
    # Measured ratios: 1338:125.4, 1339:33.0, 42:37.2, 7:10.5, 2024:142.0,
    # 123:91.9.
    # Every seed is materially above 1 (the >=2x decision threshold) and
    # oracle recalibration on the reference rollout states recovers at
    # least 34x of the rollout error -- drift past calibration, not
    # compounding, is the mechanism -- so the adopted factor must cover
    # the worst seed.
    ratios: list[float] = []
    for seed in (1338, 1339, 42, 7, 2024, 123):
        model, s0 = _seeded_fixture(seed)
        profile = _profile(model, s0)
        ref_traj = _rollout_states(model, s0)
        int8_all = _swap_all(model, QuantScheme.INT8_STATIC_QDQ, profile)
        single_err, rollout_err, _ = _errors(model, int8_all, s0)
        ratio = rollout_err / single_err
        ratios.append(ratio)
        assert ratio >= 2.0, f"seed {seed}: ratio {ratio} not materially > 1"
        assert _sqnr(ref_traj, _rollout_states(int8_all, s0)) < 26.0

        oracle_gm = fx.symbolic_trace(copy.deepcopy(model))
        oracle_profile = CalibrationProfiler().collect_layer_activations_and_sensitivity(
            oracle_gm, [(ref_traj[i].clone(),) for i in range(1, 11)]
        )
        oracle_all = _swap_all(model, QuantScheme.INT8_STATIC_QDQ, oracle_profile)
        _, oracle_err, _ = _errors(model, oracle_all, s0)
        assert oracle_err <= rollout_err / 10.0, (
            f"seed {seed}: oracle recalibration recovered only "
            f"{rollout_err / max(oracle_err, 1e-30):.3f}x"
        )
    assert max(ratios) <= _INT8_STATIC_DISTORTION_INFLATION


def test_planner_no_longer_selects_int8_static_on_rollout_fixture() -> None:
    model, s0 = _fixture()
    profile = _profile(model, s0)
    gm = fx.symbolic_trace(copy.deepcopy(model))
    qmap: dict = {}
    run_mixed_precision_quantization(
        gm,
        _int8_planner_config(),
        profile=profile,
        verification_batches=[(s0.clone(),)],
        quantization_map=qmap,
    )
    schemes = {name: decision.scheme for name, decision in qmap.items()}
    # Pre-fix this selection was INT8-static on all 7 layers with a
    # 10.7 dB rollout; priced at rollout distortion (INT8 150x, FP8 20x
    # from MKT-1338), FP16 wins everywhere and INT8 < FP8 ordering is
    # preserved without either calibrated-clip scheme being selected.
    assert QuantScheme.INT8_STATIC_QDQ not in schemes.values()
    assert QuantScheme.FP8_E4M3_QDQ not in schemes.values()
    assert set(schemes.values()) == {QuantScheme.FP16}
    ref_traj = _rollout_states(model, s0)
    assert _sqnr(ref_traj, _rollout_states(gm, s0)) >= 26.0


def test_int8_latency_pricing_unchanged_by_distortion_inflation() -> None:
    # Inflation moves distortion only: INT8-static latency keeps the
    # MKT-1338 (1, 2) QDQ overhead pricing, strictly between FP16's
    # boundary casts and FP8's five activation sweeps on this layer.
    torch.manual_seed(1339)
    lin = nn.Linear(16, 8, bias=False)
    hardware = HardwareProfile(
        name="fixture",
        peak_tflops_fp32=1.0,
        memory_bandwidth_gbps=1.0,
        kernel_launch_overhead_us=0.0,
    )
    config = QuantizationConfig(
        candidate_schemes=[
            QuantScheme.FP32,
            QuantScheme.FP16,
            QuantScheme.FP8_E4M3_QDQ,
            QuantScheme.INT8_STATIC_QDQ,
        ],
        min_weight_elements=0,
        protected_module_patterns=[],
    )
    x = torch.randn(64, 16)
    stats = LayerActivationStats(
        sample_inputs=x,
        output_energy=1.0,
        max_abs_activation=float(x.abs().max()),
        percentile_999_abs=float(x.abs().flatten().quantile(0.999)),
    )
    profile = CalibrationProfile(layer_stats={"proj": stats})
    _, candidates = _evaluate_layer_candidates(
        "proj", lin, config, profile, hardware=hardware
    )
    by_scheme = {c.scheme: c for c in candidates}
    assert (
        by_scheme[QuantScheme.FP16].latency_ms
        < by_scheme[QuantScheme.INT8_STATIC_QDQ].latency_ms
        < by_scheme[QuantScheme.FP8_E4M3_QDQ].latency_ms
    )
    assert by_scheme[QuantScheme.INT8_STATIC_QDQ].distortion > 0.0


def test_int8_zero_error_candidate_is_not_inflated() -> None:
    torch.manual_seed(1339)
    lin = nn.Linear(16, 8, bias=False)
    with torch.no_grad():
        lin.weight.zero_()
    config = QuantizationConfig(
        candidate_schemes=[QuantScheme.FP32, QuantScheme.INT8_STATIC_QDQ],
        min_weight_elements=0,
        protected_module_patterns=[],
    )
    x = torch.randn(4, 16)
    stats = LayerActivationStats(
        sample_inputs=x,
        output_energy=1.0,
        max_abs_activation=float(x.abs().max()),
        percentile_999_abs=float(x.abs().flatten().quantile(0.999)),
    )
    profile = CalibrationProfile(layer_stats={"proj": stats})
    _, candidates = _evaluate_layer_candidates("proj", lin, config, profile)
    int8 = next(c for c in candidates if c.scheme == QuantScheme.INT8_STATIC_QDQ)
    # Zero weights quantize exactly even after activation quantization:
    # 0 * inflation stays 0 and the SQNR ceiling is not decremented.
    assert int8.distortion == 0.0
    assert int8.sqnr_db == 120.0
