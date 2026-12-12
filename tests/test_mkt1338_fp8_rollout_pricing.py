"""MKT-1338: FP8 selection vs rollout SQNR floor and QDQ overhead pricing.

Fixture: a small residual velocity model rolled out 10 Euler steps from a
single calibration batch of initial states. Measured on this fixture
(pre-fix): per-layer FP8 SQNR estimates are 27-30 dB and the planner's
mixed selection predicts single-step SQNR 26.4 dB (measured 26.6 dB), but
its 10-step rollout SQNR is 13.7 dB -- activation ranges drift ~5x past
the single-batch calibration range and calibrated FP8 activations clip.
FP8 candidates are therefore priced at 20x isolated distortion (measured
rollout/single distortion-energy ratios: 12.5x FP8-all, 19.5x mixed
selection), and QDQ activation sweeps are priced in the roofline latency
from the exported ONNX census. No wall-clock assertions.
"""

from __future__ import annotations

import copy
import math
from collections import Counter

import onnx
import pytest
import torch
import torch.fx as fx
import torch.nn as nn

from markat.calibration.profiler import CalibrationProfiler
from markat.config import (
    HardwareProfile,
    QuantizationConfig,
    QuantScheme,
)
from markat.quantization.ops import _evaluate_quantized, build_quantized_module
from markat.quantization.planner import (
    _FP8_DISTORTION_INFLATION,
    _evaluate_layer_candidates,
    run_mixed_precision_quantization,
)
from markat.report import FidelityMetrics


class _Block(nn.Module):
    def __init__(self, d: int = 32, h: int = 64, gain: float = 2.2) -> None:
        super().__init__()
        self.fc1 = nn.Linear(d, h)
        self.fc2 = nn.Linear(h, d)
        with torch.no_grad():
            self.fc1.weight.mul_(gain)
            self.fc2.weight.mul_(gain)
        self.act = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.fc2(self.act(self.fc1(x)))


class _Velocity(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.b0 = _Block()
        self.b1 = _Block()
        self.b2 = _Block()
        self.head = nn.Linear(32, 32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.b2(self.b1(self.b0(x))))


def _fixture():
    torch.manual_seed(1338)
    model = _Velocity().eval()
    s0 = torch.randn(8, 32)
    return model, s0


def _rollout_states(model: nn.Module, s0: torch.Tensor, steps: int = 10) -> torch.Tensor:
    s = s0.clone()
    traj = [s.clone()]
    with torch.no_grad():
        for _ in range(steps):
            s = s + 0.1 * model(s)
            traj.append(s.clone())
    return torch.stack(traj)


def _sqnr(ref: torch.Tensor, approx: torch.Tensor) -> float:
    return FidelityMetrics.compute(
        ref.float().reshape(-1), approx.float().reshape(-1)
    ).sqnr_db


def _swap_all(model: nn.Module, scheme: QuantScheme, profile) -> nn.Module:
    swapped = copy.deepcopy(model)
    for name, sub in list(swapped.named_modules()):
        if type(sub) is nn.Linear:
            parent = (
                swapped.get_submodule(name.rsplit(".", 1)[0])
                if "." in name
                else swapped
            )
            setattr(
                parent,
                name.rsplit(".", 1)[-1],
                build_quantized_module(
                    sub, scheme, stats=profile.layer_stats.get(name)
                ),
            )
    return swapped


def _profile(model: nn.Module, s0: torch.Tensor):
    gm = fx.symbolic_trace(copy.deepcopy(model))
    return CalibrationProfiler().collect_layer_activations_and_sensitivity(
        gm, [(s0.clone(),)]
    )


def _planner_config() -> QuantizationConfig:
    return QuantizationConfig(
        candidate_schemes=[
            QuantScheme.FP32,
            QuantScheme.FP16,
            QuantScheme.FP8_E4M3_QDQ,
        ],
        min_weight_elements=0,
        protected_module_patterns=[],
        enable_smoothquant=False,
        verify_end_to_end=True,
        min_sqnr_db=26.0,
        max_relative_l2_error=0.05,
    )


def test_fixture_reproduces_rollout_divergence_class() -> None:
    model, s0 = _fixture()
    profile = _profile(model, s0)
    ref_traj = _rollout_states(model, s0)
    # Activation drift: rollout states leave the calibration range behind.
    assert float(ref_traj[-1].abs().max()) > 3.0 * float(
        profile.layer_stats["b0.fc1"].max_abs_activation
    )
    fp8_all = _swap_all(model, QuantScheme.FP8_E4M3_QDQ, profile)
    with torch.no_grad():
        single = _sqnr(model(s0), fp8_all(s0))
    rollout = _sqnr(ref_traj, _rollout_states(fp8_all, s0))
    # FP8-all is far below the 26 dB floor in rollout, and rollout is
    # materially worse than the single-step figure the planner verifies.
    assert rollout < 26.0
    assert single - rollout > 5.0
    fp16_all = _swap_all(model, QuantScheme.FP16, profile)
    assert _sqnr(ref_traj, _rollout_states(fp16_all, s0)) > 50.0


def test_fp8_distortion_inflation_matches_measured_rollout_ratio() -> None:
    model, s0 = _fixture()
    profile = _profile(model, s0)
    config = _planner_config()
    fp8_all = _swap_all(model, QuantScheme.FP8_E4M3_QDQ, profile)
    ref_traj = _rollout_states(model, s0)
    q_traj = _rollout_states(fp8_all, s0)
    with torch.no_grad():
        single_err = float((model(s0) - fp8_all(s0)).pow(2).sum()) / s0.shape[0]
    rollout_err = float((ref_traj[1:] - q_traj[1:]).pow(2).sum()) / (
        s0.shape[0] * 10
    )
    measured_ratio = rollout_err / single_err
    # Stated tolerance: the fixture ratio sits in [10, 20] and the adopted
    # inflation is conservative against it by less than 2x.
    assert 10.0 <= measured_ratio <= 20.0
    assert measured_ratio <= _FP8_DISTORTION_INFLATION <= 2.0 * measured_ratio

    # The planner's FP8 distortion is exactly the raw isolated distortion
    # (recomputed independently here) times the inflation factor, and its
    # reported SQNR drops by the same factor in dB.
    name = "b1.fc1"
    mod = dict(model.named_modules())[name]
    stats = profile.layer_stats[name]
    _, candidates = _evaluate_layer_candidates(name, mod, config, profile)
    cand = next(c for c in candidates if c.scheme == QuantScheme.FP8_E4M3_QDQ)
    raw_mod = build_quantized_module(mod, QuantScheme.FP8_E4M3_QDQ, stats=stats)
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
        raw_distortion * _FP8_DISTORTION_INFLATION, rel=1e-9
    )
    with torch.no_grad():
        ref_energy = float(mod(x_eval).float().pow(2).sum())
    raw_sqnr = 10.0 * math.log10(max(ref_energy, 1e-12) / err_energy)
    assert cand.sqnr_db == pytest.approx(
        raw_sqnr - 10.0 * math.log10(_FP8_DISTORTION_INFLATION), rel=1e-9
    )


def test_planner_no_longer_selects_fp8_on_rollout_fixture() -> None:
    model, s0 = _fixture()
    profile = _profile(model, s0)
    gm = fx.symbolic_trace(copy.deepcopy(model))
    qmap: dict = {}
    run_mixed_precision_quantization(
        gm,
        _planner_config(),
        profile=profile,
        verification_batches=[(s0.clone(),)],
        quantization_map=qmap,
    )
    schemes = {name: decision.scheme for name, decision in qmap.items()}
    # Pre-fix this selection carried FP8 on b0.fc2/b1.fc2/b2.fc2 with a
    # 13.7 dB rollout; priced at rollout distortion, FP16 wins everywhere.
    assert QuantScheme.FP8_E4M3_QDQ not in schemes.values()
    assert set(schemes.values()) == {QuantScheme.FP16}
    ref_traj = _rollout_states(model, s0)
    assert _sqnr(ref_traj, _rollout_states(gm, s0)) >= 26.0


def test_fp8_zero_error_candidate_is_not_inflated() -> None:
    lin = nn.Linear(16, 8, bias=False)
    with torch.no_grad():
        lin.weight.zero_()
    config = QuantizationConfig(
        candidate_schemes=[QuantScheme.FP32, QuantScheme.FP8_E4M3_QDQ],
        min_weight_elements=0,
        protected_module_patterns=[],
    )
    _, candidates = _evaluate_layer_candidates("proj", lin, config, profile=None)
    fp8 = next(c for c in candidates if c.scheme == QuantScheme.FP8_E4M3_QDQ)
    # Zero weights quantize exactly even after activation quantization:
    # 0 * inflation stays 0 and the SQNR ceiling is not decremented.
    assert fp8.distortion == 0.0
    assert fp8.sqnr_db == 120.0


def test_qdq_overhead_pricing_on_small_layer() -> None:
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
            QuantScheme.INT8_DYNAMIC,
            QuantScheme.INT8_WEIGHT_ONLY,
        ],
        min_weight_elements=0,
        protected_module_patterns=[],
    )
    _, candidates = _evaluate_layer_candidates(
        "proj", lin, config, profile=None, hardware=hardware
    )
    by_scheme = {c.scheme: c for c in candidates}
    # Fallback eval batch is (64, 16): in_elems=1024, out_elems=512.
    # FP8: Gemm flops 16384 + 5*1024 + 1*512 overhead flops; bytes
    # (128 weights + 8 scale) + (1024+512)*4 activations + 5632*4 overhead.
    expected_fp8 = max(
        (16384.0 + 5632.0) / 1e9, (136.0 + 6144.0 + 22528.0) / 1e6
    )
    assert by_scheme[QuantScheme.FP8_E4M3_QDQ].latency_ms == pytest.approx(
        expected_fp8, rel=1e-12
    )
    # On this small layer the QDQ sweeps dominate: FP8 prices slower than
    # FP16 and dynamic INT8 slower than plain FP32, while weight-only
    # (single folded Gemm, zero overhead passes) stays cheapest.
    assert (
        by_scheme[QuantScheme.FP8_E4M3_QDQ].latency_ms
        > by_scheme[QuantScheme.FP16].latency_ms
    )
    assert (
        by_scheme[QuantScheme.INT8_DYNAMIC].latency_ms
        > by_scheme[QuantScheme.FP32].latency_ms
        > by_scheme[QuantScheme.INT8_WEIGHT_ONLY].latency_ms
    )


def test_latency_mode_excludes_fp8_at_fp16_budget() -> None:
    torch.manual_seed(1338)
    lin = nn.Linear(16, 8, bias=False)
    hardware = HardwareProfile(
        name="fixture",
        peak_tflops_fp32=1.0,
        memory_bandwidth_gbps=1.0,
        kernel_launch_overhead_us=0.0,
    )
    base = QuantizationConfig(
        candidate_schemes=[
            QuantScheme.FP32,
            QuantScheme.FP16,
            QuantScheme.FP8_E4M3_QDQ,
        ],
        min_weight_elements=0,
        protected_module_patterns=[],
        enable_smoothquant=False,
        verify_end_to_end=False,
    )
    _, candidates = _evaluate_layer_candidates(
        "0", lin, base, profile=None, hardware=hardware
    )
    fp16 = next(c for c in candidates if c.scheme == QuantScheme.FP16)
    config = copy.deepcopy(base)
    config.planner_mode = "meet_latency_maximize_quality"
    config.max_latency_ms = fp16.latency_ms
    gm = fx.symbolic_trace(nn.Sequential(copy.deepcopy(lin)).eval())
    qmap: dict = {}
    run_mixed_precision_quantization(
        gm, config, quantization_map=qmap, hardware=hardware
    )
    # FP8 (with QDQ overhead priced) is latency-infeasible at FP16's
    # budget; FP32 remains feasible with zero distortion and wins.
    assert qmap["0"].scheme == QuantScheme.FP32


def test_onnx_census_pins_qdq_overhead_pass_counts(tmp_path) -> None:
    lin = nn.Linear(64, 64).eval()
    stats_x = torch.randn(4, 64)
    from markat.calibration.profiler import LayerActivationStats

    stats = LayerActivationStats(
        sample_inputs=stats_x,
        output_energy=1.0,
        max_abs_activation=float(stats_x.abs().max()),
        percentile_999_abs=float(stats_x.abs().flatten().quantile(0.999)),
    )
    expected = {
        QuantScheme.FP16: {"Cast": 2, "Gemm": 1},
        QuantScheme.FP8_E4M3_QDQ: {
            "Cast": 2,
            "Clip": 1,
            "Div": 1,
            "Gemm": 1,
            "Mul": 1,
        },
    }
    for scheme, census in expected.items():
        qm = build_quantized_module(lin, scheme, stats=stats)
        gm = fx.symbolic_trace(nn.Sequential(qm).eval())
        path = tmp_path / f"census_{scheme.value}.onnx"
        torch.onnx.export(gm, (torch.randn(2, 64),), str(path), opset_version=19)
        graph = onnx.load(str(path)).graph
        counts = Counter(node.op_type for node in graph.node)
        assert dict(sorted(counts.items())) == census
