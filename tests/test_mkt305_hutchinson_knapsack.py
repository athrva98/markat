"""MKT-305: Hutchinson task-Jacobian trace estimator and dual-mode knapsack.

All assertions are on deterministic cost-model observables (roofline latency
in ms derived from the declared ``HardwareProfile`` peaks, estimated
distortion) -- never on a wall clock.
"""

from __future__ import annotations

import itertools
import math

import pytest
import torch
import torch.fx as fx
import torch.nn as nn

import markat
from markat.backends.profiles import TargetBackendProfile
from markat.calibration.profiler import (
    CalibrationProfiler,
    estimate_hutchinson_trace,
)
from markat.config import (
    AlgebraicConfig,
    HardwareProfile,
    QuantizationConfig,
    QuantScheme,
    SimplificationConfig,
    StructuralConfig,
)
from markat.quantization.planner import (
    _CandidateEval,
    _evaluate_layer_candidates,
    _solve_multiple_choice_knapsack,
    run_mixed_precision_quantization,
)


def _diag_gm() -> fx.GraphModule:
    identity = nn.Linear(4, 4, bias=False)
    diag = nn.Linear(4, 4, bias=False)
    with torch.no_grad():
        identity.weight.copy_(torch.eye(4))
        diag.weight.copy_(torch.diag(torch.tensor([1.0, 2.0, 3.0, 4.0])))
    return fx.symbolic_trace(nn.Sequential(identity, diag).eval())


def test_hutchinson_helper_diagonal_exact_and_weighted() -> None:
    mat = torch.diag(torch.tensor([1.0, 2.0, 3.0, 4.0]))
    def fn(v):
        return mat @ v.reshape(-1)
    est = estimate_hutchinson_trace(fn, (4,), num_probes=8, seed=123)
    # Diagonal Jacobian: every Rademacher probe is exact, Tr(J^T J) = 30.
    assert est == pytest.approx(30.0, rel=1e-6)
    weighted = estimate_hutchinson_trace(
        fn, (4,), num_probes=8, seed=999, channel_weights=[1.0, 0.0, 2.0, 0.0]
    )
    # W = diag(w^2) = diag(1, 0, 4, 0): Tr(J^T W J) = 1*1 + 4*9 = 37.
    assert weighted == pytest.approx(37.0, rel=1e-6)


def test_hutchinson_helper_matches_analytic_trace_within_variance_bound() -> None:
    mat = torch.tensor(
        [
            [1.0, 2.0, 0.0, -1.0, 0.5, 0.0],
            [0.0, 1.0, 3.0, 0.0, -2.0, 1.0],
            [2.0, 0.0, -1.0, 1.0, 0.0, 0.25],
            [0.5, -0.5, 0.0, 2.0, 1.0, -1.0],
            [0.0, 0.0, 1.5, 0.0, -0.5, 2.0],
        ]
    )
    gram = mat.T @ mat
    analytic = float(gram.trace())
    # Exact Rademacher variance of v^T A v for symmetric A:
    # Var = 4 * sum_{i<j} A_ij^2; the K-probe mean has SE = sqrt(Var / K).
    upper = torch.triu(gram, diagonal=1)
    var_single = 4.0 * float((upper * upper).sum())
    num_probes = 64
    bound = 6.0 * math.sqrt(var_single / num_probes)
    def fn(v):
        return mat @ v.reshape(-1)

    est_a = estimate_hutchinson_trace(fn, (6,), num_probes=num_probes, seed=7)
    est_b = estimate_hutchinson_trace(fn, (6,), num_probes=num_probes, seed=8)
    assert abs(est_a - analytic) <= bound
    assert abs(est_b - analytic) <= bound
    assert est_a != est_b
    # Same seed -> bit-identical estimate.
    assert estimate_hutchinson_trace(fn, (6,), num_probes=num_probes, seed=7) == est_a


def test_hutchinson_helper_rejects_invalid_probes_and_weight_length() -> None:
    def fn(v):
        return v.reshape(-1)
    with pytest.raises(ValueError, match="num_probes"):
        estimate_hutchinson_trace(fn, (4,), num_probes=0)
    with pytest.raises(ValueError, match="channel_weights"):
        estimate_hutchinson_trace(fn, (4,), channel_weights=[1.0, 2.0])


def test_profiler_diagonal_downstream_sensitivity_is_exact() -> None:
    torch.manual_seed(300)
    gm = _diag_gm()
    batches = [(torch.randn(3, 4),)]
    profile = CalibrationProfiler(sensitivity_estimator="hutchinson")
    profile = profile.collect_layer_activations_and_sensitivity(gm, batches)

    first = profile.layer_stats["0"]
    # J = diag(1,2,3,4) from h_0 to y: Omega = Tr(J^T J)/d_h = 30/4 = 7.5.
    assert first.task_jacobian_trace == pytest.approx(7.5, rel=2e-3)
    assert first.amplification_factor == pytest.approx(math.sqrt(7.5), rel=2e-3)
    last = profile.layer_stats["1"]
    # Final layer: J = I on a (3, 4) output, Omega = Tr/d_h = 12/12 = 1.
    assert last.task_jacobian_trace == pytest.approx(1.0, rel=2e-3)
    assert last.amplification_factor == pytest.approx(1.0, rel=2e-3)


def test_profiler_weighted_task_channels() -> None:
    torch.manual_seed(301)
    gm = _diag_gm()
    batches = [(torch.randn(3, 4),)]
    profile = CalibrationProfiler(sensitivity_estimator="hutchinson")
    profile = profile.collect_layer_activations_and_sensitivity(
        gm, batches, output_channel_weights=[0.0, 1.0, 0.0, 0.0]
    )
    first = profile.layer_stats["0"]
    # W keeps only channel 1: Tr = ||row_1(J)||^2 = 4, Omega = 4/4 = 1.
    assert first.task_jacobian_trace == pytest.approx(1.0, rel=2e-3)
    assert first.amplification_factor == pytest.approx(1.0, rel=2e-3)
    last = profile.layer_stats["1"]
    # J = I, W keeps one of four channels: Omega = 3/12 = 0.25.
    assert last.task_jacobian_trace == pytest.approx(0.25, rel=2e-3)
    assert last.amplification_factor == pytest.approx(0.5, rel=2e-3)


def test_profiler_hutchinson_seeded_reproducibility_and_validation() -> None:
    torch.manual_seed(302)
    model = nn.Sequential(nn.Linear(6, 6, bias=False), nn.Linear(6, 4, bias=False)).eval()
    gm = fx.symbolic_trace(model)
    batches = [(torch.randn(3, 6),)]

    prof_a = CalibrationProfiler(sensitivity_estimator="hutchinson").collect_layer_activations_and_sensitivity(gm, batches)
    prof_b = CalibrationProfiler(sensitivity_estimator="hutchinson").collect_layer_activations_and_sensitivity(gm, batches)
    assert prof_a.layer_stats["0"].task_jacobian_trace == (
        prof_b.layer_stats["0"].task_jacobian_trace
    )
    assert prof_a.layer_stats["0"].amplification_factor == (
        prof_b.layer_stats["0"].amplification_factor
    )

    prof_c = CalibrationProfiler(sensitivity_estimator="hutchinson", hutchinson_seed=999).collect_layer_activations_and_sensitivity(
        gm, batches
    )
    assert prof_c.layer_stats["0"].task_jacobian_trace != (
        prof_a.layer_stats["0"].task_jacobian_trace
    )

    single = CalibrationProfiler(sensitivity_estimator="hutchinson", hutchinson_probes=1).collect_layer_activations_and_sensitivity(
        gm, batches
    )
    assert single.layer_stats["0"].task_jacobian_trace > 0.0

    with pytest.raises(ValueError, match="hutchinson_probes"):
        CalibrationProfiler(hutchinson_probes=0)
    with pytest.raises(ValueError, match="sensitivity_estimator"):
        CalibrationProfiler(sensitivity_estimator="bogus")


def test_profiler_default_legacy_estimator_unchanged() -> None:
    # Default estimator is the legacy single Gaussian draw (seed 1337):
    # on the diagonal fixture its amp is the analytic ratio for that draw,
    # and no Hutchinson trace is recorded.
    torch.manual_seed(305)
    gm = _diag_gm()
    batches = [(torch.randn(3, 4),)]
    profile = CalibrationProfiler().collect_layer_activations_and_sensitivity(gm, batches)
    gen = torch.Generator(device="cpu").manual_seed(1337)
    draw = torch.randn((3, 4), generator=gen, dtype=torch.float32)
    scales = torch.tensor([1.0, 2.0, 3.0, 4.0])
    expected_amp = math.sqrt(
        float((draw * scales).pow(2).sum()) / float(draw.pow(2).sum())
    )
    assert profile.layer_stats["0"].amplification_factor == pytest.approx(
        expected_amp, rel=2e-3
    )
    assert profile.layer_stats["0"].task_jacobian_trace == 0.0


def test_profiler_sensitivity_non_tensor_probe_falls_back() -> None:
    torch.manual_seed(303)
    mod = nn.Linear(8, 8)
    gm = fx.symbolic_trace(nn.Sequential(mod).eval())
    batches = [(torch.randn(2, 8),) for _ in range(2)]
    original_forward = mod.forward
    calls = {"n": 0}

    def flaky(x: torch.Tensor):
        calls["n"] += 1
        if calls["n"] > len(batches):
            return None
        return original_forward(x)

    mod.forward = flaky  # type: ignore[method-assign]
    profile = CalibrationProfiler(sensitivity_estimator="hutchinson")
    profile = profile.collect_layer_activations_and_sensitivity(gm, batches)
    assert profile.layer_stats["0"].amplification_factor == 1.0
    assert profile.layer_stats["0"].task_jacobian_trace == 0.0


def test_profiler_sensitivity_hook_bypass_falls_back() -> None:
    torch.manual_seed(304)
    mod = nn.Linear(8, 8)
    gm = fx.symbolic_trace(nn.Sequential(mod).eval())
    batches = [(torch.randn(2, 8),) for _ in range(2)]
    original_forward = mod.forward
    calls = {"n": 0}

    def flaky(x: torch.Tensor) -> torch.Tensor:
        calls["n"] += 1
        if calls["n"] > len(batches):
            # No forward hook fires on the probe runs.
            mod._forward_hooks.clear()
        return original_forward(x)

    mod.forward = flaky  # type: ignore[method-assign]
    profile = CalibrationProfiler(sensitivity_estimator="hutchinson")
    profile = profile.collect_layer_activations_and_sensitivity(gm, batches)
    assert profile.layer_stats["0"].amplification_factor == 1.0
    assert profile.layer_stats["0"].task_jacobian_trace == 0.0


def _cand(scheme: QuantScheme, latency: float, distortion: float) -> _CandidateEval:
    return _CandidateEval(
        scheme=scheme,
        quantized_bytes=1000,
        benefit_score=0.0,
        distortion=distortion,
        sqnr_db=30.0,
        latency_ms=latency,
    )


def _latency_fixture() -> tuple[list[str], dict[str, list[_CandidateEval]]]:
    names = ["a", "b", "c"]
    candidates = {
        "a": [
            _cand(QuantScheme.FP32, 10.0, 0.0),
            _cand(QuantScheme.INT8_WEIGHT_ONLY, 4.0, 3.0),
            _cand(QuantScheme.INT8_DYNAMIC, 2.0, 7.0),
        ],
        "b": [
            _cand(QuantScheme.FP32, 8.0, 0.0),
            _cand(QuantScheme.INT8_WEIGHT_ONLY, 5.0, 2.0),
            _cand(QuantScheme.FP8_E4M3_QDQ, 1.0, 9.0),
        ],
        "c": [
            _cand(QuantScheme.FP32, 6.0, 0.0),
            _cand(QuantScheme.INT8_WEIGHT_ONLY, 3.0, 4.0),
            _cand(QuantScheme.INT8_DYNAMIC, 2.0, 5.0),
        ],
    }
    return names, candidates


def _brute_latency_optimum(
    names: list[str], candidates: dict[str, list[_CandidateEval]], budget: float
) -> float:
    best = math.inf
    for combo in itertools.product(*(candidates[n] for n in names)):
        if sum(c.latency_ms for c in combo) <= budget:
            best = min(best, sum(c.distortion for c in combo))
    return best


def test_knapsack_latency_mode_matches_brute_force_optimum() -> None:
    names, candidates = _latency_fixture()
    budget = 15.0
    chosen = _solve_multiple_choice_knapsack(
        names,
        candidates,
        distortion_budget=1.0,
        mode="meet_latency_maximize_quality",
        max_latency_ms=budget,
    )
    total_latency = sum(chosen[n].latency_ms for n in names)
    total_distortion = sum(chosen[n].distortion for n in names)
    assert total_latency <= budget
    assert total_distortion == pytest.approx(_brute_latency_optimum(names, candidates, budget))


def test_knapsack_latency_mode_validation_and_infeasible_fallback() -> None:
    names, candidates = _latency_fixture()
    with pytest.raises(ValueError, match="mode"):
        _solve_multiple_choice_knapsack(names, candidates, 1.0, mode="bogus")
    with pytest.raises(ValueError, match="max_latency_ms"):
        _solve_multiple_choice_knapsack(
            names, candidates, 1.0, mode="meet_latency_maximize_quality", max_latency_ms=None
        )
    with pytest.raises(ValueError, match="max_latency_ms"):
        _solve_multiple_choice_knapsack(
            names, candidates, 1.0, mode="meet_latency_maximize_quality", max_latency_ms=0.0
        )
    assert (
        _solve_multiple_choice_knapsack(
            [], candidates, 1.0, mode="meet_latency_maximize_quality", max_latency_ms=1.0
        )
        == {}
    )
    # Budget below the cheapest feasible sum (2 + 1 + 2): per-layer
    # minimum-latency fallback.
    chosen = _solve_multiple_choice_knapsack(
        names,
        candidates,
        distortion_budget=1.0,
        mode="meet_latency_maximize_quality",
        max_latency_ms=0.5,
    )
    assert [chosen[n].scheme for n in names] == [
        QuantScheme.INT8_DYNAMIC,
        QuantScheme.FP8_E4M3_QDQ,
        QuantScheme.INT8_DYNAMIC,
    ]


def test_knapsack_quality_mode_default_unchanged() -> None:
    names, candidates = _latency_fixture()
    default = _solve_multiple_choice_knapsack(names, candidates, distortion_budget=5.0)
    explicit = _solve_multiple_choice_knapsack(
        names, candidates, distortion_budget=5.0, mode="meet_quality_maximize_speed"
    )
    assert default.keys() == explicit.keys()
    assert all(default[n] is explicit[n] for n in names)
    # A latency budget is ignored in quality mode (legacy path untouched).
    with_latency = _solve_multiple_choice_knapsack(
        names,
        candidates,
        distortion_budget=5.0,
        mode="meet_quality_maximize_speed",
        max_latency_ms=1e-9,
    )
    assert all(with_latency[n] is default[n] for n in names)
    # Hand-built candidates default to zero latency cost.
    legacy = _CandidateEval(QuantScheme.FP32, 100, 0.0, 0.0, 120.0)
    assert legacy.latency_ms == 0.0


def test_evaluate_candidates_assigns_roofline_latency() -> None:
    hardware = HardwareProfile(
        name="fixture", peak_tflops_fp32=1.0, memory_bandwidth_gbps=1.0,
        kernel_launch_overhead_us=0.0,
    )
    lin = nn.Linear(16, 8, bias=False)
    config = QuantizationConfig(
        candidate_schemes=[QuantScheme.FP32, QuantScheme.INT8_WEIGHT_ONLY],
        min_weight_elements=0,
        protected_module_patterns=[],
    )
    orig, candidates = _evaluate_layer_candidates(
        "proj", lin, config, profile=None, hardware=hardware
    )
    fp32 = candidates[0]
    assert fp32.scheme == QuantScheme.FP32
    # Fallback eval batch is (64, 16): FLOPs = 2*64*16*8 = 16384.
    # FP32 traffic = weights 128*4 + activations (64*16 + 64*8)*4 = 6656 B.
    # 1 TFLOP/s = 1e9 FLOP/ms; 1 GB/s = 1e6 B/ms; roofline takes the max.
    expected = max(16384.0 / 1e9, 6656.0 / 1e6)
    assert fp32.latency_ms == pytest.approx(expected, rel=1e-12)
    quantized = next(c for c in candidates if c.scheme == QuantScheme.INT8_WEIGHT_ONLY)
    assert 0.0 < quantized.latency_ms < fp32.latency_ms

    conv = nn.Conv2d(4, 8, 3, padding=1)
    _, conv_candidates = _evaluate_layer_candidates(
        "conv", conv, config, profile=None, hardware=hardware
    )
    assert conv_candidates[0].latency_ms > 0.0

    zero_hw = HardwareProfile(
        name="zero", peak_tflops_fp32=0.0, memory_bandwidth_gbps=0.0,
        kernel_launch_overhead_us=0.0,
    )
    _, zero_candidates = _evaluate_layer_candidates(
        "proj", lin, config, profile=None, hardware=zero_hw
    )
    assert math.isfinite(zero_candidates[0].latency_ms)
    assert zero_candidates[0].latency_ms > 0.0


class _ConvViTHead(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 8, 3, padding=1)
        self.attn = nn.MultiheadAttention(8, 2, batch_first=True)
        self.mlp_fc1 = nn.Linear(8, 16)
        self.mlp_fc2 = nn.Linear(16, 8)
        self.head = nn.Linear(8, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.relu(self.conv(x)).mean(dim=(2, 3))
        attended, _ = self.attn(h.unsqueeze(1), h.unsqueeze(1), h.unsqueeze(1), need_weights=False)
        h = h + attended.squeeze(1)
        h = h + self.mlp_fc2(torch.relu(self.mlp_fc1(h)))
        return self.head(h)


def _fixture_candidates(
    model: nn.Module, profile, hardware: HardwareProfile, config: QuantizationConfig
) -> dict[str, list[_CandidateEval]]:
    gm = fx.symbolic_trace(model)
    modules = dict(gm.named_modules())
    result: dict[str, list[_CandidateEval]] = {}
    # attn.out_proj is a NonDynamicallyQuantizableLinear subclass, which the
    # profiler/planner exact-type targeting excludes (legacy behaviour).
    for name in ("conv", "mlp_fc1", "mlp_fc2", "head"):
        _, cands = _evaluate_layer_candidates(
            name, modules[name], config, profile, hardware=hardware
        )
        result[name] = cands
    return result


def test_conv_vit_head_dual_mode_acceptance() -> None:
    torch.manual_seed(310)
    model = _ConvViTHead().eval()
    x = torch.randn(2, 3, 8, 8)
    batches = [(x,)]
    gm = fx.symbolic_trace(model)
    profile = CalibrationProfiler(sensitivity_estimator="hutchinson")
    profile = profile.collect_layer_activations_and_sensitivity(gm, batches)
    assert set(profile.layer_stats) == {"conv", "mlp_fc1", "mlp_fc2", "head"}
    for stats in profile.layer_stats.values():
        assert stats.task_jacobian_trace >= 0.0
        assert math.isfinite(stats.task_jacobian_trace)

    hardware = HardwareProfile(
        name="fixture", peak_tflops_fp32=20.0, memory_bandwidth_gbps=5.0,
        kernel_launch_overhead_us=0.0,
    )

    def fixture_config(**kwargs) -> QuantizationConfig:
        return QuantizationConfig(
            candidate_schemes=[
                QuantScheme.FP32,
                QuantScheme.INT8_DYNAMIC,
                QuantScheme.INT8_WEIGHT_ONLY,
            ],
            min_weight_elements=0,
            protected_module_patterns=[],
            enable_smoothquant=False,
            verify_end_to_end=False,
            min_sqnr_db=10.0,
            max_relative_l2_error=0.5,
            **kwargs,
        )

    candidates = _fixture_candidates(model, profile, hardware, fixture_config())
    names = list(candidates.keys())
    fp32_total = sum(candidates[n][0].latency_ms for n in names)
    cheapest_total = sum(min(c.latency_ms for c in candidates[n]) for n in names)
    budget = cheapest_total + 0.5 * (fp32_total - cheapest_total)
    optimum = _brute_latency_optimum(names, candidates, budget)
    assert math.isfinite(optimum)

    # Latency mode: respects the budget and achieves the brute-force optimum.
    latency_qmap: dict = {}
    run_mixed_precision_quantization(
        fx.symbolic_trace(model),
        fixture_config(
            planner_mode="meet_latency_maximize_quality", max_latency_ms=budget
        ),
        profile=profile,
        quantization_map=latency_qmap,
        hardware=hardware,
    )
    chosen_latency = 0.0
    chosen_distortion = 0.0
    for name in names:
        cand = next(c for c in candidates[name] if c.scheme is latency_qmap[name].scheme)
        chosen_latency += cand.latency_ms
        chosen_distortion += cand.distortion
    assert chosen_latency <= budget
    assert chosen_distortion == pytest.approx(optimum, rel=1e-9)
    assert any(latency_qmap[n].scheme != QuantScheme.FP32 for n in names)

    # Quality mode: default and explicit selections are identical, and some
    # layer is actually compressed under the generous quality budget.
    quality_qmap: dict = {}
    run_mixed_precision_quantization(
        fx.symbolic_trace(model),
        fixture_config(),
        profile=profile,
        quantization_map=quality_qmap,
        hardware=hardware,
    )
    explicit_qmap: dict = {}
    run_mixed_precision_quantization(
        fx.symbolic_trace(model),
        fixture_config(planner_mode="meet_quality_maximize_speed"),
        profile=profile,
        quantization_map=explicit_qmap,
        hardware=hardware,
    )
    for name in names:
        assert quality_qmap[name].scheme == explicit_qmap[name].scheme
    assert sum(quality_qmap[n].quantized_bytes for n in names) < sum(
        quality_qmap[n].original_bytes for n in names
    )


def test_default_config_planner_mode_snapshot() -> None:
    config = QuantizationConfig()
    assert config.planner_mode == "meet_quality_maximize_speed"
    assert config.max_latency_ms is None
    assert config.sensitivity_estimator == "legacy"


def test_run_mixed_rejects_invalid_mode_and_latency_budget() -> None:
    gm = fx.symbolic_trace(nn.Linear(8, 8))
    with pytest.raises(ValueError, match="planner_mode"):
        run_mixed_precision_quantization(
            gm, QuantizationConfig(planner_mode="bogus", min_weight_elements=0)
        )
    with pytest.raises(ValueError, match="max_latency_ms"):
        run_mixed_precision_quantization(
            gm,
            QuantizationConfig(
                planner_mode="meet_latency_maximize_quality", min_weight_elements=0
            ),
        )
    with pytest.raises(ValueError, match="max_latency_ms"):
        run_mixed_precision_quantization(
            gm,
            QuantizationConfig(
                planner_mode="meet_latency_maximize_quality",
                max_latency_ms=-1.0,
                min_weight_elements=0,
            ),
        )


def test_latency_mode_guardrail_never_breaks_budget() -> None:
    torch.manual_seed(320)
    lin = nn.Linear(16, 8)
    gm = fx.symbolic_trace(nn.Sequential(lin).eval())
    x = torch.randn(8, 16)
    with torch.no_grad():
        ref = gm(x)
    from markat.calibration.profiler import CalibrationProfile, LayerActivationStats

    stats = LayerActivationStats(
        sample_inputs=x,
        output_energy=1.0,
        amplification_factor=1.0,
        max_abs_activation=float(x.abs().max()),
        percentile_999_abs=float(x.abs().flatten().quantile(0.999)),
        min_activation=float(x.min()),
        max_activation=float(x.max()),
        outlier_ratio=1.0,
    )
    profile = CalibrationProfile(layer_stats={"0": stats}, reference_outputs=[ref])
    hardware = HardwareProfile(
        name="fixture", peak_tflops_fp32=1.0, memory_bandwidth_gbps=1.0,
        kernel_launch_overhead_us=0.0,
    )
    # MKT-1338: INT8_WEIGHT_ONLY replaces INT8_DYNAMIC here -- with QDQ
    # overhead priced, dynamic quantization (11 exported nodes) is slower
    # than FP32 on this tiny layer, so the old premise (FP32 upgrade breaks
    # the cap) no longer holds for it. Weight-only folds to a single Gemm
    # (0 overhead passes) and stays strictly cheaper than FP32.
    config = QuantizationConfig(
        candidate_schemes=[QuantScheme.FP32, QuantScheme.INT8_WEIGHT_ONLY],
        min_sqnr_db=0.0,
        max_relative_l2_error=10.0,
        verify_end_to_end=True,
        enable_smoothquant=False,
        protected_module_patterns=[],
        min_weight_elements=0,
        planner_mode="meet_latency_maximize_quality",
    )
    _, cands = _evaluate_layer_candidates("0", lin, config, profile, hardware=hardware)
    int8 = next(c for c in cands if c.scheme == QuantScheme.INT8_WEIGHT_ONLY)
    config.max_latency_ms = int8.latency_ms

    qmap: dict = {}
    run_mixed_precision_quantization(
        gm,
        config,
        profile=profile,
        # Mismatched verification input fails fidelity and would normally
        # trigger a guardrail upgrade to FP32 -- which here would break the
        # hard latency budget, so the INT8 assignment must survive.
        verification_batches=[(x * 100.0,)],
        quantization_map=qmap,
        hardware=hardware,
    )
    assert qmap["0"].scheme == QuantScheme.INT8_WEIGHT_ONLY
    assert type(gm.get_submodule("0")) is not nn.Linear


def test_latency_mode_uses_target_backend_hardware() -> None:
    torch.manual_seed(321)
    gm = fx.symbolic_trace(nn.Sequential(nn.Linear(16, 8)).eval())
    qmap: dict = {}
    config = QuantizationConfig(
        candidate_schemes=[QuantScheme.FP32, QuantScheme.INT8_DYNAMIC],
        min_weight_elements=0,
        protected_module_patterns=[],
        verify_end_to_end=False,
        enable_smoothquant=False,
        planner_mode="meet_latency_maximize_quality",
        max_latency_ms=1.0,
    )
    run_mixed_precision_quantization(
        gm,
        config,
        quantization_map=qmap,
        target_backend=TargetBackendProfile.openvino_cpu(),
    )
    # A 1 ms budget is generous for this layer, so distortion stays at zero.
    assert qmap["0"].scheme == QuantScheme.FP32


def test_simplify_latency_mode_end_to_end() -> None:
    torch.manual_seed(322)

    class _SingleLinear(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc = nn.Linear(64, 64)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.fc(x)

    model = _SingleLinear().eval()
    x = torch.randn(16, 64)

    def latency_cfg(max_latency_ms: float) -> SimplificationConfig:
        return SimplificationConfig(
            algebraic=AlgebraicConfig(enabled=False),
            structural=StructuralConfig(enabled=False),
            quantization=QuantizationConfig(
                candidate_schemes=[QuantScheme.FP32, QuantScheme.INT8_WEIGHT_ONLY],
                min_weight_elements=0,
                verify_end_to_end=False,
                planner_mode="meet_latency_maximize_quality",
                max_latency_ms=max_latency_ms,
            ),
        )

    _, report = markat.simplify(
        model, example_inputs=x, calibration_data=[x], config=latency_cfg(1.0)
    )
    assert report.quantization_map["fc"].scheme == QuantScheme.FP32

    _, tight = markat.simplify(
        model, example_inputs=x, calibration_data=[x], config=latency_cfg(1e-9)
    )
    assert tight.quantization_map["fc"].scheme == QuantScheme.INT8_WEIGHT_ONLY


def test_guardrail_fallback_when_no_safer_candidate() -> None:
    # Zero measured distortion (amp = 0 in hand-built stats) makes every
    # candidate's distortion 0, so the guardrail's safer pool is empty and
    # the FP32 fallback path (within slack) must fire.
    torch.manual_seed(323)
    gm = fx.symbolic_trace(nn.Sequential(nn.Linear(16, 8)).eval())
    x = torch.randn(8, 16)
    with torch.no_grad():
        ref = gm(x)
    from markat.calibration.profiler import CalibrationProfile, LayerActivationStats

    stats = LayerActivationStats(
        sample_inputs=x,
        output_energy=1.0,
        amplification_factor=0.0,
        max_abs_activation=float(x.abs().max()),
        percentile_999_abs=float(x.abs().flatten().quantile(0.999)),
        min_activation=float(x.min()),
        max_activation=float(x.max()),
        outlier_ratio=1.0,
    )
    profile = CalibrationProfile(layer_stats={"0": stats}, reference_outputs=[ref])
    config = QuantizationConfig(
        candidate_schemes=[QuantScheme.FP32, QuantScheme.INT8_DYNAMIC],
        min_sqnr_db=0.0,
        max_relative_l2_error=10.0,
        verify_end_to_end=True,
        enable_smoothquant=False,
        protected_module_patterns=[],
        min_weight_elements=0,
    )
    run_mixed_precision_quantization(
        gm,
        config,
        profile=profile,
        verification_batches=[(x * 100.0,)],
    )
    assert type(gm.get_submodule("0")) is nn.Linear
