# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""MKT-1347: sound pre-forward pruning in the mixed-precision planner.

Every pruning rule is pinned against an independently built/evaluated
oracle (built quantized modules, measured distortions, the knapsack
solvers), and the accounting identity
``scheme_slots == candidate_evals + candidate_failures + pruned_before_eval``
is asserted in each scenario. No wall-clock value is asserted.
"""

from __future__ import annotations

import math

import torch
import torch.fx as fx
import torch.nn as nn

from markat.calibration.profiler import CalibrationProfile, LayerActivationStats
from markat.config import HardwareProfile, QuantizationConfig, QuantScheme
from markat.quantization.ops import _evaluate_quantized, build_quantized_module
from markat.quantization.planner import (
    _CandidateEval,
    _DISTORTION_INFLATION,
    _chunked_all_finite,
    _chunked_all_zero,
    _emitted_lattice_distance,
    _exact_zero_distortion_degenerate,
    _evaluate_layer_candidates,
    _layer_work_flops,
    _qdq_overhead_work,
    _quantized_bytes_lower_bound,
    _roofline_latency_ms,
    _solve_multiple_choice_knapsack,
    _static_grid_distortion_lower_bound,
    _static_output_scale,
    PlannerCostStats,
    run_mixed_precision_quantization,
)


def _stats(sample: torch.Tensor) -> LayerActivationStats:
    return LayerActivationStats(
        sample_inputs=sample,
        output_energy=1.0,
        amplification_factor=1.0,
        max_abs_activation=float(sample.abs().max()),
        percentile_999_abs=float(sample.abs().flatten()[:65536].quantile(0.999)),
        min_activation=float(sample.min()),
        max_activation=float(sample.max()),
        outlier_ratio=1.0,
    )


def _assert_identity(stats: PlannerCostStats) -> None:
    assert stats.scheme_slots == (
        stats.candidate_evals + stats.candidate_failures + stats.pruned_before_eval
    )
    assert stats.pruned_before_eval == sum(stats.pruned_before_eval_by_reason.values())
    counters = stats.to_counters()
    assert counters["planner_pruned_before_eval"] == stats.pruned_before_eval
    for reason, count in stats.pruned_before_eval_by_reason.items():
        assert counters[f"planner_pruned_{reason}"] == count


def test_quantized_bytes_lower_bound_matches_built_modules() -> None:
    """The analytic byte bound is exact against every built constructor."""
    linear_schemes = [
        QuantScheme.FP16,
        QuantScheme.BF16,
        QuantScheme.INT8_STATIC_QDQ,
        QuantScheme.FP8_E4M3_QDQ,
        QuantScheme.INT8_DYNAMIC,
        QuantScheme.INT8_WEIGHT_ONLY,
        QuantScheme.INT4_GROUPWISE,
    ]
    x = torch.randn(4, 8)
    stats = _stats(x)
    for out_features, in_features in [(4, 1), (8, 2), (5, 7), (8, 16), (32, 32)]:
        for bias in (True, False):
            for dtype in (torch.float32, torch.float16):
                torch.manual_seed(3)
                lin = nn.Linear(in_features, out_features, bias=bias, dtype=dtype)
                for scheme in linear_schemes:
                    for group_size in (64, 4):
                        qmod = build_quantized_module(
                            lin, scheme, int4_group_size=group_size, stats=stats
                        )
                        assert qmod is not None
                        assert _quantized_bytes_lower_bound(
                            lin, scheme, group_size
                        ) == qmod.effective_parameter_bytes(), (
                            scheme,
                            in_features,
                            out_features,
                            bias,
                            dtype,
                            group_size,
                        )
    conv_schemes = [
        QuantScheme.FP16,
        QuantScheme.BF16,
        QuantScheme.INT8_STATIC_QDQ,
    ]
    conv_x = torch.randn(2, 3, 8, 8)
    conv_stats = _stats(conv_x.float().reshape(2, -1))
    for bias in (True, False):
        for dtype in (torch.float32, torch.float16):
            torch.manual_seed(4)
            conv = nn.Conv2d(3, 6, 3, padding=1, bias=bias, dtype=dtype)
            for scheme in conv_schemes:
                qmod = build_quantized_module(conv, scheme, stats=conv_stats)
                assert qmod is not None
                assert _quantized_bytes_lower_bound(
                    conv, scheme, 64
                ) == qmod.effective_parameter_bytes(), (scheme, bias, dtype)


def test_no_bytes_saved_prunes_fp16_weight_layer_before_any_forward() -> None:
    """FP16 weights: half/INT8 schemes save no bytes -> FP32 dominates all."""
    torch.manual_seed(5)
    lin = nn.Linear(2, 8, bias=True, dtype=torch.float16)
    x = torch.randn(4, 2)
    profile = CalibrationProfile(layer_stats={"fc": _stats(x)})
    config = QuantizationConfig(
        candidate_schemes=[
            QuantScheme.FP32,
            QuantScheme.FP16,
            QuantScheme.BF16,
            QuantScheme.INT8_STATIC_QDQ,
            QuantScheme.INT8_DYNAMIC,
            QuantScheme.INT8_WEIGHT_ONLY,
        ],
        min_weight_elements=0,
        protected_module_patterns=[],
    )
    stats = PlannerCostStats()
    _, candidates = _evaluate_layer_candidates(
        "fc", lin, config, profile, cost_stats=stats
    )
    assert [c.scheme for c in candidates] == [QuantScheme.FP32]
    assert stats.pruned_before_eval_by_reason == {"no_bytes_saved": 5}
    # FP32 is the sole survivor with an analytic output shape: even the
    # reference forward is skipped.
    assert stats.forward_evals == 0
    assert stats.candidate_attempts == 1
    assert stats.candidate_evals == 1
    _assert_identity(stats)


def test_unsupported_conv_schemes_pruned_before_build() -> None:
    """Conv2d has no dynamic/weight-only/FP8/INT4 lowering (build -> None)."""
    torch.manual_seed(6)
    conv = nn.Conv2d(4, 8, 3, padding=1)
    config = QuantizationConfig(
        candidate_schemes=[
            QuantScheme.FP32,
            QuantScheme.INT8_DYNAMIC,
            QuantScheme.INT8_WEIGHT_ONLY,
            QuantScheme.FP8_E4M3_QDQ,
            QuantScheme.INT4_GROUPWISE,
            QuantScheme.FP16,
        ],
        min_weight_elements=0,
        protected_module_patterns=[],
    )
    stats = PlannerCostStats()
    _, candidates = _evaluate_layer_candidates(
        "conv", conv, config, None, cost_stats=stats
    )
    assert [c.scheme for c in candidates] == [QuantScheme.FP32, QuantScheme.FP16]
    assert stats.pruned_before_eval_by_reason == {"unsupported_scheme": 4}
    assert stats.candidate_attempts == 2
    assert stats.forward_evals == 2  # reference + FP16
    _assert_identity(stats)


def test_no_calibration_stats_static_prune_counted() -> None:
    """The pre-existing static-without-stats skip is now counted as pruned."""
    torch.manual_seed(7)
    lin = nn.Linear(16, 8)
    config = QuantizationConfig(
        candidate_schemes=[QuantScheme.FP32, QuantScheme.INT8_STATIC_QDQ],
        min_weight_elements=0,
        protected_module_patterns=[],
    )
    stats = PlannerCostStats()
    _, candidates = _evaluate_layer_candidates(
        "fc", lin, config, None, cost_stats=stats
    )
    assert [c.scheme for c in candidates] == [QuantScheme.FP32]
    assert stats.pruned_before_eval_by_reason == {"no_calibration_stats": 1}
    assert stats.forward_evals == 0
    _assert_identity(stats)


def _oracle_static_candidate(
    lin: nn.Linear, stats: LayerActivationStats, orig_bytes: int
) -> _CandidateEval:
    """INT8-static candidate measured independently of the planner loop."""
    x_eval = stats.sample_inputs.to(device=lin.weight.device, dtype=lin.weight.dtype)
    with torch.no_grad():
        y_ref = lin(x_eval).float()
        ref_energy = float(y_ref.pow(2).sum().item())
    qmod = build_quantized_module(
        lin, QuantScheme.INT8_STATIC_QDQ, stats=stats
    )
    assert qmod is not None
    with torch.no_grad():
        y_q = _evaluate_quantized(qmod, x_eval).float()
        err_energy = float((y_ref - y_q).pow(2).sum().item())
    inflation = _DISTORTION_INFLATION[QuantScheme.INT8_STATIC_QDQ]
    distortion = err_energy / max(x_eval.shape[0], 1) * inflation
    if err_energy <= 1e-18:
        sqnr = 120.0
    else:
        sqnr = 10.0 * math.log10(max(ref_energy, 1e-12) / err_energy)
        sqnr -= 10.0 * math.log10(inflation)
    work = _layer_work_flops(lin, x_eval, y_ref)
    activation = (x_eval.numel() + y_ref.numel()) * 4
    ov_flops, ov_bytes = _qdq_overhead_work(
        QuantScheme.INT8_STATIC_QDQ, x_eval.numel(), y_ref.numel()
    )
    return _CandidateEval(
        scheme=QuantScheme.INT8_STATIC_QDQ,
        quantized_bytes=qmod.effective_parameter_bytes(),
        benefit_score=float(max(orig_bytes - qmod.effective_parameter_bytes(), 0)),
        distortion=distortion,
        sqnr_db=sqnr,
        latency_ms=_roofline_latency_ms(
            work + ov_flops,
            qmod.effective_parameter_bytes() + activation + ov_bytes,
            HardwareProfile(),
        ),
    )


def test_static_grid_dominated_pruned_with_identical_knapsack_choice() -> None:
    """Weight-only strictly dominates static via the lattice lower bound."""
    torch.manual_seed(11)
    lin = nn.Linear(32, 32)
    x = torch.randn(8, 32)
    stats = _stats(x)
    profile = CalibrationProfile(layer_stats={"fc": stats})
    config = QuantizationConfig(
        candidate_schemes=[
            QuantScheme.FP32,
            QuantScheme.INT8_STATIC_QDQ,
            QuantScheme.INT8_DYNAMIC,
            QuantScheme.INT8_WEIGHT_ONLY,
        ],
        min_weight_elements=0,
        protected_module_patterns=[],
    )
    # Above this layer's grid lower bound (else over-budget fires first,
    # covered separately) but small enough that the bound spans many DP
    # bins against weight-only's single bin.
    budget = 0.5
    stats_out = PlannerCostStats()
    orig_bytes, candidates = _evaluate_layer_candidates(
        "fc",
        lin,
        config,
        profile,
        cost_stats=stats_out,
        distortion_budget=budget,
    )
    # Static is built (attempt counted) but its forward is skipped.
    assert stats_out.pruned_before_eval_by_reason == {"static_grid_dominated": 1}
    assert stats_out.candidate_attempts == 4
    assert stats_out.candidate_evals == 3
    assert stats_out.forward_evals == 3  # reference + dynamic + weight-only
    assert [c.scheme for c in candidates] == [
        QuantScheme.FP32,
        QuantScheme.INT8_DYNAMIC,
        QuantScheme.INT8_WEIGHT_ONLY,
    ]
    _assert_identity(stats_out)

    # Oracle: the analytic output scale is exactly the built module's, the
    # lattice bound is at or below static's measured priced distortion, and
    # the weight-only candidate dominates static on every planner axis.
    oracle = _oracle_static_candidate(lin, _stats(x), orig_bytes)
    qmod = build_quantized_module(
        lin, QuantScheme.INT8_STATIC_QDQ, stats=stats
    )
    assert qmod is not None
    assert _static_output_scale(stats, False) == float(
        qmod.out_scale.item()  # type: ignore[attr-defined]
    )
    x_eval = stats.sample_inputs
    with torch.no_grad():
        y_ref = lin(x_eval).float()
    dlb = _static_grid_distortion_lower_bound(
        y_ref,
        float(qmod.out_scale.item()),  # type: ignore[attr-defined]
        1.0 / max(x_eval.shape[0], 1),
        stats.amplification_factor,
        _DISTORTION_INFLATION[QuantScheme.INT8_STATIC_QDQ],
    )
    assert 0.0 < dlb <= oracle.distortion
    weight_only = next(c for c in candidates if c.scheme == QuantScheme.INT8_WEIGHT_ONLY)
    assert weight_only.benefit_score == oracle.benefit_score
    assert weight_only.latency_ms <= oracle.latency_ms
    assert weight_only.distortion <= dlb

    # Selection identity at the operative budget: reinserting the oracle
    # static candidate in scheme order does not change the knapsack choice.
    full = [candidates[0], oracle, candidates[1], candidates[2]]
    chosen_pruned = _solve_multiple_choice_knapsack(["fc"], {"fc": candidates}, budget)
    chosen_full = _solve_multiple_choice_knapsack(["fc"], {"fc": full}, budget)
    assert chosen_pruned["fc"].scheme == chosen_full["fc"].scheme
    assert chosen_full["fc"].scheme != QuantScheme.INT8_STATIC_QDQ


def test_static_grid_over_budget_pruned_without_dominator() -> None:
    """A static candidate priced over the total budget is unreachable."""
    torch.manual_seed(12)
    lin = nn.Linear(32, 32)
    x = torch.randn(8, 32)
    profile = CalibrationProfile(layer_stats={"fc": _stats(x)})
    config = QuantizationConfig(
        candidate_schemes=[QuantScheme.FP32, QuantScheme.INT8_STATIC_QDQ],
        min_weight_elements=0,
        protected_module_patterns=[],
    )
    stats = PlannerCostStats()
    _, candidates = _evaluate_layer_candidates(
        "fc", lin, config, profile, cost_stats=stats, distortion_budget=1e-9
    )
    assert [c.scheme for c in candidates] == [QuantScheme.FP32]
    assert stats.pruned_before_eval_by_reason == {"static_grid_over_budget": 1}
    assert stats.forward_evals == 1  # reference only (lower bound needs y_ref)
    _assert_identity(stats)


def test_degenerate_zero_weight_pruning_keeps_tied_candidates() -> None:
    """Zero weight: WO/FP8 have exact zero distortion.

    FP8 strictly dominates Dynamic (more bytes saved, lower latency, same
    zero distortion); static (bias off-lattice) and BF16 (bias not
    representable in BF16) are strictly dominated by weight-only/FP8.
    Weight-only itself ties Dynamic on benefit/distortion and only wins
    latency, so it is not pruned over a tie FP8 does not also break.
    """
    torch.manual_seed(13)
    lin = nn.Linear(16, 8, bias=True)
    with torch.no_grad():
        lin.weight.zero_()
    x = torch.randn(8, 16)
    profile = CalibrationProfile(layer_stats={"fc": _stats(x)})
    config = QuantizationConfig(
        candidate_schemes=[
            QuantScheme.FP32,
            QuantScheme.BF16,
            QuantScheme.INT8_STATIC_QDQ,
            QuantScheme.INT8_DYNAMIC,
            QuantScheme.INT8_WEIGHT_ONLY,
            QuantScheme.FP8_E4M3_QDQ,
        ],
        min_weight_elements=0,
        protected_module_patterns=[],
    )
    stats = PlannerCostStats()
    _, candidates = _evaluate_layer_candidates(
        "fc", lin, config, profile, cost_stats=stats
    )
    assert stats.pruned_before_eval_by_reason == {"degenerate_dominated": 3}
    assert [c.scheme for c in candidates] == [
        QuantScheme.FP32,
        QuantScheme.INT8_WEIGHT_ONLY,
        QuantScheme.FP8_E4M3_QDQ,
    ]
    for scheme in (QuantScheme.INT8_WEIGHT_ONLY, QuantScheme.FP8_E4M3_QDQ):
        cand = next(c for c in candidates if c.scheme == scheme)
        assert cand.distortion == 0.0, scheme
    assert stats.forward_evals == 3  # reference + 2 evaluated candidates
    _assert_identity(stats)


def test_latency_unreachable_pruned_in_latency_mode() -> None:
    """Dynamic's roofline latency exceeds the cap and FP32's floor: pruned."""
    torch.manual_seed(14)
    lin = nn.Linear(32, 32)
    x = torch.randn(8, 32)
    profile = CalibrationProfile(layer_stats={"fc": _stats(x)})
    config = QuantizationConfig(
        candidate_schemes=[
            QuantScheme.FP32,
            QuantScheme.INT8_DYNAMIC,
            QuantScheme.INT8_WEIGHT_ONLY,
        ],
        min_weight_elements=0,
        protected_module_patterns=[],
    )
    hw = HardwareProfile()
    work = 2.0 * x.numel() * 32
    activation = (x.numel() + 8 * 32) * 4
    orig_bytes = lin.weight.numel() * 4 + lin.bias.numel() * 4  # type: ignore[union-attr]
    fp32_latency = _roofline_latency_ms(work, orig_bytes + activation, hw)
    stats = PlannerCostStats()
    _, candidates = _evaluate_layer_candidates(
        "fc",
        lin,
        config,
        profile,
        cost_stats=stats,
        latency_cap_ms=fp32_latency,
    )
    assert [c.scheme for c in candidates] == [
        QuantScheme.FP32,
        QuantScheme.INT8_WEIGHT_ONLY,
    ]
    assert stats.pruned_before_eval_by_reason == {"latency_unreachable": 1}
    _assert_identity(stats)


def test_emitted_lattice_bound_zero_on_emitted_bias_adversarial() -> None:
    """MKT-1347 review round 1: bias == fl32(k*s) has emitted distance 0.

    The fake-quantizer emits fl32 products, off the real-arithmetic
    lattice s*Z by up to 1/2 ulp. A real-lattice distance is > 0 for such
    a bias (reviewer probe: k=37, s=0.020121736451983452, f64 dist
    2.421e-08) while the measured distortion is exactly 0, falsifying a
    real-lattice lower bound and rule 5's static dist_pos. The bound must
    be the distance to the emitted set {fl32(k*s)}: dlb == 0 here, and
    the degenerate rule must not prune static on a false dist_pos.
    """
    torch.manual_seed(21)
    lin = nn.Linear(16, 8, bias=True)
    with torch.no_grad():
        lin.weight.zero_()
    x = torch.randn(8, 16)
    stats = _stats(x)
    probe = build_quantized_module(lin, QuantScheme.INT8_STATIC_QDQ, stats=stats)
    assert probe is not None
    out_scale = float(probe.out_scale.item())  # type: ignore[attr-defined]
    assert int(probe.out_zp.item()) == 0  # type: ignore[attr-defined]
    # Bias entries exactly on the emitted set, inside the clamp range
    # [-128, 127] so Qout(bias) == bias elementwise (fp32 multiply).
    ks = torch.tensor([0, 1, 37, -12, 100, -128, 127, 3], dtype=torch.float32)
    emitted_bias = ks * torch.tensor(out_scale, dtype=torch.float32)
    with torch.no_grad():
        lin.bias.copy_(emitted_bias)  # type: ignore[union-attr]

    # The real-arithmetic lattice distance is positive on this fixture
    # (the adversarial property), the emitted-set distance is exactly 0.
    b64 = emitted_bias.double()
    real_dist = b64 - torch.round(b64 / out_scale) * out_scale
    assert float((real_dist * real_dist).sum().item()) > 0.0
    dist = _emitted_lattice_distance(lin.bias, out_scale)  # type: ignore[arg-type]
    assert float(dist.abs().max().item()) == 0.0

    # Measured priced distortion is exactly 0, and dlb == 0 <= priced.
    qmod = build_quantized_module(lin, QuantScheme.INT8_STATIC_QDQ, stats=stats)
    assert qmod is not None
    with torch.no_grad():
        y_ref = lin(x).float()
        y_q = _evaluate_quantized(qmod, x).float()
        err_energy = float((y_ref - y_q).pow(2).sum().item())
    assert err_energy == 0.0
    inflation = _DISTORTION_INFLATION[QuantScheme.INT8_STATIC_QDQ]
    priced = err_energy / max(x.shape[0], 1) * inflation
    dlb = _static_grid_distortion_lower_bound(
        y_ref, out_scale, 1.0 / max(x.shape[0], 1), 1.0, inflation
    )
    assert dlb == 0.0
    assert dlb <= priced

    # Rule 5 dist_pos must be False for this bias: weight-only dominates
    # static only weakly here (same benefit, lower latency, both exact
    # zero distortion), so in direct-call mode neither may prune the
    # other and static is retained with measured distortion 0.
    profile = CalibrationProfile(layer_stats={"fc": stats})
    config = QuantizationConfig(
        candidate_schemes=[
            QuantScheme.FP32,
            QuantScheme.INT8_STATIC_QDQ,
            QuantScheme.INT8_WEIGHT_ONLY,
        ],
        min_weight_elements=0,
        protected_module_patterns=[],
    )
    planner_stats = PlannerCostStats()
    _, candidates = _evaluate_layer_candidates(
        "fc", lin, config, profile, cost_stats=planner_stats
    )
    assert [c.scheme for c in candidates] == [
        QuantScheme.FP32,
        QuantScheme.INT8_STATIC_QDQ,
        QuantScheme.INT8_WEIGHT_ONLY,
    ]
    static_cand = next(c for c in candidates if c.scheme == QuantScheme.INT8_STATIC_QDQ)
    assert static_cand.distortion == 0.0
    assert planner_stats.pruned_before_eval == 0
    _assert_identity(planner_stats)


def test_guardrail_still_upgrades_to_fp32_with_static_pruned() -> None:
    """Guardrail path preserved: FP32 fallback upgrades a failing assignment."""
    torch.manual_seed(140)
    gm = fx.symbolic_trace(nn.Sequential(nn.Linear(16, 8)))
    x = torch.randn(8, 16)
    with torch.no_grad():
        ref = gm(x)
    profile = CalibrationProfile(layer_stats={"0": _stats(x)}, reference_outputs=[ref])
    config = QuantizationConfig(
        candidate_schemes=[
            QuantScheme.FP32,
            QuantScheme.INT8_STATIC_QDQ,
            QuantScheme.INT8_DYNAMIC,
        ],
        min_sqnr_db=0.0,
        max_relative_l2_error=10.0,
        verify_end_to_end=True,
        enable_smoothquant=False,
        protected_module_patterns=[],
        min_weight_elements=0,
    )
    stats = PlannerCostStats()
    run_mixed_precision_quantization(
        gm,
        config,
        profile=profile,
        verification_batches=[(x * 100.0,)],
        cost_stats=stats,
    )
    assert type(gm.get_submodule("0")) is nn.Linear
    assert stats.guardrail_upgrades >= 1
    # FP32 always evaluated, so the upgrade target was never starved.
    assert stats.candidate_evals >= 1
    _assert_identity(stats)


def test_chunked_scan_predicates_match_unchunked_oracle() -> None:
    """MKT-1371: blocked scans equal the unchunked predicates on every block.

    A 3000x1024 tensor spans many construction-budget blocks; defects are
    planted in the first and last blocks so an off-by-one at a block
    boundary (or an early-exit bug) changes the answer.
    """
    torch.manual_seed(21)
    base = torch.randn(3000, 1024)
    assert _chunked_all_finite(base) is True
    assert _chunked_all_zero(base) is False

    first_bad = base.clone()
    first_bad[0, 0] = float("inf")
    assert _chunked_all_finite(first_bad) is False

    last_bad = base.clone()
    last_bad[-1, -1] = float("nan")
    assert _chunked_all_finite(last_bad) is False

    zeros = torch.zeros(3000, 1024)
    assert _chunked_all_zero(zeros) is True
    assert _chunked_all_finite(zeros) is True

    last_nonzero = zeros.clone()
    last_nonzero[-1, -1] = 1.0
    assert _chunked_all_zero(last_nonzero) is False

    # Boundary shapes: 1-D, 3-D, scalar, and empty tensors.
    assert _chunked_all_finite(torch.tensor([1.0, float("nan")])) is False
    assert _chunked_all_zero(torch.zeros(2, 3, 4)) is True
    assert _chunked_all_finite(torch.tensor(2.5)) is True
    assert _chunked_all_finite(torch.tensor(float("inf"))) is False
    assert _chunked_all_zero(torch.tensor(0.0)) is True
    assert _chunked_all_zero(torch.tensor(1.0)) is False
    assert _chunked_all_finite(torch.empty(0, 4)) is True
    assert _chunked_all_zero(torch.empty(0, 4)) is True


def test_exact_zero_distortion_degenerate_chunked_boundaries() -> None:
    """MKT-1371: the degenerate guard keeps its exact semantics, blockwise.

    The 1024x1024 weight spans several scan blocks; a non-zero or
    non-finite entry planted in the final block must still be seen, and
    the zero-weight / zero-input shortcuts must still fire.
    """
    torch.manual_seed(22)
    lin = nn.Linear(1024, 1024, bias=True)
    x = torch.randn(4, 1024)

    with torch.no_grad():
        lin.weight.fill_(1.0)
    assert _exact_zero_distortion_degenerate(lin, x) is False
    assert _exact_zero_distortion_degenerate(lin, torch.zeros(4, 1024)) is True

    with torch.no_grad():
        lin.weight.zero_()
    assert _exact_zero_distortion_degenerate(lin, x) is True

    with torch.no_grad():
        lin.weight.zero_()
        lin.weight[-1, -1] = 1.0
    assert _exact_zero_distortion_degenerate(lin, x) is False

    with torch.no_grad():
        lin.weight[-1, -1] = float("nan")
    assert _exact_zero_distortion_degenerate(lin, x) is False

    with torch.no_grad():
        lin.weight.fill_(1.0)
        lin.bias[0] = float("inf")
    assert _exact_zero_distortion_degenerate(lin, x) is False

    with torch.no_grad():
        lin.bias.zero_()
    assert _exact_zero_distortion_degenerate(lin, torch.full((4, 1024), float("nan"))) is False

    conv = nn.Conv2d(4, 4, 3)
    assert _exact_zero_distortion_degenerate(conv, torch.randn(2, 4, 8, 8)) is False
