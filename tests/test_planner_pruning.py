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
import re
from typing import cast

import pytest
import torch
import torch.fx as fx
import torch.nn as nn

from markat.calibration.profiler import CalibrationProfile, LayerActivationStats
from markat.config import HardwareProfile, QuantizationConfig, QuantScheme
from markat.quantization.ops import (
    _calibrated_activation_grid,
    _evaluate_quantized,
    build_quantized_module,
)
from markat.quantization.planner import (
    _all_finite_bounded,
    _all_zero_bounded,
    _analytic_output_numel,
    _CandidateEval,
    _DISTORTION_INFLATION,
    _emitted_lattice_distance,
    _exact_zero_distortion_degenerate,
    _PREDICATE_CHUNK_ELEMENTS,
    _predicate_chunks,
    _evaluate_layer_candidates,
    _layer_work_flops,
    _qdq_overhead_work,
    _quantized_bytes_lower_bound,
    _roofline_latency_ms,
    _scheme_supported_on,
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


def test_bounded_predicates_match_full_tensor_semantics() -> None:
    """MKT-1359: chunked finite/zero predicates equal the full-tensor forms.

    Adversarial placements sit at chunk boundaries and tensor ends so an
    off-by-one chunk walk (or a dropped tail chunk) flips an answer: inf in
    the last element, NaN at the first element past the chunk budget,
    a single nonzero in the final row, plus empty, 0-d, integer, complex,
    and non-contiguous inputs.
    """
    # Per-row 1000 -> 262 rows per chunk, so 300 rows spans two chunks.
    zeros = torch.zeros(300, 1000)
    assert _all_finite_bounded(zeros) is True
    assert _all_zero_bounded(zeros) is True
    assert max(c.numel() for c in _predicate_chunks(zeros)) <= _PREDICATE_CHUNK_ELEMENTS
    assert len(list(_predicate_chunks(zeros))) == 2

    with_inf = zeros.clone()
    with_inf[-1, -1] = float("inf")
    assert _all_finite_bounded(with_inf) is False
    assert _all_zero_bounded(with_inf) is False

    with_nan = zeros.clone()
    with_nan[262, 0] = float("nan")  # first row of the second chunk
    assert _all_finite_bounded(with_nan) is False
    assert _all_zero_bounded(with_nan) is False  # NaN counts as nonzero

    one_nonzero = zeros.clone()
    one_nonzero[-1, 0] = -0.0  # negative zero is still zero
    assert _all_zero_bounded(one_nonzero) is True
    one_nonzero[0, -1] = 1e-30
    assert _all_zero_bounded(one_nonzero) is False
    assert _all_finite_bounded(one_nonzero) is True

    # A single-row contiguous tensor still bounds its chunk temporaries.
    single_row = torch.zeros(1, 600_000)
    single_row_chunks = list(_predicate_chunks(single_row))
    assert len(single_row_chunks) >= 3
    assert max(c.numel() for c in single_row_chunks) <= _PREDICATE_CHUNK_ELEMENTS
    single_row[0, -1] = 1.0
    assert _all_zero_bounded(single_row) is False

    # Boundary inputs: empty (vacuous truth), 0-d, integer, complex.
    empty = torch.empty(0, 5)
    assert _all_finite_bounded(empty) is True
    assert _all_zero_bounded(empty) is True
    assert _all_finite_bounded(torch.tensor(0.0)) is True
    assert _all_zero_bounded(torch.tensor(0.0)) is True
    assert _all_finite_bounded(torch.tensor(float("inf"))) is False
    assert _all_zero_bounded(torch.tensor(2.0)) is False
    ints = torch.zeros(300, 1000, dtype=torch.int64)
    assert _all_finite_bounded(ints) is True
    ints[299, 999] = -1
    assert _all_zero_bounded(ints) is False
    cplx = torch.zeros(300, 1000, dtype=torch.complex64)
    assert _all_finite_bounded(cplx) is True
    cplx[0, 0] = complex(1.0, float("inf"))
    assert _all_finite_bounded(cplx) is False

    # Non-contiguous views chunk along dim 0 without a materializing copy.
    base = torch.randn(1000, 300)
    transposed = base.t()
    assert not transposed.is_contiguous()
    assert _all_finite_bounded(transposed) is True
    assert _all_zero_bounded(transposed) is False
    base.zero_()
    assert _all_zero_bounded(transposed) is True


def test_degenerate_gate_rejects_nonfinite_and_accepts_zero_paths() -> None:
    """MKT-1359: the degenerate gate keeps its exact finiteness contract.

    Zero weight or zero input admits the zero-distortion schemes only when
    weight, input, and bias are all finite; a single NaN/Inf anywhere (or a
    doubly-nonzero layer, or a non-Linear module) declines.
    """
    torch.manual_seed(17)
    lin = nn.Linear(16, 8, bias=True)
    x = torch.randn(4, 16)

    with torch.no_grad():
        lin.weight.zero_()
    assert _exact_zero_distortion_degenerate(lin, x) is True
    assert _exact_zero_distortion_degenerate(lin, torch.zeros(4, 16)) is True

    bad_x = x.clone()
    bad_x[0, 0] = float("inf")
    assert _exact_zero_distortion_degenerate(lin, bad_x) is False

    with torch.no_grad():
        lin.weight[0, 0] = float("nan")
    assert _exact_zero_distortion_degenerate(lin, torch.zeros(4, 16)) is False

    with torch.no_grad():
        lin.weight.zero_()
        lin.bias[0] = float("-inf")  # type: ignore[union-attr]
    assert _exact_zero_distortion_degenerate(lin, x) is False

    with torch.no_grad():
        lin.bias.zero_()  # type: ignore[union-attr]
        lin.weight.fill_(0.5)
    assert _exact_zero_distortion_degenerate(lin, x) is False
    assert _exact_zero_distortion_degenerate(nn.Conv2d(3, 4, 3), x) is False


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


class _WeightBiasStub(nn.Module):
    """A weight/bias carrier that is neither Linear nor Conv2d."""

    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(4, 8))
        self.bias = nn.Parameter(torch.randn(4))


def test_scheme_support_and_bytes_bound_guard_returns() -> None:
    """MKT-1361: support dispatch and byte-bound guards return exact values.

    ``_evaluate_layer_candidates`` only ever passes Linear/Conv2d modules
    and skips FP32 in its byte-bound table, so the non-module, FP32, and
    shape-degenerate INT4 guards are pinned at the helper boundary with
    values: unsupported modules are never supported, FP32 has no bound,
    and a non-positive INT4 extent/group (or an unknown scheme spelling)
    yields ``None`` (callers then do not prune on bytes) rather than a
    fabricated bound.
    """
    lin = nn.Linear(8, 4)
    conv = nn.Conv2d(3, 4, 3)
    assert _scheme_supported_on(lin, QuantScheme.INT4_GROUPWISE) is True
    assert _scheme_supported_on(conv, QuantScheme.FP16) is True
    assert _scheme_supported_on(conv, QuantScheme.INT8_DYNAMIC) is False
    assert _scheme_supported_on(conv, QuantScheme.INT4_GROUPWISE) is False
    assert _scheme_supported_on(nn.ReLU(), QuantScheme.FP32) is False
    assert _scheme_supported_on(nn.ReLU(), QuantScheme.FP16) is False

    assert _quantized_bytes_lower_bound(lin, QuantScheme.FP32, 64) is None
    assert _quantized_bytes_lower_bound(_WeightBiasStub(), QuantScheme.FP16, 64) is None
    assert (
        _quantized_bytes_lower_bound(nn.Linear(0, 4), QuantScheme.INT4_GROUPWISE, 64)
        is None
    )
    assert _quantized_bytes_lower_bound(lin, QuantScheme.INT4_GROUPWISE, 0) is None
    assert _quantized_bytes_lower_bound(lin, QuantScheme.INT4_GROUPWISE, -3) is None
    assert _quantized_bytes_lower_bound(lin, cast(QuantScheme, "bogus"), 64) is None
    # Positive control with the exact INT4 payload arithmetic: in=8, out=4,
    # group=4 -> 2 groups, padded 8, so 4*4 packed + 4*2*2 scales + 4 bias.
    assert _quantized_bytes_lower_bound(lin, QuantScheme.INT4_GROUPWISE, 4) == 48


def test_analytic_output_numel_guard_returns() -> None:
    """MKT-1361: shape-degenerate analytic numels are ``None``, not numbers.

    A 0-d Linear input, a non-4D Conv input, a Conv window larger than its
    input (non-positive extent), and a non-Linear/Conv module all decline
    analytic accounting, while well-formed shapes keep exact numels.
    """
    lin = nn.Linear(8, 4)
    assert _analytic_output_numel(lin, torch.tensor(1.0)) is None
    assert _analytic_output_numel(lin, torch.randn(2, 3, 8)) == 24

    conv = nn.Conv2d(3, 6, 5)
    assert _analytic_output_numel(conv, torch.randn(2, 3, 8)) is None
    assert _analytic_output_numel(conv, torch.randn(1, 3, 2, 2)) is None
    good_conv = nn.Conv2d(3, 6, 3, padding=1)
    assert _analytic_output_numel(good_conv, torch.randn(2, 3, 8, 8)) == 768

    assert _analytic_output_numel(nn.ReLU(), torch.randn(2, 2)) is None


def test_static_output_scale_default_grid_and_nonfinite() -> None:
    """MKT-1361: absent/zero stats take the default +/-4 grid (line 431).

    ``None`` stats and stats whose observed maximum is zero both fall back
    to the documented default grid, bit-identical to the constructors'
    scale; an infinite percentile makes the scale non-finite, which the
    helper reports as ``None`` so lattice bounds decline instead of
    pruning on a fabricated grid.
    """
    sym_default, _, _, _ = _calibrated_activation_grid(4.0, 4.0, -4.0, 4.0, False)
    asym_default, _, _, _ = _calibrated_activation_grid(4.0, 4.0, -4.0, 4.0, True)
    sym_expected = float(torch.tensor(sym_default, dtype=torch.float32).item())
    asym_expected = float(torch.tensor(asym_default, dtype=torch.float32).item())
    assert _static_output_scale(None, False) == sym_expected
    assert _static_output_scale(None, True) == asym_expected

    zero_stats = _stats(torch.zeros(2, 4))
    assert zero_stats.max_abs_activation == 0.0
    assert _static_output_scale(zero_stats, False) == sym_expected

    inf_stats = _stats(torch.randn(2, 4))
    inf_stats.percentile_999_abs = float("inf")
    assert _static_output_scale(inf_stats, False) is None


def test_unknown_scheme_pruned_at_build_with_unsupported_reason() -> None:
    """MKT-1361: a scheme outside the enum never becomes a candidate.

    ``_scheme_supported_on`` mirrors the build dispatch, which answers
    ``True`` for every scheme on a Linear, so an unknown spelling survives
    analytic pruning (it has no byte bound) and is pruned only when the
    builder returns ``None`` -- recorded as ``unsupported_scheme`` with
    FP32 the sole candidate, never as a candidate failure.
    """
    torch.manual_seed(31)
    lin = nn.Linear(16, 8)
    config = QuantizationConfig(
        candidate_schemes=[QuantScheme.FP32, cast(QuantScheme, "bogus")],
        min_weight_elements=0,
        protected_module_patterns=[],
    )
    stats = PlannerCostStats()
    failures: list = []
    _, candidates = _evaluate_layer_candidates(
        "fc", lin, config, None, cost_stats=stats, failures=failures
    )
    assert [c.scheme for c in candidates] == [QuantScheme.FP32]
    assert stats.pruned_before_eval_by_reason == {"unsupported_scheme": 1}
    assert stats.candidate_attempts == 2
    assert stats.candidate_evals == 1
    assert failures == []
    _assert_identity(stats)


def _zero_weight_fixture(
    seed: int, bias: bool = True, dtype: torch.dtype = torch.float32
) -> tuple[nn.Linear, CalibrationProfile]:
    torch.manual_seed(seed)
    lin = nn.Linear(16, 8, bias=bias, dtype=dtype)
    with torch.no_grad():
        lin.weight.zero_()
    x = torch.randn(8, 16).to(dtype)
    profile = CalibrationProfile(layer_stats={"fc": _stats(x.float())})
    return lin, profile


_DEGENERATE_SCHEMES = [
    QuantScheme.FP32,
    QuantScheme.BF16,
    QuantScheme.INT8_STATIC_QDQ,
    QuantScheme.INT8_DYNAMIC,
    QuantScheme.INT8_WEIGHT_ONLY,
    QuantScheme.FP8_E4M3_QDQ,
]


def test_degenerate_bias_free_strictness_by_solver_mode() -> None:
    """MKT-1361: with no bias, distortion-positive is False for every scheme.

    Weight-only ties static on benefit (352 bytes) and beats it on latency
    only, so the operative solver's strictness edge decides static's fate:
    direct-call mode (one edge of three) and quality mode (benefit or
    distortion edge -- neither holds) retain static at exactly zero
    distortion, while latency mode (latency edge holds) prunes it as
    ``degenerate_dominated``. This pins both mode branches against the
    same measured candidates.
    """
    outcomes = {}
    for mode, kwargs in (
        ("direct", {}),
        ("quality", {"distortion_budget": 10.0}),
        ("latency", {"latency_cap_ms": 1e9}),
    ):
        lin, profile = _zero_weight_fixture(13, bias=False)
        config = QuantizationConfig(
            candidate_schemes=list(_DEGENERATE_SCHEMES),
            min_weight_elements=0,
            protected_module_patterns=[],
        )
        stats = PlannerCostStats()
        _, candidates = _evaluate_layer_candidates(
            "fc", lin, config, profile, cost_stats=stats, **kwargs
        )
        outcomes[mode] = (candidates, stats)

    direct_cands, direct_stats = outcomes["direct"]
    assert [c.scheme for c in direct_cands] == [
        QuantScheme.FP32,
        QuantScheme.INT8_STATIC_QDQ,
        QuantScheme.INT8_WEIGHT_ONLY,
        QuantScheme.FP8_E4M3_QDQ,
    ]
    assert direct_stats.pruned_before_eval_by_reason == {"degenerate_dominated": 2}
    static_cand = next(
        c for c in direct_cands if c.scheme == QuantScheme.INT8_STATIC_QDQ
    )
    wo_cand = next(c for c in direct_cands if c.scheme == QuantScheme.INT8_WEIGHT_ONLY)
    assert static_cand.distortion == 0.0
    assert static_cand.benefit_score == wo_cand.benefit_score == 352.0
    assert wo_cand.latency_ms < static_cand.latency_ms
    _assert_identity(direct_stats)

    quality_cands, quality_stats = outcomes["quality"]
    assert [c.scheme for c in quality_cands] == [c.scheme for c in direct_cands]
    assert quality_stats.pruned_before_eval_by_reason == {"degenerate_dominated": 2}
    _assert_identity(quality_stats)

    latency_cands, latency_stats = outcomes["latency"]
    assert [c.scheme for c in latency_cands] == [
        QuantScheme.FP32,
        QuantScheme.INT8_WEIGHT_ONLY,
        QuantScheme.FP8_E4M3_QDQ,
    ]
    assert latency_stats.pruned_before_eval_by_reason == {"degenerate_dominated": 3}
    _assert_identity(latency_stats)


def test_degenerate_fp16_layer_static_distortion_not_positive_pruned() -> None:
    """MKT-1361: on a float16 layer static's grid distance declines.

    The degenerate distortion-positive check is only defined for float32
    static output on the emitted lattice; a float16 weight takes the
    dtype guard and reports not-positive, so static (tied with
    weight-only on benefit, beaten only on latency) is retained with its
    measured distortion instead of being degenerate-pruned, while BF16
    (no bytes saved) and dynamic (strictly dominated) are pruned.
    """
    lin, profile = _zero_weight_fixture(13, dtype=torch.float16)
    config = QuantizationConfig(
        candidate_schemes=list(_DEGENERATE_SCHEMES),
        min_weight_elements=0,
        protected_module_patterns=[],
    )
    stats = PlannerCostStats()
    _, candidates = _evaluate_layer_candidates(
        "fc", lin, config, profile, cost_stats=stats
    )
    assert [c.scheme for c in candidates] == [
        QuantScheme.FP32,
        QuantScheme.INT8_STATIC_QDQ,
        QuantScheme.INT8_WEIGHT_ONLY,
        QuantScheme.FP8_E4M3_QDQ,
    ]
    assert stats.pruned_before_eval_by_reason == {
        "no_bytes_saved": 1,
        "degenerate_dominated": 1,
    }
    static_cand = next(
        c for c in candidates if c.scheme == QuantScheme.INT8_STATIC_QDQ
    )
    assert static_cand.distortion > 0.0
    assert static_cand.sqnr_db < 120.0
    for scheme in (QuantScheme.INT8_WEIGHT_ONLY, QuantScheme.FP8_E4M3_QDQ):
        assert next(c for c in candidates if c.scheme == scheme).distortion == 0.0
    _assert_identity(stats)


def test_degenerate_nonfinite_output_scale_declines_static_prune() -> None:
    """MKT-1361: an unusable output scale makes static not-positive.

    With an infinite calibration percentile the static output scale is
    ``None``; the degenerate check then reports no positive distortion
    (whereas the finite-scale baseline of
    ``test_degenerate_zero_weight_pruning_keeps_tied_candidates`` prunes
    static), so static survives analytic pruning and is attempted -- and
    recorded as a candidate failure when its forward cannot be priced --
    instead of being degenerate-pruned.
    """
    lin, _profile = _zero_weight_fixture(13, bias=True)
    # Same seeded input as the fixture, with an infinite percentile.
    torch.manual_seed(13)
    _ = nn.Linear(16, 8, bias=True)
    x = torch.randn(8, 16)
    stats_in = _stats(x)
    stats_in.percentile_999_abs = float("inf")
    assert _static_output_scale(stats_in, False) is None
    profile = CalibrationProfile(layer_stats={"fc": stats_in})
    config = QuantizationConfig(
        candidate_schemes=list(_DEGENERATE_SCHEMES),
        min_weight_elements=0,
        protected_module_patterns=[],
    )
    stats = PlannerCostStats()
    failures: list = []
    _, candidates = _evaluate_layer_candidates(
        "fc", lin, config, profile, cost_stats=stats, failures=failures
    )
    assert [c.scheme for c in candidates] == [
        QuantScheme.FP32,
        QuantScheme.INT8_WEIGHT_ONLY,
        QuantScheme.FP8_E4M3_QDQ,
    ]
    assert stats.pruned_before_eval_by_reason == {"degenerate_dominated": 2}
    assert len(failures) == 1
    assert failures[0].scheme == QuantScheme.INT8_STATIC_QDQ
    assert failures[0].error.startswith("ValueError")
    _assert_identity(stats)


def test_degenerate_scheme_without_byte_bound_survives_to_build() -> None:
    """MKT-1361: a scheme with no byte bound is not degenerate-pruned.

    The degenerate loop skips schemes absent from the byte-bound table
    (there is no benefit/latency bound to dominate with); an unknown
    spelling therefore survives that loop and is pruned only at build
    time as ``unsupported_scheme``, leaving the zero-distortion FP8
    candidate evaluated at exactly zero distortion.
    """
    lin, profile = _zero_weight_fixture(13, bias=True)
    config = QuantizationConfig(
        candidate_schemes=[
            QuantScheme.FP32,
            QuantScheme.FP8_E4M3_QDQ,
            cast(QuantScheme, "bogus"),
        ],
        min_weight_elements=0,
        protected_module_patterns=[],
    )
    stats = PlannerCostStats()
    failures: list = []
    _, candidates = _evaluate_layer_candidates(
        "fc", lin, config, profile, cost_stats=stats, failures=failures
    )
    assert [c.scheme for c in candidates] == [
        QuantScheme.FP32,
        QuantScheme.FP8_E4M3_QDQ,
    ]
    fp8_cand = next(c for c in candidates if c.scheme == QuantScheme.FP8_E4M3_QDQ)
    assert fp8_cand.distortion == 0.0
    assert stats.pruned_before_eval_by_reason == {"unsupported_scheme": 1}
    assert failures == []
    _assert_identity(stats)


def test_static_grid_dominated_pruned_in_latency_mode() -> None:
    """MKT-1361: latency-mode strictness edge for the static grid prune.

    Same dominated-static fixture as the quality-mode test, driven with
    a latency cap and no distortion budget: static is built, its forward
    is skipped, and the reason is ``static_grid_dominated`` because a
    measured candidate beats it on latency or on distortion below the
    grid lower bound.
    """
    torch.manual_seed(11)
    lin = nn.Linear(32, 32)
    x = torch.randn(8, 32)
    profile = CalibrationProfile(layer_stats={"fc": _stats(x)})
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
    stats = PlannerCostStats()
    orig_bytes, candidates = _evaluate_layer_candidates(
        "fc", lin, config, profile, cost_stats=stats, latency_cap_ms=1e9
    )
    assert [c.scheme for c in candidates] == [
        QuantScheme.FP32,
        QuantScheme.INT8_DYNAMIC,
        QuantScheme.INT8_WEIGHT_ONLY,
    ]
    assert stats.pruned_before_eval_by_reason == {"static_grid_dominated": 1}
    assert stats.candidate_attempts == 4
    assert stats.candidate_evals == 3
    assert stats.forward_evals == 3
    _assert_identity(stats)

    oracle = _oracle_static_candidate(lin, _stats(x), orig_bytes)
    qmod = build_quantized_module(lin, QuantScheme.INT8_STATIC_QDQ, stats=_stats(x))
    assert qmod is not None
    out_scale = float(qmod.out_scale.item())  # type: ignore[attr-defined]
    x_eval = _stats(x).sample_inputs
    with torch.no_grad():
        y_ref = lin(x_eval).float()
    dlb = _static_grid_distortion_lower_bound(
        y_ref,
        out_scale,
        1.0 / max(x_eval.shape[0], 1),
        1.0,
        _DISTORTION_INFLATION[QuantScheme.INT8_STATIC_QDQ],
    )
    assert 0.0 < dlb <= oracle.distortion
    assert any(
        c.benefit_score >= oracle.benefit_score
        and c.latency_ms <= oracle.latency_ms
        and c.distortion <= dlb
        and (c.latency_ms < oracle.latency_ms or c.distortion < dlb)
        for c in candidates
    )


def test_static_nonfinite_grid_bound_cannot_prune() -> None:
    """MKT-1361: a non-finite distortion lower bound declines to prune.

    An infinite weight makes the reference output non-finite, so the
    grid lower bound is not finite; the planner must not prune on it and
    instead spends the static forward, yielding a retained candidate
    whose priced distortion is infinite.
    """
    torch.manual_seed(12)
    lin = nn.Linear(32, 32)
    with torch.no_grad():
        lin.weight[0, 0] = float("inf")
    x = torch.randn(8, 32)
    stats_in = _stats(x)
    profile = CalibrationProfile(layer_stats={"fc": stats_in})
    config = QuantizationConfig(
        candidate_schemes=[QuantScheme.FP32, QuantScheme.INT8_STATIC_QDQ],
        min_weight_elements=0,
        protected_module_patterns=[],
    )
    qmod = build_quantized_module(lin, QuantScheme.INT8_STATIC_QDQ, stats=stats_in)
    assert qmod is not None
    out_scale = _static_output_scale(stats_in, False)
    assert out_scale is not None
    with torch.no_grad():
        y_ref = lin(x).float()
    dlb = _static_grid_distortion_lower_bound(
        y_ref,
        out_scale,
        1.0 / max(x.shape[0], 1),
        stats_in.amplification_factor,
        _DISTORTION_INFLATION[QuantScheme.INT8_STATIC_QDQ],
    )
    assert not math.isfinite(dlb)

    stats = PlannerCostStats()
    _, candidates = _evaluate_layer_candidates(
        "fc", lin, config, profile, cost_stats=stats
    )
    assert [c.scheme for c in candidates] == [
        QuantScheme.FP32,
        QuantScheme.INT8_STATIC_QDQ,
    ]
    assert stats.pruned_before_eval == 0
    static_cand = candidates[1]
    assert math.isinf(static_cand.distortion)
    assert math.isnan(static_cand.sqnr_db)
    _assert_identity(stats)


def test_static_grid_bound_overflow_falls_through_then_propagates() -> None:
    """MKT-1361: an overflowing grid bound falls through to the forward.

    ``amp ** 2`` inside the grid-bound computation overflows for an
    absurd amplification factor; the bound attempt is caught and the
    planner falls through to the ordinary static forward, whose own
    pricing overflow propagates (it is not one of the recorded
    candidate-failure types). The attempt/forward counters pin that the
    fallback forward was actually started.
    """
    torch.manual_seed(12)
    lin = nn.Linear(32, 32)
    x = torch.randn(8, 32)
    stats_in = _stats(x)
    stats_in.amplification_factor = 1e200
    profile = CalibrationProfile(layer_stats={"fc": stats_in})
    config = QuantizationConfig(
        candidate_schemes=[QuantScheme.FP32, QuantScheme.INT8_STATIC_QDQ],
        min_weight_elements=0,
        protected_module_patterns=[],
    )
    stats = PlannerCostStats()
    failures: list = []
    # CPython float-pow overflow wording is platform/libc dependent:
    # Windows reports "(34, 'Result too large')" while Linux/glibc reports
    # ERANGE as "(34, 'Numerical result out of range')". Pin both wordings
    # so the pattern cannot silently narrow to one platform; the raised
    # type (OverflowError) is the platform-independent assertion.
    overflow_pattern = "Result too large|Numerical result out of range"
    assert re.search(overflow_pattern, "(34, 'Result too large')")
    assert re.search(overflow_pattern, "(34, 'Numerical result out of range')")
    with pytest.raises(OverflowError, match=overflow_pattern):
        _evaluate_layer_candidates(
            "fc", lin, config, profile, cost_stats=stats, failures=failures
        )
    assert stats.candidate_attempts == 2
    assert stats.forward_evals == 2
    assert stats.candidate_evals == 1
    assert stats.candidate_failures == 0
    assert failures == []
