# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Sensitivity-aware mixed-precision planner with SmoothQuant, Conv2d QDQ, and kinematic head safety.

Scheme selection optimizes deterministic byte savings under a measured
calibration-distortion budget. Runtime speed is a property of the target
runtime and must be measured on it; this planner never assumes a speed factor.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import torch
import torch.fx as fx
import torch.nn as nn

from markat.backends.profiles import QDQDialect, TargetBackendProfile
from markat.calibration.profiler import CalibrationProfile, _output_reference_tensor
from markat.config import HardwareProfile, QuantScheme, QuantizationConfig
from markat.cost_model import _dtype_bytes
from markat.passes.folding import _set_submodule
from markat.quantization.ops import (
    _evaluate_quantized,
    build_quantized_module,
    chunked_quantized_forwards,
)
from markat.quantization.gptq import GPTQ_SUPPORTED_SCHEMES, hessian_for_module
from markat.quantization.protection import is_protected_module
from markat.quantization.smoothing import (
    apply_hadamard_lowrank_smoothing,
    apply_smoothquant_migration,
)
from markat.quantization.rotations import apply_residual_stream_rotations
from markat.quantization.scaling import apply_awq_scaling
from markat.report import FidelityMetrics, LayerQuantDecision, RewriteEvent


_MEET_QUALITY = "meet_quality_maximize_speed"
_MEET_LATENCY = "meet_latency_maximize_quality"

# MKT-1338: FP8 (E4M3) QDQ activation scales are calibrated to the observed
# activation range, so per-layer distortion is measured only on in-range
# calibration inputs. On an iterative (rollout) consumer the state drifts
# outside that range and clipped activations saturate: on the MKT-1338
# fixture (multi-layer velocity model, 10-step Euler rollout, single-batch
# calibration) measured rollout distortion energy exceeds the sum of
# isolated estimates by 12.5x (FP8-all) and the planner-selected mixed
# assignment's rollout SQNR sits 12.9 dB below its single-step SQNR
# (19.5x energy), while FP16 (no calibrated activation clip) measures
# 0.58x. The planner has no rollout semantics for arbitrary model
# signatures, so single-step verification cannot observe this; instead
# FP8 candidates are priced at 20x isolated distortion -- conservative
# against both fixture measurements -- until calibration covers the
# operating distribution.
_FP8_DISTORTION_INFLATION = 20.0

# MKT-1339: INT8-static QDQ shares the calibrated-clip class -- its
# per-tensor activation scale is ``amax / 127`` from the calibration batch
# (plus a calibrated output Q/DQ boundary), so activations that drift past
# that range saturate exactly as FP8's do; per-out-channel weight scales do
# not protect the activation clip. Measured on the same MKT-1338 fixture
# (single-batch calibration, 10-step rollout; ratio = rollout distortion
# energy / single-step distortion energy): 125.4x on the canonical seed,
# 33.0x / 37.2x / 10.5x / 142.0x / 91.9x on seeds 1339 / 42 / 7 / 2024 /
# 123 -- materially worse than FP8's 12.5x canonical because the in-range
# INT8 error is far smaller (single-step SQNR ~31 dB vs FP8 ~21 dB) while
# saturated rollout SQNR lands at the same ~11 dB. Oracle recalibration on
# the reference rollout states recovers 34-64x of the rollout error across
# seeds, so calibration drift, not error compounding, dominates. INT8-static
# candidates are therefore priced at 150x isolated distortion --
# conservative against every measured seed and within 2x of the canonical
# measurement -- until calibration covers the operating distribution.
_INT8_STATIC_DISTORTION_INFLATION = 150.0

# Calibrated-clip schemes priced at measured rollout distortion (above).
_DISTORTION_INFLATION: dict[QuantScheme, float] = {
    QuantScheme.FP8_E4M3_QDQ: _FP8_DISTORTION_INFLATION,
    QuantScheme.INT8_STATIC_QDQ: _INT8_STATIC_DISTORTION_INFLATION,
}

# MKT-1338: QDQ overhead sweeps over the activation tensors, counted from
# the exported ONNX census of each scheme's Linear lowering (one Gemm plus
# elementwise Cast/Div/Clip/Mul/QuantizeLinear/DequantizeLinear nodes;
# weight-side Cast/Mul on static initializers fold at export and are not
# priced). Each pass is one deterministic elementwise sweep (1 flop and
# 4 bytes of FP32 traffic per element) added to the roofline latency.
_QDQ_OVERHEAD_PASSES: dict[QuantScheme, tuple[int, int]] = {
    QuantScheme.FP32: (0, 0),
    QuantScheme.FP16: (1, 1),
    QuantScheme.BF16: (1, 1),
    QuantScheme.FP8_E4M3_QDQ: (5, 1),
    QuantScheme.INT8_STATIC_QDQ: (1, 2),
    QuantScheme.INT8_DYNAMIC: (5, 2),
    QuantScheme.INT8_WEIGHT_ONLY: (0, 0),
    QuantScheme.INT4_GROUPWISE: (1, 1),
}


def _effective_floors(config: QuantizationConfig) -> tuple[float, float, int]:
    """MKT-1372: per-graph floors after the cross-graph energy split.

    When a bundle's output is composed serially from ``G`` independently
    quantized graphs (scene cache feeding every denoise step), the error
    energies add while the signal energy does not, so pricing every graph
    at the full bundle floor lets the composition miss it by up to
    ``10*log10(G)`` dB. Each graph is therefore priced at
    ``min_sqnr_db + 10*log10(G)`` with the matching relative-L2 cap
    ``max_relative_l2_error / sqrt(G)`` -- both energy budgets scale by
    exactly ``1/G``. ``G = 1`` (unset, the single-graph default) returns
    the configured floors unchanged. This is pricing only: no rollout is
    ever evaluated inside the planner.
    """
    count = config.cross_graph_count
    if count is None:
        count = 1
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValueError(
            f"cross_graph_count must be a positive int or None, got {count!r}"
        )
    if count == 1:
        return config.min_sqnr_db, config.max_relative_l2_error, 1
    return (
        config.min_sqnr_db + 10.0 * math.log10(count),
        config.max_relative_l2_error / math.sqrt(count),
        count,
    )


def _qdq_overhead_work(
    scheme: QuantScheme, in_elems: int, out_elems: int
) -> tuple[float, float]:
    """Deterministic (flops, bytes) of a scheme's QDQ activation sweeps."""
    in_passes, out_passes = _QDQ_OVERHEAD_PASSES.get(scheme, (0, 0))
    elems = in_passes * int(in_elems) + out_passes * int(out_elems)
    return float(elems), float(elems * 4)


@dataclass
class _CandidateEval:
    scheme: QuantScheme
    quantized_bytes: int
    benefit_score: float
    distortion: float
    sqnr_db: float
    # MKT-305: deterministic roofline latency cost in ms (see
    # ``_roofline_latency_ms``); 0.0 for hand-built candidates.
    latency_ms: float = 0.0


@dataclass
class PlannerCostStats:
    """Exact deterministic planner work counters (MKT-1341).

    ``layers`` is the eligible Linear/Conv2d count. ``scheme_slots`` sums the
    per-layer scheme list lengths (FP32 always included, protected layers
    restricted). ``candidate_attempts`` counts scheme-loop iterations that
    reached build/evaluation (the static-QDQ-without-stats skip excluded).
    ``candidate_evals`` counts candidates actually appended (FP32 included).
    ``forward_evals`` counts module forwards started: one reference forward
    per layer plus one quantized forward per non-FP32 candidate whose build
    succeeded. ``candidate_failures`` counts build/evaluation exceptions.
    ``end_to_end_measures`` counts guardrail verification rounds and
    ``guardrail_upgrades`` the upgrades they applied.
    """

    layers: int = 0
    scheme_slots: int = 0
    candidate_attempts: int = 0
    candidate_evals: int = 0
    forward_evals: int = 0
    candidate_failures: int = 0
    end_to_end_measures: int = 0
    guardrail_upgrades: int = 0

    def to_counters(self) -> dict[str, int]:
        """Plain ``planner_*`` counter dict for report attribution."""
        return {
            "planner_layers": self.layers,
            "planner_scheme_slots": self.scheme_slots,
            "planner_candidate_attempts": self.candidate_attempts,
            "planner_candidate_evals": self.candidate_evals,
            "planner_forward_evals": self.forward_evals,
            "planner_candidate_failures": self.candidate_failures,
            "planner_end_to_end_measures": self.end_to_end_measures,
            "planner_guardrail_upgrades": self.guardrail_upgrades,
        }


@dataclass
class _CandidateEvalFailure:
    """One scheme's build/evaluation failure for one layer (MKT-1315).

    Recorded so the planner can surface it as a ``RewriteEvent`` instead of
    aborting simplification (or silently swallowing the failure); the FP32
    candidate remains available for the layer.
    """

    layer_name: str
    scheme: QuantScheme
    error: str


def _roofline_latency_ms(flops: float, mem_bytes: float, hardware: HardwareProfile) -> float:
    """Roofline latency in ms from the cost model's work units.

    Units mapping (the cost model emits FLOPs and bytes; the declared
    ``HardwareProfile`` peaks convert them): 1 TFLOP/s = 1e9 FLOP/ms and
    1 GB/s = 1e6 byte/ms, so ``latency = max(flops / peak_rate,
    mem_bytes / bandwidth) + launch_overhead``. These are declared-profile
    figures, never measured runtime values; the planner trades on this
    deterministic observable only.
    """
    flops_per_ms = max(float(hardware.peak_tflops_fp32), 1e-12) * 1e9
    bytes_per_ms = max(float(hardware.memory_bandwidth_gbps), 1e-12) * 1e6
    return max(flops / flops_per_ms, mem_bytes / bytes_per_ms) + float(
        hardware.kernel_launch_overhead_us
    ) / 1000.0


def _layer_work_flops(mod: nn.Module, x_eval: torch.Tensor, y_ref: torch.Tensor) -> float:
    """Exact MAC FLOPs for a Linear/Conv2d candidate evaluation batch."""
    assert isinstance(mod, (nn.Linear, nn.Conv2d))
    if isinstance(mod, nn.Linear):
        return 2.0 * x_eval.numel() * mod.out_features
    return (
        2.0
        * y_ref.numel()
        * (mod.in_channels // mod.groups)
        * math.prod(mod.kernel_size)
    )


def _evaluate_layer_candidates(
    name: str,
    mod: nn.Module,
    config: QuantizationConfig,
    profile: CalibrationProfile | None,
    asymmetric_activation: bool = False,
    hardware: HardwareProfile | None = None,
    failures: list[_CandidateEvalFailure] | None = None,
    cost_stats: PlannerCostStats | None = None,
) -> tuple[int, list[_CandidateEval]]:
    """Measure byte savings and activation-aware distortion across Linear or Conv2d candidates.

    A single non-FP32 candidate whose build or evaluation raises
    (``RuntimeError``/``TypeError``/``ValueError``) is skipped and, when
    ``failures`` is supplied, recorded there; the remaining candidates —
    FP32 is always evaluated first — still decide the layer (MKT-1315).
    Failures in the shared setup before the scheme loop (reference output,
    work accounting) are not candidate failures and still propagate.
    """
    assert isinstance(mod, (nn.Linear, nn.Conv2d))
    orig_bytes = mod.weight.numel() * _dtype_bytes(mod.weight.dtype)
    if mod.bias is not None:
        orig_bytes += mod.bias.numel() * _dtype_bytes(mod.bias.dtype)

    stats = profile.layer_stats.get(name) if profile is not None else None
    amp = stats.amplification_factor if stats is not None else 1.0
    # MKT-302: the layer's calibration Hessian feeds GPTQ candidate builds
    # when opted in; without a profile (or a recorded Hessian) candidates
    # round-to-nearest exactly as before.
    layer_hessian = hessian_for_module(mod, stats) if config.enable_gptq else None

    # Prepare evaluation input X
    if stats is not None and stats.sample_inputs.numel() > 0:
        x_eval = stats.sample_inputs.to(device=mod.weight.device, dtype=mod.weight.dtype)
    else:
        gen = torch.Generator(device="cpu").manual_seed(42)
        if isinstance(mod, nn.Linear):
            x_eval = torch.randn((64, mod.in_features), generator=gen, dtype=torch.float32).to(
                device=mod.weight.device, dtype=mod.weight.dtype
            )
        else:
            x_eval = torch.randn((4, mod.in_channels, 16, 16), generator=gen, dtype=torch.float32).to(
                device=mod.weight.device, dtype=mod.weight.dtype
            )

    if cost_stats is not None:
        cost_stats.forward_evals += 1
    with torch.no_grad():
        y_ref = mod(x_eval).float()
        ref_energy = float(y_ref.pow(2).sum().item())
        scale_to_batch = 1.0 / max(x_eval.shape[0], 1)

    hw = hardware if hardware is not None else HardwareProfile()
    work_flops = _layer_work_flops(mod, x_eval, y_ref)
    activation_bytes = (x_eval.numel() + y_ref.numel()) * _dtype_bytes(mod.weight.dtype)

    is_protected = is_protected_module(name, config.protected_module_patterns)
    allowed_for_layer = (
        [s for s in config.candidate_schemes if s in config.protected_allowed_schemes]
        if is_protected
        else list(config.candidate_schemes)
    )
    schemes = list(dict.fromkeys([QuantScheme.FP32] + allowed_for_layer))
    if cost_stats is not None:
        cost_stats.scheme_slots += len(schemes)

    candidates: list[_CandidateEval] = []
    for scheme in schemes:
        # Static QDQ requires real calibration stats unless explicitly allowed without stats
        if scheme == QuantScheme.INT8_STATIC_QDQ and stats is None:
            continue

        if cost_stats is not None:
            cost_stats.candidate_attempts += 1
        if scheme == QuantScheme.FP32:
            candidates.append(
                _CandidateEval(
                    scheme=QuantScheme.FP32,
                    quantized_bytes=orig_bytes,
                    benefit_score=0.0,
                    distortion=0.0,
                    sqnr_db=120.0,
                    latency_ms=_roofline_latency_ms(
                        work_flops, orig_bytes + activation_bytes, hw
                    ),
                )
            )
            if cost_stats is not None:
                cost_stats.candidate_evals += 1
            continue

        try:
            qmod = build_quantized_module(
                mod,
                scheme,
                int4_group_size=config.int4_group_size,
                stats=stats,
                asymmetric_activation=asymmetric_activation,
                hessian=layer_hessian,
                gptq_damp_percent=config.gptq_damp_percent,
                gptq_block_size=config.gptq_block_size,
                gptq_act_order=config.gptq_act_order,
            )
            if qmod is None:
                continue

            qbytes = (
                qmod.effective_parameter_bytes()
                if hasattr(qmod, "effective_parameter_bytes")
                else orig_bytes
            )
            if cost_stats is not None:
                cost_stats.forward_evals += 1
            with torch.no_grad():
                y_q = _evaluate_quantized(qmod, x_eval).float()
                err_energy = float((y_ref - y_q).pow(2).sum().item())

            if err_energy <= 1e-18:
                sqnr = 120.0
            else:
                sqnr = 10.0 * math.log10(max(ref_energy, 1e-12) / err_energy)

            est_global_distortion = err_energy * scale_to_batch * (amp ** 2)
            inflation = _DISTORTION_INFLATION.get(scheme, 1.0)
            if inflation != 1.0:
                # MKT-1338/1339: price calibrated-clip schemes at their
                # measured rollout distortion, not their in-range isolated
                # distortion (see the constants).
                est_global_distortion *= inflation
                if sqnr < 120.0:
                    sqnr -= 10.0 * math.log10(inflation)
            bytes_saved = max(orig_bytes - qbytes, 0)
            # Benefit is deterministic byte savings only. A throughput multiplier
            # would be a fabricated speed claim: speed must be measured per target.
            benefit = float(bytes_saved)

            ov_flops, ov_bytes = _qdq_overhead_work(
                scheme, x_eval.numel(), y_ref.numel()
            )
            candidates.append(
                _CandidateEval(
                    scheme=scheme,
                    quantized_bytes=qbytes,
                    benefit_score=benefit,
                    distortion=est_global_distortion,
                    sqnr_db=sqnr,
                    latency_ms=_roofline_latency_ms(
                        work_flops + ov_flops,
                        qbytes + activation_bytes + ov_bytes,
                        hw,
                    ),
                )
            )
            if cost_stats is not None:
                cost_stats.candidate_evals += 1
        except (RuntimeError, TypeError, ValueError) as exc:
            # MKT-1315: one bad scheme must not abort simplification. Record
            # the failure for the report surface and keep the candidates
            # that did evaluate (FP32 first among them).
            if cost_stats is not None:
                cost_stats.candidate_failures += 1
            if failures is not None:
                failures.append(
                    _CandidateEvalFailure(
                        layer_name=name,
                        scheme=scheme,
                        error=f"{type(exc).__name__}: {exc}",
                    )
                )
            qmod = None
            continue
        # Release the candidate buffers before the next scheme is built; otherwise
        # one full quantized copy stays alive through the next construction.
        del y_q, qmod

    return orig_bytes, candidates


def _solve_latency_knapsack(
    layer_names: list[str],
    all_candidates: dict[str, list[_CandidateEval]],
    max_latency_ms: float,
) -> dict[str, _CandidateEval]:
    """Exact Pareto DP minimizing total distortion subject to a latency cap.

    States are ``(latency_ms, distortion, choices)``; dominated states
    (another state no slower and no more distorting) are pruned each layer,
    so the result is the budget-feasible optimum -- no bucket rounding.
    When even the cheapest assignment exceeds the cap, fall back to the
    per-layer minimum-latency candidate (the minimum total latency).
    """
    states: list[tuple[float, float, tuple[int, ...]]] = [(0.0, 0.0, ())]
    for name in layer_names:
        expanded: list[tuple[float, float, tuple[int, ...]]] = []
        for latency, distortion, choices in states:
            for c_idx, cand in enumerate(all_candidates[name]):
                total_latency = latency + cand.latency_ms
                if total_latency <= max_latency_ms:
                    expanded.append(
                        (total_latency, distortion + cand.distortion, choices + (c_idx,))
                    )
        if not expanded:
            return {
                n: min(all_candidates[n], key=lambda c: (c.latency_ms, c.distortion))
                for n in layer_names
            }
        expanded.sort(key=lambda s: (s[0], s[1]))
        states = []
        best_distortion = math.inf
        for state in expanded:
            if state[1] < best_distortion:
                states.append(state)
                best_distortion = state[1]

    _, _, best_choices = min(states, key=lambda s: (s[1], s[0]))
    return {
        name: all_candidates[name][c_idx]
        for name, c_idx in zip(layer_names, best_choices)
    }


def _solve_multiple_choice_knapsack(
    layer_names: list[str],
    all_candidates: dict[str, list[_CandidateEval]],
    distortion_budget: float,
    num_buckets: int = 400,
    *,
    mode: str = _MEET_QUALITY,
    max_latency_ms: float | None = None,
) -> dict[str, _CandidateEval]:
    """Multiple-choice knapsack in quality or latency mode.

    ``meet_quality_maximize_speed`` (default, legacy): bucketed DP
    maximizing benefit (deterministic byte savings) within
    ``distortion_budget`` -- decisions are unchanged from the pre-MKT-305
    solver. ``meet_latency_maximize_quality``: exact Pareto DP minimizing
    total distortion subject to total ``latency_ms <= max_latency_ms``
    (the distortion budget is then unused).
    """
    if mode not in (_MEET_QUALITY, _MEET_LATENCY):
        raise ValueError(
            f"mode must be {_MEET_QUALITY!r} or {_MEET_LATENCY!r}, got {mode!r}"
        )
    if mode == _MEET_LATENCY:
        if max_latency_ms is None or max_latency_ms <= 0:
            raise ValueError("max_latency_ms must be positive in latency mode")
        return _solve_latency_knapsack(layer_names, all_candidates, float(max_latency_ms))
    if distortion_budget <= 0 or not layer_names:
        return {name: all_candidates[name][0] for name in layer_names}

    neg_inf = -1e30
    dp: list[float] = [0.0] + [neg_inf] * num_buckets
    backptr: list[list[int]] = []

    for name in layer_names:
        cands = all_candidates[name]
        next_dp = [neg_inf] * (num_buckets + 1)
        layer_ptr = [0] * (num_buckets + 1)

        for b in range(num_buckets + 1):
            if dp[b] <= neg_inf / 2:
                continue
            for c_idx, cand in enumerate(cands):
                cost_bins = (
                    0
                    if cand.distortion == 0.0
                    else int(math.ceil((cand.distortion / max(distortion_budget, 1e-18)) * num_buckets))
                )
                nb = b + cost_bins
                if nb <= num_buckets:
                    val = dp[b] + cand.benefit_score
                    if val > next_dp[nb]:
                        next_dp[nb] = val
                        layer_ptr[nb] = c_idx

        dp = next_dp
        backptr.append(layer_ptr)

    best_b = max(range(num_buckets + 1), key=lambda b: dp[b])
    if dp[best_b] <= neg_inf / 2:
        return {name: all_candidates[name][0] for name in layer_names}

    chosen: dict[str, _CandidateEval] = {}
    curr_b = best_b
    for idx in range(len(layer_names) - 1, -1, -1):
        name = layer_names[idx]
        c_idx = backptr[idx][curr_b]
        cand = all_candidates[name][c_idx]
        chosen[name] = cand
        cost_bins = (
            0
            if cand.distortion == 0.0
            else int(math.ceil((cand.distortion / max(distortion_budget, 1e-18)) * num_buckets))
        )
        curr_b = max(curr_b - cost_bins, 0)

    return chosen


def _measure_end_to_end_fidelity(
    gm: fx.GraphModule,
    verification_batches: list[tuple[Any, ...]],
    reference_outputs: list[torch.Tensor],
) -> FidelityMetrics | None:
    if not verification_batches or not reference_outputs:
        return None
    ref_cat: list[torch.Tensor] = []
    approx_cat: list[torch.Tensor] = []
    with chunked_quantized_forwards(gm), torch.no_grad():
        for batch, ref_t in zip(verification_batches, reference_outputs):
            raw = gm(*batch)
            # MKT-1370: compare *every* tensor output (reference tensors are
            # stored batch-flattened by the profiler/simplifier); a primary
            # output that still passes must not certify the others.
            app_t = _output_reference_tensor(raw)
            if app_t is not None:
                if app_t.numel() != ref_t.numel():
                    return None
                ref_cat.append(ref_t.detach().float().reshape(-1).cpu())
                approx_cat.append(app_t.detach().float().reshape(-1).cpu())
    if not ref_cat:
        return None
    return FidelityMetrics.compute(torch.cat(ref_cat), torch.cat(approx_cat))


def run_mixed_precision_quantization(
    gm: fx.GraphModule,
    config: QuantizationConfig,
    profile: CalibrationProfile | None = None,
    verification_batches: list[tuple[Any, ...]] | None = None,
    quantization_map: dict[str, LayerQuantDecision] | None = None,
    target_backend: TargetBackendProfile | None = None,
    skip_rewrites: set[str] | None = None,
    force_fp32_layers: set[str] | None = None,
    applied_items: set[str] | None = None,
    hardware: HardwareProfile | None = None,
    cost_stats: PlannerCostStats | None = None,
) -> list[RewriteEvent]:
    """Run SmoothQuant/Hadamard outlier smoothing and assign optimal per-op precision across Linear & Conv2d.

    Default quality mode maximizes byte savings subject to the measured
    distortion budget. Opt-in latency mode (``config.planner_mode`` =
    ``meet_latency_maximize_quality`` with ``config.max_latency_ms``)
    minimizes total distortion subject to the deterministic roofline
    latency cap (``_roofline_latency_ms``); the end-to-end guardrail then
    only upgrades assignments that keep the total within the cap.
    """
    if not config.enabled:
        return []

    # MKT-1372: resolve the split floors once. The knapsack budget below
    # and the end-to-end guardrail acceptance both price against these
    # effective floors; in latency mode the knapsack trades on the latency
    # cap instead, so the split bites through the guardrail there.
    eff_min_sqnr_db, eff_max_relative_l2, graph_count = _effective_floors(config)

    if config.planner_mode not in (_MEET_QUALITY, _MEET_LATENCY):
        raise ValueError(
            f"planner_mode must be {_MEET_QUALITY!r} or {_MEET_LATENCY!r}, "
            f"got {config.planner_mode!r}"
        )
    latency_mode = config.planner_mode == _MEET_LATENCY
    if latency_mode and (config.max_latency_ms is None or config.max_latency_ms <= 0):
        raise ValueError(
            "max_latency_ms must be positive when planner_mode is "
            f"{_MEET_LATENCY!r}"
        )

    events: list[RewriteEvent] = []
    qmap = quantization_map if quantization_map is not None else {}

    # 1. Exact algebraic outlier smoothing prior to quantization!
    if config.enable_residual_rotation:
        events.extend(
            apply_residual_stream_rotations(
                gm,
                skip_rewrites=skip_rewrites,
                enable_fwht_insertion=config.enable_residual_fwht_insertion,
                fwht_min_sqnr_gain_db=config.residual_fwht_min_sqnr_gain_db,
                calibration_batches=list(verification_batches) if verification_batches else None,
            )
        )
    if config.enable_hadamard_rotation:
        events.extend(apply_hadamard_lowrank_smoothing(gm, skip_rewrites=skip_rewrites))
    if config.enable_smoothquant and profile is not None:
        events.extend(
            apply_smoothquant_migration(gm, profile, config, skip_rewrites=skip_rewrites)
        )
    if config.enable_awq_scaling and profile is not None:
        events.extend(apply_awq_scaling(gm, profile, config, skip_rewrites=skip_rewrites))

    asymmetric_act = bool(
        target_backend is not None and target_backend.qdq_dialect == QDQDialect.QNN_STATIC_ASYMMETRIC
    )

    forced_fp32 = set(force_fp32_layers or ())
    eligible_mods: dict[str, nn.Module] = {}
    for name, mod in gm.named_modules():
        if name in forced_fp32 or (
            skip_rewrites is not None and f"quant:{name}" in skip_rewrites
        ):
            continue
        if type(mod) is nn.Linear and mod.weight.numel() >= config.min_weight_elements:
            # Reference the graph's module, not a copy. Candidate evaluation and
            # quantized-module construction only read exact Linear/Conv2d state,
            # and the selected module replaces this one by name, so a private
            # copy would only duplicate storage for the whole planning phase.
            eligible_mods[name] = mod
        elif (
            config.quantize_conv2d
            and type(mod) is nn.Conv2d
            and mod.weight.numel() >= config.min_weight_elements
        ):
            eligible_mods[name] = mod

    if cost_stats is not None:
        cost_stats.layers = len(eligible_mods)
    if not eligible_mods:
        return events

    resolved_hardware = (
        hardware
        if hardware is not None
        else (target_backend.hardware if target_backend is not None else HardwareProfile())
    )

    orig_bytes_map: dict[str, int] = {}
    candidates_map: dict[str, list[_CandidateEval]] = {}
    candidate_failures: list[_CandidateEvalFailure] = []
    for name, mod in eligible_mods.items():
        obytes, cands = _evaluate_layer_candidates(
            name, mod, config, profile, asymmetric_activation=asymmetric_act,
            hardware=resolved_hardware, failures=candidate_failures,
            cost_stats=cost_stats,
        )
        orig_bytes_map[name] = obytes
        candidates_map[name] = cands

    for failure in candidate_failures:
        events.append(
            RewriteEvent(
                phase="quantization",
                rule_name="quantization_candidate_evaluation_failed",
                description=(
                    f"Candidate {failure.scheme.value} evaluation failed for "
                    f"{failure.layer_name}: {failure.error}; continuing with "
                    "the remaining candidates (FP32 included)"
                ),
                target_nodes=(failure.layer_name,),
            )
        )

    if profile is not None and profile.reference_outputs:
        sample_ref_energy = sum(
            float(t.float().pow(2).sum().item()) / max(t.shape[0], 1)
            for t in profile.reference_outputs
        ) / len(profile.reference_outputs)
    else:
        sample_ref_energy = sum(
            float(m.weight.detach().float().pow(2).sum().item())  # type: ignore[union-attr]
            for m in eligible_mods.values()
        )

    sqnr_ratio = 10.0 ** (-eff_min_sqnr_db / 10.0)
    l2_ratio = eff_max_relative_l2 ** 2
    allowed_noise_ratio = min(sqnr_ratio, l2_ratio)
    distortion_budget = max(sample_ref_energy * allowed_noise_ratio, 1e-12)

    layer_names = list(eligible_mods.keys())
    if latency_mode:
        selected = _solve_multiple_choice_knapsack(
            layer_names,
            candidates_map,
            distortion_budget,
            mode=config.planner_mode,
            max_latency_ms=config.max_latency_ms,
        )
    else:
        selected = _solve_multiple_choice_knapsack(layer_names, candidates_map, distortion_budget)

    compensated: list[str] = []
    for name, cand in selected.items():
        stats = profile.layer_stats.get(name) if profile is not None else None
        layer_hessian = hessian_for_module(eligible_mods[name], stats) if config.enable_gptq else None
        if layer_hessian is not None and cand.scheme in GPTQ_SUPPORTED_SCHEMES:
            compensated.append(name)
        qmod = build_quantized_module(
            eligible_mods[name],
            cand.scheme,
            int4_group_size=config.int4_group_size,
            stats=stats,
            asymmetric_activation=asymmetric_act,
            hessian=layer_hessian,
            gptq_damp_percent=config.gptq_damp_percent,
            gptq_block_size=config.gptq_block_size,
            gptq_act_order=config.gptq_act_order,
        )
        assert qmod is not None
        _set_submodule(gm, name, qmod)

    # End-to-end verification & automatic greedy precision upgrade guardrail
    if (
        config.verify_end_to_end
        and verification_batches
        and profile is not None
        and profile.reference_outputs
    ):
        while True:
            if cost_stats is not None:
                cost_stats.end_to_end_measures += 1
            fid = _measure_end_to_end_fidelity(gm, verification_batches, profile.reference_outputs)
            if fid is None:
                break
            if (
                fid.sqnr_db >= eff_min_sqnr_db - 0.25
                and fid.relative_l2_error <= eff_max_relative_l2 * 1.02
            ):
                break

            # In latency mode a guardrail upgrade must not break the hard
            # cap: only targets whose latency delta fits the remaining slack
            # are eligible (quality mode slack is infinite, legacy path).
            latency_slack = (
                float(config.max_latency_ms)
                - sum(selected[n].latency_ms for n in layer_names)
                if latency_mode
                else math.inf
            )
            best_upgrade: tuple[float, str, _CandidateEval] | None = None
            for name in layer_names:
                curr = selected[name]
                if curr.scheme == QuantScheme.FP32:
                    continue
                safer_cands = [
                    c
                    for c in candidates_map[name]
                    if c.distortion < curr.distortion * 0.5
                    and c.latency_ms - curr.latency_ms <= latency_slack
                ]
                if not safer_cands:
                    fallback = candidates_map[name][0]
                    if fallback.latency_ms - curr.latency_ms <= latency_slack:
                        safer_cands = [fallback]
                if not safer_cands:
                    continue
                target_cand = min(
                    safer_cands,
                    key=lambda c: (curr.benefit_score - c.benefit_score)
                    / max(curr.distortion - c.distortion, 1e-15),
                )
                relief_score = (curr.distortion - target_cand.distortion) / max(
                    curr.benefit_score - target_cand.benefit_score, 1.0
                )
                if best_upgrade is None or relief_score > best_upgrade[0]:
                    best_upgrade = (relief_score, name, target_cand)

            if best_upgrade is None:
                break

            _, up_name, up_cand = best_upgrade
            if cost_stats is not None:
                cost_stats.guardrail_upgrades += 1
            selected[up_name] = up_cand
            stats = profile.layer_stats.get(up_name) if profile is not None else None
            up_mod = build_quantized_module(
                eligible_mods[up_name],
                up_cand.scheme,
                int4_group_size=config.int4_group_size,
                stats=stats,
                asymmetric_activation=asymmetric_act,
                hessian=hessian_for_module(eligible_mods[up_name], stats)
                if config.enable_gptq
                else None,
                gptq_damp_percent=config.gptq_damp_percent,
                gptq_block_size=config.gptq_block_size,
                gptq_act_order=config.gptq_act_order,
            )
            assert up_mod is not None
            _set_submodule(gm, up_name, up_mod)

    gm.recompile()

    scheme_counts: dict[str, int] = {}
    total_before = 0
    total_after = 0
    protected_count = 0
    for name in layer_names:
        cand = selected[name]
        ob = orig_bytes_map[name]
        total_before += ob
        total_after += cand.quantized_bytes
        scheme_counts[cand.scheme.value] = scheme_counts.get(cand.scheme.value, 0) + 1
        if is_protected_module(name, config.protected_module_patterns):
            protected_count += 1
        mod_obj = eligible_mods[name]
        qmap[name] = LayerQuantDecision(
            node_name=name,
            module_type=type(mod_obj).__name__,
            scheme=cand.scheme,
            weight_shape=tuple(mod_obj.weight.shape),  # type: ignore[union-attr]
            original_bytes=ob,
            quantized_bytes=cand.quantized_bytes,
            estimated_error=cand.distortion,
            estimated_sqnr_db=cand.sqnr_db,
        )
        if applied_items is not None and cand.scheme != QuantScheme.FP32:
            applied_items.add(f"quant:{name}")

    if compensated:
        events.append(
            RewriteEvent(
                phase="quantization",
                rule_name="gptq_hessian_compensation",
                description=(
                    f"Hessian-compensated GPTQ rounding on {len(compensated)} layer(s) "
                    f"(damp_percent={config.gptq_damp_percent:g}, "
                    f"block_size={config.gptq_block_size}, "
                    f"act_order={'on' if config.gptq_act_order else 'off'})"
                ),
                target_nodes=tuple(compensated),
            )
        )

    if any(c.scheme != QuantScheme.FP32 for c in selected.values()) or protected_count > 0:
        prot_note = f", {protected_count} safety-protected head(s)" if protected_count else ""
        if graph_count > 1:
            target_note = (
                f"target min_sqnr={eff_min_sqnr_db:.1f} dB "
                f"(bundle floor {config.min_sqnr_db:.1f} dB split across {graph_count} graph(s))"
            )
        else:
            target_note = f"target min_sqnr={config.min_sqnr_db:.1f} dB"
        events.append(
            RewriteEvent(
                phase="quantization",
                rule_name="sensitivity_knapsack_mixed_precision",
                description=(
                    f"Assigned mixed precision across {len(layer_names)} Linear/Conv2d op(s){prot_note}: "
                    f"{scheme_counts}, compressing weights "
                    f"{total_before / 1024:.1f} KB -> {total_after / 1024:.1f} KB "
                    f"({target_note})"
                ),
                bytes_delta=float(total_after - total_before),
            )
        )
    return events
