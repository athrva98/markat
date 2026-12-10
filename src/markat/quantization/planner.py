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
from markat.calibration.profiler import CalibrationProfile, _extract_primary_tensor
from markat.config import QuantScheme, QuantizationConfig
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


@dataclass
class _CandidateEval:
    scheme: QuantScheme
    quantized_bytes: int
    benefit_score: float
    distortion: float
    sqnr_db: float


def _evaluate_layer_candidates(
    name: str,
    mod: nn.Module,
    config: QuantizationConfig,
    profile: CalibrationProfile | None,
    asymmetric_activation: bool = False,
) -> tuple[int, list[_CandidateEval]]:
    """Measure byte savings and activation-aware distortion across Linear or Conv2d candidates."""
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

    with torch.no_grad():
        y_ref = mod(x_eval).float()
        ref_energy = float(y_ref.pow(2).sum().item())
        scale_to_batch = 1.0 / max(x_eval.shape[0], 1)

    is_protected = is_protected_module(name, config.protected_module_patterns)
    allowed_for_layer = (
        [s for s in config.candidate_schemes if s in config.protected_allowed_schemes]
        if is_protected
        else list(config.candidate_schemes)
    )
    schemes = list(dict.fromkeys([QuantScheme.FP32] + allowed_for_layer))

    candidates: list[_CandidateEval] = []
    for scheme in schemes:
        # Static QDQ requires real calibration stats unless explicitly allowed without stats
        if scheme == QuantScheme.INT8_STATIC_QDQ and stats is None:
            continue

        if scheme == QuantScheme.FP32:
            candidates.append(
                _CandidateEval(
                    scheme=QuantScheme.FP32,
                    quantized_bytes=orig_bytes,
                    benefit_score=0.0,
                    distortion=0.0,
                    sqnr_db=120.0,
                )
            )
            continue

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
        with torch.no_grad():
            y_q = _evaluate_quantized(qmod, x_eval).float()
            err_energy = float((y_ref - y_q).pow(2).sum().item())

        if err_energy <= 1e-18:
            sqnr = 120.0
        else:
            sqnr = 10.0 * math.log10(max(ref_energy, 1e-12) / err_energy)

        est_global_distortion = err_energy * scale_to_batch * (amp ** 2)
        bytes_saved = max(orig_bytes - qbytes, 0)
        # Benefit is deterministic byte savings only. A throughput multiplier
        # would be a fabricated speed claim: speed must be measured per target.
        benefit = float(bytes_saved)

        candidates.append(
            _CandidateEval(
                scheme=scheme,
                quantized_bytes=qbytes,
                benefit_score=benefit,
                distortion=est_global_distortion,
                sqnr_db=sqnr,
            )
        )
        # Release the candidate buffers before the next scheme is built; otherwise
        # one full quantized copy stays alive through the next construction.
        del y_q, qmod

    return orig_bytes, candidates


def _solve_multiple_choice_knapsack(
    layer_names: list[str],
    all_candidates: dict[str, list[_CandidateEval]],
    distortion_budget: float,
    num_buckets: int = 400,
) -> dict[str, _CandidateEval]:
    """Exact Multiple-Choice Knapsack DP maximizing benefit within `distortion_budget`."""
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
            app_t = _extract_primary_tensor(raw)
            if app_t is not None:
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
) -> list[RewriteEvent]:
    """Run SmoothQuant/Hadamard outlier smoothing and assign optimal per-op precision across Linear & Conv2d.

    The knapsack maximizes byte savings subject to the measured distortion
    budget. It does not trade distortion for a nominal speed factor.
    """
    if not config.enabled:
        return []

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

    if not eligible_mods:
        return events

    orig_bytes_map: dict[str, int] = {}
    candidates_map: dict[str, list[_CandidateEval]] = {}
    for name, mod in eligible_mods.items():
        obytes, cands = _evaluate_layer_candidates(
            name, mod, config, profile, asymmetric_activation=asymmetric_act
        )
        orig_bytes_map[name] = obytes
        candidates_map[name] = cands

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

    sqnr_ratio = 10.0 ** (-config.min_sqnr_db / 10.0)
    l2_ratio = config.max_relative_l2_error ** 2
    allowed_noise_ratio = min(sqnr_ratio, l2_ratio)
    distortion_budget = max(sample_ref_energy * allowed_noise_ratio, 1e-12)

    layer_names = list(eligible_mods.keys())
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
            fid = _measure_end_to_end_fidelity(gm, verification_batches, profile.reference_outputs)
            if fid is None:
                break
            if (
                fid.sqnr_db >= config.min_sqnr_db - 0.25
                and fid.relative_l2_error <= config.max_relative_l2_error * 1.02
            ):
                break

            best_upgrade: tuple[float, str, _CandidateEval] | None = None
            for name in layer_names:
                curr = selected[name]
                if curr.scheme == QuantScheme.FP32:
                    continue
                safer_cands = [
                    c for c in candidates_map[name] if c.distortion < curr.distortion * 0.5
                ]
                if not safer_cands:
                    safer_cands = [candidates_map[name][0]]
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
        events.append(
            RewriteEvent(
                phase="quantization",
                rule_name="sensitivity_knapsack_mixed_precision",
                description=(
                    f"Assigned mixed precision across {len(layer_names)} Linear/Conv2d op(s){prot_note}: "
                    f"{scheme_counts}, compressing weights "
                    f"{total_before / 1024:.1f} KB -> {total_after / 1024:.1f} KB "
                    f"(target min_sqnr={config.min_sqnr_db:.1f} dB)"
                ),
                bytes_delta=float(total_after - total_before),
            )
        )
    return events
