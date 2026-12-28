# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Hoist tick-invariant scene conditioning & cross-attention K,V out of K-step denoising loops."""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
import operator
from typing import Any, Literal, Sequence

import sympy
import torch
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F

from markat.calibration.profiler import _sample_activation_stats
from markat.config import QuantizationConfig, SimplificationConfig
from markat.cost_model import RooflineCostModel
from markat.diagnostics.provenance import next_rewrite_key
from markat.frontend.ingest import ingest_model
from markat.frontend.metadata import _is_export_dim, propagate_metadata, resolve_attr
from markat.ir.weight_store import cow_clone
from markat.passes.folding import _set_submodule
from markat.report import FidelityMetrics, RewriteEvent, SimplificationReport
from markat.structure.specializer import _extract_qkv_linears_from_mha

#: Euler rollout time convention. ``"noise_at_zero"`` integrates
#: ``t: 0 -> 1`` with signed step ``dt = +1/K`` (the historical Markat
#: behaviour and the default). ``"noise_at_one"`` integrates ``t: 1 -> 0``
#: with signed step ``dt = -1/K`` for policies whose host integrator starts
#: from noise at ``t = 1`` (the NOISE_AT_ONE convention). The update is
#: ``x += dt * v_theta(x, t, scene)`` under both conventions, so the sign of
#: ``dt`` and the starting time both flip: declaring the wrong convention
#: silently produces wrong actions.
RolloutConvention = Literal["noise_at_zero", "noise_at_one"]


def _validate_rollout_convention(convention: RolloutConvention) -> RolloutConvention:
    """Return ``convention`` unchanged, or fail loudly naming both valid values."""
    if convention not in ("noise_at_zero", "noise_at_one"):
        raise ValueError(
            f"unknown rollout convention {convention!r}: expected 'noise_at_zero' or "
            "'noise_at_one'. 'noise_at_zero' integrates t: 0 -> 1 with dt=+1/K; "
            "'noise_at_one' integrates t: 1 -> 0 with dt=-1/K for NOISE_AT_ONE "
            "host integrators. The declaration must match the host integrator: "
            "a wrong convention silently produces wrong actions."
        )
    return convention


def _rollout_time_grid(
    num_steps: int, convention: RolloutConvention
) -> tuple[float, float, float]:
    """Return ``(t_start, t_end, dt_signed)`` for a ``num_steps`` Euler rollout.

    ``dt_signed`` is ``+1/K`` under ``noise_at_zero`` and ``-1/K`` under
    ``noise_at_one``; step ``k`` evaluates the velocity at
    ``t_start + k * dt_signed``. The denominator follows the historical
    ``max(num_steps, 1)`` guard, so a zero-step rollout reports
    ``t_end == t_start`` and never divides by zero.
    """
    validated = _validate_rollout_convention(convention)
    magnitude = 1.0 / max(num_steps, 1)
    if validated == "noise_at_one":
        return (1.0, 0.0 if num_steps > 0 else 1.0, -magnitude)
    return (0.0, 1.0 if num_steps > 0 else 0.0, magnitude)


@dataclass(frozen=True)
class BundleBudgetSplitDiagnostics:
    """MKT-1372 upfront budget-split pricing and rung-0 pre-guardrail sums."""

    error_graph_count: int
    configured_floor_db: float
    budget_split_delta_db: float
    scene_effective_floor_db: float | None
    step_effective_floor_db: float | None
    scene_estimated_error_sum: float = 0.0
    step_estimated_error_sum: float = 0.0
    total_estimated_error_sum: float = 0.0
    scene_fidelity_sqnr_db: float | None = None
    step_fidelity_sqnr_db: float | None = None
    energy_additive_sqnr_db: float | None = None
    pre_guardrail_rollout_sqnr_db: float | None = None


@dataclass
class LoopHoistReport:
    """Telemetry for splitting a K-step Diffusion / Flow-Matching policy into Scene + Step graphs."""

    num_steps: int
    hoisted_call_ops: int
    step_call_ops: int
    unhoisted_rollout_flops: float
    hoisted_rollout_flops: float
    scene_encoder_report: SimplificationReport = field(default_factory=SimplificationReport)
    denoise_step_report: SimplificationReport = field(default_factory=SimplificationReport)
    rollout_fidelity: FidelityMetrics | None = None
    #: Scene-cache tensors crossing the boundary before post-split dedupe.
    boundary_cache_tensors_before: int = 0
    #: Scene-cache tensors crossing the boundary after post-split dedupe
    #: and constant promotion (the count the exporter schedule carries).
    boundary_cache_tensors_after: int = 0
    #: The dedupe rewrite, when any identical constant and/or structurally
    #: identical expression cuts were collapsed (MKT-1322 / MKT-1334).
    boundary_dedupe: RewriteEvent | None = None
    #: The promotion rewrite, when surviving constant cuts became step
    #: initializers instead of boundary tensors.
    boundary_promotion: RewriteEvent | None = None
    #: How many constant cuts were promoted to step initializers.
    boundary_promoted_count: int = 0
    #: MKT-1341: exact ``copy.deepcopy`` work in the hoist path -- module
    #: deepcopies while cloning referenced state into the scene/step graphs,
    #: plus the step-model deepcopy made for the fidelity reference rollout.
    deepcopy_count: int = 0
    #: Tensor elements copied by those deepcopies (state-dict numel sum).
    deepcopy_elements: int = 0
    #: Model forwards executed by the internal fidelity check: the K-step
    #: reference rollout on the deepcopied original (once) plus every
    #: evaluated hoisted rollout (one scene encode + K denoise-step
    #: forwards each, including guardrail rungs). Zero when the fidelity
    #: check did not run.
    fidelity_rollout_forwards: int = 0
    #: MKT-1378: one diagnostic event per matched-rollout guardrail rung
    #: evaluated (``bundle_rollout_guardrail`` phase), each recording the
    #: rung's scene/step effective-floor settings and its measured rollout
    #: SQNR against the bundle floor. Empty when the guardrail did not run
    #: (quantization disabled, fewer than two error-contributing graphs,
    #: numerics verification off, or a non-Euler varying signature), in
    #: which case planning is exactly the historical single-pass path.
    bundle_rollout_guardrail_events: tuple[RewriteEvent, ...] = ()
    #: MKT-1372: upfront energy-additive budget-split pricing and rung-0
    #: pre-guardrail error/SQNR sums recorded before any guardrail escalation.
    #: ``None`` when quantization is disabled.
    bundle_budget_split: BundleBudgetSplitDiagnostics | None = None

    @property
    def rollout_flop_reduction_ratio(self) -> float:
        if self.unhoisted_rollout_flops <= 0:
            return 0.0
        return 1.0 - (self.hoisted_rollout_flops / self.unhoisted_rollout_flops)

    def summary(self) -> str:
        lines = [
            f"=== Markat Multi-Rate Denoising Hoist Report (K={self.num_steps} steps) ===",
            f"Hoisted Scene Ops (1x/tick): {self.hoisted_call_ops}",
            f"Active Step Ops ({self.num_steps}x/tick):  {self.step_call_ops}",
            f"Total K-Step Rollout FLOPs:  {self.unhoisted_rollout_flops:,.0f} -> "
            f"{self.hoisted_rollout_flops:,.0f} ({self.rollout_flop_reduction_ratio * 100:.1f}% reduction)",
        ]
        if self.boundary_dedupe is not None or self.boundary_promotion is not None:
            notes: list[str] = []
            if self.boundary_dedupe is not None:
                if "expression" in self.boundary_dedupe.rule_name:
                    notes.append("identical constants/expressions deduped")
                else:
                    notes.append("identical constants deduped")
            if self.boundary_promotion is not None:
                notes.append(
                    f"{self.boundary_promoted_count} constants promoted to step initializers"
                )
            lines.append(
                f"Boundary Cache Tensors:      {self.boundary_cache_tensors_before} -> "
                f"{self.boundary_cache_tensors_after} ({'; '.join(notes)})"
            )
        if self.rollout_fidelity is not None:
            lines.append(
                f"Rollout Fidelity:            SQNR={self.rollout_fidelity.sqnr_db:.2f} dB, "
                f"MaxAbs={self.rollout_fidelity.max_abs_error:.6f}"
            )
        if self.deepcopy_count:
            lines.append(
                f"Hoist Deepcopies:            {self.deepcopy_count} "
                f"({self.deepcopy_elements} tensor elements), "
                f"fidelity rollout forwards={self.fidelity_rollout_forwards}"
            )
        if self.bundle_budget_split is not None:
            diag = self.bundle_budget_split
            scene_floor = (
                f"{diag.scene_effective_floor_db:.2f}"
                if diag.scene_effective_floor_db is not None
                else "none"
            )
            step_floor = (
                f"{diag.step_effective_floor_db:.2f}"
                if diag.step_effective_floor_db is not None
                else "none"
            )
            lines.append(
                f"Budget Split (MKT-1372):     G={diag.error_graph_count}, "
                f"delta=+{diag.budget_split_delta_db:.2f} dB, "
                f"floor={diag.configured_floor_db:.2f} dB "
                f"(scene={scene_floor} dB, step={step_floor} dB)"
            )
            extra: list[str] = []
            if diag.energy_additive_sqnr_db is not None:
                extra.append(f"energy-add={diag.energy_additive_sqnr_db:.2f} dB")
            if diag.pre_guardrail_rollout_sqnr_db is not None:
                extra.append(f"rollout={diag.pre_guardrail_rollout_sqnr_db:.2f} dB")
            suffix = f" ({', '.join(extra)})" if extra else ""
            lines.append(
                f"Pre-Guardrail Sums:          "
                f"scene_err={diag.scene_estimated_error_sum:.6g}, "
                f"step_err={diag.step_estimated_error_sum:.6g}, "
                f"total_err={diag.total_estimated_error_sum:.6g}{suffix}"
            )
        if self.bundle_rollout_guardrail_events:
            lines.append(
                f"Bundle Rollout Guardrail:    {len(self.bundle_rollout_guardrail_events)} "
                f"matched rung(s) evaluated"
            )
            for event in self.bundle_rollout_guardrail_events:
                lines.append(f"  {event.description}")
        return "\n".join(lines)


class HoistedDiffusionRollout(nn.Module):
    """Dual-rate Robotics/AV policy executing `scene_encoder` once per tick and `denoise_step` K times.

    Rollout time convention (``convention``): the default ``"noise_at_zero"``
    integrates ``t: 0 -> 1`` with ``dt = +1/K``, which is the historical
    Markat behaviour. Policies whose host integrator uses NOISE_AT_ONE --
    starting from noise at ``t = 1`` and integrating ``t: 1 -> 0`` with a
    negative step -- MUST pass ``convention="noise_at_one"`` (here or to
    :meth:`rollout_euler`); Markat cannot infer the host convention, and
    the wrong declaration silently produces wrong actions.

    Promoted constants (``promoted_constant_tensors``, MKT-1328): a rollout
    built by :func:`hoist_loop_invariant_conditioning` may have its
    surviving input-independent constant cuts removed from the scene/step
    boundary and registered as buffers on ``denoise_step`` instead. Those
    tensors are *not* part of :meth:`encode_scene`'s return tuple and are
    *not* passed through ``scene_cache``; the step graph reads them directly
    via ``get_attr`` (an ONNX initializer after export). The public
    signatures are unchanged -- ``encode_scene`` still returns exactly the
    crossed cache tuple ``scene_encoder`` now emits, and
    :meth:`step_with_cache` / :meth:`rollout_euler` still consume that tuple
    verbatim -- so callers that pass ``encode_scene(...)`` output through
    keep working, while a caller that hand-builds a cache tuple against the
    pre-promotion boundary must drop the promoted entries. User-constructed
    rollouts default to ``promoted_constant_tensors=()`` and are unaffected.
    """

    def __init__(
        self,
        scene_encoder: fx.GraphModule,
        denoise_step: fx.GraphModule,
        varying_indices: tuple[int, ...],
        invariant_indices: tuple[int, ...],
        num_steps: int = 10,
        *,
        convention: RolloutConvention = "noise_at_zero",
        promoted_constant_tensors: Sequence[str] = (),
    ) -> None:
        super().__init__()
        self.scene_encoder = scene_encoder
        self.denoise_step = denoise_step
        self.varying_indices = varying_indices
        self.invariant_indices = invariant_indices
        self.num_steps = num_steps
        self.convention = _validate_rollout_convention(convention)
        #: Buffer names on ``denoise_step`` holding promoted constant cuts
        #: (empty for user-constructed rollouts). Metadata for the exporter
        #: schedule; execution reads them through the step graph itself.
        self.promoted_constant_tensors = tuple(promoted_constant_tensors)

    def encode_scene(self, *invariant_inputs: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Return the crossed scene-cache tuple (promoted constants excluded).

        Promoted constant cuts (see the class docstring) were removed from
        ``scene_encoder``'s outputs when the rollout was built, so they are
        absent here by construction and the returned tuple feeds
        :meth:`step_with_cache`, :meth:`forward_single_step`, and
        :meth:`rollout_euler` unchanged.
        """
        cached = self.scene_encoder(*invariant_inputs)
        return cached if isinstance(cached, tuple) else (cached,)

    def step_with_cache(
        self,
        *varying_inputs: torch.Tensor,
        scene_cache: tuple[torch.Tensor, ...],
    ) -> torch.Tensor:
        return self.denoise_step(*varying_inputs, *scene_cache)

    def forward_single_step(self, *all_inputs: torch.Tensor) -> torch.Tensor:
        """Drop-in single-step replacement matching the original unsplit `step_fn(*all_inputs)` signature."""
        inv_args = tuple(all_inputs[i] for i in self.invariant_indices)
        var_args = tuple(all_inputs[i] for i in self.varying_indices)
        cache = self.encode_scene(*inv_args)
        return self.denoise_step(*var_args, *cache)

    def rollout_euler(
        self,
        init_action: torch.Tensor,
        *invariant_scene_inputs: torch.Tensor,
        num_steps: int | None = None,
        convention: RolloutConvention | None = None,
    ) -> torch.Tensor:
        """Execute a complete K-step Flow-Matching Euler ODE integration `x_{k+1} = x_k + dt * v_theta(x_k, t_k, C)`.

        ``convention=None`` (default) uses this rollout's declared
        :attr:`convention`, itself defaulting to ``"noise_at_zero"``
        (``t: 0 -> 1``, ``dt = +1/K``). An explicit ``convention`` overrides
        it for this call only and does not mutate the instance.
        NOISE_AT_ONE host integrators (``t: 1 -> 0``, ``dt = -1/K``) must
        select ``"noise_at_one"`` -- under the default the actions are
        silently wrong for such policies.

        Internal rollouts enforce the host integrator contract (e.g. lerobot's
        ``euler_integrate``): the returned velocity has the same dtype as the
        initial action. Each step casts the velocity back to the init-action
        dtype before accumulating, so a mixed-dtype step model (e.g. an FP16
        trunk under an FP32 head) cannot promote the state fed into the next
        step. The cast is a no-op for homogeneous-dtype models.
        """
        steps = num_steps if num_steps is not None else self.num_steps
        resolved = (
            _validate_rollout_convention(
                getattr(self, "convention", "noise_at_zero")
            )
            if convention is None
            else _validate_rollout_convention(convention)
        )
        t_start, _t_end, dt = _rollout_time_grid(steps, resolved)
        scene_cache = self.encode_scene(*invariant_scene_inputs)

        x = init_action
        init_dtype = x.dtype
        bsz = x.shape[0]
        for k in range(steps):
            t_val = t_start + float(k) * dt
            t_tensor = torch.full((bsz,), t_val, dtype=x.dtype, device=x.device)
            vel = self.denoise_step(x, t_tensor, *scene_cache)
            x = x + dt * vel.to(dtype=init_dtype)
        return x

    def forward(
        self,
        init_action: torch.Tensor,
        *invariant_scene_inputs: torch.Tensor,
    ) -> torch.Tensor:
        """Roll out under this instance's declared convention (default ``noise_at_zero``)."""
        return self.rollout_euler(init_action, *invariant_scene_inputs)


@dataclass(frozen=True)
class SceneCacheQuantization:
    """Calibrated static QDQ grid for the scene-cache tensors crossing the bundle boundary.

    ``scales[i]`` (and ``zero_points[i]`` for INT8) quantize the ``i``-th tensor
    produced by :meth:`HoistedDiffusionRollout.encode_scene`. FP8 (E4M3) grids
    carry no zero point, so ``zero_points`` is empty for that scheme.
    Promoted constant cuts are step initializers, not ``encode_scene``
    outputs, so they are never calibrated or quantized here (MKT-1328).
    """

    scheme: str
    scales: tuple[float, ...]
    zero_points: tuple[int, ...]
    calibration_batches: int

    @property
    def cache_count(self) -> int:
        return len(self.scales)


def calibrate_scene_cache_quantization(
    rollout: HoistedDiffusionRollout,
    calibration_batches: Sequence[Sequence[torch.Tensor]],
    scheme: str = "int8",
) -> SceneCacheQuantization:
    """Calibrate per-tensor scene-cache QDQ scales from batches through the hoisted rollout.

    Each batch is one ``encode_scene(*invariant_inputs)`` call, matching the
    invariant-argument order of `export_hoisted_bundle`. The cache tensors are
    observed directly at the boundary (they are post-op values such as the
    transposed cross-attention K/V, which the Linear/Conv2d hooks of
    `CalibrationProfiler` cannot see) and summarized with the profiler's
    `_sample_activation_stats` range convention: the symmetric scale is the
    largest observed absolute value divided by 127 (INT8) or 448 (FP8 E4M3).
    The scale is the observed amax, so thin/unrepresentative calibration
    clips at eval time (measured: 3 batches -> 24.34 dB rollout SQNR vs
    49.93 dB with 16 disjoint batches on the tiny bundle fixture).
    A cache tensor that is always zero (or empty) falls back to a unit scale,
    which quantizes its zeros exactly. Promoted constants never appear in
    ``encode_scene`` output, so they are excluded from calibration by
    construction (MKT-1328).
    """
    if scheme not in ("int8", "fp8"):
        raise ValueError(
            f"unknown scene-cache quantization scheme {scheme!r}: expected 'int8' or 'fp8'"
        )
    if not calibration_batches:
        raise ValueError(
            "scene-cache calibration requires at least one calibration batch"
        )

    chunks: list[list[torch.Tensor]] = []
    with torch.no_grad():
        for batch in calibration_batches:
            cache = rollout.encode_scene(*batch)
            if not chunks:
                chunks = [[] for _ in cache]
            for idx, tensor in enumerate(cache):
                chunks[idx].append(tensor.detach().cpu().float())

    qmax = 127.0 if scheme == "int8" else 448.0
    scales: list[float] = []
    for idx_chunks in chunks:
        _, max_abs, _percentile_999, _min_v, _max_v = _sample_activation_stats(
            idx_chunks
        )
        scales.append(max_abs / qmax if max_abs > 0 else 1.0)
    zero_points = (
        tuple(0 for _ in scales) if scheme == "int8" else ()
    )
    return SceneCacheQuantization(
        scheme=scheme,
        scales=tuple(scales),
        zero_points=zero_points,
        calibration_batches=len(calibration_batches),
    )


def _expand_cross_attention_for_hoisting(
    gm: fx.GraphModule, varying_set: set[fx.Node]
) -> None:
    """Expand cross-attention `MultiheadAttention(q_varying, k_invariant, v_invariant)` inline so K, V projections hoist!"""
    modules = dict(gm.named_modules())
    existing_names = {name for name, _ in gm.named_modules()}
    idx = 0

    for node in list(gm.graph.nodes):
        if node.op != "call_module":
            continue
        mod = modules.get(str(node.target))
        if not isinstance(mod, nn.MultiheadAttention) or not mod.batch_first:
            continue
        if mod.add_zero_attn or mod.bias_k is not None or mod.bias_v is not None:
            continue

        q_arg = node.args[0] if len(node.args) >= 1 else node.kwargs.get("query")
        k_arg = node.args[1] if len(node.args) >= 2 else node.kwargs.get("key", q_arg)
        v_arg = node.args[2] if len(node.args) >= 3 else node.kwargs.get("value", k_arg)
        attn_mask = node.args[5] if len(node.args) >= 6 else node.kwargs.get("attn_mask")
        kp_mask = node.args[3] if len(node.args) >= 4 else node.kwargs.get("key_padding_mask")

        if kp_mask is not None or attn_mask is not None:
            continue
        if not (isinstance(q_arg, fx.Node) and isinstance(k_arg, fx.Node) and isinstance(v_arg, fx.Node)):
            continue

        # Trigger cross-attention split iff query is step-varying AND key/value are tick-invariant!
        if not (q_arg in varying_set and k_arg not in varying_set and v_arg not in varying_set):
            continue

        # Ensure attention weights (index 1) are unused
        if any(
            not (u.op == "call_function" and u.target is operator.getitem and u.args[1] == 0)
            and len(u.users) > 0
            for u in node.users
        ):
            continue

        q_proj, k_proj, v_proj, out_proj = _extract_qkv_linears_from_mha(mod)
        while f"_cross_q_{idx}" in existing_names:
            idx += 1
        qn, kn, vn, on = f"_cross_q_{idx}", f"_cross_k_{idx}", f"_cross_v_{idx}", f"_cross_out_{idx}"
        idx += 1
        existing_names.update({qn, kn, vn, on})
        gm.add_submodule(qn, q_proj)
        gm.add_submodule(kn, k_proj)
        gm.add_submodule(vn, v_proj)
        gm.add_submodule(on, out_proj)

        heads = mod.num_heads
        head_dim = mod.embed_dim // heads

        with gm.graph.inserting_before(node):
            # Tick-invariant scene K and V projections + head reshape!
            k_lin = gm.graph.call_module(kn, (k_arg,))
            k_unf = gm.graph.call_function(torch.unflatten, (k_lin, -1, (heads, head_dim)))
            kh = gm.graph.call_function(torch.transpose, (k_unf, 1, 2))

            v_lin = gm.graph.call_module(vn, (v_arg,))
            v_unf = gm.graph.call_function(torch.unflatten, (v_lin, -1, (heads, head_dim)))
            vh = gm.graph.call_function(torch.transpose, (v_unf, 1, 2))

            # Step-varying action Q projection + SDPA + output projection!
            q_lin = gm.graph.call_module(qn, (q_arg,))
            q_unf = gm.graph.call_function(torch.unflatten, (q_lin, -1, (heads, head_dim)))
            qh = gm.graph.call_function(torch.transpose, (q_unf, 1, 2))

            sdpa = gm.graph.call_function(F.scaled_dot_product_attention, (qh, kh, vh))
            sdpa_t = gm.graph.call_function(torch.transpose, (sdpa, 1, 2))
            sdpa_flat = gm.graph.call_function(torch.flatten, (sdpa_t, 2, 3))
            out_call = gm.graph.call_module(on, (sdpa_flat,))

            varying_set.update({q_lin, q_unf, qh, sdpa, sdpa_t, sdpa_flat, out_call})

        for u in list(node.users.keys()):
            if u.op == "call_function" and u.target is operator.getitem and u.args[1] == 0:
                u.replace_all_uses_with(out_call)

    gm.graph.eliminate_dead_code()
    gm.recompile()


def _note_deepcopy(cost_counter: dict[str, int] | None, module: nn.Module) -> None:
    """Record one module deepcopy and its tensor-element size (MKT-1341)."""
    if cost_counter is None:
        return
    cost_counter["deepcopy_count"] = cost_counter.get("deepcopy_count", 0) + 1
    cost_counter["deepcopy_elements"] = cost_counter.get("deepcopy_elements", 0) + sum(
        tensor.numel()
        for tensor in module.state_dict().values()
        if isinstance(tensor, torch.Tensor)
    )


def _clone_referenced_state_into_module(
    src_gm: fx.GraphModule,
    sub_graph: fx.Graph,
    cost_counter: dict[str, int] | None = None,
) -> fx.GraphModule:
    """Create a standalone `fx.GraphModule` holding copies of only the submodules/params/buffers used by `sub_graph`."""
    root = nn.Module()
    src_modules = dict(src_gm.named_modules())

    def _ensure_parent(path: str) -> tuple[nn.Module, str]:
        parts = path.split(".")
        curr = root
        for p in parts[:-1]:
            if not hasattr(curr, p):
                setattr(curr, p, nn.Module())
            curr = getattr(curr, p)
        return curr, parts[-1]

    for node in sub_graph.nodes:
        if node.op == "call_module":
            target = str(node.target)
            parent, leaf = _ensure_parent(target)
            if not hasattr(parent, leaf):
                cloned_module = copy.deepcopy(src_modules[target])
                _note_deepcopy(cost_counter, cloned_module)
                setattr(parent, leaf, cloned_module)
        elif node.op == "get_attr":
            target = str(node.target)
            parent, leaf = _ensure_parent(target)
            if not hasattr(parent, leaf):
                # Traverse src_gm to grab parameter or buffer
                obj: Any = src_gm
                for atom in target.split("."):
                    obj = getattr(obj, atom)
                if isinstance(obj, nn.Parameter):
                    parent.register_parameter(leaf, nn.Parameter(obj.detach().clone(), requires_grad=False))
                elif isinstance(obj, torch.Tensor):
                    parent.register_buffer(leaf, obj.detach().clone())

    out_gm = fx.GraphModule(root, sub_graph)
    out_gm.eval()
    return out_gm


def _declared_dims_by_symbol(dynamic_shapes: Any) -> dict[str, Any]:
    """Index the ``Dim`` objects of a dict-of-dicts declaration by symbol name."""
    if not isinstance(dynamic_shapes, Mapping):
        return {}
    dims: dict[str, Any] = {}
    for axis_spec in dynamic_shapes.values():
        if not isinstance(axis_spec, Mapping):
            continue
        for spec in axis_spec.values():
            if _is_export_dim(spec):
                dims.setdefault(str(spec.__name__), spec)
    return dims


def _inherited_cache_shapes(
    cut_nodes: Sequence[fx.Node], declared_dims: Mapping[str, Any]
) -> dict[str, dict[int, Any]]:
    """Derive each hoisted cache input's symbolic axes from the value it replaces.

    A cut value is invariant across ODE steps but not across the batch: the
    scene encoder computes it from an input whose extent may be declared
    dynamic, so the cache carries the same symbol on that axis. Leaving the
    cache placeholder undeclared would pin the axis to the example extent,
    which contradicts the tensor the encoder produces at runtime and makes
    ``torch.export`` reject the step graph, because the pinned cache dimension
    would unify with (and specialise) the symbolic action batch.
    """
    inherited: dict[str, dict[int, Any]] = {}
    for idx, node in enumerate(cut_nodes):
        shape = node.meta.get("markat_shape") or ()
        axes = {
            axis: declared_dims[str(dim)]
            for axis, dim in enumerate(shape)
            if isinstance(dim, sympy.Symbol) and str(dim) in declared_dims
        }
        if axes:
            inherited[f"cached_scene_{idx}"] = axes
    return inherited


def _subgraph_dynamic_shapes(
    dynamic_shapes: Any | None,
    names: Sequence[str],
    inherited: Mapping[str, Mapping[int, Any]] | None = None,
) -> dict[str, Any] | None:
    """Restrict a step-model ``dynamic_shapes`` declaration to subgraph placeholders.

    The hoisted subgraphs keep the original forward-argument names for the
    tensors they consume, so a declaration keyed by those names is still valid
    after the split. Threading the declaration through each subgraph's
    simplification is what keeps a declared axis symbolic in the emitted
    artifacts instead of pinning it to the example extent.

    Only a dict-of-dicts declaration is forwarded. ``torch.export`` rejects a
    dict whose top-level keys are not exactly the call's argument names, so the
    returned mapping covers every placeholder of the subgraph. ``inherited``
    supplies the declaration for a placeholder that has no entry of its own
    (the hoisted cache inputs, whose symbolic axes come from the invariant
    value they replace); a placeholder with neither stays ``None``, which is an
    explicit "no declaration" that export accepts. Any other accepted
    ``dynamic_shapes`` form (a tuple of per-input specs, for example) returns
    ``None``: without argument names it cannot be re-keyed onto a subgraph, so
    the subgraph's axes stay pinned to the example extent.
    """
    if not isinstance(dynamic_shapes, Mapping):
        return None
    inherited = inherited or {}
    declared: dict[str, Any] = {}
    for name in names:
        spec = dynamic_shapes.get(name)
        if spec is None:
            spec = inherited.get(name)
        declared[name] = spec
    if all(spec is None for spec in declared.values()):
        return None
    return declared


#: Targets producing fresh random or uninitialized values; a producer using
#: one is never a provable constant (mirrors ``fold_constants``' impure set).
_IMPURE_CONSTANT_NODE_NAMES = frozenset(
    {
        "rand",
        "randn",
        "randint",
        "randperm",
        "rand_like",
        "randn_like",
        "randint_like",
        "empty",
        "empty_like",
        "new_empty",
        "bernoulli",
        "normal",
        "uniform",
        "normal_",
        "uniform_",
        "dropout",
    }
)

#: Pure op short names allowed inside a structurally deduped expression
#: tree (MKT-1334). Membership is the soundness boundary: an op not listed
#: here -- any RNG/uninitialized factory, ``dropout``, an in-place spelling,
#: a data-dependent or device/state query, or a ``call_module`` (disqualified
#: by node kind, never by name) -- makes the whole producer tree ineligible,
#: however identical two trees look. Listed ops are deterministic pure
#: functions of their tensor/scalar arguments across the torch / method /
#: ATen spellings (``_node_target_name`` normalizes the spelling); mutating
#: spellings of listed families (``add_``, ``inplace=True``, ``out=``) are
#: still rejected by ``_is_mutating_function_node`` before the whitelist is
#: consulted. The set covers the arithmetic/trigonometric table builders,
#: deterministic factories, shape/view/cat ops, comparisons and casts that
#: per-layer RoPE tables and masks are made of, plus core matmul/linear and
#: reduction spellings.
_PURE_EXPRESSION_NODE_NAMES = frozenset(
    {
        "__abs__",
        "__add__",
        "__and__",
        "__floordiv__",
        "__getitem__",
        "__invert__",
        "__mod__",
        "__mul__",
        "__neg__",
        "__or__",
        "__pow__",
        "__sub__",
        "__truediv__",
        "__xor__",
        "abs",
        "acos",
        "add",
        "addmm",
        "addmv",
        "alias",
        "all",
        "amax",
        "amin",
        "any",
        "arange",
        "as_strided",
        "asin",
        "atan",
        "atan2",
        "bfloat16",
        "bitwise_and",
        "bitwise_not",
        "bitwise_or",
        "bitwise_xor",
        "bmm",
        "bool",
        "broadcast_to",
        "broadcast_tensors",
        "byte",
        "cat",
        "celu",
        "char",
        "chunk",
        "clamp",
        "clamp_max",
        "clamp_min",
        "clone",
        "concat",
        "concatenate",
        "contiguous",
        "convert_element_type",
        "cos",
        "cosh",
        "cumprod",
        "cumsum",
        "detach",
        "diagonal",
        "div",
        "double",
        "einsum",
        "elu",
        "eq",
        "equal",
        "erf",
        "exp",
        "expand",
        "expand_as",
        "expm1",
        "eye",
        "float",
        "flip",
        "floordiv",
        "fmax",
        "fmin",
        "fmod",
        "full",
        "full_like",
        "gather",
        "gelu",
        "ge",
        "getitem",
        "gt",
        "half",
        "imag",
        "index",
        "index_select",
        "int",
        "isfinite",
        "isinf",
        "isnan",
        "le",
        "leaky_relu",
        "lift_fresh_copy",
        "linspace",
        "linear",
        "log",
        "log10",
        "log1p",
        "log2",
        "logical_and",
        "logical_not",
        "logical_or",
        "logical_xor",
        "log_softmax",
        "logspace",
        "long",
        "lt",
        "masked_fill",
        "matmul",
        "maximum",
        "mean",
        "min",
        "max",
        "minimum",
        "mish",
        "mm",
        "mod",
        "movedim",
        "mul",
        "mv",
        "narrow",
        "ne",
        "neg",
        "new_full",
        "new_ones",
        "new_zeros",
        "ones",
        "ones_like",
        "permute",
        "pow",
        "prod",
        "real",
        "reciprocal",
        "relu",
        "remainder",
        "repeat",
        "reshape",
        "resolve_conj",
        "_conj",
        "_to_copy",
        "roll",
        "rsqrt",
        "scalar_tensor",
        "select",
        "short",
        "sigmoid",
        "silu",
        "sin",
        "sinh",
        "size",
        "slice",
        "softmax",
        "softplus",
        "split",
        "split_with_sizes",
        "sqrt",
        "squeeze",
        "stack",
        "sub",
        "swapaxes",
        "swapdims",
        "sym_size",
        "t",
        "take",
        "tan",
        "tanh",
        "tensor",
        "tile",
        "to",
        "transpose",
        "tril",
        "triu",
        "truediv",
        "type",
        "type_as",
        "unbind",
        "unflatten",
        "unfold",
        "unsqueeze",
        "view",
        "where",
        "zeros",
        "zeros_like",
    }
)

#: In-place operator spellings that do not end in ``_``.
_INPLACE_NODE_NAMES = frozenset(
    {
        "__setitem__",
        "__iadd__",
        "__imul__",
        "__isub__",
        "__itruediv__",
        "__ifloordiv__",
        "__imod__",
        "__ipow__",
        "setitem",
    }
)

#: Functional activations whose second positional argument is ``inplace``.
_INPLACE_ACTIVATION_NAMES = frozenset({"relu", "leaky_relu", "elu", "celu"})

#: Ops whose result shares storage with their input, so mutating the result
#: mutates the input. ``clone`` is deliberately absent: it copies storage.
#: Membership was audited against this torch version's exported spellings
#: (``aten.<op>.<overload>`` -> short name): ``unbind``/``chunk``/``split``/
#: ``split_with_sizes`` return tuples consumed via ``getitem``, so the walk
#: passes getitem -> tuple producer -> tensor arg. ``conj`` exports as
#: ``aten._conj`` (fx spelling ``conj`` also listed); ``contiguous``/``to``
#: may return the input itself, so they are included conservatively.
#: Excluded as always-copying: ``clone``, ``flip``, ``repeat``, ``roll``.
#: ``_sliced`` is absent from this torch version's aten namespace (the
#: exported slicing spelling is ``slice.Tensor``, listed as ``slice``).
_ALIAS_PRESERVING_NODE_NAMES = frozenset(
    {
        "__getitem__",
        "_assert_tensor_metadata",
        "_conj",
        "_to_copy",
        "alias",
        "as_strided",
        "broadcast_to",
        "chunk",
        "conj",
        "contiguous",
        "detach",
        "diagonal",
        "expand",
        "expand_as",
        "flatten",
        "getitem",
        "imag",
        "movedim",
        "narrow",
        "permute",
        "real",
        "reshape",
        "resolve_conj",
        "select",
        "slice",
        "split",
        "split_with_sizes",
        "squeeze",
        "swapaxes",
        "swapdims",
        "t",
        "to",
        "transpose",
        "unbind",
        "unflatten",
        "unfold",
        "unsqueeze",
        "view",
    }
)

#: Module types whose forward is a pure function of its inputs and frozen
#: parameters (never mutates an input argument in eval). Cache tensors fed
#: to any other ``call_module`` are opaque: the step graph cannot see inside
#: the module, so its cache arguments are treated as mutated.
_PURE_STEP_MODULE_TYPES = tuple(
    module_type
    for module_type in (
        getattr(nn, name, None)
        for name in (
            "AdaptiveAvgPool1d",
            "AdaptiveAvgPool2d",
            "AdaptiveAvgPool3d",
            "AdaptiveMaxPool1d",
            "AdaptiveMaxPool2d",
            "AdaptiveMaxPool3d",
            "AvgPool1d",
            "AvgPool2d",
            "AvgPool3d",
            "BatchNorm1d",
            "BatchNorm2d",
            "BatchNorm3d",
            "CELU",
            "ChannelShuffle",
            "ConstantPad1d",
            "ConstantPad2d",
            "ConstantPad3d",
            "Conv1d",
            "Conv2d",
            "Conv3d",
            "ConvTranspose1d",
            "ConvTranspose2d",
            "ConvTranspose3d",
            "Dropout",
            "ELU",
            "Embedding",
            "Flatten",
            "GELU",
            "GroupNorm",
            "Identity",
            "LayerNorm",
            "LeakyReLU",
            "Linear",
            "LogSoftmax",
            "MaxPool1d",
            "MaxPool2d",
            "MaxPool3d",
            "Mish",
            "MultiheadAttention",
            "PixelShuffle",
            "PixelUnshuffle",
            "ReflectionPad1d",
            "ReflectionPad2d",
            "ReflectionPad3d",
            "ReLU",
            "ReLU6",
            "ReplicationPad1d",
            "ReplicationPad2d",
            "ReplicationPad3d",
            "SiLU",
            "Sigmoid",
            "Softmax",
            "Softplus",
            "Tanh",
            "Unflatten",
            "Upsample",
            "ZeroPad1d",
            "ZeroPad2d",
            "ZeroPad3d",
        )
    )
    if isinstance(module_type, type)
)


def _node_target_name(target: Any) -> str:
    """Short operator name for an FX target across frontend spellings.

    ATen and prims overloads are checked via ``str`` first: an overload's
    ``__name__`` is its overload suffix (``Tensor``/``default``), not the
    operator name (``add``/``add_``/``convert_element_type``).
    """
    text = str(target)
    if text.startswith(("aten.", "prims.")):
        parts = text.split(".")
        return parts[1] if len(parts) > 1 else text
    raw = getattr(target, "__name__", None) or text
    return raw.rsplit(".", 1)[-1]


def _out_mutated_nodes(node: fx.Node) -> list[fx.Node]:
    """Nodes written through an ``out=`` keyword argument.

    ``out`` is keyword-only in the ATen schemas (``aten.add.out`` exports
    with the output tensor in ``kwargs`` and only the inputs positional),
    so a positional last argument must never be read as the output.
    """
    out = node.kwargs.get("out")
    return [out] if isinstance(out, fx.Node) else []


def _is_mutating_function_node(node: fx.Node) -> bool:
    """Whether a ``call_function``/``call_method`` node mutates an input.

    Covers in-place spellings (``add_`` family, ``setitem``), ``inplace=True``
    activations, and ``out=`` writes (see ``_out_mutated_nodes``).
    """
    if _out_mutated_nodes(node):
        return True
    name = _node_target_name(node.target)
    if name in _INPLACE_NODE_NAMES:
        return True
    if name.endswith("_") and not name.startswith("__"):
        return True
    if node.kwargs.get("inplace") is True:
        return True
    return (
        name in _INPLACE_ACTIVATION_NAMES
        and len(node.args) > 1
        and node.args[1] is True
    )


def _is_input_independent_constant(gm: fx.GraphModule, node: fx.Node) -> bool:
    """Whether ``node``'s value is fixed by constants alone, for every input.

    Walks the producer subgraph backwards: any placeholder dependence (even
    through a shape/dtype extraction) disqualifies it, as do ``call_module``
    nodes (module state and randomness are opaque to the graph; a folded
    pure module computation already appears as a ``get_attr`` buffer) and
    impure or in-place targets. This is ``fold_constants``' static-environment
    criterion, minus module calls. Example-value equality alone is never
    sufficient: two scene-derived cuts can coincide on the example inputs
    and diverge at runtime.
    """
    seen: set[fx.Node] = set()
    stack = [node]
    while stack:
        current = stack.pop()
        if current in seen:
            continue
        seen.add(current)
        if current.op == "placeholder":
            return False
        if current.op == "get_attr":
            try:
                resolved = resolve_attr(gm, str(current.target))
            except Exception:
                return False
            if isinstance(resolved, nn.Module):
                return False
            continue
        if current.op == "call_module":
            return False
        if current.op in ("call_function", "call_method"):
            name = _node_target_name(current.target)
            if name in _IMPURE_CONSTANT_NODE_NAMES or _is_mutating_function_node(current):
                return False
            stack.extend(current.all_input_nodes)
            continue
        return False
    return True


def _constant_tensor_key(
    tensor: torch.Tensor,
) -> tuple[torch.dtype, tuple[int, ...], bytes] | None:
    """Logical byte identity of a materialized tensor, or ``None``.

    The key is (dtype, shape, contiguous storage bytes) with the storage
    offset honoured, so a view and its contiguous copy key identically when
    their logical values match. Non-tensor, sparse, quantized, and meta
    tensors have no usable materialized bytes and return ``None``.
    """
    if (
        not isinstance(tensor, torch.Tensor)
        or tensor.is_sparse
        or tensor.is_quantized
        or tensor.is_meta
    ):
        return None
    try:
        cpu = tensor.detach().cpu().contiguous()
        start = cpu.storage_offset() * cpu.element_size()
        stop = start + cpu.numel() * cpu.element_size()
        raw = bytes(cpu.untyped_storage()[start:stop])
    except Exception:
        return None
    return (cpu.dtype, tuple(cpu.shape), raw)


class _ExpressionKeyDecline(Exception):
    """Internal unwind for a producer tree with no structural key."""


def _producer_tree_nodes(root: fx.Node) -> set[fx.Node]:
    """Every node feeding ``root`` (root included), by identity."""
    seen: set[fx.Node] = set()
    stack = [root]
    while stack:
        current = stack.pop()
        if current in seen:
            continue
        seen.add(current)
        stack.extend(current.all_input_nodes)
    return seen


def _expression_target_key(target: Any) -> tuple[str, str, str, str]:
    """Stable identity of an op target across FX spellings.

    ``str(torch.cos)`` embeds a process address, so the text is cut at
    ``" at "``; module/qualname carry the stable identity (``aten.cos``
    overloads keep their overload in the text, ``aten.mul.Tensor`` vs
    ``aten.mul.Scalar``). Method targets are plain strings.
    """
    if isinstance(target, str):
        return ("method", "", "", target)
    module = str(getattr(target, "__module__", "") or "")
    qualname = str(getattr(target, "__qualname__", "") or "")
    text = str(target).split(" at ")[0]
    return ("target", module, qualname, text)


def _expression_structural_key(
    scene_gm: fx.GraphModule,
    root: fx.Node,
    *,
    key_buffers_by_value: bool = False,
) -> tuple[Any, ...] | None:
    """Recursive structural key of a producer tree, or ``None`` if ineligible.

    Two producers key equal only when every node matches in kind and target,
    every argument matches (node arguments by their own subkeys, scalars by
    value -- floats with sign bit so ``-0.0``/``+0.0`` stay apart), and every
    leaf matches by identity: placeholders by node object (the same scene
    placeholder node, never merely the same shape), ``get_attr`` reads by
    target *name* (or by ``_constant_tensor_key`` when
    ``key_buffers_by_value=True`` for unmutated static buffers across
    per-layer submodules). Any ``call_module`` node, any op outside
    ``_PURE_EXPRESSION_NODE_NAMES``, any mutating/``out=`` node, a
    module-valued ``get_attr``, an unmaterializable tensor argument, or an
    over-large tree disqualifies the whole tree. Keys are computed in graph
    (topological) order over the collected tree, so shared subtrees are keyed
    once and no recursion depth is consumed.
    """
    tree = _producer_tree_nodes(root)
    if len(tree) > 256:
        return None

    def encode(value: Any, keys: Mapping[fx.Node, tuple[Any, ...]]) -> tuple[Any, ...]:
        if isinstance(value, fx.Node):
            subkey = keys.get(value)
            if subkey is None:
                raise _ExpressionKeyDecline
            return ("node", subkey)
        if isinstance(value, bool):
            return ("bool", value)
        if isinstance(value, float):
            return ("float", value, math.copysign(1.0, value))
        if isinstance(value, int):
            return ("int", value)
        if value is None:
            return ("none",)
        if value is Ellipsis:
            return ("ellipsis",)
        if isinstance(value, slice):
            return (
                "slice",
                encode(value.start, keys),
                encode(value.stop, keys),
                encode(value.step, keys),
            )
        if isinstance(value, (list, tuple)):
            return ("seq", tuple(encode(item, keys) for item in value))
        if isinstance(value, dict):
            return (
                "dict",
                tuple(
                    (repr(key), encode(item, keys))
                    for key, item in sorted(value.items(), key=lambda kv: repr(kv[0]))
                ),
            )
        if isinstance(value, torch.dtype):
            return ("dtype", str(value))
        if isinstance(value, torch.device):
            return ("device", str(value))
        if isinstance(value, torch.Tensor):
            tensor_key = _constant_tensor_key(value)
            if tensor_key is None:
                raise _ExpressionKeyDecline
            return ("tensor", tensor_key)
        if isinstance(value, sympy.Basic):
            return ("sympy", str(value))
        if isinstance(value, str):
            return ("str", value)
        return ("py", type(value).__qualname__, repr(value))

    keys: dict[fx.Node, tuple[Any, ...]] = {}
    try:
        for node in scene_gm.graph.nodes:
            if node not in tree:
                continue
            if node.op == "placeholder":
                keys[node] = ("placeholder", id(node))
            elif node.op == "get_attr":
                try:
                    resolved = resolve_attr(scene_gm, str(node.target))
                except Exception:
                    return None
                if isinstance(resolved, nn.Module) or callable(resolved):
                    return None
                if (
                    key_buffers_by_value
                    and isinstance(resolved, torch.Tensor)
                    and not isinstance(resolved, nn.Parameter)
                ):
                    tensor_key = _constant_tensor_key(resolved)
                    if tensor_key is not None:
                        keys[node] = ("get_attr_value", tensor_key)
                        continue
                keys[node] = ("get_attr", str(node.target))
            elif node.op in ("call_function", "call_method"):
                name = _node_target_name(node.target)
                if (
                    name in _IMPURE_CONSTANT_NODE_NAMES
                    or name not in _PURE_EXPRESSION_NODE_NAMES
                    or _is_mutating_function_node(node)
                    or _out_mutated_nodes(node)
                ):
                    return None
                keys[node] = (
                    node.op,
                    _expression_target_key(node.target),
                    encode(node.args, keys),
                    encode(node.kwargs, keys),
                )
            else:
                return None
    except _ExpressionKeyDecline:
        return None
    return keys.get(root)


def _alias_source_nodes(
    root: fx.Node, modules: Mapping[str, nn.Module]
) -> set[fx.Node]:
    """Nodes sharing storage with ``root`` through alias-preserving ops."""
    found: set[fx.Node] = set()
    stack = [root]
    while stack:
        current = stack.pop()
        if current in found:
            continue
        found.add(current)
        if current.op in ("placeholder", "get_attr"):
            continue
        if current.op == "call_module":
            if (
                isinstance(modules.get(str(current.target)), nn.Identity)
                and current.args
                and isinstance(current.args[0], fx.Node)
            ):
                stack.append(current.args[0])
            continue
        if (
            current.op in ("call_function", "call_method")
            and _node_target_name(current.target) in _ALIAS_PRESERVING_NODE_NAMES
        ):
            stack.extend(current.all_input_nodes)
    return found


def _scene_tainted_nodes(scene_gm: fx.GraphModule) -> set[fx.Node]:
    """Scene nodes mutated in place (or aliasing a mutated node) in the scene graph.

    A structural producer is a deterministic function of its leaves only
    while nothing in the scene graph writes into its tree between the leaf
    read and the cut: an in-place op on a tree node (or a view of one), an
    ``out=`` write onto it, an inplace module, or an opaque ``call_module``
    consuming it therefore taints the whole tree -- the same module purity
    split as ``_mutated_cache_indices`` on the step side.
    """
    modules = dict(scene_gm.named_modules())
    tainted: set[fx.Node] = set()
    for node in scene_gm.graph.nodes:
        roots: list[fx.Node] = []
        if node.op == "call_module":
            module = modules.get(str(node.target))
            if module is not None and getattr(module, "inplace", False) is True:
                roots = list(node.all_input_nodes)
            elif module is None or not isinstance(module, _PURE_STEP_MODULE_TYPES):
                roots = list(node.all_input_nodes)
        elif node.op in ("call_function", "call_method"):
            roots.extend(_out_mutated_nodes(node))
            if _is_mutating_function_node(node) and node.args:
                first = node.args[0]
                if isinstance(first, fx.Node) and first not in roots:
                    roots.append(first)
        for root in roots:
            tainted.update(_alias_source_nodes(root, modules))
    return tainted


def _cache_indices_through_alias(
    root: fx.Node,
    cache_positions: Mapping[fx.Node, int],
    modules: Mapping[str, nn.Module],
) -> set[int]:
    """Cache positions sharing storage with ``root`` through view ops.

    Walks backwards through alias-preserving ops only; tuple-producing ops
    (``unbind``/``chunk``/``split``) are reached the same way via their
    ``getitem`` consumer. A non-view op (``clone``, arithmetic, a pure
    module) breaks the chain: its result has fresh storage.
    """
    found: set[int] = set()
    seen: set[fx.Node] = set()
    stack = [root]
    while stack:
        current = stack.pop()
        if current in seen:
            continue
        seen.add(current)
        if current in cache_positions:
            found.add(cache_positions[current])
            continue
        if current.op == "placeholder":
            continue
        if current.op == "call_module":
            if (
                isinstance(modules.get(str(current.target)), nn.Identity)
                and current.args
                and isinstance(current.args[0], fx.Node)
            ):
                stack.append(current.args[0])
            continue
        if (
            current.op in ("call_function", "call_method")
            and _node_target_name(current.target) in _ALIAS_PRESERVING_NODE_NAMES
        ):
            stack.extend(current.all_input_nodes)
    return found


def _mutated_cache_indices(
    step_gm: fx.GraphModule, varying_count: int, cache_count: int
) -> set[int]:
    """Cache positions mutated in place anywhere in the step graph.

    A cache placeholder is tainted when a mutating node (an ``add_``-family
    op, a ``setitem``, an ``inplace=True`` activation/module, an ``out=``
    write, or an opaque ``call_module``) acts on it directly or through
    alias-preserving view ops. Mutating a ``clone`` of a cache tensor does
    not taint it. A placeholder-count mismatch taints every cache position:
    the boundary cannot be mapped confidently, so nothing may be deduped.
    """
    placeholders = [n for n in step_gm.graph.nodes if n.op == "placeholder"]
    if len(placeholders) != varying_count + cache_count:
        return set(range(cache_count))
    cache_positions = {
        node: idx for idx, node in enumerate(placeholders[varying_count:])
    }
    modules = dict(step_gm.named_modules())
    tainted: set[int] = set()
    for node in step_gm.graph.nodes:
        mutated_roots: list[fx.Node] = []
        if node.op == "call_module":
            module = modules.get(str(node.target))
            if (
                module is not None
                and getattr(module, "inplace", False) is True
                and node.args
                and isinstance(node.args[0], fx.Node)
            ):
                mutated_roots = [node.args[0]]
            elif module is None or not isinstance(module, _PURE_STEP_MODULE_TYPES):
                # Opaque module: its forward could mutate any tensor argument.
                mutated_roots = [
                    arg for arg in node.args if isinstance(arg, fx.Node)
                ]
        elif node.op in ("call_function", "call_method"):
            mutated_roots.extend(_out_mutated_nodes(node))
            if _is_mutating_function_node(node) and node.args:
                first = node.args[0]
                if isinstance(first, fx.Node) and first not in mutated_roots:
                    mutated_roots.append(first)
        for root in mutated_roots:
            tainted.update(_cache_indices_through_alias(root, cache_positions, modules))
    return tainted


def _expand_mutation_through_scene_views(
    scene_gm: fx.GraphModule,
    scene_outputs: Sequence[Any],
    mutated: set[int],
) -> set[int]:
    """Expand step-side mutation taint across scene outputs sharing storage.

    Two scene outputs alias each other when walking backwards through
    alias-preserving ops from both producers reaches a common terminal node
    (e.g. a ``movedim``/``select`` cut that is a view of the ``cos`` cut):
    mutating the view in the step graph mutates the base tensor returned in
    the same encoding, so the base copy must keep its own boundary tensor.
    """
    if not mutated:
        return mutated
    modules = dict(scene_gm.named_modules())
    terminals_by_output: list[set[fx.Node]] = []
    for producer in scene_outputs:
        terminals: set[fx.Node] = set()
        if isinstance(producer, fx.Node):
            seen: set[fx.Node] = set()
            stack = [producer]
            while stack:
                current = stack.pop()
                if current in seen:
                    continue
                seen.add(current)
                if current.op == "call_module" and isinstance(
                    modules.get(str(current.target)), nn.Identity
                ):
                    if current.args and isinstance(current.args[0], fx.Node):
                        stack.append(current.args[0])
                    continue
                if (
                    current.op in ("call_function", "call_method")
                    and _node_target_name(current.target)
                    in _ALIAS_PRESERVING_NODE_NAMES
                ):
                    stack.extend(current.all_input_nodes)
                    continue
                terminals.add(current)
        terminals_by_output.append(terminals)
    expanded = set(mutated)
    for idx, terminals in enumerate(terminals_by_output):
        if idx in mutated:
            continue
        if any(
            terminals & terminals_by_output[other]
            for other in mutated
            if other != idx
        ):
            expanded.add(idx)
    return expanded


def _dedupe_identical_constant_cuts(
    scene_gm: fx.GraphModule,
    step_gm: fx.GraphModule,
    cache_tensors: Sequence[Any],
    *,
    varying_count: int,
) -> tuple[tuple[int, ...], RewriteEvent | None]:
    """Collapse byte-identical constant cuts to one scene output, post-split.

    Runs on the simplified subgraphs, where folded constants have
    materialized as scene buffers: two cuts dedupe only when both producers
    are provably input-independent constants (see
    ``_is_input_independent_constant``), neither copy is mutated in place in
    the step graph, and the materialized cache tensors share dtype, shape,
    and bytes. Identical bytes at identical shape are then sufficient for
    value semantics in both graphs: every runtime scene encoding produces
    that same constant, the step graph reads it through the surviving
    placeholder, and the ONNX boundary (derived from these graphs by the
    exporter) carries one tensor instead of two. Non-tensor cuts and any
    structural mismatch are kept untouched. Returns the kept cache indices
    and the recorded rewrite, or all indices and ``None`` for a no-op.
    """
    before = len(cache_tensors)
    all_indices = tuple(range(before))
    output_nodes = [n for n in scene_gm.graph.nodes if n.op == "output"]
    step_placeholders = [n for n in step_gm.graph.nodes if n.op == "placeholder"]
    if len(output_nodes) != 1 or len(step_placeholders) != varying_count + before:
        return all_indices, None
    output_node = output_nodes[0]
    if len(output_node.args) == 1 and isinstance(output_node.args[0], (tuple, list)):
        wrapped = True
        scene_outputs: list[Any] = list(output_node.args[0])
    elif len(output_node.args) == 1 and isinstance(output_node.args[0], fx.Node):
        wrapped = False
        scene_outputs = [output_node.args[0]]
    else:
        return all_indices, None
    if len(scene_outputs) != before:
        return all_indices, None

    mutated = _mutated_cache_indices(step_gm, varying_count, before)
    mutated = _expand_mutation_through_scene_views(scene_gm, scene_outputs, mutated)
    survivors: dict[tuple[torch.dtype, tuple[int, ...], bytes], int] = {}
    kept: list[int] = []
    removed_survivor: dict[int, int] = {}
    saved_bytes = 0
    for idx, (producer, tensor) in enumerate(zip(scene_outputs, cache_tensors)):
        key = None
        if (
            idx not in mutated
            and isinstance(producer, fx.Node)
            and _is_input_independent_constant(scene_gm, producer)
        ):
            key = _constant_tensor_key(tensor)
        if key is None:
            kept.append(idx)
        elif key in survivors:
            removed_survivor[idx] = survivors[key]
            saved_bytes += tensor.numel() * tensor.element_size()
        else:
            survivors[key] = idx
            kept.append(idx)
    if not removed_survivor:
        return all_indices, None

    carried = tuple(
        scene_outputs[idx].meta["markat_lineage"]
        for idx in removed_survivor
        if isinstance(scene_outputs[idx], fx.Node)
        and "markat_lineage" in scene_outputs[idx].meta
    )
    new_outputs = tuple(scene_outputs[idx] for idx in kept)
    output_node.args = (new_outputs,) if wrapped else (new_outputs[0],)
    scene_gm.graph.eliminate_dead_code()
    scene_gm.recompile()

    cache_placeholders = step_placeholders[varying_count:]
    for removed_idx in sorted(removed_survivor, reverse=True):
        duplicate = cache_placeholders[removed_idx]
        duplicate.replace_all_uses_with(cache_placeholders[removed_survivor[removed_idx]])
        step_gm.graph.erase_node(duplicate)
    step_gm.recompile()
    scene_gm.graph.lint()
    step_gm.graph.lint()

    event = RewriteEvent(
        phase="boundary_dedupe",
        rule_name="identical_constant_cut",
        description=(
            f"Deduped {len(removed_survivor)} byte-identical constant cut "
            f"tensor(s); boundary cache tensors {before} -> {len(kept)}"
        ),
        nodes_before=before,
        nodes_after=len(kept),
        bytes_delta=float(-saved_bytes),
        rewrite_id=next_rewrite_key(scene_gm, "boundary_dedupe", "identical_constant_cut"),
        target_nodes=tuple(
            scene_outputs[idx].name
            for idx in kept
            if isinstance(scene_outputs[idx], fx.Node)
        ),
        carried_lineage=carried,
    )
    return tuple(kept), event


def _dedupe_identical_expression_cuts(
    scene_gm: fx.GraphModule,
    step_gm: fx.GraphModule,
    cache_tensors: Sequence[Any],
    *,
    varying_count: int,
) -> tuple[tuple[int, ...], RewriteEvent | None]:
    """Collapse cuts whose producers are identical pure expressions, post-split.

    Runs after :func:`_dedupe_identical_constant_cuts`, on the simplified
    subgraphs (``hoist_loop_invariant_conditioning`` step 4): a cut that
    MKT-1322 declined because its producer reads a scene input -- the
    per-layer ``sin``/``cos(position_ids * freqs)`` tables and masks of the
    MKT-1334 census -- still dedupes here when a second cut's producer is
    either the exact same ``fx.Node`` object (already CSE-merged in the
    scene graph, emitting redundant ONNX ``_alias_*`` outputs) or the
    *same deterministic expression on the same leaf nodes*
    (``_expression_structural_key(..., key_buffers_by_value=True)``):
    placeholders by node identity, ``get_attr`` buffers by tensor value
    when unmutated in the scene graph, pure whitelisted ops only (any
    impure, mutating, or ``call_module`` node in the tree disqualifies
    structural matching). Identical expression on identical inputs is the
    same tensor at every runtime encoding, which is exactly the soundness
    MKT-1322's byte criterion could not grant input-dependent producers.
    Two further guards mirror the constant pass: neither copy may be
    mutated in the step graph (``_mutated_cache_indices`` expanded through
    scene views), and no node of a structurally matched producer tree may
    be mutated inside the scene graph (``_scene_tainted_nodes``). As
    defense in depth the materialized example tensors must also agree byte
    for byte (``_constant_tensor_key``), so a whitelist mistake that
    already diverges on the example cannot merge. Input-independent
    duplicates remain MKT-1322's byte criterion, applied first. Returns
    the kept cache indices (relative to ``cache_tensors``) and the
    recorded rewrite, or all indices and ``None`` for a no-op.
    """
    before = len(cache_tensors)
    all_indices = tuple(range(before))
    output_nodes = [n for n in scene_gm.graph.nodes if n.op == "output"]
    step_placeholders = [n for n in step_gm.graph.nodes if n.op == "placeholder"]
    if len(output_nodes) != 1 or len(step_placeholders) != varying_count + before:
        return all_indices, None
    output_node = output_nodes[0]
    if len(output_node.args) == 1 and isinstance(output_node.args[0], (tuple, list)):
        wrapped = True
        scene_outputs: list[Any] = list(output_node.args[0])
    elif len(output_node.args) == 1 and isinstance(output_node.args[0], fx.Node):
        wrapped = False
        scene_outputs = [output_node.args[0]]
    else:
        return all_indices, None
    if len(scene_outputs) != before:
        return all_indices, None

    mutated = _mutated_cache_indices(step_gm, varying_count, before)
    mutated = _expand_mutation_through_scene_views(scene_gm, scene_outputs, mutated)
    scene_tainted = _scene_tainted_nodes(scene_gm)
    scene_modules = dict(scene_gm.named_modules())
    survivors: dict[tuple[Any, ...], int] = {}
    same_node_survivors: dict[int, int] = {}
    kept: list[int] = []
    removed_survivor: dict[int, int] = {}
    saved_bytes = 0
    for idx, (producer, tensor) in enumerate(zip(scene_outputs, cache_tensors)):
        if (
            idx in mutated
            or not isinstance(producer, fx.Node)
            or not isinstance(tensor, torch.Tensor)
            or tensor.is_sparse
            or tensor.is_quantized
            or tensor.is_meta
        ):
            kept.append(idx)
            continue
        tensor_key = _constant_tensor_key(tensor)
        if tensor_key is None:
            kept.append(idx)
            continue
        node_id = id(producer)
        producer_tree = _producer_tree_nodes(producer)
        has_impure = any(
            (
                node.op in ("call_function", "call_method")
                and _node_target_name(node.target) in _IMPURE_CONSTANT_NODE_NAMES
            )
            or (
                node.op == "call_module"
                and not isinstance(
                    scene_modules.get(str(node.target)), _PURE_STEP_MODULE_TYPES
                )
            )
            for node in producer_tree
        )
        if not has_impure and node_id in same_node_survivors:
            removed_survivor[idx] = same_node_survivors[node_id]
            saved_bytes += tensor.numel() * tensor.element_size()
            continue
        survivor_key: tuple[Any, ...] | None = None
        structural_key = (
            None
            if has_impure
            else _expression_structural_key(
                scene_gm, producer, key_buffers_by_value=True
            )
        )
        if structural_key is not None and not (producer_tree & scene_tainted):
            survivor_key = (structural_key, tensor_key)
        if survivor_key is not None and survivor_key in survivors:
            survivor = survivors[survivor_key]
            removed_survivor[idx] = survivor
            same_node_survivors[node_id] = survivor
            saved_bytes += tensor.numel() * tensor.element_size()
        else:
            if survivor_key is not None:
                survivors[survivor_key] = idx
            if not has_impure:
                same_node_survivors[node_id] = idx
            kept.append(idx)
    if not removed_survivor:
        return all_indices, None

    carried = tuple(
        scene_outputs[idx].meta["markat_lineage"]
        for idx in removed_survivor
        if isinstance(scene_outputs[idx], fx.Node)
        and "markat_lineage" in scene_outputs[idx].meta
    )
    new_outputs = tuple(scene_outputs[idx] for idx in kept)
    output_node.args = (new_outputs,) if wrapped else (new_outputs[0],)
    scene_gm.graph.eliminate_dead_code()
    scene_gm.recompile()

    cache_placeholders = step_placeholders[varying_count:]
    for removed_idx in sorted(removed_survivor, reverse=True):
        duplicate = cache_placeholders[removed_idx]
        duplicate.replace_all_uses_with(cache_placeholders[removed_survivor[removed_idx]])
        step_gm.graph.erase_node(duplicate)
    step_gm.recompile()
    scene_gm.graph.lint()
    step_gm.graph.lint()

    event = RewriteEvent(
        phase="boundary_dedupe",
        rule_name="identical_expression_cut",
        description=(
            f"Deduped {len(removed_survivor)} structurally identical expression cut "
            f"tensor(s); boundary cache tensors {before} -> {len(kept)}"
        ),
        nodes_before=before,
        nodes_after=len(kept),
        bytes_delta=float(-saved_bytes),
        rewrite_id=next_rewrite_key(
            scene_gm, "boundary_dedupe", "identical_expression_cut"
        ),
        target_nodes=tuple(
            scene_outputs[idx].name
            for idx in kept
            if isinstance(scene_outputs[idx], fx.Node)
        ),
        carried_lineage=carried,
    )
    return tuple(kept), event


def _combine_boundary_dedupe_events(
    scene_gm: fx.GraphModule,
    constant_event: RewriteEvent | None,
    expression_event: RewriteEvent | None,
) -> RewriteEvent | None:
    """Merge the constant (MKT-1322) and expression (MKT-1334) dedupe events.

    ``LoopHoistReport.boundary_dedupe`` carries one event: a single-criterion
    run keeps that criterion's event verbatim (rule name and counts), while a
    run where both criteria fired records one combined event whose
    ``nodes_before``/``nodes_after`` span the whole boundary reduction and
    whose description carries both removal counts.
    """
    if constant_event is None:
        return expression_event
    if expression_event is None:
        return constant_event
    constant_removed = constant_event.nodes_before - constant_event.nodes_after
    expression_removed = (
        expression_event.nodes_before - expression_event.nodes_after
    )
    return RewriteEvent(
        phase="boundary_dedupe",
        rule_name="identical_constant_and_expression_cut",
        description=(
            f"Deduped {constant_removed} byte-identical constant cut tensor(s) "
            f"and {expression_removed} structurally identical expression cut "
            f"tensor(s); boundary cache tensors {constant_event.nodes_before} "
            f"-> {expression_event.nodes_after}"
        ),
        nodes_before=constant_event.nodes_before,
        nodes_after=expression_event.nodes_after,
        bytes_delta=constant_event.bytes_delta + expression_event.bytes_delta,
        flops_delta=constant_event.flops_delta + expression_event.flops_delta,
        rewrite_id=next_rewrite_key(
            scene_gm, "boundary_dedupe", "identical_constant_and_expression_cut"
        ),
        target_nodes=tuple(
            dict.fromkeys(constant_event.target_nodes + expression_event.target_nodes)
        ),
        carried_lineage=constant_event.carried_lineage
        + expression_event.carried_lineage,
    )


def _promote_constant_cuts_to_step_initializers(
    scene_gm: fx.GraphModule,
    step_gm: fx.GraphModule,
    cache_tensors: Sequence[Any],
    *,
    varying_count: int,
) -> tuple[tuple[int, ...], RewriteEvent | None, tuple[str, ...]]:
    """Promote surviving input-independent constant cuts to step initializers.

    Runs after :func:`_dedupe_identical_constant_cuts`, on the simplified
    subgraphs, so only the single surviving copy of each constant can
    promote. A cut promotes only when BOTH guards pass: its scene producer
    is provably input-independent (``_is_input_independent_constant``) and
    its boundary position is not mutated in the step graph
    (``_mutated_cache_indices`` expanded through scene-view alias classes
    by ``_expand_mutation_through_scene_views``) -- a promoted tensor lives
    in one step buffer read by every step, so an in-place mutation would
    persist across all K steps. The materialized cache tensor must also
    have usable bytes (``_constant_tensor_key``), which excludes non-tensor,
    sparse, quantized, meta, and otherwise unloadable cuts.

    For each promoted cut the value is cloned onto the step module as a
    buffer named after the surviving ``cached_scene_*`` placeholder
    (uniquified on collision), the step placeholder is replaced by a
    ``get_attr`` read, the cut is removed from the scene outputs, and
    orphaned scene/step buffers are cleaned up. Structural mismatches
    (output-node count, boundary arity, a bare multi-arg scene output) and
    a promotion that would leave the scene encoder with no outputs -- an
    invalid ONNX graph -- decline the whole rewrite untouched. Returns the
    crossed cache indices (relative to ``cache_tensors``), the recorded
    rewrite, and the promoted buffer names in boundary order.
    """
    before = len(cache_tensors)
    all_indices = tuple(range(before))
    output_nodes = [n for n in scene_gm.graph.nodes if n.op == "output"]
    step_placeholders = [n for n in step_gm.graph.nodes if n.op == "placeholder"]
    step_output_nodes = [n for n in step_gm.graph.nodes if n.op == "output"]
    if (
        len(output_nodes) != 1
        or len(step_output_nodes) != 1
        or len(step_placeholders) != varying_count + before
    ):
        return all_indices, None, ()
    output_node = output_nodes[0]
    if len(output_node.args) == 1 and isinstance(output_node.args[0], (tuple, list)):
        wrapped = True
        scene_outputs: list[Any] = list(output_node.args[0])
    elif len(output_node.args) == 1 and isinstance(output_node.args[0], fx.Node):
        wrapped = False
        scene_outputs = [output_node.args[0]]
    else:
        return all_indices, None, ()
    if len(scene_outputs) != before:
        return all_indices, None, ()

    mutated = _mutated_cache_indices(step_gm, varying_count, before)
    mutated = _expand_mutation_through_scene_views(scene_gm, scene_outputs, mutated)
    candidates: list[int] = []
    for idx, (producer, tensor) in enumerate(zip(scene_outputs, cache_tensors)):
        if idx in mutated:
            continue
        if not isinstance(producer, fx.Node):
            continue
        if not _is_input_independent_constant(scene_gm, producer):
            continue
        if _constant_tensor_key(tensor) is None:
            continue
        candidates.append(idx)
    if not candidates:
        return all_indices, None, ()
    candidate_set = set(candidates)
    crossed = tuple(idx for idx in range(before) if idx not in candidate_set)
    if not crossed:
        return all_indices, None, ()

    # Stable buffer names: the survivor placeholder's own name, uniquified
    # against everything the step module already owns at its top level.
    existing_names: set[str] = set()
    for named in (
        dict(step_gm.named_parameters()),
        dict(step_gm.named_buffers()),
        dict(step_gm.named_modules()),
    ):
        for name in named:
            existing_names.add(name)
            existing_names.add(name.split(".")[0])
    cache_placeholders = step_placeholders[varying_count:]
    promoted_names: dict[int, str] = {}
    for idx in candidates:
        base = cache_placeholders[idx].name
        name = base
        suffix = 0
        while name in existing_names or name in promoted_names.values():
            suffix += 1
            name = f"{base}_promoted" if suffix == 1 else f"{base}_promoted_{suffix - 1}"
        promoted_names[idx] = name

    saved_bytes = 0
    for idx in candidates:
        tensor = cache_tensors[idx]
        step_gm.register_buffer(
            promoted_names[idx], tensor.detach().clone().contiguous()
        )
        saved_bytes += tensor.numel() * tensor.element_size()

    carried = tuple(
        scene_outputs[idx].meta["markat_lineage"]
        for idx in candidates
        if isinstance(scene_outputs[idx], fx.Node)
        and "markat_lineage" in scene_outputs[idx].meta
    )

    # Step surgery first, while the scene producer nodes (and their
    # metadata) are still intact: placeholder -> cloned buffer via get_attr.
    for idx in candidates:
        placeholder = cache_placeholders[idx]
        user_set = set(placeholder.users)
        anchor = next(
            (n for n in step_gm.graph.nodes if n in user_set),
            step_output_nodes[0],
        )
        with step_gm.graph.inserting_before(anchor):
            attr_node = step_gm.graph.get_attr(promoted_names[idx])
        producer = scene_outputs[idx]
        if isinstance(producer, fx.Node):
            for key in ("markat_lineage", "tensor_meta"):
                if key in producer.meta:
                    attr_node.meta[key] = producer.meta[key]
        tensor = cache_tensors[idx]
        attr_node.meta["markat_shape"] = tuple(tensor.shape)
        attr_node.meta["markat_dtype"] = tensor.dtype
        attr_node.meta["is_static_const"] = True
        placeholder.replace_all_uses_with(attr_node)
        step_gm.graph.erase_node(placeholder)
    step_gm.recompile()

    # Scene surgery: drop promoted cuts from the outputs, then dead-code
    # the producers and orphaned buffers away.
    new_outputs = tuple(
        producer for idx, producer in enumerate(scene_outputs) if idx not in candidate_set
    )
    output_node.args = (new_outputs,) if wrapped else (new_outputs[0],)
    scene_gm.graph.eliminate_dead_code()
    scene_gm.recompile()

    from markat.egraph.pass_runner import _cleanup_unused_submodules_and_buffers

    _cleanup_unused_submodules_and_buffers(scene_gm)
    _cleanup_unused_submodules_and_buffers(step_gm)
    scene_gm.graph.lint()
    step_gm.graph.lint()

    event = RewriteEvent(
        phase="boundary_promotion",
        rule_name="constant_cut_to_step_initializer",
        description=(
            f"Promoted {len(candidates)} input-independent constant cut "
            f"tensor(s) to step initializers; boundary cache tensors "
            f"{before} -> {len(crossed)}"
        ),
        nodes_before=before,
        nodes_after=len(crossed),
        bytes_delta=float(-saved_bytes),
        rewrite_id=next_rewrite_key(
            scene_gm, "boundary_promotion", "constant_cut_to_step_initializer"
        ),
        target_nodes=tuple(promoted_names[idx] for idx in candidates),
        carried_lineage=carried,
    )
    return crossed, event, tuple(promoted_names[idx] for idx in candidates)


_MATMUL_TARGET_TOKENS = ("addmm", "matmul", "bmm", ".mm.", "linear")


def _graph_may_contribute_quantization_error(
    gm: fx.GraphModule, qconfig: QuantizationConfig
) -> bool:
    """Whether ``gm`` can carry planner-priced quantization error.

    Traced graphs carry eligible ``nn.Linear``/``nn.Conv2d`` leaves
    directly. Exported/decomposed graphs carry the same weights as
    floating tensors feeding matmul-family nodes instead (linear
    resynthesis inside ``simplify`` materializes the leaves later), so a
    graph also counts when such a weight tensor of at least
    ``min_weight_elements`` elements feeds a matmul-family node.
    (Pattern carried over from the MKT-1372 budget-split design.)
    """
    if not qconfig.enabled:
        return False
    for mod in gm.modules():
        if type(mod) is nn.Linear and mod.weight.numel() >= qconfig.min_weight_elements:
            return True
        if (
            qconfig.quantize_conv2d
            and type(mod) is nn.Conv2d
            and mod.weight.numel() >= qconfig.min_weight_elements
        ):
            return True
    has_matmul = any(
        any(token in str(node.target).lower() for token in _MATMUL_TARGET_TOKENS)
        for node in gm.graph.nodes
    )
    if not has_matmul:
        return False
    tensors = [t for _, t in gm.named_parameters()] + [t for _, t in gm.named_buffers()]
    return any(
        t.is_floating_point() and t.numel() >= qconfig.min_weight_elements
        for t in tensors
    )


def _derive_bundle_error_graph_count(
    scene_gm: fx.GraphModule,
    step_gm: fx.GraphModule,
    qconfig: QuantizationConfig,
) -> int:
    """Number of bundle graphs that may carry quantization error.

    The split's products are the bundle's graphs -- the scene encoder run
    once per tick and the denoise step run every step. Both are
    simplified, and hence quantized, independently, so each product that
    may carry planner-priced quantization error contributes one. A
    product with no eligible layer consumes no planner budget, so
    counting products -- never a hardcoded constant -- is the whole
    derivation. (Pattern carried over from the MKT-1372 design.)
    """
    return sum(
        1
        for gm in (scene_gm, step_gm)
        if _graph_may_contribute_quantization_error(gm, qconfig)
    )


#: MKT-1378 bundle-level rollout guardrail ladder. Each rung is
#: ``(scene_delta_db, step_delta_db)``: the effective per-graph SQNR floor
#: is the caller's configured ``min_sqnr_db`` plus the delta (and the
#: relative-L2 cap divided by ``10 ** (delta / 20)``, the same energy
#: scaling), applied on a config *copy* -- the planner's existing floor
#: channel, never a mutation of the caller's config. ``None`` plans that
#: graph with quantization disabled (FP32/no-quant). Rungs escalate one
#: graph's target at a time in fixed scene-then-step order; whenever the
#: scene target changes the step is replanned afterwards at its current
#: target against the finalized scene outputs, so every evaluated bundle
#: is the matched pair (step activation scales calibrated on the exact
#: scene cache it rolls out with). The ladder is bounded: at most
#: ``len(_BUNDLE_ROLLOUT_GUARDRAIL_LADDER)`` matched evaluations (rung 0
#: plus six escalations), terminating at FP32/no-quant for both graphs.
#: The FP32 terminal rung supersedes a latency-mode cap: the bundle
#: rollout floor is the hard acceptance, and no rung may certify a
#: bundle it measured below floor.
_BUNDLE_ROLLOUT_GUARDRAIL_LADDER: tuple[tuple[float | None, float | None], ...] = (
    (0.0, 0.0),
    (3.0, 0.0),
    (3.0, 3.0),
    (10.0, 3.0),
    (10.0, 10.0),
    (None, 10.0),
    (None, None),
)


def _energy_additive_floor_delta_db(graph_count: int) -> float:
    """Per-subgraph SQNR floor uplift ``+10 * log10(G)`` dB (MKT-1372).

    Splitting an energy-additive distortion budget evenly across ``G``
    error-carrying graphs scales each graph's allowed noise energy by
    ``1 / G``, raising its target SQNR floor by ``10 * log10(G)`` dB
    (0.0 dB for ``G == 1``).
    """
    if isinstance(graph_count, bool) or graph_count <= 0:
        raise ValueError(
            f"graph_count must be a positive integer for energy-additive "
            f"budget split, got {graph_count!r}"
        )
    if graph_count == 1:
        return 0.0
    return 10.0 * math.log10(graph_count)


def _energy_additive_effective_floor_db(
    floor_db: float | None, graph_count: int
) -> float | None:
    """Return ``floor_db + 10 * log10(G)`` for finite floors (MKT-1372).

    Validates ``graph_count`` first, then preserves ``None`` and non-finite
    floors (``inf``, ``-inf``, ``nan``) unchanged.
    """
    delta_db = _energy_additive_floor_delta_db(graph_count)
    if floor_db is None or not math.isfinite(floor_db):
        return floor_db
    return floor_db + delta_db


def _bundle_budget_split_config(
    base: SimplificationConfig, graph_count: int
) -> SimplificationConfig:
    """Config copy with rung-0 energy-additive floor uplift (MKT-1372).

    Validates ``graph_count`` via :func:`_energy_additive_floor_delta_db`.
    Returns ``base`` itself when quantization is disabled, ``graph_count == 1``
    (0 dB shift), or ``min_sqnr_db`` is non-finite. Otherwise delegates to
    :func:`_bundle_rung_config` so the caller's config is never mutated.
    """
    delta_db = _energy_additive_floor_delta_db(graph_count)
    if (
        not base.quantization.enabled
        or delta_db == 0.0
        or not math.isfinite(base.quantization.min_sqnr_db)
    ):
        return base
    return _bundle_rung_config(base, delta_db)


def _energy_additive_combined_sqnr_db(
    sqnr_values: Sequence[float | None],
) -> float | None:
    """Combine per-graph SQNR values (dB) assuming additive noise energy."""
    present = [s for s in sqnr_values if s is not None]
    if not present:
        return None
    if any(math.isnan(s) for s in present):
        return float("nan")
    if any(s == float("-inf") for s in present):
        return float("-inf")
    finite = [s for s in present if math.isfinite(s)]
    if not finite:
        return float("inf")
    min_s = min(finite)
    # Factor out the dominant noise term so exponents are <= 0 (no overflow/underflow).
    scaled_sum = sum(10.0 ** ((min_s - s) / 10.0) for s in finite)
    return min_s - 10.0 * math.log10(scaled_sum)


def _build_pre_guardrail_diagnostics(
    *,
    error_graph_count: int,
    configured_floor_db: float,
    budget_split_delta_db: float,
    scene_cfg: SimplificationConfig,
    step_cfg: SimplificationConfig,
    scene_rep: SimplificationReport,
    step_rep: SimplificationReport,
    pre_guardrail_rollout_fid: FidelityMetrics | None,
) -> BundleBudgetSplitDiagnostics:
    """Capture rung-0 budget-split pricing and pre-guardrail error/SQNR sums."""
    scene_err = sum(d.estimated_error for d in scene_rep.quantization_map.values())
    step_err = sum(d.estimated_error for d in step_rep.quantization_map.values())
    scene_sqnr = scene_rep.fidelity.sqnr_db if scene_rep.fidelity is not None else None
    step_sqnr = step_rep.fidelity.sqnr_db if step_rep.fidelity is not None else None
    return BundleBudgetSplitDiagnostics(
        error_graph_count=error_graph_count,
        configured_floor_db=configured_floor_db,
        budget_split_delta_db=budget_split_delta_db,
        scene_effective_floor_db=(
            scene_cfg.quantization.min_sqnr_db
            if scene_cfg.quantization.enabled
            else None
        ),
        step_effective_floor_db=(
            step_cfg.quantization.min_sqnr_db
            if step_cfg.quantization.enabled
            else None
        ),
        scene_estimated_error_sum=scene_err,
        step_estimated_error_sum=step_err,
        total_estimated_error_sum=scene_err + step_err,
        scene_fidelity_sqnr_db=scene_sqnr,
        step_fidelity_sqnr_db=step_sqnr,
        energy_additive_sqnr_db=_energy_additive_combined_sqnr_db(
            (scene_sqnr, step_sqnr)
        ),
        pre_guardrail_rollout_sqnr_db=(
            pre_guardrail_rollout_fid.sqnr_db
            if pre_guardrail_rollout_fid is not None
            else None
        ),
    )


def _bundle_rung_config(
    base: SimplificationConfig, delta_db: float | None
) -> SimplificationConfig:
    """Config copy for one guardrail rung of one graph (MKT-1378).

    ``delta_db == 0`` returns ``base`` itself (the historical object);
    ``None`` returns a copy with quantization disabled; any other delta
    returns a copy whose quantization floors are raised by exactly that
    many dB of energy (``min_sqnr_db + delta`` and
    ``max_relative_l2_error / 10 ** (delta / 20)``), read live from
    ``base``. The caller's config is never mutated.
    """
    if delta_db is None:
        if not base.quantization.enabled:
            return base
        copied = copy.deepcopy(base)
        copied.quantization.enabled = False
        return copied
    if delta_db == 0.0:
        return base
    copied = copy.deepcopy(base)
    copied.quantization.min_sqnr_db = base.quantization.min_sqnr_db + delta_db
    copied.quantization.max_relative_l2_error = (
        base.quantization.max_relative_l2_error * (10.0 ** (-delta_db / 20.0))
    )
    return copied


def _rung_label(delta_db: float | None) -> str:
    """Stable rung-target label for guardrail diagnostics (MKT-1378)."""
    if delta_db is None:
        return "FP32/no-quant"
    return f"+{delta_db:.1f}dB"


def _next_adaptive_rung_index(
    ladder: tuple[tuple[float | None, float | None], ...],
    current_idx: int,
    gap_db: float,
    *,
    adaptive: bool,
) -> int:
    """Return the next monotonic, bounded guardrail rung index (MKT-1394).

    Skips intermediate finite rungs whose combined per-graph dB boost
    ``scene_delta + step_delta`` is strictly below ``gap_db``, while never
    skipping a ``None`` (FP32/no-quant) rung or advancing past the terminal rung.
    """
    next_idx = current_idx + 1
    if not adaptive or gap_db <= 0.0:
        return next_idx
    last_idx = len(ladder) - 1
    while next_idx < last_idx:
        scene_delta, step_delta = ladder[next_idx]
        if scene_delta is None or step_delta is None:
            break
        if (scene_delta + step_delta) < gap_db:
            next_idx += 1
        else:
            break
    return next_idx


def hoist_loop_invariant_conditioning(
    step_model: nn.Module,
    example_step_inputs: Sequence[torch.Tensor],
    varying_inputs: Sequence[int | str] = (0, 1),
    num_steps: int = 10,
    config: SimplificationConfig | None = None,
    dynamic_shapes: Any | None = None,
    *,
    convention: RolloutConvention = "noise_at_zero",
) -> tuple[HoistedDiffusionRollout, LoopHoistReport]:
    """Partition a K-step Diffusion / Flow-Matching / VLA step model into `scene_encoder` (1x) + `denoise_step` (Kx).

    Both the internal fidelity reference rollout and
    :meth:`HoistedDiffusionRollout.rollout_euler` enforce the host integrator
    contract: each step's velocity is cast to the init-action dtype before
    accumulating, so mixed-dtype step models (FP16 trunk, FP32 head) roll out
    without a caller-side wrapper cast.

    Args:
        step_model: PyTorch module computing single-step velocity/noise `v_theta(noisy_action, timestep, *scene_obs)`.
        example_step_inputs: Tuple/list of example inputs matching `step_model.forward`.
        varying_inputs: Indices or parameter names of inputs that change across ODE steps (default `(0, 1)` for `action, t`).
        num_steps: Number of ODE denoising steps $K$ per control tick.
        config: SimplificationConfig applied to optimize both resulting subgraphs.
        dynamic_shapes: Optional `torch.export.Dim` specification forwarded to
            ingestion, every metadata pass, and both hoisted subgraphs, keeping
            declared axes symbolic in the emitted scene and step artifacts.
        convention: Rollout time convention, stored on the returned
            `HoistedDiffusionRollout` and used by its internal fidelity
            rollout. The default ``"noise_at_zero"`` integrates ``t: 0 -> 1``
            with ``dt = +1/K``. NOISE_AT_ONE policies, whose host integrator
            runs ``t: 1 -> 0`` with ``dt = -1/K``, MUST pass
            ``"noise_at_one"``: the wrong declaration silently produces
            wrong actions, and the internal fidelity check -- exact-vs-hoisted
            *under the declared convention* -- cannot detect a wrong
            declaration. The host integrator is the oracle for this choice.
    """
    from markat.simplifier import MarkatSimplifier

    validated_convention = _validate_rollout_convention(convention)
    cfg = config or SimplificationConfig()
    ex_tuple = tuple(example_step_inputs)
    gm = ingest_model(step_model, example_inputs=ex_tuple, frontend=cfg.frontend, dynamic_shapes=dynamic_shapes)
    propagate_metadata(gm, ex_tuple, dynamic_shapes=dynamic_shapes)

    cost_model = RooflineCostModel(cfg.hardware)
    raw_step_stats = cost_model.evaluate_graph(gm)
    unhoisted_rollout_flops = raw_step_stats.estimated_flops * num_steps

    placeholders = [n for n in gm.graph.nodes if n.op == "placeholder"]
    varying_indices_list: list[int] = []
    invariant_indices_list: list[int] = []
    varying_set: set[fx.Node] = set()

    varying_spec_set = set(varying_inputs)
    for idx, p in enumerate(placeholders):
        if idx in varying_spec_set or p.name in varying_spec_set or p.target in varying_spec_set:
            varying_indices_list.append(idx)
            varying_set.add(p)
        else:
            invariant_indices_list.append(idx)

    # First pass of taint propagation to identify cross-attention nodes
    for node in gm.graph.nodes:
        if node.op in ("call_function", "call_method", "call_module"):
            if any(inp in varying_set for inp in node.all_input_nodes):
                varying_set.add(node)

    # Decompose cross-attention MHA(q_varying, k_scene, v_scene) so scene K, V projections become invariant!
    _expand_cross_attention_for_hoisting(gm, varying_set)
    propagate_metadata(gm, ex_tuple, dynamic_shapes=dynamic_shapes)

    # Recompute exact taint set cleanly after cross-attention expansion
    varying_set = {placeholders[i] for i in varying_indices_list}
    for node in gm.graph.nodes:
        if node.op in ("call_function", "call_method", "call_module"):
            if any(inp in varying_set for inp in node.all_input_nodes):
                varying_set.add(node)

    # Cut-set: every non-varying value (excluding `get_attr` weights) directly consumed by a varying node or output!
    cut_nodes: list[fx.Node] = []
    cut_seen: set[fx.Node] = set()
    for node in gm.graph.nodes:
        if node in varying_set or node.op == "output":
            for inp in node.all_input_nodes:
                if inp not in varying_set and inp.op != "get_attr" and inp not in cut_seen:
                    cut_seen.add(inp)
                    cut_nodes.append(inp)

    # 1. Build `scene_encoder` FX graph
    scene_graph = fx.Graph()
    scene_map: dict[fx.Node, fx.Node] = {}
    for idx in invariant_indices_list:
        orig_p = placeholders[idx]
        scene_map[orig_p] = scene_graph.placeholder(orig_p.name)

    for node in gm.graph.nodes:
        if node.op in ("placeholder", "output") or node in varying_set:
            continue
        # Only include get_attr or invariant ops if they contribute to invariant graph
        if node.op == "get_attr":
            if any(u not in varying_set and u.op != "output" for u in node.users):
                scene_map[node] = scene_graph.node_copy(node, lambda n: scene_map[n])
        else:
            scene_map[node] = scene_graph.node_copy(node, lambda n: scene_map[n])

    deepcopy_counter: dict[str, int] = {"deepcopy_count": 0, "deepcopy_elements": 0}
    scene_graph.output(tuple(scene_map[c] for c in cut_nodes))
    raw_scene_gm = _clone_referenced_state_into_module(gm, scene_graph, deepcopy_counter)
    raw_scene_gm.graph.eliminate_dead_code()
    raw_scene_gm.recompile()

    # 2. Build `denoise_step` FX graph
    step_graph = fx.Graph()
    step_map: dict[fx.Node, fx.Node] = {}
    for idx in varying_indices_list:
        orig_p = placeholders[idx]
        step_map[orig_p] = step_graph.placeholder(orig_p.name)

    for c_idx, c_node in enumerate(cut_nodes):
        step_map[c_node] = step_graph.placeholder(f"cached_scene_{c_idx}")

    for node in gm.graph.nodes:
        if node.op == "placeholder" or node in cut_seen:
            continue
        if node.op == "get_attr":
            if any(u in varying_set or u.op == "output" for u in node.users):
                step_map[node] = step_graph.node_copy(node, lambda n: step_map[n])
        elif node in varying_set or node.op == "output":
            step_map[node] = step_graph.node_copy(node, lambda n: step_map[n])

    raw_step_gm = _clone_referenced_state_into_module(gm, step_graph, deepcopy_counter)
    raw_step_gm.graph.eliminate_dead_code()
    raw_step_gm.recompile()

    # 3. Compute example cache tensors and run full Markat simplification on BOTH graphs!
    inv_example = tuple(ex_tuple[i] for i in invariant_indices_list)
    var_example = tuple(ex_tuple[i] for i in varying_indices_list)

    with torch.no_grad():
        example_cache = raw_scene_gm(*inv_example)
        if not isinstance(example_cache, tuple):
            example_cache = (example_cache,)

    # The declaration keys must be exactly the argument names of the graph
    # handed to `torch.export`, so read them off the rebuilt subgraphs rather
    # than assuming the split preserved every original placeholder.
    scene_names = tuple(
        node.name for node in raw_scene_gm.graph.nodes if node.op == "placeholder"
    )
    step_names = tuple(
        node.name for node in raw_step_gm.graph.nodes if node.op == "placeholder"
    )
    # Cache inputs are invariant across steps but follow the declared extents of
    # the inputs they were computed from, so they inherit those symbols.
    cache_shapes = _inherited_cache_shapes(
        cut_nodes, _declared_dims_by_symbol(dynamic_shapes)
    )

    # MKT-1378: bundle planning is a closure over the raw split so a
    # guardrail rung can replan one graph at a time (the step always after
    # the scene, calibrated on the finalized scene outputs) without
    # duplicating the simplify/boundary sequence below. cow_clone gives
    # each rung an independent module tree over the same read-only storage,
    # exactly as simplify's own ingestion clones its input; the raw split
    # graphs are never mutated by a rung. A scene plan is cached by its
    # ladder key: rungs that only raise the step target reuse it, and the
    # boundary surgery runs on a fresh clone of it every rung.
    _scene_plan_cache: dict[str, Any] = {}
    _calibration_cache: dict[tuple[Any, ...], Any] = {}

    def _planned_scene(scene_key: float | None, scene_cfg: SimplificationConfig):
        if "key" not in _scene_plan_cache or _scene_plan_cache["key"] != scene_key:
            scene_simplifier = MarkatSimplifier(
                config=scene_cfg, calibration_cache=_calibration_cache
            )
            opt_scene_pre, scene_rep_pre = scene_simplifier.simplify(
                cow_clone(raw_scene_gm),
                example_inputs=inv_example,
                dynamic_shapes=_subgraph_dynamic_shapes(dynamic_shapes, scene_names),
            )
            with torch.no_grad():
                planned_cache = opt_scene_pre(*inv_example)
                if not isinstance(planned_cache, tuple):
                    planned_cache = (planned_cache,)
            _scene_plan_cache.update(
                key=scene_key,
                simplifier=scene_simplifier,
                gm=opt_scene_pre,
                report=scene_rep_pre,
                cache=tuple(planned_cache),
            )
        return _scene_plan_cache

    def _plan_rung(
        scene_key: float | None,
        scene_cfg: SimplificationConfig,
        step_cfg: SimplificationConfig,
    ):
        planned = _planned_scene(scene_key, scene_cfg)
        opt_scene_gm = cow_clone(planned["gm"])
        scene_rep = copy.copy(planned["report"])
        cache_tensors = planned["cache"]
        step_simplifier = (
            planned["simplifier"]
            if step_cfg is scene_cfg
            else MarkatSimplifier(
                config=step_cfg, calibration_cache=_calibration_cache
            )
        )
        opt_step_gm, step_rep = step_simplifier.simplify(
            cow_clone(raw_step_gm),
            example_inputs=(*var_example, *cache_tensors),
            dynamic_shapes=_subgraph_dynamic_shapes(
                dynamic_shapes, step_names, cache_shapes
            ),
        )

        # 4. Post-split boundary dedupe on the SIMPLIFIED subgraphs: identical
        # constants only become visible once scene simplification has folded
        # each cut's producer into materialized buffers, and the executed step
        # graph (not the raw split) is the authority for in-place mutation.
        # The exporter derives its cache list from these two graphs, so
        # rewriting them here keeps every downstream name/count consistent.
        # Structural-expression dedupe (MKT-1334) then runs on what survives:
        # its duplicate producers are already visible on these simplified
        # graphs (scene CSE may have merged them to one node, or left distinct
        # identical trees), while the boundary placeholders are still the
        # pre-simplify cut-set's -- the placement this slice needs.
        #
        # 5. Constant promotion (MKT-1328): each dedupe survivor that is
        # provably input-independent and unmutated in the step graph leaves the
        # boundary entirely and becomes a buffer (export initializer) on the
        # step module. Same simplified-graph authority and guards as dedupe;
        # the crossed cache the step still consumes shrinks accordingly.
        # Structural survivors are input-dependent by construction here, so
        # promotion still only ever fires on constants.
        boundary_before = len(cache_tensors)
        constant_kept_indices, constant_dedupe_event = _dedupe_identical_constant_cuts(
            opt_scene_gm,
            opt_step_gm,
            tuple(cache_tensors),
            varying_count=len(varying_indices_list),
        )
        constant_deduped_cache = tuple(cache_tensors[i] for i in constant_kept_indices)
        expression_kept_indices, expression_dedupe_event = (
            _dedupe_identical_expression_cuts(
                opt_scene_gm,
                opt_step_gm,
                constant_deduped_cache,
                varying_count=len(varying_indices_list),
            )
        )
        kept_cache_indices = tuple(
            constant_kept_indices[i] for i in expression_kept_indices
        )
        boundary_dedupe_event = _combine_boundary_dedupe_events(
            opt_scene_gm, constant_dedupe_event, expression_dedupe_event
        )
        deduped_cache = tuple(constant_deduped_cache[i] for i in expression_kept_indices)
        crossed_cache_indices, boundary_promotion_event, promoted_names = (
            _promote_constant_cuts_to_step_initializers(
                opt_scene_gm,
                opt_step_gm,
                deduped_cache,
                varying_count=len(varying_indices_list),
            )
        )
        if boundary_dedupe_event is not None or boundary_promotion_event is not None:
            from markat.egraph.pass_runner import _cleanup_unused_submodules_and_buffers

            _cleanup_unused_submodules_and_buffers(opt_scene_gm)
            _cleanup_unused_submodules_and_buffers(opt_step_gm)
            crossed_cache = tuple(deduped_cache[i] for i in crossed_cache_indices)
            scene_names_after = tuple(
                node.name for node in opt_scene_gm.graph.nodes if node.op == "placeholder"
            )
            propagate_metadata(
                opt_scene_gm,
                inv_example,
                dynamic_shapes=_subgraph_dynamic_shapes(dynamic_shapes, scene_names_after),
            )
            step_names_after = tuple(
                node.name for node in opt_step_gm.graph.nodes if node.op == "placeholder"
            )
            inherited_all = _inherited_cache_shapes(
                cut_nodes, _declared_dims_by_symbol(dynamic_shapes)
            )
            inherited_after: dict[str, Any] = {}
            for position, deduped_idx in enumerate(crossed_cache_indices):
                original_idx = kept_cache_indices[deduped_idx]
                axes = inherited_all.get(f"cached_scene_{original_idx}")
                if axes:
                    inherited_after[
                        step_names_after[len(varying_indices_list) + position]
                    ] = axes
            propagate_metadata(
                opt_step_gm,
                (*var_example, *crossed_cache),
                dynamic_shapes=_subgraph_dynamic_shapes(
                    dynamic_shapes, step_names_after, inherited_after
                ),
            )
            scene_rep.after = cost_model.evaluate_graph(opt_scene_gm)
            step_rep.after = cost_model.evaluate_graph(opt_step_gm)


        return (
            opt_scene_gm,
            opt_step_gm,
            scene_rep,
            step_rep,
            boundary_before,
            crossed_cache_indices,
            boundary_dedupe_event,
            boundary_promotion_event,
            promoted_names,
        )

    # Verify full K-step Euler rollout numerical parity against original `step_model`!
    # The reference loop follows the DECLARED convention, so this fidelity is
    # exact-vs-hoisted under that declaration: it proves the split preserves
    # the declared rollout, and cannot detect a wrong declaration (the host
    # integrator is the oracle for the convention choice).
    _reference_cache: dict[str, Any] = {}

    def _eager_reference_rollout() -> tuple[torch.Tensor, int]:
        """Ground-truth K-step Euler rollout on the joint model, computed once."""
        if "x_ref" not in _reference_cache:
            orig_eval = copy.deepcopy(step_model).eval()
            _note_deepcopy(deepcopy_counter, orig_eval)
            init_act = ex_tuple[varying_indices_list[0]]
            with torch.no_grad():
                # Ground-truth K-step Euler integration under the declared convention
                t_start, _t_end, dt = _rollout_time_grid(num_steps, validated_convention)
                x_ref = init_act.clone()
                init_dtype = x_ref.dtype
                bsz = x_ref.shape[0]
                ref_forwards = 0
                for k in range(num_steps):
                    ref_forwards += 1
                    t_k = torch.full(
                        (bsz,), t_start + float(k) * dt, dtype=x_ref.dtype, device=x_ref.device
                    )
                    # Reassemble full argument list in original placeholder order
                    full_args: list[Any] = [None] * len(ex_tuple)
                    full_args[varying_indices_list[0]] = x_ref
                    full_args[varying_indices_list[1]] = t_k
                    for i_pos, orig_i in enumerate(invariant_indices_list):
                        full_args[orig_i] = inv_example[i_pos]
                    v_ref = orig_eval(*full_args)
                    # Same host-contract cast as `rollout_euler` (velocity to the
                    # init-action dtype each step) so fidelity compares the hoisted
                    # and joint models under identical Euler semantics.
                    x_ref = x_ref + dt * v_ref.to(dtype=init_dtype)

            _reference_cache.update(x_ref=x_ref, ref_forwards=ref_forwards)
        return _reference_cache["x_ref"], _reference_cache["ref_forwards"]

    def _evaluate_matched_rollout(
        candidate: HoistedDiffusionRollout,
    ) -> FidelityMetrics:
        """Matched-pair rollout fidelity: candidate bundle vs the eager joint reference."""
        x_ref, _ref_forwards = _eager_reference_rollout()
        init_act = ex_tuple[varying_indices_list[0]]
        with torch.no_grad():
            x_opt = candidate.rollout_euler(
                init_act.clone(),
                *inv_example,
                num_steps=num_steps,
                convention=validated_convention,
            )
        return FidelityMetrics.compute(x_ref, x_opt)

    # MKT-1378 bundle-level rollout guardrail. The per-graph planner
    # acceptance already ran inside each rung's simplify; what it cannot
    # see is the matched composition (step scales calibrated on the
    # post-quant scene cache, rollout ill-conditioned to perturbation
    # direction), so acceptance of the bundle belongs here, where the
    # rollout machinery lives. The floor is the caller's configured
    # ``min_sqnr_db`` read live; no number is invented. The guardrail is
    # inert unless quantization is enabled, numerics verification is on,
    # the varying signature is the Euler (action, t) pair the fidelity
    # rollout understands, and at least two bundle graphs may carry
    # quantization error -- otherwise planning below is the historical
    # single pass, byte-for-byte.
    guardrail_floor_db = cfg.quantization.min_sqnr_db
    bundle_error_graphs = (
        _derive_bundle_error_graph_count(raw_scene_gm, raw_step_gm, cfg.quantization)
        if cfg.quantization.enabled
        else 0
    )
    guardrail_applicable = bool(
        cfg.quantization.enabled
        and cfg.verify_numerics
        and len(varying_indices_list) == 2
        and bundle_error_graphs >= 2
    )
    ladder = (
        _BUNDLE_ROLLOUT_GUARDRAIL_LADDER if guardrail_applicable else ((0.0, 0.0),)
    )

    rung_base_cfg = (
        _bundle_budget_split_config(cfg, bundle_error_graphs)
        if cfg.quantization.enabled
        and cfg.quantization.energy_additive_budget_split
        and bundle_error_graphs >= 1
        else cfg
    )
    budget_split_delta_db = (
        _energy_additive_floor_delta_db(bundle_error_graphs)
        if rung_base_cfg is not cfg
        else 0.0
    )
    budget_split_diag: BundleBudgetSplitDiagnostics | None = None

    rollout_fid: FidelityMetrics | None = None
    fidelity_rollout_forwards = 0
    guardrail_events: list[RewriteEvent] = []
    rollout_mod: HoistedDiffusionRollout | None = None
    opt_scene_gm = opt_step_gm = None
    scene_rep = step_rep = None
    boundary_before = 0
    crossed_cache_indices: tuple[int, ...] = ()
    boundary_dedupe_event = boundary_promotion_event = None
    promoted_names: tuple[str, ...] = ()

    rung_idx = 0
    while rung_idx < len(ladder):
        scene_delta, step_delta = ladder[rung_idx]
        scene_cfg = _bundle_rung_config(rung_base_cfg, scene_delta)
        step_cfg = _bundle_rung_config(rung_base_cfg, step_delta)
        effective_scene_delta = (
            None if scene_delta is None else scene_delta + budget_split_delta_db
        )
        effective_step_delta = (
            None if step_delta is None else step_delta + budget_split_delta_db
        )
        (
            opt_scene_gm,
            opt_step_gm,
            scene_rep,
            step_rep,
            boundary_before,
            crossed_cache_indices,
            boundary_dedupe_event,
            boundary_promotion_event,
            promoted_names,
        ) = _plan_rung(scene_delta, scene_cfg, step_cfg)
        rollout_mod = HoistedDiffusionRollout(
            scene_encoder=opt_scene_gm,
            denoise_step=opt_step_gm,
            varying_indices=tuple(varying_indices_list),
            invariant_indices=tuple(invariant_indices_list),
            num_steps=num_steps,
            convention=validated_convention,
            promoted_constant_tensors=promoted_names,
        ).eval()
        if cfg.verify_numerics and len(varying_indices_list) == 2:
            rollout_fid = _evaluate_matched_rollout(rollout_mod)
            if rung_idx == 0:
                fidelity_rollout_forwards += _reference_cache["ref_forwards"]
            # Each evaluated rung executes one scene encode plus one
            # denoise-step forward per step.
            fidelity_rollout_forwards += 1 + num_steps
        if rung_idx == 0 and cfg.quantization.enabled:
            budget_split_diag = _build_pre_guardrail_diagnostics(
                error_graph_count=bundle_error_graphs,
                configured_floor_db=guardrail_floor_db,
                budget_split_delta_db=budget_split_delta_db,
                scene_cfg=scene_cfg,
                step_cfg=step_cfg,
                scene_rep=scene_rep,
                step_rep=step_rep,
                pre_guardrail_rollout_fid=rollout_fid,
            )
        if cfg.verify_numerics and len(varying_indices_list) == 2:
            if guardrail_applicable:
                assert rollout_fid is not None
                passed = rollout_fid.sqnr_db >= guardrail_floor_db
                guardrail_events.append(
                    RewriteEvent(
                        phase="bundle_rollout_guardrail",
                        rule_name="matched_rollout_rung_evaluation",
                        description=(
                            f"Matched rollout rung {rung_idx} "
                            f"(scene {_rung_label(effective_scene_delta)}, "
                            f"step {_rung_label(effective_step_delta)}): "
                            f"SQNR={rollout_fid.sqnr_db:.2f} dB, "
                            f"rel-L2={rollout_fid.relative_l2_error:.4f} "
                            f"vs floor {guardrail_floor_db:.2f} dB -> "
                            f"{'pass' if passed else 'miss'}"
                        ),
                        rewrite_id=next_rewrite_key(
                            opt_scene_gm,
                            "bundle_rollout_guardrail",
                            "matched_rollout_rung_evaluation",
                        ),
                        target_nodes=("scene_encoder", "denoise_step"),
                    )
                )
                if passed:
                    break
                rung_idx = _next_adaptive_rung_index(
                    ladder,
                    rung_idx,
                    guardrail_floor_db - rollout_fid.sqnr_db,
                    adaptive=cfg.quantization.adaptive_guardrail_ladder,
                )
                continue
        rung_idx += 1

    assert rollout_mod is not None and scene_rep is not None and step_rep is not None

    hoisted_rollout_flops = (
        scene_rep.after.estimated_flops + num_steps * step_rep.after.estimated_flops
    )
    hoist_report = LoopHoistReport(
        num_steps=num_steps,
        hoisted_call_ops=scene_rep.after.num_call_ops,
        step_call_ops=step_rep.after.num_call_ops,
        unhoisted_rollout_flops=unhoisted_rollout_flops,
        hoisted_rollout_flops=hoisted_rollout_flops,
        scene_encoder_report=scene_rep,
        denoise_step_report=step_rep,
        rollout_fidelity=rollout_fid,
        boundary_cache_tensors_before=boundary_before,
        boundary_cache_tensors_after=len(crossed_cache_indices),
        boundary_dedupe=boundary_dedupe_event,
        boundary_promotion=boundary_promotion_event,
        boundary_promoted_count=len(promoted_names),
        deepcopy_count=deepcopy_counter["deepcopy_count"],
        deepcopy_elements=deepcopy_counter["deepcopy_elements"],
        fidelity_rollout_forwards=fidelity_rollout_forwards,
        bundle_rollout_guardrail_events=tuple(guardrail_events),
        bundle_budget_split=budget_split_diag,
    )
    return rollout_mod, hoist_report
