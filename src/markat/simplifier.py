# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Main orchestration pipeline for Markat algebraic, structural, and quantization simplification."""

from __future__ import annotations

import copy
import time
from typing import Any, Sequence
import warnings

import torch
import torch.fx as fx
import torch.nn as nn

from markat.calibration.profiler import CalibrationProfiler, _output_reference_tensor
from markat.config import _LEGACY_MODE_DEPRECATION_MSG, SimplificationConfig
from markat.cost_model import RooflineCostModel
from markat.diagnostics.provenance import (
    ALLOCATOR_META,
    APPLIED_ITEMS_META,
    RewriteKeyAllocator,
    record_quantization_decisions,
    record_rewrites_from_events,
    seed_lineage,
)
from markat.egraph.pass_runner import (
    _cleanup_unused_submodules_and_buffers,
    resynthesize_modules,
)
from markat.frontend.ingest import ingest_model
from markat.frontend.metadata import propagate_metadata, propagate_region_metadata
from markat.ir import canonicalize_graph
from markat.ir.canonicalize import canonicalize_has_candidates
from markat.ir.op_index import OpTypeIndex
from markat.ir.regions import (
    collect_lifted_region_constants,
    prune_unused_region_operands,
    transform_regions,
    unroll_scan_regions,
)
from markat.passes.block_templates import (
    HierarchicalStats,
    run_hierarchical_egraph_simplification,
)
from markat.passes.folding import (
    fold_affine_norms,
    fold_constants,
    fold_constants_has_candidates,
)
from markat.passes.fusion import (
    eliminate_identities_and_cse,
    fuse_horizontal_convs,
    fuse_horizontal_linears,
    lower_4d_linear_to_conv1x1,
    vectorize_sinusoidal_pe,
)
from markat.passes.identities import eliminate_aten_scalar_identities
from markat.quantization.planner import PlannerCostStats, run_mixed_precision_quantization
from markat.quantization.ops import chunked_quantized_forwards
from markat.report import FidelityMetrics, RewriteEvent, SimplificationReport
from markat.robotics.multistream import (
    multistream_has_candidates,
    vectorize_isomorphic_streams,
)
from markat.structure.specializer import (
    _recognize_idioms_with_shared_finders,
    _specialize_attention_candidates,
    _try_rewrite_rope_slice_writes,
    _try_specialize_structured_weights,
    attention_specialization_has_candidates,
    idiom_recognition_has_candidates,
)


def _phase_timer_start(report: SimplificationReport, phase: str, enabled: bool) -> float | None:
    """Start optional wall-time attribution for ``phase`` (MKT-1341).

    Returns ``None`` when wall time is not enabled, in which case the phase
    record's ``wall_seconds`` stays ``None`` and reports remain fully
    deterministic.
    """
    if not enabled:
        return None
    report.phase_record(phase)
    return time.perf_counter()


def _phase_timer_stop(report: SimplificationReport, phase: str, started: float | None) -> None:
    """Accumulate elapsed wall time into ``phase``'s record (no-op when disabled)."""
    if started is None:
        return
    record = report.phase_record(phase)
    record.wall_seconds = (record.wall_seconds or 0.0) + (time.perf_counter() - started)


def _normalize_input_tuple(inp: Any) -> tuple[Any, ...] | None:
    if inp is None:
        return None
    if isinstance(inp, torch.Tensor):
        return (inp,)
    if isinstance(inp, tuple):
        return inp
    if isinstance(inp, list):
        return tuple(inp)
    return (inp,)


def _normalize_calibration_batches(
    calibration_data: Sequence[Any] | None,
    example_inputs: tuple[Any, ...] | None,
) -> list[tuple[Any, ...]]:
    batches: list[tuple[Any, ...]] = []
    if calibration_data is not None:
        for item in calibration_data:
            norm = _normalize_input_tuple(item)
            if norm is not None:
                batches.append(norm)
    elif example_inputs is not None:
        batches.append(example_inputs)
    return batches


def _record_resynthesis_skipped(gm: fx.GraphModule, report: SimplificationReport) -> None:
    """Record addmm nodes left unmaterialized when every resynthesis consumer is off.

    Resynthesis is gated on a consumer (horizontal fusion, structural
    specialization, or quantization) needing ``nn.Linear`` leaves. With
    all three disabled the gate used to skip silently -- a report with
    zero resynthesis events and zero declines on a graph full of addmm
    nodes (MKT-1337 census). The graph stays unchanged; the event makes
    the skip attributable instead of indistinguishable from a decline-free
    conversion.
    """
    addmm_nodes = [
        node
        for node in gm.graph.nodes
        if (
            node.op == "call_function"
            and node.target in (torch.addmm, torch.ops.aten.addmm.default)
        )
        or (node.op == "call_method" and node.target == "addmm")
    ]
    if not addmm_nodes:
        return
    event = RewriteEvent(
        phase="linear_resynthesis",
        rule_name="linear_resynthesis_skipped",
        description=(
            f"Skipped linear resynthesis of {len(addmm_nodes)} addmm node(s): "
            "horizontal fusion, structural specialization, and quantization "
            "are all disabled, so no consumer needs materialized nn.Linear "
            "modules; graph unchanged"
        ),
        target_nodes=tuple(node.name for node in addmm_nodes),
    )
    report.rewrites.append(event)
    record_rewrites_from_events(gm, [event])
    report.note_phase_scan("linear_resynthesis", len(gm.graph.nodes))
    report.note_phase_events("linear_resynthesis", [event])


class MarkatSimplifier:
    """Multi-phase PyTorch graph simplifier combining e-graphs, structure exploitation, and quantization."""

    def __init__(
        self,
        config: SimplificationConfig | None = None,
        *,
        calibration_cache: dict[tuple[Any, ...], Any] | None = None,
        timing_cache: Any | None = None,
        cost_surrogate: Any | None = None,
        fingerprint: Any | None = None,
    ) -> None:
        self.config = config or SimplificationConfig()
        self.cost_model = RooflineCostModel(self.config.hardware)
        # MKT-302: Hessians are accumulated only when GPTQ will consume them.
        self.profiler = CalibrationProfiler(
            collect_hessian=self.config.quantization.enable_gptq,
            sensitivity_estimator=self.config.quantization.sensitivity_estimator,
        )
        self._calibration_cache = calibration_cache
        self.timing_cache = (
            timing_cache if timing_cache is not None else self.config.timing_cache
        )
        self.cost_surrogate = (
            cost_surrogate if cost_surrogate is not None else self.config.cost_surrogate
        )
        self.fingerprint = (
            fingerprint if fingerprint is not None else self.config.fingerprint
        )

    def _calibration_cache_key(
        self,
        gm: fx.GraphModule,
        cal_batches: list[tuple[Any, ...]],
    ) -> tuple[Any, ...]:
        """Build a deterministic cache key for ``(gm, cal_batches, profiler)``."""
        param_sig: list[tuple[Any, ...]] = []
        for name, param in gm.named_parameters():
            det = param.detach()
            if det.numel() == 0:
                sample: Any = 0.0
            elif det.numel() <= 4096:
                sample = float(det.sum().item())
            else:
                flat = det.reshape(-1)
                sample = (float(flat[0].item()), float(flat[-1].item()))
            param_sig.append((name, tuple(det.shape), str(det.dtype), str(det.device), sample))
        buf_sig = tuple(
            (name, tuple(buf.shape), str(buf.dtype), str(buf.device))
            for name, buf in gm.named_buffers()
        )
        batch_sig_list: list[tuple[Any, ...]] = []
        for batch in cal_batches:
            for t in batch:
                if isinstance(t, torch.Tensor):
                    det_t = t.detach()
                    t_sum = float(det_t.float().sum().item()) if det_t.numel() > 0 else 0.0
                    batch_sig_list.append(
                        (tuple(det_t.shape), str(det_t.dtype), str(det_t.device), t_sum)
                    )
        batch_sig = tuple(batch_sig_list)
        oc_weights = self.config.quantization.output_channel_weights
        profiler_sig = (
            self.profiler.collect_hessian,
            self.profiler.sensitivity_estimator,
            tuple(oc_weights) if oc_weights is not None else None,
            self.profiler.num_bins,
            self.profiler.max_tokens_per_layer,
            self.profiler.max_conv_samples,
        )
        return (str(gm.graph), tuple(param_sig), buf_sig, batch_sig, profiler_sig)

    def _simplify_region(
        self,
        sub_gm: fx.GraphModule,
        skip_rewrites: set[str] | None = None,
        allocator: RewriteKeyAllocator | None = None,
        seed_env: dict[fx.Node, Any] | None = None,
    ) -> list[RewriteEvent]:
        """Run the safe algebraic subset on a nested ``cond``/``scan``/``loop`` program.

        Regions receive symbolic metadata only: the outer example inputs belong
        to the outer graph and cannot be passed to a branch whose arguments are
        a different invariant signature. Exact ``tensor_meta``/``val`` recorded
        by ``torch.export`` is preserved, so layout and negative-dimension
        canonicalization uses the branch's real rank. E-graph saturation,
        quantization, multi-stream batching, and horizontal fusion stay at the
        top level in this slice; only local, argument-preserving rewrites run
        here.
        """
        events: list[RewriteEvent] = []
        sub_gm.meta[ALLOCATOR_META] = allocator if allocator is not None else RewriteKeyAllocator()
        seed_lineage(sub_gm, allocator=sub_gm.meta[ALLOCATOR_META])
        propagate_region_metadata(sub_gm)
        events.extend(canonicalize_graph(sub_gm, skip_rewrites=skip_rewrites))
        events.extend(
            eliminate_identities_and_cse(
                sub_gm,
                enable_cse=self.config.algebraic.enable_cse,
                skip_rewrites=skip_rewrites,
                _warn=False,
            )
        )
        events.extend(
            eliminate_aten_scalar_identities(sub_gm, skip_rewrites=skip_rewrites, _warn=False)
        )
        if self.config.algebraic.enable_constant_folding:
            # MKT-1358: regions have no shared index lifecycle (the caller
            # counts one scan for the whole region transform), so the gate
            # snapshot is built locally here; the predicate's proof (see
            # passes.folding) makes skipping the folder a no-op.
            seed_nodes = set(seed_env) if seed_env else None
            if fold_constants_has_candidates(OpTypeIndex.from_graph(sub_gm), seed_nodes=seed_nodes):
                events.extend(
                    fold_constants(sub_gm, skip_rewrites=skip_rewrites, seed_env=seed_env)
                )
        if self.config.algebraic.enable_affine_folding:
            events.extend(fold_affine_norms(sub_gm, skip_rewrites=skip_rewrites, _warn=False))
        record_rewrites_from_events(sub_gm, events)
        if events:
            sub_gm.recompile()
        return events

    def simplify(
        self,
        model: nn.Module | fx.GraphModule | torch.export.ExportedProgram | torch.jit.ScriptModule,
        example_inputs: Any = None,
        calibration_data: Sequence[Any] | None = None,
        dynamic_shapes: Any | None = None,
        bisect_selection: Any | None = None,
    ) -> tuple[fx.GraphModule, SimplificationReport]:
        """Simplify `model` and return `(optimized_fx_module, SimplificationReport)`.

        `dynamic_shapes` is forwarded to `torch.export.export` when the export
        frontend (or its trace fallback) is used. It is re-applied by
        `export_onnx` so the serialized graph keeps named symbolic axes.

        `bisect_selection` is used only by :func:`markat.bisect_regression`: it
        disables the listed graph-rewrite keys and forces the listed layers
        back to FP32 while replaying the pipeline. ``None`` runs every pass.
        """
        norm_example = _normalize_input_tuple(example_inputs)
        cal_batches = _normalize_calibration_batches(calibration_data, norm_example)
        if norm_example is None and cal_batches:
            norm_example = cal_batches[0]

        report = SimplificationReport()

        def _scan(phase: str, target: fx.GraphModule) -> None:
            report.note_phase_scan(phase, len(target.graph.nodes))

        def _record(phase: str, events: list[RewriteEvent]) -> None:
            if events:
                report.rewrites.extend(events)
                record_rewrites_from_events(gm, events)
            report.note_phase_events(phase, events)

        # MKT-1354 op-type index gating for the entry scans.  The snapshot is
        # built lazily at the first gate that needs it and is reused only
        # while no pass has run since the build: every pass invocation below
        # invalidates it (a pass that ran may have inserted/erased/re-targeted
        # nodes even when it emitted no events -- e.g. the multistream slice
        # hoist), so the next gate rebuilds from the live graph and counts the
        # rebuild under that phase.  A gated (skipped) pass does not mutate
        # the graph and leaves the snapshot valid for the next gate; the
        # always-run frontend work between gates (ingest, metadata
        # propagation, cost evaluation, baseline forwards) touches no node
        # op/target structure.  When in doubt the gates scan.
        op_index: OpTypeIndex | None = None
        op_index_valid = False

        def _index_for(phase: str) -> OpTypeIndex:
            nonlocal op_index, op_index_valid
            if op_index is None or not op_index_valid:
                op_index = OpTypeIndex.from_graph(gm)
                op_index_valid = True
                report.add_phase_counters(
                    phase,
                    {
                        "op_index_builds": 1,
                        "op_index_nodes_scanned": op_index.total_nodes,
                    },
                )
            return op_index

        def _invalidate_op_index() -> None:
            nonlocal op_index_valid
            op_index_valid = False

        def _note_scan_skipped(phase: str) -> None:
            report.add_phase_counters(phase, {"scans_skipped_no_candidates": 1})

        skip_rewrites = set(
            getattr(bisect_selection, "skip_rewrites", None) or ()
        )
        force_fp32_layers = set(
            getattr(bisect_selection, "force_fp32_layers", None) or ()
        )
        allocator = RewriteKeyAllocator()

        unified_mode = bool(
            self.config.unified_egraph_mode
            and self.config.algebraic.unified_egraph_mode
            and self.config.algebraic.enabled
            and self.config.algebraic.enable_egraph
        )
        if not unified_mode and (
            (self.config.algebraic.enabled and self.config.algebraic.enable_egraph)
            or not self.config.algebraic.unified_egraph_mode
        ):
            warnings.warn(
                _LEGACY_MODE_DEPRECATION_MSG,
                DeprecationWarning,
                stacklevel=2,
            )

        # 1. Frontend ingestion & baseline telemetry
        frontend_timer = _phase_timer_start(
            report, "frontend", self.config.record_phase_wall_time
        )
        gm = ingest_model(
            model,
            example_inputs=norm_example,
            frontend=self.config.frontend,
            dynamic_shapes=dynamic_shapes,
        )
        seed_lineage(gm, allocator=allocator)
        propagate_metadata(gm, norm_example, dynamic_shapes=dynamic_shapes)
        metadata_dirty = False
        # Only the canonicalize sub-scan is gated (MKT-1354): ingest,
        # metadata propagation, cost evaluation and the baseline reference
        # forwards below always run. In unified e-graph mode, skip destructive
        # external canonicalization before saturation.
        if not unified_mode and canonicalize_has_candidates(_index_for("frontend")):
            _scan("frontend", gm)
            canonical_events = canonicalize_graph(gm, skip_rewrites=skip_rewrites)
            _invalidate_op_index()
        else:
            canonical_events = []
            _note_scan_skipped("frontend")
        _record("frontend", canonical_events)
        if canonical_events:
            propagate_metadata(gm, norm_example, dynamic_shapes=dynamic_shapes)
        report.before = self.cost_model.evaluate_graph(gm)

        # Capture ground-truth FP32 reference outputs before any transformation
        baseline_outputs: list[torch.Tensor] = []
        if cal_batches and (self.config.verify_numerics or self.config.quantization.enabled):
            with torch.no_grad():
                for batch in cal_batches:
                    raw = gm(*batch)
                    report.add_phase_counters("frontend", {"baseline_forwards": 1})
                    # MKT-1370: baseline covers every tensor output, matching
                    # the profiler reference the quantization guardrail reads.
                    t = _output_reference_tensor(raw)
                    if t is not None:
                        baseline_outputs.append(t.detach().clone())
        _phase_timer_stop(report, "frontend", frontend_timer)

        # 2. Phase 0: Multi-Camera / Multi-Stream Batch Vectorization (zippers N sensor stems into 1 batched stream!)
        if (
            not unified_mode
            and self.config.robotics.enabled
            and self.config.robotics.enable_multistream_batching
        ):
            ms_timer = _phase_timer_start(
                report, "multistream", self.config.record_phase_wall_time
            )
            if multistream_has_candidates(_index_for("multistream")):
                _scan("multistream", gm)
                ms_events = vectorize_isomorphic_streams(gm, skip_rewrites=skip_rewrites)
                _invalidate_op_index()
            else:
                ms_events = []
                _note_scan_skipped("multistream")
            _record("multistream", ms_events)
            if ms_events:
                propagate_metadata(gm, norm_example, dynamic_shapes=dynamic_shapes)
            _phase_timer_stop(report, "multistream", ms_timer)

        # 3. Pre-pass runtime mask observation (catches dynamically constructed block-sparse masks)
        observed_masks: dict[str, torch.Tensor] = {}
        if (
            not unified_mode
            and self.config.structural.enabled
            and self.config.structural.specialize_attention
            and cal_batches
        ):
            observed_masks = self.profiler.collect_masks(gm, cal_batches)

        # 3. Phase 1A: Attention structural specialization (MHA & SDPA -> BlockSparse / Causal / FastSDPA)
        if (
            not unified_mode
            and self.config.structural.enabled
            and self.config.structural.specialize_attention
        ):
            structural_timer = _phase_timer_start(
                report, "structural_attention", self.config.record_phase_wall_time
            )
            phase_events: list[RewriteEvent] = []
            # MKT-1358: fold_constants is gated on candidate presence in
            # the dependency closure, not op-type presence (which cannot
            # prove absence -- pure placeholder-fed ops are ubiquitous).
            # The predicate (passes.folding) proves: no non-impure call
            # whose input nodes are all earlier get_attr seeds or empty
            # means no node can enter the folder's environment, so the
            # folder would evaluate nothing and return [].  A skipped fold
            # mutates nothing and leaves the snapshot valid for the
            # attention/idiom gates below; a fold that runs invalidates it.
            if fold_constants_has_candidates(_index_for("structural_attention")):
                _scan("structural_attention", gm)
                phase_events.extend(
                    fold_constants(
                        gm,
                        skip_rewrites=skip_rewrites,
                        protected_module_patterns=tuple(
                            self.config.quantization.protected_module_patterns
                        ),
                    )
                )
                _invalidate_op_index()
            else:
                _note_scan_skipped("structural_attention")
            # MKT-1346 profiling slice 2a: the three attention specializers
            # (MHA, functional SDPA, decomposed baddbmm) now share one
            # candidate snapshot instead of three sequential whole-graph
            # scans; they still apply in the original order, re-reading live
            # graph state per candidate.  MKT-1354: that shared scan is
            # skipped when the index proves all three candidate buckets empty.
            if attention_specialization_has_candidates(
                _index_for("structural_attention")
            ):
                _scan("structural_attention", gm)
                phase_events.extend(
                    _specialize_attention_candidates(
                        gm,
                        self.config.structural,
                        observed_masks,
                        report.structural_discoveries,
                        skip_rewrites=skip_rewrites,
                    )
                )
                _invalidate_op_index()
            else:
                _note_scan_skipped("structural_attention")
            # MKT-1346: the idiom recognizers (MKT-1336 eager SDPA, MKT-1325
            # RMSNorm, MKT-1329 RoPE slice-writes, MKT-1340 RoPE chunk-cat)
            # and the MKT-1320 diagnostics now share one finder sweep
            # instead of eight sequential scans (five recognizer/diagnostic
            # snapshots plus the chunk recognizer's uncounted one). Order is
            # unchanged: recognizers before diagnostics, declines recorded
            # before diagnostics, rewritten idioms silent.  MKT-1354: the
            # sweep is skipped when no finder trigger op is present.
            if idiom_recognition_has_candidates(_index_for("structural_attention")):
                _scan("structural_attention", gm)
                outcome = _recognize_idioms_with_shared_finders(
                    gm, report.structural_discoveries
                )
                phase_events.extend(
                    [
                        *outcome.eager_events,
                        *outcome.eager_declines,
                        *outcome.rms_events,
                        *outcome.rms_declines,
                        *outcome.rope_events,
                        *outcome.rope_declines,
                        *outcome.chunk_events,
                        *outcome.chunk_declines,
                        *outcome.diagnostic_events,
                    ]
                )
                _invalidate_op_index()
            else:
                _note_scan_skipped("structural_attention")
            _record("structural_attention", phase_events)
            gm.graph.eliminate_dead_code()
            _cleanup_unused_submodules_and_buffers(gm)
            gm.recompile()
            if phase_events:
                propagate_metadata(gm, norm_example, dynamic_shapes=dynamic_shapes)
                metadata_dirty = False
            _phase_timer_stop(report, "structural_attention", structural_timer)

        # 4. Phase 2: Algebraic & Symbolic Simplification (Folding + E-Graph + Sibling Fusion + CSE)
        algebraic_timer = _phase_timer_start(
            report, "algebraic", self.config.record_phase_wall_time
        )
        def _simplify_nested_regions() -> list[list[RewriteEvent]]:
            # Nested higher-order programs are simplified before the top-level
            # algebraic passes. The region transform never rewrites the outer
            # op's operands, so captured tensors remain explicit arguments.
            lifted_envs = collect_lifted_region_constants(gm)

            def _region_transform(sub_gm: fx.GraphModule) -> list[RewriteEvent]:
                _scan("algebraic", sub_gm)
                return self._simplify_region(
                    sub_gm,
                    skip_rewrites=skip_rewrites,
                    allocator=allocator,
                    seed_env=lifted_envs.get(id(sub_gm)),
                )

            _scan("algebraic", gm)
            return [
                transform_regions(gm, _region_transform, recursive=True),
                prune_unused_region_operands(gm, skip_rewrites=skip_rewrites),
            ]

        if unified_mode and self.config.algebraic.enabled:
            template_stats = HierarchicalStats()
            unified_events: list[RewriteEvent] = []
            for region_events in _simplify_nested_regions():
                _record("algebraic", region_events)
            _scan("algebraic", gm)
            id_events = eliminate_identities_and_cse(
                gm,
                enable_cse=self.config.algebraic.enable_cse,
                skip_rewrites=skip_rewrites,
                _warn=False,
            )
            _scan("algebraic", gm)
            scalar_events = eliminate_aten_scalar_identities(
                gm, skip_rewrites=skip_rewrites, _warn=False
            )
            _record("algebraic", [*id_events, *scalar_events])
            if id_events or scalar_events:
                _invalidate_op_index()
                metadata_dirty = True
            if self.config.structural.enabled and idiom_recognition_has_candidates(
                _index_for("algebraic")
            ):
                _scan("algebraic", gm)
                rope_events, rope_declines = _try_rewrite_rope_slice_writes(
                    gm, report.structural_discoveries
                )
                _record("algebraic", [*rope_events, *rope_declines])
                if rope_events:
                    _invalidate_op_index()
                    metadata_dirty = True
            if metadata_dirty:
                propagate_metadata(gm, norm_example, dynamic_shapes=dynamic_shapes)
                metadata_dirty = False
            if self.config.algebraic.enable_egraph:
                _scan("algebraic", gm)
                unified_events = run_hierarchical_egraph_simplification(
                    gm,
                    config=self.config.algebraic,
                    hardware=self.config.hardware,
                    example_inputs=norm_example,
                    dynamic_shapes=dynamic_shapes,
                    skip_rewrites=skip_rewrites,
                    verification_batches=cal_batches if self.config.verify_numerics else None,
                    protected_module_patterns=tuple(
                        self.config.quantization.protected_module_patterns
                    ),
                    stats=template_stats,
                    target_backend=self.config.target_backend,
                    skip_entry_metadata=not metadata_dirty,
                    cost_surrogate=self.cost_surrogate,
                )
                _record("algebraic", unified_events)
                if unified_events and template_stats.instantiated_instances > 0:
                    metadata_dirty = True
            resynthesized_unified = 0
            if self.config.structural.enabled or self.config.quantization.enabled:
                resynth_declines: list[RewriteEvent] = []
                _scan("linear_resynthesis", gm)
                resynthesized_unified = resynthesize_modules(
                    gm, declines=resynth_declines, include_conv2d=True
                )
                if resynthesized_unified > 0:
                    _cleanup_unused_submodules_and_buffers(gm)
                    metadata_dirty = True
                if resynth_declines:
                    _record("linear_resynthesis", resynth_declines)
            else:
                _record_resynthesis_skipped(gm, report)
            if self.config.algebraic.enable_horizontal_fusion:
                _scan("algebraic", gm)
                hf_events = [
                    *fuse_horizontal_linears(
                        gm,
                        skip_rewrites=skip_rewrites,
                        protected_module_patterns=tuple(
                            self.config.quantization.protected_module_patterns
                        ),
                        _warn=False,
                    ),
                    *fuse_horizontal_convs(
                        gm,
                        skip_rewrites=skip_rewrites,
                        protected_module_patterns=tuple(
                            self.config.quantization.protected_module_patterns
                        ),
                        _warn=False,
                    ),
                ]
                _record("algebraic", hf_events)
                if hf_events:
                    metadata_dirty = True
            if metadata_dirty:
                propagate_metadata(gm, norm_example, dynamic_shapes=dynamic_shapes)
                metadata_dirty = False
            report.template_stats = (
                {
                    "templates": template_stats.templates,
                    "instances": template_stats.instances,
                    "saturated_templates": template_stats.saturated_templates,
                    "instantiated_instances": template_stats.instantiated_instances,
                    "fallback_templates": template_stats.fallback_templates,
                    "fallback_instances": template_stats.fallback_instances,
                }
                if self.config.algebraic.enable_egraph
                else None
            )
            if self.config.algebraic.enable_egraph:
                report.add_phase_counters("algebraic", template_stats.egraph_counters())
        elif self.config.algebraic.enabled:
            template_stats = HierarchicalStats()
            # Sequential form of the former eager tuple: identical pass order
            # and identical record-after-all-passes timing (batches are
            # collected first, then extended/recorded in order below).
            algebraic_batches: list[list[RewriteEvent]] = _simplify_nested_regions()
            _scan("algebraic", gm)
            algebraic_batches.append(
                eliminate_identities_and_cse(
                    gm,
                    enable_cse=self.config.algebraic.enable_cse,
                    skip_rewrites=skip_rewrites,
                    _warn=False,
                )
            )
            _scan("algebraic", gm)
            algebraic_batches.append(
                eliminate_aten_scalar_identities(gm, skip_rewrites=skip_rewrites, _warn=False)
            )
            if self.config.algebraic.enable_constant_folding:
                # MKT-1358: the region transform, CSE, and scalar-identity
                # passes above ran since any structural snapshot was built,
                # so force a fresh build at this gate rather than ever
                # trusting a stale one; the build is counted under
                # "algebraic" like every other gate build.
                _invalidate_op_index()
                if fold_constants_has_candidates(_index_for("algebraic")):
                    _scan("algebraic", gm)
                    algebraic_batches.append(
                        fold_constants(
                            gm,
                            skip_rewrites=skip_rewrites,
                            protected_module_patterns=tuple(
                                self.config.quantization.protected_module_patterns
                            ),
                        )
                    )
                    _invalidate_op_index()
                else:
                    _note_scan_skipped("algebraic")
            if self.config.algebraic.enable_affine_folding:
                _scan("algebraic", gm)
                algebraic_batches.append(
                    fold_affine_norms(
                        gm,
                        skip_rewrites=skip_rewrites,
                        protected_module_patterns=tuple(
                            self.config.quantization.protected_module_patterns
                        ),
                        _warn=False,
                    )
                )
            if any(bool(batch) for batch in algebraic_batches):
                metadata_dirty = True
            egraph_events_nonunified: list[RewriteEvent] = []
            if self.config.algebraic.enable_egraph:
                _scan("algebraic", gm)
                egraph_events_nonunified = run_hierarchical_egraph_simplification(
                    gm,
                    config=self.config.algebraic,
                    hardware=self.config.hardware,
                    example_inputs=norm_example,
                    dynamic_shapes=dynamic_shapes,
                    skip_rewrites=skip_rewrites,
                    # ``verify_numerics`` governs only the explicit
                    # calibration batches. With ``None`` here the template
                    # pass still verifies its candidate on the example
                    # inputs (one whole-model comparison before adoption):
                    # that guard is the pass's own structural correctness
                    # boundary, not the caller's numerical-fidelity policy.
                    verification_batches=cal_batches if self.config.verify_numerics else None,
                    protected_module_patterns=tuple(
                        self.config.quantization.protected_module_patterns
                    ),
                    stats=template_stats,
                    target_backend=self.config.target_backend,
                    skip_entry_metadata=not metadata_dirty,
                    cost_surrogate=self.cost_surrogate,
                )
                algebraic_batches.append(egraph_events_nonunified)
                if egraph_events_nonunified and template_stats.instantiated_instances > 0:
                    metadata_dirty = True
            for phase_events in algebraic_batches:
                _record("algebraic", phase_events)
            # Re-materialize functional/ATen static-weight linears (e.g. from
            # ``frontend="export"`` when no e-graph rewrite fires) into clean
            # ``nn.Linear`` leaf modules so horizontal fusion, structured-weight
            # specialization, and mixed-precision quantization can operate on them.
            if (
                self.config.algebraic.enable_horizontal_fusion
                or self.config.structural.enabled
                or self.config.quantization.enabled
            ):
                resynth_declines: list[RewriteEvent] = []
                _scan("linear_resynthesis", gm)
                if resynthesize_modules(gm, declines=resynth_declines, include_conv2d=False) > 0:
                    _cleanup_unused_submodules_and_buffers(gm)
                    metadata_dirty = True
                if resynth_declines:
                    _record("linear_resynthesis", resynth_declines)
            else:
                _record_resynthesis_skipped(gm, report)
            fusion_batches: list[list[RewriteEvent]] = []
            if self.config.algebraic.enable_horizontal_fusion:
                _scan("algebraic", gm)
                fusion_batches.append(
                    fuse_horizontal_linears(
                        gm,
                        skip_rewrites=skip_rewrites,
                        # The precision lock is name-based; the fusion must
                        # never move a protected module into a generated name
                        # the planner would no longer protect (MKT-230).
                        protected_module_patterns=tuple(
                            self.config.quantization.protected_module_patterns
                        ),
                        _warn=False,
                    )
                )
                fusion_batches.append(
                    fuse_horizontal_convs(
                        gm,
                        skip_rewrites=skip_rewrites,
                        protected_module_patterns=tuple(
                            self.config.quantization.protected_module_patterns
                        ),
                        _warn=False,
                    )
                )
                fusion_batches.append(
                    vectorize_sinusoidal_pe(gm, skip_rewrites=skip_rewrites, _warn=False)
                )
            _scan("algebraic", gm)
            fusion_batches.append(
                lower_4d_linear_to_conv1x1(
                    gm,
                    skip_rewrites=skip_rewrites,
                    protected_module_patterns=tuple(
                        self.config.quantization.protected_module_patterns
                    ),
                    _warn=False,
                )
            )
            _scan("algebraic", gm)
            fusion_batches.append(
                eliminate_identities_and_cse(
                    gm,
                    enable_cse=self.config.algebraic.enable_cse,
                    skip_rewrites=skip_rewrites,
                    _warn=False,
                )
            )
            for phase_events in fusion_batches:
                _record("algebraic", phase_events)
            if any(bool(batch) for batch in fusion_batches):
                metadata_dirty = True
            if metadata_dirty:
                propagate_metadata(gm, norm_example, dynamic_shapes=dynamic_shapes)
                metadata_dirty = False
            report.template_stats = (
                {
                    "templates": template_stats.templates,
                    "instances": template_stats.instances,
                    "saturated_templates": template_stats.saturated_templates,
                    "instantiated_instances": template_stats.instantiated_instances,
                    "fallback_templates": template_stats.fallback_templates,
                    "fallback_instances": template_stats.fallback_instances,
                }
                if self.config.algebraic.enable_egraph
                else None
            )
            if self.config.algebraic.enable_egraph:
                report.add_phase_counters("algebraic", template_stats.egraph_counters())
        elif self.config.structural.enabled or self.config.quantization.enabled:
            resynth_declines: list[RewriteEvent] = []
            _scan("linear_resynthesis", gm)
            resynthesized = resynthesize_modules(gm, declines=resynth_declines, include_conv2d=unified_mode)
            if resynth_declines:
                _record("linear_resynthesis", resynth_declines)
            if resynthesized > 0:
                _cleanup_unused_submodules_and_buffers(gm)
                propagate_metadata(gm, norm_example, dynamic_shapes=dynamic_shapes)
        else:
            _record_resynthesis_skipped(gm, report)
        _phase_timer_stop(report, "algebraic", algebraic_timer)

        # 4b. Backend-mandated static scan unrolling: TensorRT and NPU profiles
        # forbid ONNX ``Scan``/``Loop``, so a bounded fixed-trip scan is expanded
        # into its combine body. Profiles that support ONNX control flow keep it.
        if (
            self.config.target_backend is not None
            and self.config.target_backend.unroll_fixed_scan
        ):
            _scan("scan_unroll", gm)
            unroll_events = unroll_scan_regions(gm)
            _record("scan_unroll", unroll_events)
            if unroll_events:
                propagate_metadata(gm, norm_example, dynamic_shapes=dynamic_shapes)

        # 5. Phase 1B: Structured Weight Specialization (Block-Diagonal & Low-Rank SVD on consolidated Linears)
        if self.config.structural.enabled and (
            self.config.structural.enable_block_diagonal_linear
            or self.config.structural.enable_low_rank_svd
        ):
            _scan("structured_weights", gm)
            structure_events = _try_specialize_structured_weights(
                gm, self.config.structural, report.structural_discoveries
            )
            _record("structured_weights", structure_events)
            gm.graph.eliminate_dead_code()
            _cleanup_unused_submodules_and_buffers(gm)
            gm.recompile()
            if structure_events:
                propagate_metadata(gm, norm_example, dynamic_shapes=dynamic_shapes)
                metadata_dirty = False

        # 6. Phase 3: Sensitivity-Aware Mixed-Precision Quantization (+ SmoothQuant/Hadamard & Kinematic Head Safety)
        if self.config.quantization.enabled:
            quant_timer = _phase_timer_start(
                report, "quantization", self.config.record_phase_wall_time
            )
            _scan("quantization", gm)
            if self._calibration_cache is not None and cal_batches:
                cache_key = self._calibration_cache_key(gm, cal_batches)
                cached_profile = self._calibration_cache.get(cache_key)
                if cached_profile is None:
                    cached_profile = self.profiler.collect_layer_activations_and_sensitivity(
                        gm,
                        cal_batches,
                        output_channel_weights=self.config.quantization.output_channel_weights,
                    )
                    self._calibration_cache[cache_key] = copy.copy(cached_profile)
                profile = copy.copy(cached_profile)
            else:
                profile = self.profiler.collect_layer_activations_and_sensitivity(
                    gm,
                    cal_batches,
                    output_channel_weights=self.config.quantization.output_channel_weights,
                )
            if baseline_outputs:
                profile.reference_outputs = baseline_outputs
            applied_quant: set[str] = set()
            planner_stats = PlannerCostStats()
            quant_events = run_mixed_precision_quantization(
                gm,
                config=self.config.quantization,
                profile=profile if cal_batches else None,
                verification_batches=cal_batches if cal_batches else None,
                quantization_map=report.quantization_map,
                target_backend=self.config.target_backend,
                skip_rewrites=skip_rewrites,
                force_fp32_layers=force_fp32_layers,
                applied_items=applied_quant,
                hardware=self.config.hardware,
                cost_stats=planner_stats,
            )
            _record("quantization", quant_events)
            if quant_events or applied_quant:
                metadata_dirty = True
            report.add_phase_counters("quantization", planner_stats.to_counters())
            report.add_phase_counters(
                "quantization", {"calibration_batches": len(cal_batches)}
            )
            record_quantization_decisions(gm, report.quantization_map, applied_quant)
            applied_list = gm.meta.setdefault(APPLIED_ITEMS_META, [])
            for key in sorted(applied_quant):
                if key not in applied_list:
                    applied_list.append(key)
            _phase_timer_stop(report, "quantization", quant_timer)

        # 7. Final verification, graph lint, and post-simplification telemetry
        final_timer = _phase_timer_start(
            report, "final_verification", self.config.record_phase_wall_time
        )
        _scan("final_verification", gm)
        gm.graph.eliminate_dead_code()
        _cleanup_unused_submodules_and_buffers(gm)
        gm.graph.lint()
        gm.recompile()
        # Quantized leaves keep their export-facing ``forward``; internal
        # metadata propagation and final verification use the memory-bounded
        # evaluation path instead of materializing a full dequantized weight.
        with chunked_quantized_forwards(gm):
            if metadata_dirty:
                propagate_metadata(gm, norm_example, dynamic_shapes=dynamic_shapes)
                metadata_dirty = False
            report.after = self.cost_model.evaluate_graph(gm)

            if self.config.verify_numerics and cal_batches and baseline_outputs:
                ref_vecs: list[torch.Tensor] = []
                sim_vecs: list[torch.Tensor] = []
                with torch.no_grad():
                    for batch, ref_t in zip(cal_batches, baseline_outputs):
                        sim_raw = gm(*batch)
                        report.add_phase_counters(
                            "final_verification", {"fidelity_forwards": 1}
                        )
                        sim_t = _output_reference_tensor(sim_raw)
                        if sim_t is not None:
                            ref_vecs.append(ref_t.float().reshape(-1).cpu())
                            sim_vecs.append(sim_t.float().reshape(-1).cpu())
                if ref_vecs:
                    report.fidelity = FidelityMetrics.compute(torch.cat(ref_vecs), torch.cat(sim_vecs))
        _phase_timer_stop(report, "final_verification", final_timer)

        return gm, report


def simplify(
    model: nn.Module | fx.GraphModule | torch.export.ExportedProgram | torch.jit.ScriptModule,
    example_inputs: Any = None,
    calibration_data: Sequence[Any] | None = None,
    config: SimplificationConfig | None = None,
    dynamic_shapes: Any | None = None,
    bisect_selection: Any | None = None,
    *,
    timing_cache: Any | None = None,
    cost_surrogate: Any | None = None,
    fingerprint: Any | None = None,
) -> tuple[fx.GraphModule, SimplificationReport]:
    """Simplify a PyTorch model algebraically, structurally, and with mixed-precision quantization."""
    return MarkatSimplifier(
        config=config,
        timing_cache=timing_cache,
        cost_surrogate=cost_surrogate,
        fingerprint=fingerprint,
    ).simplify(
        model,
        example_inputs=example_inputs,
        calibration_data=calibration_data,
        dynamic_shapes=dynamic_shapes,
        bisect_selection=bisect_selection,
    )
