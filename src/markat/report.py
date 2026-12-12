# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Telemetry, rewrite logging, and numerical fidelity reporting."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any

import torch

from markat.config import QuantScheme


@dataclass
class GraphStats:
    """Summary metrics for an FX graph at a point in the pipeline."""

    num_nodes: int = 0
    num_call_ops: int = 0
    estimated_flops: float = 0.0
    estimated_mem_bytes: float = 0.0
    parameter_bytes: float = 0.0


@dataclass
class RewriteEvent:
    """Record of a single algebraic, structural, or quantization transformation."""

    phase: str
    rule_name: str
    description: str
    nodes_before: int = 0
    nodes_after: int = 0
    flops_delta: float = 0.0
    bytes_delta: float = 0.0
    #: Stable ``phase:rule:index`` key used by selective replay / bisection.
    rewrite_id: str = ""
    #: Names of the surviving node(s) that should receive this rewrite's lineage.
    target_nodes: tuple[str, ...] = ()
    #: Lineage objects from nodes this rewrite erased; their history is carried
    #: forward into every ``target_nodes`` entry.
    carried_lineage: tuple[Any, ...] = ()


@dataclass
class LayerQuantDecision:
    """Per-layer quantization assignment and sensitivity score."""

    node_name: str
    module_type: str
    scheme: QuantScheme
    weight_shape: tuple[int, ...]
    original_bytes: int
    quantized_bytes: int
    estimated_error: float
    estimated_sqnr_db: float


@dataclass
class FidelityMetrics:
    """Numerical comparison between the original and simplified model."""

    max_abs_error: float = 0.0
    mean_abs_error: float = 0.0
    relative_l2_error: float = 0.0
    cosine_similarity: float = 1.0
    sqnr_db: float = float("inf")

    @classmethod
    def compute(cls, ref: torch.Tensor, approx: torch.Tensor) -> FidelityMetrics:
        ref_f = ref.detach().float().reshape(-1)
        app_f = approx.detach().float().reshape(-1)
        diff = ref_f - app_f

        max_abs = float(diff.abs().max().item()) if diff.numel() > 0 else 0.0
        mean_abs = float(diff.abs().mean().item()) if diff.numel() > 0 else 0.0

        ref_norm = float(torch.linalg.vector_norm(ref_f).item())
        diff_norm = float(torch.linalg.vector_norm(diff).item())

        rel_l2 = diff_norm / max(ref_norm, 1e-12)
        if math.isnan(rel_l2):
            # inf/inf or NaN norms: the relative error is unbounded, not NaN
            # (a NaN would pass downstream ``< floor`` comparisons).
            rel_l2 = float("inf")
        if diff_norm <= 1e-12:
            sqnr_db = 120.0
        elif ref_norm <= 1e-12:
            sqnr_db = 0.0
        else:
            ratio = ref_norm / diff_norm
            if ratio == 0.0 or not math.isfinite(ratio):
                # The diff overflowed to inf (ratio 0, where log10 raises a
                # domain error), a norm is NaN / both norms are inf (NaN
                # ratio), or ref_norm overflowed to inf with a finite diff
                # (+inf ratio). Report the existing -inf failure sentinel,
                # which fails closed in planner/corpus comparisons.
                sqnr_db = float("-inf")
                rel_l2 = float("inf")
            else:
                sqnr_db = 20.0 * math.log10(ratio)

        if ref_norm > 1e-12 and float(torch.linalg.vector_norm(app_f).item()) > 1e-12:
            cos = float(torch.nn.functional.cosine_similarity(ref_f.unsqueeze(0), app_f.unsqueeze(0)).item())
        else:
            cos = 1.0 if diff_norm <= 1e-12 else 0.0
        if math.isnan(cos):
            # Non-finite vectors leave the cosine undefined (inf/inf);
            # report the existing no-similarity value instead of NaN.
            cos = 0.0

        return cls(
            max_abs_error=max_abs,
            mean_abs_error=mean_abs,
            relative_l2_error=rel_l2,
            cosine_similarity=cos,
            sqnr_db=sqnr_db,
        )


@dataclass
class PhaseCostRecord:
    """Deterministic per-phase cost attribution for one simplify phase (MKT-1341).

    ``nodes_scanned`` is the sum, over every pass invocation the simplifier
    makes for the phase, of the graph size (``len(graph.nodes)``) observed
    immediately before that invocation -- so repeated whole-graph scans are
    counted repeatedly, exactly as executed. ``pass_invocations`` in
    ``counters`` is the number of those invocations. ``rewrite_events`` and
    ``rewrites_by_rule`` are tallied from the same ``RewriteEvent`` objects
    appended to the report. ``counters`` carries phase-specific exact integer
    sub-counters (planner candidate evaluations, e-graph saturation
    iterations and sizes, forward evaluations) merged by the code that
    performed the work. ``wall_seconds`` stays ``None`` unless the caller
    explicitly enables wall-time attribution
    (``SimplificationConfig.record_phase_wall_time``); it is recorded for
    visibility only and is never a correctness signal.
    """

    phase: str
    nodes_scanned: int = 0
    rewrite_events: int = 0
    rewrites_by_rule: dict[str, int] = field(default_factory=dict)
    counters: dict[str, int] = field(default_factory=dict)
    wall_seconds: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """Plain-data view of this record (additive, JSON-friendly types)."""
        return {
            "phase": self.phase,
            "nodes_scanned": self.nodes_scanned,
            "rewrite_events": self.rewrite_events,
            "rewrites_by_rule": dict(self.rewrites_by_rule),
            "counters": dict(self.counters),
            "wall_seconds": self.wall_seconds,
        }


@dataclass
class SimplificationReport:
    """Complete report emitted alongside a simplified PyTorch model."""

    before: GraphStats = field(default_factory=GraphStats)
    after: GraphStats = field(default_factory=GraphStats)
    rewrites: list[RewriteEvent] = field(default_factory=list)
    quantization_map: dict[str, LayerQuantDecision] = field(default_factory=dict)
    structural_discoveries: dict[str, str] = field(default_factory=dict)
    fidelity: FidelityMetrics | None = None
    #: MKT-204 hierarchical template saturation counters (templates, instances,
    #: saturated_templates, instantiated_instances, fallback_templates,
    #: fallback_instances) recorded when the e-graph phase ran; ``None`` when
    #: the phase was skipped entirely.
    template_stats: dict[str, int] | None = None
    #: Per-phase deterministic cost attribution (MKT-1341), keyed by phase
    #: name in pipeline order. Additive field: reports constructed without
    #: it (the default) compare equal to reports built before it existed.
    cost_attribution: dict[str, PhaseCostRecord] = field(default_factory=dict)

    def phase_record(self, phase: str) -> PhaseCostRecord:
        """Return the attribution record for ``phase``, creating it if absent."""
        record = self.cost_attribution.get(phase)
        if record is None:
            record = PhaseCostRecord(phase=phase)
            self.cost_attribution[phase] = record
        return record

    def note_phase_scan(self, phase: str, num_nodes: int) -> None:
        """Record one pass invocation that is about to scan a graph of ``num_nodes`` nodes."""
        record = self.phase_record(phase)
        record.nodes_scanned += int(num_nodes)
        record.counters["pass_invocations"] = record.counters.get("pass_invocations", 0) + 1

    def note_phase_events(self, phase: str, events: Any) -> None:
        """Tally ``events`` (this phase's ``RewriteEvent`` objects) into its record."""
        record = self.phase_record(phase)
        for event in events:
            record.rewrite_events += 1
            rule = str(event.rule_name)
            record.rewrites_by_rule[rule] = record.rewrites_by_rule.get(rule, 0) + 1

    def add_phase_counters(self, phase: str, counters: dict[str, int]) -> None:
        """Merge exact integer sub-counters performed by ``phase`` into its record."""
        record = self.phase_record(phase)
        for key, value in counters.items():
            record.counters[key] = record.counters.get(key, 0) + int(value)

    def cost_attribution_table(self) -> str:
        """Deterministic one-line-per-phase attribution table (empty when unattributed)."""
        lines: list[str] = []
        for record in self.cost_attribution.values():
            counters = ", ".join(
                f"{key}={record.counters[key]}" for key in sorted(record.counters)
            )
            rules = ", ".join(
                f"{rule}={count}" for rule, count in sorted(record.rewrites_by_rule.items())
            )
            wall = "" if record.wall_seconds is None else f", wall={record.wall_seconds:.3f}s"
            lines.append(
                f"  [{record.phase}] nodes_scanned={record.nodes_scanned}, "
                f"rewrite_events={record.rewrite_events}{wall}"
                + (f", counters: {counters}" if counters else "")
                + (f", rules: {rules}" if rules else "")
            )
        return "\n".join(lines)

    @property
    def flop_reduction_ratio(self) -> float:
        if self.before.estimated_flops <= 0:
            return 0.0
        return 1.0 - (self.after.estimated_flops / self.before.estimated_flops)

    @property
    def memory_compression_ratio(self) -> float:
        if self.after.parameter_bytes <= 0:
            return 1.0
        return self.before.parameter_bytes / self.after.parameter_bytes

    def summary(self) -> str:
        lines = [
            "=== Markat Simplification Report ===",
            f"Call Ops:        {self.before.num_call_ops} -> {self.after.num_call_ops}",
            f"FLOPs:           {self.before.estimated_flops:,.0f} -> {self.after.estimated_flops:,.0f} "
            f"({self.flop_reduction_ratio * 100:.1f}% reduction)",
            f"Param Memory:    {self.before.parameter_bytes / 1024:.2f} KB -> "
            f"{self.after.parameter_bytes / 1024:.2f} KB ({self.memory_compression_ratio:.2f}x compression)",
        ]
        if self.fidelity is not None:
            lines.append(
                f"Fidelity:        SQNR={self.fidelity.sqnr_db:.2f} dB, "
                f"RelL2={self.fidelity.relative_l2_error:.5f}, "
                f"CosSim={self.fidelity.cosine_similarity:.6f}"
            )
        if self.structural_discoveries:
            lines.append("Structural Specializations:")
            for name, desc in self.structural_discoveries.items():
                lines.append(f"  - {name}: {desc}")
        if self.rewrites:
            lines.append(f"Applied Transformations ({len(self.rewrites)}):")
            for ev in self.rewrites:
                lines.append(f"  [{ev.phase}] {ev.rule_name}: {ev.description}")
        if self.quantization_map:
            lines.append("Quantization Decisions:")
            for name, qd in self.quantization_map.items():
                lines.append(
                    f"  - {name} ({qd.module_type}, {qd.weight_shape}): "
                    f"{qd.scheme.value} (SQNR~{qd.estimated_sqnr_db:.1f} dB)"
                )
        if self.cost_attribution:
            lines.append("Per-Phase Cost Attribution (deterministic counters):")
            lines.append(self.cost_attribution_table())
        return "\n".join(lines)
