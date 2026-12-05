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
    estimated_latency_ms: float = 0.0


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
        if diff_norm <= 1e-12:
            sqnr_db = 120.0
        elif ref_norm <= 1e-12:
            sqnr_db = 0.0
        else:
            sqnr_db = 20.0 * math.log10(ref_norm / diff_norm)

        if ref_norm > 1e-12 and float(torch.linalg.vector_norm(app_f).item()) > 1e-12:
            cos = float(torch.nn.functional.cosine_similarity(ref_f.unsqueeze(0), app_f.unsqueeze(0)).item())
        else:
            cos = 1.0 if diff_norm <= 1e-12 else 0.0

        return cls(
            max_abs_error=max_abs,
            mean_abs_error=mean_abs,
            relative_l2_error=rel_l2,
            cosine_similarity=cos,
            sqnr_db=sqnr_db,
        )


@dataclass
class SimplificationReport:
    """Complete report emitted alongside a simplified PyTorch model."""

    before: GraphStats = field(default_factory=GraphStats)
    after: GraphStats = field(default_factory=GraphStats)
    rewrites: list[RewriteEvent] = field(default_factory=list)
    quantization_map: dict[str, LayerQuantDecision] = field(default_factory=dict)
    structural_discoveries: dict[str, str] = field(default_factory=dict)
    fidelity: FidelityMetrics | None = None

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

    @property
    def estimated_speedup(self) -> float:
        if self.after.estimated_latency_ms <= 0:
            return 1.0
        return self.before.estimated_latency_ms / self.after.estimated_latency_ms

    def summary(self) -> str:
        lines = [
            "=== Markat Simplification Report ===",
            f"Call Ops:        {self.before.num_call_ops} -> {self.after.num_call_ops}",
            f"FLOPs:           {self.before.estimated_flops:,.0f} -> {self.after.estimated_flops:,.0f} "
            f"({self.flop_reduction_ratio * 100:.1f}% reduction)",
            f"Param Memory:    {self.before.parameter_bytes / 1024:.2f} KB -> "
            f"{self.after.parameter_bytes / 1024:.2f} KB ({self.memory_compression_ratio:.2f}x compression)",
            f"Est. Latency:    {self.before.estimated_latency_ms:.4f} ms -> "
            f"{self.after.estimated_latency_ms:.4f} ms ({self.estimated_speedup:.2f}x speedup)",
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
        return "\n".join(lines)
