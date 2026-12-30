# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Gray-box EP profiler attribution and online surrogate adaptation.

Parses ONNX Runtime (``enable_profiling``) and TensorRT (``trtexec --dumpProfile``)
JSON traces into normalized :class:`KernelTiming` records, attributes fused
kernel/layer timings back to Markat ``site_id`` / ``choice_group_id`` entries via
``markat_lineage`` or explicit node-to-site mappings, and maintains a regularized
ridge-regression :class:`OnlineCostSurrogate` over 5-axis :class:`CostVec`
features to prioritize Stage-2 swaps.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

import numpy as np

from markat.diagnostics.provenance import NodeLineage

__all__ = [
    "CostVec",
    "KernelTiming",
    "OnlineCostSurrogate",
    "attribute_timings_to_sites",
    "fallback_stage1_latency_ordering",
    "parse_ort_profile_trace",
    "parse_trtexec_profile_trace",
    "rank_groups_with_optional_profile",
]

_FUSED_SPLIT_RE = re.compile(r"\s*(?:\+|\|\||,|/)\s*")
_COST_VEC_DIM = 5


@dataclass(frozen=True)
class KernelTiming:
    """Normalized execution timing for one kernel or fused EP layer."""

    name: str
    op_type: str
    duration_ms: float
    count: int = 1
    provider: str = ""


@dataclass(frozen=True)
class CostVec:
    """5-axis Stage-1 cost feature vector for a choice group or rewrite site."""

    compute: float = 0.0
    memory_bytes: float = 0.0
    latency_ms: float = 0.0
    launch_overhead: float = 0.0
    fusion_penalty: float = 0.0

    def as_array(self) -> np.ndarray:
        """Return the 5-axis feature vector as a float64 1-D NumPy array."""
        return np.asarray(
            [
                self.compute,
                self.memory_bytes,
                self.latency_ms,
                self.launch_overhead,
                self.fusion_penalty,
            ],
            dtype=np.float64,
        )


def _load_json_payload(trace_json_or_path: Any) -> Any:
    """Load a trace payload from a file path, JSON string, or parsed object."""
    if isinstance(trace_json_or_path, (list, dict)):
        return trace_json_or_path
    if isinstance(trace_json_or_path, Path):
        if not trace_json_or_path.is_file():
            raise ValueError(f"trace file does not exist: {trace_json_or_path}")
        raw = trace_json_or_path.read_text(encoding="utf-8")
        return json.loads(raw)
    if isinstance(trace_json_or_path, str):
        stripped = trace_json_or_path.strip()
        if not stripped:
            raise ValueError("trace payload is empty")
        try:
            is_file = Path(trace_json_or_path).is_file()
        except OSError:
            is_file = False
        if is_file:
            return json.loads(Path(trace_json_or_path).read_text(encoding="utf-8"))
        try:
            return json.loads(stripped)
        except json.JSONDecodeError:
            if stripped[0] in "[{":
                raise
            raise ValueError(f"trace file does not exist: {trace_json_or_path}")
    raise TypeError(
        f"expected Path, JSON str, list, or dict; got {type(trace_json_or_path)!r}"
    )


def _clean_ort_node_name(raw_name: str) -> str:
    """Strip ONNX Runtime profiler suffixes like ``_kernel_time``."""
    if raw_name.endswith("_kernel_time"):
        return raw_name[: -len("_kernel_time")]
    return raw_name


def parse_ort_profile_trace(trace_json_or_path: Any) -> list[KernelTiming]:
    """Parse an ONNX Runtime ``enable_profiling`` JSON trace.

    Aggregates ``Node`` / ``Kernel`` events by ``(node_name, op_type, provider)``,
    converting microsecond ``dur`` values into milliseconds.
    """
    payload = _load_json_payload(trace_json_or_path)
    if isinstance(payload, dict):
        events = payload.get("traceEvents")
        if not isinstance(events, list):
            raise ValueError("ORT trace dict must contain a 'traceEvents' list")
    elif isinstance(payload, list):
        events = payload
    else:
        raise ValueError("ORT trace payload must be a JSON list or Chrome-trace dict")

    totals: dict[tuple[str, str, str], float] = defaultdict(float)
    counts: dict[tuple[str, str, str], int] = defaultdict(int)

    for event in events:
        if not isinstance(event, dict):
            continue
        cat = str(event.get("cat", ""))
        if cat not in ("Node", "Kernel"):
            continue
        dur = event.get("dur")
        if not isinstance(dur, (int, float)) or isinstance(dur, bool) or dur < 0:
            continue
        raw_name = str(event.get("name", "")).strip()
        if not raw_name:
            continue
        clean_name = _clean_ort_node_name(raw_name)
        args = event.get("args")
        args_dict = args if isinstance(args, dict) else {}
        op_type = str(args_dict.get("op_name") or "unknown")
        provider = str(args_dict.get("provider") or "")
        key = (clean_name, op_type, provider)
        totals[key] += float(dur) / 1000.0
        counts[key] += 1

    results = [
        KernelTiming(
            name=name,
            op_type=op_type,
            duration_ms=totals[(name, op_type, provider)],
            count=counts[(name, op_type, provider)],
            provider=provider,
        )
        for (name, op_type, provider) in totals
    ]
    results.sort(key=lambda item: (-item.duration_ms, item.name, item.op_type))
    return results


def parse_trtexec_profile_trace(trace_json_or_path: Any) -> list[KernelTiming]:
    """Parse a TensorRT ``trtexec --dumpProfile`` JSON trace.

    Aggregates layer timing records by ``(layer_name, op_type)``, preferring
    ``averageMs``, then ``medianMs``, then ``timeMs``.
    """
    payload = _load_json_payload(trace_json_or_path)
    if isinstance(payload, dict):
        layers = payload.get("layers")
        if not isinstance(layers, list):
            raise ValueError("trtexec trace dict must contain a 'layers' list")
    elif isinstance(payload, list):
        layers = payload
    else:
        raise ValueError("trtexec trace payload must be a JSON list or layers dict")

    totals: dict[tuple[str, str], float] = defaultdict(float)
    counts: dict[tuple[str, str], int] = defaultdict(int)

    for entry in layers:
        if not isinstance(entry, dict):
            continue
        name = str(entry.get("name") or entry.get("layerName") or "").strip()
        if not name:
            continue
        duration_val: Any = None
        for field_name in ("averageMs", "medianMs", "timeMs"):
            candidate = entry.get(field_name)
            if isinstance(candidate, (int, float)) and not isinstance(candidate, bool):
                duration_val = float(candidate)
                break
        if duration_val is None or duration_val < 0:
            continue
        op_type = str(entry.get("type") or entry.get("op_type") or "TensorRTLayer")
        key = (name, op_type)
        totals[key] += duration_val
        counts[key] += 1

    results = [
        KernelTiming(
            name=name,
            op_type=op_type,
            duration_ms=totals[(name, op_type)],
            count=counts[(name, op_type)],
            provider="TensorrtExecutionProvider",
        )
        for (name, op_type) in totals
    ]
    results.sort(key=lambda item: (-item.duration_ms, item.name, item.op_type))
    return results


def _sites_from_mapping_value(value: Any) -> list[str]:
    """Normalize a node-to-site mapping entry into site IDs."""
    if isinstance(value, str):
        return [value] if value else []
    if isinstance(value, NodeLineage):
        sites: list[str] = []
        if value.origin_module:
            sites.append(value.origin_module)
        for rw in value.rewrites:
            if rw.rewrite_id and rw.rewrite_id not in sites:
                sites.append(rw.rewrite_id)
        return sites
    if isinstance(value, Sequence):
        return [str(item) for item in value if str(item)]
    return []


def _constituent_names(kernel_name: str) -> list[str]:
    """Split fused kernel/layer names into constituent node names."""
    parts = [part.strip() for part in _FUSED_SPLIT_RE.split(kernel_name) if part.strip()]
    return parts if parts else [kernel_name]


def attribute_timings_to_sites(
    timings: Sequence[KernelTiming],
    node_to_site_map: Mapping[str, Any],
) -> dict[str, float]:
    """Attribute kernel/layer timings back to ``site_id`` / ``choice_group_id``.

    When a fused kernel or TensorRT layer combines multiple constituent nodes
    (e.g. ``"Conv_0 + Relu_1"``), its duration is split proportionally across the
    matched constituent sites. Unmatched kernels are ignored.
    """
    attributed: dict[str, float] = defaultdict(float)
    for timing in timings:
        if timing.name in node_to_site_map:
            matched_sites = _sites_from_mapping_value(node_to_site_map[timing.name])
        else:
            matched_sites = []
            for part in _constituent_names(timing.name):
                if part in node_to_site_map:
                    matched_sites.extend(_sites_from_mapping_value(node_to_site_map[part]))
        if not matched_sites:
            continue
        share = timing.duration_ms / float(len(matched_sites))
        for site_id in matched_sites:
            attributed[site_id] += share
    return dict(attributed)


def _coerce_feature_matrix(features: Any, feature_dim: int = _COST_VEC_DIM) -> np.ndarray:
    """Convert ``CostVec`` items or numeric arrays into a ``(N, D)`` float64 matrix."""
    if isinstance(features, CostVec):
        arr = features.as_array().reshape(1, -1)
    elif isinstance(features, Sequence) and not isinstance(features, (str, bytes)):
        if len(features) == 0:
            raise ValueError("features must not be empty")
        if all(isinstance(item, CostVec) for item in features):
            arr = np.vstack([item.as_array() for item in features])
        else:
            arr = np.asarray(features, dtype=np.float64)
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)
    else:
        arr = np.asarray(features, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
    if arr.ndim != 2 or arr.shape[1] != feature_dim:
        raise ValueError(
            f"expected feature matrix of shape (N, {feature_dim}); got {arr.shape}"
        )
    if arr.shape[0] == 0:
        raise ValueError("features must not be empty")
    return arr


def _extract_stage1_latency(stat: Any) -> float:
    """Extract Stage-1 latency estimate from a ``CostVec``, mapping, or float."""
    if isinstance(stat, CostVec):
        return float(stat.latency_ms)
    if isinstance(stat, Mapping):
        return float(stat.get("latency_ms", 0.0))
    if isinstance(stat, (int, float)) and not isinstance(stat, bool):
        return float(stat)
    raise TypeError(f"unsupported group_stats entry type: {type(stat)!r}")


def _extract_cost_vec(stat: Any) -> CostVec | None:
    """Extract a ``CostVec`` from a group_stats entry when available."""
    if isinstance(stat, CostVec):
        return stat
    if isinstance(stat, Mapping):
        vec = stat.get("cost_vec")
        if isinstance(vec, CostVec):
            return vec
    return None


class OnlineCostSurrogate:
    """Online regularized ridge regression over 5-axis ``CostVec`` residuals.

    Models ``y = Stage-2_latency - Stage-1_latency`` as ``X @ w`` with closed-form
    L2-regularized solution ``w = (X^T X + lambda * I)^-1 X^T y`` updated
    incrementally from runtime profiler observations.
    """

    def __init__(self, l2_reg: float = 1e-2, feature_dim: int = _COST_VEC_DIM) -> None:
        if l2_reg <= 0.0:
            raise ValueError(f"l2_reg must be positive; got {l2_reg}")
        if feature_dim <= 0:
            raise ValueError(f"feature_dim must be positive; got {feature_dim}")
        self.l2_reg = float(l2_reg)
        self.feature_dim = int(feature_dim)
        self._xtx = np.zeros((self.feature_dim, self.feature_dim), dtype=np.float64)
        self._xty = np.zeros(self.feature_dim, dtype=np.float64)
        self._weights = np.zeros(self.feature_dim, dtype=np.float64)
        self.sample_count = 0

    @property
    def weights(self) -> np.ndarray:
        """Return a copy of the current ridge regression weight vector."""
        return self._weights.copy()

    def update(self, features: Any, residuals: Sequence[float] | np.ndarray) -> np.ndarray:
        """Incorporate a batch of ``(features, residuals)`` and solve ridge weights."""
        x_mat = _coerce_feature_matrix(features, self.feature_dim)
        y_vec = np.asarray(residuals, dtype=np.float64).reshape(-1)
        if y_vec.shape[0] != x_mat.shape[0]:
            raise ValueError(
                f"residuals length ({y_vec.shape[0]}) must match feature rows ({x_mat.shape[0]})"
            )
        self._xtx += x_mat.T @ x_mat
        self._xty += x_mat.T @ y_vec
        self.sample_count += int(x_mat.shape[0])
        reg_eye = self.l2_reg * np.eye(self.feature_dim, dtype=np.float64)
        self._weights = np.linalg.solve(self._xtx + reg_eye, self._xty)
        return self.weights

    def predict_delta(self, features: Any) -> float | np.ndarray:
        """Predict Stage-2 residual deltas for one ``CostVec`` or a feature batch."""
        if isinstance(features, CostVec):
            return float(features.as_array() @ self._weights)
        x_mat = _coerce_feature_matrix(features, self.feature_dim)
        return x_mat @ self._weights

    def prioritize_groups(
        self,
        group_stats: Mapping[str, Any],
        predicted_deltas: Mapping[str, float] | None = None,
    ) -> list[str]:
        """Rank ``choice_group_id`` keys for Stage-2 swap exploration.

        Groups are ordered descending by ``stage1_latency + predicted_delta``
        (with deterministic lexicographic tie-breaking on ``group_id``).
        """
        scored: list[tuple[float, str]] = []
        for group_id, stat in group_stats.items():
            stage1_lat = _extract_stage1_latency(stat)
            if predicted_deltas is not None and group_id in predicted_deltas:
                delta = float(predicted_deltas[group_id])
            else:
                vec = _extract_cost_vec(stat)
                delta = float(self.predict_delta(vec)) if vec is not None else 0.0
            scored.append((stage1_lat + delta, group_id))
        scored.sort(key=lambda item: (-item[0], item[1]))
        return [group_id for _, group_id in scored]


def fallback_stage1_latency_ordering(group_stats: Mapping[str, Any]) -> list[str]:
    """Return Stage-1 latency-share ordering when no valid profile trace exists."""
    scored = [
        (_extract_stage1_latency(stat), group_id)
        for group_id, stat in group_stats.items()
    ]
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [group_id for _, group_id in scored]


def _parse_auto_trace(profile_trace_opt: Any) -> list[KernelTiming]:
    """Parse either an ORT or trtexec trace payload automatically."""
    payload = _load_json_payload(profile_trace_opt)
    if isinstance(payload, dict):
        if "traceEvents" in payload:
            return parse_ort_profile_trace(payload)
        if "layers" in payload:
            return parse_trtexec_profile_trace(payload)
        raise ValueError("unrecognized profile trace dict format")
    if isinstance(payload, list):
        if not payload:
            return []
        first = payload[0]
        if isinstance(first, dict) and ("dur" in first or "cat" in first):
            return parse_ort_profile_trace(payload)
        if isinstance(first, dict) and any(
            key in first for key in ("averageMs", "medianMs", "timeMs")
        ):
            return parse_trtexec_profile_trace(payload)
        raise ValueError("unrecognized profile trace list format")
    raise ValueError("profile trace must be a JSON list or dict")


def rank_groups_with_optional_profile(
    group_stats: Mapping[str, Any],
    profile_trace_opt: Any | None = None,
    node_to_site_map: Mapping[str, Any] | None = None,
    surrogate: OnlineCostSurrogate | None = None,
) -> list[str]:
    """Prioritize Stage-2 groups, falling back cleanly if ``profile_trace_opt`` is absent or invalid."""
    if profile_trace_opt is None or node_to_site_map is None:
        return fallback_stage1_latency_ordering(group_stats)
    try:
        timings = _parse_auto_trace(profile_trace_opt)
    except (ValueError, TypeError, OSError, json.JSONDecodeError):
        return fallback_stage1_latency_ordering(group_stats)
    if not timings:
        return fallback_stage1_latency_ordering(group_stats)

    site_timings = attribute_timings_to_sites(timings, node_to_site_map)
    if not site_timings:
        return fallback_stage1_latency_ordering(group_stats)

    active_surrogate = surrogate if surrogate is not None else OnlineCostSurrogate()
    train_vecs: list[CostVec] = []
    train_residuals: list[float] = []
    for group_id, stat in group_stats.items():
        if group_id not in site_timings:
            continue
        vec = _extract_cost_vec(stat)
        if vec is not None:
            train_vecs.append(vec)
            train_residuals.append(site_timings[group_id] - vec.latency_ms)

    if train_vecs:
        active_surrogate.update(train_vecs, train_residuals)

    predicted_deltas: dict[str, float] = {}
    for group_id, stat in group_stats.items():
        if group_id in site_timings:
            predicted_deltas[group_id] = site_timings[group_id] - _extract_stage1_latency(stat)
            continue
        vec = _extract_cost_vec(stat)
        if vec is not None:
            predicted_deltas[group_id] = float(active_surrogate.predict_delta(vec))

    return active_surrogate.prioritize_groups(group_stats, predicted_deltas)
