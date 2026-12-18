# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""AOT candidate numerical fidelity gate for Pareto frontier pruning (MKT-1811).

Evaluates surviving Pareto frontier candidates ``1..K-1`` against the
unconditionally pinned ``Option 0`` baseline (``candidates[0]``) on
``calibration_inputs`` using either PyTorch ``nn.Module``/callable builders or
``onnx.ModelProto`` artifacts executed on ORT CPU. Any candidate violating SQNR,
max-abs, or cosine similarity tolerances is pruned with a structured
:class:`FidelityDropEvent` provenance record.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np
import torch

from markat.report import FidelityMetrics

__all__ = [
    "FidelityDropEvent",
    "FidelityGateReport",
    "FidelityTolerances",
    "filter_frontier_by_fidelity",
]


@dataclass(frozen=True)
class FidelityTolerances:
    """Numerical fidelity thresholds for AOT frontier candidate pruning."""

    min_sqnr_db: float = 45.0
    max_abs_err: float = 1e-3
    min_cosine: float = 0.999

    def __post_init__(self) -> None:
        if math.isnan(self.min_sqnr_db):
            raise ValueError("min_sqnr_db must not be NaN")
        if math.isnan(self.max_abs_err) or self.max_abs_err < 0.0:
            raise ValueError(f"max_abs_err must be non-negative, got {self.max_abs_err}")
        if math.isnan(self.min_cosine) or not (-1.0 <= self.min_cosine <= 1.0):
            raise ValueError(f"min_cosine must be in [-1.0, 1.0], got {self.min_cosine}")


@dataclass(frozen=True)
class FidelityDropEvent:
    """Structured provenance record for a candidate pruned by the fidelity gate."""

    candidate_idx: int
    sqnr_db: float
    max_abs_err: float
    cosine_sim: float
    reason: str


@dataclass(frozen=True)
class FidelityGateReport:
    """Summary of AOT frontier pruning over ``K`` candidates."""

    kept_indices: tuple[int, ...]
    dropped_events: tuple[FidelityDropEvent, ...]
    frontier_size: int


def _is_onnx_model(artifact: Any) -> bool:
    """Return True if ``artifact`` is an ``onnx.ModelProto``-like object."""
    return hasattr(artifact, "SerializeToString") and hasattr(artifact, "graph")


def _to_numpy(value: Any) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _flatten_outputs(output: Any) -> torch.Tensor:
    """Flatten nested tensor/array outputs into a 1D float32 CPU tensor."""
    leaves: list[torch.Tensor] = []

    def _collect(val: Any) -> None:
        if isinstance(val, torch.Tensor):
            leaves.append(val.detach().cpu().float().reshape(-1))
        elif isinstance(val, np.ndarray):
            leaves.append(torch.from_numpy(val).detach().cpu().float().reshape(-1))
        elif isinstance(val, (tuple, list)):
            for item in val:
                _collect(item)
        elif isinstance(val, Mapping):
            for key in sorted(val.keys(), key=str):
                _collect(val[key])
        elif isinstance(val, (int, float, np.number)):
            leaves.append(torch.tensor([float(val)], dtype=torch.float32))
        else:
            raise TypeError(f"Unsupported model output leaf type: {type(val).__name__}")

    _collect(output)
    if not leaves:
        return torch.empty(0, dtype=torch.float32)
    return torch.cat(leaves, dim=0)


def _make_runner(artifact: Any) -> Callable[[Any], torch.Tensor]:
    """Build a single-batch runner for a PyTorch callable or ``onnx.ModelProto``."""
    if _is_onnx_model(artifact):
        import onnxruntime as ort

        sess = ort.InferenceSession(
            artifact.SerializeToString(),
            providers=["CPUExecutionProvider"],
        )
        input_names = [inp.name for inp in sess.get_inputs()]

        def _run_onnx(batch: Any) -> torch.Tensor:
            if isinstance(batch, Mapping):
                feed = {str(k): _to_numpy(v) for k, v in batch.items()}
            elif isinstance(batch, tuple):
                if len(batch) != len(input_names):
                    raise ValueError(
                        f"ONNX input arity mismatch: expected {len(input_names)}, got {len(batch)}"
                    )
                feed = {name: _to_numpy(val) for name, val in zip(input_names, batch)}
            else:
                if len(input_names) != 1:
                    raise ValueError(
                        f"ONNX model expects {len(input_names)} inputs, got single tensor"
                    )
                feed = {input_names[0]: _to_numpy(batch)}
            outputs = sess.run(None, feed)
            return _flatten_outputs(outputs)

        return _run_onnx

    if not callable(artifact):
        raise TypeError(
            f"Evaluated candidate must be callable or onnx.ModelProto, got {type(artifact).__name__}"
        )

    def _run_torch(batch: Any) -> torch.Tensor:
        with torch.no_grad():
            if isinstance(batch, Mapping):
                out = artifact(**batch)
            elif isinstance(batch, tuple):
                out = artifact(*batch)
            else:
                out = artifact(batch)
        return _flatten_outputs(out)

    return _run_torch


def _evaluate_all(artifact: Any, batches: Sequence[Any]) -> torch.Tensor:
    runner = _make_runner(artifact)
    outputs = [runner(batch) for batch in batches]
    return torch.cat(outputs, dim=0)


def _check_tolerances(
    metrics: FidelityMetrics,
    tol: FidelityTolerances,
) -> str | None:
    """Return a semicolon-joined violation reason, or ``None`` if within tolerances."""
    reasons: list[str] = []
    if math.isnan(metrics.sqnr_db) or metrics.sqnr_db < tol.min_sqnr_db:
        reasons.append(f"sqnr_db={metrics.sqnr_db:.2f} < {tol.min_sqnr_db:.2f}")
    if not math.isfinite(metrics.max_abs_error) or metrics.max_abs_error > tol.max_abs_err:
        reasons.append(f"max_abs_err={metrics.max_abs_error:.3e} > {tol.max_abs_err:.3e}")
    if math.isnan(metrics.cosine_similarity) or metrics.cosine_similarity < tol.min_cosine:
        reasons.append(f"cosine_sim={metrics.cosine_similarity:.6f} < {tol.min_cosine:.6f}")
    if not reasons:
        return None
    return "; ".join(reasons)


def filter_frontier_by_fidelity(
    candidates: Sequence[Any],
    evaluator: Callable[[Any], Any] | None,
    calibration_inputs: Iterable[Any],
    *,
    tolerances: FidelityTolerances | None = None,
) -> tuple[list[Any], FidelityGateReport]:
    """Prune Pareto frontier candidates that violate numerical fidelity vs ``Option 0``.

    ``candidates[0]`` (``Option 0``) is kept unconditionally as the numerical
    baseline. Each candidate ``1..K-1`` is materialized via ``evaluator`` (or
    used directly when ``evaluator is None``) and evaluated on
    ``calibration_inputs``. Candidates violating ``tolerances`` are dropped and
    recorded as :class:`FidelityDropEvent` entries in the returned report.
    """
    if not candidates:
        raise ValueError("candidates must be non-empty")
    if evaluator is not None and not callable(evaluator):
        raise TypeError("evaluator must be callable or None")

    batches = list(calibration_inputs)
    if not batches:
        raise ValueError("calibration_inputs must be non-empty")

    tol = tolerances if tolerances is not None else FidelityTolerances()
    resolve = (lambda c: c) if evaluator is None else evaluator

    baseline_artifact = resolve(candidates[0])
    baseline_out = _evaluate_all(baseline_artifact, batches)

    kept: list[Any] = [candidates[0]]
    kept_indices: list[int] = [0]
    dropped_events: list[FidelityDropEvent] = []

    for idx in range(1, len(candidates)):
        try:
            cand_artifact = resolve(candidates[idx])
            cand_out = _evaluate_all(cand_artifact, batches)
        except Exception as exc:
            dropped_events.append(
                FidelityDropEvent(
                    candidate_idx=idx,
                    sqnr_db=float("-inf"),
                    max_abs_err=float("inf"),
                    cosine_sim=0.0,
                    reason=f"evaluation_error: {exc}",
                )
            )
            continue

        if cand_out.shape != baseline_out.shape:
            dropped_events.append(
                FidelityDropEvent(
                    candidate_idx=idx,
                    sqnr_db=float("-inf"),
                    max_abs_err=float("inf"),
                    cosine_sim=0.0,
                    reason=(
                        f"output_shape_mismatch: {tuple(cand_out.shape)} "
                        f"!= {tuple(baseline_out.shape)}"
                    ),
                )
            )
            continue

        metrics = FidelityMetrics.compute(baseline_out, cand_out)
        reason = _check_tolerances(metrics, tol)
        if reason is not None:
            dropped_events.append(
                FidelityDropEvent(
                    candidate_idx=idx,
                    sqnr_db=metrics.sqnr_db,
                    max_abs_err=metrics.max_abs_error,
                    cosine_sim=metrics.cosine_similarity,
                    reason=reason,
                )
            )
            continue

        kept.append(candidates[idx])
        kept_indices.append(idx)

    assert 1 <= len(kept) <= len(candidates)
    report = FidelityGateReport(
        kept_indices=tuple(kept_indices),
        dropped_events=tuple(dropped_events),
        frontier_size=len(candidates),
    )
    return kept, report
