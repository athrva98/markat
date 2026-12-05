# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Automatic fault isolation over the ordered Markat transformation pipeline.

``bisect_regression`` runs the full pipeline once, collects every disableable
graph rewrite and every non-FP32 quantization decision in execution order, then
binary-searches the item list. A subset is evaluated by replaying the pipeline
from scratch with every graph rewrite outside the subset disabled and every
quantization assignment outside the subset forced back to FP32.

The full reference run is counted as one evaluation. The default budget is
``ceil(log2(N)) + 2`` evaluations, and a binary search over halves costs
``ceil(log2(N))`` further evaluations, leaving at most one evaluation to confirm
the final singleton. For ``N == 64`` that is ``1 + 6 + 1 == 8``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Sequence

import torch
import torch.fx as fx
import torch.nn as nn

from markat.config import QuantScheme, SimplificationConfig
from markat.report import SimplificationReport
from markat.simplifier import MarkatSimplifier

__all__ = ["BisectResult", "BisectSelection", "bisect_regression"]


@dataclass
class BisectSelection:
    """Selective replay mask threaded into :meth:`MarkatSimplifier.simplify`."""

    skip_rewrites: set[str] = field(default_factory=set)
    force_fp32_layers: set[str] = field(default_factory=set)


@dataclass
class BisectResult:
    """Outcome of a fault-isolation search."""

    culprit: str | None
    evaluations_used: int
    items_total: int
    history: list[tuple[int, float, bool]]
    message: str


@dataclass(frozen=True)
class _Item:
    key: str
    description: str
    kind: str
    payload: str


def _collect_items(report: SimplificationReport) -> list[_Item]:
    """Ordered disableable items: graph rewrites first, then quantized layers."""
    items: list[_Item] = []
    seen: set[str] = set()
    for event in report.rewrites:
        key = getattr(event, "rewrite_id", "")
        if not key or key in seen:
            continue
        seen.add(key)
        items.append(_Item(key=key, description=event.description, kind="rewrite", payload=key))
    for name, decision in report.quantization_map.items():
        if decision.scheme == QuantScheme.FP32:
            continue
        key = f"quant:{name}"
        if key in seen:
            continue
        seen.add(key)
        description = f"{name} ({decision.module_type}) -> {decision.scheme.value}"
        items.append(_Item(key=key, description=description, kind="quant", payload=name))
    return items


def _safe_value(value: Any) -> float:
    """Coerce an evaluation result, mapping NaN to a violating -inf."""
    result = float(value)
    return -math.inf if math.isnan(result) else result


def bisect_regression(
    model: nn.Module | fx.GraphModule | torch.export.ExportedProgram | torch.jit.ScriptModule,
    eval_fn: Any,
    threshold: float,
    config: SimplificationConfig | None = None,
    example_inputs: Any = None,
    calibration_data: Sequence[Any] | None = None,
    *,
    max_evaluations: int | None = None,
    dynamic_shapes: Any | None = None,
) -> BisectResult:
    """Find the single pipeline item responsible for a metric violation.

    ``eval_fn(compiled_gm) -> float`` returns a higher-is-better score (for
    example SQNR in dB). A score below ``threshold`` is a violation. The model
    is recompiled from scratch for every subset, so the callback always sees a
    fresh ``GraphModule``; ``gm.meta["markat_applied_items"]`` lists the subset
    that was actually applied.
    """
    cfg = config if config is not None else SimplificationConfig()
    selection_all = BisectSelection()
    full_gm, full_report = MarkatSimplifier(config=cfg).simplify(
        model,
        example_inputs=example_inputs,
        calibration_data=calibration_data,
        dynamic_shapes=dynamic_shapes,
        bisect_selection=selection_all,
    )
    items = _collect_items(full_report)
    full_value = _safe_value(eval_fn(full_gm))
    full_violated = full_value < threshold
    history: list[tuple[int, float, bool]] = [
        (len(items), full_value, full_violated)
    ]
    evaluations = 1
    total = len(items)

    if not full_violated:
        return BisectResult(
            culprit=None,
            evaluations_used=evaluations,
            items_total=total,
            history=history,
            message=(
                f"Full pipeline scored {full_value:.6g}, which does not violate "
                f"the threshold {threshold:.6g}."
            ),
        )
    if total == 0:
        return BisectResult(
            culprit=None,
            evaluations_used=evaluations,
            items_total=0,
            history=history,
            message=(
                "Pipeline violates the threshold but recorded no disableable "
                "graph rewrite or quantized layer to bisect."
            ),
        )

    budget = (
        max_evaluations
        if max_evaluations is not None
        else int(math.ceil(math.log2(total))) + 2
    )

    def _evaluate_subset(indices: Sequence[int]) -> tuple[float, bool, set[int]]:
        enabled = set(indices)
        skip = {
            item.key
            for idx, item in enumerate(items)
            if item.kind == "rewrite" and idx not in enabled
        }
        force = {
            item.payload
            for idx, item in enumerate(items)
            if item.kind == "quant" and idx not in enabled
        }
        subset_gm, _ = MarkatSimplifier(config=cfg).simplify(
            model,
            example_inputs=example_inputs,
            calibration_data=calibration_data,
            dynamic_shapes=dynamic_shapes,
            bisect_selection=BisectSelection(skip_rewrites=skip, force_fp32_layers=force),
        )
        value = _safe_value(eval_fn(subset_gm))
        return value, value < threshold, enabled

    candidates = list(range(total))
    last_enabled: set[int] = set(range(total))
    last_value = full_value
    while len(candidates) > 1:
        if evaluations >= budget:
            break
        midpoint = len(candidates) // 2
        left = candidates[:midpoint]
        value, violated, enabled = _evaluate_subset(left)
        evaluations += 1
        history.append((len(left), value, violated))
        last_enabled = enabled
        last_value = value
        candidates = left if violated else candidates[midpoint:]

    if len(candidates) > 1:
        return BisectResult(
            culprit=None,
            evaluations_used=evaluations,
            items_total=total,
            history=history,
            message=(
                f"Evaluation budget of {budget} was exhausted before isolating a "
                f"single item ({len(candidates)} candidates remain)."
            ),
        )

    culprit_index = candidates[0]
    culprit = items[culprit_index]
    confirmed = last_enabled == {culprit_index}
    if not confirmed and evaluations < budget:
        value, violated, enabled = _evaluate_subset([culprit_index])
        evaluations += 1
        history.append((1, value, violated))
        last_enabled = enabled
        last_value = value
        confirmed = True
        if not violated:
            return BisectResult(
                culprit=None,
                evaluations_used=evaluations,
                items_total=total,
                history=history,
                message=(
                    "No single transformation item reproduces the violation; the "
                    "metric may be non-monotonic or require several items."
                ),
            )

    if confirmed:
        evidence = f"value {last_value:.6g} < {threshold:.6g}"
    else:
        evidence = "confirmation skipped: evaluation budget exhausted"
    culprit_text = f"{culprit.key} :: {culprit.description}"
    return BisectResult(
        culprit=culprit_text,
        evaluations_used=evaluations,
        items_total=total,
        history=history,
        message=(
            f"Full pipeline violated the threshold; isolated {culprit.key} in "
            f"{evaluations} evaluation(s) (item {culprit_index + 1} of {total}, "
            f"{evidence})."
        ),
    )
