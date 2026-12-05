# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Per-node provenance lineage for every graph rewrite and quantization decision.

Every node in a freshly ingested graph receives ``node.meta["markat_lineage"]``:
its original PyTorch module or operator identity, the source file/line recorded
by ``fx``/``torch.export`` when available, and an ordered list of the rewrites
that reached it. Passes attach the surviving and erased node names to their
:class:`~markat.report.RewriteEvent`; the simplifier then folds those events
into the lineage after every phase.

The lineage stores only Python strings, so it costs no tensor storage and no
copies. Erased-node history is propagated into the surviving node, so a
horizontal fusion or e-graph splice never loses where a node came from.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any, Iterable, Mapping
import weakref

import torch.fx as fx

from markat.config import QuantScheme

__all__ = [
    "LayerQuantDecision",
    "NodeLineage",
    "RewriteKeyAllocator",
    "RewriteRecord",
    "append_rewrite",
    "next_rewrite_key",
    "record_quantization_decisions",
    "record_rewrites_from_events",
    "seed_lineage",
]

#: ``node.meta`` key holding the :class:`NodeLineage` object.
LINEAGE_META = "markat_lineage"
#: ``gm.meta`` key holding the shared :class:`RewriteKeyAllocator`.
ALLOCATOR_META = "markat_rewrite_key_allocator"
#: ``gm.meta`` key holding the ordered applied rewrite identifiers.
APPLIED_ITEMS_META = "markat_applied_items"

_STACK_TRACE_RE = re.compile(r'File "([^"]+)", line (\d+)')
#: Allocators for plain modules passed directly to a pass (no ``GraphModule.meta``).
_FALLBACK_ALLOCATORS: "weakref.WeakKeyDictionary[Any, RewriteKeyAllocator]" = (
    weakref.WeakKeyDictionary()
)


@dataclass(frozen=True)
class RewriteRecord:
    """One transformation that reached a node."""

    rewrite_id: str
    phase: str
    rule_name: str
    detail: str


@dataclass(frozen=True)
class LayerQuantDecision(RewriteRecord):
    """A per-layer quantization assignment recorded in a node's lineage."""

    scheme: QuantScheme = QuantScheme.FP32
    bytes_before: int = 0
    bytes_after: int = 0


@dataclass
class NodeLineage:
    """Provenance for one FX node."""

    origin_module: str
    source: str | None = None
    rewrites: list[RewriteRecord] = field(default_factory=list)


class RewriteKeyAllocator:
    """Allocate stable ``phase:rule:index`` keys across repeated pass calls.

    The counter is per ``(phase, rule_name)`` pair and increments whenever a
    pass reaches a candidate rewrite, including candidates that a bisect
    selection disables. That keeps later keys unchanged between the full run
    and a partially disabled run.
    """

    def __init__(self) -> None:
        self._counts: dict[tuple[str, str], int] = {}

    def next_key(self, phase: str, rule_name: str) -> str:
        index = self._counts.get((phase, rule_name), 0)
        self._counts[(phase, rule_name)] = index + 1
        return f"{phase}:{rule_name}:{index}"


def _origin(node: fx.Node) -> str:
    """Human-stable origin identity for ``node``."""
    if node.op == "call_module":
        return str(node.target)
    if node.op in ("call_function", "call_method"):
        target = getattr(node.target, "__name__", None)
        return f"{node.op}:{target if target is not None else node.target}"
    if node.op == "get_attr":
        return f"get_attr:{node.target}"
    if node.op == "placeholder":
        return f"placeholder:{node.name}"
    if node.op == "output":
        return "output"
    return f"{node.op}:{getattr(node, 'name', node.op)}"  # pragma: no cover - FX node kinds are fixed


def _source_from_meta(meta: Mapping[str, Any]) -> str | None:
    """Extract ``file:line`` from ``node.meta["stack_trace"]`` when recorded."""
    trace = meta.get("stack_trace")
    if not isinstance(trace, str) or not trace.strip():
        return None
    match = _STACK_TRACE_RE.search(trace)
    if match is not None:
        return f"{match.group(1)}:{match.group(2)}"
    first = next((line.strip() for line in trace.splitlines() if line.strip()), None)
    return first


def _node_by_name(gm: fx.GraphModule, name: str) -> fx.Node | None:
    for node in gm.graph.nodes:
        if node.name == name:
            return node
    return None


def _lineage_for(
    node: fx.Node,
    *,
    carried: Iterable[NodeLineage] = (),
) -> NodeLineage:
    """Return (and install, if missing) the lineage object for ``node``."""
    lineage = node.meta.get(LINEAGE_META)
    if isinstance(lineage, NodeLineage):
        return lineage
    carried_list = list(carried)
    if carried_list:
        lineage = NodeLineage(
            origin_module=carried_list[0].origin_module,
            source=carried_list[0].source,
        )
    else:
        lineage = NodeLineage(origin_module=_origin(node), source=_source_from_meta(node.meta))
    node.meta[LINEAGE_META] = lineage
    return lineage


def seed_lineage(
    gm: fx.GraphModule,
    allocator: RewriteKeyAllocator | None = None,
) -> None:
    """Seed ``node.meta["markat_lineage"]`` for every node in ``gm``."""
    gm.meta[ALLOCATOR_META] = allocator if allocator is not None else RewriteKeyAllocator()
    gm.meta[APPLIED_ITEMS_META] = []
    for node in gm.graph.nodes:
        node.meta[LINEAGE_META] = NodeLineage(
            origin_module=_origin(node),
            source=_source_from_meta(node.meta),
        )


def next_rewrite_key(gm: fx.GraphModule, phase: str, rule_name: str) -> str:
    """Allocate the next stable rewrite key for ``gm``.

    The allocator lives on ``gm.meta`` so repeated calls to the same pass (and
    nested region passes sharing a parent allocator) keep distinct, stable
    indices.
    """
    meta = getattr(gm, "meta", None)
    if isinstance(meta, dict):
        allocator = meta.get(ALLOCATOR_META)
        if not isinstance(allocator, RewriteKeyAllocator):
            allocator = RewriteKeyAllocator()
            meta[ALLOCATOR_META] = allocator
        return allocator.next_key(phase, rule_name)
    # Plain ``nn.Module`` callers (unit tests and standalone pass use) have no
    # ``meta`` dictionary. Keep stable counters without mutating the module.
    try:
        allocator = _FALLBACK_ALLOCATORS.get(gm)
        if allocator is None:
            allocator = RewriteKeyAllocator()
            _FALLBACK_ALLOCATORS[gm] = allocator
    except TypeError:  # pragma: no cover - unhashable custom modules are rare
        allocator = RewriteKeyAllocator()
    return allocator.next_key(phase, rule_name)


def append_rewrite(
    node_or_name: fx.Node | NodeLineage | str,
    record: RewriteRecord,
    gm: fx.GraphModule | None = None,
) -> None:
    """Append ``record`` to the lineage of a node, node name, or lineage."""
    if isinstance(node_or_name, NodeLineage):
        if record not in node_or_name.rewrites:
            node_or_name.rewrites.append(record)
        return
    if isinstance(node_or_name, fx.Node):
        node = node_or_name
    elif isinstance(node_or_name, str):
        if gm is None:
            raise ValueError("append_rewrite requires gm when given a node name")
        node = _node_by_name(gm, node_or_name)
        if node is None:
            return
    else:
        raise TypeError(f"append_rewrite expected fx.Node, NodeLineage, or str; got {type(node_or_name)!r}")
    lineage = _lineage_for(node)
    if record not in lineage.rewrites:
        lineage.rewrites.append(record)


def record_rewrites_from_events(gm: fx.GraphModule, events: Iterable[Any]) -> None:
    """Fold every pass event into the lineage of the nodes it touched.

    Events created by bisect-aware passes carry a stable ``rewrite_id`` and are
    also added to ``gm.meta[APPLIED_ITEMS_META]`` so a metric callback can see
    exactly which transformations ran. Erased nodes' records are prepended to
    the surviving node's history, preserving the complete chain.
    """
    applied: list[str] = gm.meta.setdefault(APPLIED_ITEMS_META, [])
    for event in events:
        rewrite_id = str(getattr(event, "rewrite_id", "") or "")
        phase = str(getattr(event, "phase", "unknown"))
        rule_name = str(getattr(event, "rule_name", "unknown"))
        description = str(getattr(event, "description", ""))
        record = RewriteRecord(
            rewrite_id=rewrite_id or f"{phase}:{rule_name}",
            phase=phase,
            rule_name=rule_name,
            detail=description,
        )
        if rewrite_id and rewrite_id not in applied:
            applied.append(rewrite_id)

        target_names = tuple(getattr(event, "target_nodes", ()) or ())
        carried_raw = tuple(getattr(event, "carried_lineage", ()) or ())
        carried = tuple(item for item in carried_raw if isinstance(item, NodeLineage))
        # Region events were already folded into the nested GraphModule's own
        # lineage by ``_simplify_region``; their node names belong to that graph.
        if not target_names or description.startswith("[region "):
            continue
        names = {node.name: node for node in gm.graph.nodes}
        for name in target_names:
            node = names.get(name)
            if node is None:
                continue
            lineage = _lineage_for(node, carried=carried)
            for old in carried:
                for prior in old.rewrites:
                    if prior not in lineage.rewrites:
                        lineage.rewrites.insert(0, prior)
            if record not in lineage.rewrites:
                lineage.rewrites.append(record)


def record_quantization_decisions(
    gm: fx.GraphModule,
    quantization_map: Mapping[str, Any],
    applied_items: Iterable[str] | None = None,
) -> None:
    """Record one :class:`LayerQuantDecision` per quantized layer.

    ``quantization_map`` is the simplifier's ``report.quantization_map``.
    Entries left at FP32 are not transformations and produce no record.
    """
    applied = (
        applied_items
        if applied_items is not None
        else gm.meta.get(APPLIED_ITEMS_META, ())
    )
    for name, decision in quantization_map.items():
        scheme = getattr(decision, "scheme", QuantScheme.FP32)
        if not isinstance(scheme, QuantScheme):
            try:
                scheme = QuantScheme(str(scheme))
            except ValueError:  # pragma: no cover - defensive for custom decisions
                scheme = QuantScheme.FP32
        if scheme == QuantScheme.FP32:
            continue
        key = f"quant:{name}"
        if key not in applied:
            continue
        record = LayerQuantDecision(
            rewrite_id=key,
            phase="quantization",
            rule_name="layer_quant_decision",
            detail=(
                f"{name} -> {getattr(scheme, 'value', scheme)} "
                f"({getattr(decision, 'original_bytes', 0)} -> "
                f"{getattr(decision, 'quantized_bytes', 0)} bytes)"
            ),
            scheme=scheme,
            bytes_before=int(getattr(decision, "original_bytes", 0)),
            bytes_after=int(getattr(decision, "quantized_bytes", 0)),
        )
        names = {
            node.name
            for node in gm.graph.nodes
            if node.op == "call_module" and str(node.target) == name
        }
        for node_name in names:
            append_rewrite(node_name, record, gm=gm)
