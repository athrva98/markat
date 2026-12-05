# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Discover and rewrite higher-order control-flow regions in FX graphs (ticket MKT-104).

``torch.export`` represents ``torch.cond``, ``torch.ops.higher_order.scan`` and
``torch.ops.higher_order.while_loop`` as ordinary ``call_function`` nodes whose
branch/body programs are separate ``GraphModule`` submodules referenced through
``get_attr`` nodes. A pass that only walks the outer graph therefore never sees
the arithmetic inside those branches.

This module supplies the small structural layer needed by the simplifier:

* :func:`discover_regions` finds the higher-order nodes on a graph and resolves
  their nested ``GraphModule`` attributes (skipping anything that does not
  resolve to a module with a graph);
* :func:`transform_regions` applies a caller-supplied transform to each nested
  graph and, when requested, recurses into regions nested inside it.

The outer higher-order node's operands are never rewritten. Captured tensors the
exported program lifted into the region's operand list stay explicit operands
of the outer node, so their scope and aliasing are preserved. Unrolling a
``scan`` or lowering a region to a backend-specific form is intentionally out of
scope here; this layer only reports what it simplified.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from typing import Any

import torch
import torch.fx as fx
import torch.nn as nn

from markat.frontend.metadata import resolve_attr
from markat.report import RewriteEvent

__all__ = [
    "Region",
    "describe_regions",
    "discover_regions",
    "transform_regions",
]

#: Higher-order op names understood by the region layer.
_REGION_KINDS = frozenset({"cond", "scan", "while_loop"})


def _higher_order_op(name: str) -> Any | None:
    """Resolve ``torch.ops.higher_order.<name>`` defensively, or ``None``."""
    return getattr(getattr(torch.ops, "higher_order", None), name, None)


def _region_kind(node: fx.Node) -> str | None:
    """Return the higher-order kind of ``node``, or ``None``.

    Matching is deliberately tolerant: a target is recognized by object
    identity against ``torch.ops.higher_order``, by its exported string form
    (``"torch.ops.higher_order.cond"``), and by an exact bare ``str(target)``
    (``"cond"``/``"scan"``/``"while_loop"``) for synthetic or wrapped ops.
    Plain Python callables are not matched by ``__name__`` alone, so a user
    function called ``scan`` is not mistaken for a control-flow region.
    """
    if node.op != "call_function":
        return None
    target = node.target
    for name in _REGION_KINDS:
        op = _higher_order_op(name)
        if op is not None and target is op:
            return name
    text = str(target)
    if text in _REGION_KINDS:
        return text
    if text.startswith("torch.ops.higher_order."):
        candidate = text.rsplit(".", 1)[-1]
        if candidate in _REGION_KINDS:
            return candidate
    return None


@dataclass(frozen=True)
class Region:
    """A higher-order control-flow node and its resolved nested programs."""

    node: fx.Node
    kind: str
    subgraphs: tuple[tuple[str, fx.GraphModule], ...]

    @property
    def names(self) -> tuple[str, ...]:
        """Attribute names of the resolved nested programs, in argument order."""
        return tuple(name for name, _ in self.subgraphs)

    @property
    def modules(self) -> tuple[fx.GraphModule, ...]:
        """Resolved nested programs, in argument order."""
        return tuple(module for _, module in self.subgraphs)


def _walk_operands(value: Any) -> Iterator[Any]:
    """Yield every leaf operand in ``value`` (dict/list/tuple aware)."""
    if isinstance(value, dict):
        for key in sorted(value, key=str):
            yield from _walk_operands(value[key])
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _walk_operands(item)
    else:
        yield value


def _resolve_subgraph(
    gm: fx.GraphModule, value: Any, index: int
) -> tuple[str, fx.GraphModule] | None:
    """Resolve one operand to ``(name, GraphModule)``, or ``None``."""
    if isinstance(value, fx.Node):
        if value.op != "get_attr":
            return None
        name = str(value.target)
        try:
            resolved = resolve_attr(gm, name)
        except (AttributeError, KeyError, TypeError):
            return None
    elif isinstance(value, nn.Module):
        name = f"direct_{index}"
        resolved = value
    else:
        return None

    if isinstance(resolved, fx.GraphModule):
        return name, resolved
    graph = getattr(resolved, "graph", None)
    if isinstance(resolved, nn.Module) and isinstance(graph, fx.Graph):
        # A module with an FX graph is enough; it need not be the concrete
        # GraphModule subclass (export wrappers and custom subclasses exist).
        return name, resolved  # type: ignore[return-value]
    return None


def discover_regions(gm: fx.GraphModule) -> list[Region]:
    """Return every higher-order region on ``gm`` with resolvable submodules.

    A region whose branch/body attributes are missing, ``None``, tensors, or
    plain modules without an FX graph is skipped instead of raising, so a
    partially lowered or hand-built graph remains inspectable.
    """
    regions: list[Region] = []
    for node in gm.graph.nodes:
        kind = _region_kind(node)
        if kind is None:
            continue
        subgraphs: list[tuple[str, fx.GraphModule]] = []
        seen: set[int] = set()
        for index, value in enumerate(_walk_operands((node.args, node.kwargs))):
            resolved = _resolve_subgraph(gm, value, index)
            if resolved is None or id(resolved[1]) in seen:
                continue
            seen.add(id(resolved[1]))
            subgraphs.append(resolved)
        if subgraphs:
            regions.append(Region(node=node, kind=kind, subgraphs=tuple(subgraphs)))
    return regions


def describe_regions(gm: fx.GraphModule) -> list[str]:
    """Human-readable one-line description of every region on ``gm``."""
    return [
        f"{region.kind}({', '.join(region.names)})"
        for region in discover_regions(gm)
    ]


def _qualify(event: RewriteEvent, region: Region, name: str) -> RewriteEvent:
    """Tag a nested rewrite with its region kind and attribute name."""
    return RewriteEvent(
        phase=event.phase,
        rule_name=event.rule_name,
        description=f"[region {region.kind} {name}] {event.description}",
        nodes_before=event.nodes_before,
        nodes_after=event.nodes_after,
        flops_delta=event.flops_delta,
        bytes_delta=event.bytes_delta,
    )


def transform_regions(
    gm: fx.GraphModule,
    transform: Callable[[fx.GraphModule], Iterable[RewriteEvent] | None],
    *,
    recursive: bool = True,
    _seen: set[int] | None = None,
) -> list[RewriteEvent]:
    """Apply ``transform`` to every nested region program on ``gm``.

    ``transform`` receives a nested ``fx.GraphModule`` and may mutate it in
    place. It may return a list of :class:`RewriteEvent` entries or ``None``.
    Returned events are re-emitted with a ``[region <kind> <name>]`` prefix so
    the report attributes them to the nested program that produced them.

    A nested graph is recompiled after every transform call, so a transform
    that retargets a node or changes its args/kwargs without changing the node
    set cannot leave stale generated code. With ``recursive=True`` the same
    transform is then applied to regions nested inside that program. Shared
    modules are visited once, which also makes a cyclic attribute layout safe.
    """
    seen = set() if _seen is None else _seen
    if id(gm) in seen:
        return []
    seen.add(id(gm))

    events: list[RewriteEvent] = []
    for region in discover_regions(gm):
        for name, subgraph in region.subgraphs:
            produced = transform(subgraph)
            if produced is not None:
                events.extend(_qualify(event, region, name) for event in produced)
            # Refresh the generated code unconditionally: a transform may
            # retarget a node or change its args/kwargs without changing the
            # node set, and returning None must not leave stale code behind.
            subgraph.recompile()
            if recursive:
                events.extend(
                    transform_regions(subgraph, transform, recursive=True, _seen=seen)
                )
    return events
