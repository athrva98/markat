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
import operator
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
    "unroll_scan_regions",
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
        rewrite_id=event.rewrite_id,
        target_nodes=event.target_nodes,
        carried_lineage=event.carried_lineage,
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


def _concrete_shape(node: Any) -> tuple[int, ...] | None:
    """All-integer shape of ``node``, from ``markat_shape`` or export metadata."""
    if not isinstance(node, fx.Node):
        return None
    shape = node.meta.get("markat_shape")
    if not isinstance(shape, (tuple, list)) or not shape:
        tensor_meta = node.meta.get("tensor_meta")
        shape = getattr(tensor_meta, "shape", None) if tensor_meta is not None else None
        if not isinstance(shape, (tuple, list)) or not shape:
            value = node.meta.get("val")
            shape = value.shape if isinstance(value, torch.Tensor) else None
    if not isinstance(shape, (tuple, list)) or not shape:
        return None
    concrete: list[int] = []
    for dim in shape:
        if not isinstance(dim, int) or isinstance(dim, bool):
            return None
        concrete.append(dim)
    return tuple(concrete)


def _dtype(node: Any) -> torch.dtype | None:
    """Dtype of ``node``, from ``markat_dtype`` or export metadata."""
    if not isinstance(node, fx.Node):
        return None
    dtype = node.meta.get("markat_dtype")
    if isinstance(dtype, torch.dtype):
        return dtype
    tensor_meta = node.meta.get("tensor_meta")
    dtype = getattr(tensor_meta, "dtype", None) if tensor_meta is not None else None
    if isinstance(dtype, torch.dtype):
        return dtype
    value = node.meta.get("val")
    return value.dtype if isinstance(value, torch.Tensor) else None


def _leaf_list(value: Any) -> tuple[fx.Node, ...] | None:
    """A scan leaf pytree as a tuple of FX nodes, or ``None``."""
    if not isinstance(value, (tuple, list)):
        return None
    if not all(isinstance(item, fx.Node) for item in value):
        return None
    return tuple(value)


@dataclass(frozen=True)
class _ScanUnrollPlan:
    """A validated fixed-trip ``scan`` ready to be expanded into its body."""

    combine_name: str
    carry: fx.Node
    xs: fx.Node
    carry_shape: tuple[int, ...]
    carry_dtype: torch.dtype | None
    output_shape: tuple[int, ...]
    output_dtype: torch.dtype | None
    trip_count: int


def _plan_scan_unroll(
    gm: fx.GraphModule, node: fx.Node, max_trip: int
) -> _ScanUnrollPlan | None:
    """Validate every precondition for unrolling one ``scan`` node, or refuse."""
    if node.op != "call_function" or len(node.args) != 4:
        return None
    if node.kwargs:
        # ``scan`` normalizes ``dim``/``reverse`` before the op; a stray keyword
        # means the graph does not have the shape this pass understands.
        if set(node.kwargs) != {"reverse"} or node.kwargs["reverse"]:
            return None

    combine_operand = node.args[0]
    if not isinstance(combine_operand, fx.Node) or combine_operand.op != "get_attr":
        return None
    combine_name = str(combine_operand.target)
    try:
        combine = resolve_attr(gm, combine_name)
    except (AttributeError, KeyError, TypeError):
        return None
    combine_graph = getattr(combine, "graph", None)
    if not isinstance(combine_graph, fx.Graph):
        return None
    placeholders = [item for item in combine_graph.nodes if item.op == "placeholder"]
    if len(placeholders) != 2:
        # Free captured tensors would arrive as extra placeholders and their
        # scope cannot be reproduced by a plain ``call_module`` expansion.
        return None
    outputs = combine_graph.output_node().args[0]
    if not isinstance(outputs, (tuple, list)) or len(outputs) != 2:
        return None
    carry_out, output_out = outputs
    if not isinstance(carry_out, fx.Node) or not isinstance(output_out, fx.Node):
        return None

    init_leaves = _leaf_list(node.args[1])
    xs_leaves = _leaf_list(node.args[2])
    try:
        additional_count = len(node.args[3])
    except TypeError:
        return None
    if init_leaves is None or xs_leaves is None:
        return None
    if len(init_leaves) != 1 or len(xs_leaves) != 1 or additional_count != 0:
        return None
    carry, xs = init_leaves[0], xs_leaves[0]

    xs_shape = _concrete_shape(xs)
    if xs_shape is None:
        return None
    # ``torch.scan`` moves the scan axis to dim 0 before recording the op, so
    # the trip count is always the leading dimension of the lifted xs leaf.
    trip_count = xs_shape[0]
    if trip_count < 1 or trip_count > max_trip:
        return None

    carry_shape = _concrete_shape(carry_out)
    output_shape = _concrete_shape(output_out)
    if carry_shape is None or output_shape is None:
        return None

    for user in node.users:
        if (
            user.op != "call_function"
            or user.target is not operator.getitem
            or len(user.args) != 2
            or user.args[0] is not node
            or user.kwargs
            or not isinstance(user.args[1], int)
            or isinstance(user.args[1], bool)
            or user.args[1] not in (0, 1)
        ):
            return None
    if not node.users:
        return None

    return _ScanUnrollPlan(
        combine_name=combine_name,
        carry=carry,
        xs=xs,
        carry_shape=carry_shape,
        carry_dtype=_dtype(carry_out),
        output_shape=output_shape,
        output_dtype=_dtype(output_out),
        trip_count=trip_count,
    )


def _unroll_one_scan(gm: fx.GraphModule, node: fx.Node, plan: _ScanUnrollPlan) -> RewriteEvent:
    """Expand ``node`` into selects, ``call_module`` steps, and one stack."""
    graph = gm.graph
    users: dict[int, list[fx.Node]] = {0: [], 1: []}
    for user in node.users:
        users[int(user.args[1])].append(user)

    xs_shape = _concrete_shape(plan.xs)
    assert xs_shape is not None  # validated by _plan_scan_unroll
    xs_dtype = _dtype(plan.xs)

    with graph.inserting_before(node):
        carry = plan.carry
        stacked_outputs: list[fx.Node] = []
        for step in range(plan.trip_count):
            slice_node = graph.call_function(torch.select, (plan.xs, 0, step))
            slice_node.meta["markat_shape"] = xs_shape[1:]
            if xs_dtype is not None:
                slice_node.meta["markat_dtype"] = xs_dtype
            slice_node.meta["is_static_const"] = False

            step_call = graph.call_module(plan.combine_name, (carry, slice_node))
            step_call.meta["is_static_const"] = False

            next_carry = graph.call_function(operator.getitem, (step_call, 0))
            next_carry.meta["markat_shape"] = plan.carry_shape
            if plan.carry_dtype is not None:
                next_carry.meta["markat_dtype"] = plan.carry_dtype
            next_carry.meta["is_static_const"] = False

            step_output = graph.call_function(operator.getitem, (step_call, 1))
            step_output.meta["markat_shape"] = plan.output_shape
            if plan.output_dtype is not None:
                step_output.meta["markat_dtype"] = plan.output_dtype
            step_output.meta["is_static_const"] = False

            carry = next_carry
            stacked_outputs.append(step_output)

        stacked = graph.call_function(torch.stack, (stacked_outputs, 0))
        stacked.meta["markat_shape"] = (plan.trip_count,) + plan.output_shape
        if plan.output_dtype is not None:
            stacked.meta["markat_dtype"] = plan.output_dtype
        stacked.meta["is_static_const"] = False

    for index, replacement in ((0, carry), (1, stacked)):
        for user in users[index]:
            user.replace_all_uses_with(replacement)
            graph.erase_node(user)
    graph.erase_node(node)

    graph.eliminate_dead_code()
    graph.lint()
    gm.recompile()
    return RewriteEvent(
        phase="scan_unrolling",
        rule_name="fixed_trip_scan_unroll",
        description=(
            f"Unrolled scan at {node.name}: {plan.trip_count} step(s) of "
            f"{plan.combine_name} along xs dim 0"
        ),
        nodes_before=1,
        nodes_after=plan.trip_count,
    )


def unroll_scan_regions(
    gm: fx.GraphModule, *, max_trip: int = 20
) -> list[RewriteEvent]:
    """Statically unroll bounded top-level ``scan`` regions on ``gm``.

    Each unrolled scan is replaced by one ``torch.select`` per step, a call to
    its combine ``GraphModule``, a split of the two outputs, and a
    ``torch.stack`` of the per-step outputs along dim 0. Only the scan node's
    ``getitem(..., 0)``/``getitem(..., 1)`` users are rewired (to the final
    carry and the stacked output); any other use pattern makes that scan refuse
    to unroll. Refused scans, including symbolic or missing shapes, multiple
    init/xs leaves, additional inputs, a reverse flag, or a trip count outside
    ``1 <= K <= max_trip``, are left untouched.
    """
    events: list[RewriteEvent] = []
    graph = getattr(gm, "graph", None)
    if not isinstance(graph, fx.Graph):
        # ``export_onnx`` also accepts plain ``nn.Module`` objects; they have no
        # FX graph to expand before ``torch.onnx.export`` traces them.
        return events
    for node in list(graph.nodes):
        if _region_kind(node) != "scan":
            continue
        plan = _plan_scan_unroll(gm, node, max_trip)
        if plan is None:
            continue
        events.append(_unroll_one_scan(gm, node, plan))
    return events
