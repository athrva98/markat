# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Canonicalize FX graphs into registry-recognizable ``call_function`` nodes (ticket MKT-101).

``torch.fx.symbolic_trace`` records tensor layout methods as ``call_method``
nodes (``x.view(...)``, ``x.transpose(...)``, ...), while ``torch.export``
records the equivalent ``call_function`` nodes (``torch.reshape``,
``torch.transpose``, ...). :func:`canonicalize_graph` normalizes the method
spellings onto their functional targets so downstream passes and the cost
model see one canonical node sequence regardless of the frontend.

Normalization rules in this slice:

- ``view``/``reshape`` -> ``torch.reshape`` with a tuple shape, accepting both
  ``x.view(2, 16)`` and ``x.view((2, 16))``.
- ``transpose`` -> ``torch.transpose``, accepting positional and
  ``dim0=``/``dim1=`` keyword spellings.
- ``permute`` -> ``torch.permute``, accepting ``x.permute(0, 2, 1)`` and
  ``x.permute((0, 2, 1))``.
- ``flatten`` -> ``torch.flatten``, accepting omitted and explicit
  positional/keyword ``start_dim``/``end_dim`` arguments.
- ``detach`` is an inference no-op: all uses are rewired to its input and the
  node is erased.

Negative transpose/permute/flatten dimensions are rewritten to positive
indices using the input node's ``markat_shape`` rank. When the rank is unknown
or the normalized index is out of range, that node is left unchanged rather
than rewritten with an index whose meaning cannot be verified.

Deliberate slice limits: ``split``, ``chunk``, ``contiguous``, and ``clone``
are not handled yet, ATen overloads are not registered, and no cross-frontend
export/TorchScript equality is attempted.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
import torch.fx as fx

from markat.report import RewriteEvent

__all__ = ["canonicalize_graph"]

#: Accepted ``transpose`` keyword spellings.
_TRANSPOSE_KWARGS = frozenset({"dim0", "dim1"})
#: Accepted ``flatten`` keyword spellings.
_FLATTEN_KWARGS = frozenset({"start_dim", "end_dim"})


def _node_rank(node: fx.Node) -> int | None:
    """Rank of ``node`` from its propagated ``markat_shape``, or ``None``."""
    shape = node.meta.get("markat_shape")
    if isinstance(shape, (tuple, list)):
        return len(shape)
    return None


def _normalize_dim(dim: Any, rank: int | None) -> int | None:
    """Resolve ``dim`` to a positive index given ``rank``, or ``None`` if unsafe.

    Non-negative indices are returned unchanged when the rank is unknown (no
    normalization is needed) and range-checked when it is known. Negative
    indices require a known rank; a normalized index outside ``[0, rank)`` is
    rejected so the caller can leave the node untouched.
    """
    if not isinstance(dim, int) or isinstance(dim, bool):
        return None
    if rank is None:
        return dim if dim >= 0 else None
    normalized = dim + rank if dim < 0 else dim
    if normalized < 0 or normalized >= rank:
        return None
    return normalized


def _reshape_plan(node: fx.Node) -> tuple[Any, Any] | None:
    """``(input, shape)`` for a ``view``/``reshape`` node, or ``None``."""
    if node.kwargs:
        # ``view``/``reshape`` take no keywords; dropping them would change
        # the call's meaning, so leave such a node untouched.
        return None
    args = node.args
    if len(args) < 2:
        return None
    inp = args[0]
    if len(args) >= 3:
        return inp, tuple(args[1:])
    shape = args[1]
    if isinstance(shape, (tuple, list)):
        return inp, tuple(shape)
    if isinstance(shape, fx.Node):
        # A traced shape container (e.g. ``x.view(dynamic_shape)``); pass it
        # through untouched instead of wrapping it in a one-element tuple.
        return inp, shape
    # A single scalar shape argument (``x.view(-1)``) still needs the tuple
    # form ``torch.reshape`` requires.
    return inp, (shape,)


def _transpose_plan(node: fx.Node) -> tuple[Any, int, int] | None:
    """``(input, dim0, dim1)`` for a ``transpose`` node, or ``None``."""
    if not node.args:
        # A malformed call_method without a receiver has no input to read.
        return None
    if set(node.kwargs) - _TRANSPOSE_KWARGS:
        return None
    positional = list(node.args[1:])
    if len(positional) > 2:
        return None
    # Reject a parameter supplied both positionally and by keyword.
    for name in ("dim0", "dim1")[: len(positional)]:
        if name in node.kwargs:
            return None
    try:
        dim0 = positional[0] if positional else node.kwargs["dim0"]
        dim1 = positional[1] if len(positional) > 1 else node.kwargs["dim1"]
    except KeyError:
        return None
    rank = _node_rank(node.args[0]) if isinstance(node.args[0], fx.Node) else None
    norm0 = _normalize_dim(dim0, rank)
    norm1 = _normalize_dim(dim1, rank)
    if norm0 is None or norm1 is None:
        return None
    return node.args[0], norm0, norm1


def _permute_plan(node: fx.Node) -> tuple[Any, tuple[int, ...]] | None:
    """``(input, dims)`` for a ``permute`` node, or ``None``."""
    if node.kwargs:
        return None
    args = node.args
    if len(args) < 2:
        return None
    raw_dims = args[1] if len(args) == 2 and isinstance(args[1], (tuple, list)) else args[1:]
    dims = tuple(raw_dims)
    if not dims:
        return None
    rank = _node_rank(args[0]) if isinstance(args[0], fx.Node) else None
    normalized: list[int] = []
    for dim in dims:
        norm = _normalize_dim(dim, rank)
        if norm is None:
            return None
        normalized.append(norm)
    return args[0], tuple(normalized)


def _flatten_plan(node: fx.Node) -> tuple[Any, int, int] | None:
    """``(input, start_dim, end_dim)`` for a ``flatten`` node, or ``None``."""
    if not node.args:
        # A malformed call_method without a receiver has no input to read.
        return None
    if set(node.kwargs) - _FLATTEN_KWARGS:
        return None
    positional = list(node.args[1:])
    if len(positional) > 2:
        return None
    for name in ("start_dim", "end_dim")[: len(positional)]:
        if name in node.kwargs:
            return None
    start = positional[0] if positional else node.kwargs.get("start_dim", 0)
    end = positional[1] if len(positional) > 1 else node.kwargs.get("end_dim", -1)
    rank = _node_rank(node.args[0]) if isinstance(node.args[0], fx.Node) else None
    norm_start = _normalize_dim(start, rank)
    norm_end = _normalize_dim(end, rank)
    if norm_start is None or norm_end is None:
        return None
    return node.args[0], norm_start, norm_end


def _replace_with_call(
    graph: fx.Graph,
    node: fx.Node,
    target: Any,
    args: Sequence[Any],
    rule_name: str,
) -> RewriteEvent:
    """Insert ``target(*args)`` before ``node``, rewire uses, and erase ``node``."""
    with graph.inserting_before(node):
        replacement = graph.call_function(target, tuple(args))
    replacement.meta.update(node.meta)
    node.replace_all_uses_with(replacement)
    description = f"{node.target} -> {target.__name__} at node {node.name}"
    graph.erase_node(node)
    return RewriteEvent(
        phase="canonicalize",
        rule_name=rule_name,
        description=description,
        nodes_before=1,
        nodes_after=1,
    )


def _elide_detach(graph: fx.Graph, node: fx.Node) -> RewriteEvent | None:
    """Rewire all uses of ``node`` to its input and erase it (inference no-op)."""
    if len(node.args) != 1 or node.kwargs:
        return None
    src = node.args[0]
    if not isinstance(src, fx.Node):
        return None
    node.replace_all_uses_with(src)
    # ``detach`` is shape-preserving, so any metadata only it carries (for
    # example when propagation annotated it after its input) stays visible on
    # the surviving producer without overwriting metadata that is already there.
    for key, value in node.meta.items():
        src.meta.setdefault(key, value)
    graph.erase_node(node)
    return RewriteEvent(
        phase="canonicalize",
        rule_name="detach_elision",
        description=f"detach removed at node {node.name}; uses rewired to {src.name}",
        nodes_before=1,
        nodes_after=0,
    )


def canonicalize_graph(gm: fx.GraphModule) -> list[RewriteEvent]:
    """Normalize method-spelled layout ops onto canonical ``call_function`` nodes.

    Returns one :class:`RewriteEvent` per rewritten or elided node, and
    recompiles ``gm`` only when at least one rewrite happened. Nodes whose
    rank-dependent normalization cannot be proven safe are left unchanged.
    """
    events: list[RewriteEvent] = []
    graph = gm.graph

    for node in list(graph.nodes):
        if node.op != "call_method":
            continue
        method = str(node.target)

        if method in ("view", "reshape"):
            plan = _reshape_plan(node)
            if plan is None:
                continue
            inp, shape = plan
            rule = "view_to_reshape" if method == "view" else "reshape_to_function"
            events.append(_replace_with_call(graph, node, torch.reshape, (inp, shape), rule))
        elif method == "transpose":
            plan = _transpose_plan(node)
            if plan is None:
                continue
            inp, dim0, dim1 = plan
            events.append(
                _replace_with_call(graph, node, torch.transpose, (inp, dim0, dim1), "transpose_to_function")
            )
        elif method == "permute":
            plan = _permute_plan(node)
            if plan is None:
                continue
            inp, dims = plan
            events.append(_replace_with_call(graph, node, torch.permute, (inp, dims), "permute_to_function"))
        elif method == "flatten":
            plan = _flatten_plan(node)
            if plan is None:
                continue
            inp, start, end = plan
            events.append(
                _replace_with_call(graph, node, torch.flatten, (inp, start, end), "flatten_to_function")
            )
        elif method == "detach":
            event = _elide_detach(graph, node)
            if event is not None:
                events.append(event)

    if events:
        gm.recompile()
    return events
