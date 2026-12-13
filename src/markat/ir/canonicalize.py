# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Canonicalize FX graphs into registry-recognizable ``call_function`` nodes (ticket MKT-101).

``torch.fx.symbolic_trace`` records tensor layout methods as ``call_method``
nodes (``x.view(...)``, ``x.transpose(...)``, ...), ``torch.export`` records
the equivalent ``call_function`` nodes (``torch.reshape``,
``torch.transpose``, ...) plus ``torch.ops.aten.*`` overloads, and the
ScriptModule frontend (``make_fx``) records the *decomposed* ATen forms
(``aten.view.default`` for ``flatten``, ``aten.split.Tensor`` for ``chunk``,
``aten.clone.default`` for ``contiguous``). :func:`canonicalize_graph`
normalizes every spelling onto one canonical target so downstream passes and
the cost model see one node sequence regardless of the frontend.

Normalization rules:

- ``view``/``reshape`` -> ``torch.reshape`` with a tuple shape, accepting both
  ``x.view(2, 16)`` and ``x.view((2, 16))``. A target shape that only collapses
  adjacent dimensions (including every one-dimensional target) is a flatten and
  is canonicalized to ``torch.flatten`` instead: ``aten.view.default`` cannot
  distinguish ``x.flatten()`` from the equivalent ``x.reshape(-1)``, so the
  canonical form must be chosen by shape.
- ``transpose`` -> ``torch.transpose``, accepting positional and
  ``dim0=``/``dim1=`` keyword spellings.
- ``permute`` -> ``torch.permute``, accepting ``x.permute(0, 2, 1)`` and
  ``x.permute((0, 2, 1))``.
- ``flatten`` -> ``torch.flatten``, accepting omitted and explicit
  positional/keyword ``start_dim``/``end_dim`` arguments.
- ``split`` -> ``torch.split``, preserving the split size/sections and dim.
- ``chunk`` -> ``torch.split`` with the exact section sizes when the input
  shape is known (``chunk`` lowers to ``split`` inside ATen, which is the form
  the ScriptModule frontend records); a chunk whose input shape is unknown
  falls back to ``torch.chunk`` so the call keeps its meaning.
- ``contiguous`` -> ``torch.ops.aten.contiguous.default`` (resolved
  defensively) and is elided when the input is provably already contiguous,
  matching eager PyTorch's no-op ``Tensor.contiguous()``.
- ``clone`` -> ``torch.clone`` for the simple no-argument form; a
  ``memory_format``/other keyword form is left untouched.
- ``aten.clone.default`` with ``memory_format=torch.contiguous_format`` is the
  decomposed spelling of ``contiguous`` and normalizes to the same target.
- ``detach`` is an inference no-op: all uses are rewired to its input and the
  node is erased.

Negative transpose/permute/flatten/split/chunk dimensions are rewritten to
positive indices using the input node's ``markat_shape`` rank. When the rank is
unknown or the normalized index is out of range, that node is left unchanged
rather than rewritten with an index whose meaning cannot be verified. Every
unregistered or unsafe form is likewise left untouched.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from markat.ir.op_index import OpTypeIndex

import torch
import torch.fx as fx

from markat.diagnostics.provenance import next_rewrite_key
from markat.report import RewriteEvent

__all__ = ["canonicalize_graph"]

#: Accepted ``transpose`` keyword spellings.
_TRANSPOSE_KWARGS = frozenset({"dim0", "dim1"})
#: Accepted ``flatten`` keyword spellings.
_FLATTEN_KWARGS = frozenset({"start_dim", "end_dim"})


def _aten_overload(name: str, overload: str) -> Any | None:
    """Resolve ``torch.ops.aten.<name>.<overload>`` defensively, or ``None``."""
    packet = getattr(torch.ops.aten, name, None)
    if packet is None:
        return None
    return getattr(packet, overload, None)


#: ATen overloads the canonicalizer recognizes; each may be ``None`` on a build
#: that does not provide it, in which case the corresponding rule is skipped.
_ATEN_VIEW = _aten_overload("view", "default")
_ATEN_RESHAPE = _aten_overload("reshape", "default")
_ATEN_TRANSPOSE_INT = _aten_overload("transpose", "int")
_ATEN_PERMUTE = _aten_overload("permute", "default")
_ATEN_FLATTEN = _aten_overload("flatten", "using_ints")
_ATEN_SPLIT = _aten_overload("split", "Tensor")
_ATEN_SPLIT_WITH_SIZES = _aten_overload("split_with_sizes", "default")
_ATEN_CHUNK = _aten_overload("chunk", "default")
_ATEN_CONTIGUOUS = _aten_overload("contiguous", "default")
_ATEN_CLONE = _aten_overload("clone", "default")
_ATEN_DETACH = _aten_overload("detach", "default")

#: ``call_method`` targets ``_canonicalize_method`` can rewrite or elide.
_CANONICALIZE_METHOD_TARGETS = frozenset(
    {
        "view",
        "reshape",
        "transpose",
        "permute",
        "flatten",
        "split",
        "chunk",
        "contiguous",
        "clone",
        "detach",
    }
)


def canonicalize_has_candidates(index: OpTypeIndex) -> bool:
    """True when ``canonicalize_graph`` could rewrite any node (MKT-1354).

    Proof of the absence direction: ``_canonicalize_method`` acts only on
    the method spellings in ``_CANONICALIZE_METHOD_TARGETS`` and
    ``_canonicalize_function`` only on the ATen function targets below, so
    a graph with neither contains zero candidates and the pass returns
    ``[]`` without touching the graph.  Anything else -- any such method
    or ATen layout node -- keeps the full scan.
    """
    if index.untrusted:
        return True
    if any(
        index.method_count(name) > 0 for name in _CANONICALIZE_METHOD_TARGETS
    ):
        return True
    aten_targets = (
        _ATEN_VIEW,
        _ATEN_RESHAPE,
        _ATEN_TRANSPOSE_INT,
        _ATEN_PERMUTE,
        _ATEN_FLATTEN,
        _ATEN_SPLIT,
        _ATEN_SPLIT_WITH_SIZES,
        _ATEN_CHUNK,
        _ATEN_CONTIGUOUS,
        _ATEN_CLONE,
        _ATEN_DETACH,
    )
    return any(
        target is not None and index.target_count("call_function", target) > 0
        for target in aten_targets
    )


def _node_rank(node: fx.Node) -> int | None:
    """Concrete rank of ``node`` from its propagated ``markat_shape``, or ``None``.

    Rank-dependent normalization (negative dimensions, default ``flatten()``
    bounds, ``split``/``chunk`` dims, ``permute``) requires every shape entry to
    be a concrete integer. A symbolic shape has a known length but its layout
    rewrites are left untouched rather than normalized against a rank that may
    not match the eventual tensor.
    """
    shape = _concrete_shape(node) if isinstance(node, fx.Node) else None
    return len(shape) if shape is not None else None


def _concrete_shape(node: fx.Node) -> tuple[int, ...] | None:
    """Concrete integer shape of ``node`` from ``markat_shape``, or ``None``."""
    shape = node.meta.get("markat_shape")
    if not isinstance(shape, (tuple, list)) or not shape:
        return None
    concrete: list[int] = []
    for dim in shape:
        if not isinstance(dim, int) or isinstance(dim, bool):
            return None
        concrete.append(dim)
    return tuple(concrete)


def _int_tuple(value: Any) -> tuple[int, ...] | None:
    """``value`` as a tuple of plain ints, or ``None`` if it is not one."""
    if not isinstance(value, (tuple, list)) or not value:
        return None
    result: list[int] = []
    for item in value:
        if not isinstance(item, int) or isinstance(item, bool):
            return None
        result.append(item)
    return tuple(result)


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


def _flatten_equivalence(
    input_shape: tuple[int, ...] | None, target_shape: tuple[int, ...] | None
) -> tuple[int, int] | None:
    """``(start, end)`` such that ``flatten(input, start, end)`` has ``target_shape``.

    A reshape that only collapses a contiguous run of dimensions is exactly a
    flatten. Returns ``None`` when no such run exists (the reshape is a real
    permutation of dimensions and must stay ``torch.reshape``).
    """
    if input_shape is None or target_shape is None:
        return None
    rank = len(input_shape)
    for start in range(rank):
        product = 1
        for end in range(start, rank):
            product *= input_shape[end]
            candidate = input_shape[:start] + (product,) + input_shape[end + 1 :]
            if candidate == target_shape:
                return start, end
    return None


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


def _split_plan(node: fx.Node) -> tuple[Any, Any, int] | None:
    """``(input, sections, dim)`` for a ``split`` node, or ``None``."""
    if not node.args:
        return None
    if set(node.kwargs) - {"dim"}:
        return None
    positional = list(node.args[1:])
    if not positional or len(positional) > 2:
        return None
    if len(positional) == 2 and "dim" in node.kwargs:
        return None
    sections = positional[0]
    dim = positional[1] if len(positional) == 2 else node.kwargs.get("dim", 0)
    if isinstance(sections, (tuple, list)):
        normalized_sections = _int_tuple(sections)
        if normalized_sections is None:
            return None
        sections = normalized_sections
    elif not isinstance(sections, int) or isinstance(sections, bool):
        return None
    rank = _node_rank(node.args[0]) if isinstance(node.args[0], fx.Node) else None
    norm_dim = _normalize_dim(dim, rank)
    if norm_dim is None:
        return None
    return node.args[0], sections, norm_dim


def _chunk_sizes(dim_size: int, chunks: int) -> tuple[int, ...] | None:
    """Exact output sizes of ``torch.chunk`` for a known dimension."""
    if chunks <= 0 or dim_size <= 0:
        return None
    size = -(-dim_size // chunks)
    count = -(-dim_size // size)
    sizes = [size] * (count - 1)
    sizes.append(dim_size - size * (count - 1))
    return tuple(sizes)


def _chunk_plan(node: fx.Node) -> tuple[Any, int, int] | None:
    """``(input, chunks, dim)`` for a ``chunk`` node, or ``None``."""
    if not node.args:
        return None
    if set(node.kwargs) - {"dim"}:
        return None
    positional = list(node.args[1:])
    if not positional or len(positional) > 2:
        return None
    if len(positional) == 2 and "dim" in node.kwargs:
        return None
    chunks = positional[0]
    dim = positional[1] if len(positional) == 2 else node.kwargs.get("dim", 0)
    if not isinstance(chunks, int) or isinstance(chunks, bool):
        return None
    rank = _node_rank(node.args[0]) if isinstance(node.args[0], fx.Node) else None
    norm_dim = _normalize_dim(dim, rank)
    if norm_dim is None:
        return None
    return node.args[0], chunks, norm_dim


def _chunk_split_plan(node: fx.Node, chunks: int, dim: int) -> tuple[Any, Any, int] | None:
    """Canonical ``split`` sections for a ``chunk`` whose shape is known."""
    inp = node.args[0]
    if not isinstance(inp, fx.Node):
        return None
    shape = _concrete_shape(inp)
    if shape is None:
        return None
    sizes = _chunk_sizes(shape[dim], chunks)
    if sizes is None:
        return None
    return inp, sizes, dim


def _aten_shape_plan(node: fx.Node) -> tuple[Any, tuple[int, ...]] | None:
    """``(input, shape)`` for an ATen ``view``/``reshape`` node, or ``None``."""
    if node.kwargs or len(node.args) != 2:
        return None
    inp = node.args[0]
    shape = _int_tuple(node.args[1])
    if shape is None:
        return None
    return inp, shape


def _aten_transpose_plan(node: fx.Node) -> tuple[Any, int, int] | None:
    """``(input, dim0, dim1)`` for an ``aten.transpose.int`` node, or ``None``."""
    if node.kwargs or len(node.args) != 3:
        return None
    inp, dim0, dim1 = node.args
    rank = _node_rank(inp) if isinstance(inp, fx.Node) else None
    norm0 = _normalize_dim(dim0, rank)
    norm1 = _normalize_dim(dim1, rank)
    if norm0 is None or norm1 is None:
        return None
    return inp, norm0, norm1


def _aten_permute_plan(node: fx.Node) -> tuple[Any, tuple[int, ...]] | None:
    """``(input, dims)`` for an ``aten.permute.default`` node, or ``None``."""
    if node.kwargs:
        return None
    args = node.args
    if len(args) < 2:
        return None
    raw_dims = args[1] if len(args) == 2 and isinstance(args[1], (tuple, list)) else args[1:]
    dims = _int_tuple(raw_dims)
    if dims is None:
        return None
    rank = _node_rank(args[0]) if isinstance(args[0], fx.Node) else None
    normalized: list[int] = []
    for dim in dims:
        norm = _normalize_dim(dim, rank)
        if norm is None:
            return None
        normalized.append(norm)
    return args[0], tuple(normalized)


def _aten_flatten_plan(node: fx.Node) -> tuple[Any, int, int] | None:
    """``(input, start_dim, end_dim)`` for an ``aten.flatten.using_ints`` node."""
    if node.kwargs or not node.args or len(node.args) > 3:
        return None
    inp = node.args[0]
    start = node.args[1] if len(node.args) > 1 else 0
    end = node.args[2] if len(node.args) > 2 else -1
    rank = _node_rank(inp) if isinstance(inp, fx.Node) else None
    norm_start = _normalize_dim(start, rank)
    norm_end = _normalize_dim(end, rank)
    if norm_start is None or norm_end is None:
        return None
    return inp, norm_start, norm_end


def _aten_split_plan(node: fx.Node) -> tuple[Any, Any, int] | None:
    """``(input, sections, dim)`` for ``aten.split.Tensor``/``split_with_sizes``."""
    if set(node.kwargs) - {"dim"} or not node.args or len(node.args) > 3:
        return None
    inp = node.args[0]
    if len(node.args) < 2:
        return None
    if len(node.args) == 3 and "dim" in node.kwargs:
        return None
    sections = node.args[1]
    dim = node.args[2] if len(node.args) > 2 else node.kwargs.get("dim", 0)
    if isinstance(sections, (tuple, list)):
        normalized_sections = _int_tuple(sections)
        if normalized_sections is None:
            return None
        sections = normalized_sections
    elif not isinstance(sections, int) or isinstance(sections, bool):
        return None
    rank = _node_rank(inp) if isinstance(inp, fx.Node) else None
    norm_dim = _normalize_dim(dim, rank)
    if norm_dim is None:
        return None
    return inp, sections, norm_dim


def _aten_chunk_plan(node: fx.Node) -> tuple[Any, int, int] | None:
    """``(input, chunks, dim)`` for ``aten.chunk.default``, or ``None``."""
    if set(node.kwargs) - {"dim"} or len(node.args) not in (2, 3):
        return None
    if len(node.args) == 3 and "dim" in node.kwargs:
        return None
    inp = node.args[0]
    chunks = node.args[1]
    dim = node.args[2] if len(node.args) == 3 else node.kwargs.get("dim", 0)
    if not isinstance(chunks, int) or isinstance(chunks, bool):
        return None
    rank = _node_rank(inp) if isinstance(inp, fx.Node) else None
    norm_dim = _normalize_dim(dim, rank)
    if norm_dim is None:
        return None
    return inp, chunks, norm_dim


def _tensor_is_contiguous(node: fx.Node) -> bool:
    """True when ``node``'s concrete stride is the dense contiguous stride."""
    tensor_meta = node.meta.get("tensor_meta")
    if tensor_meta is None:
        return False
    shape = getattr(tensor_meta, "shape", None)
    stride = getattr(tensor_meta, "stride", None)
    if shape is None or stride is None:
        return False
    try:
        concrete_shape = tuple(int(dim) for dim in shape)
        concrete_stride = tuple(int(step) for step in stride)
    except (TypeError, ValueError):
        return False
    if len(concrete_shape) != len(concrete_stride):
        return False
    if 0 in concrete_shape:
        return True
    expected = [0] * len(concrete_shape)
    running = 1
    for axis in range(len(concrete_shape) - 1, -1, -1):
        expected[axis] = running
        running *= concrete_shape[axis]
    # PyTorch ignores strides on size-one dimensions.
    return all(
        dim == 1 or step == want
        for dim, step, want in zip(concrete_shape, concrete_stride, expected, strict=True)
    )


def _lineage_of(node: fx.Node) -> tuple[Any, ...]:
    """Lineage objects carried by ``node`` (empty when it was never seeded)."""
    lineage = node.meta.get("markat_lineage")
    return (lineage,) if lineage is not None else ()


def _replace_with_call(
    gm: fx.GraphModule,
    graph: fx.Graph,
    node: fx.Node,
    target: Any,
    args: Sequence[Any],
    rule_name: str,
    skip_rewrites: set[str] | None,
) -> RewriteEvent | None:
    """Insert ``target(*args)`` before ``node``, rewire uses, and erase ``node``."""
    key = next_rewrite_key(gm, "canonicalize", rule_name)
    if skip_rewrites and key in skip_rewrites:
        return None
    lineage = _lineage_of(node)
    with graph.inserting_before(node):
        replacement = graph.call_function(target, tuple(args))
    replacement.meta.update(node.meta)
    node.replace_all_uses_with(replacement)
    target_name = getattr(target, "__name__", str(target))
    description = f"{node.target} -> {target_name} at node {node.name}"
    graph.erase_node(node)
    return RewriteEvent(
        phase="canonicalize",
        rule_name=rule_name,
        description=description,
        nodes_before=1,
        nodes_after=1,
        rewrite_id=key,
        target_nodes=(replacement.name,),
        carried_lineage=lineage,
    )


def _elide(
    gm: fx.GraphModule,
    graph: fx.Graph,
    node: fx.Node,
    src: fx.Node,
    rule_name: str,
    label: str,
    skip_rewrites: set[str] | None,
) -> RewriteEvent | None:
    """Rewire all uses of ``node`` to ``src`` and erase it."""
    key = next_rewrite_key(gm, "canonicalize", rule_name)
    if skip_rewrites and key in skip_rewrites:
        return None
    lineage = _lineage_of(node)
    node.replace_all_uses_with(src)
    # These are shape-preserving no-ops, so any metadata only they carry (for
    # example when propagation annotated them after their input) stays visible
    # on the surviving producer without overwriting metadata already there.
    for key_name, value in node.meta.items():
        src.meta.setdefault(key_name, value)
    graph.erase_node(node)
    return RewriteEvent(
        phase="canonicalize",
        rule_name=rule_name,
        description=f"{label} removed at node {node.name}; uses rewired to {src.name}",
        nodes_before=1,
        nodes_after=0,
        rewrite_id=key,
        target_nodes=(src.name,),
        carried_lineage=lineage,
    )


def _elide_single_input(
    gm: fx.GraphModule,
    graph: fx.Graph,
    node: fx.Node,
    rule_name: str,
    label: str,
    skip_rewrites: set[str] | None,
) -> RewriteEvent | None:
    """Elide an inference no-op that takes exactly one FX-node argument."""
    if len(node.args) != 1 or node.kwargs:
        return None
    src = node.args[0]
    if not isinstance(src, fx.Node):
        return None
    return _elide(gm, graph, node, src, rule_name, label, skip_rewrites)


def _replace_shape_op(
    gm: fx.GraphModule,
    graph: fx.Graph,
    node: fx.Node,
    inp: Any,
    shape: Any,
    reshape_rule: str,
    flatten_rule: str,
    skip_rewrites: set[str] | None,
) -> RewriteEvent | None:
    """Emit ``torch.reshape`` or, when the shape only collapses dims, ``torch.flatten``."""
    input_shape = _concrete_shape(inp) if isinstance(inp, fx.Node) else None
    target_shape = _int_tuple(shape)
    dims = _flatten_equivalence(input_shape, target_shape)
    if dims is not None:
        start, end = dims
        return _replace_with_call(
            gm, graph, node, torch.flatten, (inp, start, end), flatten_rule, skip_rewrites
        )
    if isinstance(shape, fx.Node):
        # A traced shape container (e.g. ``x.view(dynamic_shape)``) is reused
        # as-is instead of being wrapped or unpacked.
        return _replace_with_call(
            gm, graph, node, torch.reshape, (inp, shape), reshape_rule, skip_rewrites
        )
    return _replace_with_call(
        gm, graph, node, torch.reshape, (inp, tuple(shape)), reshape_rule, skip_rewrites
    )


def _canonicalize_method(
    gm: fx.GraphModule,
    graph: fx.Graph,
    node: fx.Node,
    skip_rewrites: set[str] | None,
) -> list[RewriteEvent]:
    """Rewrite one ``call_method`` node onto its canonical target."""
    events: list[RewriteEvent] = []
    method = str(node.target)

    def _append(event: RewriteEvent | None) -> None:
        if event is not None:
            events.append(event)

    if method in ("view", "reshape"):
        plan = _reshape_plan(node)
        if plan is None:
            return events
        inp, shape = plan
        reshape_rule = "view_to_reshape" if method == "view" else "reshape_to_function"
        flatten_rule = f"{method}_to_flatten"
        _append(
            _replace_shape_op(
                gm,
                graph,
                node,
                inp,
                shape,
                reshape_rule=reshape_rule,
                flatten_rule=flatten_rule,
                skip_rewrites=skip_rewrites,
            )
        )
    elif method == "transpose":
        plan = _transpose_plan(node)
        if plan is not None:
            inp, dim0, dim1 = plan
            _append(
                _replace_with_call(
                    gm,
                    graph,
                    node,
                    torch.transpose,
                    (inp, dim0, dim1),
                    "transpose_to_function",
                    skip_rewrites,
                )
            )
    elif method == "permute":
        plan = _permute_plan(node)
        if plan is not None:
            inp, dims = plan
            _append(
                _replace_with_call(
                    gm, graph, node, torch.permute, (inp, dims), "permute_to_function", skip_rewrites
                )
            )
    elif method == "flatten":
        plan = _flatten_plan(node)
        if plan is not None:
            inp, start, end = plan
            _append(
                _replace_with_call(
                    gm,
                    graph,
                    node,
                    torch.flatten,
                    (inp, start, end),
                    "flatten_to_function",
                    skip_rewrites,
                )
            )
    elif method == "split":
        plan = _split_plan(node)
        if plan is not None:
            inp, sections, dim = plan
            _append(
                _replace_with_call(
                    gm,
                    graph,
                    node,
                    torch.split,
                    (inp, sections, dim),
                    "split_to_function",
                    skip_rewrites,
                )
            )
    elif method == "chunk":
        plan = _chunk_plan(node)
        if plan is not None:
            inp, chunks, dim = plan
            split_plan = _chunk_split_plan(node, chunks, dim)
            if split_plan is not None:
                split_inp, sizes, split_dim = split_plan
                _append(
                    _replace_with_call(
                        gm,
                        graph,
                        node,
                        torch.split,
                        (split_inp, sizes, split_dim),
                        "chunk_to_split",
                        skip_rewrites,
                    )
                )
            else:
                _append(
                    _replace_with_call(
                        gm,
                        graph,
                        node,
                        torch.chunk,
                        (inp, chunks, dim),
                        "chunk_to_function",
                        skip_rewrites,
                    )
                )
    elif method == "contiguous":
        if not node.kwargs and len(node.args) == 1:
            src = node.args[0]
            if not isinstance(src, fx.Node):
                return events
            if _tensor_is_contiguous(src):
                _append(
                    _elide(
                        gm,
                        graph,
                        node,
                        src,
                        "contiguous_noop_elision",
                        "contiguous",
                        skip_rewrites,
                    )
                )
            elif _ATEN_CONTIGUOUS is not None:
                _append(
                    _replace_with_call(
                        gm,
                        graph,
                        node,
                        _ATEN_CONTIGUOUS,
                        (src,),
                        "contiguous_to_function",
                        skip_rewrites,
                    )
                )
    elif method == "clone":
        if (
            not node.kwargs
            and len(node.args) == 1
            and isinstance(node.args[0], fx.Node)
        ):
            _append(
                _replace_with_call(
                    gm,
                    graph,
                    node,
                    torch.clone,
                    (node.args[0],),
                    "clone_to_function",
                    skip_rewrites,
                )
            )
    elif method == "detach":
        _append(
            _elide_single_input(gm, graph, node, "detach_elision", "detach", skip_rewrites)
        )

    return events


def _canonicalize_function(
    gm: fx.GraphModule,
    graph: fx.Graph,
    node: fx.Node,
    skip_rewrites: set[str] | None,
) -> list[RewriteEvent]:
    """Rewrite one recognized ATen ``call_function`` node onto its canonical target."""
    events: list[RewriteEvent] = []
    target = node.target

    def _append(event: RewriteEvent | None) -> None:
        if event is not None:
            events.append(event)

    if _ATEN_VIEW is not None and target is _ATEN_VIEW:
        plan = _aten_shape_plan(node)
        if plan is not None:
            inp, shape = plan
            _append(
                _replace_shape_op(
                    gm,
                    graph,
                    node,
                    inp,
                    shape,
                    "aten_view_to_reshape",
                    "aten_view_to_flatten",
                    skip_rewrites,
                )
            )
    elif _ATEN_RESHAPE is not None and target is _ATEN_RESHAPE:
        plan = _aten_shape_plan(node)
        if plan is not None:
            inp, shape = plan
            _append(
                _replace_shape_op(
                    gm,
                    graph,
                    node,
                    inp,
                    shape,
                    "aten_reshape_to_reshape",
                    "aten_reshape_to_flatten",
                    skip_rewrites,
                )
            )
    elif _ATEN_TRANSPOSE_INT is not None and target is _ATEN_TRANSPOSE_INT:
        plan = _aten_transpose_plan(node)
        if plan is not None:
            inp, dim0, dim1 = plan
            _append(
                _replace_with_call(
                    gm,
                    graph,
                    node,
                    torch.transpose,
                    (inp, dim0, dim1),
                    "aten_transpose_to_function",
                    skip_rewrites,
                )
            )
    elif _ATEN_PERMUTE is not None and target is _ATEN_PERMUTE:
        plan = _aten_permute_plan(node)
        if plan is not None:
            inp, dims = plan
            _append(
                _replace_with_call(
                    gm,
                    graph,
                    node,
                    torch.permute,
                    (inp, dims),
                    "aten_permute_to_function",
                    skip_rewrites,
                )
            )
    elif _ATEN_FLATTEN is not None and target is _ATEN_FLATTEN:
        plan = _aten_flatten_plan(node)
        if plan is not None:
            inp, start, end = plan
            _append(
                _replace_with_call(
                    gm,
                    graph,
                    node,
                    torch.flatten,
                    (inp, start, end),
                    "aten_flatten_to_function",
                    skip_rewrites,
                )
            )
    elif (_ATEN_SPLIT is not None and target is _ATEN_SPLIT) or (
        _ATEN_SPLIT_WITH_SIZES is not None and target is _ATEN_SPLIT_WITH_SIZES
    ):
        plan = _aten_split_plan(node)
        if plan is not None:
            inp, sections, dim = plan
            _append(
                _replace_with_call(
                    gm,
                    graph,
                    node,
                    torch.split,
                    (inp, sections, dim),
                    "aten_split_to_function",
                    skip_rewrites,
                )
            )
    elif _ATEN_CHUNK is not None and target is _ATEN_CHUNK:
        plan = _aten_chunk_plan(node)
        if plan is not None:
            inp, chunks, dim = plan
            split_plan = _chunk_split_plan(node, chunks, dim)
            if split_plan is not None:
                split_inp, sizes, split_dim = split_plan
                _append(
                    _replace_with_call(
                        gm,
                        graph,
                        node,
                        torch.split,
                        (split_inp, sizes, split_dim),
                        "aten_chunk_to_split",
                        skip_rewrites,
                    )
                )
            else:
                _append(
                    _replace_with_call(
                        gm,
                        graph,
                        node,
                        torch.chunk,
                        (inp, chunks, dim),
                        "aten_chunk_to_function",
                        skip_rewrites,
                    )
                )
    elif _ATEN_CONTIGUOUS is not None and target is _ATEN_CONTIGUOUS:
        if not node.kwargs and len(node.args) == 1:
            src = node.args[0]
            if isinstance(src, fx.Node) and _tensor_is_contiguous(src):
                _append(
                    _elide(
                        gm,
                        graph,
                        node,
                        src,
                        "aten_contiguous_noop_elision",
                        "contiguous",
                        skip_rewrites,
                    )
                )
    elif _ATEN_CLONE is not None and target is _ATEN_CLONE:
        if len(node.args) == 1 and isinstance(node.args[0], fx.Node):
            memory_format = node.kwargs.get("memory_format")
            if not node.kwargs:
                _append(
                    _replace_with_call(
                        gm,
                        graph,
                        node,
                        torch.clone,
                        (node.args[0],),
                        "aten_clone_to_function",
                        skip_rewrites,
                    )
                )
            elif set(node.kwargs) == {"memory_format"} and memory_format is torch.contiguous_format:
                if _ATEN_CONTIGUOUS is not None:
                    _append(
                        _replace_with_call(
                            gm,
                            graph,
                            node,
                            _ATEN_CONTIGUOUS,
                            (node.args[0],),
                            "aten_clone_to_contiguous",
                            skip_rewrites,
                        )
                    )
    elif _ATEN_DETACH is not None and target is _ATEN_DETACH:
        _append(
            _elide_single_input(
                gm, graph, node, "aten_detach_elision", "detach", skip_rewrites
            )
        )

    return events


def canonicalize_graph(
    gm: fx.GraphModule, skip_rewrites: set[str] | None = None
) -> list[RewriteEvent]:
    """Normalize method/ATen layout, selection, and copy ops onto ``call_function``.

    Returns one :class:`RewriteEvent` per rewritten or elided node, and
    recompiles ``gm`` only when at least one rewrite happened. Nodes whose
    rank/shape-dependent normalization cannot be proven safe are left
    unchanged.
    """
    events: list[RewriteEvent] = []
    graph = gm.graph

    for node in list(graph.nodes):
        if node.op == "call_method":
            events.extend(_canonicalize_method(gm, graph, node, skip_rewrites))
        elif node.op == "call_function":
            events.extend(_canonicalize_function(gm, graph, node, skip_rewrites))

    if events:
        gm.recompile()
    return events
