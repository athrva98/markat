# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Algebraic, associative, distributive, and layout rewrite rules for tensor E-Graphs."""

from __future__ import annotations

import functools
import math
import os
from typing import Any, Callable

import sympy

from markat.egraph.core import (
    ClassMeta,
    EGraph,
    ENode,
    FrozenMatch,
    PatOp,
    PatVar,
    RewriteRule,
    freeze_match,
)
from markat.egraph.slots import Layout, SymDim, concrete_shape, symbolic_shape

# Layout e-nodes the slot map composes. ``transpose``/``permute`` reorder axes;
# the rest only move axis boundaries. ``t`` lowers to ``transpose`` at lift time.
LAYOUT_OPS: frozenset[str] = frozenset(
    {"permute", "transpose", "reshape", "flatten", "unflatten", "unsqueeze", "squeeze"}
)

# Elementwise operators an activation/layout pushdown rule moves past a layout.
_LAYOUT_PUSHDOWN_LAYOUTS = ("transpose", "permute", "reshape")
_LAYOUT_PUSHDOWN_UNARY = ("relu", "gelu", "silu", "neg")
_LAYOUT_PUSHDOWN_BINARY = ("mul", "add")

_TRUTHY = {"1", "true", "yes", "on"}


def slot_algebra_enabled() -> bool:
    """Whether the slot-algebra rule set is active (``MARKAT_SLOT_ALGEBRA=0`` off).

    The switch exists so the linear-growth test can measure the pre-slot rule
    set on the identical graphs. It only gates the rules built by
    :func:`build_standard_rules`; the native engine runs whatever rule names the
    caller supplies.
    """
    value = os.environ.get("MARKAT_SLOT_ALGEBRA", "1").strip().lower()
    return value not in ("0", "false", "no", "off")


def _concrete(eg: Any, cid: int) -> tuple[int, ...] | None:
    return concrete_shape(eg.classes[eg.find(cid)].meta.shape)


def _symbolic(eg: Any, cid: int) -> tuple[int | SymDim, ...] | None:
    """Canonical monomial shape of a class (MKT-1383), or ``None``.

    Unlike :func:`_concrete`, symbolic extents (``sympy`` symbols and
    monomials, ``SymInt`` values, plain strings) canonicalise to
    :class:`SymDim` factors instead of disabling the layout algebra.
    Non-monomial extents still decline.
    """
    return symbolic_shape(eg.classes[eg.find(cid)].meta.shape)


def _meta_shape(shape: tuple[int | SymDim, ...]) -> tuple[Any, ...]:
    """Class-meta spelling of a layout shape: monomials become ``sympy``."""
    out: list[Any] = []
    for dim in shape:
        if isinstance(dim, SymDim):
            expr: Any = sympy.Integer(dim.coeff)
            for name, exponent in dim.factors:
                expr = expr * sympy.Symbol(name) ** exponent
            out.append(expr)
        else:
            out.append(dim)
    return tuple(out)


def apply_layout_node(layout: Layout, node: ENode) -> Layout | None:
    """Compose one layout e-node on top of ``layout``.

    Malformed attributes raise in the reference engine exactly like the
    pre-existing rules (a missing ``permute`` attribute is an ``IndexError``, a
    wrong-arity ``transpose`` a ``ValueError``); the native port skips instead.
    """
    op = node.op
    if op == "permute":
        return layout.permute(node.attrs[0])
    if op == "transpose":
        d0, d1 = node.attrs
        return layout.transpose(d0, d1)
    if op == "reshape":
        return layout.reshape(node.attrs[0])
    if op == "flatten":
        if len(node.attrs) >= 2:
            return layout.flatten(node.attrs[0], node.attrs[1])
        if len(node.attrs) == 1:
            return layout.flatten(node.attrs[0], -1)
        return layout.flatten()
    if op == "unflatten":
        return layout.unflatten(node.attrs[0], node.attrs[1])
    if op == "unsqueeze":
        return layout.unsqueeze(node.attrs[0])
    if op == "squeeze":
        return layout.squeeze(node.attrs[0] if node.attrs else None)
    return None


def class_layout(eg: Any, cid: int, _visiting: set[int] | None = None) -> tuple[int, Layout] | None:
    """Absolute ``(root class, layout)`` of an e-class, or ``None``.

    A class that contains no layout e-node is a layout root: its axes are the
    slot identities and its layout is the identity. A class that contains a
    canonical ``layout`` e-node reports that value; otherwise the first raw
    layout e-node whose composition succeeds is composed onto its child's
    layout. Classes with non-monomial or unknown shapes -- and cyclic
    references -- are not representable and return ``None``. Monomial
    symbolic shapes (MKT-1383) are representable: the slot algebra operates
    on their named factors and declines only where a needed equality is not
    provable from those factors.

    Node order and scan order are the engine's insertion order on both sides, so
    the two engines consume the same first successful representation.
    """
    visiting = set() if _visiting is None else _visiting
    root = eg.find(cid)
    if root in visiting:
        return None
    shape = _symbolic(eg, root)
    if shape is None:
        return None
    visiting.add(root)
    try:
        class_nodes = list(eg.classes[root].nodes)
        for node in class_nodes:
            if node.op != "layout" or not node.args:
                continue
            layout = Layout.from_attrs(node.attrs)
            if layout is None or layout.shape != shape:
                continue
            base = eg.find(node.args[0])
            if _symbolic(eg, base) != layout.base_shape:
                continue
            return base, layout
        for node in class_nodes:
            if node.op not in LAYOUT_OPS or not node.args:
                continue
            child = class_layout(eg, node.args[0], visiting)
            if child is None:
                continue
            base, child_layout = child
            composed = apply_layout_node(child_layout, node)
            if composed is not None:
                return base, composed
    finally:
        visiting.discard(root)
    return root, Layout.identity(shape) if Layout.identity(shape) is not None else None


def canonical_slot_class(eg: Any, base: int, layout: Layout) -> int | None:
    """Add or look up the canonical e-class representing ``layout`` over ``base``.

    Identity layouts return ``base`` itself, a pure reordering a single
    canonical ``permute`` e-node, and every other representable layout a
    ``layout`` e-node carrying the slot map in its attributes. Two op sequences
    with the same effect therefore hashcons onto the same node.
    """
    base_meta = eg.classes[eg.find(base)].meta
    if symbolic_shape(base_meta.shape) != layout.base_shape:
        return None
    if layout.is_identity():
        return eg.find(base)
    meta = ClassMeta(
        shape=_meta_shape(layout.shape),
        dtype=base_meta.dtype,
        is_const=base_meta.is_const,
        # A layout only reorders/resizes axes: the element multiset (and
        # therefore its magnitude bounds) is preserved (MKT-1331).
        const_bounds=base_meta.const_bounds,
    )
    permutation = layout.permutation()
    if permutation is not None:
        return eg.add(ENode("permute", (base,), (permutation,)), meta)
    return eg.add(ENode("layout", (base,), layout.to_attrs()), meta)


def _is_broadcast_scalar(shape: tuple[int, ...] | None) -> bool:
    return shape is not None and all(dim == 1 for dim in shape)


def _adjusted_broadcast(
    eg: Any, other: int, moved: Layout
) -> int | None:
    """Return the operand to pair with ``moved`` in a pushed elementwise op.

    A scalar/broadcast operand either needs no adjustment (all extents are one)
    or must be permuted exactly like the layout operand. The latter is only
    defined for a pure reordering; a reshape-moved operand cannot be paired with
    a non-scalar broadcast operand and the rule declines.
    """
    other_shape = _concrete(eg, other)
    if other_shape is None:
        return None
    if _is_broadcast_scalar(other_shape):
        return eg.find(other)
    permutation = moved.permutation()
    if permutation is None or len(other_shape) > len(moved.shape):
        return None
    # Right-align the broadcast operand, then reorder it with the same
    # permutation the layout operand moved by.
    rank = len(moved.shape)
    padded = (1,) * (rank - len(other_shape)) + other_shape
    identity = Layout.identity(other_shape)
    if identity is None:
        return None
    resized = identity.reshape(padded)
    if resized is None:  # pragma: no cover - padded product equals the operand
        return None
    adjusted_layout = resized.permute(permutation)
    if adjusted_layout is None:  # pragma: no cover - the permutation is valid
        return None
    adjusted = canonical_slot_class(eg, other, adjusted_layout)
    if adjusted is None:  # pragma: no cover - the base shape matches by construction
        return None
    return adjusted


def _apply_layout_canonical(eg: Any, cid: int, subst: dict[str, int], op: str) -> int | None:
    for node in eg.classes[cid].nodes:
        if node.op != op or not node.args:
            continue
        child = class_layout(eg, node.args[0])
        if child is None:
            continue
        base, child_layout = child
        composed = apply_layout_node(child_layout, node)
        if composed is None:
            continue
        canonical = canonical_slot_class(eg, base, composed)
        if canonical is not None:  # pragma: no cover - base shape matches by construction
            return canonical
    return None


def _first_node(nodes: Any, op: str) -> ENode | None:
    for node in nodes:
        if node.op == op:
            return node
    return None


def _apply_layout_pushdown(
    eg: Any,
    cid: int,
    subst: dict[str, int],
    layout_op: str,
    ew_op: str,
    binary: bool,
) -> int | None:
    x = eg.find(subst["x"])
    # One pushdown per (class, rule) per saturation iteration: only the first
    # layout node and its first matching elementwise node are candidates. Every
    # further equivalent representation is reachable from the merges this fires,
    # and limiting the matches is what keeps dense layout chains linear instead
    # of enumerating every equivalent (base, prefix) pair.
    node = _first_node(eg.classes[cid].nodes, layout_op)
    if node is None or not node.args:
        return None
    child = eg.find(node.args[0])
    inner = _first_node(eg.classes[child].nodes, ew_op)
    if inner is None:
        return None
    if binary:
        if len(inner.args) != 2:
            return None
        y = subst.get("y")
        if y is None:
            return None
        x, y = eg.find(x), eg.find(y)
        if {eg.find(inner.args[0]), eg.find(inner.args[1])} != {x, y}:
            return None
        candidates = [(x, y, True), (y, x, False)]
    else:
        if len(inner.args) != 1 or eg.find(inner.args[0]) != x:
            return None
        candidates = [(x, None, True)]
    for main, other, main_first in candidates:
        moved_input = class_layout(eg, main)
        if moved_input is None:
            continue
        base, main_layout = moved_input
        moved = apply_layout_node(main_layout, node)
        if moved is None:
            continue
        moved_cid = canonical_slot_class(eg, base, moved)
        if moved_cid is None:  # pragma: no cover - base shape matches by construction
            continue
        if not binary:
            main_meta = eg.classes[eg.find(main)].meta
            meta = ClassMeta(
                shape=_meta_shape(moved.shape),
                dtype=main_meta.dtype,
                is_const=main_meta.is_const,
            )
            return eg.add(ENode(ew_op, (moved_cid,)), meta)
        adjusted = _adjusted_broadcast(eg, other, moved)
        if adjusted is None:
            continue
        if _infer_broadcast_shape(moved.shape, _symbolic(eg, adjusted)) != moved.shape:
            continue
        main_meta = eg.classes[eg.find(main)].meta
        other_meta = eg.classes[eg.find(other)].meta
        args = (moved_cid, adjusted) if main_first else (adjusted, moved_cid)
        meta = ClassMeta(
            shape=_meta_shape(moved.shape),
            dtype=main_meta.dtype,
            is_const=bool(main_meta.is_const and other_meta.is_const),
        )
        return eg.add(ENode(ew_op, args), meta)
    return None


# ---------------------------------------------------------------------------
# MKT-1391 cross-wall rules: layout commutation with LayerNorm / SDPA
#
# Proof sketches and declining guards (both engines implement exactly this).
#
# LayerNorm (`layer_norm` enode, attrs ``(normalized_shape, eps,
# cudnn_enable)``) normalizes each vector over the trailing
# ``len(normalized_shape)`` axes independently per outer index, then applies
# the optional affine weight/bias indexed by the normalized coordinates.
# A layout that only re-indexes the OUTER axes (positions
# ``< rank - len(normalized_shape)``) bijectively -- and, for permute,
# fixes every normalized position pointwise -- moves whole normalized
# vectors intact, in their original internal order, to a new outer index.
# The per-vector mean/variance and the affine lookup are therefore
# unchanged element by element, so
# ``layout(layer_norm(x)) == layer_norm(layout(x))`` exactly, with the
# affine operands and attrs carried over untouched. Declining guards:
# concrete shapes only; the input shape must end with ``normalized_shape``
# exactly; affine operand shapes must equal it; any layout touching a
# normalized axis declines (a permute of normalized axes would need the
# affine operands permuted with it, and a reshape regrouping normalized
# coordinates changes the normalization itself); ``cudnn_enable`` truthy
# declines because it selects a different kernel whose rounding is not
# the reference kernel's; the result class shape must equal the computed
# pushed shape and its dtype tag must equal the input's (both known).
#
# SDPA (`sdpa` enode, attrs ``(is_causal, has_scale, scale)``) computes,
# independently per batch index, ``softmax(scale * q.k^T + mask) . v``
# over the seq axes (the last two axes), with q/k/v batch axes broadcast
# together. A layout that only re-indexes BATCH axes (< rank - 2),
# applied congruently to q, k, v and to a full-rank mask (whose batch
# axes then correspond 1:1), merely relabels which independent attention
# problem lands at which output batch index; the seq mixing, the scale
# and the mask values per (query, key) pair are unchanged, so
# ``layout(sdpa(...)) == sdpa(layout(q), layout(k), layout(v),
# layout(mask))`` exactly. Declining guards, all required: causal SDPA
# declines outright -- slice 2 re-derives the mask/causal interaction
# instead of inheriting the slice-1 pass-through assumption, and no
# census graph needs it; q/k/v must share one rank (batch axes then
# correspond positionally); a mask of rank <= 2 (pure seq mask) rides
# unchanged after a broadcast-compatibility check against (Lq, Lk), a
# full-rank mask reshapes/permutes with the batch, and any partial-rank
# batch mask declines (its axes cannot be aligned from shape alone);
# batch reshape additionally requires every operand's batch prefix to
# equal the broadcast batch exactly (no broadcast operand to re-derive);
# a transpose/permute/reshape touching a seq or head-dim axis declines
# (the measured census separator: every SDPA neighbour swaps head<->seq,
# which mixes seq positions where the original mixes heads -- a
# different function, pinned by a value-level counterexample test).
# GQA spellings never reach an ``sdpa`` enode (the lift declines
# ``enable_gqa=True``); broadcast batch prefixes with extent 1 (the
# GQA-shaped spelling the lift does admit) are handled by the congruent
# batch relabelling above.
#
# Candidate selection follows the first-layout-node / first-kernel-node
# policy of ``_apply_layout_pushdown``: one candidate per (class, rule)
# per saturation iteration, which keeps dense layout chains linear.
# Every other equivalent representation is reachable from the merges
# this fires. Only the consumer-side pattern (layout over the
# whole-block op) is implemented; a graph carrying the layout only
# below the wall gets no merged form from these rules (slice-3 scope).
# ---------------------------------------------------------------------------


def _compose_layout_over(
    eg: Any, operand: int, layout_node: ENode, expected_shape: tuple[int, ...]
) -> int:
    """Canonical class of ``layout_node`` applied to ``operand`` (pushdown
    construction): compose onto the operand's slot layout when one exists.

    The slot algebra cannot represent every reshape regrouping (its
    reshape flattens then splits at axis 0, so a prefix split such as
    ``(2, 6, 8) -> (2, 3, 2, 8)`` declines), while a direct layout e-node
    over the operand is always well formed -- fall back to it with the
    caller-computed expected shape. Both forms denote the same tensor;
    extraction prices either. The fallback always succeeds, so descent
    never declines here: every guard lives in the callers."""
    child = class_layout(eg, operand)
    if child is not None:
        base, layout = child
        moved = apply_layout_node(layout, layout_node)
        if moved is not None:
            canonical = canonical_slot_class(eg, base, moved)
            if canonical is not None:
                return canonical
    operand_root = eg.find(operand)
    operand_meta = eg.classes[operand_root].meta
    return eg.add(
        ENode(layout_node.op, (operand_root,), layout_node.attrs),
        ClassMeta(
            shape=expected_shape,
            dtype=operand_meta.dtype,
            is_const=operand_meta.is_const,
        ),
    )


def _crosswall_first_outer(eg: Any, cid: int, x: int, layout_op: str) -> ENode | None:
    for node in eg.classes[cid].nodes:
        if node.op == layout_op and node.args and eg.find(node.args[0]) == x:
            return node
    return None


def _resolve_target_shape(target: Any, total: int) -> tuple[int, ...] | None:
    """Resolve one ``-1`` in a reshape target against ``total``; decline
    on any other negative, non-int, or a second ``-1``."""
    if not isinstance(target, (tuple, list)):
        return None
    resolved: list[int] = []
    inferred: int | None = None
    known = 1
    for dim in target:
        if isinstance(dim, bool) or not isinstance(dim, int):
            return None
        value = int(dim)
        if value == -1:
            if inferred is not None:
                return None
            inferred = len(resolved)
            resolved.append(-1)
            continue
        if value < 0:
            return None
        known *= value
        resolved.append(value)
    if inferred is None:
        return tuple(resolved) if known == total else None
    if known == 0 or total % known != 0:
        return None
    resolved[inferred] = total // known
    return tuple(resolved)


def _prod(values: tuple[int, ...]) -> int:
    result = 1
    for value in values:
        result *= value
    return result


def _apply_layer_norm_outer(eg: Any, cid: int, subst: dict[str, int], layout_op: str) -> int | None:
    x = eg.find(subst["x"])
    outer = _crosswall_first_outer(eg, cid, x, layout_op)
    if outer is None:
        return None
    ln = _first_node(eg.classes[x].nodes, "layer_norm")
    if ln is None or not (1 <= len(ln.args) <= 3) or len(ln.attrs) != 3:
        return None
    normalized_raw, _eps, cudnn = ln.attrs
    if (
        not isinstance(normalized_raw, (tuple, list))
        or not normalized_raw
        or any(isinstance(d, bool) or not isinstance(d, int) for d in normalized_raw)
        or cudnn not in (0, False)
    ):
        return None
    normalized_shape = tuple(int(d) for d in normalized_raw)
    in_cid = eg.find(ln.args[0])
    in_shape = _concrete(eg, in_cid)
    if in_shape is None or len(normalized_shape) > len(in_shape):
        return None
    if in_shape[-len(normalized_shape) :] != normalized_shape:
        return None
    for affine in ln.args[1:]:
        if _concrete(eg, eg.find(affine)) != normalized_shape:
            return None
    result_tag = _known_dtype_tag(eg.classes[cid].meta.dtype)
    input_tag = _known_dtype_tag(eg.classes[in_cid].meta.dtype)
    if (
        not result_tag
        or result_tag != input_tag
        or _known_dtype_tag(eg.classes[x].meta.dtype) != input_tag
    ):
        return None
    rank = len(in_shape)
    r = len(normalized_shape)
    outer_rank = rank - r
    if layout_op == "transpose":
        if len(outer.attrs) != 2 or any(
            isinstance(d, bool) or not isinstance(d, int) for d in outer.attrs
        ):
            return None
        d0, d1 = (int(outer.attrs[0]), int(outer.attrs[1]))
        if not (-rank <= d0 < rank and -rank <= d1 < rank):
            return None
        p0, p1 = d0 % rank, d1 % rank
        if max(p0, p1) >= outer_rank:
            return None
        out_shape = list(in_shape)
        out_shape[p0], out_shape[p1] = out_shape[p1], out_shape[p0]
        pushed_shape = tuple(out_shape)
    elif layout_op == "permute":
        if len(outer.attrs) != 1 or not isinstance(outer.attrs[0], (tuple, list)):
            return None
        raw = outer.attrs[0]
        if len(raw) != rank or any(
            isinstance(d, bool) or not isinstance(d, int) for d in raw
        ):
            return None
        if any(not (-rank <= int(d) < rank) for d in raw):
            return None
        perm = tuple(int(d) % rank for d in raw)
        if sorted(perm) != list(range(rank)):
            return None
        # Normalized positions are fixed pointwise; only outer axes move.
        if perm[outer_rank:] != tuple(range(outer_rank, rank)):
            return None
        pushed_shape = tuple(in_shape[perm[i]] for i in range(rank))
    else:  # reshape
        if len(outer.attrs) != 1:
            return None
        target = _resolve_target_shape(outer.attrs[0], _prod(in_shape))
        if target is None or len(target) < r:
            return None
        if target[-r:] != normalized_shape:
            return None
        # No separate prefix-product check: resolving against the input
        # total already forces prod(target) == prod(in_shape), and the
        # suffix equality above then forces the prefix products equal.
        pushed_shape = target
    if _concrete(eg, cid) != pushed_shape:
        return None
    moved_in = _compose_layout_over(eg, in_cid, outer, pushed_shape)
    new_args = (moved_in,) + tuple(eg.find(a) for a in ln.args[1:])
    return eg.add(ENode("layer_norm", new_args, ln.attrs), eg.classes[cid].meta)


def _broadcast_batch_prefixes(prefixes: list[tuple[int, ...]]) -> tuple[int, ...] | None:
    rank = max((len(p) for p in prefixes), default=0)
    out: list[int] = []
    for i in range(rank):
        extents = [
            p[i - (rank - len(p))] if i >= rank - len(p) else 1 for p in prefixes
        ]
        merged = max(extents)
        if any(e not in (1, merged) for e in extents):
            return None
        out.append(merged)
    return tuple(out)


def _apply_sdpa_batch(eg: Any, cid: int, subst: dict[str, int], layout_op: str) -> int | None:
    x = eg.find(subst["x"])
    outer = _crosswall_first_outer(eg, cid, x, layout_op)
    if outer is None:
        return None
    sdpa = _first_node(eg.classes[x].nodes, "sdpa")
    if sdpa is None or len(sdpa.args) not in (3, 4) or len(sdpa.attrs) != 3:
        return None
    causal = sdpa.attrs[0]
    if causal != 0:
        # Causal spellings decline: the triangle mask's interaction with a
        # batch relabelling is not inherited from the slice-1 lift.
        return None
    shapes = [_concrete(eg, eg.find(a)) for a in sdpa.args[:3]]
    if any(s is None for s in shapes):
        return None
    q_shape, k_shape, v_shape = shapes  # type: ignore[misc]
    rank = len(q_shape)
    if rank < 2 or len(k_shape) != rank or len(v_shape) != rank:
        return None
    if k_shape[-1] != q_shape[-1] or v_shape[-2] != k_shape[-2]:
        return None
    seq_q, seq_k = q_shape[-2], k_shape[-2]
    batch = _broadcast_batch_prefixes([s[:-2] for s in shapes])
    if batch is None:
        return None
    result_tag = _known_dtype_tag(eg.classes[cid].meta.dtype)
    q_tag = _known_dtype_tag(eg.classes[eg.find(sdpa.args[0])].meta.dtype)
    if (
        not result_tag
        or result_tag != q_tag
        or _known_dtype_tag(eg.classes[x].meta.dtype) != q_tag
    ):
        return None
    mask_cid = eg.find(sdpa.args[3]) if len(sdpa.args) == 4 else None
    mask_shape = _concrete(eg, mask_cid) if mask_cid is not None else None
    if mask_cid is not None and mask_shape is None:
        return None
    # A rank<=2 mask is a pure (seq_q, seq_k) mask: batch relabelling
    # passes it through after a broadcast-compatibility check.
    mask_passthrough = False
    if mask_shape is not None and len(mask_shape) <= 2:
        if len(mask_shape) != 2:
            return None
        if mask_shape[0] not in (1, seq_q) or mask_shape[1] not in (1, seq_k):
            return None
        mask_passthrough = True
    out_shape = batch + (seq_q, v_shape[-1])
    if layout_op == "transpose":
        if len(outer.attrs) != 2 or any(
            isinstance(d, bool) or not isinstance(d, int) for d in outer.attrs
        ):
            return None
        d0, d1 = (int(outer.attrs[0]), int(outer.attrs[1]))
        if not (-rank <= d0 < rank and -rank <= d1 < rank):
            return None
        p0, p1 = d0 % rank, d1 % rank
        if max(p0, p1) >= rank - 2:
            return None

        def _swap(shape: tuple[int, ...]) -> tuple[int, ...]:
            lst = list(shape)
            lst[p0], lst[p1] = lst[p1], lst[p0]
            return tuple(lst)

        pushed_shapes = [_swap(s) for s in shapes]
        pushed_out = _swap(out_shape)
        mask_template: ENode | None = outer
        mask_expected: tuple[int, ...] | None = None
        if mask_shape is not None and not mask_passthrough:
            if len(mask_shape) != rank:
                return None
            if mask_shape[-2] not in (1, seq_q) or mask_shape[-1] not in (1, seq_k):
                return None
            mask_expected = _swap(mask_shape)
    elif layout_op == "permute":
        if len(outer.attrs) != 1 or not isinstance(outer.attrs[0], (tuple, list)):
            return None
        raw = outer.attrs[0]
        if len(raw) != rank or any(
            isinstance(d, bool) or not isinstance(d, int) for d in raw
        ):
            return None
        if any(not (-rank <= int(d) < rank) for d in raw):
            return None
        perm = tuple(int(d) % rank for d in raw)
        if sorted(perm) != list(range(rank)):
            return None
        if perm[-2:] != (rank - 2, rank - 1):
            return None

        def _permute(shape: tuple[int, ...]) -> tuple[int, ...]:
            return tuple(shape[perm[i]] for i in range(rank))

        pushed_shapes = [_permute(s) for s in shapes]
        pushed_out = _permute(out_shape)
        mask_template = outer
        mask_expected = None
        if mask_shape is not None and not mask_passthrough:
            if len(mask_shape) != rank:
                return None
            if mask_shape[-2] not in (1, seq_q) or mask_shape[-1] not in (1, seq_k):
                return None
            mask_expected = _permute(mask_shape)
    else:  # reshape
        if len(outer.attrs) != 1:
            return None
        target = _resolve_target_shape(
            outer.attrs[0], _prod(batch) * seq_q * v_shape[-1]
        )
        if target is None or len(target) < 2:
            return None
        if target[-2:] != (seq_q, v_shape[-1]):
            return None
        # No separate prefix-product check: resolving against
        # prod(batch) * seq_q * dim forces prod(target) to that total,
        # and the trailing-pair equality forces the prefix products
        # equal. No broadcast operand may be reshaped: every batch prefix must
        # already equal the broadcast batch.
        if any(s[:-2] != batch for s in shapes):
            return None
        pushed_shapes = [target[:-2] + s[-2:] for s in shapes]
        pushed_out = target
        mask_template = None
        mask_expected = None
        if mask_shape is not None and not mask_passthrough:
            if len(mask_shape) != rank or mask_shape[:-2] != batch:
                return None
            if mask_shape[-2] not in (1, seq_q) or mask_shape[-1] not in (1, seq_k):
                return None
            mask_expected = target[:-2] + mask_shape[-2:]
            mask_template = ENode("reshape", (mask_cid,), (mask_expected,))
    if _concrete(eg, cid) != pushed_out:
        return None
    new_args: list[int] = []
    for pos, arg in enumerate(sdpa.args[:3]):
        template = outer
        if layout_op == "reshape":
            template = ENode("reshape", (eg.find(arg),), (pushed_shapes[pos],))
        new_args.append(
            _compose_layout_over(eg, eg.find(arg), template, pushed_shapes[pos])
        )
    if mask_cid is not None:
        if mask_passthrough:
            new_args.append(mask_cid)
        else:
            assert mask_template is not None and mask_expected is not None
            new_args.append(
                _compose_layout_over(eg, mask_cid, mask_template, mask_expected)
            )
    return eg.add(ENode("sdpa", tuple(new_args), sdpa.attrs), eg.classes[cid].meta)


def _infer_matmul_shape(
    s_a: tuple[Any, ...] | None, s_b: tuple[Any, ...] | None
) -> tuple[Any, ...] | None:
    if s_a is None or s_b is None or len(s_a) < 2 or len(s_b) < 2:
        return None
    if s_a[-1] != s_b[-2]:
        return None
    batch = s_a[:-2] if len(s_a) >= len(s_b) else s_b[:-2]
    return tuple(batch) + (s_a[-2], s_b[-1])


def _infer_broadcast_shape(
    s_a: tuple[Any, ...] | None, s_b: tuple[Any, ...] | None
) -> tuple[Any, ...] | None:
    if s_a is None:
        return s_b
    if s_b is None:
        return s_a
    out: list[Any] = []
    for d1, d2 in zip(reversed(s_a), reversed(s_b)):
        if d1 == 1:
            out.append(d2)
        elif d2 == 1:
            out.append(d1)
        elif d1 == d2:
            out.append(d1)
        else:
            return None
    longer = s_a if len(s_a) > len(s_b) else s_b
    diff = abs(len(s_a) - len(s_b))
    return tuple(longer[:diff]) + tuple(reversed(out))


def _transpose_shape(
    shape: tuple[Any, ...] | None, d0: int, d1: int
) -> tuple[Any, ...] | None:
    if shape is None:
        return None
    ndim = len(shape)
    p0 = d0 if d0 >= 0 else ndim + d0
    p1 = d1 if d1 >= 0 else ndim + d1
    if not (0 <= p0 < ndim and 0 <= p1 < ndim):
        return None
    lst = list(shape)
    lst[p0], lst[p1] = lst[p1], lst[p0]
    return tuple(lst)


def _is_scalar_close(meta: ClassMeta, target: float, tol: float = 1e-9) -> bool:
    return meta.scalar_val is not None and abs(float(meta.scalar_val) - target) <= tol


#: Integer dtype tags (``torch.``-stripped) whose add/subtract form the ring
#: Z/2^n, where inverse-constant cancellation is exact for every input.
_INT_DTYPES = frozenset(
    {"int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64"}
)


def _dtype_tag(dtype: Any) -> str:
    tag = str(dtype)
    return tag[len("torch.") :] if tag.startswith("torch.") else tag


def _known_dtype_tag(dtype: Any) -> str:
    """Dtype tag for a possibly-missing dtype; missing maps to ``""``."""
    if dtype is None:
        return ""
    return _dtype_tag(dtype)


#: Floating dtype tags for which ``sub_self`` may fold (MKT-1302 audit):
#: its replacement scalar is the Python float ``0.0``, which a floating
#: operand's downstream operations absorb without promotion, while an
#: integral operand would be promoted to float32 by that emitted float.
_FLOAT_DTYPES = frozenset({"float16", "bfloat16", "float32", "float64"})


def _identity_preserves_dtype(eg: Any, cid: int, x: int) -> bool:
    """Whether eliding ``x <op> const`` keeps x's shape and dtype (MKT-1302).

    The lifter stamps Python scalars as float32 constants regardless of the
    literal kind, but stamps every operation result with the propagated
    result dtype, which already encodes torch's promotion semantics
    (including weak Python/0-dim scalars). The fold is therefore sound
    exactly when the result tag equals the tensor operand's tag; a
    recomputation from the constant's tag would refuse sound folds (int32
    tensor + Python int 0, stamped float32, stays int32). Missing/empty
    tags refuse, matching the MKT-237 unknown-dtype discipline.
    """
    result_tag = _known_dtype_tag(eg.classes[cid].meta.dtype)
    x_tag = _known_dtype_tag(eg.classes[x].meta.dtype)
    return (
        bool(result_tag)
        and result_tag == x_tag
        and eg.classes[x].meta.shape == eg.classes[cid].meta.shape
    )


def _sub_self_preserves_dtype(eg: Any, cid: int, x: int) -> bool:
    """Whether folding ``x - x`` to a Python float scalar is dtype-safe."""
    result_tag = _known_dtype_tag(eg.classes[cid].meta.dtype)
    x_tag = _known_dtype_tag(eg.classes[x].meta.dtype)
    return result_tag in _FLOAT_DTYPES and result_tag == x_tag
#: Finite range of the floating dtypes a precomputed constant combination is
#: materialised in: ``(largest finite value, smallest positive subnormal,
#: smallest positive normal)``. The smallest normal is the subnormal
#: boundary (MKT-1309): bfloat16 shares float32's exponent range, so its
#: smallest normal is 2^-126 while its smallest subnormal is 2^-133.
_FLOAT_EXTREMES: dict[str, tuple[float, float, float]] = {
    "float16": (65504.0, 5.960464477539063e-08, 6.103515625e-05),
    "bfloat16": (3.3895313892515355e+38, 9.183549615799121e-41, 1.1754943508222875e-38),
    "float32": (3.4028234663852886e+38, 1.401298464324817e-45, 1.1754943508222875e-38),
    "float64": (1.7976931348623157e+308, 4.9406564584124654e-324, 2.2250738585072014e-308),
    "float8_e4m3fn": (448.0, 0.001953125, 0.015625),
    "float8_e5m2": (57344.0, 1.52587890625e-05, 6.103515625e-05),
}


def _const_float_tag(primary: Any, fallback: Any) -> str:
    tag = _dtype_tag(primary)
    if tag in _FLOAT_EXTREMES:
        return tag
    return _dtype_tag(fallback)


# Reassociation precomputes the constant combination before ``x`` is applied,
# so the combination is evaluated once in the target dtype instead of
# interleaved with ``x``. A combination that overflows that dtype (or, for
# products, underflows it to zero) changes finite/nonzero results the
# sequential form preserves, so those combinations are refused. Integer
# dtypes are ring-exact and unknown dtypes fall back to the float64 checks.
#
# Subnormal boundary (MKT-1309): a nonzero product below the dtype's
# smallest normal is representable only with reduced mantissa bits (e.g.
# float32 1e-22 * 1e-22 = 1e-44 keeps ~3 bits; sequential eager at x = 1e30
# differs from the reassociated form by 1.91% relative), so it refuses too.
# The same applies operand-side: a nonzero operand that is itself
# subnormal in the target dtype has already been rounded onto the
# subnormal grid by the sequential form (measured bfloat16: (x * 1e-40) *
# 1e35 vs x * 1e-5 differ by 9.1% relative at x = 1e20), and an operand
# beyond the largest finite value materialises as inf sequentially while
# a normal folded product would bypass that. Both refuse; a product
# exactly at the smallest normal, and operands at or inside the normal
# range, still fire.
def _mul_const_refused(first: float, second: float, tag: str) -> bool:
    product = first * second
    if not math.isfinite(product):
        return True
    if product == 0.0:
        return first != 0.0 and second != 0.0
    extremes = _FLOAT_EXTREMES.get(tag)
    if extremes is None:
        return False
    max_finite, min_subnormal, min_normal = extremes
    if abs(product) > max_finite or abs(product) <= min_subnormal * 0.5:
        return True
    if abs(product) < min_normal:
        return True
    for operand in (first, second):
        magnitude = abs(operand)
        if magnitude > 0.0 and (magnitude < min_normal or magnitude > max_finite):
            return True
    return False


def _add_const_refused(first: float, second: float, tag: str) -> bool:
    total = first + second
    if not math.isfinite(total):
        return True
    extremes = _FLOAT_EXTREMES.get(tag)
    if extremes is None:
        return False
    return abs(total) > extremes[0]


# Reciprocal boundary (MKT-1324, MKT-1309 slice B audit): ``x / c`` rewritten
# to ``x * (1 / c)`` precomputes the reciprocal once in the target dtype, so
# a reciprocal that is nonfinite, zero, or subnormal in that dtype destroys
# precision the sequential division keeps (measured eager: bfloat16
# c=3e38, x=1e20 differs by 0.51% relative; float16 c=1e-6, x=0.001 folds
# to inf where sequential division is 987.5). The operand side mirrors
# slice A: sequential division casts ``c`` onto the dtype grid first, so a
# subnormal or over-maximum ``c`` has already been rounded (or materialised
# as inf) before the division, while the folded reciprocal is taken from
# the ideal value (measured bfloat16 c=5e-39 with normal reciprocal 2e38,
# x=1: 1.32% relative). A reciprocal exactly at the smallest normal, and
# operands at or inside the normal range, still fire. This supplements the
# legacy ``|c| > 1e-12`` gate; apart from the float64 nonfinite/zero
# reciprocal check above it stays the only check for unknown dtypes.
# Tensor constants take the per-element analogue guard below (MKT-1331).
def _div_recip_refused(const_value: float, tag: str) -> bool:
    recip = 1.0 / const_value
    if not math.isfinite(recip) or recip == 0.0:
        return True
    extremes = _FLOAT_EXTREMES.get(tag)
    if extremes is None:
        return False
    recip_mag = abs(recip)
    if recip_mag > extremes[0] or recip_mag < extremes[2]:
        return True
    const_mag = abs(const_value)
    return const_mag < extremes[2] or const_mag > extremes[0]


# Tensor-constant bounds (MKT-1331, MKT-1309 item (4)): a tensor constant
# carries no ``scalar_val``, so the scalar guards above cannot see its
# elements. The lifter now summarises each lifted tensor constant as
# ``(max_abs, min_nonzero_abs, has_zero)`` on ``ClassMeta.const_bounds``
# (both engines mirror the field); a scalar constant's bounds are derived
# from its value. The tensor guards below are the per-element analogues of
# the scalar guards, evaluated on those summaries: they refuse when *some*
# broadcast element pair could cross the boundary (overflow, subnormal
# nonzero product/reciprocal), which is conservative -- the extreme
# elements of the two operands need not be the ones broadcast together.
# Tensor elements are already stored on the target dtype grid, so unlike
# the scalar path there is no operand-side rounding check for tensor
# operands (measured: stored subnormal divisors reciprocate exactly as
# sequential division uses them); a *scalar* operand in a mixed fold keeps
# the scalar operand check. Measured eager divergences (sequential dtype
# ops vs the folded dtype form): mul subnormal product f32 1.91% relative,
# bf16 7.98%; mul overflow product f32/f16 finite-vs-inf; add overflow sum
# f32/f16/bf16/f64 finite-vs-inf; div subnormal reciprocal bf16 0.51%,
# f32 3.3e-05, f64 9.5e-14 and reciprocal overflow finite-vs-inf; absorb
# scale*weight overflow finite-vs-inf and subnormal scale*weight f32 1.9%.
# Unknown bounds (a constant the lifter never summarised) decline the fold:
# without element data no boundary can be ruled out.
def _meta_const_bounds(meta: ClassMeta) -> tuple[float, float, bool] | None:
    if meta.scalar_val is not None:
        magnitude = abs(float(meta.scalar_val))
        return (magnitude, magnitude if magnitude > 0.0 else math.inf, magnitude == 0.0)
    return meta.const_bounds


def _product_const_bounds(
    first: tuple[float, float, bool], second: tuple[float, float, bool]
) -> tuple[float, float, bool]:
    return (
        first[0] * second[0],
        first[1] * second[1],
        first[2] or second[2],
    )


def _matmul_const_bounds(
    left: ClassMeta, right: ClassMeta, contraction: Any
) -> tuple[float, float, bool] | None:
    """Sound max bound for a constant matmul result (MKT-1331).

    Every output element is a sum of ``contraction`` products, so its
    magnitude is at most ``K * max_a * max_b``. No nonzero lower bound is
    sound (products can cancel), recorded as the ``0.0`` sentinel, and a
    zero element cannot be ruled out: downstream mul/div/absorb guards
    refuse on the sentinel while the add guard, which reads only the max,
    still fires for safe sums.
    """
    if isinstance(contraction, bool) or not isinstance(contraction, int):
        return None
    left_bounds = _meta_const_bounds(left)
    right_bounds = _meta_const_bounds(right)
    if left_bounds is None or right_bounds is None:
        return None
    return (float(contraction) * left_bounds[0] * right_bounds[0], 0.0, True)


def _scalar_operand_refused(meta: ClassMeta, tag: str) -> bool:
    """Scalar-operand side of the tensor guards (tensor operands skip it)."""
    if meta.scalar_val is None:
        return False
    extremes = _FLOAT_EXTREMES.get(tag)
    if extremes is None:
        return False
    magnitude = abs(float(meta.scalar_val))
    return magnitude > 0.0 and (magnitude < extremes[2] or magnitude > extremes[0])


def _tensor_bounds_or_none(
    first_meta: ClassMeta, second_meta: ClassMeta
) -> tuple[tuple[float, float, bool], tuple[float, float, bool]] | None:
    first = _meta_const_bounds(first_meta)
    second = _meta_const_bounds(second_meta)
    if first is None or second is None:
        return None
    return first, second


def _mul_tensor_const_refused(
    first_meta: ClassMeta, second_meta: ClassMeta, bounds: tuple[tuple[float, float, bool], tuple[float, float, bool]], tag: str
) -> bool:
    if _scalar_operand_refused(first_meta, tag) or _scalar_operand_refused(second_meta, tag):
        return True
    extremes = _FLOAT_EXTREMES.get(tag)
    max_finite = extremes[0] if extremes is not None else 1.7976931348623157e308
    product_max = bounds[0][0] * bounds[1][0]
    if not math.isfinite(product_max) or product_max > max_finite:
        return True
    if extremes is not None and bounds[0][1] * bounds[1][1] < extremes[2]:
        return True
    return False


def _add_tensor_const_refused(
    bounds: tuple[tuple[float, float, bool], tuple[float, float, bool]], tag: str
) -> bool:
    extremes = _FLOAT_EXTREMES.get(tag)
    max_finite = extremes[0] if extremes is not None else 1.7976931348623157e308
    total_max = bounds[0][0] + bounds[1][0]
    return not math.isfinite(total_max) or total_max > max_finite


def _div_tensor_const_refused(
    bounds: tuple[float, float, bool], tag: str
) -> bool:
    if bounds[2]:
        return True
    extremes = _FLOAT_EXTREMES.get(tag)
    max_finite = extremes[0] if extremes is not None else 1.7976931348623157e308
    recip_max = math.inf if bounds[1] == 0.0 else 1.0 / bounds[1] if bounds[1] != math.inf else 0.0
    if not math.isfinite(recip_max) or recip_max > max_finite:
        return True
    recip_min = 0.0 if bounds[0] == math.inf else 1.0 / bounds[0] if bounds[0] > 0.0 else math.inf
    if recip_min == 0.0:
        return True
    return extremes is not None and recip_min < extremes[2]


def _matmul_intermediate_refused(
    bounds: tuple[float, float, bool] | None, tag: str
) -> bool:
    """Whether a synthesized matmul intermediate must be refused (MKT-1364).

    ``matmul_assoc_*`` and ``affine_matmul_collapse`` materialise a product of
    two operands (``Y @ Z``, ``X @ Y``, ``A @ B``, ``b @ B``) in the target
    dtype before the outer matmul consumes it, so an intermediate whose sound
    ``_matmul_const_bounds`` bound crosses the dtype maximum overflows where
    the sequential form stays finite (measured finite-vs-inf in float32 and
    float16; see the MKT-1364 tests). A bound lying wholly below the smallest
    normal likewise refuses: every nonzero intermediate element is then
    subnormal with reduced mantissa (measured float32 reassociation differs
    1.9% from sequential eager) while the sequential intermediates can stay
    normal. ``bounds is None`` (a runtime operand, or a constant the lifter
    never summarised) proves nothing either way and keeps the legacy fire:
    no static guard can distinguish the overflowing runtime values from the
    ordinary ones, and refusing every unbounded reassociation would retire
    the rules. Unknown dtypes fall back to the float64 maximum with no
    subnormal leg, mirroring the tensor mul guard.
    """
    if bounds is None:
        return False
    extremes = _FLOAT_EXTREMES.get(tag)
    max_finite = extremes[0] if extremes is not None else 1.7976931348623157e308
    if not math.isfinite(bounds[0]) or bounds[0] > max_finite:
        return True
    return extremes is not None and 0.0 < bounds[0] < extremes[2]


def _add_intermediate_refused(first_meta: ClassMeta, second_meta: ClassMeta, tag: str) -> bool:
    """Whether a synthesized ``A + B`` branch-merge intermediate is refused.

    The merge rules materialise ``A + B`` (and ``b1 + b2``) in the target
    dtype before the shared ``X @`` consumes it; when both summands carry
    const bounds and their max-magnitude sum crosses the dtype maximum the
    merged sum overflows where both sequential branches stay finite. Unknown
    bounds keep the legacy fire (see `_matmul_intermediate_refused`).
    """
    bounds = _tensor_bounds_or_none(first_meta, second_meta)
    if bounds is None:
        return False
    return _add_tensor_const_refused(bounds, tag)


def _scalar_zero_sign(meta: ClassMeta) -> int:
    """Sign of an exact-zero scalar: ``-1`` for ``-0.0``, ``+1`` for ``+0.0``.

    Returns ``0`` for a missing or nonzero scalar value. ``float`` equality
    alone cannot distinguish the two zero spellings, but the sign bit can:
    ``x + (-0.0)`` is exact for every ``x`` while ``x + (+0.0)`` flips a
    negative-zero input, and dually for subtraction (MKT-1306). The check
    is exact (no tolerance): a tiny nonzero scalar is not a zero identity.
    """
    if meta.scalar_val is None:
        return 0
    value = float(meta.scalar_val)
    if value != 0.0:
        return 0
    return -1 if math.copysign(1.0, value) < 0.0 else 1


def _is_complex_meta(meta: ClassMeta) -> bool:
    """Whether a class is known complex-typed (unknown dtype stays real)."""
    return _dtype_tag(meta.dtype) in ("complex64", "complex128")


def _resolved_expand_shape(
    input_shape: tuple[int, ...], sizes: tuple[Any, ...]
) -> tuple[int, ...] | None:
    """Target shape of ``expand(sizes)`` over a concrete *input_shape*.

    PyTorch right-aligns ``sizes`` (a shorter list keeps the leading input
    extents; a longer list pads the input with leading ones) and ``-1``
    keeps the aligned input extent. Returns ``None`` for any size that is
    not a non-bool int ``>= -1``.
    """
    if any(
        isinstance(size, bool) or not isinstance(size, int) or size < -1
        for size in sizes
    ):
        return None
    if len(sizes) < len(input_shape):
        lead = input_shape[: len(input_shape) - len(sizes)]
        aligned = input_shape[len(input_shape) - len(sizes) :]
    else:
        lead = ()
        aligned = (1,) * (len(sizes) - len(input_shape)) + tuple(input_shape)
    return lead + tuple(
        int(size) if int(size) != -1 else int(aligned[index])
        for index, size in enumerate(sizes)
    )


def _apply_expand_identity(eg: Any, cid: int, subst: dict[str, int]) -> int | None:
    """``expand(x) -> x`` when the broadcast target is exactly x's shape.

    An expand to the input's own shape is a view with the input's shape and
    strides (no extent grows, no stride-0 axis appears), so folding it is
    value- and layout-identical and layout chains above it compose through
    the producer (MKT-1349). Any true broadcast (a grown extent, or a new
    leading axis) declines: duplication is not representable in the slot
    algebra and the expand e-node stays the layout root.
    """
    input_shape = _concrete(eg, subst["x"])
    if input_shape is None or _concrete(eg, cid) != input_shape:
        return None
    for node in eg.classes[cid].nodes:
        if node.op != "expand" or len(node.args) != 1:
            continue
        if eg.find(node.args[0]) != eg.find(subst["x"]):
            continue
        if len(node.attrs) != 1 or not isinstance(node.attrs[0], (tuple, list)):
            continue
        if _resolved_expand_shape(input_shape, tuple(node.attrs[0])) == input_shape:
            return eg.find(subst["x"])
    return None


# -- MKT-205: contraction, concat, slice, and conv algebraic helpers ----------

#: ``slice`` e-node guard value: 1 marks a slice whose base is a single-use
#: matmul, so rewriting it to a weight-column matmul cannot duplicate work.
PRUNABLE_SLICE = 1
#: ``slice`` e-node guard value: 0 marks any other static slice.
PLAIN_SLICE = 0


def _int_attrs(node: ENode) -> tuple[int, ...] | None:
    """Positional integer attributes of an e-node, or ``None`` if any is not an int."""
    out: list[int] = []
    for value in node.attrs:
        if isinstance(value, bool) or not isinstance(value, int):
            return None
        out.append(int(value))
    return tuple(out)


def static_slice_bounds(
    shape: tuple[Any, ...] | None, index: Any
) -> tuple[int, int, int] | None:
    """Normalise a static single-axis slice to ``(axis, start, end)``.

    Accepted form: a tuple index (or one bare ``slice``) with at most one
    non-full entry, which must be a ``slice`` with ``step`` of ``None``/``1``
    and non-negative integer bounds that keep the result non-empty inside the
    concrete input shape. ``Ellipsis`` expands to full slices. Everything else
    -- integer indexing (which drops an axis), advanced/boolean/tensor
    indexing, ``None`` new axes, negative bounds, any other step, symbolic
    bounds, unknown shapes, or a full slice (which is not a selection at all)
    -- returns ``None``.
    """
    if not isinstance(shape, tuple) or not shape:
        return None
    if any(isinstance(dim, bool) or not isinstance(dim, int) for dim in shape):
        return None
    if isinstance(index, slice):
        index = (index,)
    if not isinstance(index, tuple) or not index:
        return None
    if sum(1 for item in index if item is Ellipsis) > 1:
        return None
    expanded: list[Any] = []
    for item in index:
        if item is Ellipsis:
            others = len(index) - 1
            expanded.extend([slice(None)] * max(len(shape) - others, 0))
        else:
            expanded.append(item)
    if len(expanded) > len(shape):
        return None
    full = slice(None, None, None)
    axis: int | None = None
    bounds: tuple[int, int] | None = None
    for position, item in enumerate(expanded):
        if not isinstance(item, slice):
            return None
        if item == full:
            continue
        if axis is not None:
            return None
        if item.step not in (None, 1):
            return None
        for bound in (item.start, item.stop):
            if bound is not None and (
                isinstance(bound, bool) or not isinstance(bound, int) or bound < 0
            ):
                return None
        size = shape[position]
        start = 0 if item.start is None else item.start
        stop = size if item.stop is None else item.stop
        if start >= size or stop > size or start >= stop:
            return None
        axis, bounds = position, (start, stop)
    if axis is None or bounds is None:
        return None
    return (axis, bounds[0], bounds[1])


def _cat_node(eg: Any, cid: int, first: int, second: int) -> int | None:
    """Dim attribute of the first ``cat(first, second)`` e-node in ``cid``."""
    for node in eg.classes[eg.find(cid)].nodes:
        if node.op != "cat" or len(node.args) != 2 or len(node.attrs) != 1:
            continue
        if eg.find(node.args[0]) != first or eg.find(node.args[1]) != second:
            continue
        dim = node.attrs[0]
        if isinstance(dim, bool) or not isinstance(dim, int):
            return None
        return int(dim)
    return None


def _shapes_of(eg: Any, cids: tuple[int, ...]) -> tuple[tuple[int, ...], ...] | None:
    """Concrete integer shapes of every class, or ``None`` if any is not concrete."""
    shapes: list[tuple[int, ...]] = []
    for cid in cids:
        shape = _concrete(eg, cid)
        if shape is None:
            return None
        shapes.append(shape)
    return tuple(shapes)


def _first_matmul(eg: Any, cid: int, x: int, w: int) -> ENode | None:
    """First ``matmul(x, w)`` e-node in ``cid``, or ``None``."""
    for node in eg.classes[eg.find(cid)].nodes:
        if node.op != "matmul" or len(node.args) != 2:
            continue
        if eg.find(node.args[0]) == x and eg.find(node.args[1]) == w:
            return node
    return None


def _concat_matmul_fuse(eg: Any, cid: int, subst: dict[str, int]) -> int | None:
    """``cat([X, Y], -1) @ cat([Wx; Wy], 0) -> X @ Wx + Y @ Wy``.

    The two concatenations must be along the contraction axis of a 2-D weight
    and the operand axis of the right-hand side, the branch widths must agree,
    and the batch extents of ``X`` and ``Y`` must match exactly (a batched
    concatenation of broadcastable operands is not this rewrite).
    """
    x, y, wx, wy = (
        eg.find(subst[name]) for name in ("x", "y", "wx", "wy")
    )
    shapes = _shapes_of(eg, (x, y, wx, wy))
    if shapes is None:
        return None
    sx, sy, swx, swy = shapes
    if len(sx) < 2 or len(sx) != len(sy) or len(swx) != 2 or len(swy) != 2:
        return None
    if sx[:-1] != sy[:-1] or swx[1] != swy[1]:
        return None
    if sx[-1] != swx[0] or sy[-1] != swy[0]:
        return None
    matched = False
    for node in eg.classes[cid].nodes:
        if node.op != "matmul" or len(node.args) != 2:
            continue
        left, right = eg.find(node.args[0]), eg.find(node.args[1])
        if _cat_node(eg, left, x, y) != len(sx) - 1:
            continue
        if _cat_node(eg, right, wx, wy) != 0:
            continue
        matched = True
        break
    if not matched:
        return None
    mx, my, mwx, mwy = (eg.classes[c].meta for c in (x, y, wx, wy))
    out_shape = sx[:-1] + (swx[1],)
    mm_x = eg.add(
        ENode("matmul", (x, wx)),
        ClassMeta(shape=out_shape, dtype=mx.dtype, is_const=mx.is_const and mwx.is_const),
    )
    mm_y = eg.add(
        ENode("matmul", (y, wy)),
        ClassMeta(shape=out_shape, dtype=my.dtype, is_const=my.is_const and mwy.is_const),
    )
    return eg.add(ENode("add", (mm_x, mm_y)), eg.classes[cid].meta)


def _concat_matmul_split(eg: Any, cid: int, subst: dict[str, int]) -> int | None:
    """``X @ Wx + Y @ Wy -> cat([X, Y], -1) @ cat([Wx; Wy], 0)`` (the reverse).

    Same shape guards as the fuse rule. The equality is added either way, so
    extraction -- not rule order -- decides which form ships.
    """
    x, y, wx, wy = (
        eg.find(subst[name]) for name in ("x", "y", "wx", "wy")
    )
    shapes = _shapes_of(eg, (x, y, wx, wy))
    if shapes is None:
        return None
    sx, sy, swx, swy = shapes
    if len(sx) < 2 or len(sx) != len(sy) or len(swx) != 2 or len(swy) != 2:
        return None
    if sx[:-1] != sy[:-1] or swx[1] != swy[1]:
        return None
    if sx[-1] != swx[0] or sy[-1] != swy[0]:
        return None
    mx, my, mwx, mwy = (eg.classes[c].meta for c in (x, y, wx, wy))
    cat_x = eg.add(
        ENode("cat", (x, y), (len(sx) - 1,)),
        ClassMeta(
            shape=sx[:-1] + (sx[-1] + sy[-1],),
            dtype=mx.dtype,
            is_const=mx.is_const and my.is_const,
        ),
    )
    cat_w = eg.add(
        ENode("cat", (wx, wy), (0,)),
        ClassMeta(
            shape=(swx[0] + swy[0], swx[1]),
            dtype=mwx.dtype,
            is_const=mwx.is_const and mwy.is_const,
        ),
    )
    return eg.add(ENode("matmul", (cat_x, cat_w)), eg.classes[cid].meta)


def _matmul_concat_fuse(eg: Any, cid: int, subst: dict[str, int]) -> int | None:
    """``cat([X @ W1, X @ W2], -1) -> X @ cat([W1, W2], -1)``.

    Only the last-axis case is a matmul: concatenating over any other axis
    would interleave rows, not features.
    """
    x, w1, w2 = (eg.find(subst[name]) for name in ("x", "w1", "w2"))
    shapes = _shapes_of(eg, (x, w1, w2))
    if shapes is None:
        return None
    sx, sw1, sw2 = shapes
    if not sx or len(sw1) != 2 or len(sw2) != 2:
        return None
    if sw1[0] != sw2[0] or sx[-1] != sw1[0]:
        return None
    matched = False
    for node in eg.classes[cid].nodes:
        if node.op != "cat" or len(node.args) != 2 or len(node.attrs) != 1:
            continue
        if node.attrs[0] != len(sx) - 1:
            continue
        if _first_matmul(eg, eg.find(node.args[0]), x, w1) is None:
            continue
        if _first_matmul(eg, eg.find(node.args[1]), x, w2) is None:
            continue
        matched = True
        break
    if not matched:
        return None
    mx, mw1, mw2 = (eg.classes[c].meta for c in (x, w1, w2))
    cat_w = eg.add(
        ENode("cat", (w1, w2), (1,)),
        ClassMeta(
            shape=(sw1[0], sw1[1] + sw2[1]),
            dtype=mw1.dtype,
            is_const=mw1.is_const and mw2.is_const,
        ),
    )
    return eg.add(ENode("matmul", (x, cat_w)), eg.classes[cid].meta)


def _slice_matmul(eg: Any, cid: int, subst: dict[str, int]) -> int | None:
    """``(X @ W)[..., a:b] -> X @ W[:, a:b]`` for a single-use matmul.

    The slice must be a prunable static column selection (guard attribute 1,
    set by the lifting pass only when the matmul has exactly one consumer),
    the operand must be a 2-D weight, and the bounds must lie inside its
    output-feature extent. Rewriting to the pruned weight keeps the same
    values while the runtime contraction and the weight storage shrink to the
    selected columns.
    """
    x, w = eg.find(subst["x"]), eg.find(subst["w"])
    shapes = _shapes_of(eg, (x, w))
    if shapes is None:
        return None
    sx, sw = shapes
    if len(sx) < 2 or len(sw) != 2 or sx[-1] != sw[0]:
        return None
    bounds: tuple[int, int, int] | None = None
    for node in eg.classes[cid].nodes:
        if node.op != "slice" or len(node.args) != 1:
            continue
        attrs = _int_attrs(node)
        if attrs is None or len(attrs) != 4 or attrs[3] != PRUNABLE_SLICE:
            continue
        if _first_matmul(eg, eg.find(node.args[0]), x, w) is None:
            continue
        bounds = (attrs[0], attrs[1], attrs[2])
        break
    if bounds is None:
        return None
    axis, start, end = bounds
    if axis != len(sx) - 1 or not 0 <= start < end <= sw[1]:
        return None
    mx, mw = eg.classes[x].meta, eg.classes[w].meta
    sliced = eg.add(
        ENode("slice", (w,), (1, start, end, PLAIN_SLICE)),
        ClassMeta(shape=(sw[0], end - start), dtype=mw.dtype, is_const=mw.is_const),
    )
    return eg.add(
        ENode("matmul", (x, sliced)),
        ClassMeta(shape=eg.classes[cid].meta.shape, dtype=mx.dtype),
    )


def _conv_node(eg: Any, cid: int, args: tuple[int, ...]) -> tuple[int, ...] | None:
    """Attributes of the first ``conv2d`` e-node in ``cid`` over exactly ``args``."""
    for node in eg.classes[eg.find(cid)].nodes:
        if node.op != "conv2d" or len(node.args) != len(args):
            continue
        if tuple(eg.find(arg) for arg in node.args) != args:
            continue
        attrs = _int_attrs(node)
        if attrs is None or len(attrs) != 7:
            return None
        return attrs
    return None


def _conv1x1_to_matmul(eg: Any, cid: int, subst: dict[str, int], biased: bool) -> int | None:
    """``1x1 conv2d`` on ``[B, C, H, W]`` equal to a channel matmul plus layout.

    Only the pointwise case is this rewrite: kernel ``1x1``, unit stride,
    zero padding, unit dilation, one group, and concrete extents. The emitted
    chain is ``reshape -> transpose -> matmul -> (bias add) -> reshape ->
    permute`` so the output stays channels-first ``[B, O, H, W]``.
    """
    names = ("x", "w", "b") if biased else ("x", "w")
    x, w = eg.find(subst["x"]), eg.find(subst["w"])
    args = (x, w) if not biased else (x, w, eg.find(subst["b"]))
    attrs = _conv_node(eg, cid, args)
    if attrs is None:
        return None
    stride_h, stride_w, pad_h, pad_w, dil_h, dil_w, groups = attrs
    if (stride_h, stride_w, pad_h, pad_w, dil_h, dil_w, groups) != (1, 1, 0, 0, 1, 1, 1):
        return None
    shapes = _shapes_of(eg, (x, w))
    if shapes is None:
        return None
    sx, sw = shapes
    if len(sx) != 4 or len(sw) != 4:
        return None
    batch, channels, height, width = sx
    out_channels, in_channels, kh, kw = sw
    if kh != 1 or kw != 1 or in_channels != channels:
        return None
    mx, mw = eg.classes[x].meta, eg.classes[w].meta
    if biased:
        sb = _concrete(eg, eg.find(subst["b"]))
        if sb is None or sb != (out_channels,):
            return None
        mb = eg.classes[eg.find(subst["b"])].meta
        combined_const = mx.is_const and mw.is_const and mb.is_const
    else:
        combined_const = mx.is_const and mw.is_const
    spatial = height * width
    x_rows = eg.add(
        ENode("reshape", (x,), ((batch, channels, spatial),)),
        ClassMeta(shape=(batch, channels, spatial), dtype=mx.dtype, is_const=mx.is_const),
    )
    x_t = eg.add(
        ENode("transpose", (x_rows,), (1, 2)),
        ClassMeta(shape=(batch, spatial, channels), dtype=mx.dtype, is_const=mx.is_const),
    )
    w_rows = eg.add(
        ENode("reshape", (w,), ((out_channels, in_channels),)),
        ClassMeta(shape=(out_channels, in_channels), dtype=mw.dtype, is_const=mw.is_const),
    )
    w_t = eg.add(
        ENode("transpose", (w_rows,), (0, 1)),
        ClassMeta(shape=(in_channels, out_channels), dtype=mw.dtype, is_const=mw.is_const),
    )
    mm = eg.add(
        ENode("matmul", (x_t, w_t)),
        ClassMeta(
            shape=(batch, spatial, out_channels),
            dtype=mx.dtype,
            is_const=mx.is_const and mw.is_const,
        ),
    )
    current = mm
    if biased:
        current = eg.add(
            ENode("add", (mm, eg.find(subst["b"]))),
            ClassMeta(
                shape=(batch, spatial, out_channels),
                dtype=mx.dtype,
                is_const=combined_const,
            ),
        )
    shaped = eg.add(
        ENode("reshape", (current,), ((batch, height, width, out_channels),)),
        ClassMeta(
            shape=(batch, height, width, out_channels),
            dtype=mx.dtype,
            is_const=combined_const,
        ),
    )
    return eg.add(
        ENode("permute", (shaped,), ((0, 3, 1, 2),)),
        eg.classes[cid].meta,
    )



def _matmul_dtypes_proven(eg: Any, cid: int, cids: tuple[int, ...]) -> bool:
    """Whether every operand class and the result class share one known dtype.

    The MKT-1377 spanning rules decline on unknown or mixed dtype tags: the
    meta must prove the file's operands are one matmul dtype family before a
    reassociation may be added (the MKT-1368 extraction guard stays the
    second line of defence and is untouched).
    """
    tags = {_known_dtype_tag(eg.classes[eg.find(c)].meta.dtype) for c in (cid, *cids)}
    return len(tags) == 1 and "" not in tags


def _last_two_swap_perm(rank: int) -> tuple[int, ...]:
    return tuple(range(rank - 2)) + (rank - 1, rank - 2)


def _is_last_two_swap_layout(node: ENode, layout_op: str, rank: int) -> bool:
    """Whether a ``transpose``/``permute`` node swaps exactly the last two axes."""
    if rank < 2 or len(node.args) != 1:
        return False
    if layout_op == "transpose":
        if len(node.attrs) != 2:
            return False
        d0, d1 = node.attrs
        if (
            isinstance(d0, bool)
            or isinstance(d1, bool)
            or not isinstance(d0, int)
            or not isinstance(d1, int)
        ):
            return False
        return {d0 % rank, d1 % rank} == {rank - 2, rank - 1}
    if layout_op == "permute":
        if len(node.attrs) != 1 or not isinstance(node.attrs[0], (tuple, list)):
            return False
        dims = tuple(node.attrs[0])
        if any(isinstance(d, bool) or not isinstance(d, int) for d in dims):
            return False
        return dims == _last_two_swap_perm(rank)
    return False


def _layout_matmul_node(
    eg: Any, operand: int, meta: ClassMeta, shape: tuple[int, ...], layout_op: str, rank: int
) -> int:
    if layout_op == "transpose":
        attrs: tuple[Any, ...] = (rank - 2, rank - 1)
    else:
        attrs = (_last_two_swap_perm(rank),)
    return eg.add(
        ENode(layout_op, (operand,), attrs),
        ClassMeta(shape=shape, dtype=meta.dtype, is_const=meta.is_const),
    )


def _permute_matmul_duality(eg: Any, cid: int, subst: dict[str, int]) -> int | None:
    """``permute(A @ B, last-two-swap) -> permute(B) @ permute(A)`` (MKT-1377).

    The permute spelling of the transpose-of-product pushdown: the attention
    ``K^T``/scores idioms spell the swap as ``permute(..., (0, 2, 1))``-style
    literal tuples, which the transpose-spelling duality never matches.
    Guards mirror that rule and additionally require one proven dtype:
    concrete equal-rank operands, exactly equal batch prefixes, matching
    contraction, the exact literal last-two-swap permutation (negative or
    batch-swapping spellings decline), and the exact permuted result shape.
    """
    x, y = eg.find(subst["x"]), eg.find(subst["y"])
    for node in eg.classes[cid].nodes:
        if node.op != "permute" or len(node.args) != 1:
            continue
        if _first_matmul(eg, eg.find(node.args[0]), x, y) is None:
            continue
        sx = _concrete(eg, x)
        sy = _concrete(eg, y)
        if sx is None or sy is None or len(sx) < 2 or len(sx) != len(sy):
            continue
        if not _is_last_two_swap_layout(node, "permute", len(sx)):
            continue
        if sx[:-2] != sy[:-2] or sx[-1] != sy[-2]:
            continue
        if _concrete(eg, cid) != sx[:-2] + (sy[-1], sx[-2]):
            continue
        if not _matmul_dtypes_proven(eg, cid, (x, y)):
            continue
        mx, my = eg.classes[x].meta, eg.classes[y].meta
        perm = _last_two_swap_perm(len(sx))
        py = _layout_matmul_node(eg, y, my, sy[:-2] + (sy[-1], sy[-2]), "permute", len(sx))
        px = _layout_matmul_node(eg, x, mx, sx[:-2] + (sx[-1], sx[-2]), "permute", len(sx))
        return eg.add(ENode("matmul", (py, px)), eg.classes[cid].meta)
    return None


def _matmul_layout_assoc(
    eg: Any, cid: int, subst: dict[str, int], layout_op: str, right: bool
) -> int | None:
    """Associativity spanning a transpose/permute of an inner product (MKT-1377).

    Right: ``layout(X @ Y) @ Z -> layout(Y) @ (layout(X) @ Z)``.
    Left: ``X @ layout(Y @ Z) -> (X @ layout(Z)) @ layout(Y)``.
    ``layout`` is a last-two-axes transpose or the exact literal permute
    spelling of that swap. Guards: concrete shapes, one rank and one exact
    batch prefix across all three operands (no broadcasting is guessed),
    both contraction axes matching, the exact reassociated result shape on
    the matched class, one proven dtype across operands and result, and the
    MKT-1364 synthesized-intermediate const-bounds refusal for the new
    inner product. The layout node is tied to the matched inner matmul, so a
    class holding several layout spellings cannot fire on the wrong pair.
    """
    x, y, z = eg.find(subst["x"]), eg.find(subst["y"]), eg.find(subst["z"])
    sx, sy, sz = _concrete(eg, x), _concrete(eg, y), _concrete(eg, z)
    if sx is None or sy is None or sz is None:
        return None
    if len(sx) < 2 or len(sy) != len(sx) or len(sz) != len(sx):
        return None
    if sx[:-2] != sy[:-2] or sy[:-2] != sz[:-2]:
        return None
    batch = sx[:-2]
    if right:
        if sx[-1] != sy[-2] or sx[-2] != sz[-2]:
            return None
        if _concrete(eg, cid) != batch + (sy[-1], sz[-1]):
            return None
        inner_pair = (x, y)
    else:
        if sy[-1] != sz[-2] or sz[-1] != sx[-1]:
            return None
        if _concrete(eg, cid) != batch + (sx[-2], sy[-2]):
            return None
        inner_pair = (y, z)
    if not _matmul_dtypes_proven(eg, cid, (x, y, z)):
        return None
    rank = len(sx)
    matched = False
    for outer in eg.classes[cid].nodes:
        if outer.op != "matmul" or len(outer.args) != 2:
            continue
        if right:
            if eg.find(outer.args[1]) != z:
                continue
            layout_root = eg.find(outer.args[0])
        else:
            if eg.find(outer.args[0]) != x:
                continue
            layout_root = eg.find(outer.args[1])
        for layout_node in eg.classes[layout_root].nodes:
            if layout_node.op != layout_op or len(layout_node.args) != 1:
                continue
            if not _is_last_two_swap_layout(layout_node, layout_op, rank):
                continue
            if _first_matmul(eg, eg.find(layout_node.args[0]), *inner_pair) is None:
                continue
            matched = True
            break
        if matched:
            break
    if not matched:
        return None
    mx, my, mz = eg.classes[x].meta, eg.classes[y].meta, eg.classes[z].meta
    cid_meta = eg.classes[cid].meta
    if right:
        bounds = _matmul_const_bounds(mx, mz, sx[-2])
        if _matmul_intermediate_refused(bounds, _const_float_tag(cid_meta.dtype, mx.dtype)):
            return None
        lx = _layout_matmul_node(eg, x, mx, batch + (sx[-1], sx[-2]), layout_op, rank)
        inner = eg.add(
            ENode("matmul", (lx, z)),
            ClassMeta(
                shape=batch + (sx[-1], sz[-1]),
                dtype=mx.dtype,
                is_const=mx.is_const and mz.is_const,
                const_bounds=bounds,
            ),
        )
        ly = _layout_matmul_node(eg, y, my, batch + (sy[-1], sy[-2]), layout_op, rank)
        return eg.add(ENode("matmul", (ly, inner)), cid_meta)
    bounds = _matmul_const_bounds(mx, mz, sx[-1])
    if _matmul_intermediate_refused(bounds, _const_float_tag(cid_meta.dtype, mx.dtype)):
        return None
    lz = _layout_matmul_node(eg, z, mz, batch + (sz[-1], sz[-2]), layout_op, rank)
    inner = eg.add(
        ENode("matmul", (x, lz)),
        ClassMeta(
            shape=batch + (sx[-2], sz[-2]),
            dtype=mx.dtype,
            is_const=mx.is_const and mz.is_const,
            const_bounds=bounds,
        ),
    )
    ly = _layout_matmul_node(eg, y, my, batch + (sy[-1], sy[-2]), layout_op, rank)
    return eg.add(ENode("matmul", (inner, ly)), cid_meta)


# Identity of the apply wrapper created by :func:`_frozen`. The bridge uses it
# to decide whether a rule is the canonical standard rule: a caller can keep a
# standard rule's name and pattern while supplying a different ``apply_fn``, and
# that rule must run through the Python-driven loop instead of being silently
# replaced by the native implementation.
_STANDARD_RULE_MARKER = object()


def _frozen(fn: Callable[[EGraph, int, dict[str, int]], int | None]) -> Callable[..., int | None]:
    """Wrap a standard rule so it observes class metadata at rule entry.

    The wrapper hands the rule a :class:`FrozenMatch`, a view of the graph whose
    metadata was copied before the rule performed any ``add``. This is the
    reference semantics the native engine implements: a rule never observes
    metadata merged by its own mutations, and rule outcomes do not depend on
    read order. Custom rules built outside this module are applied against the
    live graph, which keeps the public ``RewriteRule`` contract unchanged.
    """

    @functools.wraps(fn)
    def apply(eg: EGraph, cid: int, subst: dict[str, int]) -> int | None:
        view: FrozenMatch = freeze_match(eg, cid, subst)
        return fn(view, cid, subst)  # type: ignore[arg-type]

    setattr(apply, "_markat_standard_rule", _STANDARD_RULE_MARKER)
    return apply


def is_standard_rule_apply_fn(fn: Callable[..., Any]) -> bool:
    """Whether ``fn`` is a frozen wrapper this module created.

    The native engine may only substitute its own rule for a rule whose name,
    pattern, *and* behaviour are the canonical standard rule. A caller-supplied
    ``apply_fn`` under a standard name is not eligible.
    """
    return getattr(fn, "_markat_standard_rule", None) is _STANDARD_RULE_MARKER


def build_standard_rules() -> list[RewriteRule]:
    """Construct the algebraic and symbolic tensor rewrite ruleset."""
    X, Y, Z, W = PatVar("x"), PatVar("y"), PatVar("z"), PatVar("w")
    rules: list[RewriteRule] = []

    # 1. Additive & Multiplicative Identities / Annihilation
    # MKT-1302: every fold that returns x requires the dtype-preserving
    # guard (result tag == x tag, both known, shapes equal). Without it,
    # int32 + 0.0 elided the op and silently dropped torch's float32
    # promotion. div_one gains the shape half of the guard it lacked.
    # sub_self folds only for floating scalars (see _FLOAT_DTYPES).
    # Signed zero (MKT-1306): add fires only for a -0.0 addend, sub only
    # for a +0.0 subtrahend; the other spelling flips a -0.0 input. Complex
    # classes are refused for every identity here: torch complex arithmetic
    # does not preserve component zero signs even for ``* 1`` / ``/ 1``.
    rules.append(
        RewriteRule(
            name="add_zero_right",
            lhs=PatOp("add", (X, Y)),
            apply_fn=lambda eg, cid, s: s["x"]
            if _scalar_zero_sign(eg.classes[s["y"]].meta) == -1
            and not _is_complex_meta(eg.classes[s["x"]].meta)
            and _identity_preserves_dtype(eg, cid, s["x"])
            else None,
        )
    )
    rules.append(
        RewriteRule(
            name="add_zero_left",
            lhs=PatOp("add", (Y, X)),
            apply_fn=lambda eg, cid, s: s["x"]
            if _scalar_zero_sign(eg.classes[s["y"]].meta) == -1
            and not _is_complex_meta(eg.classes[s["x"]].meta)
            and _identity_preserves_dtype(eg, cid, s["x"])
            else None,
        )
    )
    rules.append(
        RewriteRule(
            name="sub_zero",
            lhs=PatOp("sub", (X, Y)),
            apply_fn=lambda eg, cid, s: s["x"]
            if _scalar_zero_sign(eg.classes[s["y"]].meta) == 1
            and not _is_complex_meta(eg.classes[s["x"]].meta)
            and _identity_preserves_dtype(eg, cid, s["x"])
            else None,
        )
    )
    rules.append(
        RewriteRule(
            name="sub_self",
            lhs=PatOp("sub", (X, X)),
            apply_fn=lambda eg, cid, s: eg.add(
                ENode("scalar", (), (0.0,)),
                ClassMeta(shape=eg.classes[cid].meta.shape, is_const=True, scalar_val=0.0),
            )
            if eg.classes[cid].meta.shape == ()
            and _sub_self_preserves_dtype(eg, cid, s["x"])
            else None,
        )
    )
    rules.append(
        RewriteRule(
            name="mul_one_right",
            lhs=PatOp("mul", (X, Y)),
            apply_fn=lambda eg, cid, s: s["x"]
            if _is_scalar_close(eg.classes[s["y"]].meta, 1.0)
            and not _is_complex_meta(eg.classes[s["x"]].meta)
            and _identity_preserves_dtype(eg, cid, s["x"])
            else None,
        )
    )
    rules.append(
        RewriteRule(
            name="mul_one_left",
            lhs=PatOp("mul", (Y, X)),
            apply_fn=lambda eg, cid, s: s["x"]
            if _is_scalar_close(eg.classes[s["y"]].meta, 1.0)
            and not _is_complex_meta(eg.classes[s["x"]].meta)
            and _identity_preserves_dtype(eg, cid, s["x"])
            else None,
        )
    )
    rules.append(
        RewriteRule(
            name="div_one",
            lhs=PatOp("div", (X, Y)),
            apply_fn=lambda eg, cid, s: s["x"]
            if _is_scalar_close(eg.classes[s["y"]].meta, 1.0)
            and not _is_complex_meta(eg.classes[s["x"]].meta)
            and _identity_preserves_dtype(eg, cid, s["x"])
            else None,
        )
    )

    # 2. Involution: neg(neg(x)) -> x, contiguous(contiguous(x)) -> contiguous(x)
    rules.append(
        RewriteRule(
            name="double_neg",
            lhs=PatOp("neg", (PatOp("neg", (X,)),)),
            apply_fn=lambda eg, cid, s: s["x"],
        )
    )
    rules.append(
        RewriteRule(
            name="redundant_contiguous",
            lhs=PatOp("contiguous", (X,)),
            apply_fn=lambda eg, cid, s: s["x"],
        )
    )
    # MKT-1349: clone folds exactly like contiguous -- value-identical for
    # every lifted clone, because the load-bearing gate kept clones with a
    # direct opaque/output/contraction consumer out of the e-graph. The
    # fold is what makes layout rules see through clone chains
    # (permute -> clone -> permute composes, elementwise pushdown matches).
    rules.append(
        RewriteRule(
            name="redundant_clone",
            lhs=PatOp("clone", (X,)),
            apply_fn=lambda eg, cid, s: s["x"],
        )
    )
    rules.append(
        RewriteRule(
            name="expand_identity",
            lhs=PatOp("expand", (X,)),
            apply_fn=_apply_expand_identity,
        )
    )

    # 3. Consecutive scalar / elementwise multiplication folding: (x * c1) * c2 -> x * (c1 * c2)
    def _assoc_mul_const(eg: EGraph, cid: int, s: dict[str, int]) -> int | None:
        m_y = eg.classes[s["y"]].meta
        m_z = eg.classes[s["z"]].meta
        if m_y.is_const and m_z.is_const:
            comb_shape = _infer_broadcast_shape(m_y.shape, m_z.shape)
            if comb_shape is None and (m_y.shape is not None or m_z.shape is not None):
                return None
            comb_bounds: tuple[float, float, bool] | None = None
            if m_y.scalar_val is not None and m_z.scalar_val is not None:
                tag = _const_float_tag(eg.classes[cid].meta.dtype, m_y.dtype)
                if _mul_const_refused(float(m_y.scalar_val), float(m_z.scalar_val), tag):
                    return None
            else:
                # Tensor-constant path (MKT-1331): refuse when the element
                # bounds are unknown or some broadcast product could cross
                # the overflow/subnormal boundary.
                yzb = _tensor_bounds_or_none(m_y, m_z)
                if yzb is None:
                    return None
                tag = _const_float_tag(eg.classes[cid].meta.dtype, m_y.dtype)
                if _mul_tensor_const_refused(m_y, m_z, yzb, tag):
                    return None
                comb_bounds = _product_const_bounds(yzb[0], yzb[1])
            comb_val = (
                float(m_y.scalar_val) * float(m_z.scalar_val)
                if m_y.scalar_val is not None and m_z.scalar_val is not None
                else None
            )
            yz = eg.add(
                ENode("mul", (s["y"], s["z"])),
                ClassMeta(
                    shape=comb_shape,
                    dtype=m_y.dtype,
                    is_const=True,
                    scalar_val=comb_val,
                    const_bounds=comb_bounds,
                ),
            )
            return eg.add(ENode("mul", (s["x"], yz)), eg.classes[cid].meta)
        return None

    rules.append(
        RewriteRule(
            name="mul_const_assoc",
            lhs=PatOp("mul", (PatOp("mul", (X, Y)), Z)),
            apply_fn=_assoc_mul_const,
        )
    )

    # Convert division by constant `x / c` -> `x * (1 / c)` so scale factors commute into weights
    def _div_const_to_mul(eg: EGraph, cid: int, s: dict[str, int]) -> int | None:
        m_y = eg.classes[s["y"]].meta
        if m_y.is_const and (m_y.scalar_val is None or abs(float(m_y.scalar_val)) > 1e-12):
            recip_bounds: tuple[float, float, bool] | None = None
            if m_y.scalar_val is not None:
                tag = _const_float_tag(eg.classes[cid].meta.dtype, m_y.dtype)
                if _div_recip_refused(float(m_y.scalar_val), tag):
                    return None
            else:
                # Tensor-constant path (MKT-1331): refuse when the element
                # bounds are unknown or some reciprocal could overflow, be
                # zero, or land subnormal in the target dtype.
                cbounds = _meta_const_bounds(m_y)
                if cbounds is None:
                    return None
                tag = _const_float_tag(eg.classes[cid].meta.dtype, m_y.dtype)
                if _div_tensor_const_refused(cbounds, tag):
                    return None
                if cbounds[0] not in (0.0, math.inf) and cbounds[1] != math.inf:
                    recip_bounds = (
                        1.0 / cbounds[1],
                        1.0 / cbounds[0],
                        False,
                    )
            one = eg.add(
                ENode("scalar", (), (1.0,)),
                ClassMeta(shape=(), is_const=True, scalar_val=1.0),
            )
            inv_val = 1.0 / float(m_y.scalar_val) if m_y.scalar_val is not None else None
            recip = eg.add(
                ENode("div", (one, s["y"])),
                ClassMeta(
                    shape=m_y.shape,
                    dtype=m_y.dtype,
                    is_const=True,
                    scalar_val=inv_val,
                    const_bounds=recip_bounds,
                ),
            )
            return eg.add(ENode("mul", (s["x"], recip)), eg.classes[cid].meta)
        return None

    rules.append(
        RewriteRule(
            name="div_const_to_mul_recip",
            lhs=PatOp("div", (X, Y)),
            apply_fn=_div_const_to_mul,
        )
    )

    # 4. Scalar/Channel Scale Absorption into MatMul: (X * s) @ W -> X @ (s_col * W)
    def _absorb_scale_into_matmul(eg: EGraph, cid: int, s: dict[str, int]) -> int | None:
        mx = eg.classes[s["x"]].meta
        ms = eg.classes[s["y"]].meta
        mw = eg.classes[s["z"]].meta
        if not (ms.is_const and mw.is_const) or mw.shape is None or len(mw.shape) != 2:
            return None
        # Tensor-constant guard (MKT-1331): ``s * W`` is materialised in the
        # target dtype, so refuse when the scale/weight element bounds are
        # unknown or some scale*weight product could overflow or land
        # subnormal (the mul tensor guard on the (scale, W) pair).
        swb = _tensor_bounds_or_none(ms, mw)
        if swb is None:
            return None
        tag = _const_float_tag(eg.classes[cid].meta.dtype, mw.dtype)
        if _mul_tensor_const_refused(ms, mw, swb, tag):
            return None
        scaled_bounds = _product_const_bounds(swb[0], swb[1])
        # Case A: scalar scale s (shape () or (1,))
        if ms.shape in ((), (1,)):
            sw = eg.add(
                ENode("mul", (s["z"], s["y"])),
                ClassMeta(
                    shape=mw.shape, dtype=mw.dtype, is_const=True, const_bounds=scaled_bounds
                ),
            )
            return eg.add(ENode("matmul", (s["x"], sw)), eg.classes[cid].meta)
        # Case B: per-channel vector scale s of shape (K,) matching X[..., K] and W[K, N]
        if ms.shape is not None and len(ms.shape) == 1 and ms.shape[0] == mw.shape[0]:
            s_col = eg.add(
                ENode("reshape", (s["y"],), ((ms.shape[0], 1),)),
                ClassMeta(
                    shape=(ms.shape[0], 1),
                    dtype=ms.dtype,
                    is_const=True,
                    const_bounds=_meta_const_bounds(ms),
                ),
            )
            sw = eg.add(
                ENode("mul", (s_col, s["z"])),
                ClassMeta(
                    shape=mw.shape, dtype=mw.dtype, is_const=True, const_bounds=scaled_bounds
                ),
            )
            return eg.add(ENode("matmul", (s["x"], sw)), eg.classes[cid].meta)
        return None

    rules.append(
        RewriteRule(
            name="absorb_scale_into_matmul",
            lhs=PatOp("matmul", (PatOp("mul", (X, Y)), Z)),
            apply_fn=_absorb_scale_into_matmul,
        )
    )

    # 5. MatMul Associativity (bidirectional!): (X @ Y) @ Z <-> X @ (Y @ Z)
    # MKT-1352: the 2-D-weight tier is preserved exactly. The batched tier
    # additionally fires when every operand is concrete rank >= 2, all three
    # batch prefixes are exactly equal (no broadcasting between operands),
    # both contraction axes match, and the result class carries the exact
    # reassociated shape. Layout e-nodes between the matmuls keep the
    # patterns from matching at all (identity reshapes still compose via
    # ``reshape_identity`` first); see the CHANGELOG entry for why no
    # see-through-layout tier lands here.
    def _matmul_assoc_right(eg: EGraph, cid: int, s: dict[str, int]) -> int | None:
        mx, my, mz = eg.classes[s["x"]].meta, eg.classes[s["y"]].meta, eg.classes[s["z"]].meta
        if mx.shape is None or my.shape is None or mz.shape is None:
            return None
        # Valid when Y and Z are 2D matrices (or matching batch dims)
        if len(my.shape) == 2 and len(mz.shape) == 2 and my.shape[1] == mz.shape[0]:
            yz_shape = (my.shape[0], mz.shape[1])
            yz_bounds = _matmul_const_bounds(my, mz, my.shape[1])
            # MKT-1364: refuse when the Y @ Z intermediate bound crosses the
            # target dtype range (unknown bounds keep the legacy fire).
            if _matmul_intermediate_refused(
                yz_bounds, _const_float_tag(eg.classes[cid].meta.dtype, my.dtype)
            ):
                return None
            yz = eg.add(
                ENode("matmul", (s["y"], s["z"])),
                ClassMeta(
                    shape=yz_shape,
                    dtype=my.dtype,
                    is_const=my.is_const and mz.is_const,
                    const_bounds=yz_bounds,
                ),
            )
            return eg.add(ENode("matmul", (s["x"], yz)), eg.classes[cid].meta)
        sx = _concrete(eg, s["x"])
        sy = _concrete(eg, s["y"])
        sz = _concrete(eg, s["z"])
        if sx is None or sy is None or sz is None:
            return None
        if len(sx) < 2 or len(sy) < 2 or len(sz) < 2:
            return None
        if sx[:-2] != sy[:-2] or sy[:-2] != sz[:-2]:
            return None
        if sx[-1] != sy[-2] or sy[-1] != sz[-2]:
            return None
        if _concrete(eg, cid) != sx[:-2] + (sx[-2], sz[-1]):
            return None
        yz_bounds = _matmul_const_bounds(my, mz, sy[-1])
        if _matmul_intermediate_refused(
            yz_bounds, _const_float_tag(eg.classes[cid].meta.dtype, my.dtype)
        ):
            return None
        yz = eg.add(
            ENode("matmul", (s["y"], s["z"])),
            ClassMeta(
                shape=sy[:-2] + (sy[-2], sz[-1]),
                dtype=my.dtype,
                is_const=my.is_const and mz.is_const,
                const_bounds=yz_bounds,
            ),
        )
        return eg.add(ENode("matmul", (s["x"], yz)), eg.classes[cid].meta)

    def _matmul_assoc_left(eg: EGraph, cid: int, s: dict[str, int]) -> int | None:
        mx, my, mz = eg.classes[s["x"]].meta, eg.classes[s["y"]].meta, eg.classes[s["z"]].meta
        if mx.shape is None or my.shape is None or mz.shape is None:
            return None
        if len(mx.shape) >= 2 and len(my.shape) == 2 and len(mz.shape) == 2 and mx.shape[-1] == my.shape[0]:
            xy_shape = tuple(mx.shape[:-1]) + (my.shape[1],)
            xy_bounds = _matmul_const_bounds(mx, my, mx.shape[-1])
            if _matmul_intermediate_refused(
                xy_bounds, _const_float_tag(eg.classes[cid].meta.dtype, mx.dtype)
            ):
                return None
            xy = eg.add(
                ENode("matmul", (s["x"], s["y"])),
                ClassMeta(
                    shape=xy_shape,
                    dtype=mx.dtype,
                    is_const=mx.is_const and my.is_const,
                    const_bounds=xy_bounds,
                ),
            )
            return eg.add(ENode("matmul", (xy, s["z"])), eg.classes[cid].meta)
        sx = _concrete(eg, s["x"])
        sy = _concrete(eg, s["y"])
        sz = _concrete(eg, s["z"])
        if sx is None or sy is None or sz is None:
            return None
        if len(sx) < 2 or len(sy) < 2 or len(sz) < 2:
            return None
        if sx[:-2] != sy[:-2] or sy[:-2] != sz[:-2]:
            return None
        if sx[-1] != sy[-2] or sy[-1] != sz[-2]:
            return None
        if _concrete(eg, cid) != sx[:-2] + (sx[-2], sz[-1]):
            return None
        xy_bounds = _matmul_const_bounds(mx, my, sx[-1])
        if _matmul_intermediate_refused(
            xy_bounds, _const_float_tag(eg.classes[cid].meta.dtype, mx.dtype)
        ):
            return None
        xy = eg.add(
            ENode("matmul", (s["x"], s["y"])),
            ClassMeta(
                shape=sx[:-2] + (sx[-2], sy[-1]),
                dtype=mx.dtype,
                is_const=mx.is_const and my.is_const,
                const_bounds=xy_bounds,
            ),
        )
        return eg.add(ENode("matmul", (xy, s["z"])), eg.classes[cid].meta)

    rules.append(
        RewriteRule(
            name="matmul_assoc_right",
            lhs=PatOp("matmul", (PatOp("matmul", (X, Y)), Z)),
            apply_fn=_matmul_assoc_right,
        )
    )
    rules.append(
        RewriteRule(
            name="matmul_assoc_left",
            lhs=PatOp("matmul", (X, PatOp("matmul", (Y, Z)))),
            apply_fn=_matmul_assoc_left,
        )
    )

    # 6. Affine MatMul Chain: (X @ A + b1) @ B -> X @ (A @ B) + (b1 @ B)
    def _affine_matmul_chain(eg: EGraph, cid: int, s: dict[str, int]) -> int | None:
        mx, ma, mb1, mb = (
            eg.classes[s["x"]].meta,
            eg.classes[s["y"]].meta,
            eg.classes[s["w"]].meta,
            eg.classes[s["z"]].meta,
        )
        if ma.shape is None or mb.shape is None or mb1.shape is None:
            return None
        if (
            len(ma.shape) == 2
            and len(mb.shape) == 2
            and len(mb1.shape) == 1
            and ma.shape[1] == mb.shape[0]
            and mb1.shape[0] == mb.shape[0]
        ):
            # MKT-1364: both synthesized intermediates (A @ B and b1 @ B) are
            # range-checked before any node is added; either bound crossing
            # the target dtype range refuses the collapse.
            ab_bounds = _matmul_const_bounds(ma, mb, ma.shape[1])
            b_prod_bounds = _matmul_const_bounds(mb1, mb, mb1.shape[0])
            if _matmul_intermediate_refused(
                ab_bounds, _const_float_tag(eg.classes[cid].meta.dtype, ma.dtype)
            ) or _matmul_intermediate_refused(
                b_prod_bounds, _const_float_tag(eg.classes[cid].meta.dtype, mb1.dtype)
            ):
                return None
            ab = eg.add(
                ENode("matmul", (s["y"], s["z"])),
                ClassMeta(
                    shape=(ma.shape[0], mb.shape[1]),
                    dtype=ma.dtype,
                    is_const=ma.is_const and mb.is_const,
                    const_bounds=ab_bounds,
                ),
            )
            x_ab = eg.add(
                ENode("matmul", (s["x"], ab)),
                ClassMeta(shape=eg.classes[cid].meta.shape, dtype=mx.dtype),
            )
            # Bias propagation: reshape (K,) -> (1, K) @ (K, N) -> reshape (N,)
            b1_2d = eg.add(
                ENode("reshape", (s["w"],), ((1, mb1.shape[0]),)),
                ClassMeta(
                    shape=(1, mb1.shape[0]),
                    dtype=mb1.dtype,
                    is_const=mb1.is_const,
                    const_bounds=_meta_const_bounds(mb1),
                ),
            )
            b_prod_2d = eg.add(
                ENode("matmul", (b1_2d, s["z"])),
                ClassMeta(
                    shape=(1, mb.shape[1]),
                    dtype=mb1.dtype,
                    is_const=mb1.is_const and mb.is_const,
                    const_bounds=b_prod_bounds,
                ),
            )
            b_prod = eg.add(
                ENode("reshape", (b_prod_2d,), ((mb.shape[1],),)),
                ClassMeta(
                    shape=(mb.shape[1],),
                    dtype=mb1.dtype,
                    is_const=mb1.is_const and mb.is_const,
                ),
            )
            return eg.add(ENode("add", (x_ab, b_prod)), eg.classes[cid].meta)
        return None

    rules.append(
        RewriteRule(
            name="affine_matmul_collapse",
            lhs=PatOp("matmul", (PatOp("add", (PatOp("matmul", (X, Y)), W)), Z)),
            apply_fn=_affine_matmul_chain,
        )
    )

    # 7. Distributivity / LoRA & Multi-Branch Merging: X @ A + X @ B -> X @ (A + B)
    def _matmul_distribute_right(eg: EGraph, cid: int, s: dict[str, int]) -> int | None:
        ma = eg.classes[s["y"]].meta
        mb = eg.classes[s["z"]].meta
        if ma.shape is not None and ma.shape == mb.shape and len(ma.shape) == 2:
            # MKT-1364: refuse when the materialized A + B sum bound crosses
            # the target dtype maximum (unknown bounds keep the legacy fire).
            if _add_intermediate_refused(
                ma, mb, _const_float_tag(eg.classes[cid].meta.dtype, ma.dtype)
            ):
                return None
            apb = eg.add(
                ENode("add", (s["y"], s["z"])),
                ClassMeta(
                    shape=ma.shape,
                    dtype=ma.dtype,
                    is_const=ma.is_const and mb.is_const,
                ),
            )
            return eg.add(ENode("matmul", (s["x"], apb)), eg.classes[cid].meta)
        return None

    rules.append(
        RewriteRule(
            name="matmul_branch_merge",
            lhs=PatOp("add", (PatOp("matmul", (X, Y)), PatOp("matmul", (X, Z)))),
            apply_fn=_matmul_distribute_right,
        )
    )

    # Also handle affine + linear branch: (X @ A + b) + X @ B -> X @ (A + B) + b  (e.g. Linear with bias + LoRA!)
    def _affine_plus_matmul_merge(eg: EGraph, cid: int, s: dict[str, int]) -> int | None:
        ma = eg.classes[s["y"]].meta
        mb = eg.classes[s["z"]].meta
        if ma.shape is not None and ma.shape == mb.shape and len(ma.shape) == 2:
            if _add_intermediate_refused(
                ma, mb, _const_float_tag(eg.classes[cid].meta.dtype, ma.dtype)
            ):
                return None
            apb = eg.add(
                ENode("add", (s["y"], s["z"])),
                ClassMeta(
                    shape=ma.shape,
                    dtype=ma.dtype,
                    is_const=ma.is_const and mb.is_const,
                ),
            )
            x_apb = eg.add(
                ENode("matmul", (s["x"], apb)),
                ClassMeta(shape=eg.classes[cid].meta.shape, dtype=ma.dtype),
            )
            return eg.add(ENode("add", (x_apb, s["w"])), eg.classes[cid].meta)
        return None

    rules.append(
        RewriteRule(
            name="affine_branch_lora_merge",
            lhs=PatOp("add", (PatOp("add", (PatOp("matmul", (X, Y)), W)), PatOp("matmul", (X, Z)))),
            apply_fn=_affine_plus_matmul_merge,
        )
    )

    # Also merge two biased Linear branches: (X @ A + b1) + (X @ B + b2) -> X @ (A + B) + (b1 + b2)
    B2 = PatVar("b2")

    def _double_affine_branch_merge(eg: EGraph, cid: int, s: dict[str, int]) -> int | None:
        ma = eg.classes[s["y"]].meta
        mb = eg.classes[s["z"]].meta
        mb1 = eg.classes[s["w"]].meta
        mb2 = eg.classes[s["b2"]].meta
        if (
            ma.shape is not None
            and ma.shape == mb.shape
            and len(ma.shape) == 2
            and _infer_broadcast_shape(mb1.shape, mb2.shape) is not None
        ):
            # MKT-1364: both materialized sums (A + B and b1 + b2) are checked.
            if _add_intermediate_refused(
                ma, mb, _const_float_tag(eg.classes[cid].meta.dtype, ma.dtype)
            ) or _add_intermediate_refused(
                mb1, mb2, _const_float_tag(eg.classes[cid].meta.dtype, mb1.dtype)
            ):
                return None
            apb = eg.add(
                ENode("add", (s["y"], s["z"])),
                ClassMeta(shape=ma.shape, dtype=ma.dtype, is_const=ma.is_const and mb.is_const),
            )
            b_sum = eg.add(
                ENode("add", (s["w"], s["b2"])),
                ClassMeta(
                    shape=_infer_broadcast_shape(mb1.shape, mb2.shape),
                    dtype=mb1.dtype,
                    is_const=mb1.is_const and mb2.is_const,
                ),
            )
            x_apb = eg.add(
                ENode("matmul", (s["x"], apb)),
                ClassMeta(shape=eg.classes[cid].meta.shape, dtype=ma.dtype),
            )
            return eg.add(ENode("add", (x_apb, b_sum)), eg.classes[cid].meta)
        return None

    rules.append(
        RewriteRule(
            name="double_affine_branch_merge",
            lhs=PatOp(
                "add",
                (
                    PatOp("add", (PatOp("matmul", (X, Y)), W)),
                    PatOp("add", (PatOp("matmul", (X, Z)), B2)),
                ),
            ),
            apply_fn=_double_affine_branch_merge,
        )
    )
    def _assoc_add_const(eg: EGraph, cid: int, s: dict[str, int]) -> int | None:
        m_y = eg.classes[s["y"]].meta
        m_z = eg.classes[s["z"]].meta
        if not (m_y.is_const and m_z.is_const):
            return None
        comb_shape = _infer_broadcast_shape(m_y.shape, m_z.shape)
        if comb_shape is None:
            return None
        if m_y.scalar_val is not None and m_z.scalar_val is not None:
            tag = _const_float_tag(eg.classes[cid].meta.dtype, m_y.dtype)
            if _add_const_refused(float(m_y.scalar_val), float(m_z.scalar_val), tag):
                return None
        else:
            # Tensor-constant path (MKT-1331): refuse when the element
            # bounds are unknown or some broadcast sum could overflow the
            # target dtype (bounded by the sum of the max magnitudes).
            yzb = _tensor_bounds_or_none(m_y, m_z)
            if yzb is None:
                return None
            tag = _const_float_tag(eg.classes[cid].meta.dtype, m_y.dtype)
            if _add_tensor_const_refused(yzb, tag):
                return None
        inner = eg.add(
            ENode("add", (s["y"], s["z"])),
            ClassMeta(shape=comb_shape, dtype=m_y.dtype, is_const=True),
        )
        return eg.add(ENode("add", (s["x"], inner)), eg.classes[cid].meta)

    rules.append(
        RewriteRule(
            name="add_const_assoc",
            lhs=PatOp("add", (PatOp("add", (X, Y)), Z)),
            apply_fn=_assoc_add_const,
        )
    )

    # 7b. Inverse-constant cancellation: (x + c) - c -> x, (x - c) + c -> x.
    # Exactness boundary (MKT-237, measured): in binary floating point
    # fl(fl(x + c) - c) != x for every nonzero c (fl(x + c) discards low
    # mantissa bits of x that the subtraction cannot restore), so the fold
    # is restricted to integer dtypes, where add/subtract form Z/2^n and
    # the pair cancels for every input, wrap-around included. The two
    # constants must be provably equal: the same e-class, or distinct
    # classes whose float scalar values are equal integers within 2^53
    # (exactly representable). Mul/div pairs stay unfolded: truncating
    # integer division breaks (x / c) * c even in the integer ring.
    #
    # Ring identity is required, not just an integer outer dtype: the inner
    # op's result dtype tag must equal the outer op's (both known; an empty
    # or missing tag refuses in both engines). With distinct widths the
    # inner wrap is computed in the narrower ring and cannot cancel in the
    # wider one (int8: 100 + 100 wraps to -56; -56 - 100 in int64 is -156).
    def _const_cancel(
        eg: EGraph, cid: int, s: dict[str, int], inner_op: str, outer_op: str
    ) -> int | None:
        mx = eg.classes[s["x"]].meta
        my = eg.classes[s["y"]].meta
        mz = eg.classes[s["z"]].meta
        outer_tag = _dtype_tag(eg.classes[cid].meta.dtype)
        if outer_tag not in _INT_DTYPES:
            return None
        inner_tag: str | None = None
        for outer_n in eg.classes[cid].nodes:
            if (
                outer_n.op != outer_op
                or len(outer_n.args) != 2
                or eg.find(outer_n.args[1]) != eg.find(s["z"])
            ):
                continue
            inner_root = eg.find(outer_n.args[0])
            for inner_n in eg.classes[inner_root].nodes:
                if (
                    inner_n.op == inner_op
                    and len(inner_n.args) == 2
                    and eg.find(inner_n.args[0]) == eg.find(s["x"])
                    and eg.find(inner_n.args[1]) == eg.find(s["y"])
                ):
                    inner_tag = _dtype_tag(eg.classes[inner_root].meta.dtype)
        if inner_tag is None or inner_tag != outer_tag:
            return None
        if mx.shape != eg.classes[cid].meta.shape:
            return None
        if not (my.is_const and mz.is_const):
            return None
        if eg.find(s["y"]) == eg.find(s["z"]):
            return s["x"]
        vy, vz = my.scalar_val, mz.scalar_val
        if (
            vy is not None
            and vz is not None
            and float(vy) == float(vz)
            and float(vy).is_integer()
            and abs(float(vy)) <= float(2**53)
        ):
            return s["x"]
        return None

    rules.append(
        RewriteRule(
            name="add_const_cancel",
            lhs=PatOp("sub", (PatOp("add", (X, Y)), Z)),
            apply_fn=lambda eg, cid, s: _const_cancel(eg, cid, s, "add", "sub"),
        )
    )
    rules.append(
        RewriteRule(
            name="sub_const_cancel",
            lhs=PatOp("add", (PatOp("sub", (X, Y)), Z)),
            apply_fn=lambda eg, cid, s: _const_cancel(eg, cid, s, "sub", "add"),
        )
    )

    # 8. Layout & View Algebra: transpose involution, permute composition, reshape collapse
    def _transpose_cancel(eg: EGraph, cid: int, s: dict[str, int]) -> int | None:
        ec_outer = eg.classes[cid]
        for outer_n in ec_outer.nodes:
            if outer_n.op != "transpose" or len(outer_n.args) != 1:
                continue
            inner_ec = eg.classes[eg.find(outer_n.args[0])]
            for inner_n in inner_ec.nodes:
                if inner_n.op != "transpose" or len(inner_n.args) != 1:
                    continue
                base_cid = inner_n.args[0]
                base_shape = eg.classes[eg.find(base_cid)].meta.shape
                ndim = len(base_shape) if base_shape is not None else 0
                d0_a, d1_a = inner_n.attrs
                d0_b, d1_b = outer_n.attrs
                if ndim > 0:
                    p0_a = d0_a if d0_a >= 0 else ndim + d0_a
                    p1_a = d1_a if d1_a >= 0 else ndim + d1_a
                    p0_b = d0_b if d0_b >= 0 else ndim + d0_b
                    p1_b = d1_b if d1_b >= 0 else ndim + d1_b
                    if {p0_a, p1_a} == {p0_b, p1_b}:
                        return base_cid
                elif {d0_a, d1_a} == {d0_b, d1_b}:
                    return base_cid
        return None

    rules.append(
        RewriteRule(
            name="transpose_involution",
            lhs=PatOp("transpose", (PatOp("transpose", (X,)),)),
            apply_fn=_transpose_cancel,
        )
    )

    def _permute_compose(eg: EGraph, cid: int, s: dict[str, int]) -> int | None:
        ec_outer = eg.classes[cid]
        for outer_n in ec_outer.nodes:
            if outer_n.op != "permute":
                continue
            inner_ec = eg.classes[eg.find(outer_n.args[0])]
            for inner_n in inner_ec.nodes:
                if inner_n.op != "permute":
                    continue
                p1: tuple[int, ...] = inner_n.attrs[0]
                p2: tuple[int, ...] = outer_n.attrs[0]
                if len(p1) != len(p2):
                    continue
                composed = tuple(p1[i] for i in p2)
                base_cid = inner_n.args[0]
                if composed == tuple(range(len(composed))):
                    return base_cid
                return eg.add(
                    ENode("permute", (base_cid,), (composed,)),
                    eg.classes[cid].meta,
                )
        return None

    rules.append(
        RewriteRule(
            name="permute_composition",
            lhs=PatOp("permute", (PatOp("permute", (X,)),)),
            apply_fn=_permute_compose,
        )
    )

    def _reshape_collapse(eg: EGraph, cid: int, s: dict[str, int]) -> int | None:
        ec_outer = eg.classes[cid]
        for outer_n in ec_outer.nodes:
            if outer_n.op != "reshape":
                continue
            target_shape = outer_n.attrs[0]
            # Cannot collapse if target_shape relies on -1 unless concrete shape known
            inner_ec = eg.classes[eg.find(outer_n.args[0])]
            for inner_n in inner_ec.nodes:
                if inner_n.op != "reshape":
                    continue
                base_cid = inner_n.args[0]
                base_shape = eg.classes[eg.find(base_cid)].meta.shape
                if base_shape is not None and base_shape == eg.classes[cid].meta.shape:
                    return base_cid
                return eg.add(
                    ENode("reshape", (base_cid,), (target_shape,)),
                    eg.classes[cid].meta,
                )
        return None

    rules.append(
        RewriteRule(
            name="reshape_collapse",
            lhs=PatOp("reshape", (PatOp("reshape", (X,)),)),
            apply_fn=_reshape_collapse,
        )
    )

    def _reshape_identity(eg: EGraph, cid: int, s: dict[str, int]) -> int | None:
        base_shape = eg.classes[s["x"]].meta.shape
        out_shape = eg.classes[cid].meta.shape
        if (
            base_shape is not None
            and out_shape is not None
            and base_shape == out_shape
            and all(isinstance(d, int) for d in base_shape)
        ):
            return s["x"]
        return None

    rules.append(
        RewriteRule(
            name="reshape_identity",
            lhs=PatOp("reshape", (X,)),
            apply_fn=_reshape_identity,
        )
    )

    # 9. Transpose-MatMul Duality: transpose(A @ B, -2, -1) -> transpose(B) @ transpose(A)
    # MKT-1352: generalised from 2-D to batched operands. Guards: both
    # operand shapes concrete rank >= 2, batch prefixes exactly equal (no
    # broadcasting), contraction axes match, the outer transpose swaps
    # exactly the last two axes of the result, and the result class carries
    # the exact transposed shape. A permute on an operand (the attention
    # ``K^T`` spelling) is not this pattern and never fires here.
    def _transpose_matmul_duality(eg: EGraph, cid: int, s: dict[str, int]) -> int | None:
        ec_outer = eg.classes[cid]
        for outer_n in ec_outer.nodes:
            if outer_n.op != "transpose":
                continue
            d0, d1 = outer_n.attrs
            if (
                isinstance(d0, bool)
                or isinstance(d1, bool)
                or not isinstance(d0, int)
                or not isinstance(d1, int)
            ):
                continue
            mx = eg.classes[s["x"]].meta
            my = eg.classes[s["y"]].meta
            sx = _concrete(eg, s["x"])
            sy = _concrete(eg, s["y"])
            if sx is None or sy is None or len(sx) < 2 or len(sy) < 2:
                continue
            if sx[:-2] != sy[:-2] or sx[-1] != sy[-2]:
                continue
            ndim = len(sx)
            if {d0 % ndim, d1 % ndim} != {ndim - 2, ndim - 1}:
                continue
            if _concrete(eg, cid) != sx[:-2] + (sy[-1], sx[-2]):
                continue
            ty = eg.add(
                ENode("transpose", (s["y"],), (ndim - 2, ndim - 1)),
                ClassMeta(
                    shape=sy[:-2] + (sy[-1], sy[-2]), dtype=my.dtype, is_const=my.is_const
                ),
            )
            tx = eg.add(
                ENode("transpose", (s["x"],), (ndim - 2, ndim - 1)),
                ClassMeta(
                    shape=sx[:-2] + (sx[-1], sx[-2]), dtype=mx.dtype, is_const=mx.is_const
                ),
            )
            return eg.add(ENode("matmul", (ty, tx)), eg.classes[cid].meta)
        return None

    rules.append(
        RewriteRule(
            name="transpose_matmul_duality",
            lhs=PatOp("transpose", (PatOp("matmul", (X, Y)),)),
            apply_fn=_transpose_matmul_duality,
        )
    )

    # 9b. Transpose/permute-operand matmul associativity (MKT-1377). A
    # transposed *operand* never blocked the bare assoc rules above (the
    # operand class binds as an ordinary variable); the separator was a
    # transpose/permute of an inner *product* between two matmuls, in the
    # permute spelling the duality above cannot match. The permute duality
    # is the pushdown twin; the four spanning rules reassociate across the
    # layout-of-product in one step. Deliberately no pullout rule
    # (``matmul(transpose(X), Y) -> transpose(...)``): it matches every
    # functional-Linear lift on the real graph and buys no associativity
    # the spanning rules do not already provide.
    rules.append(
        RewriteRule(
            name="permute_matmul_duality",
            lhs=PatOp("permute", (PatOp("matmul", (X, Y)),)),
            apply_fn=_permute_matmul_duality,
        )
    )
    rules.append(
        RewriteRule(
            name="matmul_transpose_assoc_right",
            lhs=PatOp(
                "matmul",
                (PatOp("transpose", (PatOp("matmul", (X, Y)),)), Z),
            ),
            apply_fn=lambda eg, cid, s: _matmul_layout_assoc(eg, cid, s, "transpose", True),
        )
    )
    rules.append(
        RewriteRule(
            name="matmul_transpose_assoc_left",
            lhs=PatOp(
                "matmul",
                (X, PatOp("transpose", (PatOp("matmul", (Y, Z)),))),
            ),
            apply_fn=lambda eg, cid, s: _matmul_layout_assoc(eg, cid, s, "transpose", False),
        )
    )
    rules.append(
        RewriteRule(
            name="matmul_permute_assoc_right",
            lhs=PatOp(
                "matmul",
                (PatOp("permute", (PatOp("matmul", (X, Y)),)), Z),
            ),
            apply_fn=lambda eg, cid, s: _matmul_layout_assoc(eg, cid, s, "permute", True),
        )
    )
    rules.append(
        RewriteRule(
            name="matmul_permute_assoc_left",
            lhs=PatOp(
                "matmul",
                (X, PatOp("permute", (PatOp("matmul", (Y, Z)),))),
            ),
            apply_fn=lambda eg, cid, s: _matmul_layout_assoc(eg, cid, s, "permute", False),
        )
    )

    # 10. Slot-map layout canonicalisation and elementwise pushdown (MKT-202).
    # Each rule composes the layout through the canonical slot algebra, so
    # distinct op sequences with the same effect hashcons onto one e-node.
    def _canonical_rule(op: str):
        def apply(eg: EGraph, cid: int, subst: dict[str, int]) -> int | None:
            return _apply_layout_canonical(eg, cid, subst, op)

        return apply

    def _pushdown_rule(layout_op: str, ew_op: str, binary: bool):
        def apply(eg: EGraph, cid: int, subst: dict[str, int]) -> int | None:
            return _apply_layout_pushdown(eg, cid, subst, layout_op, ew_op, binary)

        return apply

    if slot_algebra_enabled():
        for op in ("permute", "transpose", "reshape", "flatten", "unflatten", "unsqueeze", "squeeze"):
            rules.append(
                RewriteRule(
                    name=f"layout_canonical_{op}",
                    lhs=PatOp(op, (X,)),
                    apply_fn=_canonical_rule(op),
                )
            )
        for layout_op in _LAYOUT_PUSHDOWN_LAYOUTS:
            for ew_op in _LAYOUT_PUSHDOWN_UNARY:
                rules.append(
                    RewriteRule(
                        name=f"layout_pushdown_{layout_op}_{ew_op}",
                        lhs=PatOp(layout_op, (PatOp(ew_op, (X,)),)),
                        apply_fn=_pushdown_rule(layout_op, ew_op, False),
                    )
                )
            for ew_op in _LAYOUT_PUSHDOWN_BINARY:
                rules.append(
                    RewriteRule(
                        name=f"layout_pushdown_{layout_op}_{ew_op}",
                        lhs=PatOp(layout_op, (PatOp(ew_op, (X, Y)),)),
                        apply_fn=_pushdown_rule(layout_op, ew_op, True),
                    )
                )

    # 11. Tensor contraction, concat, slice, and 1x1-conv algebra (MKT-205).
    # Both directions of the concat/matmul split are separate rules so the
    # equality exists regardless of which spelling the graph started from;
    # extraction chooses the cheaper side from the priced e-nodes.
    rules.append(
        RewriteRule(
            name="concat_matmul_fuse",
            lhs=PatOp(
                "matmul",
                (
                    PatOp("cat", (PatVar("x"), PatVar("y"))),
                    PatOp("cat", (PatVar("wx"), PatVar("wy"))),
                ),
            ),
            apply_fn=_concat_matmul_fuse,
        )
    )
    rules.append(
        RewriteRule(
            name="concat_matmul_split",
            lhs=PatOp(
                "add",
                (
                    PatOp("matmul", (PatVar("x"), PatVar("wx"))),
                    PatOp("matmul", (PatVar("y"), PatVar("wy"))),
                ),
            ),
            apply_fn=_concat_matmul_split,
        )
    )
    rules.append(
        RewriteRule(
            name="matmul_concat_fuse",
            lhs=PatOp(
                "cat",
                (
                    PatOp("matmul", (PatVar("x"), PatVar("w1"))),
                    PatOp("matmul", (PatVar("x"), PatVar("w2"))),
                ),
            ),
            apply_fn=_matmul_concat_fuse,
        )
    )
    rules.append(
        RewriteRule(
            name="slice_matmul",
            lhs=PatOp("slice", (PatOp("matmul", (PatVar("x"), PatVar("w"))),)),
            apply_fn=_slice_matmul,
        )
    )
    rules.append(
        RewriteRule(
            name="conv2d_1x1_to_matmul",
            lhs=PatOp("conv2d", (PatVar("x"), PatVar("w"))),
            apply_fn=lambda eg, cid, subst: _conv1x1_to_matmul(eg, cid, subst, False),
        )
    )
    rules.append(
        RewriteRule(
            name="conv2d_1x1_bias_to_matmul",
            lhs=PatOp("conv2d", (PatVar("x"), PatVar("w"), PatVar("b"))),
            apply_fn=lambda eg, cid, subst: _conv1x1_to_matmul(eg, cid, subst, True),
        )
    )

    # 12. Cross-wall layout commutation with whole-block ops (MKT-1391).
    # Consumer-side patterns only: ``layout(whole_block(...))`` gains the
    # pushed ``whole_block(layout(...))`` form. Proof sketches and the
    # declining guards live with ``_apply_layer_norm_outer`` /
    # ``_apply_sdpa_batch`` above; the native engine mirrors them in
    # ``crates/markat-egraph/src/rules.rs`` under the same names.
    for layout_op in ("transpose", "permute", "reshape"):
        rules.append(
            RewriteRule(
                name=f"layer_norm_{layout_op}_outer",
                lhs=PatOp(layout_op, (X,)),
                apply_fn=(
                    lambda eg, cid, s, op=layout_op: _apply_layer_norm_outer(
                        eg, cid, s, op
                    )
                ),
            )
        )
        rules.append(
            RewriteRule(
                name=f"sdpa_{layout_op}_batch",
                lhs=PatOp(layout_op, (X,)),
                apply_fn=(
                    lambda eg, cid, s, op=layout_op: _apply_sdpa_batch(eg, cid, s, op)
                ),
            )
        )

    return [
        RewriteRule(name=rule.name, lhs=rule.lhs, apply_fn=_frozen(rule.apply_fn))
        for rule in rules
    ]
