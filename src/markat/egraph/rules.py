# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Algebraic, associative, distributive, and layout rewrite rules for tensor E-Graphs."""

from __future__ import annotations

import functools
import math
import os
from typing import Any, Callable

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
from markat.egraph.slots import Layout, concrete_shape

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
    layout. Classes with symbolic or unknown shapes -- and cyclic references --
    are not representable and return ``None``.

    Node order and scan order are the engine's insertion order on both sides, so
    the two engines consume the same first successful representation.
    """
    visiting = set() if _visiting is None else _visiting
    root = eg.find(cid)
    if root in visiting:
        return None
    shape = _concrete(eg, root)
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
            if _concrete(eg, base) != layout.base_shape:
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
    if concrete_shape(base_meta.shape) != layout.base_shape:
        return None
    if layout.is_identity():
        return eg.find(base)
    meta = ClassMeta(
        shape=layout.shape,
        dtype=base_meta.dtype,
        is_const=base_meta.is_const,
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
                shape=moved.shape,
                dtype=main_meta.dtype,
                is_const=main_meta.is_const,
            )
            return eg.add(ENode(ew_op, (moved_cid,)), meta)
        adjusted = _adjusted_broadcast(eg, other, moved)
        if adjusted is None:
            continue
        if _infer_broadcast_shape(moved.shape, _concrete(eg, adjusted)) != moved.shape:
            continue
        main_meta = eg.classes[eg.find(main)].meta
        other_meta = eg.classes[eg.find(other)].meta
        args = (moved_cid, adjusted) if main_first else (adjusted, moved_cid)
        meta = ClassMeta(
            shape=moved.shape,
            dtype=main_meta.dtype,
            is_const=bool(main_meta.is_const and other_meta.is_const),
        )
        return eg.add(ENode(ew_op, args), meta)
    return None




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
    rules.append(
        RewriteRule(
            name="add_zero_right",
            lhs=PatOp("add", (X, Y)),
            apply_fn=lambda eg, cid, s: s["x"]
            if _is_scalar_close(eg.classes[s["y"]].meta, 0.0)
            and eg.classes[s["x"]].meta.shape == eg.classes[cid].meta.shape
            else None,
        )
    )
    rules.append(
        RewriteRule(
            name="add_zero_left",
            lhs=PatOp("add", (Y, X)),
            apply_fn=lambda eg, cid, s: s["x"]
            if _is_scalar_close(eg.classes[s["y"]].meta, 0.0)
            and eg.classes[s["x"]].meta.shape == eg.classes[cid].meta.shape
            else None,
        )
    )
    rules.append(
        RewriteRule(
            name="sub_zero",
            lhs=PatOp("sub", (X, Y)),
            apply_fn=lambda eg, cid, s: s["x"]
            if _is_scalar_close(eg.classes[s["y"]].meta, 0.0)
            and eg.classes[s["x"]].meta.shape == eg.classes[cid].meta.shape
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
            else None,
        )
    )
    rules.append(
        RewriteRule(
            name="mul_one_right",
            lhs=PatOp("mul", (X, Y)),
            apply_fn=lambda eg, cid, s: s["x"]
            if _is_scalar_close(eg.classes[s["y"]].meta, 1.0)
            and eg.classes[s["x"]].meta.shape == eg.classes[cid].meta.shape
            else None,
        )
    )
    rules.append(
        RewriteRule(
            name="mul_one_left",
            lhs=PatOp("mul", (Y, X)),
            apply_fn=lambda eg, cid, s: s["x"]
            if _is_scalar_close(eg.classes[s["y"]].meta, 1.0)
            and eg.classes[s["x"]].meta.shape == eg.classes[cid].meta.shape
            else None,
        )
    )
    rules.append(
        RewriteRule(
            name="div_one",
            lhs=PatOp("div", (X, Y)),
            apply_fn=lambda eg, cid, s: s["x"]
            if _is_scalar_close(eg.classes[s["y"]].meta, 1.0)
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

    # 3. Consecutive scalar / elementwise multiplication folding: (x * c1) * c2 -> x * (c1 * c2)
    def _assoc_mul_const(eg: EGraph, cid: int, s: dict[str, int]) -> int | None:
        m_y = eg.classes[s["y"]].meta
        m_z = eg.classes[s["z"]].meta
        if m_y.is_const and m_z.is_const:
            comb_shape = _infer_broadcast_shape(m_y.shape, m_z.shape)
            if comb_shape is None and (m_y.shape is not None or m_z.shape is not None):
                return None
            comb_val = (
                float(m_y.scalar_val) * float(m_z.scalar_val)
                if m_y.scalar_val is not None and m_z.scalar_val is not None
                else None
            )
            yz = eg.add(
                ENode("mul", (s["y"], s["z"])),
                ClassMeta(shape=comb_shape, dtype=m_y.dtype, is_const=True, scalar_val=comb_val),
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
            one = eg.add(
                ENode("scalar", (), (1.0,)),
                ClassMeta(shape=(), is_const=True, scalar_val=1.0),
            )
            inv_val = 1.0 / float(m_y.scalar_val) if m_y.scalar_val is not None else None
            recip = eg.add(
                ENode("div", (one, s["y"])),
                ClassMeta(shape=m_y.shape, dtype=m_y.dtype, is_const=True, scalar_val=inv_val),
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
        # Case A: scalar scale s (shape () or (1,))
        if ms.shape in ((), (1,)):
            sw = eg.add(
                ENode("mul", (s["z"], s["y"])),
                ClassMeta(shape=mw.shape, dtype=mw.dtype, is_const=True),
            )
            return eg.add(ENode("matmul", (s["x"], sw)), eg.classes[cid].meta)
        # Case B: per-channel vector scale s of shape (K,) matching X[..., K] and W[K, N]
        if ms.shape is not None and len(ms.shape) == 1 and ms.shape[0] == mw.shape[0]:
            s_col = eg.add(
                ENode("reshape", (s["y"],), ((ms.shape[0], 1),)),
                ClassMeta(shape=(ms.shape[0], 1), dtype=ms.dtype, is_const=True),
            )
            sw = eg.add(
                ENode("mul", (s_col, s["z"])),
                ClassMeta(shape=mw.shape, dtype=mw.dtype, is_const=True),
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
    def _matmul_assoc_right(eg: EGraph, cid: int, s: dict[str, int]) -> int | None:
        mx, my, mz = eg.classes[s["x"]].meta, eg.classes[s["y"]].meta, eg.classes[s["z"]].meta
        if mx.shape is None or my.shape is None or mz.shape is None:
            return None
        # Valid when Y and Z are 2D matrices (or matching batch dims)
        if len(my.shape) == 2 and len(mz.shape) == 2 and my.shape[1] == mz.shape[0]:
            yz_shape = (my.shape[0], mz.shape[1])
            yz = eg.add(
                ENode("matmul", (s["y"], s["z"])),
                ClassMeta(
                    shape=yz_shape,
                    dtype=my.dtype,
                    is_const=my.is_const and mz.is_const,
                ),
            )
            return eg.add(ENode("matmul", (s["x"], yz)), eg.classes[cid].meta)
        return None

    def _matmul_assoc_left(eg: EGraph, cid: int, s: dict[str, int]) -> int | None:
        mx, my, mz = eg.classes[s["x"]].meta, eg.classes[s["y"]].meta, eg.classes[s["z"]].meta
        if mx.shape is None or my.shape is None or mz.shape is None:
            return None
        if len(mx.shape) >= 2 and len(my.shape) == 2 and len(mz.shape) == 2 and mx.shape[-1] == my.shape[0]:
            xy_shape = tuple(mx.shape[:-1]) + (my.shape[1],)
            xy = eg.add(
                ENode("matmul", (s["x"], s["y"])),
                ClassMeta(
                    shape=xy_shape,
                    dtype=mx.dtype,
                    is_const=mx.is_const and my.is_const,
                ),
            )
            return eg.add(ENode("matmul", (xy, s["z"])), eg.classes[cid].meta)
        return None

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
            ab = eg.add(
                ENode("matmul", (s["y"], s["z"])),
                ClassMeta(
                    shape=(ma.shape[0], mb.shape[1]),
                    dtype=ma.dtype,
                    is_const=ma.is_const and mb.is_const,
                ),
            )
            x_ab = eg.add(
                ENode("matmul", (s["x"], ab)),
                ClassMeta(shape=eg.classes[cid].meta.shape, dtype=mx.dtype),
            )
            # Bias propagation: reshape (K,) -> (1, K) @ (K, N) -> reshape (N,)
            b1_2d = eg.add(
                ENode("reshape", (s["w"],), ((1, mb1.shape[0]),)),
                ClassMeta(shape=(1, mb1.shape[0]), dtype=mb1.dtype, is_const=mb1.is_const),
            )
            b_prod_2d = eg.add(
                ENode("matmul", (b1_2d, s["z"])),
                ClassMeta(
                    shape=(1, mb.shape[1]),
                    dtype=mb1.dtype,
                    is_const=mb1.is_const and mb.is_const,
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
    rules.append(
        RewriteRule(
            name="add_const_assoc",
            lhs=PatOp("add", (PatOp("add", (X, Y)), Z)),
            apply_fn=lambda eg, cid, s: eg.add(
                ENode(
                    "add",
                    (
                        s["x"],
                        eg.add(
                            ENode("add", (s["y"], s["z"])),
                            ClassMeta(
                                shape=_infer_broadcast_shape(
                                    eg.classes[s["y"]].meta.shape, eg.classes[s["z"]].meta.shape
                                ),
                                dtype=eg.classes[s["y"]].meta.dtype,
                                is_const=True,
                            ),
                        ),
                    ),
                ),
                eg.classes[cid].meta,
            )
            if eg.classes[s["y"]].meta.is_const
            and eg.classes[s["z"]].meta.is_const
            and _infer_broadcast_shape(eg.classes[s["y"]].meta.shape, eg.classes[s["z"]].meta.shape)
            is not None
            else None,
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

    # 9. Transpose-MatMul Duality for 2D matrices: transpose(A @ B, -2, -1) -> transpose(B) @ transpose(A)
    def _transpose_matmul_duality(eg: EGraph, cid: int, s: dict[str, int]) -> int | None:
        ec_outer = eg.classes[cid]
        for outer_n in ec_outer.nodes:
            if outer_n.op != "transpose":
                continue
            d0, d1 = outer_n.attrs
            mx = eg.classes[s["x"]].meta
            my = eg.classes[s["y"]].meta
            if mx.shape is None or my.shape is None or len(mx.shape) != 2 or len(my.shape) != 2:
                continue
            if {d0 % 2, d1 % 2} != {0, 1}:
                continue
            ty = eg.add(
                ENode("transpose", (s["y"],), (0, 1)),
                ClassMeta(shape=(my.shape[1], my.shape[0]), dtype=my.dtype, is_const=my.is_const),
            )
            tx = eg.add(
                ENode("transpose", (s["x"],), (0, 1)),
                ClassMeta(shape=(mx.shape[1], mx.shape[0]), dtype=mx.dtype, is_const=mx.is_const),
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

    return [
        RewriteRule(name=rule.name, lhs=rule.lhs, apply_fn=_frozen(rule.apply_fn))
        for rule in rules
    ]
