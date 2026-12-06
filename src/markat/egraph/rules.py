# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Algebraic, associative, distributive, and layout rewrite rules for tensor E-Graphs."""

from __future__ import annotations

import functools
import math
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

    return [
        RewriteRule(name=rule.name, lhs=rule.lhs, apply_fn=_frozen(rule.apply_fn))
        for rule in rules
    ]
