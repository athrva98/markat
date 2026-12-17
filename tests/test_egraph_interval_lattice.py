"""MKT-1504 slice 3 (#331): interval range lattice and FP reassociation guards."""

from __future__ import annotations

import math

import pytest
import torch

from markat.egraph._rs_bridge import make_egraph
from markat.egraph.core import (
    ClassMeta,
    ENode,
    check_fp_reassoc,
    derived_interval,
    fp_reassoc_safe,
    interval_add,
    interval_join,
    interval_matmul,
    interval_mul,
    interval_neg,
)


def _meta_of(eg, cid: int) -> ClassMeta:
    return eg.classes[eg.find(cid)].meta


def test_interval_join_nan_and_inf_safety() -> None:
    assert interval_join(None, (1.0, 2.0)) == (1.0, 2.0)
    assert interval_join((1.0, 2.0), None) == (1.0, 2.0)
    assert interval_join((-1.0, 2.0), (0.5, 4.0)) == (-1.0, 4.0)
    assert interval_join((-math.inf, 1.0), (0.0, 5.0)) == (-math.inf, 5.0)
    assert interval_join((0.0, 2.0), (-3.0, math.inf)) == (-3.0, math.inf)

    # NaN must propagate regardless of operand order.
    for nan_iv in ((math.nan, 1.0), (0.0, math.nan), (math.nan, math.nan)):
        joined_lr = interval_join(nan_iv, (0.0, 1.0))
        joined_rl = interval_join((0.0, 1.0), nan_iv)
        assert joined_lr is not None and math.isnan(joined_lr[0]) and math.isnan(joined_lr[1])
        assert joined_rl is not None and math.isnan(joined_rl[0]) and math.isnan(joined_rl[1])

    # Inverted interval (lo > hi) poisons to NaN.
    inv = interval_join((5.0, 1.0), (0.0, 2.0))
    assert inv is not None and math.isnan(inv[0]) and math.isnan(inv[1])


def test_interval_ops_and_derived_interval() -> None:
    assert interval_neg(None) is None
    assert interval_neg((-2.0, 5.0)) == (-5.0, 2.0)
    neg_nan = interval_neg((math.nan, 1.0))
    assert neg_nan is not None and math.isnan(neg_nan[0])

    assert interval_add((1.0, 2.0), (-3.0, 4.0)) == (-2.0, 6.0)
    add_nan = interval_add((-math.inf, 0.0), (math.inf, math.inf))
    assert math.isnan(add_nan[0])

    assert interval_mul((-2.0, 3.0), (-4.0, 5.0)) == (-12.0, 15.0)
    mul_zero_inf = interval_mul((0.0, 0.0), (1.0, math.inf))
    assert math.isnan(mul_zero_inf[0])

    assert interval_matmul((1.0, 2.0), (3.0, 4.0), 8) == (24.0, 64.0)
    assert interval_matmul((1.0, 2.0), (3.0, 4.0), 0) == (0.0, 0.0)
    mm_bad = interval_matmul((1.0, 2.0), (3.0, 4.0), -1)
    assert math.isnan(mm_bad[0])

    assert derived_interval(ClassMeta(interval=(-1.0, 3.0))) == (-1.0, 3.0)
    assert derived_interval(ClassMeta(scalar_val=2.5)) == (2.5, 2.5)
    assert derived_interval(ClassMeta(const_bounds=(4.0, 1.0, False))) == (-4.0, 4.0)
    assert derived_interval(ClassMeta()) is None
    nan_scalar = derived_interval(ClassMeta(scalar_val=math.nan))
    assert nan_scalar is not None and math.isnan(nan_scalar[0])
    nan_bounds = derived_interval(ClassMeta(const_bounds=(math.nan, 1.0, False)))
    assert nan_bounds is not None and math.isnan(nan_bounds[0])


def test_check_fp_reassoc_bounded_safe_and_decline_reasons() -> None:
    # Bounded-safe across add, mul, matmul.
    assert fp_reassoc_safe("add", [(-1.0, 1.0), (0.5, 2.0), (-0.5, 1.5)], dtype=torch.float32)
    assert fp_reassoc_safe("mul", [(1.0, 4.0), (0.5, 2.0), (2.0, 3.0)], dtype=torch.float16)
    assert fp_reassoc_safe(
        "matmul", [(0.0, 2.0), (0.5, 1.5), (1.0, 2.0)], dtype=torch.float16, contraction_k=4, contraction_k2=4
    )
    # Same-sign large add cannot cancel, only bounded by overflow.
    assert fp_reassoc_safe("add", [(1e8, 1e8), (1e8, 1e8), (1.0, 1.0)], dtype=torch.float32)

    # Unbounded / missing / inverted.
    res_missing = check_fp_reassoc("add", [None, (1.0, 2.0), (1.0, 2.0)], dtype=torch.float32)
    assert not res_missing.safe and res_missing.reason is not None and "unbounded" in res_missing.reason

    res_inf = check_fp_reassoc("mul", [(-math.inf, 1.0), (1.0, 2.0), (1.0, 2.0)], dtype=torch.float32)
    assert not res_inf.safe and res_inf.reason is not None and "unbounded" in res_inf.reason

    res_inv = check_fp_reassoc("add", [(3.0, 1.0), (1.0, 2.0), (1.0, 2.0)], dtype=torch.float32)
    assert not res_inv.safe and res_inv.reason is not None and "unbounded" in res_inv.reason

    # NaN.
    res_nan = check_fp_reassoc("matmul", [(math.nan, 1.0), (1.0, 2.0), (1.0, 2.0)], dtype=torch.float32)
    assert not res_nan.safe and res_nan.reason is not None and "nonfinite" in res_nan.reason

    # Overflow (operand and intermediate).
    res_op_ovf = check_fp_reassoc("add", [(70000.0, 70000.0), (1.0, 1.0), (1.0, 1.0)], dtype=torch.float16)
    assert not res_op_ovf.safe and res_op_ovf.reason is not None and "overflow" in res_op_ovf.reason

    res_add_ovf = check_fp_reassoc("add", [(40000.0, 50000.0), (20000.0, 30000.0), (1.0, 1.0)], dtype=torch.float16)
    assert not res_add_ovf.safe and res_add_ovf.reason is not None and "overflow" in res_add_ovf.reason

    res_mul_ovf = check_fp_reassoc("mul", [(200.0, 300.0), (200.0, 300.0), (1.0, 1.0)], dtype=torch.float16)
    assert not res_mul_ovf.safe and res_mul_ovf.reason is not None and "overflow" in res_mul_ovf.reason

    res_mm_ovf = check_fp_reassoc(
        "matmul", [(100.0, 100.0), (100.0, 100.0), (1.0, 1.0)], dtype=torch.float16, contraction_k=16
    )
    assert not res_mm_ovf.safe and res_mm_ovf.reason is not None and "overflow" in res_mm_ovf.reason

    # Subnormal underflow.
    res_sub = check_fp_reassoc("mul", [(1e-3, 1e-3), (1e-2, 1e-2), (1.0, 1.0)], dtype=torch.float16)
    assert not res_sub.safe and res_sub.reason is not None and "underflow" in res_sub.reason

    # Catastrophic cancellation.
    res_add_cancel = check_fp_reassoc("add", [(1e8, 1e8), (-1e8, -1e8), (1.0, 1.0)], dtype=torch.float32)
    assert not res_add_cancel.safe and res_add_cancel.reason is not None and "cancellation" in res_add_cancel.reason

    res_mm_cancel = check_fp_reassoc(
        "matmul", [(-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0)], dtype=torch.float16, contraction_k=64, contraction_k2=64
    )
    assert not res_mm_cancel.safe and res_mm_cancel.reason is not None and "cancellation" in res_mm_cancel.reason

    # Invalid arity / unsupported op.
    assert not check_fp_reassoc("add", [(1.0, 2.0)], dtype=torch.float32).safe
    assert not check_fp_reassoc("div", [(1.0, 2.0), (1.0, 2.0), (1.0, 2.0)], dtype=torch.float32).safe


def test_rust_bridge_interval_join_and_reassoc_gates() -> None:
    # 1. Interval join + element-preserving propagation across FFI.
    eg = make_egraph()
    a = eg.add(ENode("leaf", (), ("a",)), ClassMeta(shape=(4,), dtype=torch.float32, interval=(-1.0, 2.0)))
    b = eg.add(ENode("leaf", (), ("b",)), ClassMeta(shape=(4,), dtype=torch.float32, interval=(0.0, 5.0)))
    neg_a = eg.add(ENode("neg", (a,)), ClassMeta(shape=(4,), dtype=torch.float32))
    assert _meta_of(eg, neg_a).interval == (-2.0, 1.0)
    eg.merge(a, b)
    assert _meta_of(eg, a).interval == (-1.0, 5.0)

    # 2. Bounded-safe add_const_assoc fires.
    eg_safe = make_egraph()
    x = eg_safe.add(ENode("leaf", (), ("x",)), ClassMeta(shape=(4,), dtype=torch.float32, interval=(-1.0, 1.0)))
    c1 = eg_safe.add(ENode("scalar", (), (2.0,)), ClassMeta(shape=(), dtype=torch.float32, is_const=True, scalar_val=2.0))
    c2 = eg_safe.add(ENode("scalar", (), (-1.0,)), ClassMeta(shape=(), dtype=torch.float32, is_const=True, scalar_val=-1.0))
    inner = eg_safe.add(ENode("add", (x, c1)), ClassMeta(shape=(4,), dtype=torch.float32))
    eg_safe.add(ENode("add", (inner, c2)), ClassMeta(shape=(4,), dtype=torch.float32))
    assert "add_const_assoc" in eg_safe.saturate(["add_const_assoc"], max_iterations=2)

    # 3. Unbounded (-inf, +inf) declines add_const_assoc and matmul_assoc_right.
    eg_unb = make_egraph()
    xu = eg_unb.add(ENode("leaf", (), ("xu",)), ClassMeta(shape=(4,), dtype=torch.float32, interval=(-math.inf, math.inf)))
    cu1 = eg_unb.add(ENode("scalar", (), (2.0,)), ClassMeta(shape=(), dtype=torch.float32, is_const=True, scalar_val=2.0))
    cu2 = eg_unb.add(ENode("scalar", (), (3.0,)), ClassMeta(shape=(), dtype=torch.float32, is_const=True, scalar_val=3.0))
    iu = eg_unb.add(ENode("add", (xu, cu1)), ClassMeta(shape=(4,), dtype=torch.float32))
    eg_unb.add(ENode("add", (iu, cu2)), ClassMeta(shape=(4,), dtype=torch.float32))
    assert eg_unb.saturate(["add_const_assoc"], max_iterations=2) == []

    # 4. NaN interval declines mul_const_assoc.
    eg_nan = make_egraph()
    xn = eg_nan.add(ENode("leaf", (), ("xn",)), ClassMeta(shape=(4,), dtype=torch.float32, interval=(math.nan, math.nan)))
    cn1 = eg_nan.add(ENode("scalar", (), (2.0,)), ClassMeta(shape=(), dtype=torch.float32, is_const=True, scalar_val=2.0))
    cn2 = eg_nan.add(ENode("scalar", (), (3.0,)), ClassMeta(shape=(), dtype=torch.float32, is_const=True, scalar_val=3.0))
    in_mul = eg_nan.add(ENode("mul", (xn, cn1)), ClassMeta(shape=(4,), dtype=torch.float32))
    eg_nan.add(ENode("mul", (in_mul, cn2)), ClassMeta(shape=(4,), dtype=torch.float32))
    assert eg_nan.saturate(["mul_const_assoc"], max_iterations=2) == []

    # 5. Cancellation-unsafe add_const_assoc declines.
    eg_cancel = make_egraph()
    xc = eg_cancel.add(ENode("leaf", (), ("xc",)), ClassMeta(shape=(4,), dtype=torch.float32, interval=(1e8, 1e8)))
    cc1 = eg_cancel.add(ENode("scalar", (), (-1e8,)), ClassMeta(shape=(), dtype=torch.float32, is_const=True, scalar_val=-1e8))
    cc2 = eg_cancel.add(ENode("scalar", (), (1.0,)), ClassMeta(shape=(), dtype=torch.float32, is_const=True, scalar_val=1.0))
    ic = eg_cancel.add(ENode("add", (xc, cc1)), ClassMeta(shape=(4,), dtype=torch.float32))
    eg_cancel.add(ENode("add", (ic, cc2)), ClassMeta(shape=(4,), dtype=torch.float32))
    assert eg_cancel.saturate(["add_const_assoc"], max_iterations=2) == []

    # 6. Matmul associativity: bounded-safe fires, unbounded sibling declines.
    eg_mm = make_egraph()
    ma = eg_mm.add(ENode("leaf", (), ("ma",)), ClassMeta(shape=(2, 4), dtype=torch.float16, interval=(-1.0, 1.0)))
    mb = eg_mm.add(ENode("leaf", (), ("mb",)), ClassMeta(shape=(4, 4), dtype=torch.float16, is_const=True, interval=(0.5, 1.0)))
    mc = eg_mm.add(ENode("leaf", (), ("mc",)), ClassMeta(shape=(4, 2), dtype=torch.float16, is_const=True, interval=(0.5, 1.0)))
    mab = eg_mm.add(ENode("matmul", (ma, mb)), ClassMeta(shape=(2, 4), dtype=torch.float16))
    eg_mm.add(ENode("matmul", (mab, mc)), ClassMeta(shape=(2, 2), dtype=torch.float16))
    assert "matmul_assoc_right" in eg_mm.saturate(["matmul_assoc_right"], max_iterations=2)

    eg_mm_unb = make_egraph()
    ua = eg_mm_unb.add(ENode("leaf", (), ("ua",)), ClassMeta(shape=(2, 4), dtype=torch.float16, interval=(-1.0, 1.0)))
    ub = eg_mm_unb.add(ENode("leaf", (), ("ub",)), ClassMeta(shape=(4, 4), dtype=torch.float16, is_const=True))
    uc = eg_mm_unb.add(ENode("leaf", (), ("uc",)), ClassMeta(shape=(4, 2), dtype=torch.float16, is_const=True, interval=(0.5, 1.0)))
    uab = eg_mm_unb.add(ENode("matmul", (ua, ub)), ClassMeta(shape=(2, 4), dtype=torch.float16))
    eg_mm_unb.add(ENode("matmul", (uab, uc)), ClassMeta(shape=(2, 2), dtype=torch.float16))
    assert eg_mm_unb.saturate(["matmul_assoc_right"], max_iterations=2) == []

    # 7. Additional interval_add / interval_mul / interval_matmul / _iv_min_nonzero_abs / merge_from edges.
    from markat.egraph.core import _iv_min_nonzero_abs, interval_add, interval_matmul, interval_mul

    assert math.isnan(interval_add((2.0, 1.0), (0.0, 1.0))[0])
    assert math.isnan(interval_mul((2.0, 1.0), (0.0, 1.0))[0])
    assert math.isnan(interval_matmul((2.0, 1.0), (0.0, 1.0), 4)[0])
    assert interval_matmul((1.0, 2.0), (1.0, 2.0), 0) == (0.0, 0.0)
    assert math.isnan(interval_matmul((0.0, 0.0), (float("inf"), float("inf")), 4)[0])
    assert _iv_min_nonzero_abs((-5.0, -2.0)) == 2.0
    assert _iv_min_nonzero_abs((-1.0, 1.0)) is None

    m1 = ClassMeta(shape=(2,), dtype=torch.float32, interval=(1.0, 2.0))
    m2 = ClassMeta(shape=(3,), dtype=torch.float16, scalar_val=1.0, const_bounds=(1.0, 1.0, False), interval=(-1.0, 0.0))
    m1.merge_from(m2)
    assert m1.dtype_conflict and m1.interval == (-1.0, 2.0)
