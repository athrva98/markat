"""MKT-1703 (#539): add/sub cancellation and common-scalar factoring rules."""

from __future__ import annotations

import math

import pytest
import torch

from markat.egraph._rs_bridge import make_egraph
from markat.egraph.core import ClassMeta, ENode
from markat.egraph.scheduler import RuleClass, classify_rule


def _leaf(eg, name: str, shape: tuple[int, ...], dtype=torch.float32, **kwargs) -> int:
    return eg.add(ENode("leaf", (), (name,)), ClassMeta(shape=shape, dtype=dtype, **kwargs))


def _scalar(eg, val: float, dtype=torch.float32) -> int:
    return eg.add(
        ENode("scalar", (), (val,)),
        ClassMeta(shape=(), dtype=dtype, is_const=True, scalar_val=val),
    )


def test_scheduler_classifies_mkt1703_rules_as_shrinking() -> None:
    for name in (
        "add_sub_cancel_right",
        "add_sub_cancel_left",
        "sub_add_cancel_right",
        "sub_add_cancel_left",
        "common_scalar_factor",
    ):
        assert classify_rule(name) is RuleClass.SHRINKING


@pytest.mark.parametrize(
    "rule,build_outer",
    [
        ("add_sub_cancel_right", lambda eg, x, y, sh, dt: eg.add(ENode("add", (x, eg.add(ENode("sub", (y, x)), ClassMeta(shape=sh, dtype=dt)))), ClassMeta(shape=sh, dtype=dt))),
        ("add_sub_cancel_left", lambda eg, x, y, sh, dt: eg.add(ENode("add", (eg.add(ENode("sub", (y, x)), ClassMeta(shape=sh, dtype=dt)), x)), ClassMeta(shape=sh, dtype=dt))),
        ("sub_add_cancel_right", lambda eg, x, y, sh, dt: eg.add(ENode("sub", (eg.add(ENode("add", (x, y)), ClassMeta(shape=sh, dtype=dt)), y)), ClassMeta(shape=sh, dtype=dt))),
        ("sub_add_cancel_left", lambda eg, x, y, sh, dt: eg.add(ENode("sub", (eg.add(ENode("add", (y, x)), ClassMeta(shape=sh, dtype=dt)), y)), ClassMeta(shape=sh, dtype=dt))),
    ],
)
def test_add_sub_cancellation_fires_for_matching_shape_and_dtype(rule: str, build_outer) -> None:
    eg = make_egraph()
    sh = (2, 4)
    x = _leaf(eg, "x", sh, torch.float32)
    y = _leaf(eg, "y", sh, torch.float32)
    outer = build_outer(eg, x, y, sh, torch.float32)
    expected = y if rule.startswith("add_sub") else x
    fired = eg.saturate([rule], max_iterations=2)
    assert rule in fired
    assert eg.find(outer) == eg.find(expected)


def test_add_sub_cancellation_guards_decline_unsafe_cases() -> None:
    # 1. Non-finite cancelled operand (Inf / NaN) declines.
    for bad in (math.inf, -math.inf, math.nan):
        eg = make_egraph()
        x = _scalar(eg, bad, torch.float32)
        y = _leaf(eg, "y", (), torch.float32)
        sub = eg.add(ENode("sub", (y, x)), ClassMeta(shape=(), dtype=torch.float32))
        eg.add(ENode("add", (x, sub)), ClassMeta(shape=(), dtype=torch.float32))
        assert eg.saturate(["add_sub_cancel_right"], max_iterations=2) == []

    # 2. Broadcast shape mismatch (target (1, 4) vs outer (2, 4)) declines.
    eg_bc = make_egraph()
    x_bc = _leaf(eg_bc, "x", (2, 4), torch.float32)
    y_bc = _leaf(eg_bc, "y", (1, 4), torch.float32)
    sub_bc = eg_bc.add(ENode("sub", (y_bc, x_bc)), ClassMeta(shape=(2, 4), dtype=torch.float32))
    eg_bc.add(ENode("add", (x_bc, sub_bc)), ClassMeta(shape=(2, 4), dtype=torch.float32))
    assert eg_bc.saturate(["add_sub_cancel_right"], max_iterations=2) == []

    # 3. Dtype mismatch (float16 vs float32, or complex64) declines.
    eg_dt = make_egraph()
    x_dt = _leaf(eg_dt, "x", (2, 4), torch.float16)
    y_dt = _leaf(eg_dt, "y", (2, 4), torch.float32)
    sub_dt = eg_dt.add(ENode("sub", (y_dt, x_dt)), ClassMeta(shape=(2, 4), dtype=torch.float32))
    eg_dt.add(ENode("add", (x_dt, sub_dt)), ClassMeta(shape=(2, 4), dtype=torch.float32))
    assert eg_dt.saturate(["add_sub_cancel_right"], max_iterations=2) == []

    eg_cx = make_egraph()
    x_cx = _leaf(eg_cx, "x", (2, 4), torch.complex64)
    y_cx = _leaf(eg_cx, "y", (2, 4), torch.complex64)
    sub_cx = eg_cx.add(ENode("sub", (y_cx, x_cx)), ClassMeta(shape=(2, 4), dtype=torch.complex64))
    eg_cx.add(ENode("add", (x_cx, sub_cx)), ClassMeta(shape=(2, 4), dtype=torch.complex64))
    assert eg_cx.saturate(["add_sub_cancel_right"], max_iterations=2) == []


def test_common_scalar_factor_fires_and_guards() -> None:
    # Fires for all orientations when c1 == c2 is finite scalar constant.
    for left_swap, right_swap in ((False, False), (True, False), (False, True), (True, True)):
        eg = make_egraph()
        sh = (2, 4)
        c1 = _scalar(eg, 0.5, torch.float32)
        c2 = _scalar(eg, 0.5, torch.float32)
        x = _leaf(eg, "x", sh, torch.float32)
        y = _leaf(eg, "y", sh, torch.float32)
        m1_args = (x, c1) if left_swap else (c1, x)
        m2_args = (y, c2) if right_swap else (c2, y)
        m1 = eg.add(ENode("mul", m1_args), ClassMeta(shape=sh, dtype=torch.float32))
        m2 = eg.add(ENode("mul", m2_args), ClassMeta(shape=sh, dtype=torch.float32))
        outer = eg.add(ENode("add", (m1, m2)), ClassMeta(shape=sh, dtype=torch.float32))
        assert "common_scalar_factor" in eg.saturate(["common_scalar_factor"], max_iterations=2)
        assert any(n.op == "mul" and any(op_n.op == "add" for op_n in eg.classes[eg.find(n.args[1])].nodes) for n in eg.classes[eg.find(outer)].nodes)

    # Declines for mismatched scalars, NaN/Inf, subnormal, non-const, or complex.
    for val_a, val_b, dt in (
        (0.5, 0.25, torch.float32),
        (math.nan, math.nan, torch.float32),
        (math.inf, math.inf, torch.float32),
        (1e-6, 1e-6, torch.float16),
        (0.5, 0.5, torch.complex64),
    ):
        eg = make_egraph()
        sh = (2, 4)
        c1 = _scalar(eg, val_a, dt)
        c2 = _scalar(eg, val_b, dt)
        x = _leaf(eg, "x", sh, dt)
        y = _leaf(eg, "y", sh, dt)
        m1 = eg.add(ENode("mul", (c1, x)), ClassMeta(shape=sh, dtype=dt))
        m2 = eg.add(ENode("mul", (c2, y)), ClassMeta(shape=sh, dtype=dt))
        eg.add(ENode("add", (m1, m2)), ClassMeta(shape=sh, dtype=dt))
        assert eg.saturate(["common_scalar_factor"], max_iterations=2) == []
