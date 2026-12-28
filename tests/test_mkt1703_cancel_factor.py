# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""MKT-1703: add/sub cancellation and common-scalar factoring rules."""

from __future__ import annotations

import operator
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

_TESTS_DIR = Path(__file__).resolve().parent
if str(_TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(_TESTS_DIR))

from corpus.builders import CORPUS  # noqa: E402
from corpus.runner import _entry_config, _entry_inputs  # noqa: E402

from markat.egraph._rs_bridge import (  # noqa: E402
    make_egraph,
    standard_rule_names,
    unified_ported_rule_names,
)
from markat.egraph.core import ClassMeta, ENode  # noqa: E402
from markat.simplifier import MarkatSimplifier  # noqa: E402

_NEW_RULES = (
    "add_sub_cancel_left",
    "sub_add_cancel_left",
    "add_mul_factor_left",
    "add_mul_factor_right",
    "add_mul_factor_left_right",
    "add_mul_factor_right_left",
)
_CANCEL_RULES = (
    "add_sub_cancel_right",
    "add_sub_cancel_left",
    "sub_add_cancel_right",
    "sub_add_cancel_left",
)
_FACTOR_RULES = (
    "add_mul_factor_left",
    "add_mul_factor_right",
    "add_mul_factor_left_right",
    "add_mul_factor_right_left",
)


def test_mkt1703_rules_registered_in_unified_ported_only() -> None:
    ported = unified_ported_rule_names()
    std = standard_rule_names()
    for name in (*_CANCEL_RULES, *_FACTOR_RULES):
        assert name in ported
        assert name not in std


def test_mkt1703_arch34_poolformer_cancels_add_sub() -> None:
    entry = CORPUS["arch34_poolformer_meta"]
    torch.manual_seed(entry.seed)
    model = entry.build()
    inputs = _entry_inputs(entry)

    gm, rep = MarkatSimplifier(_entry_config(entry.config_kind)).simplify(model, inputs)
    with torch.no_grad():
        torch.testing.assert_close(gm(*inputs), model(*inputs), atol=1e-5, rtol=1e-5)

    descs = " ".join(ev.description for ev in rep.rewrites if ev.phase == "algebraic_egraph")
    assert "sub_add_cancel_left" in descs
    sub_nodes = [
        n for n in gm.graph.nodes if n.op == "call_function" and n.target in (operator.sub, torch.sub)
    ]
    assert not sub_nodes


def test_mkt1703_arch64_rwkv6_factors_common_half() -> None:
    entry = CORPUS["arch64_rwkv6_wkv"]
    torch.manual_seed(entry.seed)
    model = entry.build()
    inputs = _entry_inputs(entry)

    gm, rep = MarkatSimplifier(_entry_config(entry.config_kind)).simplify(model, inputs)
    with torch.no_grad():
        torch.testing.assert_close(gm(*inputs), model(*inputs), atol=1e-5, rtol=1e-5)

    descs = " ".join(ev.description for ev in rep.rewrites if ev.phase == "algebraic_egraph")
    assert "add_mul_factor_left" in descs
    half_muls = [
        n
        for n in gm.graph.nodes
        if n.op == "call_function"
        and n.target in (operator.mul, torch.mul)
        and any(arg == 0.5 for arg in n.args)
    ]
    assert len(half_muls) == 1


def test_mkt1703_bridge_guards_and_commutations() -> None:
    eg = make_egraph()
    x = eg.add(ENode("leaf", (), ("x",)), ClassMeta(shape=(1, 6, 16), dtype=torch.float32))
    y = eg.add(ENode("leaf", (), ("y",)), ClassMeta(shape=(1, 6, 16), dtype=torch.float32))
    bcast = eg.add(ENode("leaf", (), ("b",)), ClassMeta(shape=(1, 1, 16), dtype=torch.float32))
    c_half = eg.add(
        ENode("scalar", (), (0.5,)),
        ClassMeta(shape=(), dtype=torch.float32, is_const=True, scalar_val=0.5),
    )
    c_inf = eg.add(
        ENode("scalar", (), (float("inf"),)),
        ClassMeta(shape=(), dtype=torch.float32, is_const=True, scalar_val=float("inf")),
    )

    # All 4 cancel orders on matching float32 shape
    xy = eg.add(ENode("add", (x, y)), ClassMeta(shape=(1, 6, 16), dtype=torch.float32))
    yx = eg.add(ENode("add", (y, x)), ClassMeta(shape=(1, 6, 16), dtype=torch.float32))
    xmy = eg.add(ENode("sub", (x, y)), ClassMeta(shape=(1, 6, 16), dtype=torch.float32))
    ymx = eg.add(ENode("sub", (y, x)), ClassMeta(shape=(1, 6, 16), dtype=torch.float32))
    asr = eg.add(ENode("sub", (xy, y)), ClassMeta(shape=(1, 6, 16), dtype=torch.float32))
    asl = eg.add(ENode("sub", (yx, y)), ClassMeta(shape=(1, 6, 16), dtype=torch.float32))
    sar = eg.add(ENode("add", (xmy, y)), ClassMeta(shape=(1, 6, 16), dtype=torch.float32))
    sal = eg.add(ENode("add", (x, ymx)), ClassMeta(shape=(1, 6, 16), dtype=torch.float32))

    # Mismatched broadcast shape must not cancel
    b_sub = eg.add(ENode("sub", (y, bcast)), ClassMeta(shape=(1, 6, 16), dtype=torch.float32))
    b_add = eg.add(ENode("add", (bcast, b_sub)), ClassMeta(shape=(1, 6, 16), dtype=torch.float32))

    # Infinite constant factor must not fire
    ix = eg.add(ENode("mul", (c_inf, x)), ClassMeta(shape=(1, 6, 16), dtype=torch.float32))
    iy = eg.add(ENode("mul", (c_inf, y)), ClassMeta(shape=(1, 6, 16), dtype=torch.float32))
    inf_sum = eg.add(ENode("add", (ix, iy)), ClassMeta(shape=(1, 6, 16), dtype=torch.float32))

    # Finite scalar factor on matching float32 shape must fire
    hx = eg.add(ENode("mul", (c_half, x)), ClassMeta(shape=(1, 6, 16), dtype=torch.float32))
    hy = eg.add(ENode("mul", (y, c_half)), ClassMeta(shape=(1, 6, 16), dtype=torch.float32))
    f_sum = eg.add(ENode("add", (hx, hy)), ClassMeta(shape=(1, 6, 16), dtype=torch.float32))

    fired = eg.saturate(list(_NEW_RULES) + list(_CANCEL_RULES), max_iterations=2, node_limit=200)
    assert "sub_add_cancel_left" in fired
    assert "add_sub_cancel_left" in fired
    assert "add_mul_factor_left_right" in fired
    assert eg.find(asr) == eg.find(x)
    assert eg.find(asl) == eg.find(x)
    assert eg.find(sar) == eg.find(x)
    assert eg.find(sal) == eg.find(y)
    assert eg.find(b_add) != eg.find(y)
    assert not any(
        n.op == "mul" and eg.find(n.args[0]) == eg.find(c_inf) and any(
            sn.op == "add" for sn in eg.classes[eg.find(n.args[1])].nodes
        )
        for n in eg.classes[eg.find(inf_sum)].nodes
    )
    assert any(
        n.op == "mul" and eg.find(n.args[0]) == eg.find(c_half) and any(
            sn.op == "add" for sn in eg.classes[eg.find(n.args[1])].nodes
        )
        for n in eg.classes[eg.find(f_sum)].nodes
    )


def test_mkt1703_sub_add_cancel_end_to_end_tiny_module() -> None:
    class _CancelMod(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            y = F.relu(x)
            return (y - x) + x

    torch.manual_seed(0)
    x = torch.randn(2, 4)
    mod = _CancelMod().eval()
    gm, rep = MarkatSimplifier().simplify(mod, (x,))
    with torch.no_grad():
        torch.testing.assert_close(gm(x), mod(x), atol=1e-6, rtol=1e-6)
    descs = " ".join(ev.description for ev in rep.rewrites if ev.phase == "algebraic_egraph")
    assert "sub_add_cancel_right" in descs
