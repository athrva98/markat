# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Behavioral tests for MKT-1702: functional Conv1d/Conv2d/BatchNorm whole-block lifting."""

from __future__ import annotations

import operator
from typing import Any

import pytest
import torch
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F
from torch.fx.passes.shape_prop import ShapeProp

import markat
from markat.cost_model import RooflineCostModel
from markat.egraph import _rs_bridge
from markat.egraph.core import ClassMeta, ENode
from markat.egraph.pass_runner import (
    AlgebraicConfig,
    HardwareProfile,
    _batch_norm_spelling,
    _conv_spelling,
    _emitted_dtype,
    _is_algebraic_node,
    _make_enode_cost_fn,
    run_egraph_simplification,
)
from markat.passes.block_templates import _build_recipe


def _run_gm(gm: fx.GraphModule, x: torch.Tensor) -> tuple[Any, torch.Tensor, torch.Tensor]:
    ShapeProp(gm).propagate(x)
    with torch.no_grad():
        ref = gm(x)
    report = run_egraph_simplification(
        gm,
        config=AlgebraicConfig(enable_egraph=True),
        hardware=HardwareProfile(),
        restrict_nodes=None,
    )
    with torch.no_grad():
        out = gm(x)
    return report, ref, out


def test_conv1d_and_conv2d_functional_and_aten_lift_and_simplify() -> None:
    class _ConvBlocks(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w1 = nn.Parameter(torch.randn(4, 3, 3))
            self.b1 = nn.Parameter(torch.randn(4))
            self.w2 = nn.Parameter(torch.randn(4, 4, 3, 3))
            self.b2 = nn.Parameter(torch.randn(4))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            c1 = torch.ops.aten.conv1d.default(x * 1.0, self.w1, self.b1, [1], [1], [1], 1)
            c1_dup = F.conv1d(x, self.w1, self.b1, stride=1, padding=1)
            merged = (c1 + c1_dup).unsqueeze(-1)
            c2 = torch.ops.aten.conv2d.default(merged, self.w2, self.b2, [1, 1], [1, 1], [1, 1], 1)
            return c2 * 1.0

    x = torch.randn(2, 3, 8)
    gm = fx.symbolic_trace(_ConvBlocks().eval())
    events, ref, out = _run_gm(gm, x)
    assert events
    assert torch.allclose(out, ref, atol=1e-5, rtol=1e-5)
    # CSE deduplicates identical conv1d calls after x * 1.0 -> x.
    conv1d_calls = [
        n for n in gm.graph.nodes if n.op == "call_function" and n.target is F.conv1d
    ]
    assert len(conv1d_calls) == 1


def test_batch_norm_functional_and_aten_all_optional_combinations() -> None:
    class _BnVariants(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.ones(4))
            self.b = nn.Parameter(torch.zeros(4))
            self.register_buffer("rm", torch.zeros(4))
            self.register_buffer("rv", torch.ones(4))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            a = F.batch_norm(x * 1.0, self.rm, self.rv, self.w, self.b, False, 0.1, 1e-5)
            b = torch.ops.aten.batch_norm.default(
                a, None, None, self.rm, self.rv, False, 0.1, 1e-5, True
            )
            c = torch.ops.aten.batch_norm.default(
                b, self.w, None, self.rm, self.rv, False, 0.1, 1e-5, False
            )
            d = torch.ops.aten.batch_norm.default(
                c, None, self.b, self.rm, self.rv, False, 0.1, 1e-5, True
            )
            return d * 1.0

    x = torch.randn(2, 4, 6)
    gm = fx.symbolic_trace(_BnVariants().eval())
    events, ref, out = _run_gm(gm, x)
    assert events
    assert torch.allclose(out, ref, atol=1e-5, rtol=1e-5)
    bn_calls = [
        n
        for n in gm.graph.nodes
        if n.op == "call_function" and n.target is torch.ops.aten.batch_norm.default
    ]
    assert len(bn_calls) == 4


def test_conv_and_batch_norm_spelling_gates_and_declines() -> None:
    g = fx.Graph()
    x = g.placeholder("x")
    w = g.placeholder("w")
    b = g.placeholder("b")
    rm = g.placeholder("rm")
    rv = g.placeholder("rv")

    # Conv1d/Conv2d valid & invalid spellings
    c1_ok = g.call_function(F.conv1d, (x, w), {"stride": 2, "padding": 1})
    assert _conv_spelling(c1_ok, 1) == (x, w, None, (2, 1, 1, 1))
    c2_ok = g.call_function(F.conv2d, (x, w, b, (1, 2), (0, 1), (1, 1), 2))
    assert _conv_spelling(c2_ok, 2) == (x, w, b, (1, 2, 0, 1, 1, 1, 2))
    assert _is_algebraic_node(c1_ok, {}) is True
    assert _is_algebraic_node(c2_ok, {}) is True
    assert _is_algebraic_node(g.call_function(F.conv1d, (x, w)), {}) is True
    assert _is_algebraic_node(g.call_function(F.conv2d, (x, w)), {}) is True

    assert _conv_spelling(g.call_function(F.conv1d, (x,)), 1) is None
    assert _conv_spelling(g.call_function(F.conv1d, (1, w)), 1) is None
    assert _conv_spelling(g.call_function(F.conv1d, (x, w), {"bad": 1}), 1) is None
    assert _conv_spelling(g.call_function(F.conv1d, (x, w, b), {"bias": b}), 1) is None
    assert _conv_spelling(g.call_function(F.conv1d, (x, w, "bad_b")), 1) is None
    assert _conv_spelling(g.call_function(F.conv1d, (x, w), {"stride": 0}), 1) is None
    assert _conv_spelling(g.call_function(F.conv1d, (x, w), {"padding": -1}), 1) is None
    assert _conv_spelling(g.call_function(F.conv1d, (x, w), {"dilation": 0}), 1) is None
    assert _conv_spelling(g.call_function(F.conv1d, (x, w), {"groups": True}), 1) is None
    assert _conv_spelling(g.call_function(F.conv1d, (x, w), {"groups": 0}), 1) is None

    # BatchNorm valid & invalid spellings
    bn_f = g.call_function(F.batch_norm, (x, rm, rv), {"weight": w, "eps": 1e-4})
    assert _batch_norm_spelling(bn_f) == (x, w, None, rm, rv, (0.1, 1e-4, 1, 1, 0, 1, 1))
    bn_aten = g.call_function(
        torch.ops.aten.batch_norm.default,
        (x, w, b, rm, rv, False, 0.2, 1e-5, False),
    )
    assert _batch_norm_spelling(bn_aten) == (x, w, b, rm, rv, (0.2, 1e-5, 0, 1, 1, 1, 1))
    assert _is_algebraic_node(bn_f, {}) is True
    assert _is_algebraic_node(bn_aten, {}) is True

    assert _batch_norm_spelling(g.call_function(F.batch_norm, (x, rm))) is None
    assert _batch_norm_spelling(g.call_function(F.batch_norm, (1, rm, rv))) is None
    assert _batch_norm_spelling(g.call_function(F.batch_norm, (x, rm, rv), {"bad": 1})) is None
    assert _batch_norm_spelling(g.call_function(F.batch_norm, (x, rm, rv, w), {"weight": w})) is None
    assert _batch_norm_spelling(g.call_function(F.batch_norm, (x, "bad_rm", rv))) is None
    assert _batch_norm_spelling(g.call_function(F.batch_norm, (x, rm, rv, w, b, True))) is None
    assert _batch_norm_spelling(g.call_function(F.batch_norm, (x, rm, rv), {"eps": -1.0})) is None
    assert (
        _batch_norm_spelling(
            g.call_function(
                torch.ops.aten.batch_norm.default,
                (x, w, b, rm, rv, False, 0.1, 1e-5, "yes"),
            )
        )
        is None
    )


def test_conv_and_batch_norm_shape_dtype_guards_fail_closed() -> None:
    """Invalid runtime shapes/dtypes decline to opaque leaves without breaking output."""
    g = fx.Graph()
    x = g.placeholder("x")
    w_bad = g.placeholder("w_bad")
    rm_bad = g.placeholder("rm_bad")
    rv_bad = g.placeholder("rv_bad")
    # Bad rank for conv1d (4D weight) & bad running_mean shape for batch_norm
    c1 = g.call_function(F.conv1d, (x, w_bad))
    bn = g.call_function(F.batch_norm, (c1, rm_bad, rv_bad))
    one = g.call_function(torch.mul, (bn, 1.0))
    g.output(one)
    gm = fx.GraphModule(nn.Module(), g)
    # Without concrete meta, conv1d & batch_norm decline cleanly to opaque leaves.
    report = run_egraph_simplification(
        gm,
        config=AlgebraicConfig(enable_egraph=True),
        hardware=HardwareProfile(),
        restrict_nodes=None,
    )
    assert report is not None

    # With concrete meta that violates rank/channel contracts, both also decline cleanly.
    g2 = fx.Graph()
    x2 = g2.placeholder("x")
    x2.meta["tensor_meta"] = type("_M", (), {"shape": (2, 3, 8), "dtype": torch.float32})()
    w2 = g2.placeholder("w")
    w2.meta["tensor_meta"] = type("_M", (), {"shape": (4, 3, 3, 3), "dtype": torch.float32})()
    rm2 = g2.placeholder("rm")
    rm2.meta["tensor_meta"] = type("_M", (), {"shape": (99,), "dtype": torch.float32})()
    rv2 = g2.placeholder("rv")
    rv2.meta["tensor_meta"] = type("_M", (), {"shape": (99,), "dtype": torch.float32})()
    c1_bad = g2.call_function(F.conv1d, (x2, w2))
    bn_bad = g2.call_function(F.batch_norm, (x2, rm2, rv2))
    g2.output(
        (
            g2.call_function(operator.mul, (c1_bad, 1.0)),
            g2.call_function(operator.mul, (bn_bad, 1.0)),
        )
    )
    gm2 = fx.GraphModule(nn.Module(), g2)
    assert (
        run_egraph_simplification(
            gm2,
            config=AlgebraicConfig(enable_egraph=True),
            hardware=HardwareProfile(),
            restrict_nodes=set(),
        )
        is not None
    )

    # Also check _emitted_dtype & _make_enode_cost_fn for conv1d and batch_norm.
    assert (
        _emitted_dtype(
            ENode("conv1d", (0, 1, 2), (1, 1, 1, 1)),
            [torch.float32, torch.float32, torch.float32],
            [(2, 3, 8), (4, 3, 3), (4,)],
        )
        == torch.float32
    )
    assert (
        _emitted_dtype(
            ENode("batch_norm", (0, 1, 2), (0.1, 1e-5, 1, 0, 0, 1, 1)),
            [torch.float32, torch.float32, torch.float32],
            [(2, 3, 8), (3,), (3,)],
        )
        == torch.float32
    )

    c1_classes = {
        0: ClassMeta(shape=(2, 3, 8), dtype=torch.float32),
        1: ClassMeta(shape=(4, 3, 3), dtype=torch.float32),
        2: ClassMeta(shape=(2, 3), dtype=torch.float32),
    }

    class _FakeGraph:
        def __init__(self, metas: dict[int, ClassMeta]) -> None:
            self.classes = {
                cid: type("_C", (), {"meta": meta})() for cid, meta in metas.items()
            }

        def find(self, cid: int) -> int:
            return cid

    cost_fn = _make_enode_cost_fn(RooflineCostModel())
    fg = _FakeGraph(c1_classes)
    assert cost_fn(ENode("conv1d", (0, 1), (1, 1, 1, 1)), fg) > 0.0
    assert cost_fn(ENode("conv1d", (2, 2), (1, 1, 1, 1)), fg) > 0.0
    assert cost_fn(ENode("batch_norm", (0,), (0.1, 1e-5, 1, 0, 0, 0, 0)), fg) > 0.0


def test_block_templates_covers_conv1d_and_batch_norm() -> None:
    class _Block(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.randn(4, 4, 3))
            self.b = nn.Parameter(torch.randn(4))
            self.register_buffer("rm", torch.zeros(4))
            self.register_buffer("rv", torch.ones(4))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            c = F.conv1d(x, self.w, self.b, padding=1)
            n = F.batch_norm(c, self.rm, self.rv, training=False)
            return n * 1.0

    class _Repeated(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.b0 = _Block()
            self.b1 = _Block()
            self.b2 = _Block()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.b2(self.b1(self.b0(x)))

    x = torch.randn(2, 4, 8)
    model = _Repeated().eval()
    with torch.no_grad():
        ref = model(x)
    gm, _ = markat.simplify(model, example_inputs=x)
    with torch.no_grad():
        out = gm(x)
    assert torch.allclose(out, ref, atol=1e-5, rtol=1e-5)

    # _build_recipe handles valid and invalid conv1d/batch_norm spellings.
    vg = fx.Graph()
    vx = vg.placeholder("x")
    vw = vg.placeholder("w")
    vrm = vg.placeholder("rm")
    vrv = vg.placeholder("rv")
    vc = vg.call_function(F.conv1d, (vx, vw))
    vbn = vg.call_function(F.batch_norm, (vx, vrm, vrv))
    vg.output((vc, vbn))
    v_pre = {vx, vw, vrm, vrv}
    assert _build_recipe(fx.GraphModule(nn.Module(), vg), v_pre, {}, v_pre, ()) is None

    for target, args in ((F.conv1d, (0,)), (F.batch_norm, (0,))):
        bg = fx.Graph()
        bx = bg.placeholder("x")
        bout = bg.call_function(target, (bx, *args))
        bg.output(bout)
        assert _build_recipe(fx.GraphModule(nn.Module(), bg), set(), {}, set(), ()) is None
