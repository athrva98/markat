# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Behavioral tests for MKT-1704: functional Conv3d & ConvTranspose2d whole-block lifting."""

from __future__ import annotations

import operator
from typing import Any

import torch
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F
from torch.fx.passes.shape_prop import ShapeProp

import markat
from markat.cost_model import RooflineCostModel
from markat.egraph.core import ClassMeta, ENode
from markat.egraph.pass_runner import (
    AlgebraicConfig,
    HardwareProfile,
    _conv3d_spelling,
    _conv_transpose2d_spelling,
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
    events = run_egraph_simplification(
        gm,
        config=AlgebraicConfig(enable_egraph=True),
        hardware=HardwareProfile(),
        restrict_nodes=None,
    )
    with torch.no_grad():
        out = gm(x)
    return events, ref, out


def test_conv3d_functional_and_aten_lift_and_cse() -> None:
    class _Conv3dBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.randn(4, 2, 3, 3, 3))
            self.b = nn.Parameter(torch.randn(4))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            a = torch.ops.aten.conv3d.default(
                x * 1.0, self.w, self.b, [1, 1, 1], [1, 1, 1], [1, 1, 1], 1
            )
            b = F.conv3d(x, self.w, self.b, stride=1, padding=1)
            c = F.conv3d(x, self.w, None, stride=1, padding=1)
            return a + b + c

    x = torch.randn(1, 2, 4, 4, 4)
    gm = fx.symbolic_trace(_Conv3dBlock().eval())
    events, ref, out = _run_gm(gm, x)
    assert events
    assert torch.allclose(out, ref, atol=1e-5, rtol=1e-5)
    c3_calls = [n for n in gm.graph.nodes if n.op == "call_function" and n.target is F.conv3d]
    assert len(c3_calls) == 2


def test_conv_transpose2d_functional_and_aten_lift_and_cse() -> None:
    class _TConvBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.randn(3, 4, 3, 3))
            self.b = nn.Parameter(torch.randn(4))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            a = torch.ops.aten.conv_transpose2d.input(
                x * 1.0, self.w, self.b, [2, 2], [1, 1], [1, 1], 1, [1, 1]
            )
            b = F.conv_transpose2d(
                x, self.w, self.b, stride=2, padding=1, output_padding=1, groups=1, dilation=1
            )
            c = F.conv_transpose2d(
                x, self.w, None, stride=2, padding=1, output_padding=1, groups=1, dilation=1
            )
            return a + b + c

    x = torch.randn(2, 3, 4, 4)
    gm = fx.symbolic_trace(_TConvBlock().eval())
    events, ref, out = _run_gm(gm, x)
    assert events
    assert torch.allclose(out, ref, atol=1e-5, rtol=1e-5)
    tc_calls = [
        n for n in gm.graph.nodes if n.op == "call_function" and n.target is F.conv_transpose2d
    ]
    assert len(tc_calls) == 2


def test_conv3d_and_tconv2d_spelling_gates_and_declines() -> None:
    g = fx.Graph()
    x = g.placeholder("x")
    w = g.placeholder("w")
    b = g.placeholder("b")

    c3_ok = g.call_function(F.conv3d, (x, w), {"stride": 1, "padding": 1})
    assert _conv3d_spelling(c3_ok) == (x, w, None, (1, 1, 1, 1, 1, 1, 1, 1, 1, 1))
    c3_pos = g.call_function(F.conv3d, (x, w))
    assert _is_algebraic_node(c3_ok, {}) is True
    assert _is_algebraic_node(c3_pos, {}) is True

    assert _conv3d_spelling(g.call_function(F.conv3d, (x,))) is None
    assert _conv3d_spelling(g.call_function(F.conv3d, (1, w))) is None
    assert _conv3d_spelling(g.call_function(F.conv3d, (x, w), {"bad": 1})) is None
    assert _conv3d_spelling(g.call_function(F.conv3d, (x, w, b), {"bias": b})) is None
    assert _conv3d_spelling(g.call_function(F.conv3d, (x, w, "bad_b"))) is None
    assert _conv3d_spelling(g.call_function(F.conv3d, (x, w), {"stride": 0})) is None
    assert _conv3d_spelling(g.call_function(F.conv3d, (x, w), {"padding": -1})) is None
    assert _conv3d_spelling(g.call_function(F.conv3d, (x, w), {"dilation": 0})) is None
    assert _conv3d_spelling(g.call_function(F.conv3d, (x, w), {"groups": True})) is None

    tc_ok = g.call_function(F.conv_transpose2d, (x, w), {"stride": 2, "output_padding": 1})
    assert _conv_transpose2d_spelling(tc_ok) == (x, w, None, (2, 2, 0, 0, 1, 1, 1, 1, 1))
    tc_pos = g.call_function(F.conv_transpose2d, (x, w))
    assert _is_algebraic_node(tc_ok, {}) is True
    assert _is_algebraic_node(tc_pos, {}) is True

    assert _conv_transpose2d_spelling(g.call_function(F.conv_transpose2d, (x,))) is None
    assert _conv_transpose2d_spelling(g.call_function(F.conv_transpose2d, (1, w))) is None
    assert _conv_transpose2d_spelling(g.call_function(F.conv_transpose2d, (x, w), {"bad": 1})) is None
    assert (
        _conv_transpose2d_spelling(g.call_function(F.conv_transpose2d, (x, w, b), {"bias": b}))
        is None
    )
    assert _conv_transpose2d_spelling(g.call_function(F.conv_transpose2d, (x, w, "bad_b"))) is None
    assert (
        _conv_transpose2d_spelling(g.call_function(F.conv_transpose2d, (x, w), {"stride": 0}))
        is None
    )
    assert (
        _conv_transpose2d_spelling(
            g.call_function(F.conv_transpose2d, (x, w), {"stride": 1, "output_padding": 1})
        )
        is None
    )
    assert (
        _conv_transpose2d_spelling(g.call_function(F.conv_transpose2d, (x, w), {"groups": False}))
        is None
    )


def test_conv3d_and_tconv2d_guards_cost_and_block_templates() -> None:
    # Missing meta and mismatched rank/spatial guards fail closed.
    g = fx.Graph()
    x = g.placeholder("x")
    w = g.placeholder("w")
    c3 = g.call_function(F.conv3d, (x, w))
    tc = g.call_function(F.conv_transpose2d, (x, w))
    g.output((c3, tc))
    assert (
        run_egraph_simplification(
            fx.GraphModule(nn.Module(), g),
            config=AlgebraicConfig(enable_egraph=True),
            hardware=HardwareProfile(),
            restrict_nodes=None,
        )
        is not None
    )

    g2 = fx.Graph()
    x2 = g2.placeholder("x")
    x2.meta["tensor_meta"] = type("_M", (), {"shape": (1, 2, 1, 1, 1), "dtype": torch.float32})()
    w2 = g2.placeholder("w")
    w2.meta["tensor_meta"] = type("_M", (), {"shape": (4, 2, 5, 5, 5), "dtype": torch.float32})()
    c3_zero = g2.call_function(F.conv3d, (x2, w2))
    g2.output(g2.call_function(operator.mul, (c3_zero, 1.0)))
    assert (
        run_egraph_simplification(
            fx.GraphModule(nn.Module(), g2),
            config=AlgebraicConfig(enable_egraph=True),
            hardware=HardwareProfile(),
            restrict_nodes=None,
        )
        is not None
    )

    # _emitted_dtype & _make_enode_cost_fn
    assert (
        _emitted_dtype(
            ENode("conv3d", (0, 1), (1, 1, 1, 1, 1, 1, 1, 1, 1, 1)),
            [torch.float32, torch.float32],
            [(1, 2, 4, 4, 4), (4, 2, 3, 3, 3)],
        )
        == torch.float32
    )
    assert (
        _emitted_dtype(
            ENode("conv_transpose2d", (0, 1), (1, 1, 0, 0, 0, 0, 1, 1, 1)),
            [torch.float32, torch.float32],
            [(2, 3, 4, 4), (3, 4, 3, 3)],
        )
        == torch.float32
    )

    classes = {
        0: ClassMeta(shape=(1, 2, 4, 4, 4), dtype=torch.float32),
        1: ClassMeta(shape=(4, 2, 3, 3, 3), dtype=torch.float32),
        2: ClassMeta(shape=(2, 3, 4, 4), dtype=torch.float32),
        3: ClassMeta(shape=(3, 4, 3, 3), dtype=torch.float32),
        4: ClassMeta(shape=(2, 3), dtype=torch.float32),
    }

    class _FakeGraph:
        def __init__(self, metas: dict[int, ClassMeta]) -> None:
            self.classes = {
                cid: type("_C", (), {"meta": meta})() for cid, meta in metas.items()
            }

        def find(self, cid: int) -> int:
            return cid

    cost_fn = _make_enode_cost_fn(RooflineCostModel())
    fg = _FakeGraph(classes)
    assert cost_fn(ENode("conv3d", (0, 1), (1, 1, 1, 1, 1, 1, 1, 1, 1, 1)), fg) > 0.0
    assert cost_fn(ENode("conv3d", (4, 4), (1, 1, 1, 1, 1, 1, 1, 1, 1, 1)), fg) > 0.0
    assert cost_fn(ENode("conv_transpose2d", (2, 3), (1, 1, 0, 0, 0, 0, 1, 1, 1)), fg) > 0.0
    assert cost_fn(ENode("conv_transpose2d", (4, 4), (1, 1, 0, 0, 0, 0, 1, 1, 1)), fg) > 0.0

    # block_templates _build_recipe valid and invalid spellings
    vg = fx.Graph()
    vx = vg.placeholder("x")
    vw = vg.placeholder("w")
    vc3 = vg.call_function(F.conv3d, (vx, vw))
    vtc = vg.call_function(F.conv_transpose2d, (vx, vw))
    vg.output((vc3, vtc))
    v_pre = {vx, vw}
    assert _build_recipe(fx.GraphModule(nn.Module(), vg), v_pre, {}, v_pre, ()) is None

    for target in (F.conv3d, F.conv_transpose2d):
        bg = fx.Graph()
        bx = bg.placeholder("x")
        bg.output(bg.call_function(target, (bx,)))
        assert _build_recipe(fx.GraphModule(nn.Module(), bg), set(), {}, set(), ()) is None
