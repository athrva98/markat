# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""MKT-1703: whole-block lifting of quantized_decomposed per-tensor QDQ ops."""

from __future__ import annotations

import math

import pytest
import torch
import torch.ao.quantization.fx._decomposed  # noqa: F401 - registers quantized_decomposed ops
import torch.fx as fx
import torch.nn as nn

from markat.config import AlgebraicConfig, HardwareProfile
from markat.cost_model import RooflineCostModel
from markat.egraph import _rs_bridge
from markat.egraph.core import ClassMeta, ENode
from markat.egraph.pass_runner import (
    _dequantize_per_tensor_spelling,
    _emitted_dtype,
    _is_algebraic_node,
    _is_load_bearing_clone,
    _make_enode_cost_fn,
    _quantize_per_tensor_spelling,
    run_egraph_simplification,
)
from markat.ir.ops_registry import lookup_op
from markat.passes.block_templates import run_hierarchical_egraph_simplification

HAVE_RS = _rs_bridge.rust_extension_available()
ENGINES = ["rust"] if HAVE_RS else []

_QD_QUANT = torch.ops.quantized_decomposed.quantize_per_tensor.default
_QD_DEQUANT = torch.ops.quantized_decomposed.dequantize_per_tensor.default


def _set_engine(monkeypatch: pytest.MonkeyPatch, engine: str) -> None:
    monkeypatch.delenv("MARKAT_REQUIRE_RS", raising=False)
    monkeypatch.setenv("MARKAT_EGRAPH", engine)


def _run_gm(
    monkeypatch: pytest.MonkeyPatch,
    engine: str,
    gm: fx.GraphModule,
    *sample: torch.Tensor,
    resynthesize: bool = True,
):
    _set_engine(monkeypatch, engine)
    with torch.no_grad():
        reference = gm(*sample)
    events = run_egraph_simplification(
        gm,
        config=AlgebraicConfig(enabled=True),
        hardware=HardwareProfile(),
        example_inputs=tuple(sample),
        resynthesize=resynthesize,
    )
    with torch.no_grad():
        output = gm(*sample)
    return events, reference, output


def _qdq_nodes(gm: fx.GraphModule) -> tuple[list[fx.Node], list[fx.Node]]:
    qs = [n for n in gm.graph.nodes if n.op == "call_function" and n.target is _QD_QUANT]
    dqs = [n for n in gm.graph.nodes if n.op == "call_function" and n.target is _QD_DEQUANT]
    return qs, dqs


class _DupQDQ(nn.Module):
    """Duplicate Q -> DQ calls share one e-class and splice as one pair."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q0 = _QD_QUANT(x, 0.125, 0, -128, 127, torch.int8)
        dq0 = _QD_DEQUANT(q0, 0.125, 0, -128, 127, torch.int8)
        q1 = _QD_QUANT(x, 0.125, 0, -128, 127, torch.int8)
        dq1 = _QD_DEQUANT(q1, 0.125, 0, -128, 127, torch.int8)
        return (dq0 + dq1) * 1.0


class _QDQWithLayoutAndOutDtype(nn.Module):
    """Layout involution before Q and explicit out_dtype on DQ."""

    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(8, 8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.proj(x).transpose(0, 1).transpose(0, 1)
        q = _QD_QUANT(h, scale=0.05, zero_point=128, quant_min=0, quant_max=255, dtype=torch.uint8)
        dq = _QD_DEQUANT(
            q,
            scale=0.05,
            zero_point=128,
            quant_min=0,
            quant_max=255,
            dtype=torch.uint8,
            out_dtype=torch.float16,
        )
        return dq.to(torch.float32)


@pytest.mark.parametrize("engine", ENGINES)
def test_duplicate_qdq_shares_one_emitted_pair(monkeypatch: pytest.MonkeyPatch, engine: str) -> None:
    torch.manual_seed(1703)
    x = torch.randn(2, 8)
    gm = fx.symbolic_trace(_DupQDQ().eval())
    qs_before, dqs_before = _qdq_nodes(gm)
    assert len(qs_before) == 2 and len(dqs_before) == 2

    events, reference, output = _run_gm(monkeypatch, engine, gm, x)
    assert any(e.rule_name != "egraph_qdq_lift_declined" for e in events)
    assert not any(e.rule_name == "egraph_qdq_lift_declined" for e in events)
    qs_after, dqs_after = _qdq_nodes(gm)
    assert len(qs_after) == 1 and len(dqs_after) == 1
    torch.testing.assert_close(output, reference)


@pytest.mark.parametrize("engine", ENGINES)
def test_qdq_layout_chain_and_out_dtype_roundtrip(
    monkeypatch: pytest.MonkeyPatch, engine: str
) -> None:
    torch.manual_seed(1703)
    x = torch.randn(4, 8)
    gm = fx.symbolic_trace(_QDQWithLayoutAndOutDtype().eval())
    events, reference, output = _run_gm(monkeypatch, engine, gm, x)
    assert events
    assert not any(e.rule_name == "egraph_qdq_lift_declined" for e in events)
    qs_after, dqs_after = _qdq_nodes(gm)
    assert len(qs_after) == 1 and len(dqs_after) == 1
    assert dqs_after[0].kwargs.get("out_dtype") is torch.float16
    torch.testing.assert_close(output, reference)


def test_qdq_spelling_and_gate_validation_branches() -> None:
    g = fx.Graph()
    x = g.placeholder("x")

    good_q = g.call_function(_QD_QUANT, (x, 0.1, 0, -128, 127, torch.int8))
    good_dq = g.call_function(
        _QD_DEQUANT, (good_q, 0.1, 0, -128, 127, torch.int8), {"out_dtype": torch.float16}
    )
    bad_non_node = g.call_function(_QD_QUANT, (1.0, 0.1, 0, -128, 127, torch.int8))
    bad_too_many = g.call_function(_QD_QUANT, (x, 0.1, 0, -128, 127, torch.int8, None))
    bad_extra_kw = g.call_function(_QD_QUANT, (x, 0.1, 0, -128, 127, torch.int8), {"foo": 1})
    bad_overlap = g.call_function(_QD_QUANT, (x, 0.1), {"scale": 0.1})
    bad_scale_zero = g.call_function(_QD_QUANT, (x, 0.0, 0, -128, 127, torch.int8))
    bad_scale_nan = g.call_function(_QD_QUANT, (x, math.nan, 0, -128, 127, torch.int8))
    bad_zp_bool = g.call_function(_QD_QUANT, (x, 0.1, False, -128, 127, torch.int8))
    bad_dtype = g.call_function(_QD_QUANT, (x, 0.1, 0, -128, 127, torch.float32))
    bad_bounds = g.call_function(_QD_QUANT, (x, 0.1, 200, -128, 127, torch.int8))
    bad_out_dtype = g.call_function(
        _QD_DEQUANT, (good_q, 0.1, 0, -128, 127, torch.int8), {"out_dtype": torch.int8}
    )
    g.output((good_dq, bad_non_node))

    assert _quantize_per_tensor_spelling(good_q) is not None
    assert _dequantize_per_tensor_spelling(good_dq) is not None
    assert _is_algebraic_node(good_q, {}) is True
    assert _is_algebraic_node(good_dq, {}) is True
    assert lookup_op(good_q).name == "quantize_per_tensor"
    assert lookup_op(good_dq).name == "dequantize_per_tensor"

    for bad_q in (
        bad_non_node,
        bad_too_many,
        bad_extra_kw,
        bad_overlap,
        bad_scale_zero,
        bad_scale_nan,
        bad_zp_bool,
        bad_dtype,
        bad_bounds,
    ):
        assert _quantize_per_tensor_spelling(bad_q) is None
        assert _is_algebraic_node(bad_q, {}) is False

    assert _dequantize_per_tensor_spelling(bad_out_dtype) is None
    assert _is_algebraic_node(bad_out_dtype, {}) is False

    # clone feeding a QDQ op stays load-bearing.
    g_clone = fx.Graph()
    xc = g_clone.placeholder("x")
    cl = g_clone.call_function(torch.clone, (xc,))
    qc = g_clone.call_function(_QD_QUANT, (cl, 0.1, 0, -128, 127, torch.int8))
    g_clone.output(qc)
    assert _is_load_bearing_clone(cl, {}) is True


def test_qdq_cost_and_dtype_probes() -> None:
    classes = {
        0: ClassMeta(shape=(2, 4), dtype=torch.float32, is_const=False),
        1: ClassMeta(shape=(2, 4), dtype=torch.int8, is_const=False),
    }
    q_node = ENode("quantize_per_tensor", (0,), (0.1, 0, -128, 127, "torch.int8"))
    dq_node = ENode("dequantize_per_tensor", (1,), (0.1, 0, -128, 127, "torch.int8", ""))
    dq_fp16 = ENode(
        "dequantize_per_tensor", (1,), (0.1, 0, -128, 127, "torch.int8", "torch.float16")
    )
    bad_q = ENode("quantize_per_tensor", (0,), (0.1, 0, -128, 127, "bad_dtype"))
    bad_dq = ENode("dequantize_per_tensor", (1,), (0.1, 0, -128, 127, "bad_dtype", ""))

    assert _emitted_dtype(q_node, [torch.float32], [(2, 4)]) is torch.int8
    assert _emitted_dtype(dq_node, [torch.int8], [(2, 4)]) is torch.float32
    assert _emitted_dtype(dq_fp16, [torch.int8], [(2, 4)]) is torch.float16
    assert _emitted_dtype(bad_q, [torch.float32], [(2, 4)]) is None
    assert _emitted_dtype(bad_dq, [torch.int8], [(2, 4)]) is None

    eg = _rs_bridge.EGraphEngine()
    c_f32 = eg.add(ENode("leaf", (), ("x",)), ClassMeta(shape=(2, 4), dtype=torch.float32))
    c_i8 = eg.add(ENode("leaf", (), ("q",)), ClassMeta(shape=(2, 4), dtype=torch.int8))
    q_en = ENode("quantize_per_tensor", (c_f32,), (0.1, 0, -128, 127, "torch.int8"))
    dq_en = ENode("dequantize_per_tensor", (c_i8,), (0.1, 0, -128, 127, "torch.int8", ""))
    eg.add(q_en, ClassMeta(shape=(2, 4), dtype=torch.int8))
    eg.add(dq_en, ClassMeta(shape=(2, 4), dtype=torch.float32))
    cost_fn = _make_enode_cost_fn(RooflineCostModel())
    assert cost_fn(q_en, eg) > 0.0 and cost_fn(dq_en, eg) > 0.0


@pytest.mark.parametrize("engine", ENGINES)
def test_qdq_decline_diagnostics_and_fail_closed(
    monkeypatch: pytest.MonkeyPatch, engine: str
) -> None:
    _set_engine(monkeypatch, engine)

    # 1. Invalid scale=0.0 at gate -> opaque leaf + egraph_qdq_lift_declined (no algebraic nodes).
    g_bad_scale = fx.Graph()
    x0 = g_bad_scale.placeholder("x")
    x0.meta["markat_shape"] = (2, 4)
    x0.meta["markat_dtype"] = torch.float32
    q_bad = g_bad_scale.call_function(_QD_QUANT, (x0, 0.0, 0, -128, 127, torch.int8))
    q_bad.meta["markat_shape"] = (2, 4)
    q_bad.meta["markat_dtype"] = torch.int8
    g_bad_scale.output(q_bad)
    gm_bad_scale = fx.GraphModule(nn.Module(), g_bad_scale)
    events0 = run_egraph_simplification(
        gm_bad_scale,
        config=AlgebraicConfig(enabled=True),
        hardware=HardwareProfile(),
        example_inputs=None,
    )
    assert [e.rule_name for e in events0] == ["egraph_qdq_lift_declined"]

    # 2. Valid spelling, but input dtype mismatch (int8 into quantize_per_tensor,
    #    float32 into dequantize_per_tensor) -> metadata guard declines fail-closed.
    g_bad_dt = fx.Graph()
    x_i8 = g_bad_dt.placeholder("x_i8")
    x_f32 = g_bad_dt.placeholder("x_f32")
    q_i8 = g_bad_dt.call_function(_QD_QUANT, (x_i8, 0.1, 0, -128, 127, torch.int8))
    dq_f32 = g_bad_dt.call_function(_QD_DEQUANT, (x_f32, 0.1, 0, -128, 127, torch.int8))
    g_bad_dt.output((q_i8, dq_f32))
    gm_bad_dt = fx.GraphModule(nn.Module(), g_bad_dt)
    events1 = run_egraph_simplification(
        gm_bad_dt,
        config=AlgebraicConfig(enabled=True),
        hardware=HardwareProfile(),
        example_inputs=(torch.zeros((2, 4), dtype=torch.int8), torch.randn(2, 4)),
    )
    assert [e.rule_name for e in events1] == [
        "egraph_qdq_lift_declined",
        "egraph_qdq_lift_declined",
    ]

    # 3. Valid QDQ feeding an algebraic sink that itself fails -> sink_nodes empty branch.
    g_sink = fx.Graph()
    xs = g_sink.placeholder("x")
    qs = g_sink.call_function(_QD_QUANT, (xs, 0.1, 0, -128, 127, torch.int8))
    g_sink.output(qs)
    gm_sink = fx.GraphModule(nn.Module(), g_sink)
    events2 = run_egraph_simplification(
        gm_sink,
        config=AlgebraicConfig(enabled=True),
        hardware=HardwareProfile(),
        example_inputs=(torch.randn(2, 4),),
    )
    assert events2 == []


@pytest.mark.parametrize("engine", ENGINES)
def test_qdq_block_template_probe(monkeypatch: pytest.MonkeyPatch, engine: str) -> None:
    _set_engine(monkeypatch, engine)
    torch.manual_seed(1703)

    class _QDQCell(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(8, 8)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.lin(x).transpose(0, 1).transpose(0, 1)
            q = _QD_QUANT(h, 0.1, 0, -128, 127, torch.int8)
            return _QD_DEQUANT(q, 0.1, 0, -128, 127, torch.int8)

    class _RepeatedQDQBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = nn.ModuleList([_QDQCell() for _ in range(2)])

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            for blk in self.blocks:
                x = blk(x)
            return x

    x = torch.randn(2, 8)
    gm = fx.symbolic_trace(_RepeatedQDQBlock().eval())
    with torch.no_grad():
        ref = gm(x)
    events = run_hierarchical_egraph_simplification(
        gm,
        config=AlgebraicConfig(enabled=True),
        hardware=HardwareProfile(),
        example_inputs=(x,),
    )
    assert events
    with torch.no_grad():
        torch.testing.assert_close(gm(x), ref)
