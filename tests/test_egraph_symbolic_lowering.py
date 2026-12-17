# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Behavioral tests for GH #333 slice 2: symbolic lowering & FX materialisation."""

from __future__ import annotations

import pytest
import torch
import torch.fx as fx
import torch.nn as nn
from torch.export import Dim

from markat.config import AlgebraicConfig, HardwareProfile
from markat.egraph._rs_bridge import make_egraph
from markat.egraph.core import ClassMeta, ENode
from markat.egraph.pass_runner import (
    _can_materialize_layout,
    _dim_add,
    _emit_symbolic_reshape_dims,
    _lower_cat,
    _lower_einsum,
    _normalize_select_dim_index,
    _split_component_bounds,
    run_egraph_simplification,
)
from markat.egraph.slots import Layout, SymDim, symbolic_shape


def _leaf(eg, name: str, shape) -> int:
    return eg.add(
        ENode("leaf", (), (name,)),
        ClassMeta(shape=shape, dtype=torch.float32, is_const=False),
    )


def test_symbolic_layout_materialization_guard_and_dim_emitter() -> None:
    """Isolable symbolic axes materialize in FX; entangled axes decline."""
    head_split = Layout.identity(("B", "S", 768))
    assert head_split is not None
    head_split = head_split.unflatten(2, (12, 64))
    assert head_split is not None
    assert _can_materialize_layout(head_split) is True

    scaled = Layout.identity(("2*B", "S", 768))
    assert scaled is not None
    scaled_split = scaled.unflatten(0, ("B", 2))
    assert scaled_split is not None
    assert _can_materialize_layout(scaled_split) is True

    entangled = Layout.identity(("B*S", 768))
    assert entangled is not None
    entangled_split = entangled.unflatten(0, ("B", "S"))
    assert entangled_split is not None
    assert _can_materialize_layout(entangled_split) is False

    graph = fx.Graph()
    x = graph.placeholder("x")
    graph.output(x)
    gm = fx.GraphModule(torch.nn.Module(), graph)
    size_cache: dict[int, fx.Node] = {}
    dims_a, cursor = _emit_symbolic_reshape_dims(
        gm, x, scaled_split, scaled_split.shape, size_cache, x
    )
    assert len(dims_a) == 4
    assert 0 in size_cache
    dims_b, _cursor = _emit_symbolic_reshape_dims(
        gm,
        x,
        scaled_split,
        (SymDim(3, (("B", 2),)), 2, SymDim(1, (("S", 1),)), 768),
        size_cache,
        cursor,
    )
    assert len(dims_b) == 4
    assert 1 in size_cache


class _DynamicSymbolicMaterialize(nn.Module):
    """Dynamic-shape split + transpose + flatten chain that materializes a symbolic layout."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.unflatten(2, (3, 4, 64)).transpose(1, 2).flatten(3, 4)


def test_dynamic_symbolic_layout_materializes_and_matches_eager(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("MARKAT_REQUIRE_RS", raising=False)
    monkeypatch.setenv("MARKAT_EGRAPH", "rust")
    module = _DynamicSymbolicMaterialize().eval()
    gm = torch.fx.symbolic_trace(module)
    sample = torch.randn(2, 5, 768)
    events = run_egraph_simplification(
        gm,
        config=AlgebraicConfig(enabled=True),
        hardware=HardwareProfile(),
        example_inputs=(sample,),
        dynamic_shapes={
            "x": {0: Dim("B", min=1, max=8), 1: Dim("S", min=1, max=16)}
        },
    )
    assert events
    for shape in [(2, 5, 768), (1, 1, 768), (4, 9, 768)]:
        probe = torch.randn(shape)
        with torch.no_grad():
            ref = module(probe)
            out = gm(probe)
        assert out.shape == ref.shape, shape
        assert torch.allclose(out, ref, atol=1e-6), shape


def test_symbolic_einsum_cat_select_split_lowering_and_declines() -> None:
    eg = make_egraph()
    a = _leaf(eg, "a", ("B", "S", 64))
    b = _leaf(eg, "b", ("B", 64, 32))
    out_eid = _lower_einsum(eg, "bsk,bkd->bsd", a, b, ("B", "S", 32))
    assert out_eid is not None
    assert symbolic_shape(eg.classes[eg.find(out_eid)].meta.shape) == symbolic_shape(
        ("B", "S", 32)
    )
    c_bad = _leaf(eg, "c_bad", ("C", 64, 32))
    assert _lower_einsum(eg, "bsk,bkd->bsd", a, c_bad, ("B", "S", 32)) is None
    assert _lower_einsum(eg, "bsk,bkd->bsd", a, b, ("B+1", "S", 32)) is None

    x0 = _leaf(eg, "x0", ("B", "S", 32))
    x1 = _leaf(eg, "x1", ("B", "S", 64))
    cat_ok = _lower_cat(eg, [x0, x1], -1, ("B", "S", 96))
    assert cat_ok is not None
    assert symbolic_shape(eg.classes[eg.find(cat_ok)].meta.shape) == symbolic_shape(
        ("B", "S", 96)
    )
    s0 = _leaf(eg, "s0", ("B", 16))
    s1 = _leaf(eg, "s1", ("2*B", 16))
    cat_sym_axis = _lower_cat(eg, [s0, s1], 0, ("3*B", 16))
    assert cat_sym_axis is not None
    assert symbolic_shape(eg.classes[eg.find(cat_sym_axis)].meta.shape) == symbolic_shape(
        ("3*B", 16)
    )
    s_other = _leaf(eg, "s_other", ("S", 16))
    assert _lower_cat(eg, [s0, s_other], 0, None) is None
    assert _dim_add(SymDim(1, (("B", 1),)), 4) is None

    assert _normalize_select_dim_index(("B", 3, 64), 1, -1) == (1, 2)
    assert _normalize_select_dim_index(("B", 3, 64), 0, 0) is None

    g = fx.Graph()
    inp = g.placeholder("inp")
    split_last = g.call_function(torch.split, (inp, 64, -1))
    split_batch = g.call_function(torch.split, (inp, 1, 0))
    sym_shape = symbolic_shape(("B", "S", 128))
    assert sym_shape is not None
    assert _split_component_bounds(sym_shape, split_last, 1) == (2, 64, 128)
    assert _split_component_bounds(sym_shape, split_batch, 0) is None
    assert _lower_cat(eg, [x0, x1], -1, ("B", "S", 999)) is None

    import operator

    from markat.egraph.slots import static_slice_bounds
    from markat.frontend.metadata import _reshape_target_dims, _resolve_dim_expr

    assert static_slice_bounds(None, slice(0, 2)) is None
    assert static_slice_bounds(sym_shape, (slice(None), slice(None), slice(0, 64))) is None
    assert static_slice_bounds((4, 8), (slice(None), slice(0, 4))) == (1, 0, 4)

    g_meta = fx.Graph()
    xm = g_meta.placeholder("xm")
    bad_mul = g_meta.call_function(operator.mul, (xm, 2))
    assert _resolve_dim_expr(bad_mul) is None
    v_ints = g_meta.call_method("view", (xm, 2, 16))
    v_empty = g_meta.call_method("view", (xm,))
    v_bad_arg = g_meta.call_method("view", (xm, bad_mul))
    assert _reshape_target_dims(v_ints) == (2, 16)
    assert _reshape_target_dims(v_empty) is None
    assert _reshape_target_dims(v_bad_arg) is None

    # Symbolic slice & select lifting through run_egraph_simplification
    class _SymSliceSelect(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            s = x[:, :4, :]
            return torch.select(s, 1, 0)

    gm_ss = fx.symbolic_trace(_SymSliceSelect().eval())
    for n in gm_ss.graph.nodes:
        if n.op == "placeholder":
            n.meta["markat_shape"] = ("B", 8, 16)
        elif n.op == "call_function" and "getitem" in str(n.target):
            n.meta["markat_shape"] = ("B", 4, 16)
        elif n.op == "call_function" and n.target is torch.select:
            n.meta["markat_shape"] = ("B", 16)
    events_ss = run_egraph_simplification(
        gm_ss,
        config=AlgebraicConfig(enabled=True),
        hardware=HardwareProfile(),
        example_inputs=None,
    )
    assert isinstance(events_ss, list)
