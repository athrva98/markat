# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Tests for 5-axis deterministic CostVec and Rust/Python parity (MKT-1807)."""

from __future__ import annotations

import math

import pytest
import torch

from markat.backends.profiles import TargetBackendProfile
from markat.cost_model import RooflineCostModel
from markat.egraph._rs_bridge import make_egraph, rust_extension_available
from markat.egraph.core import ClassMeta, ENode
from markat.egraph.pass_runner import (
    CostVec,
    _make_enode_cost_fn,
    _make_enode_cost_vec_fn,
)
from markat.egraph.slots import Block, Layout, SymDim


def test_cost_vec_dominance_combine_and_scalar() -> None:
    a = CostVec(100.0, 200.0, 1.0, 0.0, 64.0)
    b = CostVec(100.0, 250.0, 1.0, 0.0, 64.0)
    c = CostVec(80.0, 300.0, 2.0, 1.0, 128.0)

    assert a.dominates(b)
    assert not b.dominates(a)
    assert not a.dominates(a)
    # Incomparable Pareto trade-off
    assert not a.dominates(c)
    assert not c.dominates(a)

    nan_vec = CostVec(float("nan"), 0.0, 0.0, 0.0, 0.0)
    assert not nan_vec.dominates(a)
    assert not a.dominates(nan_vec)

    combined = a.combine_dag(c)
    assert combined == CostVec(180.0, 500.0, 3.0, 1.0, 128.0)
    assert a.to_scalar(1e-9, 1e-5) == pytest.approx((100.0 + 200.0) * 1e-9 + 1e-5)


def test_cost_vec_pricing_all_op_families() -> None:
    eg = make_egraph()
    x = eg.add(ENode("leaf", (), ("x",)), ClassMeta(shape=(4, 16), dtype="torch.float32"))
    w = eg.add(ENode("leaf", (), ("w",)), ClassMeta(shape=(16, 32), dtype="torch.float32"))
    c1 = eg.add(ENode("scalar", (), (2.0,)), ClassMeta(shape=(), dtype="torch.float32", is_const=True))
    c2 = eg.add(ENode("scalar", (), (3.0,)), ClassMeta(shape=(), dtype="torch.float32", is_const=True))

    mm = ENode("matmul", (x, w), ())
    relu = ENode("relu", (x,), ())
    view = ENode("reshape", (x,), ((4, 4, 4),))
    copy_node = ENode("contiguous", (x,), ())
    const_add = ENode("add", (c1, c2), ())
    leaf = ENode("leaf", (), ("x",))
    layout = ENode("layout", (x,), Layout.identity((4, 16)).to_attrs())
    layout_perm = ENode("layout", (x,), Layout.identity((4, 16)).permute((1, 0)).to_attrs())

    cm = RooflineCostModel()
    scalar_fn = _make_enode_cost_fn(cm)
    vec_fn = _make_enode_cost_vec_fn(cm)

    assert vec_fn(leaf, eg) == CostVec(0.0, 0.0, 0.0, 0.0, 0.0)
    assert vec_fn(const_add, eg) == CostVec(0.0, 0.0, 0.0, 0.0, 0.0)

    v_mm = vec_fn(mm, eg)
    assert v_mm.flops > 0.0
    assert v_mm.mem_bytes > 0.0
    assert v_mm.op_launches == 1.0
    assert v_mm.layout_copies == 0.0
    assert v_mm.peak_live_bytes == pytest.approx(4 * 16 * 4.0)
    assert v_mm.to_scalar(1e-9, 1e-5) == pytest.approx(scalar_fn(mm, eg))

    v_relu = vec_fn(relu, eg)
    assert v_relu.op_launches == 1.0
    assert v_relu.to_scalar(1e-9, 1e-5) == pytest.approx(scalar_fn(relu, eg))

    v_view = vec_fn(view, eg)
    assert v_view.flops == 0.0
    assert v_view.op_launches == 0.0
    assert v_view.layout_copies == 0.0
    assert v_view.peak_live_bytes == 0.0

    v_copy = vec_fn(copy_node, eg)
    assert v_copy.op_launches == 1.0
    assert v_copy.layout_copies == 1.0
    assert v_copy.peak_live_bytes == pytest.approx(4 * 16 * 4.0)

    v_layout = vec_fn(layout, eg)
    assert v_layout.op_launches == 0.0
    assert v_layout.layout_copies == 0.0
    assert scalar_fn(layout, eg) == pytest.approx(0.0)

    v_layout_perm = vec_fn(layout_perm, eg)
    assert v_layout_perm.op_launches == 1.0
    assert v_layout_perm.layout_copies == 1.0
    assert v_layout_perm.peak_live_bytes == pytest.approx(4 * 16 * 4.0)

    # Also test custom RooflineCostModel subclass (no _markat_cost_params)
    class CustomCost(RooflineCostModel):
        def matmul_flops(self, a_shape, b_shape):
            return super().matmul_flops(a_shape, b_shape)

    custom_scalar_fn = _make_enode_cost_fn(CustomCost())
    assert custom_scalar_fn(mm, eg) == pytest.approx(scalar_fn(mm, eg))

    # Fusion-active TargetBackendProfile populates fusion params on _markat_cost_params
    profile = TargetBackendProfile(
        name="test_fusion",
        ep_name="test",
        qdq_dialect="qdq",
        epilogue_producers=frozenset({"relu"}),
        epilogue_consumers=frozenset({"matmul"}),
        epilogue_rebate_copies=2.0,
    )
    fused_fn = _make_enode_cost_fn(cm, target_profile=profile)
    assert "fusion" in fused_fn._markat_cost_params
    assert fused_fn(mm, eg) > 0.0


def test_rust_python_cost_vec_parity() -> None:
    if not rust_extension_available():
        return
    from markat import _egraph_rs

    eg = make_egraph()
    x = eg.add(ENode("leaf", (), ("x",)), ClassMeta(shape=(4, 16), dtype="torch.float32"))
    w = eg.add(ENode("leaf", (), ("w",)), ClassMeta(shape=(16, 32), dtype="torch.float32"))
    nodes = [
        ENode("leaf", (), ("x",)),
        ENode("matmul", (x, w), ()),
        ENode("relu", (x,), ()),
        ENode("reshape", (x,), ((4, 4, 4),)),
        ENode("contiguous", (x,), ()),
    ]
    cm = RooflineCostModel()
    vec_fn = _make_enode_cost_vec_fn(cm)
    py_vecs = [tuple(vec_fn(n, eg)) for n in nodes]

    classes, rs_nodes = eg._standard_cost_descriptors(nodes, {})
    rs_vecs = _egraph_rs.price_enodes_vec(
        classes, rs_nodes, [], 1e-9, 1e-5, 1e-7
    )
    assert len(rs_vecs) == len(py_vecs)
    for py_v, rs_v in zip(py_vecs, rs_vecs):
        assert py_v == pytest.approx(rs_v)
