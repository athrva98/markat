# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Tests for Tier-2 horizontal sibling Linear & Conv1d/Conv2d fusion rules (MKT-1803)."""

from __future__ import annotations

from typing import Any

import pytest
import torch
import torch.nn.functional as F

from markat.egraph import (
    ClassMeta,
    ENode,
    WeightRecipeEvaluator,
)
from markat.egraph import _rs_bridge
from markat.egraph._rs_bridge import make_egraph
from markat.egraph.scheduler import RuleTier, classify_rule_tier

HAVE_RS = _rs_bridge.rust_extension_available()


def _meta(
    shape: tuple[int, ...],
    dtype: Any = torch.float32,
    is_const: bool = False,
) -> ClassMeta:
    return ClassMeta(shape=shape, dtype=dtype, is_const=is_const)


def _find_op(eg: Any, cid: int, op: str) -> list[ENode]:
    root = eg.find(cid)
    return [node for node in eg.classes[root].nodes if node.op == op]


# -- Tier-2 classification & bridge API --------------------------------------


def test_horizontal_fusion_rules_are_tier2_in_rust_and_python() -> None:
    names = _rs_bridge.horizontal_fusion_rule_names()
    assert names == [
        "horizontal_linear_fuse",
        "horizontal_linear_bias_fuse",
        "horizontal_conv1d_fuse",
        "horizontal_conv1d_bias_fuse",
        "horizontal_conv2d_fuse",
        "horizontal_conv2d_bias_fuse",
    ]
    std = set(_rs_bridge.standard_rule_names())
    t2 = set(_rs_bridge.tier2_rule_names())
    for name in names:
        assert name in std
        assert name in t2
        assert _rs_bridge.classify_rule_tier(name) == "tier2"
        assert classify_rule_tier(name) is RuleTier.TIER2


def test_bridge_horizontal_helpers_fallback_and_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    eg = make_egraph()
    with pytest.raises(TypeError, match="strings"):
        eg.set_protected_patterns(["ok", 123])  # type: ignore[list-item]

    monkeypatch.setattr(_rs_bridge, "_rs", None)
    with pytest.raises(RuntimeError, match="markat._egraph_rs is not installed"):
        _rs_bridge.horizontal_fusion_rule_names()


# -- Linear horizontal fusion & numerical equivalence -------------------------


@pytest.mark.parametrize("with_bias", [False, True])
def test_horizontal_linear_fusion_coexistence_and_equivalence(with_bias: bool) -> None:
    torch.manual_seed(0)
    eg = make_egraph()
    x_t = torch.randn(3, 8)
    w1_t = torch.randn(4, 8)
    w2_t = torch.randn(6, 8)
    w3_t = torch.randn(5, 8)
    base_weights: dict[str, torch.Tensor] = {
        "w1": w1_t,
        "w2": w2_t,
        "w3": w3_t,
    }

    x = eg.add(ENode("var", (), ("x",)), _meta((3, 8)))
    w1 = eg.add(ENode("w_ref", (), ("w1",)), _meta((4, 8), is_const=True))
    w2 = eg.add(ENode("w_ref", (), ("w2",)), _meta((6, 8), is_const=True))
    w3 = eg.add(ENode("w_ref", (), ("w3",)), _meta((5, 8), is_const=True))

    if with_bias:
        b1_t, b2_t, b3_t = torch.randn(4), torch.randn(6), torch.randn(5)
        base_weights.update({"b1": b1_t, "b2": b2_t, "b3": b3_t})
        b1 = eg.add(ENode("w_ref", (), ("b1",)), _meta((4,), is_const=True))
        b2 = eg.add(ENode("w_ref", (), ("b2",)), _meta((6,), is_const=True))
        b3 = eg.add(ENode("w_ref", (), ("b3",)), _meta((5,), is_const=True))
        c1 = eg.add(ENode("linear", (x, w1, b1), ()), _meta((3, 4)))
        c2 = eg.add(ENode("linear", (x, w2, b2), ()), _meta((3, 6)))
        c3 = eg.add(ENode("linear", (x, w3, b3), ()), _meta((3, 5)))
        expected_rule = "horizontal_linear_bias_fuse"
    else:
        b1_t = b2_t = b3_t = None
        c1 = eg.add(ENode("linear", (x, w1), ()), _meta((3, 4)))
        c2 = eg.add(ENode("linear", (x, w2), ()), _meta((3, 6)))
        c3 = eg.add(ENode("linear", (x, w3), ()), _meta((3, 5)))
        expected_rule = "horizontal_linear_fuse"

    triggered = eg.saturate_stratified(_rs_bridge.horizontal_fusion_rule_names())
    assert expected_rule in triggered

    evaluator = WeightRecipeEvaluator(base_weights)
    fused_cids = set()
    for cid, w_ref, b_ref in ((c1, w1_t, b1_t), (c2, w2_t, b2_t), (c3, w3_t, b3_t)):
        assert _find_op(eg, cid, "linear"), "original unfused linear must coexist"
        slices = _find_op(eg, cid, "slice")
        assert len(slices) == 1
        s_node = slices[0]
        axis, start, end, guard = s_node.args[0], s_node.attrs[1], s_node.attrs[2], s_node.attrs[3]
        assert s_node.attrs[0] == 1
        assert guard == 1
        fused_root = eg.find(axis)
        fused_cids.add(fused_root)

        fused_nodes = _find_op(eg, fused_root, "linear")
        assert len(fused_nodes) == 1
        fused_lin = fused_nodes[0]
        w_fused = evaluator.evaluate_egraph(eg, fused_lin.args[1])
        b_fused = evaluator.evaluate_egraph(eg, fused_lin.args[2]) if with_bias else None

        y_fused = torch.narrow(F.linear(x_t, w_fused, b_fused), 1, start, end - start)
        y_orig = F.linear(x_t, w_ref, b_ref)
        assert torch.allclose(y_fused, y_orig, atol=1e-5, rtol=1e-5)

    assert len(fused_cids) == 1, "all siblings must share the single fused linear class"


# -- Conv1d & Conv2d horizontal fusion ---------------------------------------


@pytest.mark.parametrize("with_bias", [False, True])
def test_horizontal_conv1d_fusion_and_equivalence(with_bias: bool) -> None:
    torch.manual_seed(1)
    eg = make_egraph()
    x_t = torch.randn(2, 3, 12)
    w1_t = torch.randn(4, 3, 3)
    w2_t = torch.randn(6, 3, 3)
    base_weights: dict[str, torch.Tensor] = {"w1": w1_t, "w2": w2_t}

    x = eg.add(ENode("var", (), ("x",)), _meta((2, 3, 12)))
    w1 = eg.add(ENode("w_ref", (), ("w1",)), _meta((4, 3, 3), is_const=True))
    w2 = eg.add(ENode("w_ref", (), ("w2",)), _meta((6, 3, 3), is_const=True))
    attrs = (1, 1, 1, 1)  # stride, padding, dilation, groups

    if with_bias:
        b1_t, b2_t = torch.randn(4), torch.randn(6)
        base_weights.update({"b1": b1_t, "b2": b2_t})
        b1 = eg.add(ENode("w_ref", (), ("b1",)), _meta((4,), is_const=True))
        b2 = eg.add(ENode("w_ref", (), ("b2",)), _meta((6,), is_const=True))
        c1 = eg.add(ENode("conv1d", (x, w1, b1), attrs), _meta((2, 4, 12)))
        c2 = eg.add(ENode("conv1d", (x, w2, b2), attrs), _meta((2, 6, 12)))
    else:
        b1_t = b2_t = None
        c1 = eg.add(ENode("conv1d", (x, w1), attrs), _meta((2, 4, 12)))
        c2 = eg.add(ENode("conv1d", (x, w2), attrs), _meta((2, 6, 12)))

    triggered = eg.saturate(_rs_bridge.horizontal_fusion_rule_names())
    expected_rule = "horizontal_conv1d_bias_fuse" if with_bias else "horizontal_conv1d_fuse"
    assert expected_rule in triggered

    evaluator = WeightRecipeEvaluator(base_weights)
    for cid, w_ref, b_ref in ((c1, w1_t, b1_t), (c2, w2_t, b2_t)):
        assert _find_op(eg, cid, "conv1d")
        slices = _find_op(eg, cid, "slice")
        assert len(slices) == 1
        s_node = slices[0]
        fused_conv = _find_op(eg, s_node.args[0], "conv1d")[0]
        w_fused = evaluator.evaluate_egraph(eg, fused_conv.args[1])
        b_fused = evaluator.evaluate_egraph(eg, fused_conv.args[2]) if with_bias else None

        y_fused = torch.narrow(
            F.conv1d(x_t, w_fused, b_fused, stride=1, padding=1, dilation=1, groups=1),
            1,
            s_node.attrs[1],
            s_node.attrs[2] - s_node.attrs[1],
        )
        y_orig = F.conv1d(x_t, w_ref, b_ref, stride=1, padding=1, dilation=1, groups=1)
        assert torch.allclose(y_fused, y_orig, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("with_bias", [False, True])
def test_horizontal_conv2d_fusion_and_equivalence(with_bias: bool) -> None:
    torch.manual_seed(2)
    eg = make_egraph()
    x_t = torch.randn(2, 3, 8, 8)
    w1_t = torch.randn(4, 3, 3, 3)
    w2_t = torch.randn(8, 3, 3, 3)
    base_weights: dict[str, torch.Tensor] = {"w1": w1_t, "w2": w2_t}

    x = eg.add(ENode("var", (), ("x",)), _meta((2, 3, 8, 8)))
    w1 = eg.add(ENode("w_ref", (), ("w1",)), _meta((4, 3, 3, 3), is_const=True))
    w2 = eg.add(ENode("w_ref", (), ("w2",)), _meta((8, 3, 3, 3), is_const=True))
    attrs = (1, 1, 1, 1, 1, 1, 1)

    if with_bias:
        b1_t, b2_t = torch.randn(4), torch.randn(8)
        base_weights.update({"b1": b1_t, "b2": b2_t})
        b1 = eg.add(ENode("w_ref", (), ("b1",)), _meta((4,), is_const=True))
        b2 = eg.add(ENode("w_ref", (), ("b2",)), _meta((8,), is_const=True))
        c1 = eg.add(ENode("conv2d", (x, w1, b1), attrs), _meta((2, 4, 8, 8)))
        c2 = eg.add(ENode("conv2d", (x, w2, b2), attrs), _meta((2, 8, 8, 8)))
    else:
        b1_t = b2_t = None
        c1 = eg.add(ENode("conv2d", (x, w1), attrs), _meta((2, 4, 8, 8)))
        c2 = eg.add(ENode("conv2d", (x, w2), attrs), _meta((2, 8, 8, 8)))

    triggered = eg.saturate(_rs_bridge.horizontal_fusion_rule_names())
    expected_rule = "horizontal_conv2d_bias_fuse" if with_bias else "horizontal_conv2d_fuse"
    assert expected_rule in triggered

    evaluator = WeightRecipeEvaluator(base_weights)
    for cid, w_ref, b_ref in ((c1, w1_t, b1_t), (c2, w2_t, b2_t)):
        assert _find_op(eg, cid, "conv2d")
        slices = _find_op(eg, cid, "slice")
        assert len(slices) == 1
        s_node = slices[0]
        fused_conv = _find_op(eg, s_node.args[0], "conv2d")[0]
        w_fused = evaluator.evaluate_egraph(eg, fused_conv.args[1])
        b_fused = evaluator.evaluate_egraph(eg, fused_conv.args[2]) if with_bias else None

        y_fused = torch.narrow(
            F.conv2d(x_t, w_fused, b_fused, stride=1, padding=1, dilation=1, groups=1),
            1,
            s_node.attrs[1],
            s_node.attrs[2] - s_node.attrs[1],
        )
        y_orig = F.conv2d(x_t, w_ref, b_ref, stride=1, padding=1, dilation=1, groups=1)
        assert torch.allclose(y_fused, y_orig, atol=1e-5, rtol=1e-5)


# -- Mixed-bias zero-bloat & protected-module guards -------------------------


def test_mixed_bias_zero_bloat_guard() -> None:
    # 1 biased + 1 unbiased -> neither fuses (avoids zero-padding bloat)
    eg_pair = make_egraph()
    x = eg_pair.add(ENode("var", (), ("x",)), _meta((2, 8)))
    w1 = eg_pair.add(ENode("w_ref", (), ("w1",)), _meta((4, 8), is_const=True))
    b1 = eg_pair.add(ENode("w_ref", (), ("b1",)), _meta((4,), is_const=True))
    w2 = eg_pair.add(ENode("w_ref", (), ("w2",)), _meta((6, 8), is_const=True))
    c1 = eg_pair.add(ENode("linear", (x, w1, b1), ()), _meta((2, 4)))
    c2 = eg_pair.add(ENode("linear", (x, w2), ()), _meta((2, 6)))
    assert eg_pair.saturate(_rs_bridge.horizontal_fusion_rule_names()) == []
    assert not _find_op(eg_pair, c1, "slice")
    assert not _find_op(eg_pair, c2, "slice")

    # 2 biased + 2 unbiased -> each same-bias partition fuses separately
    eg_quad = make_egraph()
    xq = eg_quad.add(ENode("var", (), ("x",)), _meta((2, 8)))
    wb1 = eg_quad.add(ENode("w_ref", (), ("wb1",)), _meta((4, 8), is_const=True))
    bb1 = eg_quad.add(ENode("w_ref", (), ("bb1",)), _meta((4,), is_const=True))
    wb2 = eg_quad.add(ENode("w_ref", (), ("wb2",)), _meta((6, 8), is_const=True))
    bb2 = eg_quad.add(ENode("w_ref", (), ("bb2",)), _meta((6,), is_const=True))
    wu1 = eg_quad.add(ENode("w_ref", (), ("wu1",)), _meta((3, 8), is_const=True))
    wu2 = eg_quad.add(ENode("w_ref", (), ("wu2",)), _meta((5, 8), is_const=True))

    cb1 = eg_quad.add(ENode("linear", (xq, wb1, bb1), ()), _meta((2, 4)))
    cb2 = eg_quad.add(ENode("linear", (xq, wb2, bb2), ()), _meta((2, 6)))
    cu1 = eg_quad.add(ENode("linear", (xq, wu1), ()), _meta((2, 3)))
    cu2 = eg_quad.add(ENode("linear", (xq, wu2), ()), _meta((2, 5)))

    triggered = eg_quad.saturate(_rs_bridge.horizontal_fusion_rule_names())
    assert set(triggered) == {"horizontal_linear_fuse", "horizontal_linear_bias_fuse"}
    fused_b = eg_quad.find(_find_op(eg_quad, cb1, "slice")[0].args[0])
    fused_u = eg_quad.find(_find_op(eg_quad, cu1, "slice")[0].args[0])
    assert fused_b != fused_u
    assert len(_find_op(eg_quad, fused_b, "linear")[0].args) == 3
    assert len(_find_op(eg_quad, fused_u, "linear")[0].args) == 2
    assert eg_quad.find(_find_op(eg_quad, cb2, "slice")[0].args[0]) == fused_b
    assert eg_quad.find(_find_op(eg_quad, cu2, "slice")[0].args[0]) == fused_u


def test_protected_module_guard_excludes_locked_siblings() -> None:
    eg = make_egraph()
    eg.set_protected_patterns(["action_head"])
    x = eg.add(ENode("var", (), ("x",)), _meta((2, 8)))
    w1 = eg.add(ENode("w_ref", (), ("proj_a.weight",)), _meta((4, 8), is_const=True))
    w2 = eg.add(ENode("w_ref", (), ("proj_b.weight",)), _meta((6, 8), is_const=True))
    w_prot = eg.add(
        ENode("w_ref", (), ("model.ACTION_HEAD.weight",)),
        _meta((4, 8), is_const=True),
    )
    w_attr = eg.add(ENode("w_ref", (), ("proj_c.weight",)), _meta((4, 8), is_const=True))

    c1 = eg.add(ENode("linear", (x, w1), ()), _meta((2, 4)))
    c2 = eg.add(ENode("linear", (x, w2), ()), _meta((2, 6)))
    c_prot = eg.add(ENode("linear", (x, w_prot), ()), _meta((2, 4)))
    c_attr = eg.add(ENode("linear", (x, w_attr), ("protected",)), _meta((2, 4)))

    triggered = eg.saturate(_rs_bridge.horizontal_fusion_rule_names())
    assert triggered == ["horizontal_linear_fuse"]
    assert _find_op(eg, c1, "slice")
    assert _find_op(eg, c2, "slice")
    assert not _find_op(eg, c_prot, "slice")
    assert not _find_op(eg, c_attr, "slice")


# -- Boundary & invalid geometry/dtype/groups guards -------------------------


def test_horizontal_fusion_rejects_incompatible_geometry_groups_dtype_and_shared_weights() -> None:
    eg = make_egraph()
    x = eg.add(ENode("var", (), ("x",)), _meta((1, 4, 8, 8)))
    w_g2_a = eg.add(ENode("w_ref", (), ("wg2_a",)), _meta((4, 2, 3, 3), is_const=True))
    w_g2_b = eg.add(ENode("w_ref", (), ("wg2_b",)), _meta((4, 2, 3, 3), is_const=True))
    c_g2_a = eg.add(ENode("conv2d", (x, w_g2_a), (1, 1, 1, 1, 1, 1, 2)), _meta((1, 4, 8, 8)))
    c_g2_b = eg.add(ENode("conv2d", (x, w_g2_b), (1, 1, 1, 1, 1, 1, 2)), _meta((1, 4, 8, 8)))

    w_f16 = eg.add(
        ENode("w_ref", (), ("wf16",)),
        _meta((4, 4, 3, 3), dtype=torch.float16, is_const=True),
    )
    w_f32 = eg.add(
        ENode("w_ref", (), ("wf32",)),
        _meta((4, 4, 3, 3), dtype=torch.float32, is_const=True),
    )
    c_f16 = eg.add(ENode("conv2d", (x, w_f16), (1, 1, 1, 1, 1, 1, 1)), _meta((1, 4, 8, 8)))
    c_f32 = eg.add(ENode("conv2d", (x, w_f32), (1, 1, 1, 1, 1, 1, 1)), _meta((1, 4, 8, 8)))

    assert eg.saturate(_rs_bridge.horizontal_fusion_rule_names()) == []
    for cid in (c_g2_a, c_g2_b, c_f16, c_f32):
        assert not _find_op(eg, cid, "slice")

    # Shared weight across two biased linears with different biases -> not fused
    eg_shared = make_egraph()
    xl = eg_shared.add(ENode("var", (), ("x",)), _meta((2, 8)))
    ws = eg_shared.add(ENode("w_ref", (), ("ws",)), _meta((4, 8), is_const=True))
    bs1 = eg_shared.add(ENode("w_ref", (), ("bs1",)), _meta((4,), is_const=True))
    bs2 = eg_shared.add(ENode("w_ref", (), ("bs2",)), _meta((4,), is_const=True))
    cl1 = eg_shared.add(ENode("linear", (xl, ws, bs1), ()), _meta((2, 4)))
    cl2 = eg_shared.add(ENode("linear", (xl, ws, bs2), ()), _meta((2, 4)))
    assert eg_shared.saturate(_rs_bridge.horizontal_fusion_rule_names()) == []
    assert not _find_op(eg_shared, cl1, "slice")
    assert not _find_op(eg_shared, cl2, "slice")


def test_linear_cost_and_emitted_dtype_support() -> None:
    from markat.cost_model import RooflineCostModel
    from markat.egraph.pass_runner import _emitted_dtype, _make_enode_cost_fn

    eg = make_egraph()
    x = eg.add(ENode("var", (), ("x",)), _meta((2, 8)))
    w = eg.add(ENode("w_ref", (), ("w",)), _meta((4, 8), is_const=True))
    b = eg.add(ENode("w_ref", (), ("b",)), _meta((4,), is_const=True))
    lin = ENode("linear", (x, w, b), ())
    out_cid = eg.add(lin, _meta((2, 4)))

    cost_fn = _make_enode_cost_fn(RooflineCostModel())
    assert cost_fn(lin, eg) > 0.0
    # Unknown-shape fallback branch and invalid-weight-rank branch for linear
    x_unk = eg.add(ENode("var", (), ("x_unk",)), ClassMeta(shape=None, dtype=torch.float32))
    lin_unk = ENode("linear", (x_unk, w), ())
    eg.add(lin_unk, ClassMeta(shape=None, dtype=torch.float32))
    assert cost_fn(lin_unk, eg) >= 0.0
    lin_bad_w = ENode("linear", (x, b), ())
    assert cost_fn(lin_bad_w, eg) >= 0.0

    # _emitted_dtype for linear
    assert (
        _emitted_dtype(
            lin,
            [torch.float32, torch.float32, torch.float32],
            [(2, 8), (4, 8), (4,)],
        )
        == torch.float32
    )
    assert eg.find(out_cid) == out_cid
