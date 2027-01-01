# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Tests for native Rust e-graph TensorRT 10 structural rewrites and lazy weights (EPIC 21)."""

from __future__ import annotations

import json

import numpy as np
import onnx
from onnx import TensorProto, helper
import onnxruntime as ort
import pytest
import torch
import torch.nn as nn

from markat.egraph._rs_bridge import trt_structural_rule_names, unified_ported_rule_names
from markat.egraph.choice_partitioner import partition_choice_sites
from markat.egraph.core import ClassMeta, ENode
from markat.egraph.lazy_weights import WeightRecipeEvaluator, propagate_weight_meta
from markat.ponnx import export_ponnx, materialize_onnx
from markat.ponnx.schema import (
    PONNX_DOMAIN,
    PONNX_OPSET_VERSION,
    WeightRecipe,
    make_choice_site_node,
    read_weight_recipes,
    validate_ponnx,
)
from markat.resolve.screener import screen_choice_groups


def test_trt_structural_rules_live_in_rust_outside_unified_ported() -> None:
    trt_rules = trt_structural_rule_names()
    assert set(trt_rules) == {
        "gelu_exact_to_gelu_tanh",
        "grouped_depthwise_multiplier_split",
        "grouped_depthwise_multiplier_split_bias",
        "parallel_conv2d_reparam",
        "conv2d_identity_skip_reparam",
    }
    unified = set(unified_ported_rule_names())
    # Approximate / TRT-specific rewrites must never pollute non-TRT AOT rule suites.
    assert "gelu_exact_to_gelu_tanh" not in unified
    assert "grouped_depthwise_multiplier_split" not in unified
    assert "parallel_conv2d_reparam" not in unified


def test_lazy_weight_ops_meta_and_materialization_and_guards() -> None:
    torch.manual_seed(0)
    w_dw = torch.randn(32, 1, 3, 3, dtype=torch.float32)
    b_dw = torch.randn(32, dtype=torch.float32)
    w_3x3 = torch.randn(8, 8, 3, 3, dtype=torch.float32)
    w_1x1 = torch.randn(8, 8, 1, 1, dtype=torch.float32)

    ev = WeightRecipeEvaluator({"dw": w_dw, "b": b_dw, "w3": w_3x3, "w1": w_1x1})
    # w_dw_slice (4D & 1D)
    s0 = ev.evaluate_node(ENode("w_dw_slice", (0,), (0, 2)), lambda _i: w_dw)
    s1 = ev.evaluate_node(ENode("w_dw_slice", (0,), (1, 2)), lambda _i: w_dw)
    assert s0.shape == (16, 1, 3, 3)
    assert torch.equal(s0, w_dw[0::2])
    assert torch.equal(s1, w_dw[1::2])
    bs0 = ev.evaluate_node(ENode("w_dw_slice", (0,), (0, 2)), lambda _i: b_dw)
    assert bs0.shape == (16,)
    assert torch.equal(bs0, b_dw[0::2])

    # Meta propagation happy paths
    m_dw = propagate_weight_meta(
        ENode("w_dw_slice", (0,), (0, 2)),
        [ClassMeta(shape=(32, 1, 3, 3), dtype=torch.float32, is_const=True)],
    )
    assert m_dw.shape == (16, 1, 3, 3) and m_dw.conflict is None

    m_sum = propagate_weight_meta(
        ENode("w_conv_pad_sum", (0, 1), ()),
        [
            ClassMeta(shape=(8, 8, 3, 3), dtype=torch.float32, is_const=True),
            ClassMeta(shape=(8, 8, 1, 1), dtype=torch.float32, is_const=True),
        ],
    )
    assert m_sum.shape == (8, 8, 3, 3) and m_sum.conflict is None

    m_id = propagate_weight_meta(
        ENode("w_conv_add_identity", (0,), (1,)),
        [ClassMeta(shape=(8, 8, 3, 3), dtype=torch.float32, is_const=True)],
    )
    assert m_id.shape == (8, 8, 3, 3) and m_id.conflict is None

    # Numerical check: w_conv_pad_sum & w_conv_add_identity
    w_sum = ev.evaluate_node(ENode("w_conv_pad_sum", (0, 1), ()), lambda i: (w_3x3, w_1x1)[i])
    w_id = ev.evaluate_node(ENode("w_conv_add_identity", (0,), (1,)), lambda _i: w_3x3)
    x = torch.randn(1, 8, 6, 6, dtype=torch.float32)
    ref_sum = nn.functional.conv2d(x, w_3x3, padding=1) + nn.functional.conv2d(x, w_1x1, padding=0)
    got_sum = nn.functional.conv2d(x, w_sum, padding=1)
    torch.testing.assert_close(got_sum, ref_sum, rtol=1e-5, atol=1e-5)

    ref_id = nn.functional.conv2d(x, w_3x3, padding=1) + x
    got_id = nn.functional.conv2d(x, w_id, padding=1)
    torch.testing.assert_close(got_id, ref_id, rtol=1e-5, atol=1e-5)

    # Boundary / conflict guards
    assert propagate_weight_meta(ENode("w_dw_slice", (0,), (2, 2)), [ClassMeta(shape=(32, 1, 3, 3), dtype=torch.float32, is_const=True)]).conflict is not None
    assert propagate_weight_meta(ENode("w_dw_slice", (0,), (0, 3)), [ClassMeta(shape=(32, 1, 3, 3), dtype=torch.float32, is_const=True)]).conflict is not None
    assert propagate_weight_meta(
        ENode("w_conv_pad_sum", (0, 1), ()),
        [
            ClassMeta(shape=(8, 8, 2, 2), dtype=torch.float32, is_const=True),
            ClassMeta(shape=(8, 8, 1, 1), dtype=torch.float32, is_const=True),
        ],
    ).conflict is not None
    assert propagate_weight_meta(
        ENode("w_conv_add_identity", (0,), (2,)),
        [ClassMeta(shape=(8, 8, 3, 3), dtype=torch.float32, is_const=True)],
    ).conflict is not None
    with pytest.raises(ValueError, match="w_dw_slice"):
        ev.evaluate_node(ENode("w_dw_slice", (0,), (0, 3)), lambda _i: w_dw)
    with pytest.raises(ValueError, match="w_conv_pad_sum"):
        ev.evaluate_node(ENode("w_conv_pad_sum", (0, 1), ()), lambda i: (w_dw, w_1x1)[i])
    with pytest.raises(ValueError, match="w_conv_add_identity"):
        ev.evaluate_node(ENode("w_conv_add_identity", (0,), (2,)), lambda _i: w_3x3)

    # Schema validation accepts the 3 new recipe ops and enforces arity.
    assert WeightRecipe(op="w_dw_slice", inputs=("w",), params={"m_idx": 0, "mult": 2}).op == "w_dw_slice"
    assert WeightRecipe(op="w_conv_pad_sum", inputs=("w1", "w2"), params={}).op == "w_conv_pad_sum"
    assert WeightRecipe(op="w_conv_add_identity", inputs=("w",), params={"groups": 1}).op == "w_conv_add_identity"
    with pytest.raises(ValueError, match="exactly 2"):
        WeightRecipe(op="w_conv_pad_sum", inputs=("w1",), params={})


def test_export_ponnx_discovers_all_trt_structural_rewrites_via_rust_egraph() -> None:
    """Native Rust e-graph discovers dw_split, parallel reparam, identity skip, and gelu_tanh."""

    class _AllTrtEgraphOps(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.dw_mult = nn.Conv2d(16, 32, kernel_size=3, padding=1, groups=16)
            self.b3 = nn.Conv2d(32, 32, kernel_size=3, padding=1)
            self.b1 = nn.Conv2d(32, 32, kernel_size=1, padding=0)
            self.id_conv = nn.Conv2d(32, 32, kernel_size=3, padding=1)
            self.gelu = nn.GELU()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.dw_mult(x)
            h = self.b3(h) + self.b1(h)
            h = self.id_conv(h) + h
            return self.gelu(h)

    torch.manual_seed(7)
    model = _AllTrtEgraphOps().eval()
    gm = torch.fx.symbolic_trace(model)
    sites = partition_choice_sites(gm)
    assert any(
        any(str(n.target) == "b3" for n in s.nodes)
        and any(str(n.target) == "b1" for n in s.nodes)
        for s in sites
    )

    x = torch.randn(1, 16, 8, 8, dtype=torch.float32)
    with torch.no_grad():
        ref = model(x).numpy()

    pm, _ = export_ponnx(model, (x,), portable=True, max_k=8, num_workers=1)
    val = validate_ponnx(pm)
    assert val.valid, val.issues

    recipe_table = read_weight_recipes(pm)
    assert recipe_table is not None
    recipe_ops = {r.op for r in recipe_table.recipes.values()}
    assert "w_dw_slice" in recipe_ops
    assert "w_conv_pad_sum" in recipe_ops or "w_conv_add_identity" in recipe_ops

    tags: set[str] = set()
    alt_choices: dict[str, int] = {}
    for node in pm.graph.node:
        if node.op_type == "ChoiceSite":
            gid = next(a.s.decode() for a in node.attribute if a.name == "choice_group_id")
            ma = next(a for a in node.attribute if a.name == "candidate_meta_json")
            metas = [json.loads(s.decode()) for s in ma.strings]
            alt_choices[gid] = 0
            for idx, m in enumerate(metas):
                tag = m.get("trt_structural")
                if tag:
                    tags.update(str(tag).split("+"))
                    if alt_choices[gid] == 0:
                        alt_choices[gid] = idx

    assert "grouped_depthwise_split" in tags
    assert "parallel_conv_reparam" in tags
    assert "gelu_erf_to_tanh" in tags

    mat, _ = materialize_onnx(pm, alt_choices)
    onnx.checker.check_model(mat)
    mat_ops = {n.op_type for n in mat.graph.node}
    assert "Tanh" in mat_ops
    assert "Pow" not in mat_ops
    assert "Erf" not in mat_ops
    out = ort.InferenceSession(mat.SerializeToString(), providers=["CPUExecutionProvider"]).run(
        None, {mat.graph.input[0].name: x.numpy()}
    )[0]
    np.testing.assert_allclose(out, ref, rtol=1e-2, atol=1e-2)


def test_sdpa_default_scale_with_gelu_tanh_materializes_cleanly() -> None:
    """SDPA with default scale=None (encoded as '' across Rust bridge) must not drop gelu_tanh."""

    class _MiniTransformerBlock(nn.Module):
        def __init__(self, dim: int = 32, heads: int = 4) -> None:
            super().__init__()
            self.heads = heads
            self.dim = dim
            self.norm1 = nn.LayerNorm(dim)
            self.q = nn.Linear(dim, dim)
            self.k = nn.Linear(dim, dim)
            self.v = nn.Linear(dim, dim)
            self.proj = nn.Linear(dim, dim)
            self.norm2 = nn.LayerNorm(dim)
            self.fc1 = nn.Linear(dim, dim * 2)
            self.fc2 = nn.Linear(dim * 2, dim)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            b, s, d = x.shape
            h = self.norm1(x)
            hd = d // self.heads
            q = self.q(h).view(b, s, self.heads, hd).transpose(1, 2)
            k = self.k(h).view(b, s, self.heads, hd).transpose(1, 2)
            v = self.v(h).view(b, s, self.heads, hd).transpose(1, 2)
            attn = nn.functional.scaled_dot_product_attention(q, k, v)
            attn = attn.transpose(1, 2).reshape(b, s, d)
            x = x + self.proj(attn)
            h2 = self.norm2(x)
            return x + self.fc2(nn.functional.gelu(self.fc1(h2)))

    torch.manual_seed(13)
    model = _MiniTransformerBlock().eval()
    x = torch.randn(1, 8, 32, dtype=torch.float32)
    with torch.no_grad():
        ref = model(x).numpy().astype(np.float64)

    pm, _ = export_ponnx(model, (x,), portable=True, max_k=8, num_workers=1)
    val = validate_ponnx(pm)
    assert val.valid, val.issues

    choices: dict[str, int] = {}
    found_gelu_tanh = False
    for node in pm.graph.node:
        if node.op_type == "ChoiceSite":
            gid = next(a.s.decode() for a in node.attribute if a.name == "choice_group_id")
            ma = next(a for a in node.attribute if a.name == "candidate_meta_json")
            metas = [json.loads(s.decode()) for s in ma.strings]
            choices[gid] = 0
            for idx, m in enumerate(metas):
                if "gelu_erf_to_tanh" in str(m.get("trt_structural") or ""):
                    choices[gid] = idx
                    found_gelu_tanh = True
                    break
    assert found_gelu_tanh

    mat, _ = materialize_onnx(pm, choices)
    onnx.checker.check_model(mat)
    mat_ops = {n.op_type for n in mat.graph.node}
    assert "Tanh" in mat_ops
    assert "Pow" not in mat_ops
    out = ort.InferenceSession(mat.SerializeToString(), providers=["CPUExecutionProvider"]).run(
        None, {mat.graph.input[0].name: x.numpy()}
    )[0].astype(np.float64)
    err = out - ref
    sqnr = 10.0 * np.log10((np.sum(ref * ref) + 1e-30) / (np.sum(err * err) + 1e-30))
    cos = float(np.sum(out * ref) / (np.linalg.norm(out) * np.linalg.norm(ref) + 1e-30))
    assert sqnr >= 40.0, f"SQNR too low: {sqnr:.2f} dB"
    assert cos >= 0.9999, f"cosine too low: {cos:.8f}"


def test_parallel_reparam_bn_composes_with_grouped_dw_split_bias_parity() -> None:
    """w_conv_pad_sum + w_add + w_dw_slice composes cleanly and preserves FP32 parity."""

    class _ParallelDwMultBn(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.large_conv = nn.Conv2d(16, 32, kernel_size=7, stride=2, padding=3, groups=16, bias=False)
            self.large_bn = nn.BatchNorm2d(32)
            self.small_conv = nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1, groups=16, bias=False)
            self.small_bn = nn.BatchNorm2d(32)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.large_bn(self.large_conv(x)) + self.small_bn(self.small_conv(x))

    torch.manual_seed(11)
    model = _ParallelDwMultBn().eval()
    # Give BN non-trivial affine parameters so w_add is exercised on non-zero biases.
    with torch.no_grad():
        for bn in (model.large_bn, model.small_bn):
            bn.weight.copy_(torch.randn_like(bn.weight) * 0.5 + 1.0)
            bn.bias.copy_(torch.randn_like(bn.bias) * 0.25)
            bn.running_mean.copy_(torch.randn_like(bn.running_mean) * 0.1)
            bn.running_var.copy_(torch.rand_like(bn.running_var) + 0.5)

    x = torch.randn(1, 16, 16, 16, dtype=torch.float32)
    with torch.no_grad():
        ref = model(x).numpy().astype(np.float64)

    pm, _ = export_ponnx(model, (x,), portable=True, max_k=6, num_workers=1)
    val = validate_ponnx(pm)
    assert val.valid, val.issues

    recipe_table = read_weight_recipes(pm)
    assert recipe_table is not None
    recipe_ops = {r.op for r in recipe_table.recipes.values()}
    assert {"w_conv_pad_sum", "w_add", "w_dw_slice"}.issubset(recipe_ops), recipe_ops

    choices: dict[str, int] = {}
    found_combined = False
    for node in pm.graph.node:
        if node.op_type == "ChoiceSite":
            gid = next(a.s.decode() for a in node.attribute if a.name == "choice_group_id")
            ma = next(a for a in node.attribute if a.name == "candidate_meta_json")
            metas = [json.loads(s.decode()) for s in ma.strings]
            choices[gid] = 0
            for idx, m in enumerate(metas):
                tag = str(m.get("trt_structural") or "")
                if "grouped_depthwise_split" in tag and "parallel_conv_reparam" in tag:
                    choices[gid] = idx
                    found_combined = True
                    break
    assert found_combined

    mat, _ = materialize_onnx(pm, choices)
    onnx.checker.check_model(mat)
    out = ort.InferenceSession(mat.SerializeToString(), providers=["CPUExecutionProvider"]).run(
        None, {mat.graph.input[0].name: x.numpy()}
    )[0].astype(np.float64)
    err = out - ref
    sqnr = 10.0 * np.log10((np.sum(ref * ref) + 1e-30) / (np.sum(err * err) + 1e-30))
    cos = float(np.sum(out * ref) / (np.linalg.norm(out) * np.linalg.norm(ref) + 1e-30))
    assert sqnr >= 50.0, f"SQNR too low: {sqnr:.2f} dB"
    assert cos >= 0.99999, f"cosine too low: {cos:.8f}"


def test_screener_skips_trivial_single_candidate_group() -> None:
    c0 = helper.make_graph(
        [helper.make_node("Relu", ["x"], ["y"])],
        "c0",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
    )
    c1 = helper.make_graph(
        [helper.make_node("Tanh", ["x"], ["y"])],
        "c1",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
    )
    node = make_choice_site_node(
        site_id="s0",
        choice_group_id="g_single",
        candidates=[c0, c1],
        candidate_meta=[{}, {}],
        inputs=["in0"],
        outputs=["out0"],
    )
    pm = helper.make_model(
        helper.make_graph(
            [node],
            "trivial",
            [helper.make_tensor_value_info("in0", TensorProto.FLOAT, [1, 4])],
            [helper.make_tensor_value_info("out0", TensorProto.FLOAT, [1, 4])],
        ),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 18), helper.make_opsetid(PONNX_DOMAIN, PONNX_OPSET_VERSION)],
    )

    calls: list[int] = []

    class _SpyOracle:
        providers = ["CPUExecutionProvider"]

        def benchmark(self, *_a: object, **_kw: object) -> object:
            calls.append(1)
            raise AssertionError("Oracle must not be invoked for trivial 1-candidate group")

    res = screen_choice_groups(
        pm,
        _SpyOracle(),  # type: ignore[arg-type]
        None,
        candidate_indices_by_group={"g_single": [0]},
    )
    assert calls == []
    assert res.winner_choices == {"g_single": 0}
    assert res.rankings == {"g_single": [0]}
    assert res.rounds_run == {"g_single": 0}


def test_lazy_weight_new_ops_exhaustive_guard_and_eval_branches() -> None:
    """Cover every validation/conflict guard for w_dw_slice, w_conv_pad_sum, and w_conv_add_identity."""
    from markat.ponnx.external_data import ExternalWeightStore
    from markat.ponnx.schema import WeightRecipeTable
    from markat.resolve.screener import _recipe_to_enode_and_inputs

    m4 = ClassMeta(shape=(8, 8, 3, 3), dtype=torch.float32, is_const=True)
    m4_small = ClassMeta(shape=(8, 8, 1, 1), dtype=torch.float32, is_const=True)
    m4_dyn = ClassMeta(shape=(8, 8, "k", 3), dtype=torch.float32, is_const=True)
    m4_even = ClassMeta(shape=(8, 8, 2, 2), dtype=torch.float32, is_const=True)
    m4_ch_mismatch = ClassMeta(shape=(4, 8, 3, 3), dtype=torch.float32, is_const=True)
    m2 = ClassMeta(shape=(8, 8), dtype=torch.float32, is_const=True)

    # w_dw_slice meta guards
    assert propagate_weight_meta(ENode("w_dw_slice", (0, 1), (0, 2)), [m4, m4]).conflict is not None
    assert propagate_weight_meta(ENode("w_dw_slice", (0,), (0,)), [m4]).conflict is not None
    assert propagate_weight_meta(ENode("w_dw_slice", (0,), (0, 1)), [m4]).conflict is not None
    assert propagate_weight_meta(ENode("w_dw_slice", (0,), (0, 2)), [m2]).conflict is not None
    assert propagate_weight_meta(ENode("w_dw_slice", (0,), (0, 2)), [ClassMeta(shape=("c", 1, 3, 3), dtype=torch.float32, is_const=True)]).conflict is not None

    # w_conv_pad_sum meta guards
    assert propagate_weight_meta(ENode("w_conv_pad_sum", (0,), ()), [m4]).conflict is not None
    assert propagate_weight_meta(ENode("w_conv_pad_sum", (0, 1), ()), [None, m4]).shape is None  # type: ignore[list-item]
    assert propagate_weight_meta(ENode("w_conv_pad_sum", (0, 1), ()), [m2, m4]).conflict is not None
    assert propagate_weight_meta(ENode("w_conv_pad_sum", (0, 1), ()), [m4, m4_ch_mismatch]).conflict is not None
    assert propagate_weight_meta(ENode("w_conv_pad_sum", (0, 1), ()), [m4_dyn, m4_small]).conflict is not None
    assert propagate_weight_meta(ENode("w_conv_pad_sum", (0, 1), ()), [m4_even, m4_small]).conflict is not None

    # w_conv_add_identity meta guards
    assert propagate_weight_meta(ENode("w_conv_add_identity", (0, 1), (1,)), [m4, m4]).conflict is not None
    assert propagate_weight_meta(ENode("w_conv_add_identity", (0,), (0,)), [m4]).conflict is not None
    assert propagate_weight_meta(ENode("w_conv_add_identity", (0,), ()), [m4]).shape == (8, 8, 3, 3)
    assert propagate_weight_meta(ENode("w_conv_add_identity", (0,), (1,)), [m2]).conflict is not None
    assert propagate_weight_meta(ENode("w_conv_add_identity", (0,), (1,)), [m4_dyn]).conflict is not None
    assert propagate_weight_meta(ENode("w_conv_add_identity", (0,), (1,)), [m4_even]).conflict is not None
    assert propagate_weight_meta(ENode("w_conv_add_identity", (0,), (2,)), [m4]).conflict is not None

    # Evaluator arity guards
    w3 = torch.randn(8, 8, 3, 3)
    ev = WeightRecipeEvaluator({"w": w3})
    with pytest.raises(ValueError, match="w_dw_slice requires 1 operand"):
        ev.evaluate_node(ENode("w_dw_slice", (0,), (0,)), lambda _i: w3)
    with pytest.raises(ValueError, match="w_conv_pad_sum requires exactly 2 operands"):
        ev.evaluate_node(ENode("w_conv_pad_sum", (0,), ()), lambda _i: w3)
    with pytest.raises(ValueError, match="w_conv_add_identity requires exactly 1 operand"):
        ev.evaluate_node(ENode("w_conv_add_identity", (0, 1), (1,)), lambda _i: w3)
    with pytest.raises(ValueError, match="expects 4D weight"):
        ev.evaluate_node(ENode("w_conv_add_identity", (0,), (1,)), lambda _i: torch.randn(8, 8))
    with pytest.raises(ValueError, match="w_dw_slice invalid shape"):
        ev.evaluate_node(ENode("w_dw_slice", (0,), (0, 2)), lambda _i: torch.zeros(0, 1, 3, 3))
    with pytest.raises(ValueError, match="positive odd kernel sizes"):
        ev.evaluate_node(ENode("w_conv_pad_sum", (0, 1), ()), lambda _i: torch.randn(8, 8, 2, 2))
    with pytest.raises(ValueError, match="invalid kernel/groups"):
        ev.evaluate_node(ENode("w_conv_add_identity", (0,), (0,)), lambda _i: w3)

    # Screener & external_data recipe marshaling for w_dw_slice and w_conv_add_identity
    en_dw, _ = _recipe_to_enode_and_inputs(
        WeightRecipe(op="w_dw_slice", inputs=("w",), params={"m_idx": 1, "mult": 2}), [w3]
    )
    assert en_dw.attrs == (1, 2)
    en_id, _ = _recipe_to_enode_and_inputs(
        WeightRecipe(op="w_conv_add_identity", inputs=("w",), params={"groups": 1}), [w3]
    )
    assert en_id.attrs == (1,)

    table = WeightRecipeTable(
        recipes={
            "dw_s": WeightRecipe(op="w_dw_slice", inputs=("w",), params={"m_idx": 1, "mult": 2}),
            "id_c": WeightRecipe(op="w_conv_add_identity", inputs=("w",), params={"groups": 1}),
        }
    )
    ws = ExternalWeightStore(helper.make_graph([], "g", [], []), base_weights={"w": w3})
    t_dw = ws.evaluate_recipe_tensor("dw_s", table)
    t_id = ws.evaluate_recipe_tensor("id_c", table)
    assert torch.equal(t_dw, w3[1::2])
    assert t_id.shape == w3.shape


def test_trt_qdq_helpers_scan_subgraphs_and_ignore_bad_json() -> None:
    """onnx_has_explicit_qdq checks nested graph-list attributes and ignores malformed metadata."""
    from markat.resolve.trt import onnx_has_explicit_qdq, ponnx_has_int8_qdq_candidates

    sub_q = helper.make_graph(
        [helper.make_node("QuantizeLinear", ["x", "s", "z"], ["q"])],
        "sub_q",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("q", TensorProto.INT8, [1, 4])],
    )
    sub_dq = helper.make_graph(
        [helper.make_node("DequantizeLinear", ["q", "s", "z"], ["y"])],
        "sub_dq",
        [helper.make_tensor_value_info("q", TensorProto.INT8, [1, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
    )
    site_node = make_choice_site_node(
        site_id="s0",
        choice_group_id="g0",
        candidates=[sub_q, sub_dq],
        candidate_meta=[{}, {}],
        inputs=["in0"],
        outputs=["out0"],
    )
    # Corrupt one metadata entry to confirm malformed JSON is skipped safely.
    meta_attr = next(a for a in site_node.attribute if a.name == "candidate_meta_json")
    meta_attr.strings[0] = b"{not-valid-json"
    model = helper.make_model(
        helper.make_graph(
            [site_node],
            "nested_qdq",
            [helper.make_tensor_value_info("in0", TensorProto.FLOAT, [1, 4])],
            [helper.make_tensor_value_info("out0", TensorProto.FLOAT, [1, 4])],
        ),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 18), helper.make_opsetid(PONNX_DOMAIN, PONNX_OPSET_VERSION)],
    )
    assert onnx_has_explicit_qdq(model) is True
    assert ponnx_has_int8_qdq_candidates(model) is False


def test_pass_runner_gelu_tanh_lowering_and_template_cache_meta_alignment() -> None:
    """F-001, F-002, F-004: shared emit_gelu_tanh_fx lowering + calibrated struct_template_cache alignment."""
    from markat.config import AlgebraicConfig, HardwareProfile
    from markat.egraph.pass_runner import emit_gelu_tanh_fx, run_egraph_simplification

    # 1. Shared emit_gelu_tanh_fx matches F.gelu(..., approximate="tanh") with zero Pow/Erf ops.
    g = torch.fx.Graph()
    x_ph = g.placeholder("x")
    g.output(emit_gelu_tanh_fx(g, x_ph))
    tanh_gm = torch.fx.GraphModule(nn.Module(), g).eval()
    tx = torch.linspace(-4.0, 4.0, 65, dtype=torch.float32)
    with torch.no_grad():
        got = tanh_gm(tx)
        ref = nn.functional.gelu(tx, approximate="tanh")
    torch.testing.assert_close(got, ref, rtol=1e-5, atol=1e-5)
    assert all(str(n.target) != "pow" and "pow" not in str(n.target).lower() for n in tanh_gm.graph.nodes)

    # Also exercise run_egraph_simplification's gelu_tanh extraction branch directly.
    from unittest.mock import patch

    class _GeluOnly(nn.Module):
        def forward(self, z: torch.Tensor) -> torch.Tensor:
            return nn.functional.gelu(z)

    gm_g = torch.fx.symbolic_trace(_GeluOnly().eval())
    cfg = AlgebraicConfig(enabled=True, enable_egraph=True)

    def _sat_with_gelu_tanh(eg_obj: object, _rules: list[object], _cfg: object) -> list[str]:
        eg_obj.saturate(["gelu_exact_to_gelu_tanh"], 2, 100)  # type: ignore[attr-defined]
        return ["gelu_exact_to_gelu_tanh"]

    from markat.egraph import pass_runner as _pr

    _orig_cost_fn_factory = _pr._make_enode_cost_fn

    def _trt_preferring_cost_fn(*args: object, **kwargs: object) -> object:
        base_fn = _orig_cost_fn_factory(*args, **kwargs)  # type: ignore[arg-type]

        def _cost(enode: object, eg: object) -> float:
            val = float(base_fn(enode, eg))
            if getattr(enode, "op", None) == "gelu_tanh":
                return max(0.0, val - 1.0)
            return val

        return _cost

    with (
        patch("markat.egraph.pass_runner._saturate_egraph_island", side_effect=_sat_with_gelu_tanh),
        patch("markat.egraph.pass_runner._make_enode_cost_fn", side_effect=_trt_preferring_cost_fn),
    ):
        run_egraph_simplification(gm_g, cfg, HardwareProfile(), example_inputs=(tx,))
    assert any(
        n.op == "call_function" and n.target is torch.tanh for n in gm_g.graph.nodes
    ), f"Expected tanh lowering in {list(gm_g.graph.nodes)}"
    with torch.no_grad():
        torch.testing.assert_close(
            gm_g(tx), nn.functional.gelu(tx, approximate="tanh"), rtol=1e-5, atol=1e-5
        )

    # 2. F-001 & F-002: repeated calibrated site hits struct_template_cache with non-empty
    #    tmpl_recipes + tmpl_struct_entries, preserves candidate-to-meta alignment, and
    #    propagates exact=False + trt_structural to derived fp16_struct / int8_static_qdq_struct.
    class _RepeatedGeluBlocks(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin1 = nn.Linear(8, 8)
            self.lin2 = nn.Linear(8, 8)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return nn.functional.gelu(self.lin2(nn.functional.gelu(self.lin1(x))))

    torch.manual_seed(21)
    rep_g = _RepeatedGeluBlocks().eval()
    gx = torch.randn(2, 8, dtype=torch.float32)
    pm_g, _ = export_ponnx(
        rep_g,
        (gx,),
        portable=True,
        max_k=8,
        num_workers=1,
        calibration_data=[gx, torch.randn(2, 8, dtype=torch.float32)],
    )
    val_g = validate_ponnx(pm_g)
    assert val_g.valid, val_g.issues
    saw_struct_prec_non_exact = False
    for node in pm_g.graph.node:
        if node.op_type == "ChoiceSite":
            ca = next(a for a in node.attribute if a.name == "candidates")
            ma = next(a for a in node.attribute if a.name == "candidate_meta_json")
            metas = [json.loads(s.decode()) for s in ma.strings]
            assert len(ca.graphs) == len(metas)
            for cg, mt in zip(ca.graphs, metas):
                ops = {n.op_type for n in cg.node}
                tag = str(mt.get("trt_structural") or "")
                if "gelu_erf_to_tanh" in tag:
                    assert mt.get("exact") is False
                    assert "Tanh" in ops
                    if mt.get("precision_source") == "structural":
                        saw_struct_prec_non_exact = True
    assert saw_struct_prec_non_exact

    # 3. Repeated calibrated parallel-conv block hits struct_template_cache WITH recipes + structural entries.
    class _RepeatedParallelConvGelu(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.b1_c3 = nn.Conv2d(4, 4, 3, padding=1)
            self.b1_c1 = nn.Conv2d(4, 4, 1)
            self.b2_c3 = nn.Conv2d(4, 4, 3, padding=1)
            self.b2_c1 = nn.Conv2d(4, 4, 1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            y1 = nn.functional.gelu(self.b1_c3(x) + self.b1_c1(x))
            h = torch.sin(y1)
            return nn.functional.gelu(self.b2_c3(h) + self.b2_c1(h))

    torch.manual_seed(21)
    rep_m = _RepeatedParallelConvGelu().eval()
    rx = torch.randn(1, 4, 6, 6, dtype=torch.float32)
    pm, rep_w = export_ponnx(
        rep_m,
        (rx,),
        portable=True,
        max_k=8,
        num_workers=1,
        calibration_data=[rx, torch.randn(1, 4, 6, 6, dtype=torch.float32)],
    )
    val = validate_ponnx(pm)
    assert val.valid, val.issues
    choice_sites = [n for n in pm.graph.node if n.op_type == "ChoiceSite"]
    assert len(choice_sites) >= 2
    for node in choice_sites:
        ca = next(a for a in node.attribute if a.name == "candidates")
        ma = next(a for a in node.attribute if a.name == "candidate_meta_json")
        metas = [json.loads(s.decode()) for s in ma.strings]
        assert len(ca.graphs) == len(metas)
    recipes = read_weight_recipes(pm)
    assert sum(1 for r in recipes.recipes.values() if r.op == "w_conv_pad_sum") >= 2
    # Verify baseline materialization matches PyTorch reference output.
    grp_choices = {
        next(a.s.decode("utf-8") for a in n.attribute if a.name == "choice_group_id"): 0
        for n in choice_sites
    }
    mat_base, _ = materialize_onnx(pm, grp_choices, base_weights=rep_w)
    sess = ort.InferenceSession(mat_base.SerializeToString(), providers=["CPUExecutionProvider"])
    got_np = sess.run(None, {sess.get_inputs()[0].name: rx.numpy()})[0]
    with torch.no_grad():
        ref_np = rep_m(rx).numpy()
    np.testing.assert_allclose(got_np, ref_np, rtol=1e-5, atol=1e-5)
