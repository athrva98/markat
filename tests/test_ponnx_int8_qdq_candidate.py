# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Tests for zero-calibration per-channel weight-only INT8 QDQ candidates in .ponnx."""

from __future__ import annotations

import json

import numpy as np
import onnx
from onnx import TensorProto, helper
import onnxruntime as ort
import pytest
import torch
import torch.nn as nn

from markat.egraph.core import ENode
from markat.egraph.lazy_weights import WeightRecipeEvaluator
from markat.ponnx.exporter import _build_whole_site_int8_qdq_candidate, export_ponnx
from markat.ponnx.materializer import materialize_onnx
from markat.ponnx.schema import (
    CHOICE_SITE_OP,
    PONNX_DOMAIN,
    WeightRecipe,
    read_weight_recipes,
    validate_ponnx,
)


class _TinyConvLinear(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 8, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(8 * 4 * 4, 5),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _find_choice_sites(model: onnx.ModelProto) -> list[onnx.NodeProto]:
    return [n for n in model.graph.node if n.domain == PONNX_DOMAIN and n.op_type == CHOICE_SITE_OP]


def _attr_map(node: onnx.NodeProto) -> dict[str, onnx.AttributeProto]:
    return {a.name: a for a in node.attribute}


def test_export_and_materialize_int8_qdq_candidate() -> None:
    torch.manual_seed(0)
    model = _TinyConvLinear().eval()
    x = torch.randn(2, 3, 4, 4, dtype=torch.float32)

    with torch.no_grad():
        ref_out = model(x).numpy()

    ponnx_model, report = export_ponnx(
        model,
        x,
        max_k=4,
        enable_precision_choices=True,
        precision_choices=("fp16", "int8_qdq"),
    )

    val_report = validate_ponnx(ponnx_model, raise_on_error=True)
    assert val_report.valid
    assert report.choice_site_count >= 1

    recipe_table = read_weight_recipes(ponnx_model)
    assert recipe_table is not None

    sites = _find_choice_sites(ponnx_model)
    assert sites

    choices: dict[str, int] = {}
    found_int8_sites = 0
    for site in sites:
        attrs = _attr_map(site)
        group_id = attrs["choice_group_id"].s.decode("utf-8")
        cands = list(attrs["candidates"].graphs)
        metas = [json.loads(m.decode("utf-8")) for m in attrs["candidate_meta_json"].strings]
        int8_indices = [i for i, m in enumerate(metas) if m.get("precision") == "int8_qdq"]
        if not int8_indices:
            choices[group_id] = 0
            continue

        found_int8_sites += 1
        idx = int8_indices[0]
        choices[group_id] = idx
        cand = cands[idx]

        # Candidate must carry no duplicate initializers.
        assert len(cand.initializer) == 0

        # Candidate must contain DequantizeLinear and inline INT8 zero-point Constant nodes.
        dq_nodes = [n for n in cand.node if n.op_type == "DequantizeLinear"]
        const_nodes = [n for n in cand.node if n.op_type == "Constant"]
        assert dq_nodes
        assert const_nodes
        for dq in dq_nodes:
            w_q_name, w_scale_name, w_zp_name = dq.input
            assert recipe_table.recipes[w_q_name].op == "w_quant_int8"
            assert recipe_table.recipes[w_scale_name].op == "w_quant_int8_scale"
            assert recipe_table.recipes[w_q_name].params["qdq_safe"] is True
            assert recipe_table.recipes[w_scale_name].params["qdq_safe"] is True
            axis_attr = _attr_map(dq)["axis"].i
            assert recipe_table.recipes[w_q_name].params["axis"] == axis_attr
            assert any(w_zp_name in c.output for c in const_nodes)

        # No boundary Cast nodes should be inserted for weight-only INT8 QDQ.
        assert not any(n.op_type == "Cast" for n in cand.node)

        # Heuristic memory traffic multiplier should be 0.25x relative to non-precision predecessor.
        base_meta = metas[idx - 1] if metas[idx - 1].get("precision") is None else metas[0]
        int8_cv = metas[idx]["cost_vec"]
        base_cv = base_meta["cost_vec"]
        assert int8_cv[0] == pytest.approx(base_cv[0])
        assert int8_cv[1] == pytest.approx(base_cv[1] * 0.25)
        assert int8_cv[4] == pytest.approx(base_cv[4] * 0.25)

    assert found_int8_sites >= 1

    # Materialize with every eligible site selecting int8_qdq.
    onnx_model, mat_report = materialize_onnx(ponnx_model, choices)
    onnx.checker.check_model(onnx_model)
    assert mat_report.evaluated_recipes

    int8_inits = [init for init in onnx_model.graph.initializer if init.data_type == TensorProto.INT8]
    assert int8_inits

    sess = ort.InferenceSession(onnx_model.SerializeToString(), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    ort_out = sess.run(None, {input_name: x.numpy()})[0]
    np.testing.assert_allclose(ort_out, ref_out, rtol=5e-2, atol=5e-2)


def test_schema_validates_int8_qdq_recipe_params() -> None:
    r_q = WeightRecipe(op="w_quant_int8", inputs=("w",), params={"axis": 1, "qdq_safe": True})
    r_s = WeightRecipe(op="w_quant_int8_scale", inputs=("w",), params={"axis": -1, "qdq_safe": False})
    assert r_q.op == "w_quant_int8"
    assert r_s.op == "w_quant_int8_scale"

    with pytest.raises(ValueError, match="axis"):
        WeightRecipe(op="w_quant_int8", inputs=("w",), params={"axis": True})
    with pytest.raises(ValueError, match="axis"):
        WeightRecipe(op="w_quant_int8_scale", inputs=("w",), params={"axis": "0"})
    with pytest.raises(ValueError, match="qdq_safe"):
        WeightRecipe(op="w_quant_int8", inputs=("w",), params={"qdq_safe": 1})
    with pytest.raises(ValueError, match="exactly 1 input"):
        WeightRecipe(op="w_quant_int8", inputs=("w1", "w2"))


def test_evaluator_vpmaddubsw_saturation_safety_and_axis() -> None:
    # Adversarial same-sign pair [127, 127] plus a distinct second channel.
    w = torch.tensor(
        [
            [127.0, 127.0, -10.0, 5.0],
            [0.0, 0.0, 0.0, 0.0],
        ],
        dtype=torch.float32,
    )
    evaluator = WeightRecipeEvaluator({"w": w})

    q_safe = evaluator.evaluate_node(ENode("w_quant_int8", (0,), (0, True)), lambda _: w)
    s_safe = evaluator.evaluate_node(ENode("w_quant_int8_scale", (0,), (0, True)), lambda _: w)
    assert q_safe.dtype == torch.int8
    assert s_safe.dtype == torch.float32
    assert s_safe.shape == (2,)
    assert q_safe.shape == w.shape

    # Adjacent pair sum bounded so AVX2 vpmaddubsw (u in [0, 255]) never saturates int16.
    pair_sum = (q_safe[0, 0::2].to(torch.int32) + q_safe[0, 1::2].to(torch.int32)).abs()
    assert int(pair_sum.max().item()) <= 128
    assert int((255 * pair_sum).max().item()) <= 32767

    # Zero channel scale is clamped to 1e-12 to avoid division by zero.
    assert float(s_safe[1].item()) == pytest.approx(1e-12)
    assert torch.all(q_safe[1] == 0)

    # qdq_safe=False uses standard per-channel absmax (127.0 / 127.0 = 1.0).
    s_raw = evaluator.evaluate_node(ENode("w_quant_int8_scale", (0,), (0, False)), lambda _: w)
    q_raw = evaluator.evaluate_node(ENode("w_quant_int8", (0,), (0, False)), lambda _: w)
    assert float(s_raw[0].item()) == pytest.approx(1.0)
    assert int(q_raw[0, 0].item()) == 127
    assert int(q_raw[0, 1].item()) == 127

    # axis=1 computes per-column scales and preserves original tensor shape.
    s_ax1 = evaluator.evaluate_node(ENode("w_quant_int8_scale", (0,), (1, True)), lambda _: w)
    q_ax1 = evaluator.evaluate_node(ENode("w_quant_int8", (0,), (1, True)), lambda _: w)
    assert s_ax1.shape == (4,)
    assert q_ax1.shape == w.shape
    assert q_ax1.dtype == torch.int8


def test_build_int8_qdq_candidate_edge_cases() -> None:
    vi_x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 4])
    vi_y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 3])
    w_t = torch.randn(4, 3, dtype=torch.float32)

    # Graph with no eligible compute ops returns None.
    relu_g = helper.make_graph([helper.make_node("Relu", ["x"], ["y"])], "relu_only", [vi_x], [vi_y])
    assert (
        _build_whole_site_int8_qdq_candidate(
            relu_g,
            base_weights={"w": w_t},
            recipe_table={},
            site_recipes={},
            site_id="s0",
            cand_idx=1,
        )
        is None
    )

    # Graph with QuantizeLinear (unsafe op) returns None.
    qdq_g = helper.make_graph(
        [
            helper.make_node("QuantizeLinear", ["x", "s", "z"], ["xq"]),
            helper.make_node("MatMul", ["xq", "w"], ["y"]),
        ],
        "unsafe",
        [vi_x],
        [vi_y],
    )
    assert (
        _build_whole_site_int8_qdq_candidate(
            qdq_g,
            base_weights={"w": w_t},
            recipe_table={},
            site_recipes={},
            site_id="s0",
            cand_idx=1,
        )
        is None
    )

    # Gemm transB=0 uses axis=1; Gemm transB=1 uses axis=0.
    vi_y2 = helper.make_tensor_value_info("y2", TensorProto.FLOAT, [2, 3])
    w_trans = torch.randn(3, 4, dtype=torch.float32)
    gemm_g = helper.make_graph(
        [
            helper.make_node("Gemm", ["x", "w"], ["y"], transB=0),
            helper.make_node("Gemm", ["x", "w_t"], ["y2"], transB=1),
        ],
        "gemms",
        [vi_x],
        [vi_y, vi_y2],
    )
    recipes: dict[str, WeightRecipe] = {}
    site_recipes: dict[str, WeightRecipe] = {}
    cand = _build_whole_site_int8_qdq_candidate(
        gemm_g,
        base_weights={"w": w_t, "w_t": w_trans},
        recipe_table=recipes,
        site_recipes=site_recipes,
        site_id="s1",
        cand_idx=2,
    )
    assert cand is not None
    dq_axes = [_attr_map(n)["axis"].i for n in cand.node if n.op_type == "DequantizeLinear"]
    assert dq_axes == [1, 0]
    assert len(recipes) == 4


def test_int8_qdq_helper_edge_cases() -> None:
    import pytest
    from markat.egraph.core import ENode
    from markat.egraph.lazy_weights import WeightRecipeEvaluator
    from markat.ponnx.exporter import _build_whole_site_int8_qdq_candidate, _int8_qdq_weight_axis

    # Wrong arity raises ValueError in WeightRecipeEvaluator
    evaluator = WeightRecipeEvaluator({"w": torch.randn(2, 2)})
    with pytest.raises(ValueError, match="requires exactly 1 operand"):
        evaluator.evaluate_node(ENode("w_quant_int8", ()), lambda _cid: torch.randn(2, 2))

    # _int8_qdq_weight_axis edge cases
    assert _int8_qdq_weight_axis(onnx.helper.make_node("Gemm", ["a", "b"], ["y"]), torch.randn(4)) is None
    assert _int8_qdq_weight_axis(onnx.helper.make_node("MatMul", ["a", "b"], ["y"]), torch.randn(4, 3)) == 1
    assert _int8_qdq_weight_axis(onnx.helper.make_node("Relu", ["a"], ["y"]), torch.randn(4, 3)) is None

    # Eligible op with no quantizable weight in base_weights returns None
    g = onnx.helper.make_graph(
        [onnx.helper.make_node("MatMul", ["x", "y"], ["z"])],
        "no_weights",
        [
            onnx.helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [1, 4]),
            onnx.helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [4, 2]),
        ],
        [onnx.helper.make_tensor_value_info("z", onnx.TensorProto.FLOAT, [1, 2])],
    )
    assert (
        _build_whole_site_int8_qdq_candidate(
            g,
            base_weights={},
            recipe_table={},
            site_recipes={},
            site_id="s0",
            cand_idx=1,
        )
        is None
    )
