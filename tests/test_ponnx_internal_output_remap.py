# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for internal consumption of graph-output tensors in precision candidates."""

from __future__ import annotations

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort
import torch

from markat.ponnx.exporter import _build_whole_site_precision_candidate
from markat.ponnx.schema import WeightRecipe


def _run_ort(graph: onnx.GraphProto, feeds: dict[str, np.ndarray], inits: dict[str, np.ndarray]) -> list[np.ndarray]:
    full = helper.make_graph(
        nodes=list(graph.node),
        name=graph.name,
        inputs=list(graph.input),
        outputs=list(graph.output),
        initializer=[numpy_helper.from_array(v, name=k) for k, v in inits.items()],
    )
    model = helper.make_model(full, ir_version=10, opset_imports=[helper.make_opsetid("", 17)])
    sess = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    return sess.run(None, feeds)


def test_internal_consumer_of_float_graph_output_uses_fp16_tensor() -> None:
    """BEVFormer pattern: Relu output is both a site output and consumed by a Conv in the same site."""
    w = np.linspace(-0.2, 0.2, 16, dtype=np.float32).reshape(2, 2, 2, 2)
    b = np.array([0.05, -0.05], dtype=np.float32)

    src_graph = helper.make_graph(
        nodes=[
            helper.make_node("Relu", inputs=["x"], outputs=["shared_act"], name="relu_0"),
            helper.make_node("Conv", inputs=["shared_act", "w", "b"], outputs=["y"], name="conv_1"),
        ],
        name="site_0_c0",
        inputs=[helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2, 4, 4])],
        outputs=[
            helper.make_tensor_value_info("shared_act", TensorProto.FLOAT, [1, 2, 4, 4]),
            helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2, 3, 3]),
        ],
        initializer=[],
    )
    recipe_table: dict[str, WeightRecipe] = {}
    site_recipes: dict[str, WeightRecipe] = {}
    base_weights = {"w": torch.from_numpy(w.copy()), "b": torch.from_numpy(b.copy())}

    cand = _build_whole_site_precision_candidate(
        src_graph,
        precision="fp16",
        base_weights=base_weights,
        recipe_table=recipe_table,
        site_recipes=site_recipes,
        site_id="onnx_site_0000",
        cand_idx=1,
        act_input_names=["x"],
        weight_names_set={"w", "b"},
    )
    assert cand is not None

    conv_node = next(n for n in cand.node if n.op_type == "Conv")
    assert conv_node.input[0] == "onnx_site_0000_c1_shared_act_fp16_out"

    x = np.linspace(-1.0, 1.0, 32, dtype=np.float32).reshape(1, 2, 4, 4)
    inits_fp32 = {"w": w, "b": b}
    inits_fp16 = {
        r_name: base_weights[r.inputs[0]].to(torch.float16).numpy()
        for r_name, r in recipe_table.items()
    }
    ref_out = _run_ort(src_graph, {"x": x}, inits_fp32)
    cand_out = _run_ort(cand, {"x": x}, inits_fp16)

    for r, c in zip(ref_out, cand_out):
        assert np.all(np.isfinite(c))
        np.testing.assert_allclose(c, r, rtol=1e-2, atol=1e-2)


def test_internal_consumer_concat_after_shared_output_matches_fp16() -> None:
    """openpilot pattern: graph output feeds Slice -> Unsqueeze -> Concat with another FP16 branch."""
    src_graph = helper.make_graph(
        nodes=[
            helper.make_node("Add", inputs=["x", "x"], outputs=["shared_out"], name="add_0"),
            helper.make_node("Concat", inputs=["shared_out", "x"], outputs=["cat_out"], name="cat_1", axis=1),
        ],
        name="site_0014_c0",
        inputs=[helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
        outputs=[
            helper.make_tensor_value_info("shared_out", TensorProto.FLOAT, [1, 4]),
            helper.make_tensor_value_info("cat_out", TensorProto.FLOAT, [1, 8]),
        ],
        initializer=[],
    )
    cand = _build_whole_site_precision_candidate(
        src_graph,
        precision="fp16",
        base_weights={},
        recipe_table={},
        site_recipes={},
        site_id="onnx_site_0014",
        cand_idx=1,
        act_input_names=["x"],
        weight_names_set=set(),
    )
    # No compute op (Conv/Gemm/MatMul/etc.) -> returns None by design.
    assert cand is None

    # Add a MatMul so the precision candidate is constructed.
    w = np.eye(4, dtype=np.float32)
    src_graph_mm = helper.make_graph(
        nodes=[
            helper.make_node("MatMul", inputs=["x", "w"], outputs=["shared_out"], name="mm_0"),
            helper.make_node("Concat", inputs=["shared_out", "x"], outputs=["cat_out"], name="cat_1", axis=1),
        ],
        name="site_0014_c0_mm",
        inputs=[helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
        outputs=[
            helper.make_tensor_value_info("shared_out", TensorProto.FLOAT, [1, 4]),
            helper.make_tensor_value_info("cat_out", TensorProto.FLOAT, [1, 8]),
        ],
        initializer=[],
    )
    recipe_table: dict[str, WeightRecipe] = {}
    base_weights = {"w": torch.from_numpy(w.copy())}
    cand_mm = _build_whole_site_precision_candidate(
        src_graph_mm,
        precision="fp16",
        base_weights=base_weights,
        recipe_table=recipe_table,
        site_recipes={},
        site_id="onnx_site_0014",
        cand_idx=1,
        act_input_names=["x"],
        weight_names_set={"w"},
    )
    assert cand_mm is not None

    cat_node = next(n for n in cand_mm.node if n.op_type == "Concat")
    assert cat_node.input[0] == "onnx_site_0014_c1_shared_out_fp16_out"
    assert cat_node.input[1] == "onnx_site_0014_c1_x_fp16"

    x = np.array([[1.0, -2.0, 3.0, -4.0]], dtype=np.float32)
    inits_fp16 = {
        r_name: base_weights[r.inputs[0]].to(torch.float16).numpy()
        for r_name, r in recipe_table.items()
    }
    ref_out = _run_ort(src_graph_mm, {"x": x}, {"w": w})
    cand_out = _run_ort(cand_mm, {"x": x}, inits_fp16)

    for r, c in zip(ref_out, cand_out):
        assert np.all(np.isfinite(c))
        np.testing.assert_allclose(c, r, rtol=1e-2, atol=1e-2)
