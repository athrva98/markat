from __future__ import annotations

import numpy as np
import onnxruntime as ort
import torch
from onnx import StringStringEntryProto, TensorProto, helper, numpy_helper

from markat.ponnx import WeightRecipe, materialize_onnx
from markat.ponnx.exporter import _build_whole_site_precision_candidate
from markat.ponnx.schema import (
    CHOICE_SITE_OP,
    PONNX_DOMAIN,
    PONNX_VERSION,
    PONNX_VERSION_PROP,
    WeightRecipeTable,
    attach_weight_recipes,
)


def _wrap_as_ponnx_and_materialize(
    src_graph,
    cand_graph,
    *,
    base_weights: dict[str, torch.Tensor],
    recipe_table: dict[str, WeightRecipe],
    opset: int = 18,
):
    choice_node = helper.make_node(
        CHOICE_SITE_OP,
        inputs=[vi.name for vi in cand_graph.input],
        outputs=[vi.name for vi in cand_graph.output],
        name="s0",
        domain=PONNX_DOMAIN,
        site_id="s0",
        choice_group_id="g0",
        candidates=[src_graph, cand_graph],
        candidate_meta_json=['{"kind": "fp32"}', '{"kind": "fp16"}'],
    )
    initializers = [
        numpy_helper.from_array(t.detach().cpu().numpy(), name=name)
        for name, t in base_weights.items()
    ]
    main_graph = helper.make_graph(
        nodes=[choice_node],
        name="ponnx_main",
        inputs=[vi for vi in cand_graph.input if vi.name not in base_weights],
        outputs=list(cand_graph.output),
        initializer=initializers,
    )
    ponnx_model = helper.make_model(
        main_graph,
        opset_imports=[helper.make_opsetid("", opset), helper.make_opsetid(PONNX_DOMAIN, 1)],
        ir_version=10,
    )
    ponnx_model.metadata_props.append(
        StringStringEntryProto(key=PONNX_VERSION_PROP, value=PONNX_VERSION)
    )
    if recipe_table:
        attach_weight_recipes(ponnx_model, WeightRecipeTable(recipes=recipe_table, version=PONNX_VERSION))
    return materialize_onnx(ponnx_model, {"g0": 1})[0]


def test_concat_with_undefined_input_and_fp16_matmul_executes_in_ort() -> None:
    w_np = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    src_graph = helper.make_graph(
        [
            helper.make_node("MatMul", ["a", "w"], ["mm_out"], name="/encoder/MatMul"),
            helper.make_node("Concat", ["x_undef", "mm_out"], ["y"], name="/encoder/Concat_1", axis=-1),
        ],
        "g",
        [
            helper.make_tensor_value_info("a", TensorProto.FLOAT, [2, 2]),
            helper.make_tensor_value_info("x_undef", TensorProto.UNDEFINED, [2, 2]),
            helper.make_tensor_value_info("w", TensorProto.FLOAT, [2, 2]),
        ],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 4])],
    )
    base_weights = {"w": torch.from_numpy(w_np)}
    recipe_table: dict[str, WeightRecipe] = {}
    site_recipes: dict[str, WeightRecipe] = {}

    cand = _build_whole_site_precision_candidate(
        src_graph,
        precision="fp16",
        base_weights=base_weights,
        recipe_table=recipe_table,
        site_recipes=site_recipes,
        site_id="s0",
        cand_idx=1,
        act_input_names=["a", "x_undef"],
        weight_names_set={"w"},
    )
    assert cand is not None

    cast_outputs = {
        n.output[0]
        for n in cand.node
        if n.op_type == "Cast"
        and any(attr.name == "to" and attr.i == TensorProto.FLOAT16 for attr in n.attribute)
    }
    concat = next(n for n in cand.node if n.op_type == "Concat")
    assert concat.input[0] in cast_outputs

    # Replace UNDEFINED with FLOAT on outer graph input so ORT can bind feed dict.
    src_graph.input[1].type.tensor_type.elem_type = TensorProto.FLOAT
    cand.input[1].type.tensor_type.elem_type = TensorProto.FLOAT
    mat_model = _wrap_as_ponnx_and_materialize(
        src_graph, cand, base_weights=base_weights, recipe_table=recipe_table
    )

    a_np = np.array([[1.0, 0.5], [-1.0, 2.0]], dtype=np.float32)
    x_np = np.array([[0.25, -0.5], [1.5, 0.0]], dtype=np.float32)
    sess = ort.InferenceSession(mat_model.SerializeToString(), providers=["CPUExecutionProvider"])
    got = sess.run(None, {"a": a_np, "x_undef": x_np})[0]
    expected = np.concatenate([x_np, a_np @ w_np], axis=-1)
    np.testing.assert_allclose(got, expected, rtol=1e-2, atol=1e-2)


def test_elementwise_add_casts_undefined_input_in_fp16_candidate() -> None:
    w_np = np.ones((2, 2), dtype=np.float32)
    src_graph = helper.make_graph(
        [
            helper.make_node("MatMul", ["a", "w"], ["mm_out"], name="/enc/MatMul"),
            helper.make_node("Add", ["mm_out", "bias_undef"], ["y"], name="/enc/Add"),
        ],
        "g",
        [
            helper.make_tensor_value_info("a", TensorProto.FLOAT, [2, 2]),
            helper.make_tensor_value_info("bias_undef", TensorProto.UNDEFINED, [2, 2]),
            helper.make_tensor_value_info("w", TensorProto.FLOAT, [2, 2]),
        ],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 2])],
    )
    base_weights = {"w": torch.from_numpy(w_np)}
    recipe_table: dict[str, WeightRecipe] = {}
    cand = _build_whole_site_precision_candidate(
        src_graph,
        precision="fp16",
        base_weights=base_weights,
        recipe_table=recipe_table,
        site_recipes={},
        site_id="s0",
        cand_idx=1,
        act_input_names=["a", "bias_undef"],
        weight_names_set={"w"},
    )
    assert cand is not None
    add_node = next(n for n in cand.node if n.op_type == "Add")
    cast_outputs = {n.output[0] for n in cand.node if n.op_type == "Cast"}
    assert add_node.input[1] in cast_outputs

    src_graph.input[1].type.tensor_type.elem_type = TensorProto.FLOAT
    cand.input[1].type.tensor_type.elem_type = TensorProto.FLOAT
    mat_model = _wrap_as_ponnx_and_materialize(
        src_graph, cand, base_weights=base_weights, recipe_table=recipe_table
    )
    a_np = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    b_np = np.array([[0.5, -0.5], [1.0, -1.0]], dtype=np.float32)
    sess = ort.InferenceSession(mat_model.SerializeToString(), providers=["CPUExecutionProvider"])
    got = sess.run(None, {"a": a_np, "bias_undef": b_np})[0]
    np.testing.assert_allclose(got, (a_np @ w_np) + b_np, rtol=1e-2, atol=1e-2)


def test_shared_fp32_constant_resize_and_concat_casts_only_concat_input() -> None:
    scales_tensor = numpy_helper.from_array(np.array([1.0, 1.0], dtype=np.float32), name="scales_val")
    src_graph = helper.make_graph(
        [
            helper.make_node("Constant", [], ["scales_c"], value=scales_tensor),
            helper.make_node("Resize", ["x", "", "scales_c"], ["rs_out"], name="/enc/Resize"),
            helper.make_node("MatMul", ["x", "w"], ["mm_out"], name="/enc/MatMul"),
            helper.make_node("Concat", ["scales_c", "rs_out"], ["c_out"], name="/enc/Concat", axis=-1),
            helper.make_node("Add", ["mm_out", "c_out"], ["y"], name="/enc/Add"),
        ],
        "g",
        [
            helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2]),
            helper.make_tensor_value_info("w", TensorProto.FLOAT, [2, 4]),
        ],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
    )
    cand = _build_whole_site_precision_candidate(
        src_graph,
        precision="fp16",
        base_weights={"w": torch.ones((2, 4), dtype=torch.float32)},
        recipe_table={},
        site_recipes={},
        site_id="s0",
        cand_idx=1,
        act_input_names=["x"],
        weight_names_set={"w"},
    )
    assert cand is not None
    const_node = next(n for n in cand.node if n.op_type == "Constant")
    value_attr = next(attr for attr in const_node.attribute if attr.name == "value")
    assert value_attr.t.data_type == TensorProto.FLOAT

    resize_node = next(n for n in cand.node if n.op_type == "Resize")
    assert resize_node.input[2] == "scales_c"

    concat_node = next(n for n in cand.node if n.op_type == "Concat")
    assert concat_node.input[0] != "scales_c"
    cast_node = next(n for n in cand.node if n.op_type == "Cast" and n.output[0] == concat_node.input[0])
    assert cast_node.input[0] == "scales_c"
    assert any(attr.name == "to" and attr.i == TensorProto.FLOAT16 for attr in cast_node.attribute)


def test_int64_concat_remains_int64_and_is_not_cast_to_fp16() -> None:
    c_int64 = numpy_helper.from_array(np.array([1], dtype=np.int64), name="c_i64")
    src_graph = helper.make_graph(
        [
            helper.make_node("MatMul", ["x", "w"], ["y"], name="/enc/MatMul"),
            helper.make_node("Constant", [], ["c_i64_out"], value=c_int64),
            helper.make_node("Concat", ["idx_undef", "c_i64_out"], ["idx_cat"], name="/enc/IdxConcat", axis=0),
            helper.make_node("Concat", ["idx_a", "idx_b"], ["idx_cat_typed"], name="/enc/IdxConcat2", axis=0),
            helper.make_node("Concat", ["idx_undef2", "w_i64"], ["idx_cat_w"], name="/enc/IdxConcat3", axis=0),
        ],
        "g",
        [
            helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 2]),
            helper.make_tensor_value_info("w", TensorProto.FLOAT, [2, 2]),
            helper.make_tensor_value_info("idx_undef", TensorProto.UNDEFINED, [1]),
            helper.make_tensor_value_info("idx_a", TensorProto.INT64, [1]),
            helper.make_tensor_value_info("idx_b", TensorProto.INT64, [1]),
            helper.make_tensor_value_info("idx_undef2", TensorProto.UNDEFINED, [1]),
            helper.make_tensor_value_info("w_i64", TensorProto.INT64, [1]),
        ],
        [
            helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 2]),
            helper.make_tensor_value_info("idx_cat", TensorProto.INT64, [2]),
            helper.make_tensor_value_info("idx_cat_typed", TensorProto.INT64, [2]),
            helper.make_tensor_value_info("idx_cat_w", TensorProto.INT64, [2]),
        ],
    )
    cand = _build_whole_site_precision_candidate(
        src_graph,
        precision="fp16",
        base_weights={
            "w": torch.ones((2, 2), dtype=torch.float32),
            "w_i64": torch.tensor([2], dtype=torch.int64),
        },
        recipe_table={},
        site_recipes={},
        site_id="s0",
        cand_idx=1,
        act_input_names=["x", "idx_undef", "idx_a", "idx_b", "idx_undef2"],
        weight_names_set={"w", "w_i64"},
    )
    assert cand is not None
    cast_inputs = {n.input[0] for n in cand.node if n.op_type == "Cast"}
    for int_name in ("idx_undef", "idx_a", "idx_b", "idx_undef2", "w_i64", "c_i64_out"):
        assert int_name not in cast_inputs
