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
        attach_weight_recipes(
            ponnx_model, WeightRecipeTable(recipes=recipe_table, version=PONNX_VERSION)
        )
    return materialize_onnx(ponnx_model, {"g0": 1})[0]


def test_scatternd_casts_undefined_data_and_keeps_int64_indices() -> None:
    w_np = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    idx_tensor = numpy_helper.from_array(np.array([[0], [1]], dtype=np.int64), name="idx_val")
    src_graph = helper.make_graph(
        [
            helper.make_node("Constant", [], ["idx_c"], value=idx_tensor),
            helper.make_node("MatMul", ["x", "w"], ["updates"], name="/enc/MatMul"),
            helper.make_node(
                "ScatterND", ["data_undef", "idx_c", "updates"], ["y"], name="/enc/ScatterND"
            ),
        ],
        "g",
        [
            helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 2]),
            helper.make_tensor_value_info("data_undef", TensorProto.UNDEFINED, [2, 2]),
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
        act_input_names=["x", "data_undef"],
        weight_names_set={"w"},
    )
    assert cand is not None

    scatter = next(n for n in cand.node if n.op_type == "ScatterND")
    cast_outputs = {
        n.output[0]
        for n in cand.node
        if n.op_type == "Cast"
        and any(attr.name == "to" and attr.i == TensorProto.FLOAT16 for attr in n.attribute)
    }
    assert scatter.input[0] in cast_outputs
    assert scatter.input[1] == "idx_c"

    src_graph.input[1].type.tensor_type.elem_type = TensorProto.FLOAT
    cand.input[1].type.tensor_type.elem_type = TensorProto.FLOAT
    mat_model = _wrap_as_ponnx_and_materialize(
        src_graph, cand, base_weights=base_weights, recipe_table=recipe_table
    )
    x_np = np.array([[0.5, 1.0], [-1.0, 2.0]], dtype=np.float32)
    data_np = np.zeros((2, 2), dtype=np.float32)
    sess = ort.InferenceSession(mat_model.SerializeToString(), providers=["CPUExecutionProvider"])
    got = sess.run(None, {"x": x_np, "data_undef": data_np})[0]
    np.testing.assert_allclose(got, x_np @ w_np, rtol=1e-2, atol=1e-2)


def test_scatternd_casts_undefined_and_fp32_const_updates_keeps_int64_indices() -> None:
    w_np = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    idx_tensor = numpy_helper.from_array(np.array([[0]], dtype=np.int64), name="idx_val")
    upd_const_tensor = numpy_helper.from_array(np.array([[5.0, 6.0]], dtype=np.float32), name="upd_val")
    src_graph = helper.make_graph(
        [
            helper.make_node("Constant", [], ["idx_c"], value=idx_tensor),
            helper.make_node("Constant", [], ["upd_c"], value=upd_const_tensor),
            # Pin upd_c into keep_fp32_names via Resize scales.
            helper.make_node("Resize", ["x", "", "upd_c"], ["rs_out"], name="/enc/Resize"),
            helper.make_node("MatMul", ["rs_out", "w"], ["mm_out"], name="/enc/MatMul"),
            helper.make_node(
                "ScatterND", ["mm_out", "idx_c", "upd_undef"], ["s1"], name="/enc/ScatterND_undef"
            ),
            helper.make_node(
                "ScatterND", ["s1", "idx_c", "upd_c"], ["y"], name="/enc/ScatterND_const"
            ),
        ],
        "g",
        [
            helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 2]),
            helper.make_tensor_value_info("upd_undef", TensorProto.UNDEFINED, [1, 2]),
            helper.make_tensor_value_info("w", TensorProto.FLOAT, [2, 2]),
        ],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 2])],
    )
    cand = _build_whole_site_precision_candidate(
        src_graph,
        precision="fp16",
        base_weights={"w": torch.from_numpy(w_np)},
        recipe_table={},
        site_recipes={},
        site_id="s0",
        cand_idx=1,
        act_input_names=["x", "upd_undef"],
        weight_names_set={"w"},
    )
    assert cand is not None
    scatters = [n for n in cand.node if n.op_type == "ScatterND"]
    assert len(scatters) == 2
    cast_by_out = {n.output[0]: n for n in cand.node if n.op_type == "Cast"}

    # Undefined updates input cast to fp16; indices untouched.
    assert scatters[0].input[1] == "idx_c"
    assert scatters[0].input[2] in cast_by_out
    assert cast_by_out[scatters[0].input[2]].input[0] == "upd_undef"

    # keep_fp32_names Constant updates input cast to fp16; original Constant stays fp32.
    assert scatters[1].input[1] == "idx_c"
    assert scatters[1].input[2] in cast_by_out
    assert cast_by_out[scatters[1].input[2]].input[0] == "upd_c"
    upd_const_node = next(
        n for n in cand.node if n.op_type == "Constant" and n.output[0] == "upd_c"
    )
    upd_attr = next(attr for attr in upd_const_node.attribute if attr.name == "value")
    assert upd_attr.t.data_type == TensorProto.FLOAT


def test_constant_of_shape_default_and_typed_value_in_fp16_scatternd() -> None:
    shape_t = numpy_helper.from_array(np.array([2, 2], dtype=np.int64), name="shape_val")
    idx_t = numpy_helper.from_array(np.array([[0]], dtype=np.int64), name="idx_val")
    upd_t = numpy_helper.from_array(np.array([[3.0, 4.0]], dtype=np.float32), name="upd_val")
    fp32_val = numpy_helper.from_array(np.array([1.0], dtype=np.float32), name="value")
    i64_val = numpy_helper.from_array(np.array([7], dtype=np.int64), name="value")
    src_graph = helper.make_graph(
        [
            helper.make_node("Constant", [], ["shape_c"], value=shape_t),
            helper.make_node("Constant", [], ["idx_c"], value=idx_t),
            helper.make_node("Constant", [], ["upd_c"], value=upd_t),
            # Default value attribute omitted -> ONNX default FLOAT 0.0.
            helper.make_node("ConstantOfShape", ["shape_c"], ["zeros_default"], name="/enc/COS_def"),
            # Explicit FLOAT value attribute.
            helper.make_node(
                "ConstantOfShape", ["shape_c"], ["ones_fp32"], name="/enc/COS_fp32", value=fp32_val
            ),
            # Explicit INT64 value attribute must remain INT64.
            helper.make_node(
                "ConstantOfShape", ["shape_c"], ["sevens_i64"], name="/enc/COS_i64", value=i64_val
            ),
            helper.make_node("ScatterND", ["zeros_default", "idx_c", "upd_c"], ["s0"]),
            helper.make_node("Add", ["s0", "ones_fp32"], ["s1"]),
            helper.make_node("MatMul", ["x", "w"], ["mm_out"], name="/enc/MatMul"),
            helper.make_node("Add", ["mm_out", "s1"], ["y"], name="/enc/Add"),
        ],
        "g",
        [
            helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 2]),
            helper.make_tensor_value_info("w", TensorProto.FLOAT, [2, 2]),
        ],
        [
            helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 2]),
            helper.make_tensor_value_info("sevens_i64", TensorProto.INT64, [2, 2]),
        ],
    )
    base_weights = {"w": torch.eye(2, dtype=torch.float32)}
    recipe_table: dict[str, WeightRecipe] = {}
    cand = _build_whole_site_precision_candidate(
        src_graph,
        precision="fp16",
        base_weights=base_weights,
        recipe_table=recipe_table,
        site_recipes={},
        site_id="s0",
        cand_idx=1,
        act_input_names=["x"],
        weight_names_set={"w"},
    )
    assert cand is not None

    cos_nodes = {n.output[0]: n for n in cand.node if n.op_type == "ConstantOfShape"}
    def_attr = next(a for a in cos_nodes["zeros_default"].attribute if a.name == "value")
    fp32_attr = next(a for a in cos_nodes["ones_fp32"].attribute if a.name == "value")
    i64_attr = next(a for a in cos_nodes["sevens_i64"].attribute if a.name == "value")
    assert def_attr.t.data_type == TensorProto.FLOAT16
    assert fp32_attr.t.data_type == TensorProto.FLOAT16
    assert i64_attr.t.data_type == TensorProto.INT64

    mat_model = _wrap_as_ponnx_and_materialize(
        src_graph, cand, base_weights=base_weights, recipe_table=recipe_table
    )
    x_np = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    sess = ort.InferenceSession(mat_model.SerializeToString(), providers=["CPUExecutionProvider"])
    got_y, got_i64 = sess.run(None, {"x": x_np})
    expected_y = x_np + np.array([[4.0, 5.0], [1.0, 1.0]], dtype=np.float32)
    np.testing.assert_allclose(got_y, expected_y, rtol=1e-2, atol=1e-2)
    np.testing.assert_array_equal(got_i64, np.full((2, 2), 7, dtype=np.int64))


def test_scatternd_int64_data_and_updates_not_cast_to_fp16() -> None:
    idx_t = numpy_helper.from_array(np.array([[0]], dtype=np.int64), name="idx_val")
    src_graph = helper.make_graph(
        [
            helper.make_node("MatMul", ["x", "w"], ["y"], name="/enc/MatMul"),
            helper.make_node("Constant", [], ["idx_c"], value=idx_t),
            helper.make_node("ScatterND", ["d_i64", "idx_c", "u_i64"], ["out_i64"]),
        ],
        "g",
        [
            helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 2]),
            helper.make_tensor_value_info("w", TensorProto.FLOAT, [2, 2]),
            helper.make_tensor_value_info("d_i64", TensorProto.INT64, [2]),
            helper.make_tensor_value_info("u_i64", TensorProto.INT64, [1]),
        ],
        [
            helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 2]),
            helper.make_tensor_value_info("out_i64", TensorProto.INT64, [2]),
        ],
    )
    cand = _build_whole_site_precision_candidate(
        src_graph,
        precision="fp16",
        base_weights={"w": torch.eye(2, dtype=torch.float32)},
        recipe_table={},
        site_recipes={},
        site_id="s0",
        cand_idx=1,
        act_input_names=["x", "d_i64", "u_i64"],
        weight_names_set={"w"},
    )
    assert cand is not None
    cast_inputs = {n.input[0] for n in cand.node if n.op_type == "Cast"}
    for int_name in ("d_i64", "idx_c", "u_i64"):
        assert int_name not in cast_inputs
