from __future__ import annotations

import numpy as np
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

from markat.benchmark.oracle import _lower_unsupported_ops_for_jaxort
from markat.ponnx.exporter import _build_whole_site_precision_candidate


def test_precision_candidate_casts_undefined_elem_type_conv_inputs() -> None:
    src_graph = helper.make_graph(
        [helper.make_node("Conv", ["x", "w"], ["y"])],
        "g",
        [
            helper.make_tensor_value_info("x", TensorProto.UNDEFINED, [1, 4, 4, 4]),
            helper.make_tensor_value_info("w", TensorProto.UNDEFINED, [4, 4, 1, 1]),
        ],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4, 4, 4])],
    )
    cand = _build_whole_site_precision_candidate(
        src_graph,
        site_id="s0",
        cand_idx=1,
        precision="fp16",
        act_input_names=["x"],
        weight_names_set={"w"},
        base_weights={},
        recipe_table={},
        site_recipes={},
    )
    assert cand is not None
    conv = next(n for n in cand.node if n.op_type == "Conv")
    cast_outputs = {n.output[0] for n in cand.node if n.op_type == "Cast"}
    assert conv.input[0] in cast_outputs
    assert conv.input[1] in cast_outputs


def test_lower_tile_with_constant_concat_repeats() -> None:
    x = np.array([[1.0, 2.0]], dtype=np.float32)
    r0 = helper.make_tensor("r0", TensorProto.INT64, [1], [2])
    r1 = helper.make_tensor("r1", TensorProto.INT64, [1], [3])

    graph = helper.make_graph(
        [
            helper.make_node("Constant", [], ["c0"], value=r0),
            helper.make_node("Constant", [], ["c1"], value=r1),
            helper.make_node("Concat", ["c0", "c1"], ["reps"], axis=0),
            helper.make_node("Tile", ["x", "reps"], ["y"]),
        ],
        "g",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 6])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=10)
    patched = _lower_unsupported_ops_for_jaxort(model)
    assert all(n.op_type != "Tile" for n in patched.graph.node)

    ref = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
    got = ort.InferenceSession(patched.SerializeToString(), providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
    np.testing.assert_allclose(got, ref, atol=1e-6)
