from __future__ import annotations

import numpy as np
import onnxruntime as ort
import torch
from onnx import TensorProto, helper, numpy_helper

from markat.benchmark.oracle import _lower_unsupported_ops_for_jaxort


def test_lower_zero_pad_to_identity_and_strip_conv_zero_pads() -> None:
    x = np.arange(16, dtype=np.float32).reshape(1, 1, 4, 4)
    pads = np.zeros(8, dtype=np.int64)
    w = np.ones((1, 1, 1, 1), dtype=np.float32)

    graph = helper.make_graph(
        [
            helper.make_node("Pad", ["x", "pads"], ["xp"], mode="constant"),
            helper.make_node("Conv", ["xp", "w"], ["y"], pads=[0, 0, 0, 0]),
        ],
        "g",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 1, 4, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 1, 4, 4])],
        [numpy_helper.from_array(pads, "pads"), numpy_helper.from_array(w, "w")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=10)
    patched = _lower_unsupported_ops_for_jaxort(model)

    ops = [n.op_type for n in patched.graph.node]
    assert ops == ["Identity", "Conv"]
    conv = patched.graph.node[1]
    assert all(a.name != "pads" for a in conv.attribute)
    assert any(a.name == "auto_pad" and a.s == b"VALID" for a in conv.attribute)

    ref = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
    got = ort.InferenceSession(patched.SerializeToString(), providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
    np.testing.assert_allclose(got, ref, atol=1e-6)


def test_lower_conv_mixed_float32_bfloat16_inserts_cast() -> None:
    w_bf16 = torch.ones((2, 2, 1, 1), dtype=torch.bfloat16)
    w_tp = helper.make_tensor(
        name="w",
        data_type=TensorProto.BFLOAT16,
        dims=[2, 2, 1, 1],
        vals=w_bf16.view(torch.uint16).numpy().tobytes(),
        raw=True,
    )
    graph = helper.make_graph(
        [helper.make_node("Conv", ["x", "w"], ["y"])],
        "g",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2, 4, 4])],
        [helper.make_tensor_value_info("y", TensorProto.BFLOAT16, [1, 2, 4, 4])],
        [w_tp],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=10)
    patched = _lower_unsupported_ops_for_jaxort(model)

    assert [n.op_type for n in patched.graph.node] == ["Cast", "Conv"]
    cast_node, conv_node = patched.graph.node
    assert cast_node.attribute[0].i == TensorProto.BFLOAT16
    assert conv_node.input[0] == cast_node.output[0]
