# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Regression test: low_prec_tensors must not misclassify mixed-dtype MatMul outputs."""

from __future__ import annotations

import numpy as np
import onnxruntime as ort
from onnx import TensorProto, helper

from markat.ponnx.materializer import _eliminate_redundant_cast_pairs


def test_mixed_dtype_matmul_output_does_not_drop_required_cast() -> None:
    x_val = np.array([[1.0, 2.0]], dtype=np.float32)
    w_val = np.array([[1.0], [2.0]], dtype=np.float32)
    nodes = [
        helper.make_node("Cast", ["x"], ["x_h"], name="s0_entry_cast_fp32_to_fp16", to=TensorProto.FLOAT16),
        # Deliberately mixed-type producer (e.g. from external graph): x_h (fp16) + w (fp32)
        helper.make_node("MatMul", ["x_h", "w"], ["mm_f"], name="mixed_mm"),
        helper.make_node("Cast", ["mm_f"], ["mm_fp32"], name="mm_exit", to=TensorProto.FLOAT),
        helper.make_node("Cast", ["mm_fp32"], ["mm_h2"], name="s1_entry_cast_fp32_to_fp16", to=TensorProto.FLOAT16),
        helper.make_node("Cast", ["mm_h2"], ["y"], name="s1_exit_cast_fp16_to_fp32", to=TensorProto.FLOAT),
    ]
    graph = helper.make_graph(
        nodes,
        "g",
        [
            helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2]),
            helper.make_tensor_value_info("w", TensorProto.FLOAT, [2, 1]),
        ],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 1])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 10
    removed = _eliminate_redundant_cast_pairs(model.graph)
    assert removed == 0
    # Cast(mm_f -> fp32) and Cast(mm_fp32 -> fp16) must stay intact.
    assert len([n for n in model.graph.node if n.op_type == "Cast"]) == 4


def test_matching_fp16_matmul_still_cancels_redundant_cast_pair() -> None:
    x_val = np.array([[1.0, 2.0]], dtype=np.float32)
    w_val = np.array([[1.0], [2.0]], dtype=np.float32)
    nodes = [
        helper.make_node("Cast", ["x"], ["x_h"], name="s0_entry_cast_fp32_to_fp16", to=TensorProto.FLOAT16),
        helper.make_node("Cast", ["w"], ["w_h"], name="s0w_entry_cast_fp32_to_fp16", to=TensorProto.FLOAT16),
        helper.make_node("MatMul", ["x_h", "w_h"], ["mm_h"], name="fp16_mm"),
        helper.make_node("Cast", ["mm_h"], ["mm_fp32"], name="mm_exit", to=TensorProto.FLOAT),
        helper.make_node("Cast", ["mm_fp32"], ["mm_h2"], name="s1_entry_cast_fp32_to_fp16", to=TensorProto.FLOAT16),
        helper.make_node("Cast", ["mm_h2"], ["y"], name="s1_exit_cast_fp16_to_fp32", to=TensorProto.FLOAT),
    ]
    graph = helper.make_graph(
        nodes,
        "g",
        [
            helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2]),
            helper.make_tensor_value_info("w", TensorProto.FLOAT, [2, 1]),
        ],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 1])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 10
    removed = _eliminate_redundant_cast_pairs(model.graph)
    assert removed >= 1
    assert len([n for n in model.graph.node if n.op_type == "Cast"]) == 3
    sess = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    out = sess.run(None, {"x": x_val, "w": w_val})[0]
    assert np.allclose(out, np.array([[5.0]], dtype=np.float32))
