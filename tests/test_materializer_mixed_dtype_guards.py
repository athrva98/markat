# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for mixed-dtype guards in materializer cast elision (SegFormer & ResNet)."""

from __future__ import annotations

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort

from markat.ponnx.materializer import _eliminate_redundant_cast_pairs


def _finalize_model(graph: onnx.GraphProto) -> onnx.ModelProto:
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 10
    onnx.checker.check_model(model)
    return model


def test_exit_cast_with_fp32_input_is_not_bypassed_into_fp16_matmul() -> None:
    """SegFormer pattern: Cast(fp32 -> fp32) named *_exit_cast_fp16_to_fp32 must not feed MatMul(fp16)."""
    x_vi = helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 4])
    y_vi = helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 4])
    w_fp16 = numpy_helper.from_array(
        np.eye(4, dtype=np.float16), name="w_fp16"
    )
    nodes = [
        helper.make_node("Identity", ["x"], ["transpose_src"], name="upstream_fp32"),
        helper.make_node(
            "Cast",
            ["transpose_src"],
            ["transpose_64"],
            name="site_0041_c1_out_exit_cast_fp16_to_fp32",
            to=TensorProto.FLOAT,
        ),
        helper.make_node(
            "Cast",
            ["transpose_64"],
            ["in_fp16"],
            name="site_0042_c1_in_entry_cast_fp32_to_fp16",
            to=TensorProto.FLOAT16,
        ),
        helper.make_node("Transpose", ["w_fp16"], ["w_t_fp16"], name="transpose_w", perm=[1, 0]),
        helper.make_node("MatMul", ["in_fp16", "w_t_fp16"], ["mm_fp16"], name="matmul_fp16"),
        helper.make_node(
            "Cast",
            ["mm_fp16"],
            ["y"],
            name="site_0042_c1_out_exit_cast_fp16_to_fp32",
            to=TensorProto.FLOAT,
        ),
    ]
    graph = helper.make_graph(nodes, "segformer_guard", [x_vi], [y_vi], initializer=[w_fp16])

    _eliminate_redundant_cast_pairs(graph)
    model = _finalize_model(graph)

    sess = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    x = np.arange(8, dtype=np.float32).reshape(2, 4)
    out = sess.run(None, {"x": x})[0]
    np.testing.assert_allclose(out, x, rtol=1e-3, atol=1e-3)


def test_pass_b_drops_residual_add_when_forked_relu_producer_is_dropped() -> None:
    """ResNet-50 pattern: Relu forks to FP32 consumer and Add; Add must stay FP32 without mismatch."""
    x_vi = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])
    y_main_vi = helper.make_tensor_value_info("y_main", TensorProto.FLOAT, [1, 4])
    y_skip_vi = helper.make_tensor_value_info("y_skip", TensorProto.FLOAT, [1, 4])

    nodes = [
        # Left branch: FP16 producer exiting to FP32
        helper.make_node(
            "Cast", ["x"], ["x_fp16"], name="bn_entry_cast_fp32_to_fp16", to=TensorProto.FLOAT16
        ),
        helper.make_node("Relu", ["x_fp16"], ["bn_out_fp16"], name="bn_relu_fp16"),
        helper.make_node(
            "Cast",
            ["bn_out_fp16"],
            ["batch_norm_10"],
            name="site_bn_c1_out_exit_cast_fp16_to_fp32",
            to=TensorProto.FLOAT,
        ),
        # Forked producer: Relu fed by an FP16 exit cast, consumed by BOTH
        # inline Add and an FP32 output path (so Relu must be dropped in Pass B).
        helper.make_node("Relu", ["batch_norm_10"], ["relu_6"], name="relu_fork"),
        helper.make_node("Identity", ["relu_6"], ["y_skip"], name="fp32_branch_consumer"),
        # Inline residual Add whose output goes to an FP16 entry cast.
        helper.make_node(
            "Add", ["batch_norm_10", "relu_6"], ["add__2"], name="site_0015_inline_n0"
        ),
        helper.make_node(
            "Cast",
            ["add__2"],
            ["add_fp16"],
            name="site_next_c1_in_entry_cast_fp32_to_fp16",
            to=TensorProto.FLOAT16,
        ),
        helper.make_node("Relu", ["add_fp16"], ["after_fp16"], name="after_relu_fp16"),
        helper.make_node(
            "Cast",
            ["after_fp16"],
            ["y_main"],
            name="site_next_c1_out_exit_cast_fp16_to_fp32",
            to=TensorProto.FLOAT,
        ),
    ]
    graph = helper.make_graph(nodes, "resnet_guard", [x_vi], [y_main_vi, y_skip_vi])

    _eliminate_redundant_cast_pairs(graph)
    model = _finalize_model(graph)

    sess = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    x = np.array([[-1.0, 2.0, 3.0, -4.0]], dtype=np.float32)
    y_main, y_skip = sess.run(None, {"x": x})
    expected = np.maximum(x, 0.0)
    np.testing.assert_allclose(y_skip, expected, rtol=1e-3, atol=1e-3)
    np.testing.assert_allclose(y_main, expected + expected, rtol=1e-3, atol=1e-3)


def test_real_fp16_constant_and_exit_cast_still_elide() -> None:
    """Happy path: genuine FLOAT16 Constant -> exit cast -> entry cast is still elided."""
    x_vi = helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 2])
    y_vi = helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 2])
    c_val = numpy_helper.from_array(np.ones((2, 2), dtype=np.float16), name="c_fp16")
    nodes = [
        helper.make_node("Constant", [], ["c_out"], name="const_fp16", value=c_val),
        helper.make_node(
            "Cast",
            ["c_out"],
            ["c_fp32"],
            name="site_a_c1_out_exit_cast_fp16_to_fp32",
            to=TensorProto.FLOAT,
        ),
        helper.make_node(
            "Cast",
            ["c_fp32"],
            ["c_back_fp16"],
            name="site_b_c1_in_entry_cast_fp32_to_fp16",
            to=TensorProto.FLOAT16,
        ),
        helper.make_node(
            "Cast", ["x"], ["x_fp16"], name="x_entry_cast_fp32_to_fp16", to=TensorProto.FLOAT16
        ),
        helper.make_node("Add", ["x_fp16", "c_back_fp16"], ["sum_fp16"], name="add_fp16"),
        helper.make_node(
            "Cast",
            ["sum_fp16"],
            ["y"],
            name="site_b_c1_out_exit_cast_fp16_to_fp32",
            to=TensorProto.FLOAT,
        ),
    ]
    graph = helper.make_graph(nodes, "const_fp16_elide", [x_vi], [y_vi])

    removed = _eliminate_redundant_cast_pairs(graph)
    model = _finalize_model(graph)

    assert removed == 1
    assert not any(n.name == "site_a_c1_out_exit_cast_fp16_to_fp32" for n in model.graph.node)
    sess = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    x = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    out = sess.run(None, {"x": x})[0]
    np.testing.assert_allclose(out, x + 1.0, rtol=1e-3, atol=1e-3)
