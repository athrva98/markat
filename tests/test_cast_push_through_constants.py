# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for pushing reduced precision across Div/Resize/Softmax,
FP32 initializer operands, and unnamed matching Cast consumers."""

from __future__ import annotations

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

from markat.ponnx.materializer import _eliminate_redundant_cast_pairs


def test_cast_push_through_mul_and_div_with_fp32_initializer() -> None:
    x_val = np.array([1.0, 2.0, 4.0, 8.0], dtype=np.float32)
    scale_init = numpy_helper.from_array(np.array([2.0, 2.0, 2.0, 2.0], dtype=np.float32), name="scale")
    div_init = numpy_helper.from_array(np.array([4.0, 4.0, 4.0, 4.0], dtype=np.float32), name="denom")
    nodes = [
        helper.make_node("Cast", ["x"], ["x_h"], name="s0_entry_cast_fp32_to_fp16", to=TensorProto.FLOAT16),
        helper.make_node("Cast", ["x_h"], ["x_f"], name="s0_exit_cast_fp16_to_fp32", to=TensorProto.FLOAT),
        helper.make_node("Mul", ["x_f", "scale"], ["m_f"], name="mul_scale"),
        helper.make_node("Div", ["m_f", "denom"], ["d_f"], name="div_denom"),
        helper.make_node("Cast", ["d_f"], ["d_h"], name="s1_entry_cast_fp32_to_fp16", to=TensorProto.FLOAT16),
        helper.make_node("Cast", ["d_h"], ["y"], name="s1_exit_cast_fp16_to_fp32", to=TensorProto.FLOAT),
    ]
    graph = helper.make_graph(
        nodes,
        "g",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [4])],
        [scale_init, div_init],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 10
    sess_before = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    ref = sess_before.run(None, {"x": x_val})[0]

    removed = _eliminate_redundant_cast_pairs(model.graph)
    assert removed >= 1
    cast_nodes = [n for n in model.graph.node if n.op_type == "Cast"]
    assert len(cast_nodes) == 2
    # Original FP32 initializers must remain untouched.
    init_dtypes = {i.name: i.data_type for i in model.graph.initializer}
    assert init_dtypes["scale"] == TensorProto.FLOAT
    assert init_dtypes["denom"] == TensorProto.FLOAT
    assert init_dtypes["scale_cast_fp16"] == TensorProto.FLOAT16
    assert init_dtypes["denom_cast_fp16"] == TensorProto.FLOAT16

    sess_after = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    got = sess_after.run(None, {"x": x_val})[0]
    assert np.allclose(got, ref, rtol=1e-2, atol=1e-2)


def test_cast_cancellation_bypasses_unnamed_matching_cast_consumer() -> None:
    x_val = np.array([1.5, -2.5, 3.0, 0.25], dtype=np.float32)
    nodes = [
        helper.make_node("Cast", ["x"], ["x_h"], name="s0_entry_cast_fp32_to_fp16", to=TensorProto.FLOAT16),
        helper.make_node("Cast", ["x_h"], ["x_f"], name="s0_exit_cast_fp16_to_fp32", to=TensorProto.FLOAT),
        helper.make_node("Cast", ["x_f"], ["x_h2"], name="unnamed_cast_to_fp16", to=TensorProto.FLOAT16),
        helper.make_node("Cast", ["x_h2"], ["y"], name="s1_exit_cast_fp16_to_fp32", to=TensorProto.FLOAT),
    ]
    graph = helper.make_graph(
        nodes,
        "g",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [4])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 10
    removed = _eliminate_redundant_cast_pairs(model.graph)
    assert removed >= 1
    assert len([n for n in model.graph.node if n.op_type == "Cast"]) == 2
    sess = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    got = sess.run(None, {"x": x_val})[0]
    assert np.allclose(got, x_val)


def test_cast_push_through_softmax_and_bfloat16_initializer() -> None:
    b_init = numpy_helper.from_array(np.array([0.5, -0.5], dtype=np.float32), name="bias")
    nodes = [
        helper.make_node("Cast", ["x"], ["x_b"], name="s0_entry_cast_fp32_to_bf16", to=TensorProto.BFLOAT16),
        helper.make_node("Cast", ["x_b"], ["x_f"], name="s0_exit_cast_bf16_to_fp32", to=TensorProto.FLOAT),
        helper.make_node("Add", ["x_f", "bias"], ["a_f"], name="add_b"),
        helper.make_node("Softmax", ["a_f"], ["s_f"], name="sm", axis=-1),
        helper.make_node("Cast", ["s_f"], ["s_b"], name="s1_entry_cast_fp32_to_bf16", to=TensorProto.BFLOAT16),
        helper.make_node("Cast", ["s_b"], ["y"], name="s1_exit_cast_bf16_to_fp32", to=TensorProto.FLOAT),
    ]
    graph = helper.make_graph(
        nodes,
        "g",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2])],
        [b_init],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 10
    removed = _eliminate_redundant_cast_pairs(model.graph)
    assert removed >= 1
    init_dtypes = {i.name: i.data_type for i in model.graph.initializer}
    assert init_dtypes["bias"] == TensorProto.FLOAT
    assert init_dtypes["bias_cast_bf16"] == TensorProto.BFLOAT16
    assert len([n for n in model.graph.node if n.op_type == "Cast"]) == 2


def test_export_ponnx_handles_f_linear_with_weight_kwarg() -> None:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    from markat.ponnx.exporter import export_ponnx

    class KwargLinear(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.randn(8, 8))
            self.b = nn.Parameter(torch.randn(8))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return F.linear(x, weight=self.w, bias=self.b)

    m = KwargLinear().eval()
    x = torch.randn(1, 4, 8)
    ponnx, rep = export_ponnx(m, (x,), enable_precision_choices=True, precision_choices=("fp32", "fp16"))
    assert ponnx.graph.node
    assert rep.choice_site_count >= 0


def test_export_ponnx_preserves_batchnorm_subclass_activation() -> None:
    import torch
    import torch.nn as nn

    from markat.ponnx.exporter import export_ponnx
    from markat.ponnx.materializer import materialize_onnx

    class BatchNormWithRelu(nn.BatchNorm2d):
        def __init__(self, num_features: int) -> None:
            super().__init__(num_features)
            self.act = nn.ReLU()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.act(super().forward(x))

    class Net(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv2d(3, 8, 3, padding=1, bias=False)
            self.bn = BatchNormWithRelu(8)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.bn(self.conv(x))

    torch.manual_seed(0)
    m = Net().eval()
    x = torch.randn(1, 3, 8, 8)
    with torch.no_grad():
        ref = m(x).numpy()
    ponnx, _ = export_ponnx(m, (x,), enable_precision_choices=True, precision_choices=("fp32", "fp16"))
    base = {
        next(a.s.decode() for a in n.attribute if a.name == "choice_group_id"): 0
        for n in ponnx.graph.node
        if n.op_type == "ChoiceSite"
    }
    proto, _ = materialize_onnx(ponnx, base, validate_input=False, check_model=False)
    sess = ort.InferenceSession(proto.SerializeToString(), providers=["CPUExecutionProvider"])
    got = sess.run(None, {sess.get_inputs()[0].name: x.numpy()})[0]
    assert np.allclose(got, ref, rtol=1e-5, atol=1e-5)
