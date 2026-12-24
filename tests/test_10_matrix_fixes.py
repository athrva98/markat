# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for bugs caught by the 32-model 1.0.0 matrix (#735)."""

from __future__ import annotations

import numpy as np
import onnx
from onnx import TensorProto, helper
import torch
import torch.nn as nn

from markat.ponnx.exporter import export_ponnx
from markat.ponnx.materializer import _eliminate_redundant_cast_pairs


def test_timm_linear_subclass_exports_in_ponnx() -> None:
    # Simulate timm.layers.linear.Linear subclass module path.
    FakeTimmLinear = type("Linear", (nn.Linear,), {"__module__": "timm.layers.linear"})

    class _Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc = FakeTimmLinear(8, 4)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.fc(x)

    m = _Model().eval()
    x = torch.randn(1, 8)
    ponnx, rep = export_ponnx(m, (x,), enable_precision_choices=True, precision_choices=("fp32", "fp16"))
    assert rep.choice_site_count >= 1
    assert ponnx.graph.node


def test_low_prec_tensors_does_not_propagate_through_mixed_conv_or_layernorm() -> None:
    x_vi = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4, 4, 4])
    y_vi = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4, 4, 4])
    w_fp16 = helper.make_tensor(
        "w", TensorProto.FLOAT16, [4, 4, 1, 1], np.ones((4, 4, 1, 1), dtype=np.float16).tobytes(), raw=True
    )
    scale_fp16 = helper.make_tensor(
        "s", TensorProto.FLOAT16, [4], np.ones(4, dtype=np.float16).tobytes(), raw=True
    )
    bias_fp16 = helper.make_tensor(
        "b", TensorProto.FLOAT16, [4], np.zeros(4, dtype=np.float16).tobytes(), raw=True
    )
    g = helper.make_graph(
        [
            helper.make_node("Conv", ["x", "w"], ["c_out"], name="mixed_conv"),
            helper.make_node("Cast", ["c_out"], ["c_fp32"], name="c_exit", to=TensorProto.FLOAT),
            helper.make_node("LayerNormalization", ["c_fp32", "s", "b"], ["ln_out"], name="mixed_ln", axis=1),
            helper.make_node("Cast", ["ln_out"], ["y"], name="ln_exit", to=TensorProto.FLOAT),
        ],
        "mixed_graph",
        [x_vi],
        [y_vi],
        [w_fp16, scale_fp16, bias_fp16],
    )
    removed = _eliminate_redundant_cast_pairs(g)
    # Neither mixed Conv nor mixed LayerNormalization should have exit casts stripped.
    assert removed == 0
    assert len(g.node) == 4
