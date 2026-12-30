from __future__ import annotations

import os
import tempfile
from collections import Counter

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn

from markat.ponnx import export_ponnx
from markat.ponnx.materializer import materialize_onnx
from markat.ponnx.schema import CHOICE_SITE_OP


class _MiniStage(nn.Module):
    def __init__(self, c: int = 32) -> None:
        super().__init__()
        self.c1 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(c)
        self.act = nn.ReLU()
        self.c2 = nn.Conv2d(c, c, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(c)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.bn2(self.c2(self.act(self.bn1(self.c1(x)))))


class _MiniStagedCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Conv2d(3, 32, 3, padding=1, bias=False)
        self.s1 = _MiniStage(32)
        self.p1 = nn.AvgPool2d(2)
        self.s2 = _MiniStage(32)
        self.p2 = nn.AvgPool2d(2)
        self.s3 = _MiniStage(32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.s1(self.stem(x))
        x = self.p1(x)
        x = self.s2(x)
        x = self.p2(x)
        return self.s3(x)


def _ort_opt_graph_and_counts(
    model: onnx.ModelProto, td: str, name: str
) -> tuple[onnx.ModelProto, Counter[str]]:
    opt_p = os.path.join(td, f"{name}_opt.onnx")
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.optimized_model_filepath = opt_p
    ort.InferenceSession(model.SerializeToString(), so, providers=["CPUExecutionProvider"])
    opt_model = onnx.load(opt_p)
    return opt_model, Counter(n.op_type for n in opt_model.graph.node)


def test_cast_push_through_eliminates_interior_casts_and_preserves_ort_fusion() -> None:
    torch.manual_seed(0)
    model = _MiniStagedCNN().eval()
    x = torch.randn(1, 3, 28, 28)
    with torch.no_grad():
        ref = model(x).numpy()

    ponnx, _ = export_ponnx(model, (x,), enable_precision_choices=True, precision_choices=("fp16",))
    base_c: dict[str, int] = {}
    last_c: dict[str, int] = {}
    for n in ponnx.graph.node:
        if n.op_type == CHOICE_SITE_OP:
            gid = next(a.s.decode() for a in n.attribute if a.name == "choice_group_id")
            cands = next(a.graphs for a in n.attribute if a.name == "candidates")
            base_c[gid] = 0
            last_c[gid] = len(cands) - 1

    m_base, _ = materialize_onnx(ponnx, base_c)
    m_fp16, _ = materialize_onnx(ponnx, last_c)

    # Materialized FP16 must only have boundary entry + exit Casts (no interior Cast walls).
    fp16_casts = sum(1 for n in m_fp16.graph.node if n.op_type == "Cast")
    assert fp16_casts == 2

    # Executed-form assertion directly on Markat's unmodified emitted opset-19 FP16 artifact:
    # materialize_onnx upgrades opset 18 -> 19 when FP16 tensors and Relu coexist so ORT CPU
    # keeps all 7 Conv+Relu fused in com.microsoft.nchwc with zero Relu/Max inlining.
    # Runtimes whose NchwcTransformer also lowers FP16 AveragePool to com.microsoft.nchwc
    # (e.g., ORT 1.32.0) emit 0 ReorderInput, 1 ReorderOutput, 0 Add, and 1 Cast (+1 node);
    # runtimes keeping FP16 AveragePool in default domain "" (e.g., ORT 1.23.2, 1.24.3)
    # emit ReorderOutput -> AveragePool -> ReorderInput and unfused residual Add (+7 nodes).
    base_opsets = [imp.version for imp in m_base.opset_import if imp.domain in ("", "ai.onnx")]
    fp16_opsets = [imp.version for imp in m_fp16.opset_import if imp.domain in ("", "ai.onnx")]
    assert base_opsets == [18]
    assert fp16_opsets == [19]
    with tempfile.TemporaryDirectory() as td:
        _, base_ops = _ort_opt_graph_and_counts(m_base, td, "base")
        fp16_opt, fp16_ops = _ort_opt_graph_and_counts(m_fp16, td, "fp16")
        assert set(fp16_ops) <= {
            "Conv",
            "AveragePool",
            "ReorderInput",
            "ReorderOutput",
            "Add",
            "Cast",
        }
        assert fp16_ops["Conv"] == base_ops["Conv"] == 7
        assert (
            sum(
                1
                for n in fp16_opt.graph.node
                if n.op_type == "Conv" and n.domain == "com.microsoft.nchwc"
            )
            == 7
        )
        assert fp16_ops["AveragePool"] == base_ops["AveragePool"] == 2
        assert fp16_ops["Relu"] == 0
        assert fp16_ops["Max"] == 0
        assert fp16_ops["Cast"] <= 2
        nchwc_pools = sum(
            1
            for n in fp16_opt.graph.node
            if n.op_type == "AveragePool" and n.domain == "com.microsoft.nchwc"
        )
        if nchwc_pools == 2:
            assert fp16_ops["ReorderInput"] == 0
            assert fp16_ops["ReorderOutput"] == 1
            assert fp16_ops["Add"] == 0
            assert sum(fp16_ops.values()) <= sum(base_ops.values()) + 2
        else:
            assert fp16_ops["ReorderInput"] <= 2
            assert fp16_ops["ReorderOutput"] <= 3
            assert fp16_ops["Add"] <= 2
            assert sum(fp16_ops.values()) <= sum(base_ops.values()) + 7

    sess = ort.InferenceSession(m_fp16.SerializeToString(), providers=["CPUExecutionProvider"])
    got = sess.run(None, {sess.get_inputs()[0].name: x.numpy()})[0]
    assert float(np.max(np.abs(got - ref))) < 5e-2


def test_pad_with_constant_value_and_clip_with_bounds_not_mismatched() -> None:
    from onnx import TensorProto, helper, numpy_helper
    from markat.ponnx.materializer import _eliminate_redundant_cast_pairs

    g = helper.make_graph(
        [
            helper.make_node("Cast", ["x"], ["x_fp32"], name="a_exit_cast_fp16_to_fp32", to=TensorProto.FLOAT),
            helper.make_node("Pad", ["x_fp32", "pads", "cval"], ["p"], mode="constant"),
            helper.make_node("Clip", ["p", "lo", "hi"], ["c"]),
            helper.make_node("Cast", ["c"], ["y"], name="b_entry_cast_fp32_to_fp16", to=TensorProto.FLOAT16),
        ],
        "g",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT16, [1, 1, 2, 2])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT16, [1, 1, 4, 4])],
        [
            numpy_helper.from_array(np.array([0, 0, 1, 1, 0, 0, 1, 1], dtype=np.int64), "pads"),
            numpy_helper.from_array(np.array(0.0, dtype=np.float32), "cval"),
            numpy_helper.from_array(np.array(0.0, dtype=np.float32), "lo"),
            numpy_helper.from_array(np.array(6.0, dtype=np.float32), "hi"),
        ],
    )
    removed = _eliminate_redundant_cast_pairs(g)
    assert removed == 0
    m = onnx.helper.make_model(g, opset_imports=[helper.make_opsetid("", 18)], ir_version=10)
    ort.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"])
