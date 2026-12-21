from __future__ import annotations

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn

from markat.ponnx import export_ponnx
from markat.ponnx.materializer import materialize_onnx


class _QKVProjection(nn.Module):
    def __init__(self, dim: int = 64) -> None:
        super().__init__()
        self.q = nn.Linear(dim, dim, bias=False)
        self.k = nn.Linear(dim, dim, bias=False)
        self.v = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.q(x), self.k(x), self.v(x)


class _GateUpProjection(nn.Module):
    def __init__(self, dim: int = 32, hidden: int = 64) -> None:
        super().__init__()
        self.gate = nn.Linear(dim, hidden, bias=False)
        self.up = nn.Linear(dim, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.gate(x), self.up(x)


class _SingleProjection(nn.Module):
    def __init__(self, dim: int = 32) -> None:
        super().__init__()
        self.proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


def _group_id(proto) -> str:
    node = proto.graph.node[0]
    return next(a.s.decode() for a in node.attribute if a.name == "choice_group_id")


def test_qkv_horizontal_fusion_emits_fused_pareto_candidate() -> None:
    torch.manual_seed(0)
    model = _QKVProjection(64).eval()
    x = torch.randn(2, 16, 64)
    with torch.no_grad():
        ref = [y.numpy() for y in model(x)]

    proto, report = export_ponnx(model, (x,), enable_precision_choices=False)
    assert report.choice_site_count == 1
    assert report.total_candidates == 2

    gid = _group_id(proto)
    base_model, _ = materialize_onnx(proto, {gid: 0})
    fused_model, _ = materialize_onnx(proto, {gid: 1})

    base_ops = [n.op_type for n in base_model.graph.node]
    fused_ops = [n.op_type for n in fused_model.graph.node]
    assert base_ops.count("MatMul") == 3
    assert fused_ops.count("MatMul") == 1
    assert fused_ops.count("Slice") == 3

    for candidate in (base_model, fused_model):
        sess = ort.InferenceSession(candidate.SerializeToString(), providers=["CPUExecutionProvider"])
        got = sess.run(None, {sess.get_inputs()[0].name: x.numpy()})
        max_diff = max(float(np.max(np.abs(a - b))) for a, b in zip(ref, got))
        assert max_diff < 1e-5


def test_gate_up_horizontal_fusion_emits_fused_candidate() -> None:
    torch.manual_seed(1)
    model = _GateUpProjection(32, 64).eval()
    x = torch.randn(1, 8, 32)
    with torch.no_grad():
        ref = [y.numpy() for y in model(x)]

    proto, report = export_ponnx(model, (x,), enable_precision_choices=False)
    assert report.choice_site_count == 1
    assert report.total_candidates == 2

    gid = _group_id(proto)
    fused_model, _ = materialize_onnx(proto, {gid: 1})
    fused_ops = [n.op_type for n in fused_model.graph.node]
    assert fused_ops.count("MatMul") == 1
    assert fused_ops.count("Slice") == 2

    sess = ort.InferenceSession(fused_model.SerializeToString(), providers=["CPUExecutionProvider"])
    got = sess.run(None, {sess.get_inputs()[0].name: x.numpy()})
    max_diff = max(float(np.max(np.abs(a - b))) for a, b in zip(ref, got))
    assert max_diff < 1e-5


def test_single_projection_not_horizontally_fused() -> None:
    torch.manual_seed(2)
    model = _SingleProjection(32).eval()
    x = torch.randn(1, 4, 32)
    _, report = export_ponnx(model, (x,), enable_precision_choices=False)
    assert report.total_candidates <= 1
