from __future__ import annotations

import torch
import torch.fx as fx
import torch.nn.functional as F
import onnx

from markat.ponnx.exporter import _export_subgraph_to_onnx


class _OptionalSDPAModel(torch.nn.Module):
    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
    ) -> torch.Tensor:
        return F.scaled_dot_product_attention(q, k, v, None, is_causal=False)


def test_export_subgraph_handles_sdpa_without_extra_inputs() -> None:
    model = _OptionalSDPAModel().eval()
    gm = fx.symbolic_trace(model)
    q = torch.randn(1, 2, 4, 8)
    k = torch.randn(1, 2, 4, 8)
    v = torch.randn(1, 2, 4, 8)

    graph = _export_subgraph_to_onnx(
        gm,
        act_names=("q", "k", "v"),
        weight_names=(),
        act_examples=(q, k, v),
        weight_examples=(),
        opset_version=18,
        prefix="sdpa_test",
    )
    assert isinstance(graph, onnx.GraphProto)
    input_names = [vi.name for vi in graph.input]
    assert input_names == ["sdpa_test_in_0", "sdpa_test_in_1", "sdpa_test_in_2"]
    assert "attn_mask" not in input_names
    assert "is_causal" not in input_names
