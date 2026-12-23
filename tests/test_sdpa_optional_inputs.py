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


def test_bind_optional_sdpa_placeholders_removes_extra_graph_inputs() -> None:
    from markat.ponnx.exporter import _bind_optional_sdpa_placeholders

    g = fx.Graph()
    x = g.placeholder("x")
    attn_mask = g.placeholder("attn_mask")
    is_causal = g.placeholder("is_causal")
    out = g.call_function(
        F.scaled_dot_product_attention,
        (x, x, x),
        {"attn_mask": attn_mask, "is_causal": is_causal},
    )
    g.output(out)
    gm = fx.GraphModule(torch.nn.Module(), g)
    q = torch.randn(1, 2, 4, 8)
    x.meta["markat_shape"] = tuple(q.shape)

    _bind_optional_sdpa_placeholders(gm, (q,))
    ph_names = [n.name for n in gm.graph.nodes if n.op == "placeholder"]
    assert ph_names == ["x"]
    sdpa_nodes = [
        n for n in gm.graph.nodes if n.op == "call_function" and n.target is F.scaled_dot_product_attention
    ]
    assert len(sdpa_nodes) == 1
    assert sdpa_nodes[0].kwargs["attn_mask"] is None
    assert sdpa_nodes[0].kwargs["is_causal"] is False
