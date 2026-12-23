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


def test_baseline_subgraph_and_bind_edge_cases() -> None:
    from markat.egraph.choice_partitioner import ChoiceSiteSpec
    from markat.ponnx.exporter import _bind_optional_sdpa_placeholders, _extract_baseline_fx_subgraph

    # _bind_optional_sdpa_placeholders skips unknown names and shaped placeholders
    g = fx.Graph()
    x = g.placeholder("x")
    other = g.placeholder("other")
    am_shaped = g.placeholder("attn_mask")
    am_shaped.meta["markat_shape"] = (1, 2, 4, 4)
    out = g.call_function(F.scaled_dot_product_attention, (x, x, x), {"attn_mask": am_shaped})
    g.output(out)
    gm = fx.GraphModule(torch.nn.Module(), g)
    q = torch.randn(1, 2, 4, 8)
    _bind_optional_sdpa_placeholders(gm, (q,))
    assert [n.name for n in gm.graph.nodes if n.op == "placeholder"] == ["x", "other", "attn_mask"]

    # _extract_baseline_fx_subgraph strips positional is_causal/attn_mask and None kwargs
    g2 = fx.Graph()
    q_n = g2.placeholder("q")
    k_n = g2.placeholder("k")
    v_n = g2.placeholder("v")
    ic_n = g2.placeholder("ic")
    ic_n.meta["markat_scalar"] = True
    s1 = g2.call_function(F.scaled_dot_product_attention, (q_n, k_n, v_n, None, 0.0, ic_n))
    s2 = g2.call_function(
        F.scaled_dot_product_attention,
        (q_n, k_n, v_n),
        {"attn_mask": None, "is_causal": None},
    )
    s3 = g2.call_function(
        F.scaled_dot_product_attention,
        (q_n, k_n, v_n),
        {"attn_mask": None, "is_causal": False},
    )
    s4 = g2.call_function(F.scaled_dot_product_attention, (q_n, k_n, v_n, None, 0.0, False))
    am_none_val = g2.placeholder("am_none_val")
    am_none_val.meta["val"] = None
    am_no_shape = g2.placeholder("am_no_shape")
    s5 = g2.call_function(F.scaled_dot_product_attention, (q_n, k_n, v_n), {"attn_mask": am_none_val})
    s6 = g2.call_function(F.scaled_dot_product_attention, (q_n, k_n, v_n), {"attn_mask": am_no_shape})
    s_out = g2.call_function(lambda a, b, c, d, e, f: a + b + c + d + e + f, (s1, s2, s3, s4, s5, s6))
    g2.output(s_out)
    gm2 = fx.GraphModule(torch.nn.Module(), g2)
    for pn in (q_n, k_n, v_n):
        pn.meta["markat_shape"] = (1, 2, 4, 8)
        pn.meta["markat_dtype"] = torch.float32
    site = ChoiceSiteSpec(
        site_id="s0",
        choice_group_id="g0",
        nodes=(s1, s2, s3, s4, s5, s6, s_out),
        input_names=("q", "k", "v"),
        output_names=(s_out.name,),
    )
    sub_gm, _w_names, _a_ex, _w_ex = _extract_baseline_fx_subgraph(
        gm2, site, (q_n, k_n, v_n), {}
    )
    sdpa_calls = [
        n for n in sub_gm.graph.nodes if n.op == "call_function" and n.target is F.scaled_dot_product_attention
    ]
    assert len(sdpa_calls) == 6
    assert all("attn_mask" not in n.kwargs for n in sdpa_calls)
