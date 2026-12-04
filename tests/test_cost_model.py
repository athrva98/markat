"""Unit tests for dtype/size helpers, roofline FLOP math, and node-level cost estimation."""

from __future__ import annotations

import math

import torch
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F

from markat.config import HardwareProfile
from markat.cost_model import (
    RooflineCostModel,
    _dtype_bytes,
    _numel_from_shape,
    extract_node_shape_dtype,
)


class _Meta:
    def __init__(self, shape: tuple[int, ...], dtype: torch.dtype) -> None:
        self.shape = shape
        self.dtype = dtype


def _node(graph: fx.Graph) -> fx.Node:
    return graph.placeholder("x")


def test_dtype_and_numel_helpers() -> None:
    assert _dtype_bytes(None) == 4
    assert _dtype_bytes(torch.float64) == 8
    assert _dtype_bytes(torch.int8) == 1
    assert _dtype_bytes(torch.bool) == 1
    assert _dtype_bytes(torch.complex64) == 4

    assert _numel_from_shape(None) == 0
    assert _numel_from_shape((2, 3)) == 6
    assert _numel_from_shape((0, 3)) == 3
    assert _numel_from_shape(("bad", 3)) == 192  # unparseable symbol falls back to 64


def test_extract_node_shape_dtype_metadata_variants() -> None:
    graph = fx.Graph()
    node = _node(graph)

    node.meta["tensor_meta"] = _Meta((2, 3), torch.float16)
    assert extract_node_shape_dtype(node) == ((2, 3), torch.float16)

    node.meta["tensor_meta"] = [_Meta((4, 5), torch.int8)]
    assert extract_node_shape_dtype(node) == ((4, 5), torch.int8)

    node.meta.pop("tensor_meta")
    node.meta["val"] = torch.randn(6, 7, dtype=torch.bfloat16)
    assert extract_node_shape_dtype(node) == ((6, 7), torch.bfloat16)

    node.meta["val"] = [torch.randn(8, 9, dtype=torch.float64)]
    assert extract_node_shape_dtype(node) == ((8, 9), torch.float64)

    node.meta.pop("val")
    node.meta["markat_shape"] = (10, 11)
    node.meta["markat_dtype"] = torch.int32
    assert extract_node_shape_dtype(node) == ((10, 11), torch.int32)

    node.meta.pop("markat_shape")
    node.meta.pop("markat_dtype")
    assert extract_node_shape_dtype(node) == (None, None)


def test_matmul_flops_branches() -> None:
    model = RooflineCostModel()
    assert model.matmul_flops((), (4,)) == 0.0
    assert model.matmul_flops((4,), (4,)) == 8.0
    assert model.matmul_flops((2, 4), (4,)) == 16.0
    assert model.matmul_flops((4, 8), (8, 16)) == 2 * 4 * 16 * 8
    assert model.matmul_flops((2, 4, 8), (3, 8, 16)) == 2 * 3 * 4 * 16 * 8
    assert model.matmul_flops((2, 4, 8), (1, 8, 16)) == 2 * 2 * 4 * 16 * 8
    assert model.matmul_flops((1, 4, 8), (2, 8, 16)) == 2 * 2 * 4 * 16 * 8


def test_parameter_bytes_counts_shared_and_custom() -> None:
    class Shared(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.p = nn.Parameter(torch.randn(4, 4))
            self.p2 = self.p  # same tensor registered twice
            self.register_buffer("qweight", torch.zeros(8, dtype=torch.int8))
            self.register_buffer("scales", torch.zeros(8))
            self.register_buffer("other", torch.zeros(8))

    class Custom(nn.Module):
        def effective_parameter_bytes(self) -> int:
            return 123

    model = RooflineCostModel()
    # 16 float32 params + 8 int8 qweight + 8 float32 scales; "other" is ignored.
    assert model.module_parameter_bytes(Shared()) == 16 * 4 + 8 + 8 * 4
    assert model.module_parameter_bytes(Custom()) == 123.0


def test_estimate_node_cost_for_modules() -> None:
    model = RooflineCostModel()
    x = torch.randn(4, 8)

    lin_gm = fx.symbolic_trace(nn.Sequential(nn.Linear(8, 16)))
    from markat.frontend.metadata import propagate_metadata

    propagate_metadata(lin_gm, (x,))
    lin_node = next(n for n in lin_gm.graph.nodes if n.op == "call_module")
    flops, mem, latency = model.estimate_node_cost(lin_node, dict(lin_gm.named_modules()))
    assert flops == 2 * 4 * 8 * 16
    assert mem > 0 and latency > 0

    conv_gm = fx.symbolic_trace(nn.Sequential(nn.Conv2d(4, 8, 3, padding=1)))
    propagate_metadata(conv_gm, (torch.randn(2, 4, 8, 8),))
    conv_node = next(n for n in conv_gm.graph.nodes if n.op == "call_module")
    conv_flops, _, _ = model.estimate_node_cost(conv_node, dict(conv_gm.named_modules()))
    assert conv_flops == 2 * 2 * 8 * 8 * 8 * 4 * 3 * 3

    # Missing module metadata falls through to a zero-FLOP estimate.
    assert model.estimate_node_cost(lin_node, {})[0] == 0.0

    # Placeholders and get_attr nodes cost nothing.
    placeholder = next(n for n in lin_gm.graph.nodes if n.op == "placeholder")
    assert model.estimate_node_cost(placeholder, {}) == (0.0, 0.0, 0.0)


def test_estimate_node_cost_for_attention_and_norms() -> None:
    model = RooflineCostModel()

    class MHA(nn.Module):
        def __init__(self, batch_first: bool) -> None:
            super().__init__()
            self.mha = nn.MultiheadAttention(16, 4, batch_first=batch_first)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out, _ = self.mha(x, x, x, need_weights=False)
            return out

    for batch_first, shape in ((True, (2, 8, 16)), (False, (8, 2, 16))):
        gm = fx.symbolic_trace(MHA(batch_first).eval())
        from markat.frontend.metadata import propagate_metadata

        propagate_metadata(gm, (torch.randn(*shape),))
        node = next(n for n in gm.graph.nodes if n.op == "call_module")
        flops, _, _ = model.estimate_node_cost(node, dict(gm.named_modules()))
        assert flops > 0

    ln_gm = fx.symbolic_trace(nn.Sequential(nn.LayerNorm(8)))
    from markat.frontend.metadata import propagate_metadata as pm

    pm(ln_gm, (torch.randn(4, 8),))
    ln_node = next(n for n in ln_gm.graph.nodes if n.op == "call_module")
    assert model.estimate_node_cost(ln_node, dict(ln_gm.named_modules()))[0] == 5.0 * 4 * 8

    ident_gm = fx.symbolic_trace(nn.Sequential(nn.Identity()))
    pm(ident_gm, (torch.randn(4, 8),))
    ident_node = next(n for n in ident_gm.graph.nodes if n.op == "call_module")
    assert model.estimate_node_cost(ident_node, dict(ident_gm.named_modules()))[0] == 4 * 8


def test_estimate_node_cost_for_functions() -> None:
    model = RooflineCostModel()

    class Ops(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("w", torch.randn(8, 16))

        def forward(
            self, x: torch.Tensor, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
        ) -> torch.Tensor:
            mm = torch.matmul(x, self.w)
            am = torch.addmm(self.w[:, 0], x, self.w)
            lin = F.linear(x, self.w.t())
            attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            reshaped = torch.reshape(mm, (4, 16))
            contig = reshaped.contiguous()
            relu = torch.relu(mm)
            return attn + contig + relu + am + lin

    gm = fx.symbolic_trace(Ops().eval())
    from markat.frontend.metadata import propagate_metadata

    propagate_metadata(
        gm,
        (
            torch.randn(4, 8),
            torch.randn(1, 4, 8, 16),
            torch.randn(1, 4, 8, 16),
            torch.randn(1, 4, 8, 16),
        ),
    )
    modules = dict(gm.named_modules())
    by_target = {}
    for node in gm.graph.nodes:
        if node.op in ("call_function", "call_method"):
            by_target.setdefault(getattr(node.target, "__name__", str(node.target)), node)

    assert model.estimate_node_cost(by_target["matmul"], modules)[0] > 0
    assert model.estimate_node_cost(by_target["addmm"], modules)[0] > 0
    assert model.estimate_node_cost(by_target["linear"], modules)[0] > 0
    assert model.estimate_node_cost(by_target["scaled_dot_product_attention"], modules)[0] > 0
    assert model.estimate_node_cost(by_target["reshape"], modules)[0] == 0.0
    assert model.estimate_node_cost(by_target["contiguous"], modules)[0] == 0.0
    assert model.estimate_node_cost(by_target["relu"], modules)[0] > 0


def test_evaluate_graph_aggregates() -> None:
    torch.manual_seed(130)
    gm = fx.symbolic_trace(nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 4)))
    from markat.frontend.metadata import propagate_metadata

    propagate_metadata(gm, (torch.randn(2, 8),))
    stats = RooflineCostModel(HardwareProfile()).evaluate_graph(gm)
    assert stats.num_call_ops == 3
    assert stats.estimated_flops > 0
    assert stats.parameter_bytes > 0
    assert stats.estimated_latency_ms > 0
    assert math.isfinite(stats.estimated_flops)
