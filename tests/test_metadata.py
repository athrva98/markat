"""Tests for symbolic shape propagation and metadata fallbacks."""

from __future__ import annotations

import operator

import torch
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F

from markat.frontend.metadata import _broadcast_shapes, propagate_metadata, propagate_symbolic_shapes


class _MetaModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 8, kernel_size=3, stride=2, padding=1)
        self.mha = nn.MultiheadAttention(32, 4, batch_first=True)
        self.ln = nn.LayerNorm(32)
        self.fc = nn.Linear(32, 16)
        self.w = nn.Parameter(torch.randn(16, 16))

    def forward(self, img: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        h = self.conv(img)
        flat = h.flatten(2).transpose(1, 2)
        attn, _ = self.mha(tokens, tokens, tokens, need_weights=False)
        y = self.fc(self.ln(attn))
        z = torch.matmul(y, self.w.t())
        q = y.permute(1, 0, 2)
        r = F.linear(z, self.w)
        s = torch.t(r)
        return z + q + s + flat.sum()


def test_symbolic_shape_propagation_covers_all_ops() -> None:
    gm = fx.symbolic_trace(_MetaModel().eval())
    gm.register_buffer("seq_hint", torch.zeros(8, 8))
    propagate_symbolic_shapes(gm)

    by_name = {node.name: node for node in gm.graph.nodes}
    placeholders = [node for node in gm.graph.nodes if node.op == "placeholder"]
    img, tokens = placeholders

    # Conv2d hint produces a symbolic batch, channel, and 64x64 spatial dimensions.
    assert img.meta["markat_shape"][1:] == (3, 64, 64)
    # Square mask buffer hints the sequence length on the token placeholder.
    assert tokens.meta["markat_shape"][1] == 8
    assert tokens.meta["markat_shape"][2] == 32

    conv_node = next(node for node in gm.graph.nodes if node.op == "call_module" and node.target == "conv")
    assert conv_node.meta["markat_shape"][1] == 8
    assert conv_node.meta["markat_shape"][2] == 32

    get_attrs = [node for node in gm.graph.nodes if node.op == "get_attr"]
    assert all(node.meta["is_static_const"] for node in get_attrs)
    w_node = next(node for node in get_attrs if node.target == "w")
    assert w_node.meta["markat_shape"] == (16, 16)

    for node in gm.graph.nodes:
        if node.op in ("call_function", "call_method", "call_module"):
            assert "markat_shape" in node.meta
            assert "markat_dtype" in node.meta

    # `t` transpose and broadcasted add both carry inferred shapes.
    assert by_name["t"].meta["markat_shape"] is not None
    add_nodes = [
        node for node in gm.graph.nodes if getattr(node.target, "__name__", "") == "add"
    ]
    assert add_nodes and all(node.meta["markat_shape"] is not None for node in add_nodes)


def test_symbolic_shape_for_non_tensor_get_attr() -> None:
    root = nn.Module()
    root.flag = 7  # type: ignore[attr-defined]
    graph = fx.Graph()
    flag = graph.get_attr("flag")
    graph.output(flag)
    gm = fx.GraphModule(root, graph)
    propagate_symbolic_shapes(gm)
    assert "markat_shape" not in flag.meta
    assert flag.meta["is_static_const"] is True


def test_broadcast_shape_helper_branches() -> None:
    import sympy

    assert _broadcast_shapes(None, (2, 3)) == (2, 3)
    assert _broadcast_shapes((2, 3), None) == (2, 3)
    assert _broadcast_shapes((1, 3), (2, 3)) == (2, 3)
    assert _broadcast_shapes((2, 1), (3,)) == (2, 3)
    assert _broadcast_shapes((2, 4), (3, 4)) == (3, 4)

    a, b = sympy.Symbol("a"), sympy.Symbol("b")
    assert _broadcast_shapes((a, 3), (2, b)) == (a, b)


def test_symbolic_shape_for_manual_matmul_linear_and_transpose() -> None:
    root = nn.Module()
    root.register_buffer("w", torch.randn(8, 16))
    root.register_buffer("w2", torch.randn(8, 16))
    graph = fx.Graph()
    x = graph.placeholder("x")
    w = graph.get_attr("w")
    w2 = graph.get_attr("w2")
    mm = graph.call_function(torch.matmul, (x, w))
    lin = graph.call_function(F.linear, (mm, w2))
    tr = graph.call_method("transpose", (lin, 0, 1))
    t_op = graph.call_method("t", (mm,))
    add = graph.call_function(operator.add, (mm, mm))
    graph.output((tr, t_op, add))
    gm = fx.GraphModule(root, graph)
    propagate_metadata(gm, (torch.randn(4, 8),))

    assert mm.meta["markat_shape"] == (4, 16)
    assert lin.meta["markat_shape"] == (4, 8)
    assert tr.meta["markat_shape"] == (8, 4)
    assert t_op.meta["markat_shape"] == (16, 4)
    assert add.meta["markat_shape"] == (4, 16)


def test_concrete_propagation_falls_back_on_execution_error() -> None:
    class Broken(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.matmul(x, x)

    gm = fx.symbolic_trace(Broken().eval())
    propagate_metadata(gm, (torch.randn(4, 8),))
    placeholder = next(node for node in gm.graph.nodes if node.op == "placeholder")
    assert placeholder.meta["markat_shape"] is not None
    assert placeholder.meta["is_static_const"] is False


def test_concrete_propagation_annotates_tuples_and_modules() -> None:
    class TupleOut(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(8, 8)

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            y = self.lin(x)
            return y, torch.relu(y)

    gm = fx.symbolic_trace(TupleOut().eval())
    propagate_metadata(gm, (torch.randn(2, 8),))
    for node in gm.graph.nodes:
        if node.op == "call_module":
            assert node.meta["markat_shape"] == (2, 8)
            assert node.meta["markat_dtype"] is torch.float32
        elif node.op == "get_attr":
            assert node.meta["is_static_const"] is True
