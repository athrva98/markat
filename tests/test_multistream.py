"""Tests for multi-stream split detection and isomorphic stream vectorization."""

from __future__ import annotations

import operator

import torch
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F

from markat.frontend.metadata import propagate_metadata
from markat.robotics.multistream import _try_unwrap_split_sequence, vectorize_isomorphic_streams


def _split_graph(dim: int = 0, sizes: list[int] | None = None) -> tuple[fx.GraphModule, list[fx.Node]]:
    root = nn.Module()
    graph = fx.Graph()
    x = graph.placeholder("x")
    split = graph.call_function(torch.split, (x, sizes or [2, 2]), {"dim": dim})
    items = [graph.call_function(operator.getitem, (split, i)) for i in range(2)]
    graph.output(tuple(items))
    gm = fx.GraphModule(root, graph)
    return gm, items


def test_unwrap_split_sequence_accepts_complete_split() -> None:
    gm, items = _split_graph()
    propagate_metadata(gm, (torch.randn(4, 3),))
    src = _try_unwrap_split_sequence(items)
    assert isinstance(src, fx.Node) and src.op == "placeholder"


def test_unwrap_split_sequence_rejects_invalid_patterns() -> None:
    gm, items = _split_graph()
    propagate_metadata(gm, (torch.randn(4, 3),))
    assert _try_unwrap_split_sequence([items[0]]) is None

    gm2, items2 = _split_graph(dim=1)
    propagate_metadata(gm2, (torch.randn(4, 4),))
    assert _try_unwrap_split_sequence(items2) is None

    root = nn.Module()
    graph = fx.Graph()
    x = graph.placeholder("x")
    not_split = graph.call_function(torch.chunk, (x, 2), {"dim": 0})
    chunk_items = [graph.call_function(operator.getitem, (not_split, i)) for i in range(2)]
    graph.output(tuple(chunk_items))
    gm3 = fx.GraphModule(root, graph)
    propagate_metadata(gm3, (torch.randn(4, 3),))
    assert _try_unwrap_split_sequence(chunk_items) is None

    # First item is not a getitem at all.
    add = graph.call_function(operator.add, (x, x))
    assert _try_unwrap_split_sequence([add, add]) is None


def test_vectorize_function_streams_and_parity() -> None:
    class FnStreams(nn.Module):
        def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            return F.relu(a) + F.relu(b)

    gm = fx.symbolic_trace(FnStreams().eval())
    propagate_metadata(gm, (torch.randn(2, 4), torch.randn(2, 4)))
    a = torch.randn(2, 4)
    b = torch.randn(2, 4)
    with torch.no_grad():
        ref = gm(a, b)
    events = vectorize_isomorphic_streams(gm)
    assert [event.rule_name for event in events] == ["isomorphic_stream_batch_vectorization"]
    relu_calls = [n for n in gm.graph.nodes if n.op == "call_function" and n.target is F.relu]
    assert len(relu_calls) == 1
    with torch.no_grad():
        assert torch.allclose(ref, gm(a, b), atol=1e-6)


def test_vectorize_skips_flatten_on_batch_dim_and_dependent_streams() -> None:
    class FlattenBatch(nn.Module):
        def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            return torch.flatten(a, 0) + torch.flatten(b, 0)

    gm = fx.symbolic_trace(FlattenBatch().eval())
    propagate_metadata(gm, (torch.randn(2, 4), torch.randn(2, 4)))
    assert vectorize_isomorphic_streams(gm) == []

    class Chained(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.relu(torch.relu(x))

    gm2 = fx.symbolic_trace(Chained().eval())
    propagate_metadata(gm2, (torch.randn(2, 4),))
    assert vectorize_isomorphic_streams(gm2) == []


def test_vectorize_reuses_unsplit_source() -> None:
    class SplitStreams(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            pieces = torch.split(x, [2, 2], dim=0)
            return F.relu(pieces[0]) + F.relu(pieces[1])

    gm = fx.symbolic_trace(SplitStreams().eval())
    propagate_metadata(gm, (torch.randn(4, 4),))
    x = torch.randn(4, 4)
    with torch.no_grad():
        ref = gm(x)
    events = vectorize_isomorphic_streams(gm)
    assert events
    # The batched ReLU consumes the original unsplit tensor directly.
    relu_calls = [n for n in gm.graph.nodes if n.op == "call_function" and n.target is F.relu]
    assert len(relu_calls) == 1
    assert relu_calls[0].args[0].op == "placeholder"
    with torch.no_grad():
        assert torch.allclose(ref, gm(x), atol=1e-6)
