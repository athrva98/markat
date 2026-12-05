"""Tests for multi-stream split detection and isomorphic stream vectorization."""

from __future__ import annotations

import operator

import pytest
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


def test_vectorize_conv_transpose_and_group_norm_streams() -> None:
    torch.manual_seed(7)

    class DeconvStreams(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.deconv = nn.ConvTranspose2d(4, 4, 3, stride=2, padding=1, output_padding=1)
            self.norm = nn.GroupNorm(2, 4)

        def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            return self.norm(self.deconv(a)) + self.norm(self.deconv(b))

    gm = fx.symbolic_trace(DeconvStreams().eval())
    propagate_metadata(gm, (torch.randn(2, 4, 8, 8), torch.randn(2, 4, 8, 8)))
    a = torch.randn(2, 4, 8, 8)
    b = torch.randn(2, 4, 8, 8)
    with torch.no_grad():
        ref = gm(a, b)

    events = vectorize_isomorphic_streams(gm)
    assert [event.rule_name for event in events] == ["isomorphic_stream_batch_vectorization"]
    deconv_calls = [
        n for n in gm.graph.nodes if n.op == "call_module" and n.target == "deconv"
    ]
    norm_calls = [n for n in gm.graph.nodes if n.op == "call_module" and n.target == "norm"]
    assert len(deconv_calls) == 1
    assert len(norm_calls) == 1
    with torch.no_grad():
        torch.testing.assert_close(ref, gm(a, b), atol=1e-5, rtol=1e-5)


def test_vectorize_rms_norm_streams() -> None:
    torch.manual_seed(11)

    class RmsStreams(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.norm = nn.RMSNorm(8)

        def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            return self.norm(a) + self.norm(b)

    gm = fx.symbolic_trace(RmsStreams().eval())
    propagate_metadata(gm, (torch.randn(2, 4, 8), torch.randn(2, 4, 8)))
    a = torch.randn(2, 4, 8)
    b = torch.randn(2, 4, 8)
    with torch.no_grad():
        ref = gm(a, b)
    events = vectorize_isomorphic_streams(gm)
    assert [event.rule_name for event in events] == ["isomorphic_stream_batch_vectorization"]
    norm_calls = [n for n in gm.graph.nodes if n.op == "call_module" and n.target == "norm"]
    assert len(norm_calls) == 1
    with torch.no_grad():
        torch.testing.assert_close(ref, gm(a, b), atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("track_running_stats", [False, True])
def test_vectorize_instance_norm_streams(track_running_stats: bool) -> None:
    torch.manual_seed(12)

    class InstanceStreams(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.norm = nn.InstanceNorm2d(4, track_running_stats=track_running_stats)

        def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            return self.norm(a) + self.norm(b)

    gm = fx.symbolic_trace(InstanceStreams().eval())
    propagate_metadata(gm, (torch.randn(2, 4, 8, 8), torch.randn(2, 4, 8, 8)))
    a = torch.randn(2, 4, 8, 8)
    b = torch.randn(2, 4, 8, 8)
    with torch.no_grad():
        ref = gm(a, b)
    events = vectorize_isomorphic_streams(gm)
    assert [event.rule_name for event in events] == ["isomorphic_stream_batch_vectorization"]
    norm_calls = [n for n in gm.graph.nodes if n.op == "call_module" and n.target == "norm"]
    assert len(norm_calls) == 1
    with torch.no_grad():
        torch.testing.assert_close(ref, gm(a, b), atol=1e-5, rtol=1e-5)


def test_vectorize_interpolate_streams() -> None:
    class InterpStreams(nn.Module):
        def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            return F.interpolate(
                a, scale_factor=2, mode="bilinear", align_corners=False
            ) + F.interpolate(b, scale_factor=2, mode="bilinear", align_corners=False)

    gm = fx.symbolic_trace(InterpStreams().eval())
    propagate_metadata(gm, (torch.randn(2, 3, 8, 8), torch.randn(2, 3, 8, 8)))
    a = torch.randn(2, 3, 8, 8)
    b = torch.randn(2, 3, 8, 8)
    with torch.no_grad():
        ref = gm(a, b)
    events = vectorize_isomorphic_streams(gm)
    assert [event.rule_name for event in events] == ["isomorphic_stream_batch_vectorization"]
    interp_calls = [
        n for n in gm.graph.nodes if n.op == "call_function" and n.target is F.interpolate
    ]
    assert len(interp_calls) == 1
    with torch.no_grad():
        torch.testing.assert_close(ref, gm(a, b), atol=1e-5, rtol=1e-5)


def test_non_batch_equivariant_softmax_streams_are_not_vectorized() -> None:
    # Softmax along dim 0 normalizes across the batch axis, so packing two
    # streams into one batch would change the result.
    class SoftmaxStreams(nn.Module):
        def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            return torch.softmax(a, dim=0) + torch.softmax(b, dim=0)

    gm = fx.symbolic_trace(SoftmaxStreams().eval())
    propagate_metadata(gm, (torch.randn(2, 3, 8, 8), torch.randn(2, 3, 8, 8)))
    events = vectorize_isomorphic_streams(gm)
    assert events == []
    softmax_calls = [n for n in gm.graph.nodes if n.target is torch.softmax]
    assert len(softmax_calls) == 2


def test_grid_sample_streams_are_not_vectorized() -> None:
    # grid_sample needs both `input` and `grid` batched together. The zipper
    # only batches one tensor input per group, so it must leave these alone
    # rather than pair one stream's input with another stream's grid.
    class GridStreams(nn.Module):
        def forward(
            self,
            a: torch.Tensor,
            ga: torch.Tensor,
            b: torch.Tensor,
            gb: torch.Tensor,
        ) -> torch.Tensor:
            return F.grid_sample(a, ga, align_corners=False) + F.grid_sample(
                b, gb, align_corners=False
            )

    gm = fx.symbolic_trace(GridStreams().eval())
    propagate_metadata(
        gm,
        (
            torch.randn(2, 3, 8, 8),
            torch.rand(2, 5, 6, 2) * 2 - 1,
            torch.randn(2, 3, 8, 8),
            torch.rand(2, 5, 6, 2) * 2 - 1,
        ),
    )
    assert vectorize_isomorphic_streams(gm) == []
    grid_calls = [
        n for n in gm.graph.nodes if n.op == "call_function" and n.target is F.grid_sample
    ]
    assert len(grid_calls) == 2
