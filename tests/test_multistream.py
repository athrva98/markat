"""Tests for multi-stream split detection and isomorphic stream vectorization."""

from __future__ import annotations

import operator

import pytest
import sympy
import torch
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F

from markat.diagnostics.provenance import record_rewrites_from_events
from markat.frontend.ingest import ingest_model
from markat.frontend.metadata import propagate_metadata
from markat.ir.ops_registry import GRID_SAMPLE_TARGETS
from markat.robotics.multistream import (
    _grid_sample_group_key,
    _grid_sample_options,
    _try_unwrap_split_sequence,
    vectorize_isomorphic_streams,
)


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


def _grid_sample_calls(gm: fx.GraphModule) -> list[fx.Node]:
    return [
        n for n in gm.graph.nodes if n.op == "call_function" and n.target is F.grid_sample
    ]


def _camera_inputs(num_streams: int) -> list[torch.Tensor]:
    inputs: list[torch.Tensor] = []
    for _ in range(num_streams):
        inputs.append(torch.randn(2, 3, 8, 8))
        inputs.append(torch.rand(2, 5, 6, 2) * 2 - 1)
    return inputs


class _TwoCameraStreams(nn.Module):
    def forward(
        self, a: torch.Tensor, ga: torch.Tensor, b: torch.Tensor, gb: torch.Tensor
    ) -> torch.Tensor:
        return F.grid_sample(a, ga, align_corners=False) + F.grid_sample(
            b, gb, align_corners=False
        )


class _ThreeCameraStreams(nn.Module):
    def forward(
        self,
        a: torch.Tensor,
        ga: torch.Tensor,
        b: torch.Tensor,
        gb: torch.Tensor,
        c: torch.Tensor,
        gc: torch.Tensor,
    ) -> torch.Tensor:
        return (
            F.grid_sample(a, ga, align_corners=False)
            + F.grid_sample(b, gb, align_corners=False)
            + F.grid_sample(c, gc, align_corners=False)
        )


@pytest.mark.parametrize(
    ("model", "num_streams"),
    [(_TwoCameraStreams(), 2), (_ThreeCameraStreams(), 3)],
)
def test_vectorize_grid_sample_camera_streams(model: nn.Module, num_streams: int) -> None:
    torch.manual_seed(3)
    gm = fx.symbolic_trace(model.eval())
    inputs = _camera_inputs(num_streams)
    propagate_metadata(gm, tuple(inputs))
    with torch.no_grad():
        ref = gm(*inputs)

    events = vectorize_isomorphic_streams(gm)
    assert [event.rule_name for event in events] == [
        "isomorphic_grid_sample_vectorization"
    ]
    assert events[0].phase == "robotics_multistream"
    assert f"streams=[{num_streams}]" in events[0].description
    assert len(_grid_sample_calls(gm)) == 1
    batched_batch = 2 * num_streams
    cats = [n for n in gm.graph.nodes if n.op == "call_function" and n.target is torch.cat]
    assert [cat.meta["markat_shape"] for cat in cats] == [
        (batched_batch, 3, 8, 8),
        (batched_batch, 5, 6, 2),
    ]
    assert [cat.meta["markat_dtype"] for cat in cats] == [torch.float32, torch.float32]
    batched_call = _grid_sample_calls(gm)[0]
    assert batched_call.meta["markat_shape"] == (batched_batch, 3, 5, 6)
    split_node = next(
        n for n in gm.graph.nodes if n.op == "call_function" and n.target is torch.split
    )
    assert split_node.meta["markat_shape"] == (batched_batch, 3, 5, 6)
    items = [
        n
        for n in gm.graph.nodes
        if n.op == "call_function" and n.target is operator.getitem
    ]
    assert [item.meta["markat_shape"] for item in items] == [(2, 3, 5, 6)] * num_streams
    assert [item.meta["markat_dtype"] for item in items] == [torch.float32] * num_streams
    with torch.no_grad():
        torch.testing.assert_close(ref, gm(*inputs), atol=1e-5, rtol=1e-5)


def test_vectorize_grid_sample_reuses_unsplit_sources() -> None:
    # Follows `test_vectorize_reuses_unsplit_source`: when every stream input and
    # grid is one complete dim-0 split, the batched call must consume the unsplit
    # sources directly instead of cat/split round-tripping the batch axis.
    torch.manual_seed(18)

    class SplitCameraStreams(nn.Module):
        def forward(self, x: torch.Tensor, gx: torch.Tensor) -> torch.Tensor:
            a, b = torch.split(x, [2, 2], dim=0)
            ga, gb = torch.split(gx, [2, 2], dim=0)
            return F.grid_sample(a, ga, align_corners=False) + F.grid_sample(
                b, gb, align_corners=False
            )

    gm = fx.symbolic_trace(SplitCameraStreams().eval())
    inputs = [torch.randn(4, 3, 8, 8), torch.rand(4, 5, 6, 2) * 2 - 1]
    propagate_metadata(gm, tuple(inputs))
    with torch.no_grad():
        ref = gm(*inputs)

    events = vectorize_isomorphic_streams(gm)
    assert [event.rule_name for event in events] == [
        "isomorphic_grid_sample_vectorization"
    ]
    assert len(_grid_sample_calls(gm)) == 1
    batched_call = _grid_sample_calls(gm)[0]
    assert batched_call.args[0].op == "placeholder"
    assert batched_call.args[1].op == "placeholder"
    assert not [
        n for n in gm.graph.nodes if n.op == "call_function" and n.target is torch.cat
    ]

    # The reused placeholders predate the rewrite, so they must not be recorded
    # as its targets: doing so would attach the erased split's lineage to an
    # unrelated graph input. Only the batched call, its split, and the two
    # stream getitems are created.
    sources = [n for n in gm.graph.nodes if n.op == "placeholder"]
    assert {n.name for n in sources}.isdisjoint(events[0].target_nodes)
    assert len(events[0].target_nodes) == 4
    record_rewrites_from_events(gm, events)
    batched_lineage = batched_call.meta["markat_lineage"]
    assert batched_lineage.rewrites[-1].rule_name == (
        "isomorphic_grid_sample_vectorization"
    )
    for source in sources:
        lineage = source.meta.get("markat_lineage")
        assert lineage is None or all(
            record.rule_name != "isomorphic_grid_sample_vectorization"
            for record in lineage.rewrites
        )

    with torch.no_grad():
        torch.testing.assert_close(ref, gm(*inputs), atol=1e-5, rtol=1e-5)


def test_vectorize_grid_sample_volumetric_streams() -> None:
    torch.manual_seed(5)

    class VolumetricStreams(nn.Module):
        def forward(
            self, a: torch.Tensor, ga: torch.Tensor, b: torch.Tensor, gb: torch.Tensor
        ) -> torch.Tensor:
            return F.grid_sample(a, ga, align_corners=True) + F.grid_sample(
                b, gb, align_corners=True
            )

    gm = fx.symbolic_trace(VolumetricStreams().eval())
    inputs = [
        torch.randn(2, 3, 4, 8, 8),
        torch.rand(2, 4, 5, 6, 3) * 2 - 1,
        torch.randn(2, 3, 4, 8, 8),
        torch.rand(2, 4, 5, 6, 3) * 2 - 1,
    ]
    propagate_metadata(gm, tuple(inputs))
    with torch.no_grad():
        ref = gm(*inputs)

    events = vectorize_isomorphic_streams(gm)
    assert [event.rule_name for event in events] == [
        "isomorphic_grid_sample_vectorization"
    ]
    assert "streams=[2]" in events[0].description
    assert len(_grid_sample_calls(gm)) == 1
    with torch.no_grad():
        torch.testing.assert_close(ref, gm(*inputs), atol=1e-5, rtol=1e-5)


def test_grid_sample_refuses_non_isomorphic_grid_shapes() -> None:
    torch.manual_seed(6)

    class DifferentGrids(nn.Module):
        def forward(
            self, a: torch.Tensor, ga: torch.Tensor, b: torch.Tensor, gb: torch.Tensor
        ) -> torch.Tensor:
            return F.grid_sample(a, ga, align_corners=False) + F.grid_sample(
                b, gb, align_corners=False
            )

    gm = fx.symbolic_trace(DifferentGrids().eval())
    inputs = [
        torch.randn(2, 3, 8, 8),
        torch.rand(2, 5, 6, 2) * 2 - 1,
        torch.randn(2, 3, 8, 8),
        torch.rand(2, 6, 5, 2) * 2 - 1,
    ]
    propagate_metadata(gm, tuple(inputs))
    assert vectorize_isomorphic_streams(gm) == []
    assert len(_grid_sample_calls(gm)) == 2


def test_grid_sample_refuses_shared_grid() -> None:
    torch.manual_seed(7)

    class SharedGrid(nn.Module):
        def forward(self, a: torch.Tensor, b: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
            return F.grid_sample(a, grid, align_corners=False) + F.grid_sample(
                b, grid, align_corners=False
            )

    gm = fx.symbolic_trace(SharedGrid().eval())
    inputs = [
        torch.randn(2, 3, 8, 8),
        torch.randn(2, 3, 8, 8),
        torch.rand(2, 5, 6, 2) * 2 - 1,
    ]
    propagate_metadata(gm, tuple(inputs))
    assert vectorize_isomorphic_streams(gm) == []
    assert len(_grid_sample_calls(gm)) == 2


@pytest.mark.parametrize(
    ("options_a", "options_b"),
    [
        (
            {"mode": "bilinear", "align_corners": False},
            {"mode": "nearest", "align_corners": False},
        ),
        (
            {"padding_mode": "zeros", "align_corners": False},
            {"padding_mode": "border", "align_corners": False},
        ),
        ({"align_corners": False}, {"align_corners": True}),
    ],
)
def test_grid_sample_refuses_different_sampling_options(
    options_a: dict[str, object], options_b: dict[str, object]
) -> None:
    torch.manual_seed(8)

    class DifferentOptions(nn.Module):
        def forward(
            self, a: torch.Tensor, ga: torch.Tensor, b: torch.Tensor, gb: torch.Tensor
        ) -> torch.Tensor:
            return F.grid_sample(a, ga, **options_a) + F.grid_sample(b, gb, **options_b)

    gm = fx.symbolic_trace(DifferentOptions().eval())
    inputs = _camera_inputs(2)
    propagate_metadata(gm, tuple(inputs))
    assert vectorize_isomorphic_streams(gm) == []
    assert len(_grid_sample_calls(gm)) == 2


def test_grid_sample_refuses_non_concrete_batch_dims() -> None:
    torch.manual_seed(9)
    gm = fx.symbolic_trace(_TwoCameraStreams().eval())
    inputs = _camera_inputs(2)
    propagate_metadata(gm, tuple(inputs))

    batch = sympy.Symbol("batch", integer=True, positive=True)
    for node in gm.graph.nodes:
        if node.op != "placeholder":
            continue
        shape = node.meta.get("markat_shape")
        assert shape is not None
        node.meta["markat_shape"] = (batch,) + tuple(shape)[1:]
        node.meta.pop("tensor_meta", None)
        node.meta.pop("val", None)
    assert gm.meta.get("markat_dim_bounds") is None

    assert vectorize_isomorphic_streams(gm) == []
    assert len(_grid_sample_calls(gm)) == 2


def test_grid_sample_then_generic_stream_vectorization() -> None:
    torch.manual_seed(10)

    class SampledThenRelu(nn.Module):
        def forward(
            self, a: torch.Tensor, ga: torch.Tensor, b: torch.Tensor, gb: torch.Tensor
        ) -> torch.Tensor:
            return F.relu(F.grid_sample(a, ga, align_corners=False)) + F.relu(
                F.grid_sample(b, gb, align_corners=False)
            )

    gm = fx.symbolic_trace(SampledThenRelu().eval())
    inputs = _camera_inputs(2)
    propagate_metadata(gm, tuple(inputs))
    with torch.no_grad():
        ref = gm(*inputs)

    events = vectorize_isomorphic_streams(gm)
    assert [event.rule_name for event in events] == [
        "isomorphic_grid_sample_vectorization",
        "isomorphic_stream_batch_vectorization",
    ]
    assert len(_grid_sample_calls(gm)) == 1
    relu_calls = [n for n in gm.graph.nodes if n.op == "call_function" and n.target is F.relu]
    assert len(relu_calls) == 1
    with torch.no_grad():
        torch.testing.assert_close(ref, gm(*inputs), atol=1e-5, rtol=1e-5)


def test_vectorize_grid_sample_positional_options() -> None:
    torch.manual_seed(11)

    class PositionalOptions(nn.Module):
        def forward(
            self, a: torch.Tensor, ga: torch.Tensor, b: torch.Tensor, gb: torch.Tensor
        ) -> torch.Tensor:
            return F.grid_sample(a, ga, "bilinear", "zeros", False) + F.grid_sample(
                b, gb, "bilinear", "zeros", False
            )

    gm = fx.symbolic_trace(PositionalOptions().eval())
    inputs = _camera_inputs(2)
    propagate_metadata(gm, tuple(inputs))
    with torch.no_grad():
        ref = gm(*inputs)

    events = vectorize_isomorphic_streams(gm)
    assert [event.rule_name for event in events] == [
        "isomorphic_grid_sample_vectorization"
    ]
    assert len(_grid_sample_calls(gm)) == 1
    with torch.no_grad():
        torch.testing.assert_close(ref, gm(*inputs), atol=1e-5, rtol=1e-5)


def test_grid_sample_options_accepts_raw_positional_arguments() -> None:
    # `symbolic_trace` folds grid_sample options into kwargs, but a raw FX graph
    # can keep them positional. Normalization must handle both spellings.
    root = nn.Module()
    graph = fx.Graph()
    a = graph.placeholder("a")
    ga = graph.placeholder("ga")
    node = graph.call_function(F.grid_sample, (a, ga, "nearest", "border", True))
    assert _grid_sample_options(node) == ("nearest", "border", True)


def test_grid_sample_options_ignores_extra_trailing_positional_arguments() -> None:
    root = nn.Module()
    graph = fx.Graph()
    a = graph.placeholder("a")
    ga = graph.placeholder("ga")
    node = graph.call_function(
        F.grid_sample, (a, ga, "bilinear", "zeros", False, "extra")
    )
    assert _grid_sample_options(node) == ("bilinear", "zeros", False)


def test_grid_sample_refuses_grid_supplied_as_keyword() -> None:
    root = nn.Module()
    graph = fx.Graph()
    a = graph.placeholder("a")
    ga = graph.placeholder("ga")
    calls = [graph.call_function(F.grid_sample, (a,), {"grid": ga}) for _ in range(2)]
    graph.output(tuple(calls))
    gm = fx.GraphModule(root, graph)
    for call in calls:
        assert _grid_sample_group_key(call) is None
    assert vectorize_isomorphic_streams(gm) == []
    assert len(_grid_sample_calls(gm)) == 2


def test_grid_sample_refuses_raw_tensor_operand() -> None:
    root = nn.Module()
    graph = fx.Graph()
    a = graph.placeholder("a")
    grid = torch.rand(2, 5, 6, 2) * 2 - 1
    calls = [graph.call_function(F.grid_sample, (a, grid)) for _ in range(2)]
    graph.output(tuple(calls))
    gm = fx.GraphModule(root, graph)
    for call in calls:
        assert _grid_sample_group_key(call) is None
    assert vectorize_isomorphic_streams(gm) == []
    assert len(_grid_sample_calls(gm)) == 2


def test_grid_sample_refuses_shared_input() -> None:
    torch.manual_seed(15)

    class SharedInput(nn.Module):
        def forward(
            self, a: torch.Tensor, ga: torch.Tensor, gb: torch.Tensor
        ) -> torch.Tensor:
            return F.grid_sample(a, ga, align_corners=False) + F.grid_sample(
                a, gb, align_corners=False
            )

    gm = fx.symbolic_trace(SharedInput().eval())
    inputs = [
        torch.randn(2, 3, 8, 8),
        torch.rand(2, 5, 6, 2) * 2 - 1,
        torch.rand(2, 5, 6, 2) * 2 - 1,
    ]
    propagate_metadata(gm, tuple(inputs))
    assert vectorize_isomorphic_streams(gm) == []
    assert len(_grid_sample_calls(gm)) == 2


def test_stream_zipper_refuses_when_insertion_would_cross_a_consumer() -> None:
    # `scaled` consumes the first ReLU before the second stream's input exists,
    # so the batched replacement (inserted after that late input) would be read
    # before it is defined. The zipper must refuse the group instead of
    # emitting a graph that fails FX lint.
    torch.manual_seed(16)

    class EarlyConsumer(nn.Module):
        def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            early = F.relu(a)
            scaled = early * 2.0
            late_input = b * 0.5
            late = F.relu(late_input)
            return scaled + late

    gm = fx.symbolic_trace(EarlyConsumer().eval())
    inputs = [torch.randn(2, 4), torch.randn(2, 4)]
    propagate_metadata(gm, tuple(inputs))
    with torch.no_grad():
        ref = gm(*inputs)

    assert vectorize_isomorphic_streams(gm) == []
    relu_calls = [n for n in gm.graph.nodes if n.op == "call_function" and n.target is F.relu]
    assert len(relu_calls) == 2
    gm.graph.lint()
    with torch.no_grad():
        torch.testing.assert_close(ref, gm(*inputs), atol=1e-6, rtol=1e-6)


def test_grid_sample_refuses_malformed_rank_or_coordinates() -> None:
    """A grid whose rank or trailing-coordinate count cannot pair is refused."""
    gm = fx.symbolic_trace(_TwoCameraStreams().eval())
    shapes = [(2, 3, 8, 8), (2, 5, 6, 3), (2, 3, 8, 8), (2, 5, 6, 3)]
    placeholders = [node for node in gm.graph.nodes if node.op == "placeholder"]
    for node, shape in zip(placeholders, shapes):
        node.meta["markat_shape"] = shape
        node.meta["markat_dtype"] = torch.float32

    assert vectorize_isomorphic_streams(gm) == []
    assert len(_grid_sample_calls(gm)) == 2


def test_grid_sample_refuses_missing_shape_metadata() -> None:
    gm = fx.symbolic_trace(_TwoCameraStreams().eval())
    assert vectorize_isomorphic_streams(gm) == []
    assert len(_grid_sample_calls(gm)) == 2


def test_grid_sample_refuses_tensor_used_as_both_input_and_grid() -> None:
    torch.manual_seed(12)

    class SelfGrid(nn.Module):
        def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            return F.grid_sample(a, a, align_corners=False) + F.grid_sample(
                b, b, align_corners=False
            )

    gm = fx.symbolic_trace(SelfGrid().eval())
    inputs = [torch.randn(2, 2, 6, 2), torch.randn(2, 2, 6, 2)]
    propagate_metadata(gm, tuple(inputs))
    assert vectorize_isomorphic_streams(gm) == []
    assert len(_grid_sample_calls(gm)) == 2


def test_grid_sample_refuses_dependent_streams() -> None:
    torch.manual_seed(13)

    class NestedSampling(nn.Module):
        def forward(
            self, a: torch.Tensor, ga: torch.Tensor, gb: torch.Tensor
        ) -> torch.Tensor:
            first = F.grid_sample(a, ga, align_corners=False)
            second = F.grid_sample(first, gb, align_corners=False)
            return first + second

    gm = fx.symbolic_trace(NestedSampling().eval())
    inputs = [
        torch.randn(2, 3, 5, 6),
        torch.rand(2, 5, 6, 2) * 2 - 1,
        torch.rand(2, 5, 6, 2) * 2 - 1,
    ]
    propagate_metadata(gm, tuple(inputs))
    assert vectorize_isomorphic_streams(gm) == []
    assert len(_grid_sample_calls(gm)) == 2


def test_grid_sample_refuses_when_insertion_would_cross_a_consumer() -> None:
    torch.manual_seed(14)

    class LateGridBranch(nn.Module):
        def forward(
            self,
            a: torch.Tensor,
            ga: torch.Tensor,
            b: torch.Tensor,
            gb_in: torch.Tensor,
        ) -> torch.Tensor:
            early = torch.relu(F.grid_sample(a, ga, align_corners=False))
            late_grid = gb_in * 0.5
            late = F.grid_sample(b, late_grid, align_corners=False)
            return early + late

    gm = fx.symbolic_trace(LateGridBranch().eval())
    inputs = [
        torch.randn(2, 3, 5, 6),
        torch.rand(2, 5, 6, 2) * 2 - 1,
        torch.randn(2, 3, 5, 6),
        torch.rand(2, 5, 6, 2) * 2 - 1,
    ]
    propagate_metadata(gm, tuple(inputs))
    assert vectorize_isomorphic_streams(gm) == []
    assert len(_grid_sample_calls(gm)) == 2


def _aten_grid_sampler_spelling() -> object | None:
    """The generic ATen grid_sampler overload torch.export emits, or None."""
    packet = getattr(torch.ops.aten, "grid_sampler", None)
    return getattr(packet, "default", None) if packet is not None else None


def test_exported_aten_grid_sampler_vectorizes_like_eager() -> None:
    """A torch.export graph carrying aten.grid_sampler lands on the same path.

    ``torch.export`` records the grid sampler as an ATen overload with integer
    interpolation/padding modes instead of ``F.grid_sample``; exported VLA
    models must reach the isomorphic-vectorization rewrite unchanged.
    """
    torch.manual_seed(3)
    aten_sampler = _aten_grid_sampler_spelling()
    assert aten_sampler is not None, "torch build lacks aten::grid_sampler.default"

    example_inputs = tuple(_camera_inputs(2))
    ep = torch.export.export(_TwoCameraStreams().eval(), example_inputs, strict=False)
    gm = ingest_model(ep)
    assert len(_grid_sample_calls(gm)) == 0  # the eager spelling is gone
    exported_samplers = [
        n
        for n in gm.graph.nodes
        if n.op == "call_function" and n.target in GRID_SAMPLE_TARGETS
    ]
    assert len(exported_samplers) == 2
    assert all(n.target is aten_sampler for n in exported_samplers)

    propagate_metadata(gm, example_inputs)
    with torch.no_grad():
        ref = gm(*example_inputs)

    events = vectorize_isomorphic_streams(gm)
    assert [event.rule_name for event in events] == [
        "isomorphic_grid_sample_vectorization"
    ]
    merged = [
        n
        for n in gm.graph.nodes
        if n.op == "call_function" and n.target in GRID_SAMPLE_TARGETS
    ]
    assert len(merged) == 1
    # The batched call keeps the ATen spelling and integer mode arguments.
    assert merged[0].target is aten_sampler
    assert merged[0].args[2:] == (0, 0, False)
    assert merged[0].meta["markat_shape"] == (4, 3, 5, 6)
    with torch.no_grad():
        torch.testing.assert_close(ref, gm(*example_inputs), atol=1e-5, rtol=1e-5)


def test_exported_aten_grid_sampler_costs_work_proportional() -> None:
    """The ATen spelling prices through the grid-sample formula, not fallback."""
    from markat.cost_model import RooflineCostModel

    torch.manual_seed(3)
    example_inputs = tuple(_camera_inputs(2))
    ep = torch.export.export(_TwoCameraStreams().eval(), example_inputs, strict=False)
    gm = ingest_model(ep)
    propagate_metadata(gm, example_inputs)
    sampler = next(
        n
        for n in gm.graph.nodes
        if n.op == "call_function" and n.target in GRID_SAMPLE_TARGETS
    )
    flops, _ = RooflineCostModel().estimate_node_cost(sampler, {})
    assert flops == 8.0 * 2 * 3 * 5 * 6


def test_exported_aten_grid_sampler_refuses_mismatched_options() -> None:
    """Integer-mode ATen calls with different options stay unmerged."""
    torch.manual_seed(3)

    class MixedModes(nn.Module):
        def forward(
            self, a: torch.Tensor, ga: torch.Tensor, b: torch.Tensor, gb: torch.Tensor
        ) -> torch.Tensor:
            return F.grid_sample(a, ga, align_corners=False) + F.grid_sample(
                b, gb, mode="nearest", align_corners=False
            )

    example_inputs = tuple(_camera_inputs(2))
    ep = torch.export.export(MixedModes().eval(), example_inputs, strict=False)
    gm = ingest_model(ep)
    propagate_metadata(gm, example_inputs)
    assert vectorize_isomorphic_streams(gm) == []
    assert (
        len(
            [
                n
                for n in gm.graph.nodes
                if n.op == "call_function" and n.target in GRID_SAMPLE_TARGETS
            ]
        )
        == 2
    )


def test_unwrap_split_sequence_rejects_size_and_item_mismatches() -> None:
    """A complete split needs one section per stream and matching indices."""
    root = nn.Module()
    graph = fx.Graph()
    x = graph.placeholder("x")
    # Three consumers but only one declared section: not a complete split.
    short = graph.call_function(torch.split, (x, [4]), {"dim": 0})
    short_items = [graph.call_function(operator.getitem, (short, i)) for i in range(3)]
    graph.output(tuple(short_items))
    gm = fx.GraphModule(root, graph)
    propagate_metadata(gm, (torch.randn(4, 3),))
    assert _try_unwrap_split_sequence(short_items) is None

    # Two consumers that both index section 0: the indices do not match.
    root = nn.Module()
    graph = fx.Graph()
    x = graph.placeholder("x")
    split = graph.call_function(torch.split, (x, [2, 2]), {"dim": 0})
    repeated = [
        graph.call_function(operator.getitem, (split, 0)),
        graph.call_function(operator.getitem, (split, 0)),
    ]
    graph.output(tuple(repeated))
    gm = fx.GraphModule(root, graph)
    propagate_metadata(gm, (torch.randn(4, 3),))
    assert _try_unwrap_split_sequence(repeated) is None


def test_vectorize_skips_module_calls_with_nonstandard_arguments() -> None:
    """A batch-equivariant module call must be a plain single-input call."""
    root = nn.Module()
    root.add_module("norm", nn.LayerNorm(4))
    graph = fx.Graph()
    x = graph.placeholder("x")
    norm = graph.call_module("norm", (x,), {"eps": 1e-5})
    graph.output(norm)
    gm = fx.GraphModule(root, graph)
    x.meta["markat_shape"] = (2, 4)
    norm.meta["markat_shape"] = (2, 4)
    norm.meta["markat_dtype"] = torch.float32

    assert vectorize_isomorphic_streams(gm) == []


def test_vectorize_skips_module_calls_that_change_the_batch_extent() -> None:
    """A module whose output batch differs from its input cannot be zippered."""
    root = nn.Module()
    root.add_module("norm", nn.LayerNorm(4))
    graph = fx.Graph()
    x = graph.placeholder("x")
    norm = graph.call_module("norm", (x,))
    graph.output(norm)
    gm = fx.GraphModule(root, graph)
    x.meta["markat_shape"] = (2, 4)
    norm.meta["markat_shape"] = (3, 4)
    norm.meta["markat_dtype"] = torch.float32

    assert vectorize_isomorphic_streams(gm) == []


def test_vectorize_skips_function_calls_without_node_input() -> None:
    """A registered function call with no node operand is not a stream."""
    root = nn.Module()
    graph = fx.Graph()
    relu = graph.call_function(F.relu, ())
    graph.output(relu)
    gm = fx.GraphModule(root, graph)

    assert vectorize_isomorphic_streams(gm) == []


def test_vectorize_skips_function_calls_that_change_the_batch_extent() -> None:
    """A function whose output batch differs from its input cannot be zippered."""
    root = nn.Module()
    graph = fx.Graph()
    x = graph.placeholder("x")
    relu = graph.call_function(F.relu, (x,))
    graph.output(relu)
    gm = fx.GraphModule(root, graph)
    x.meta["markat_shape"] = (2, 4)
    relu.meta["markat_shape"] = (3, 4)
    relu.meta["markat_dtype"] = torch.float32

    assert vectorize_isomorphic_streams(gm) == []


def test_vectorize_skips_unhashable_function_arguments() -> None:
    """A list-valued keyword makes the grouping key unhashable, so it is skipped."""
    root = nn.Module()
    graph = fx.Graph()
    x = graph.placeholder("x")
    # FX keeps a set-valued keyword as an ordinary set, so the grouping tuple
    # cannot be hashed. Such a call must be skipped rather than crashing.
    options = {"mode": {"bilinear"}}
    first = graph.call_function(F.interpolate, (x,), options)
    second = graph.call_function(F.interpolate, (x,), options)
    graph.output((first, second))
    gm = fx.GraphModule(root, graph)
    for node in (x, first, second):
        node.meta["markat_shape"] = (2, 4, 8, 8)
        node.meta["markat_dtype"] = torch.float32

    assert vectorize_isomorphic_streams(gm) == []


def test_vectorize_skips_streams_sharing_the_same_input_node() -> None:
    """Two identical calls on one input are not independent streams."""
    root = nn.Module()
    graph = fx.Graph()
    x = graph.placeholder("x")
    first = graph.call_function(F.relu, (x,))
    second = graph.call_function(F.relu, (x,))
    graph.output((first, second))
    gm = fx.GraphModule(root, graph)
    for node in (x, first, second):
        node.meta["markat_shape"] = (2, 4)
        node.meta["markat_dtype"] = torch.float32

    assert vectorize_isomorphic_streams(gm) == []
