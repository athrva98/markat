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
    _concrete_shape,
    _grid_sample_group_key,
    _grid_sample_options,
    _hoist_pure_slice_extractions,
    _is_mutating_node,
    _zipper_stage_blocker,
    _sibling_slice_info,
    _target_op_name,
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


# ---------------------------------------------------------------------------
# MKT-1321 slice 1: repeated calls to one leaf submodule on sibling slices
# of a single stacked tensor (``images[:, i]`` per camera) are batched into
# one call. A plain custom tower is decomposed by the auto frontend into its
# children (see the slice-2 outlook); the fixture tower is therefore marked
# ``_markat_is_leaf`` -- the tracer's supported mechanism for keeping a
# structural submodule intact as one ``call_module``.
# ---------------------------------------------------------------------------


class _LeafVisionTower(nn.Module):
    _markat_is_leaf = True

    def __init__(self, in_channels: int = 3, hidden: int = 8, side: int = 8, out_features: int = 16) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_channels, hidden, 3, padding=1)
        self.norm = nn.GroupNorm(2, hidden)
        self.fc = nn.Linear(hidden * side * side, out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = F.relu(self.norm(x))
        return self.fc(x.flatten(1))


class _LeafDropoutTower(nn.Module):
    _markat_is_leaf = True

    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(8, 16)
        self.drop = nn.Dropout(0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.fc(x))


def _tower_calls(gm: fx.GraphModule, target: str = "tower") -> list[fx.Node]:
    return [
        n
        for n in gm.graph.nodes
        if n.op == "call_module" and str(n.target) == target
    ]


def _submodule_declines(gm: fx.GraphModule) -> list[str]:
    return list(gm.meta.get("markat_multistream_submodule_declines", []))


def _ingested_leaf_scene(model: nn.Module, example: torch.Tensor) -> fx.GraphModule:
    gm = ingest_model(model.eval(), example_inputs=(example,))
    propagate_metadata(gm, (example,))
    return gm


def _state_dict_snapshot(gm: fx.GraphModule) -> dict[str, torch.Tensor]:
    return {k: v.detach().clone() for k, v in gm.state_dict().items()}


def _assert_state_dict_unchanged(
    gm: fx.GraphModule, snapshot: dict[str, torch.Tensor]
) -> None:
    after = gm.state_dict()
    assert set(after) == set(snapshot)
    for key, expected in snapshot.items():
        assert torch.equal(after[key], expected), key


def test_vectorize_shared_leaf_tower_on_getitem_slices() -> None:
    torch.manual_seed(1321)

    class Scene(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.tower = _LeafVisionTower()

        def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, ...]:
            a = self.tower(images[:, 0])
            b = self.tower(images[:, 1])
            c = self.tower(images[:, 2])
            return a, b, c

    example = torch.randn(2, 3, 3, 8, 8)
    gm = _ingested_leaf_scene(Scene(), example)
    assert len(_tower_calls(gm)) == 3
    snapshot = _state_dict_snapshot(gm)
    with torch.no_grad():
        ref = gm(example)

    events = vectorize_isomorphic_streams(gm)

    assert [event.rule_name for event in events] == [
        "isomorphic_submodule_stream_batching"
    ]
    assert events[0].phase == "robotics_multistream"
    assert "streams=[3]" in events[0].description
    assert len(_tower_calls(gm)) == 1
    batched = _tower_calls(gm)[0]
    assert batched.meta["markat_shape"] == (6, 16)
    permutes = [
        n for n in gm.graph.nodes if n.op == "call_function" and n.target is torch.permute
    ]
    assert [n.meta["markat_shape"] for n in permutes] == [(3, 2, 3, 8, 8)]
    reshapes = [
        n for n in gm.graph.nodes if n.op == "call_function" and n.target is torch.reshape
    ]
    assert [n.meta["markat_shape"] for n in reshapes] == [(6, 3, 8, 8)]
    split_node = next(
        n for n in gm.graph.nodes if n.op == "call_function" and n.target is torch.split
    )
    assert split_node.args[1] == [2, 2, 2]
    assert split_node.meta["markat_shape"] == (6, 16)
    with torch.no_grad():
        out = gm(example)
    assert len(out) == 3
    for expected, actual in zip(ref, out):
        assert actual.shape == (2, 16)
        assert actual.dtype == torch.float32
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
    _assert_state_dict_unchanged(gm, snapshot)
    gm.graph.lint()


def test_vectorize_shared_leaf_tower_on_select_slices() -> None:
    torch.manual_seed(1322)

    class Scene(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.tower = _LeafVisionTower()

        def forward(self, images: torch.Tensor) -> torch.Tensor:
            a = self.tower(torch.select(images, 1, 0))
            b = self.tower(torch.select(images, 1, 1))
            c = self.tower(torch.select(images, 1, 2))
            return a + b + c

    example = torch.randn(2, 3, 3, 8, 8)
    gm = _ingested_leaf_scene(Scene(), example)
    assert len(_tower_calls(gm)) == 3
    with torch.no_grad():
        ref = gm(example)
    events = vectorize_isomorphic_streams(gm)
    assert [event.rule_name for event in events] == [
        "isomorphic_submodule_stream_batching"
    ]
    assert len(_tower_calls(gm)) == 1
    with torch.no_grad():
        torch.testing.assert_close(gm(example), ref, atol=1e-5, rtol=1e-5)
    gm.graph.lint()


def test_vectorize_shared_leaf_tower_on_narrow_squeeze_slices() -> None:
    torch.manual_seed(1323)

    class Scene(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.tower = _LeafVisionTower()

        def forward(self, images: torch.Tensor) -> torch.Tensor:
            a = self.tower(torch.narrow(images, 1, 0, 1).squeeze(1))
            b = self.tower(torch.narrow(images, 1, 1, 1).squeeze(1))
            c = self.tower(torch.narrow(images, 1, 2, 1).squeeze(1))
            return a + b + c

    example = torch.randn(2, 3, 3, 8, 8)
    gm = _ingested_leaf_scene(Scene(), example)
    assert len(_tower_calls(gm)) == 3
    with torch.no_grad():
        ref = gm(example)
    events = vectorize_isomorphic_streams(gm)
    assert [event.rule_name for event in events] == [
        "isomorphic_submodule_stream_batching"
    ]
    assert len(_tower_calls(gm)) == 1
    with torch.no_grad():
        torch.testing.assert_close(gm(example), ref, atol=1e-5, rtol=1e-5)
    gm.graph.lint()


def test_vectorize_shared_leaf_tower_on_dim0_getitem_slices() -> None:
    torch.manual_seed(1324)

    class Scene(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.tower = _LeafVisionTower()

        def forward(self, images: torch.Tensor) -> torch.Tensor:
            a = self.tower(images[0])
            b = self.tower(images[1])
            c = self.tower(images[2])
            return a + b + c

    example = torch.randn(3, 2, 3, 8, 8)
    gm = _ingested_leaf_scene(Scene(), example)
    assert len(_tower_calls(gm)) == 3
    with torch.no_grad():
        ref = gm(example)
    events = vectorize_isomorphic_streams(gm)
    assert [event.rule_name for event in events] == [
        "isomorphic_submodule_stream_batching"
    ]
    assert len(_tower_calls(gm)) == 1
    assert not [
        n for n in gm.graph.nodes if n.op == "call_function" and n.target is torch.permute
    ]
    batched = _tower_calls(gm)[0]
    assert batched.meta["markat_shape"] == (6, 16)
    with torch.no_grad():
        torch.testing.assert_close(gm(example), ref, atol=1e-5, rtol=1e-5)
    gm.graph.lint()


def test_submodule_batching_skipped_by_rewrite_key() -> None:
    torch.manual_seed(1325)

    class Scene(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.tower = _LeafVisionTower()

        def forward(self, images: torch.Tensor) -> torch.Tensor:
            return self.tower(images[:, 0]) + self.tower(images[:, 1])

    example = torch.randn(2, 2, 3, 8, 8)
    gm = _ingested_leaf_scene(Scene(), example)
    events = vectorize_isomorphic_streams(
        gm,
        skip_rewrites={"robotics_multistream:isomorphic_submodule_stream_batching:0"},
    )
    assert events == []
    assert len(_tower_calls(gm)) == 2
    assert _submodule_declines(gm) == []


def test_submodule_streams_decline_separate_instances() -> None:
    # MKT-1307 F4: distinct targets are distinct instances with distinct
    # weights, so one batched call cannot serve them.
    torch.manual_seed(1326)

    class Scene(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.t0 = _LeafVisionTower()
            self.t1 = _LeafVisionTower()
            self.t2 = _LeafVisionTower()

        def forward(self, images: torch.Tensor) -> torch.Tensor:
            return self.t0(images[:, 0]) + self.t1(images[:, 1]) + self.t2(images[:, 2])

    example = torch.randn(2, 3, 3, 8, 8)
    gm = _ingested_leaf_scene(Scene(), example)
    with torch.no_grad():
        ref = gm(example)
    events = vectorize_isomorphic_streams(gm)
    assert events == []
    assert len(_tower_calls(gm, "t0")) == 1
    assert len(_tower_calls(gm, "t1")) == 1
    assert len(_tower_calls(gm, "t2")) == 1
    declines = _submodule_declines(gm)
    assert len(declines) == 1
    assert "distinct submodule targets" in declines[0]
    assert "t0" in declines[0] and "t1" in declines[0] and "t2" in declines[0]
    with torch.no_grad():
        torch.testing.assert_close(gm(example), ref, atol=1e-6, rtol=1e-6)


def test_submodule_streams_decline_non_sibling_inputs() -> None:
    torch.manual_seed(1327)

    class Scene(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.tower = _LeafVisionTower()

        def forward(
            self, a: torch.Tensor, b: torch.Tensor
        ) -> torch.Tensor:
            return self.tower(a) + self.tower(b)

    example_a = torch.randn(2, 3, 8, 8)
    example_b = torch.randn(2, 3, 8, 8)
    gm = ingest_model(Scene().eval(), example_inputs=(example_a, example_b))
    propagate_metadata(gm, (example_a, example_b))
    events = vectorize_isomorphic_streams(gm)
    assert events == []
    assert len(_tower_calls(gm)) == 2
    declines = _submodule_declines(gm)
    assert any("not sibling slices of one stacked tensor" in d for d in declines)


def test_submodule_streams_decline_incomplete_camera_set() -> None:
    torch.manual_seed(1328)

    class Scene(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.tower = _LeafVisionTower()

        def forward(self, images: torch.Tensor) -> torch.Tensor:
            return self.tower(images[:, 0]) + self.tower(images[:, 2])

    example = torch.randn(2, 3, 3, 8, 8)
    gm = _ingested_leaf_scene(Scene(), example)
    with torch.no_grad():
        ref = gm(example)
    events = vectorize_isomorphic_streams(gm)
    assert events == []
    assert len(_tower_calls(gm)) == 2
    declines = _submodule_declines(gm)
    assert any("incomplete camera set" in d for d in declines)
    with torch.no_grad():
        torch.testing.assert_close(gm(example), ref, atol=1e-6, rtol=1e-6)


def test_submodule_streams_decline_different_stacked_sources() -> None:
    torch.manual_seed(1329)

    class Scene(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.tower = _LeafVisionTower()

        def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            return self.tower(x[:, 0]) + self.tower(y[:, 0])

    example_x = torch.randn(2, 3, 3, 8, 8)
    example_y = torch.randn(2, 3, 3, 8, 8)
    gm = ingest_model(Scene().eval(), example_inputs=(example_x, example_y))
    propagate_metadata(gm, (example_x, example_y))
    events = vectorize_isomorphic_streams(gm)
    assert events == []
    assert len(_tower_calls(gm)) == 2
    assert any("one stacked source" in d for d in _submodule_declines(gm))


def test_submodule_streams_decline_different_stack_dims() -> None:
    torch.manual_seed(1330)

    class TinyTower(nn.Module):
        _markat_is_leaf = True

        def __init__(self) -> None:
            super().__init__()
            self.fc = nn.Linear(8, 4)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.fc(x)

    class Scene(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.tower = TinyTower()

        def forward(self, images: torch.Tensor) -> torch.Tensor:
            # images[0] drops dim 0, images[:, 0] drops dim 1; both are
            # (3, 8) but they are not slices along one shared stack dim.
            return self.tower(images[0]) + self.tower(images[:, 0])

    example = torch.randn(3, 3, 8)
    gm = _ingested_leaf_scene(Scene(), example)
    events = vectorize_isomorphic_streams(gm)
    assert events == []
    assert len(_tower_calls(gm)) == 2
    assert any("one stacked source" in d for d in _submodule_declines(gm))


def test_submodule_streams_decline_shared_slice_input() -> None:
    torch.manual_seed(1331)

    class Scene(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.tower = _LeafVisionTower()

        def forward(self, images: torch.Tensor) -> torch.Tensor:
            shared = images[:, 0]
            return self.tower(shared) + self.tower(shared)

    example = torch.randn(2, 3, 3, 8, 8)
    gm = _ingested_leaf_scene(Scene(), example)
    events = vectorize_isomorphic_streams(gm)
    assert events == []
    assert len(_tower_calls(gm)) == 2
    assert any("share an input" in d for d in _submodule_declines(gm))


def test_submodule_streams_decline_training_rng_tower() -> None:
    torch.manual_seed(1332)

    class Scene(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.tower = _LeafDropoutTower()

        def forward(self, images: torch.Tensor) -> torch.Tensor:
            return self.tower(images[:, 0]) + self.tower(images[:, 1])

    example = torch.randn(2, 2, 8)
    gm = _ingested_leaf_scene(Scene(), example)
    gm.tower.train()
    node_count = len(list(gm.graph.nodes))
    events = vectorize_isomorphic_streams(gm)
    assert events == []
    assert len(_tower_calls(gm)) == 2
    assert len(list(gm.graph.nodes)) == node_count
    declines = _submodule_declines(gm)
    assert any("RNG" in d for d in declines)


def test_submodule_streams_decline_training_tower() -> None:
    torch.manual_seed(1333)

    class TinyTower(nn.Module):
        _markat_is_leaf = True

        def __init__(self) -> None:
            super().__init__()
            self.fc = nn.Linear(8, 16)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.fc(x)

    class Scene(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.tower = TinyTower()

        def forward(self, images: torch.Tensor) -> torch.Tensor:
            return self.tower(images[:, 0]) + self.tower(images[:, 1])

    example = torch.randn(2, 2, 8)
    gm = _ingested_leaf_scene(Scene(), example)
    gm.tower.train()
    events = vectorize_isomorphic_streams(gm)
    assert events == []
    assert len(_tower_calls(gm)) == 2
    assert any("training-mode submodule" in d for d in _submodule_declines(gm))


def test_submodule_streams_decline_hooked_tower() -> None:
    torch.manual_seed(1334)

    class Scene(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.tower = _LeafVisionTower()

        def forward(self, images: torch.Tensor) -> torch.Tensor:
            return self.tower(images[:, 0]) + self.tower(images[:, 1])

    example = torch.randn(2, 2, 3, 8, 8)
    gm = _ingested_leaf_scene(Scene(), example)
    gm.tower.register_forward_hook(lambda module, args, output: output)
    events = vectorize_isomorphic_streams(gm)
    assert events == []
    assert len(_tower_calls(gm)) == 2
    assert any("forward hooks" in d for d in _submodule_declines(gm))


def test_submodule_streams_decline_live_source_mutation() -> None:
    # Reviewer repro (MKT-1321 fix round 1): slices are extracted, then a
    # live ``images.mul_(0)`` (whose result feeds the output) zeroes the
    # shared storage before the tower calls. Original calls read the slice
    # views after the mutation; a batched clone inserted after the source
    # would snapshot the pre-mutation values and silently change numerics.
    torch.manual_seed(1401)

    class Scene(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.tower = _LeafVisionTower()

        def forward(
            self, images: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            s0 = images[:, 0]
            s1 = images[:, 1]
            zeroed = images.mul_(0)
            a = self.tower(s0)
            b = self.tower(s1)
            return a, b, zeroed[:, 0]

    example = torch.randn(2, 2, 3, 8, 8)
    gm = _ingested_leaf_scene(Scene(), example)
    with torch.no_grad():
        ref = gm(example.clone())
    events = vectorize_isomorphic_streams(gm)
    assert events == []
    assert len(_tower_calls(gm)) == 2
    declines = _submodule_declines(gm)
    assert any("in-place mutation of the stacked source" in d for d in declines)
    with torch.no_grad():
        out = gm(example.clone())
    for expected, actual in zip(ref, out):
        assert torch.equal(actual, expected)


def test_submodule_streams_batches_on_rebound_mutated_source() -> None:
    # The rebound form is safe: ``images = images.relu_()`` produces the
    # stacked source itself, slices hang off the relu_ node, and the batched
    # clone (inserted after that node) snapshots post-mutation values,
    # exactly like the original slice views.
    torch.manual_seed(1402)

    class Scene(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.tower = _LeafVisionTower()

        def forward(self, images: torch.Tensor) -> torch.Tensor:
            images = images.relu_()
            return self.tower(images[:, 0]) + self.tower(images[:, 1])

    example = torch.randn(2, 2, 3, 8, 8)
    gm = _ingested_leaf_scene(Scene(), example)
    with torch.no_grad():
        ref = gm(example.clone())
    events = vectorize_isomorphic_streams(gm)
    assert [event.rule_name for event in events] == [
        "isomorphic_submodule_stream_batching"
    ]
    assert len(_tower_calls(gm)) == 1
    assert not any(
        "in-place mutation" in d for d in _submodule_declines(gm)
    )
    with torch.no_grad():
        torch.testing.assert_close(
            gm(example.clone()), ref, atol=1e-5, rtol=1e-5
        )
    gm.graph.lint()


def test_submodule_streams_decline_forward_pre_hooked_tower() -> None:
    torch.manual_seed(1403)

    class Scene(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.tower = _LeafVisionTower()

        def forward(self, images: torch.Tensor) -> torch.Tensor:
            return self.tower(images[:, 0]) + self.tower(images[:, 1])

    example = torch.randn(2, 2, 3, 8, 8)
    gm = _ingested_leaf_scene(Scene(), example)
    gm.tower.register_forward_pre_hook(lambda module, args: args)
    events = vectorize_isomorphic_streams(gm)
    assert events == []
    assert len(_tower_calls(gm)) == 2
    assert any("forward pre-hooks" in d for d in _submodule_declines(gm))


def test_submodule_clone_protects_source_from_inplace_tower() -> None:
    # Clone-necessity pin: the tower relu_s its input in place. In the
    # original graph that writes through the slice views into the stacked
    # source; batched, it must act on the clone so the source (and its
    # other consumers, here ``total`` computed before the calls) is
    # unaffected and per-camera outputs still match.
    torch.manual_seed(1404)

    class InplaceTower(nn.Module):
        _markat_is_leaf = True

        def __init__(self) -> None:
            super().__init__()
            self.fc = nn.Linear(8, 16)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.fc(x.relu_())

    class Scene(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.tower = InplaceTower()

        def forward(
            self, images: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            total = images.sum()
            a = self.tower(images[:, 0])
            b = self.tower(images[:, 1])
            return a, b, total

    example = torch.randn(2, 2, 8)
    gm = _ingested_leaf_scene(Scene(), example)
    with torch.no_grad():
        ref = gm(example.clone())
    events = vectorize_isomorphic_streams(gm)
    assert [event.rule_name for event in events] == [
        "isomorphic_submodule_stream_batching"
    ]
    assert len(_tower_calls(gm)) == 1
    batched_input = example.clone()
    with torch.no_grad():
        out = gm(batched_input)
    for expected, actual in zip(ref, out):
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
    # The in-place tower op hit the clone, not the caller's stacked tensor.
    assert torch.equal(batched_input, example)
    gm.graph.lint()


def test_mutation_node_helpers_cover_spellings() -> None:
    assert _target_op_name("mul_") == "mul_"
    assert _target_op_name("aten.mul_.Tensor") == "mul_"
    assert _target_op_name("aten::mul_.Tensor") == "mul_"
    assert _target_op_name(torch.ops.aten.mul_.Tensor) == "mul_"
    assert _target_op_name(torch.ops.aten.mul.Tensor) == "mul"
    assert _target_op_name(F.relu) == "relu"

    root = nn.Module()
    graph = fx.Graph()
    x = graph.placeholder("x")
    setitem = graph.call_function(operator.setitem, (x, 0, x))
    inplace_relu = graph.call_function(F.relu, (x,), {"inplace": True})
    plain_relu = graph.call_function(F.relu, (x,), {"inplace": False})
    aten_mul = graph.call_function(torch.ops.aten.mul_.Tensor, (x, x))
    graph.output(x)
    fx.GraphModule(root, graph)
    assert _is_mutating_node(setitem)
    assert _is_mutating_node(inplace_relu)
    assert not _is_mutating_node(plain_relu)
    assert _is_mutating_node(aten_mul)


def test_submodule_streams_batch_with_unused_view_of_source() -> None:
    # A non-mutating view of the stacked source that is not a group input
    # joins the alias set during the forward scan without declining.
    torch.manual_seed(1405)

    class Scene(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.tower = _LeafVisionTower()

        def forward(self, images: torch.Tensor) -> torch.Tensor:
            _unused_view = images.permute(1, 0, 2, 3, 4)
            return self.tower(images[:, 0]) + self.tower(images[:, 1])

    example = torch.randn(2, 2, 3, 8, 8)
    gm = _ingested_leaf_scene(Scene(), example)
    with torch.no_grad():
        ref = gm(example)
    events = vectorize_isomorphic_streams(gm)
    assert [event.rule_name for event in events] == [
        "isomorphic_submodule_stream_batching"
    ]
    assert len(_tower_calls(gm)) == 1
    with torch.no_grad():
        torch.testing.assert_close(gm(example), ref, atol=1e-5, rtol=1e-5)


def _manual_slice_graph(build) -> tuple[fx.GraphModule, fx.Node, fx.Node]:
    root = nn.Module()
    graph = fx.Graph()
    x = graph.placeholder("x")
    x.meta["markat_shape"] = (2, 3, 3, 8, 8)
    x.meta["markat_dtype"] = torch.float32
    node = build(graph, x)
    graph.output(node)
    return fx.GraphModule(root, graph), x, node


def test_sibling_slice_info_accepts_fixture_forms() -> None:
    _, x, node = _manual_slice_graph(
        lambda g, x: g.call_function(operator.getitem, (x, (slice(None), 2)))
    )
    assert _sibling_slice_info(node) == (x, 1, 2)

    _, x, node = _manual_slice_graph(
        lambda g, x: g.call_function(operator.getitem, (x, -1))
    )
    assert _sibling_slice_info(node) == (x, 0, 1)

    _, x, node = _manual_slice_graph(
        lambda g, x: g.call_function(torch.select, (x, 1, 0))
    )
    assert _sibling_slice_info(node) == (x, 1, 0)

    _, x, node = _manual_slice_graph(
        lambda g, x: g.call_method("select", (x, 1, 1))
    )
    assert _sibling_slice_info(node) == (x, 1, 1)

    def narrow_fn_squeeze_method(g: fx.Graph, x: fx.Node) -> fx.Node:
        narrow = g.call_function(torch.narrow, (x, 1, 2, 1))
        return g.call_method("squeeze", (narrow, 1))

    _, x, node = _manual_slice_graph(narrow_fn_squeeze_method)
    assert _sibling_slice_info(node) == (x, 1, 2)

    def narrow_method_squeeze_fn(g: fx.Graph, x: fx.Node) -> fx.Node:
        narrow = g.call_method("narrow", (x, 1, 0, 1))
        return g.call_function(torch.squeeze, (narrow, 1))

    _, x, node = _manual_slice_graph(narrow_method_squeeze_fn)
    assert _sibling_slice_info(node) == (x, 1, 0)


def test_sibling_slice_info_rejects_non_fixture_forms() -> None:
    builders = [
        # Two integer indices drop two dims at once.
        lambda g, x: g.call_function(operator.getitem, (x, (0, 1))),
        # A strided slice is not a whole-camera slice.
        lambda g, x: g.call_function(
            operator.getitem, (x, (slice(None, None, 2), 0))
        ),
        # Index past the end of dim 0.
        lambda g, x: g.call_function(operator.getitem, (x, 5)),
        # Select dimension out of range.
        lambda g, x: g.call_function(torch.select, (x, 9, 0)),
        # Select index out of range.
        lambda g, x: g.call_function(torch.select, (x, 1, 9)),
        # Squeeze without an explicit dim is ambiguous.
        lambda g, x: g.call_method(
            "squeeze", (g.call_function(torch.narrow, (x, 1, 0, 1)),)
        ),
        # Narrow of length 2 keeps a stack dim the tower cannot consume.
        lambda g, x: g.call_method(
            "squeeze", (g.call_function(torch.narrow, (x, 1, 0, 2)), 1)
        ),
        # A plain placeholder is not a slice at all.
        lambda g, x: x,
        # Squeeze of a non-narrow node has no narrow chain to unpack.
        lambda g, x: g.call_method("squeeze", (x, 1)),
        # Squeeze dim must be an integer stack dim.
        lambda g, x: g.call_method(
            "squeeze", (g.call_function(torch.narrow, (x, 1, 0, 1)), "dim")
        ),
    ]
    for build in builders:
        _, _, node = _manual_slice_graph(build)
        assert _sibling_slice_info(node) is None

    # Non-concrete (symbolic) source shape cannot be reshaped to a batch.
    _, x, node = _manual_slice_graph(
        lambda g, x: g.call_function(operator.getitem, (x, (slice(None), 0)))
    )
    batch = sympy.Symbol("batch", integer=True, positive=True)
    x.meta["markat_shape"] = (batch, 3, 3, 8, 8)
    assert _sibling_slice_info(node) is None

    assert _concrete_shape(None) is None


def test_submodule_streams_decline_dependent_calls() -> None:
    root = nn.Module()
    root.add_module("tower", _LeafDropoutTower())
    root.tower.eval()
    graph = fx.Graph()
    x = graph.placeholder("x")
    x.meta["markat_shape"] = (2, 3, 8)
    x.meta["markat_dtype"] = torch.float32
    slice0 = graph.call_function(operator.getitem, (x, (slice(None), 0)))
    first = graph.call_module("tower", (slice0,))
    relu = graph.call_function(F.relu, (first,))
    second = graph.call_module("tower", (relu,))
    graph.output(second)
    gm = fx.GraphModule(root, graph)
    for node in (slice0, first, relu, second):
        node.meta["markat_shape"] = (2, 8)
        node.meta["markat_dtype"] = torch.float32
    # The tower submodule is an eval-mode leaf here; the refusal must come
    # from the dependency between the two calls, not from the purity audit.
    events = vectorize_isomorphic_streams(gm)
    assert events == []
    assert any("dependent" in d for d in _submodule_declines(gm))


def test_submodule_streams_decline_slice_shape_mismatch() -> None:
    root = nn.Module()
    root.add_module("tower", _LeafDropoutTower())
    root.tower.eval()
    graph = fx.Graph()
    x = graph.placeholder("x")
    x.meta["markat_shape"] = (2, 3, 3, 8, 8)
    x.meta["markat_dtype"] = torch.float32
    first_slice = graph.call_function(operator.getitem, (x, (slice(None), 0)))
    second_slice = graph.call_function(operator.getitem, (x, (slice(None), 1)))
    # Metadata claims a wider per-camera tensor than dropping the stack dim
    # of the source could produce; batching would need a reshape that does
    # not exist, so the group must be declined.
    for slice_node in (first_slice, second_slice):
        slice_node.meta["markat_shape"] = (2, 9, 8, 8)
        slice_node.meta["markat_dtype"] = torch.float32
    first = graph.call_module("tower", (first_slice,))
    second = graph.call_module("tower", (second_slice,))
    graph.output((first, second))
    gm = fx.GraphModule(root, graph)
    for node in (first, second):
        node.meta["markat_shape"] = (2, 16)
        node.meta["markat_dtype"] = torch.float32
    events = vectorize_isomorphic_streams(gm)
    assert events == []
    assert any("does not match" in d for d in _submodule_declines(gm))


def test_submodule_streams_skip_module_call_with_kwargs() -> None:
    root = nn.Module()
    root.add_module("tower", _LeafDropoutTower())
    root.tower.eval()
    graph = fx.Graph()
    x = graph.placeholder("x")
    x.meta["markat_shape"] = (2, 8)
    x.meta["markat_dtype"] = torch.float32
    node = graph.call_module("tower", (x,), {"eps": 1e-5})
    node.meta["markat_shape"] = (2, 16)
    node.meta["markat_dtype"] = torch.float32
    graph.output(node)
    gm = fx.GraphModule(root, graph)
    assert vectorize_isomorphic_streams(gm) == []
    assert _submodule_declines(gm) == []


def test_submodule_streams_skip_module_call_without_shapes() -> None:
    root = nn.Module()
    root.add_module("tower", _LeafDropoutTower())
    root.tower.eval()
    graph = fx.Graph()
    x = graph.placeholder("x")
    node = graph.call_module("tower", (x,))
    graph.output(node)
    gm = fx.GraphModule(root, graph)
    assert vectorize_isomorphic_streams(gm) == []
    assert _submodule_declines(gm) == []


def test_submodule_streams_skip_unknown_module_target() -> None:
    root = nn.Module()
    graph = fx.Graph()
    x = graph.placeholder("x")
    graph.output(x)
    gm = fx.GraphModule(root, graph)
    # Nodes are appended after construction via ``create_node`` (``call_module``
    # validates the target against the owning module): a ``call_module`` to a
    # target the root does not own is the malformed graph under test.
    graph.create_node("call_module", "missing", (x,), {})
    graph.create_node("call_module", "missing", (x,), {})
    assert vectorize_isomorphic_streams(gm) == []


# ---------------------------------------------------------------------------
# MKT-1332 (#256 slice 2): a plain (non-leaf) custom tower is decomposed by
# the auto frontend into tower.conv -> tower.norm -> relu -> flatten ->
# tower.fc, with the per-camera slice extractions interleaved between the
# stages. The generic zipper's insertion guard (the batched stage must land
# after its latest input but before its earliest consumer) therefore fires
# only on the final Linear. Slice 2 hoists the pure slice-extraction nodes
# to immediately after the stacked source (stable reschedule, mutation
# window re-derived from the slice-1 guard) so every stage can zipper, and
# re-derives the mutation/hook/training guards at stage level in the zipper.
# ---------------------------------------------------------------------------


class _PlainVisionTower(nn.Module):
    def __init__(self, in_channels: int = 3, hidden: int = 8, side: int = 8, out_features: int = 16) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_channels, hidden, 3, padding=1)
        self.norm = nn.GroupNorm(2, hidden)
        self.fc = nn.Linear(hidden * side * side, out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = F.relu(self.norm(x))
        return self.fc(x.flatten(1))


def _stage_module_calls(gm: fx.GraphModule, target: str) -> list[fx.Node]:
    return [
        n
        for n in gm.graph.nodes
        if n.op == "call_module" and str(n.target) == target
    ]


def _relu_calls(gm: fx.GraphModule) -> list[fx.Node]:
    return [
        n
        for n in gm.graph.nodes
        if n.op == "call_function" and n.target is F.relu
    ]


def _flatten_method_calls(gm: fx.GraphModule) -> list[fx.Node]:
    return [
        n
        for n in gm.graph.nodes
        if n.op == "call_method" and n.target == "flatten"
    ]


def _source_slice_positions(gm: fx.GraphModule) -> list[int]:
    positions = []
    for idx, node in enumerate(gm.graph.nodes):
        info = _sibling_slice_info(node)
        if info is not None and info[0].op == "placeholder":
            positions.append(idx)
    return positions


def test_vectorize_decomposed_tower_on_getitem_slices() -> None:
    torch.manual_seed(1332)

    class Scene(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.tower = _PlainVisionTower()

        def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, ...]:
            a = self.tower(images[:, 0])
            b = self.tower(images[:, 1])
            c = self.tower(images[:, 2])
            return a, b, c

    example = torch.randn(2, 3, 3, 8, 8)
    gm = _ingested_leaf_scene(Scene(), example)
    # Pre-fix census: no call_module[tower]; every decomposed stage x3.
    assert len(_stage_module_calls(gm, "tower.conv")) == 3
    assert len(_stage_module_calls(gm, "tower.norm")) == 3
    assert len(_relu_calls(gm)) == 3
    assert len(_flatten_method_calls(gm)) == 3
    assert len(_stage_module_calls(gm, "tower.fc")) == 3
    assert _source_slice_positions(gm) == [1, 7, 13]
    snapshot = _state_dict_snapshot(gm)
    with torch.no_grad():
        ref = gm(example.clone())

    events = vectorize_isomorphic_streams(gm)

    assert [event.rule_name for event in events] == [
        "isomorphic_stream_batch_vectorization"
    ]
    assert events[0].description == (
        "Vectorized 5 parallel sensor/camera stage(s) (streams=[3]) "
        "into single batched execution"
    )
    # Every stage batched once, at the 3x batch width.
    assert len(_stage_module_calls(gm, "tower.conv")) == 1
    assert len(_stage_module_calls(gm, "tower.norm")) == 1
    assert len(_relu_calls(gm)) == 1
    assert len(_flatten_method_calls(gm)) == 1
    assert len(_stage_module_calls(gm, "tower.fc")) == 1
    assert _stage_module_calls(gm, "tower.conv")[0].meta["markat_shape"] == (6, 8, 8, 8)
    assert _stage_module_calls(gm, "tower.norm")[0].meta["markat_shape"] == (6, 8, 8, 8)
    assert _stage_module_calls(gm, "tower.fc")[0].meta["markat_shape"] == (6, 16)
    # Slices hoisted to immediately after the stacked source placeholder.
    assert _source_slice_positions(gm) == [1, 2, 3]
    with torch.no_grad():
        out = gm(example.clone())
    assert len(out) == 3
    for expected, actual in zip(ref, out):
        assert actual.shape == (2, 16)
        assert actual.dtype == torch.float32
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
    _assert_state_dict_unchanged(gm, snapshot)
    gm.graph.lint()


def test_vectorize_decomposed_tower_on_select_slices() -> None:
    torch.manual_seed(1333)

    class Scene(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.tower = _PlainVisionTower()

        def forward(self, images: torch.Tensor) -> torch.Tensor:
            a = self.tower(torch.select(images, 1, 0))
            b = self.tower(torch.select(images, 1, 1))
            c = self.tower(torch.select(images, 1, 2))
            return a + b + c

    example = torch.randn(2, 3, 3, 8, 8)
    gm = _ingested_leaf_scene(Scene(), example)
    assert len(_stage_module_calls(gm, "tower.conv")) == 3
    with torch.no_grad():
        ref = gm(example.clone())
    events = vectorize_isomorphic_streams(gm)
    assert [event.rule_name for event in events] == [
        "isomorphic_stream_batch_vectorization"
    ]
    assert len(_stage_module_calls(gm, "tower.conv")) == 1
    assert len(_stage_module_calls(gm, "tower.fc")) == 1
    with torch.no_grad():
        torch.testing.assert_close(gm(example.clone()), ref, atol=1e-5, rtol=1e-5)
    gm.graph.lint()


def test_vectorize_decomposed_tower_on_narrow_squeeze_slices() -> None:
    torch.manual_seed(1334)

    class Scene(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.tower = _PlainVisionTower()

        def forward(self, images: torch.Tensor) -> torch.Tensor:
            a = self.tower(torch.narrow(images, 1, 0, 1).squeeze(1))
            b = self.tower(torch.narrow(images, 1, 1, 1).squeeze(1))
            c = self.tower(torch.narrow(images, 1, 2, 1).squeeze(1))
            return a + b + c

    example = torch.randn(2, 3, 3, 8, 8)
    gm = _ingested_leaf_scene(Scene(), example)
    assert len(_stage_module_calls(gm, "tower.conv")) == 3
    with torch.no_grad():
        ref = gm(example.clone())
    events = vectorize_isomorphic_streams(gm)
    assert [event.rule_name for event in events] == [
        "isomorphic_stream_batch_vectorization"
    ]
    assert len(_stage_module_calls(gm, "tower.conv")) == 1
    assert len(_stage_module_calls(gm, "tower.fc")) == 1
    with torch.no_grad():
        torch.testing.assert_close(gm(example.clone()), ref, atol=1e-5, rtol=1e-5)
    gm.graph.lint()


def test_vectorize_decomposed_tower_subset_of_cameras() -> None:
    # Hoisting does not require the complete camera set: the zipper cats
    # whichever slices feed the stage, so cameras 0 and 2 batch together.
    torch.manual_seed(1335)

    class Scene(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.tower = _PlainVisionTower()

        def forward(self, images: torch.Tensor) -> torch.Tensor:
            return self.tower(images[:, 0]) + self.tower(images[:, 2])

    example = torch.randn(2, 3, 3, 8, 8)
    gm = _ingested_leaf_scene(Scene(), example)
    assert len(_stage_module_calls(gm, "tower.conv")) == 2
    with torch.no_grad():
        ref = gm(example.clone())
    events = vectorize_isomorphic_streams(gm)
    assert [event.rule_name for event in events] == [
        "isomorphic_stream_batch_vectorization"
    ]
    assert "streams=[2]" in events[0].description
    assert len(_stage_module_calls(gm, "tower.conv")) == 1
    assert _stage_module_calls(gm, "tower.conv")[0].meta["markat_shape"] == (4, 8, 8, 8)
    with torch.no_grad():
        torch.testing.assert_close(gm(example.clone()), ref, atol=1e-5, rtol=1e-5)
    gm.graph.lint()


def test_decomposed_tower_declines_live_mutation_before_slices() -> None:
    # ``images.mul_(0)`` sits between the stacked source and the slice
    # extractions, and its result is live in the output. Hoisting the slices
    # above it (and cat-ing them there) would snapshot pre-mutation values
    # the original per-camera stages never see, so the hoist and the
    # first-stage batching must decline, recorded in the declines meta.
    # Downstream stages may still batch: their inputs are post-mutation
    # conv intermediates, already materialized when their ``cat`` runs.
    torch.manual_seed(1336)

    class Scene(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.tower = _PlainVisionTower()

        def forward(
            self, images: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            zeroed = images.mul_(0)
            a = self.tower(images[:, 0])
            b = self.tower(images[:, 1])
            c = self.tower(images[:, 2])
            return a, b, c, zeroed[:, 0]

    example = torch.randn(2, 3, 3, 8, 8)
    # Ingest executes the model once; give it a clone so the live
    # ``mul_`` cannot zero the pristine example used below.
    gm = _ingested_leaf_scene(Scene(), example.clone())
    assert len(_stage_module_calls(gm, "tower.conv")) == 3
    with torch.no_grad():
        ref = gm(example.clone())
    events = vectorize_isomorphic_streams(gm)
    # The slice-fed first stage declines; downstream stages batch on the
    # post-mutation conv intermediates, which are already materialized.
    assert len(_stage_module_calls(gm, "tower.conv")) == 3
    assert any(
        "in-place mutation of the stacked source" in d
        for d in _submodule_declines(gm)
    )
    # No hoist past the mutation: the first source slice still sits after
    # the ``mul_`` node in graph order.
    mul_positions = [
        idx
        for idx, node in enumerate(gm.graph.nodes)
        if node.op == "call_method" and node.target == "mul_"
    ]
    assert mul_positions
    assert min(_source_slice_positions(gm)) > mul_positions[0]
    with torch.no_grad():
        out = gm(example.clone())
    for expected, actual in zip(ref[:3], out[:3]):
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
    assert torch.equal(out[3], ref[3])
    gm.graph.lint()


def test_decomposed_tower_declines_live_mutation_after_slices() -> None:
    # Slices are extracted first, then a live ``images.mul_(0)`` zeroes the
    # shared storage before the tower stages read the slice views. A batched
    # ``cat`` inserted after the last slice would snapshot pre-mutation
    # values, so the first stage must decline even though no hoist is
    # needed to group the slices.
    torch.manual_seed(1337)

    class Scene(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.tower = _PlainVisionTower()

        def forward(
            self, images: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            s0 = images[:, 0]
            s1 = images[:, 1]
            s2 = images[:, 2]
            zeroed = images.mul_(0)
            a = self.tower(s0)
            b = self.tower(s1)
            c = self.tower(s2)
            return a, b, c, zeroed[:, 0]

    example = torch.randn(2, 3, 3, 8, 8)
    gm = _ingested_leaf_scene(Scene(), example.clone())
    assert len(_stage_module_calls(gm, "tower.conv")) == 3
    with torch.no_grad():
        ref = gm(example.clone())
    events = vectorize_isomorphic_streams(gm)
    # The slice-fed first stage declines; downstream stages batch on the
    # post-mutation conv intermediates, which are already materialized.
    assert len(_stage_module_calls(gm, "tower.conv")) == 3
    assert any(
        "in-place mutation of the stacked source" in d
        for d in _submodule_declines(gm)
    )
    with torch.no_grad():
        out = gm(example.clone())
    for expected, actual in zip(ref[:3], out[:3]):
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
    assert torch.equal(out[3], ref[3])
    gm.graph.lint()


def test_zipper_declines_hooked_stage_module() -> None:
    # Stage-level hook guard: a forward hook on a whitelisted stage module
    # fires once per stream call; batching the stage would fire it once.
    torch.manual_seed(1338)

    class ConvStreams(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv2d(3, 3, 3, padding=1)

        def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            return self.conv(a) + self.conv(b)

    gm = fx.symbolic_trace(ConvStreams().eval())
    propagate_metadata(gm, (torch.randn(2, 3, 8, 8), torch.randn(2, 3, 8, 8)))
    a = torch.randn(2, 3, 8, 8)
    b = torch.randn(2, 3, 8, 8)
    with torch.no_grad():
        ref = gm(a, b)
    hook_calls: list[int] = []

    def counting_hook(module, args, output):
        hook_calls.append(1)
        return output

    gm.conv.register_forward_hook(counting_hook)
    events = vectorize_isomorphic_streams(gm)
    assert events == []
    assert len(_stage_module_calls(gm, "conv")) == 2
    assert any("forward hooks" in d for d in _submodule_declines(gm))
    hook_calls.clear()
    with torch.no_grad():
        out = gm(a, b)
    assert len(hook_calls) == 2
    torch.testing.assert_close(out, ref, atol=1e-6, rtol=1e-6)


def test_vectorize_decomposed_tower_with_nonzippered_middle_stage() -> None:
    # The softmax stage is not in the zipper whitelist, so the reverse
    # cascade from the final Linear stalls at the softmax and cannot unlock
    # the early stages by itself: only the slice hoist groups the conv
    # inputs ahead of every consumer. Conv and norm batch; softmax stays
    # per-camera on the split outputs.
    torch.manual_seed(1342)

    class SoftmaxTower(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv2d(3, 8, 3, padding=1)
            self.norm = nn.GroupNorm(2, 8)
            self.fc = nn.Linear(8 * 8 * 8, 16)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = self.conv(x)
            x = torch.softmax(self.norm(x), dim=1)
            x = F.relu(x)
            return self.fc(x.flatten(1))

    class Scene(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.tower = SoftmaxTower()

        def forward(self, images: torch.Tensor) -> torch.Tensor:
            a = self.tower(images[:, 0])
            b = self.tower(images[:, 1])
            c = self.tower(images[:, 2])
            return a + b + c

    example = torch.randn(2, 3, 3, 8, 8)
    gm = _ingested_leaf_scene(Scene(), example)
    assert len(_stage_module_calls(gm, "tower.conv")) == 3
    with torch.no_grad():
        ref = gm(example.clone())
    events = vectorize_isomorphic_streams(gm)
    assert [event.rule_name for event in events] == [
        "isomorphic_stream_batch_vectorization"
    ]
    assert len(_stage_module_calls(gm, "tower.conv")) == 1
    assert len(_stage_module_calls(gm, "tower.norm")) == 1
    assert (
        sum(
            1
            for n in gm.graph.nodes
            if n.op == "call_function" and n.target is torch.softmax
        )
        == 3
    )
    assert _source_slice_positions(gm) == [1, 2, 3]
    with torch.no_grad():
        torch.testing.assert_close(gm(example.clone()), ref, atol=1e-5, rtol=1e-5)
    gm.graph.lint()


def test_decomposed_tower_declines_impure_shared_narrow_chain() -> None:
    # The narrow intermediate of camera 0's extraction also feeds an
    # unrelated consumer, so its chain is not a pure private view chain:
    # the whole hoist group declines (recorded). The tower's softmax stage
    # is not zipper-whitelisted, so the reverse cascade from the final
    # Linear stalls there and the first stage stays unbatched.
    torch.manual_seed(1340)

    class SoftmaxTower(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv2d(3, 8, 3, padding=1)
            self.norm = nn.GroupNorm(2, 8)
            self.fc = nn.Linear(8 * 8 * 8, 16)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = self.conv(x)
            x = torch.softmax(self.norm(x), dim=1)
            x = F.relu(x)
            return self.fc(x.flatten(1))

    class Scene(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.tower = SoftmaxTower()

        def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, ...]:
            narrow0 = torch.narrow(images, 1, 0, 1)
            a = self.tower(narrow0.squeeze(1))
            extra = narrow0.sum()
            b = self.tower(images[:, 1])
            c = self.tower(images[:, 2])
            return a, b, c, extra

    example = torch.randn(2, 3, 3, 8, 8)
    gm = _ingested_leaf_scene(Scene(), example)
    assert len(_stage_module_calls(gm, "tower.conv")) == 3
    with torch.no_grad():
        ref = gm(example.clone())
    vectorize_isomorphic_streams(gm)
    assert len(_stage_module_calls(gm, "tower.conv")) == 3
    assert any("not a pure view chain" in d for d in _submodule_declines(gm))
    with torch.no_grad():
        out = gm(example.clone())
    for expected, actual in zip(ref[:3], out[:3]):
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
    assert torch.equal(out[3], ref[3])
    gm.graph.lint()


def test_decomposed_tower_nested_slices_do_not_crash_hoist() -> None:
    # Two-level slicing (manual graph, deterministic order): the
    # first-level extracts (x[:, 0/1]) form one hoist group separated by an
    # unrelated node, and the second-level extracts hang off the x[:, 0]
    # node itself. Hoisting the first level recreates (erases) that node,
    # so the second-level group holds a stale source reference and must be
    # skipped -- never crash -- while its terminals keep reading the
    # recreated first-level slice.
    root = nn.Module()
    graph = fx.Graph()
    x = graph.placeholder("x")
    x.meta["markat_shape"] = (2, 2, 3, 8)
    x.meta["markat_dtype"] = torch.float32
    a = graph.call_function(operator.getitem, (x, (slice(None), 0)))
    a.meta["markat_shape"] = (2, 3, 8)
    a.meta["markat_dtype"] = torch.float32
    mid = graph.call_function(torch.add, (x, x))
    mid.meta["markat_shape"] = (2, 2, 3, 8)
    mid.meta["markat_dtype"] = torch.float32
    b = graph.call_function(operator.getitem, (x, (slice(None), 1)))
    b.meta["markat_shape"] = (2, 3, 8)
    b.meta["markat_dtype"] = torch.float32
    a0 = graph.call_function(operator.getitem, (a, (slice(None), 0)))
    a0.meta["markat_shape"] = (2, 8)
    a0.meta["markat_dtype"] = torch.float32
    a1 = graph.call_function(operator.getitem, (a, (slice(None), 1)))
    a1.meta["markat_shape"] = (2, 8)
    a1.meta["markat_dtype"] = torch.float32
    graph.output((a0, a1, b, mid))
    gm = fx.GraphModule(root, graph)

    _hoist_pure_slice_extractions(gm)

    gm.graph.lint()
    live = list(gm.graph.nodes)
    assert a not in live and b not in live
    # First-level slices recreated contiguously after the placeholder.
    assert _sibling_slice_info(live[1]) == (x, 1, 0)
    assert _sibling_slice_info(live[2]) == (x, 1, 1)
    # Second-level terminals now read the recreated first-level slice.
    assert a0.args[0] is live[1]
    assert a1.args[0] is live[1]
    example = torch.randn(2, 2, 3, 8)
    with torch.no_grad():
        out = gm(example)
    assert torch.equal(out[0], example[:, 0, 0])
    assert torch.equal(out[1], example[:, 0, 1])
    assert torch.equal(out[2], example[:, 1])


def test_vectorize_skips_method_flatten_on_batch_dim() -> None:
    class FlattenMethodBatch(nn.Module):
        def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            return a.flatten(0) + b.flatten(0)

    gm = fx.symbolic_trace(FlattenMethodBatch().eval())
    propagate_metadata(gm, (torch.randn(2, 4), torch.randn(2, 4)))
    assert vectorize_isomorphic_streams(gm) == []
    assert len(_flatten_method_calls(gm)) == 2

    class FlattenMethodDefault(nn.Module):
        def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            return a.flatten() + b.flatten()

    # No explicit start_dim defaults to 0: still the whole tensor, declined.
    gm_default = fx.symbolic_trace(FlattenMethodDefault().eval())
    propagate_metadata(gm_default, (torch.randn(2, 4), torch.randn(2, 4)))
    assert vectorize_isomorphic_streams(gm_default) == []

    # Without shape metadata the method-flatten group is not formed.
    class FlattenMethodOne(nn.Module):
        def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            return a.flatten(1) + b.flatten(1)

    gm_bare = fx.symbolic_trace(FlattenMethodOne().eval())
    assert vectorize_isomorphic_streams(gm_bare) == []
    assert len(_flatten_method_calls(gm_bare)) == 2


def test_zipper_declines_training_batchnorm_streams() -> None:
    # Stage-level training guard: training-mode BatchNorm computes
    # per-stream batch statistics; one batched call would compute joint
    # statistics over the packed batch and change numerics.
    torch.manual_seed(1339)

    class BnStreams(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.bn = nn.BatchNorm2d(3)

        def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            return self.bn(a) + self.bn(b)

    model = BnStreams()
    model.train()
    gm = fx.symbolic_trace(model)
    propagate_metadata(gm, (torch.randn(2, 3, 8, 8), torch.randn(2, 3, 8, 8)))
    a = torch.randn(2, 3, 8, 8)
    b = torch.randn(2, 3, 8, 8)
    with torch.no_grad():
        ref = gm(a.clone(), b.clone())
    events = vectorize_isomorphic_streams(gm)
    assert events == []
    assert len(_stage_module_calls(gm, "bn")) == 2
    assert any("batch-norm" in d.lower() for d in _submodule_declines(gm))
    with torch.no_grad():
        torch.testing.assert_close(gm(a.clone(), b.clone()), ref, atol=1e-6, rtol=1e-6)


def test_zipper_stage_blocker_covers_training_and_hook_forms() -> None:
    # Mode-insensitive whitelisted ops batch in either mode.
    assert _zipper_stage_blocker(nn.Conv2d(3, 3, 3).train()) is None
    assert _zipper_stage_blocker(nn.GroupNorm(2, 4).train()) is None
    assert _zipper_stage_blocker(nn.BatchNorm2d(3).eval()) is None
    bn_reason = _zipper_stage_blocker(nn.BatchNorm2d(3).train())
    assert bn_reason is not None and "batch-norm" in bn_reason
    inst_tracked = nn.InstanceNorm2d(3, track_running_stats=True).train()
    inst_reason = _zipper_stage_blocker(inst_tracked)
    assert inst_reason is not None and "instance-norm" in inst_reason
    assert _zipper_stage_blocker(nn.InstanceNorm2d(3).train()) is None
    assert _zipper_stage_blocker(inst_tracked.eval()) is None
    rng_reason = _zipper_stage_blocker(nn.Dropout(0.5).train())
    assert rng_reason is not None and "RNG" in rng_reason
    assert _zipper_stage_blocker(nn.Dropout(0.5).eval()) is None

    hooked = nn.Conv2d(3, 3, 3).eval()
    hooked.register_forward_hook(lambda module, args, output: output)
    hook_reason = _zipper_stage_blocker(hooked)
    assert hook_reason is not None and "forward hooks" in hook_reason

    pre_hooked = nn.Conv2d(3, 3, 3).eval()
    pre_hooked.register_forward_pre_hook(lambda module, args: args)
    pre_reason = _zipper_stage_blocker(pre_hooked)
    assert pre_reason is not None and "forward pre-hooks" in pre_reason


def test_hoist_skips_duplicate_slice_indices() -> None:
    # Two extractions of camera 0 plus one of camera 1 are not a distinct
    # stream set; the hoist leaves the group untouched and silent.
    root = nn.Module()
    graph = fx.Graph()
    x = graph.placeholder("x")
    x.meta["markat_shape"] = (2, 3, 8)
    x.meta["markat_dtype"] = torch.float32
    first = graph.call_function(operator.getitem, (x, (slice(None), 0)))
    first.meta["markat_shape"] = (2, 8)
    first.meta["markat_dtype"] = torch.float32
    mid = graph.call_function(torch.add, (x, x))
    mid.meta["markat_shape"] = (2, 3, 8)
    mid.meta["markat_dtype"] = torch.float32
    dup = graph.call_function(operator.getitem, (x, (slice(None), 0)))
    dup.meta["markat_shape"] = (2, 8)
    dup.meta["markat_dtype"] = torch.float32
    second = graph.call_function(operator.getitem, (x, (slice(None), 1)))
    second.meta["markat_shape"] = (2, 8)
    second.meta["markat_dtype"] = torch.float32
    graph.output((first, dup, second, mid))
    gm = fx.GraphModule(root, graph)
    before = [node.name for node in gm.graph.nodes]

    _hoist_pure_slice_extractions(gm)

    assert [node.name for node in gm.graph.nodes] == before
    assert _submodule_declines(gm) == []
    gm.graph.lint()


