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
from markat.ir.canonicalize import canonicalize_graph
from markat.ir.ops_registry import GRID_SAMPLE_TARGETS
from markat.robotics.multistream import (
    _concrete_shape,
    _grid_sample_group_key,
    _grid_sample_options,
    _hoist_pure_slice_extractions,
    _is_mutating_node,
    _aten_stage_decline_reason,
    _is_view_node,
    _slice_chain_root,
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

    events = vectorize_isomorphic_streams(gm)
    _assert_near_miss_diagnostic(events)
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
    events = vectorize_isomorphic_streams(gm)
    _assert_near_miss_diagnostic(events)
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


def _assert_near_miss_diagnostic(events: list) -> None:
    # MKT-1335: a target-less diagnostic event (empty rewrite_id) so the
    # bisector never collects it as a disableable applied item.
    assert [event.rule_name for event in events] == [
        "near_miss_stream_batching_not_applied"
    ]
    assert events[0].phase == "multistream_diagnostics"
    assert events[0].rewrite_id == ""
    assert events[0].target_nodes == ()
    assert "no streams batched" in events[0].description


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
    _assert_near_miss_diagnostic(events)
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
    _assert_near_miss_diagnostic(events)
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
    _assert_near_miss_diagnostic(events)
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
    _assert_near_miss_diagnostic(events)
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
    _assert_near_miss_diagnostic(events)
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
    _assert_near_miss_diagnostic(events)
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
    _assert_near_miss_diagnostic(events)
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
    _assert_near_miss_diagnostic(events)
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
    _assert_near_miss_diagnostic(events)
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
    _assert_near_miss_diagnostic(events)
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
    _assert_near_miss_diagnostic(events)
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
    _assert_near_miss_diagnostic(events)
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
    _assert_near_miss_diagnostic(events)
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
    _assert_near_miss_diagnostic(events)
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
    _assert_near_miss_diagnostic(events)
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






# ---------------------------------------------------------------------------
# MKT-1335 (#256 slice 3): ATen spellings from the export frontend +
# near-miss diagnostics. Census (torch 2.13.0+cpu): the auto/fx frontends
# emit getitem/select/narrow+squeeze extracts and call_module stages,
# while torch.export / ExportedProgram ingest emits aten.select.int for
# ``images[:, i]``, aten.narrow.default + aten.squeeze.dim for
# narrow+squeeze, aten.slice.Tensor + aten.squeeze.dim for
# ``images[:, i:i+1].squeeze(...)``, and decomposed aten stages
# (conv2d / group_norm / relu / flatten.using_ints / linear). The shipped
# simplifier canonicalizes only flatten before multistream, so the ATen
# forms reach the zipper unchanged.
# ---------------------------------------------------------------------------


def _aten_op(name: str, overload: str):
    return getattr(getattr(torch.ops.aten, name), overload)


def _aten_calls(gm: fx.GraphModule, name: str, overload: str) -> list[fx.Node]:
    target = _aten_op(name, overload)
    return [n for n in gm.graph.nodes if n.op == "call_function" and n.target is target]


def _exported_scene_gm(model: nn.Module, example: torch.Tensor) -> fx.GraphModule:
    gm = ingest_model(
        model.eval(), example_inputs=(example.clone(),), frontend="export"
    )
    propagate_metadata(gm, (example.clone(),))
    return gm


def test_sibling_slice_info_accepts_aten_forms() -> None:
    _, x, node = _manual_slice_graph(
        lambda g, x: g.call_function(_aten_op("select", "int"), (x, 1, 2))
    )
    assert _sibling_slice_info(node) == (x, 1, 2)

    _, x, node = _manual_slice_graph(
        lambda g, x: g.call_function(_aten_op("select", "int"), (x, -4, -1))
    )
    assert _sibling_slice_info(node) == (x, 1, 2)

    def aten_narrow_squeeze(g: fx.Graph, x: fx.Node) -> fx.Node:
        narrow = g.call_function(_aten_op("narrow", "default"), (x, 1, 0, 1))
        return g.call_function(_aten_op("squeeze", "dim"), (narrow, 1))

    _, x, node = _manual_slice_graph(aten_narrow_squeeze)
    assert _sibling_slice_info(node) == (x, 1, 0)

    def aten_slice_squeeze(g: fx.Graph, x: fx.Node) -> fx.Node:
        sliced = g.call_function(_aten_op("slice", "Tensor"), (x, 1, 1, 2))
        return g.call_function(_aten_op("squeeze", "dim"), (sliced, 1))

    _, x, node = _manual_slice_graph(aten_slice_squeeze)
    assert _sibling_slice_info(node) == (x, 1, 1)

    def aten_slice_squeeze_step1(g: fx.Graph, x: fx.Node) -> fx.Node:
        sliced = g.call_function(_aten_op("slice", "Tensor"), (x, 1, 2, 3, 1))
        return g.call_function(_aten_op("squeeze", "dim"), (sliced, 1))

    _, x, node = _manual_slice_graph(aten_slice_squeeze_step1)
    assert _sibling_slice_info(node) == (x, 1, 2)

    def aten_squeeze_dims(g: fx.Graph, x: fx.Node) -> fx.Node:
        narrow = g.call_function(_aten_op("narrow", "default"), (x, 1, 2, 1))
        return g.call_function(_aten_op("squeeze", "dims"), (narrow, [1]))

    _, x, node = _manual_slice_graph(aten_squeeze_dims)
    assert _sibling_slice_info(node) == (x, 1, 2)

    def cross_dialect(g: fx.Graph, x: fx.Node) -> fx.Node:
        narrow = g.call_function(torch.narrow, (x, 1, 0, 1))
        return g.call_function(_aten_op("squeeze", "dim"), (narrow, 1))

    _, x, node = _manual_slice_graph(cross_dialect)
    assert _sibling_slice_info(node) == (x, 1, 0)

    # ATen views alias the stacked storage for the mutation-window scan.
    assert _is_view_node(node.args[0])
    _, _, sel = _manual_slice_graph(
        lambda g, x: g.call_function(_aten_op("select", "int"), (x, 1, 0))
    )
    assert _is_view_node(sel)


def test_sibling_slice_info_rejects_non_aten_forms() -> None:
    def step2_slice_squeeze(g: fx.Graph, x: fx.Node) -> fx.Node:
        sliced = g.call_function(_aten_op("slice", "Tensor"), (x, 1, 0, 2, 2))
        return g.call_function(_aten_op("squeeze", "dim"), (sliced, 1))

    def length2_slice_squeeze(g: fx.Graph, x: fx.Node) -> fx.Node:
        sliced = g.call_function(_aten_op("slice", "Tensor"), (x, 1, 0, 2))
        return g.call_function(_aten_op("squeeze", "dim"), (sliced, 1))

    def multi_dim_squeeze_dims(g: fx.Graph, x: fx.Node) -> fx.Node:
        narrow = g.call_function(_aten_op("narrow", "default"), (x, 1, 0, 1))
        return g.call_function(_aten_op("squeeze", "dims"), (narrow, [1, 2]))

    def plain_squeeze_default(g: fx.Graph, x: fx.Node) -> fx.Node:
        narrow = g.call_function(_aten_op("narrow", "default"), (x, 1, 0, 1))
        return g.call_function(_aten_op("squeeze", "default"), (narrow,))

    def open_ended_slice_squeeze(g: fx.Graph, x: fx.Node) -> fx.Node:
        sliced = g.call_function(_aten_op("slice", "Tensor"), (x, 1, 0, None))
        return g.call_function(_aten_op("squeeze", "dim"), (sliced, 1))

    builders = [
        step2_slice_squeeze,
        length2_slice_squeeze,
        multi_dim_squeeze_dims,
        plain_squeeze_default,
        open_ended_slice_squeeze,
        lambda g, x: g.call_function(_aten_op("select", "int"), (x, 1, 9)),
        lambda g, x: g.call_function(_aten_op("select", "int"), (x, 9, 0)),
    ]
    for build in builders:
        _, _, node = _manual_slice_graph(build)
        assert _sibling_slice_info(node) is None

    # aten.narrow.Tensor takes its start as a tensor node, not an int index.
    root = nn.Module()
    graph = fx.Graph()
    x = graph.placeholder("x")
    x.meta["markat_shape"] = (2, 3, 3, 8, 8)
    x.meta["markat_dtype"] = torch.float32
    start = graph.placeholder("start")
    narrow = graph.call_function(_aten_op("narrow", "Tensor"), (x, 1, start, 1))
    node = graph.call_function(_aten_op("squeeze", "dim"), (narrow, 1))
    graph.output(node)
    fx.GraphModule(root, graph)
    assert _sibling_slice_info(node) is None


def test_vectorize_export_frontend_decomposed_tower_streams() -> None:
    torch.manual_seed(1335)

    class Scene(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.tower = _PlainVisionTower()

        def forward(self, images: torch.Tensor) -> torch.Tensor:
            return (
                self.tower(images[:, 0])
                + self.tower(images[:, 1])
                + self.tower(images[:, 2])
            )

    example = torch.randn(2, 3, 3, 8, 8)
    gm = _exported_scene_gm(Scene(), example)
    # Census pin: export spellings reach multistream untouched.
    assert len(_aten_calls(gm, "select", "int")) == 3
    assert len(_aten_calls(gm, "conv2d", "default")) == 3
    assert len(_aten_calls(gm, "group_norm", "default")) == 3
    assert len(_aten_calls(gm, "relu", "default")) == 3
    assert len(_aten_calls(gm, "flatten", "using_ints")) == 3
    assert len(_aten_calls(gm, "linear", "default")) == 3
    assert _stage_module_calls(gm, "tower.conv") == []
    snapshot = _state_dict_snapshot(gm)
    with torch.no_grad():
        ref = gm(example.clone())

    events = vectorize_isomorphic_streams(gm)

    assert [event.rule_name for event in events] == [
        "isomorphic_stream_batch_vectorization"
    ]
    assert "streams=[3]" in events[0].description
    assert len(_aten_calls(gm, "conv2d", "default")) == 1
    assert len(_aten_calls(gm, "group_norm", "default")) == 1
    assert len(_aten_calls(gm, "relu", "default")) == 1
    assert len(_aten_calls(gm, "flatten", "using_ints")) == 1
    assert len(_aten_calls(gm, "linear", "default")) == 1
    assert _aten_calls(gm, "conv2d", "default")[0].meta["markat_shape"] == (
        6,
        8,
        8,
        8,
    )
    assert _aten_calls(gm, "linear", "default")[0].meta["markat_shape"] == (6, 16)
    # Hoisted recreation keeps the ATen spelling, contiguous after the source.
    nodes = list(gm.graph.nodes)
    placeholder_idx = next(i for i, n in enumerate(nodes) if n.op == "placeholder")
    hoisted = []
    for n in nodes:
        info = _sibling_slice_info(n)
        if info is not None and info[0].op == "placeholder":
            hoisted.append(n)
    assert [nodes.index(n) for n in hoisted] == [
        placeholder_idx + 1,
        placeholder_idx + 2,
        placeholder_idx + 3,
    ]
    assert all(n.target is _aten_op("select", "int") for n in hoisted)
    with torch.no_grad():
        out = gm(example.clone())
    assert out.shape == (2, 16)
    assert out.dtype == torch.float32
    torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5)
    _assert_state_dict_unchanged(gm, snapshot)
    gm.graph.lint()


def test_vectorize_export_frontend_tower_after_canonicalize() -> None:
    # Shipped simplifier order: canonicalize_graph (aten flatten ->
    # torch.flatten) runs before multistream.
    torch.manual_seed(1351)

    class Scene(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.tower = _PlainVisionTower()

        def forward(self, images: torch.Tensor) -> torch.Tensor:
            return (
                self.tower(images[:, 0])
                + self.tower(images[:, 1])
                + self.tower(images[:, 2])
            )

    example = torch.randn(2, 3, 3, 8, 8)
    gm = _exported_scene_gm(Scene(), example)
    canonicalize_graph(gm)
    assert len(_aten_calls(gm, "flatten", "using_ints")) == 0
    with torch.no_grad():
        ref = gm(example.clone())

    events = vectorize_isomorphic_streams(gm)

    assert [event.rule_name for event in events] == [
        "isomorphic_stream_batch_vectorization"
    ]
    assert len(_aten_calls(gm, "conv2d", "default")) == 1
    assert len(_aten_calls(gm, "linear", "default")) == 1
    flatten_calls = [
        n
        for n in gm.graph.nodes
        if n.op == "call_function" and n.target is torch.flatten
    ]
    assert len(flatten_calls) == 1
    with torch.no_grad():
        torch.testing.assert_close(gm(example.clone()), ref, atol=1e-5, rtol=1e-5)
    gm.graph.lint()


def test_vectorize_export_frontend_narrow_squeeze_tower() -> None:
    torch.manual_seed(1352)

    class Scene(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.tower = _PlainVisionTower()

        def forward(self, images: torch.Tensor) -> torch.Tensor:
            return (
                self.tower(torch.narrow(images, 1, 0, 1).squeeze(1))
                + self.tower(torch.narrow(images, 1, 1, 1).squeeze(1))
                + self.tower(torch.narrow(images, 1, 2, 1).squeeze(1))
            )

    example = torch.randn(2, 3, 3, 8, 8)
    gm = _exported_scene_gm(Scene(), example)
    assert len(_aten_calls(gm, "narrow", "default")) == 3
    assert len(_aten_calls(gm, "squeeze", "dim")) == 3
    assert len(_aten_calls(gm, "conv2d", "default")) == 3
    with torch.no_grad():
        ref = gm(example.clone())

    events = vectorize_isomorphic_streams(gm)

    assert [event.rule_name for event in events] == [
        "isomorphic_stream_batch_vectorization"
    ]
    assert len(_aten_calls(gm, "conv2d", "default")) == 1
    assert len(_aten_calls(gm, "linear", "default")) == 1
    with torch.no_grad():
        torch.testing.assert_close(gm(example.clone()), ref, atol=1e-5, rtol=1e-5)
    gm.graph.lint()


def test_vectorize_export_frontend_slice_squeeze_tower() -> None:
    torch.manual_seed(1353)

    class Scene(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.tower = _PlainVisionTower()

        def forward(self, images: torch.Tensor) -> torch.Tensor:
            return (
                self.tower(images[:, 0:1].squeeze(1))
                + self.tower(images[:, 1:2].squeeze(1))
                + self.tower(images[:, 2:3].squeeze(1))
            )

    example = torch.randn(2, 3, 3, 8, 8)
    gm = _exported_scene_gm(Scene(), example)
    assert len(_aten_calls(gm, "slice", "Tensor")) == 3
    assert len(_aten_calls(gm, "squeeze", "dim")) == 3
    assert len(_aten_calls(gm, "conv2d", "default")) == 3
    with torch.no_grad():
        ref = gm(example.clone())

    events = vectorize_isomorphic_streams(gm)

    assert [event.rule_name for event in events] == [
        "isomorphic_stream_batch_vectorization"
    ]
    assert len(_aten_calls(gm, "conv2d", "default")) == 1
    assert len(_aten_calls(gm, "linear", "default")) == 1
    with torch.no_grad():
        torch.testing.assert_close(gm(example.clone()), ref, atol=1e-5, rtol=1e-5)
    gm.graph.lint()


def _manual_aten_conv_scene() -> tuple[fx.GraphModule, torch.Tensor]:
    # Slices extracted first, then a live aten.mul_.Tensor zeroes the
    # shared storage before the conv stages read the slice views.
    torch.manual_seed(1354)
    root = nn.Module()
    root.register_buffer("w", torch.randn(8, 3, 3, 3))
    root.register_buffer("b", torch.randn(8))
    graph = fx.Graph()
    w = graph.get_attr("w")
    b = graph.get_attr("b")
    x = graph.placeholder("x")
    x.meta["markat_shape"] = (2, 3, 3, 8, 8)
    x.meta["markat_dtype"] = torch.float32
    selects = []
    for idx in range(3):
        sel = graph.call_function(_aten_op("select", "int"), (x, 1, idx))
        sel.meta["markat_shape"] = (2, 3, 8, 8)
        sel.meta["markat_dtype"] = torch.float32
        selects.append(sel)
    mul = graph.call_function(_aten_op("mul_", "Tensor"), (x, 0))
    mul.meta["markat_shape"] = (2, 3, 3, 8, 8)
    mul.meta["markat_dtype"] = torch.float32
    convs = []
    for sel in selects:
        conv = graph.call_function(
            _aten_op("conv2d", "default"), (sel, w, b, [1, 1], [1, 1])
        )
        conv.meta["markat_shape"] = (2, 8, 8, 8)
        conv.meta["markat_dtype"] = torch.float32
        convs.append(conv)
    add = graph.call_function(operator.add, (convs[0], convs[1]))
    add.meta["markat_shape"] = (2, 8, 8, 8)
    add.meta["markat_dtype"] = torch.float32
    graph.output((add, convs[2], mul))
    gm = fx.GraphModule(root, graph)
    return gm, torch.randn(2, 3, 3, 8, 8)


def test_aten_tower_declines_live_mutation_before_stages() -> None:
    gm, example = _manual_aten_conv_scene()
    assert _is_view_node(_aten_calls(gm, "select", "int")[0])
    with torch.no_grad():
        ref = gm(example.clone())

    events = vectorize_isomorphic_streams(gm)

    _assert_near_miss_diagnostic(events)
    assert "in-place mutation" in events[0].description
    assert len(_aten_calls(gm, "conv2d", "default")) == 3
    assert any(
        "in-place mutation of the stacked source" in d
        for d in _submodule_declines(gm)
    )
    with torch.no_grad():
        out = gm(example.clone())
    for expected, actual in zip(ref, out):
        assert torch.equal(actual, expected)
    gm.graph.lint()


def test_unbind_streams_emit_insertion_diagnostic() -> None:
    # Manual ATen graph (deterministic order): aten.unbind.int + getitem
    # extracts are not recognized sibling slices, so no hoist groups them;
    # the early consumer of conv0 sits before the last getitem, closing
    # the zipper insertion window. The decline surfaces as a diagnostic.
    torch.manual_seed(1355)
    root = nn.Module()
    root.register_buffer("w", torch.randn(8, 3, 3, 3))
    root.register_buffer("b", torch.randn(8))
    graph = fx.Graph()
    w = graph.get_attr("w")
    b = graph.get_attr("b")
    x = graph.placeholder("x")
    x.meta["markat_shape"] = (2, 3, 3, 8, 8)
    x.meta["markat_dtype"] = torch.float32
    unbind = graph.call_function(_aten_op("unbind", "int"), (x, 1))
    unbind.meta["markat_shape"] = (2, 3, 3, 8, 8)
    unbind.meta["markat_dtype"] = torch.float32
    convs = []
    early = None
    for idx in range(3):
        part = graph.call_function(operator.getitem, (unbind, idx))
        part.meta["markat_shape"] = (2, 3, 8, 8)
        part.meta["markat_dtype"] = torch.float32
        conv = graph.call_function(
            _aten_op("conv2d", "default"), (part, w, b, [1, 1], [1, 1])
        )
        conv.meta["markat_shape"] = (2, 8, 8, 8)
        conv.meta["markat_dtype"] = torch.float32
        convs.append(conv)
        if idx == 0:
            early = graph.call_function(
                _aten_op("mul", "Scalar"), (conv, 2.0)
            )
            early.meta["markat_shape"] = (2, 8, 8, 8)
            early.meta["markat_dtype"] = torch.float32
    add = graph.call_function(operator.add, (early, convs[1]))
    add.meta["markat_shape"] = (2, 8, 8, 8)
    add.meta["markat_dtype"] = torch.float32
    total = graph.call_function(operator.add, (add, convs[2]))
    total.meta["markat_shape"] = (2, 8, 8, 8)
    total.meta["markat_dtype"] = torch.float32
    graph.output(total)
    gm = fx.GraphModule(root, graph)
    example = torch.randn(2, 3, 3, 8, 8)
    with torch.no_grad():
        ref = gm(example.clone())

    events = vectorize_isomorphic_streams(gm)

    _assert_near_miss_diagnostic(events)
    assert "insertion" in events[0].description
    assert len(_aten_calls(gm, "conv2d", "default")) == 3
    with torch.no_grad():
        torch.testing.assert_close(gm(example.clone()), ref, atol=1e-5, rtol=1e-5)
    gm.graph.lint()


def test_aten_declined_stage_forms_emit_diagnostic() -> None:
    # Training-mode aten.batch_norm: packing would compute joint batch
    # statistics over the packed batch, so the form declines (recorded).
    torch.manual_seed(1356)
    root = nn.Module()
    for name in ("weight", "bias", "running_mean", "running_var"):
        root.register_buffer(
            name, torch.randn(3).abs() + 0.5 if name == "running_var" else torch.randn(3)
        )
    graph = fx.Graph()
    params = [
        graph.get_attr(name)
        for name in ("weight", "bias", "running_mean", "running_var")
    ]
    a = graph.placeholder("inp_a")
    bnode = graph.placeholder("inp_b")
    outs = []
    for inp in (a, bnode):
        inp.meta["markat_shape"] = (2, 3, 8, 8)
        inp.meta["markat_dtype"] = torch.float32
        bn = graph.call_function(
            _aten_op("batch_norm", "default"),
            (inp, *params, True, 0.1, 1e-5, True),
        )
        bn.meta["markat_shape"] = (2, 3, 8, 8)
        bn.meta["markat_dtype"] = torch.float32
        outs.append(bn)
    graph.output(graph.call_function(operator.add, tuple(outs)))
    gm = fx.GraphModule(root, graph)
    inputs = (torch.randn(2, 3, 8, 8), torch.randn(2, 3, 8, 8))
    with torch.no_grad():
        ref = gm(*inputs)

    events = vectorize_isomorphic_streams(gm)

    _assert_near_miss_diagnostic(events)
    assert "batch_norm" in events[0].description
    assert "training" in events[0].description
    assert len(_aten_calls(gm, "batch_norm", "default")) == 2
    with torch.no_grad():
        torch.testing.assert_close(gm(*inputs), ref, atol=1e-5, rtol=1e-5)

    # aten.native_batch_norm returns a tuple; it is not a zipper stage.
    root2 = nn.Module()
    for name in ("weight", "bias", "running_mean", "running_var"):
        root2.register_buffer(
            name, torch.randn(3).abs() + 0.5 if name == "running_var" else torch.randn(3)
        )
    graph2 = fx.Graph()
    params2 = [
        graph2.get_attr(name)
        for name in ("weight", "bias", "running_mean", "running_var")
    ]
    a2 = graph2.placeholder("inp_a")
    b2 = graph2.placeholder("inp_b")
    items = []
    for inp in (a2, b2):
        inp.meta["markat_shape"] = (2, 3, 8, 8)
        inp.meta["markat_dtype"] = torch.float32
        native = graph2.call_function(
            _aten_op("native_batch_norm", "default"),
            (inp, *params2, False, 0.1, 1e-5),
        )
        native.meta["markat_shape"] = (2, 3, 8, 8)
        native.meta["markat_dtype"] = torch.float32
        item = graph2.call_function(operator.getitem, (native, 0))
        item.meta["markat_shape"] = (2, 3, 8, 8)
        item.meta["markat_dtype"] = torch.float32
        items.append(item)
    graph2.output(graph2.call_function(operator.add, tuple(items)))
    gm2 = fx.GraphModule(root2, graph2)
    with torch.no_grad():
        ref2 = gm2(*inputs)

    events2 = vectorize_isomorphic_streams(gm2)

    _assert_near_miss_diagnostic(events2)
    assert "native_batch_norm" in events2[0].description
    assert len(_aten_calls(gm2, "native_batch_norm", "default")) == 2
    with torch.no_grad():
        torch.testing.assert_close(gm2(*inputs), ref2, atol=1e-5, rtol=1e-5)
    gm2.graph.lint()


def test_same_target_batch_suppresses_distinct_target_diagnostic() -> None:
    # The distinct-target cluster declines (recorded) but the same-target
    # pair batches, so no diagnostic fires.
    torch.manual_seed(1357)

    class Scene(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.t0 = _LeafVisionTower()
            self.t1 = _LeafVisionTower()

        def forward(self, images: torch.Tensor) -> torch.Tensor:
            return (
                self.t0(images[:, 0])
                + self.t0(images[:, 1])
                + self.t1(images[:, 0])
            )

    example = torch.randn(2, 2, 3, 8, 8)
    gm = _ingested_leaf_scene(Scene(), example)
    with torch.no_grad():
        ref = gm(example.clone())

    events = vectorize_isomorphic_streams(gm)

    assert [event.rule_name for event in events] == [
        "isomorphic_submodule_stream_batching"
    ]
    assert any(
        "distinct submodule targets" in d for d in _submodule_declines(gm)
    )
    assert len(_tower_calls(gm, "t0")) == 1
    assert len(_tower_calls(gm, "t1")) == 1
    with torch.no_grad():
        torch.testing.assert_close(gm(example.clone()), ref, atol=1e-5, rtol=1e-5)
    gm.graph.lint()


def test_layout_plumbing_repeats_do_not_emit_diagnostic() -> None:
    # Repeated reshape plumbing over split pieces of one tensor is not a
    # stream stage: no diagnostic fires (corpus-pinned behavior).
    class ReshapePlumbing(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            parts = torch.split(x, [2, 2], dim=0)
            return parts[0].reshape(2, 16) + parts[1].reshape(2, 16)

    gm = fx.symbolic_trace(ReshapePlumbing().eval())
    propagate_metadata(gm, (torch.randn(4, 16),))
    assert vectorize_isomorphic_streams(gm) == []


def _manual_two_input_graph(build, buffers: dict[str, torch.Tensor]):
    root = nn.Module()
    for name, tensor in buffers.items():
        root.register_buffer(name, tensor)
    graph = fx.Graph()
    params = {name: graph.get_attr(name) for name in buffers}
    a = graph.placeholder("inp_a")
    bnode = graph.placeholder("inp_b")
    outs = []
    for inp in (a, bnode):
        inp.meta["markat_shape"] = (2, 3, 8, 8)
        inp.meta["markat_dtype"] = torch.float32
        outs.append(build(graph, inp, params))
    graph.output(graph.call_function(operator.add, tuple(outs)))
    return fx.GraphModule(root, graph)


def test_aten_flatten_batch_dim_declines_with_diagnostic() -> None:
    def build(graph, inp, _params):
        flat = graph.call_function(
            _aten_op("flatten", "using_ints"), (inp, 0)
        )
        flat.meta["markat_shape"] = (6, 8, 8)
        flat.meta["markat_dtype"] = torch.float32
        return flat

    gm = _manual_two_input_graph(build, {})
    events = vectorize_isomorphic_streams(gm)
    _assert_near_miss_diagnostic(events)
    assert "flatten" in events[0].description
    assert len(_aten_calls(gm, "flatten", "using_ints")) == 2


def test_aten_instance_norm_running_stats_declines_with_diagnostic() -> None:
    def build(graph, inp, params):
        node = graph.call_function(
            _aten_op("instance_norm", "default"),
            (inp, params["weight"], params["bias"], params["running_mean"], params["running_var"], True, 0.1, 1e-5, True),
        )
        node.meta["markat_shape"] = (2, 3, 8, 8)
        node.meta["markat_dtype"] = torch.float32
        return node

    buffers = {
        "weight": torch.randn(3),
        "bias": torch.randn(3),
        "running_mean": torch.randn(3),
        "running_var": torch.randn(3).abs() + 0.5,
    }
    gm = _manual_two_input_graph(build, buffers)
    inputs = (torch.randn(2, 3, 8, 8), torch.randn(2, 3, 8, 8))
    with torch.no_grad():
        ref = gm(*inputs)
    events = vectorize_isomorphic_streams(gm)
    _assert_near_miss_diagnostic(events)
    assert "instance_norm" in events[0].description
    assert len(_aten_calls(gm, "instance_norm", "default")) == 2
    with torch.no_grad():
        torch.testing.assert_close(gm(*inputs), ref, atol=1e-5, rtol=1e-5)


def test_aten_maxpool_indices_declines_with_diagnostic() -> None:
    def build(graph, inp, _params):
        pooled = graph.call_function(
            _aten_op("max_pool2d", "default"),
            (inp, [2, 2], [], 0, 1, False),
            {"return_indices": True},
        )
        pooled.meta["markat_shape"] = (2, 3, 8, 8)
        pooled.meta["markat_dtype"] = torch.float32
        item = graph.call_function(operator.getitem, (pooled, 0))
        item.meta["markat_shape"] = (2, 3, 4, 4)
        item.meta["markat_dtype"] = torch.float32
        return item

    gm = _manual_two_input_graph(build, {})
    events = vectorize_isomorphic_streams(gm)
    _assert_near_miss_diagnostic(events)
    assert "return_indices" in events[0].description
    assert len(_aten_calls(gm, "max_pool2d", "default")) == 2


def test_aten_inplace_and_out_forms_decline_with_diagnostic() -> None:
    def build_relu(graph, inp, _params):
        node = graph.call_function(_aten_op("relu_", "default"), (inp,))
        node.meta["markat_shape"] = (2, 3, 8, 8)
        node.meta["markat_dtype"] = torch.float32
        return node

    gm = _manual_two_input_graph(build_relu, {})
    events = vectorize_isomorphic_streams(gm)
    _assert_near_miss_diagnostic(events)
    assert "relu_" in events[0].description
    assert len(_aten_calls(gm, "relu_", "default")) == 2

    # aten.linear.out writes through the caller's out tensor.
    root = nn.Module()
    root.register_buffer("weight", torch.randn(4, 3))
    root.register_buffer("bias", torch.randn(4))
    graph = fx.Graph()
    weight = graph.get_attr("weight")
    bias = graph.get_attr("bias")
    outp = graph.placeholder("outp")
    outp.meta["markat_shape"] = (2, 4)
    outp.meta["markat_dtype"] = torch.float32
    outs = []
    for idx in range(2):
        inp = graph.placeholder(f"inp_{idx}")
        inp.meta["markat_shape"] = (2, 3)
        inp.meta["markat_dtype"] = torch.float32
        node = graph.call_function(
            _aten_op("linear", "out"), (inp, weight, bias), {"out": outp}
        )
        node.meta["markat_shape"] = (2, 4)
        node.meta["markat_dtype"] = torch.float32
        outs.append(node)
    graph.output(graph.call_function(operator.add, tuple(outs)))
    gm2 = fx.GraphModule(root, graph)
    events2 = vectorize_isomorphic_streams(gm2)
    _assert_near_miss_diagnostic(events2)
    assert "out=" in events2[0].description
    assert len(_aten_calls(gm2, "linear", "out")) == 2


def test_aten_addmm_streams_emit_diagnostic() -> None:
    # addmm's stream input is mat1 (arg 1), not the bias (arg 0); the
    # zipper does not admit it, and the scan keys on mat1's slice roots.
    root = nn.Module()
    root.register_buffer("bias", torch.randn(4))
    root.register_buffer("weight", torch.randn(3, 4))
    graph = fx.Graph()
    bias = graph.get_attr("bias")
    weight = graph.get_attr("weight")
    x = graph.placeholder("x")
    x.meta["markat_shape"] = (2, 3, 3)
    x.meta["markat_dtype"] = torch.float32
    outs = []
    for idx in range(2):
        sel = graph.call_function(_aten_op("select", "int"), (x, 1, idx))
        sel.meta["markat_shape"] = (2, 3)
        sel.meta["markat_dtype"] = torch.float32
        node = graph.call_function(
            _aten_op("addmm", "default"), (bias, sel, weight)
        )
        node.meta["markat_shape"] = (2, 4)
        node.meta["markat_dtype"] = torch.float32
        outs.append(node)
    graph.output(graph.call_function(operator.add, tuple(outs)))
    gm = fx.GraphModule(root, graph)
    example = torch.randn(2, 3, 3)
    with torch.no_grad():
        ref = gm(example.clone())
    events = vectorize_isomorphic_streams(gm)
    _assert_near_miss_diagnostic(events)
    assert "addmm" in events[0].description
    assert len(_aten_calls(gm, "addmm", "default")) == 2
    with torch.no_grad():
        torch.testing.assert_close(gm(example.clone()), ref, atol=1e-5, rtol=1e-5)
    gm.graph.lint()


def test_aten_stage_decline_reason_argument_branches() -> None:
    # Direct guard pins: eval-mode norm forms are admitted (None), a
    # non-concrete flatten start declines, and a negative flatten start
    # normalizes against the concrete rank.
    root = nn.Module()
    root.register_buffer("w", torch.randn(3))
    root.register_buffer("b", torch.randn(3))
    root.register_buffer("rm", torch.randn(3))
    root.register_buffer("rv", torch.randn(3).abs() + 0.5)
    graph = fx.Graph()
    x = graph.placeholder("x")
    x.meta["markat_shape"] = (2, 3, 8, 8)
    x.meta["markat_dtype"] = torch.float32
    start_node = graph.placeholder("start")
    w = graph.get_attr("w")
    b = graph.get_attr("b")
    rm = graph.get_attr("rm")
    rv = graph.get_attr("rv")

    flat_node_start = graph.call_function(
        _aten_op("flatten", "using_ints"), (x, start_node)
    )
    reason = _aten_stage_decline_reason(flat_node_start, (2, 3, 8, 8))
    assert reason is not None and "start_dim" in reason

    flat_negative = graph.call_function(
        _aten_op("flatten", "using_ints"), (x, -2)
    )
    assert _aten_stage_decline_reason(flat_negative, (2, 3, 8, 8)) is None

    bn_eval = graph.call_function(
        _aten_op("batch_norm", "default"),
        (x, w, b, rm, rv, False, 0.1, 1e-5, True),
    )
    assert _aten_stage_decline_reason(bn_eval, (2, 3, 8, 8)) is None

    inst_eval = graph.call_function(
        _aten_op("instance_norm", "default"),
        (x, w, b, rm, rv, False, 0.1, 1e-5, True),
    )
    assert _aten_stage_decline_reason(inst_eval, (2, 3, 8, 8)) is None

    inst_no_running = graph.call_function(
        _aten_op("instance_norm", "default"),
        (x, w, b, None, None, True, 0.1, 1e-5, True),
    )
    assert _aten_stage_decline_reason(inst_no_running, (2, 3, 8, 8)) is None
    graph.output(x)
    fx.GraphModule(root, graph)


def test_softmax_on_unbind_pieces_emits_unsupported_diagnostic() -> None:
    # The unbind node carries no shape meta, so getitem pieces are not
    # recognized sibling slices; the root walk still groups them under
    # the stacked source and the unsupported softmax stage is reported.
    torch.manual_seed(1358)
    root = nn.Module()
    graph = fx.Graph()
    x = graph.placeholder("x")
    x.meta["markat_shape"] = (2, 3, 8)
    x.meta["markat_dtype"] = torch.float32
    unbind = graph.call_function(_aten_op("unbind", "int"), (x, 1))
    outs = []
    for idx in range(2):
        part = graph.call_function(operator.getitem, (unbind, idx))
        part.meta["markat_shape"] = (2, 8)
        part.meta["markat_dtype"] = torch.float32
        node = graph.call_function(torch.softmax, (part,), {"dim": -1})
        node.meta["markat_shape"] = (2, 8)
        node.meta["markat_dtype"] = torch.float32
        outs.append(node)
    graph.output(graph.call_function(operator.add, tuple(outs)))
    gm = fx.GraphModule(root, graph)
    example = torch.randn(2, 3, 8)
    with torch.no_grad():
        ref = gm(example.clone())
    events = vectorize_isomorphic_streams(gm)
    _assert_near_miss_diagnostic(events)
    assert "softmax" in events[0].description
    with torch.no_grad():
        torch.testing.assert_close(gm(example.clone()), ref, atol=1e-5, rtol=1e-5)
    gm.graph.lint()


def test_slice_chain_root_walks_and_stops() -> None:
    root = nn.Module()
    graph = fx.Graph()
    x = graph.placeholder("x")
    add = graph.call_function(operator.add, (x, x))
    item = graph.call_function(operator.getitem, (add, 0))
    graph.output(item)
    fx.GraphModule(root, graph)
    # getitem is slice-like; its parent add is not, so the walk stops
    # at the add node as the chain root.
    assert _slice_chain_root(item) is add
    # A non-slice terminal has no chain.
    assert _slice_chain_root(add) is None
    assert _slice_chain_root(x) is None

    # A slice-like node whose first arg is not a node ends the walk with
    # no root (malformed graph built via create_node).
    graph2 = fx.Graph()
    bogus = graph2.create_node(
        "call_function", _aten_op("select", "int"), (1, 0), {}
    )
    graph2.output(bogus)
    fx.GraphModule(nn.Module(), graph2)
    assert _slice_chain_root(bogus) is None


class _SigLIPVisionTower(nn.Module):
    """Minimal ViT/SigLIP-style vision tower: Conv2d patch embed + LN + SDPA + MLP."""

    def __init__(self, d: int = 32, patch: int = 4, n_heads: int = 4, img_size: int = 16) -> None:
        super().__init__()
        n_patches = (img_size // patch) ** 2
        self.patch_embed = nn.Conv2d(3, d, kernel_size=patch, stride=patch)
        self.pos_embed = nn.Parameter(torch.randn(1, n_patches, d) * 0.02)
        self.ln1 = nn.LayerNorm(d)
        self.q_proj = nn.Linear(d, d)
        self.k_proj = nn.Linear(d, d)
        self.v_proj = nn.Linear(d, d)
        self.out_proj = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, d * 2)
        self.fc2 = nn.Linear(d * 2, d)
        self.n_heads = n_heads
        self.head_dim = d // n_heads

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.patch_embed(x).flatten(2).transpose(1, 2) + self.pos_embed
        h = self.ln1(x)
        bsz, seq_len, dim = h.shape
        q = self.q_proj(h).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v)
        attn = attn.transpose(1, 2).reshape(bsz, seq_len, dim)
        x = x + self.out_proj(attn)
        x = x + self.fc2(F.gelu(self.fc1(self.ln2(x))))
        return x.mean(dim=1)


def _count_conv2d_ops(gm: fx.GraphModule) -> int:
    aten_conv = _aten_op("conv2d", "default")
    return sum(
        1
        for n in gm.graph.nodes
        if (n.op == "call_module" and isinstance(gm.get_submodule(str(n.target)), nn.Conv2d))
        or (n.op == "call_function" and (n.target is aten_conv or n.target is F.conv2d))
    )


def _count_layernorm_ops(gm: fx.GraphModule) -> int:
    aten_ln = _aten_op("layer_norm", "default")
    return sum(
        1
        for n in gm.graph.nodes
        if (n.op == "call_module" and isinstance(gm.get_submodule(str(n.target)), nn.LayerNorm))
        or (n.op == "call_function" and (n.target is aten_ln or n.target is F.layer_norm))
    )


def _count_linear_ops(gm: fx.GraphModule) -> int:
    aten_lin = _aten_op("linear", "default")
    return sum(
        1
        for n in gm.graph.nodes
        if (n.op == "call_module" and isinstance(gm.get_submodule(str(n.target)), nn.Linear))
        or (n.op == "call_function" and (n.target is aten_lin or n.target is F.linear))
    )


def _count_sdpa_ops(gm: fx.GraphModule) -> int:
    aten_sdpa = _aten_op("scaled_dot_product_attention", "default")
    return sum(
        1
        for n in gm.graph.nodes
        if n.op == "call_function"
        and (
            n.target is F.scaled_dot_product_attention
            or (aten_sdpa is not None and n.target is aten_sdpa)
        )
    )


@pytest.mark.parametrize("frontend", ["auto", "export"])
def test_vectorize_3cam_siglip_vision_tower_nhwc(frontend: str) -> None:
    torch.manual_seed(256)

    class MultiCamNHWCPolicy(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.vision = _SigLIPVisionTower()

        def forward(self, images: torch.Tensor) -> torch.Tensor:
            feats = [self.vision(images[:, i].permute(0, 3, 1, 2)) for i in range(3)]
            return torch.stack(feats, dim=1)

    model = MultiCamNHWCPolicy().eval()
    example = torch.randn(2, 3, 16, 16, 3)
    gm = ingest_model(model, (example,), frontend=frontend)
    if frontend == "auto":
        propagate_metadata(gm, (example,))

    with torch.no_grad():
        ref = gm(example.clone())

    events = vectorize_isomorphic_streams(gm)
    assert any(e.rule_name == "isomorphic_stream_batch_vectorization" for e in events)
    assert _count_conv2d_ops(gm) == 1
    assert _count_layernorm_ops(gm) == 2
    assert _count_linear_ops(gm) == 6
    assert _count_sdpa_ops(gm) == 1

    with torch.no_grad():
        torch.testing.assert_close(gm(example.clone()), ref, atol=1e-5, rtol=1e-5)
    gm.graph.lint()


@pytest.mark.parametrize("frontend", ["auto", "export"])
def test_vectorize_3cam_siglip_vision_tower_nchw(frontend: str) -> None:
    torch.manual_seed(256)

    class MultiCamNCHWPolicy(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.vision = _SigLIPVisionTower()

        def forward(self, images: torch.Tensor) -> torch.Tensor:
            feats = [self.vision(images[:, i]) for i in range(3)]
            return torch.stack(feats, dim=1)

    model = MultiCamNCHWPolicy().eval()
    example = torch.randn(2, 3, 3, 16, 16)
    gm = ingest_model(model, (example,), frontend=frontend)
    if frontend == "auto":
        propagate_metadata(gm, (example,))

    with torch.no_grad():
        ref = gm(example.clone())

    events = vectorize_isomorphic_streams(gm)
    assert any(e.rule_name == "isomorphic_stream_batch_vectorization" for e in events)
    assert _count_conv2d_ops(gm) == 1
    assert _count_layernorm_ops(gm) == 2
    assert _count_linear_ops(gm) == 6
    assert _count_sdpa_ops(gm) == 1

    with torch.no_grad():
        torch.testing.assert_close(gm(example.clone()), ref, atol=1e-5, rtol=1e-5)
    gm.graph.lint()


def test_vectorize_2block_vit_exceeding_32_stages() -> None:
    torch.manual_seed(256)

    class TwoBlockViT(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.patch_embed = nn.Conv2d(3, 16, kernel_size=4, stride=4)
            self.ln1 = nn.ModuleList([nn.LayerNorm(16) for _ in range(2)])
            self.q = nn.ModuleList([nn.Linear(16, 16) for _ in range(2)])
            self.k = nn.ModuleList([nn.Linear(16, 16) for _ in range(2)])
            self.v = nn.ModuleList([nn.Linear(16, 16) for _ in range(2)])
            self.o = nn.ModuleList([nn.Linear(16, 16) for _ in range(2)])
            self.ln2 = nn.ModuleList([nn.LayerNorm(16) for _ in range(2)])
            self.fc1 = nn.ModuleList([nn.Linear(16, 32) for _ in range(2)])
            self.fc2 = nn.ModuleList([nn.Linear(32, 16) for _ in range(2)])

        def forward_one(self, x: torch.Tensor) -> torch.Tensor:
            x = self.patch_embed(x).flatten(2).transpose(1, 2)
            bsz, seq_len, dim = x.shape
            for i in range(2):
                h = self.ln1[i](x)
                q = self.q[i](h).view(bsz, seq_len, 2, 8).transpose(1, 2)
                k = self.k[i](h).view(bsz, seq_len, 2, 8).transpose(1, 2)
                v = self.v[i](h).view(bsz, seq_len, 2, 8).transpose(1, 2)
                attn = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(bsz, seq_len, dim)
                x = x + self.o[i](attn)
                x = x + self.fc2[i](F.gelu(self.fc1[i](self.ln2[i](x))))
            return x.mean(dim=1)

        def forward(self, images: torch.Tensor) -> torch.Tensor:
            return torch.stack([self.forward_one(images[:, i]) for i in range(3)], dim=1)

    model = TwoBlockViT().eval()
    example = torch.randn(2, 3, 3, 16, 16)
    gm = ingest_model(model, (example,), frontend="export")
    with torch.no_grad():
        ref = gm(example.clone())
    events = vectorize_isomorphic_streams(gm)
    assert any(e.rule_name == "isomorphic_stream_batch_vectorization" for e in events)
    assert _count_conv2d_ops(gm) == 1
    assert _count_layernorm_ops(gm) == 4
    assert _count_linear_ops(gm) == 12
    assert _count_sdpa_ops(gm) == 2
    with torch.no_grad():
        torch.testing.assert_close(gm(example.clone()), ref, atol=1e-5, rtol=1e-5)
    gm.graph.lint()


def test_vectorize_rejects_batch_axis_layout_reduction_and_sdpa_dropout() -> None:
    torch.manual_seed(256)

    class BadTranspose(nn.Module):
        def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            return a.transpose(0, 1) + b.transpose(0, 1)

    gm_t = fx.symbolic_trace(BadTranspose().eval())
    propagate_metadata(gm_t, (torch.randn(2, 3, 4), torch.randn(2, 3, 4)))
    assert vectorize_isomorphic_streams(gm_t) == []

    class BadPermute(nn.Module):
        def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            return a.permute(1, 0, 2) + b.permute(1, 0, 2)

    gm_p = fx.symbolic_trace(BadPermute().eval())
    propagate_metadata(gm_p, (torch.randn(2, 3, 4), torch.randn(2, 3, 4)))
    assert vectorize_isomorphic_streams(gm_p) == []

    class BadMean(nn.Module):
        def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            return a.mean(dim=0) + b.mean(dim=0)

    gm_m = fx.symbolic_trace(BadMean().eval())
    propagate_metadata(gm_m, (torch.randn(2, 3, 4), torch.randn(2, 3, 4)))
    assert vectorize_isomorphic_streams(gm_m) == []

    class BadSDPA(nn.Module):
        def forward(self, q0: torch.Tensor, q1: torch.Tensor) -> torch.Tensor:
            o0 = F.scaled_dot_product_attention(q0, q0, q0, dropout_p=0.1)
            o1 = F.scaled_dot_product_attention(q1, q1, q1, dropout_p=0.1)
            return o0 + o1

    gm_s = fx.symbolic_trace(BadSDPA().eval())
    propagate_metadata(gm_s, (torch.randn(2, 2, 4, 8), torch.randn(2, 2, 4, 8)))
    assert vectorize_isomorphic_streams(gm_s) == []


def test_vectorize_ignores_single_stream_multilayer_transformer() -> None:
    torch.manual_seed(256)

    class SingleStreamTransformer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.ln1 = nn.LayerNorm(16)
            self.qkv = nn.Linear(16, 48)
            self.proj = nn.Linear(16, 16)
            self.ln2 = nn.LayerNorm(16)
            self.fc1 = nn.Linear(16, 32)
            self.fc2 = nn.Linear(32, 16)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.ln1(x)
            bsz, seq_len, dim = h.shape
            q, k, v = self.qkv(h).chunk(3, dim=-1)
            q = q.view(bsz, seq_len, 2, 8).transpose(1, 2)
            k = k.view(bsz, seq_len, 2, 8).transpose(1, 2)
            v = v.view(bsz, seq_len, 2, 8).transpose(1, 2)
            attn = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(bsz, seq_len, dim)
            x = x + self.proj(attn)
            return x + self.fc2(F.gelu(self.fc1(self.ln2(x))))

    model = SingleStreamTransformer().eval()
    example = torch.randn(2, 8, 16)
    for frontend in ("auto", "export"):
        gm = ingest_model(model, (example,), frontend=frontend)
        if frontend == "auto":
            propagate_metadata(gm, (example,))
        canonicalize_graph(gm)
        assert vectorize_isomorphic_streams(gm) == []


def test_zipper_and_stream_arg_boundary_cases() -> None:
    from markat.robotics.multistream import (
        _batch_equivariant_op_valid,
        _classify_group_args,
        _is_zipper_layout_node,
        _pack_stream_column,
    )

    graph = fx.Graph()
    x = graph.placeholder("x")
    y = graph.placeholder("y")
    t_bad = graph.call_method("transpose", (x,))
    p_short = graph.call_method("permute", (x,))
    p_rank = graph.call_method("permute", (x, (0, 1)))
    m_all = graph.call_method("mean", (x,))
    r1 = graph.call_method("reshape", (x, (2, 4)))
    r2 = graph.call_method("reshape", (x, (2, 4)))
    r3 = graph.call_method("reshape", (y, (2, 4)))
    a1 = graph.call_function(torch.add, (x, 1.0))
    a2 = graph.call_function(torch.add, (y, 2.0))
    graph.output((t_bad, p_short, p_rank, m_all, r1, r2, r3, a1, a2))
    gm = fx.GraphModule(nn.Module(), graph)
    x.meta["markat_shape"] = (2, 2, 2)
    x.meta["markat_dtype"] = torch.float32
    y.meta["markat_shape"] = (2, 2, 2)
    y.meta["markat_dtype"] = torch.float32

    assert _is_zipper_layout_node(x) is False
    assert _batch_equivariant_op_valid(t_bad, (2, 2, 2), (2, 2, 2)) is False
    assert _batch_equivariant_op_valid(p_short, (2, 2, 2), (2, 2, 2)) is False
    assert _batch_equivariant_op_valid(p_rank, (2, 2, 2), (2, 2, 2)) is False
    assert _batch_equivariant_op_valid(m_all, (2, 2, 2), (1,)) is False
    assert _classify_group_args([r1, r2], 2) is None
    assert _classify_group_args([a1, a2], 2) is None

    x.meta["markat_shape"] = (2,)
    assert _classify_group_args([r1, r3], 2) is None

    x.meta["markat_shape"] = (2, 4)
    y.meta["markat_shape"] = (2, 4)
    cache: dict[tuple[fx.Node, ...], fx.Node] = {}
    packed_first = _pack_stream_column(gm, (x, y), (2, 4), torch.float32, 2, 2, cache)
    packed_second = _pack_stream_column(gm, (x, y), (2, 4), torch.float32, 2, 2, cache)
    assert packed_first is packed_second



