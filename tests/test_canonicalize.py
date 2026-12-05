# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Tests for canonical graph normalization (MKT-101, slice 4).

Covers every handled ``call_method`` form and its tuple/keyword spellings,
negative-dimension normalization, the rejected cases (unknown rank, invalid
indices, malformed argument lists, unhandled methods), detach elision with
metadata preservation, and the simplifier integration that records
``canonicalize`` rewrite events while keeping numerical parity.
"""

from __future__ import annotations

import operator
from collections.abc import Callable
from typing import Any

import torch
import torch.fx as fx
import torch.nn as nn

import markat
from markat.frontend.metadata import propagate_metadata
from markat.ir import canonicalize_graph


def _trace(model: nn.Module) -> fx.GraphModule:
    gm = fx.symbolic_trace(model)
    gm.eval()
    return gm


def _manual_graph(
    build: Callable[[fx.Graph, fx.Node], Any],
    shape: tuple[int, ...] = (4, 8),
    dtype: torch.dtype = torch.float32,
) -> fx.GraphModule:
    """Build a one-placeholder graph whose input carries ``markat_*`` metadata."""
    graph = fx.Graph()
    x = graph.placeholder("x")
    x.meta["markat_shape"] = shape
    x.meta["markat_dtype"] = dtype
    x.meta["is_static_const"] = False
    graph.output(build(graph, x))
    return fx.GraphModule({}, graph)


def _function_nodes(gm: fx.GraphModule) -> list[fx.Node]:
    return [node for node in gm.graph.nodes if node.op == "call_function"]


def _method_nodes(gm: fx.GraphModule) -> list[fx.Node]:
    return [node for node in gm.graph.nodes if node.op == "call_method"]


class _GraphOnly:
    """Raw-graph stand-in used where FX cannot compile a malformed node."""

    def __init__(self, graph: fx.Graph) -> None:
        self.graph = graph

    def recompile(self) -> None:
        raise AssertionError("recompile must not run when no node changed")


def _run(gm: fx.GraphModule, x: torch.Tensor) -> Any:
    with torch.no_grad():
        return gm(x)


def test_canonicalizes_every_handled_method_with_parity() -> None:
    class LayoutModel(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            y = x.view(2, 16)
            y = y.reshape((4, 8))
            y = y.transpose(-1, -2)
            y = y.permute(1, 0)
            y = y.flatten()
            y = y.detach()
            return y * 2

    model = LayoutModel().eval()
    x = torch.randn(4, 8)
    reference = _run(model, x)

    gm = _trace(model)
    propagate_metadata(gm, (x,))
    events = canonicalize_graph(gm)

    assert len(events) == 6
    assert {event.phase for event in events} == {"canonicalize"}
    assert {event.rule_name for event in events} == {
        "view_to_reshape",
        "reshape_to_function",
        "transpose_to_function",
        "permute_to_function",
        "flatten_to_function",
        "detach_elision",
    }
    assert _method_nodes(gm) == []

    functions = _function_nodes(gm)
    assert [node.target for node in functions] == [
        torch.reshape,
        torch.reshape,
        torch.transpose,
        torch.permute,
        torch.flatten,
        operator.mul,
    ]
    # Negative dims are normalized against the propagated rank.
    assert functions[2].args[1:] == (1, 0)
    assert functions[3].args[1] == (1, 0)
    assert functions[4].args[1:] == (0, 1)

    # Metadata from the method node follows the replacement node.
    assert functions[2].meta["markat_shape"] == (8, 4)
    assert functions[2].meta["markat_dtype"] == torch.float32
    assert functions[2].meta["is_static_const"] is False

    torch.testing.assert_close(_run(gm, x), reference)


def test_shape_spellings_normalize_to_tuples() -> None:
    def build(graph: fx.Graph, x: fx.Node) -> Any:
        return (
            graph.call_method("view", (x, 2, 16)),
            graph.call_method("view", (x, (4, 8))),
            graph.call_method("view", (x, [4, 8])),
            graph.call_method("reshape", (x, 2, 16)),
            graph.call_method("reshape", (x, (4, 8))),
            # A single scalar still needs the tuple form torch.reshape expects.
            graph.call_method("view", (x, -1)),
            # A traced shape container is passed through, not wrapped.
            graph.call_method("view", (x, x)),
        )

    gm = _manual_graph(build)
    placeholder = gm.graph.nodes.__iter__().__next__()
    events = canonicalize_graph(gm)

    assert len(events) == 7
    nodes = _function_nodes(gm)
    assert all(node.target is torch.reshape for node in nodes)
    assert nodes[0].args[1] == (2, 16)
    assert nodes[1].args[1] == (4, 8)
    assert nodes[2].args[1] == (4, 8)
    assert nodes[3].args[1] == (2, 16)
    assert nodes[4].args[1] == (4, 8)
    assert nodes[5].args[1] == (-1,)
    # The traced shape container itself is reused, not wrapped in a tuple.
    assert nodes[6].args[1] is placeholder


def test_transpose_spellings_and_negative_dims() -> None:
    class TransposeModel(nn.Module):
        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
            return (
                x.transpose(0, 1),
                x.transpose(dim0=1, dim1=0),
                x.transpose(0, dim1=1),
                x.transpose(-1, -2),
            )

    model = TransposeModel().eval()
    x = torch.randn(4, 8)
    reference = _run(model, x)
    gm = _trace(model)
    propagate_metadata(gm, (x,))

    events = canonicalize_graph(gm)

    assert len(events) == 4
    nodes = _function_nodes(gm)
    assert all(node.target is torch.transpose for node in nodes)
    assert [node.args[1:] for node in nodes] == [(0, 1), (1, 0), (0, 1), (1, 0)]
    torch.testing.assert_close(_run(gm, x), reference)


def test_permute_spellings_and_negative_dims() -> None:
    class PermuteModel(nn.Module):
        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
            return (
                x.permute(0, 1),
                x.permute((1, 0)),
                x.permute([1, 0]),
                x.permute(-1, -2),
            )

    model = PermuteModel().eval()
    x = torch.randn(4, 8)
    reference = _run(model, x)
    gm = _trace(model)
    propagate_metadata(gm, (x,))

    events = canonicalize_graph(gm)

    assert len(events) == 4
    nodes = _function_nodes(gm)
    assert all(node.target is torch.permute for node in nodes)
    assert [node.args[1] for node in nodes] == [(0, 1), (1, 0), (1, 0), (1, 0)]
    torch.testing.assert_close(_run(gm, x), reference)


def test_flatten_spellings_and_defaults() -> None:
    class FlattenModel(nn.Module):
        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
            return (
                x.flatten(),
                x.flatten(0),
                x.flatten(0, 1),
                x.flatten(start_dim=0, end_dim=1),
                x.flatten(end_dim=1),
                x.flatten(start_dim=-2),
            )

    model = FlattenModel().eval()
    x = torch.randn(4, 8)
    reference = _run(model, x)
    gm = _trace(model)
    propagate_metadata(gm, (x,))

    events = canonicalize_graph(gm)

    assert len(events) == 6
    nodes = _function_nodes(gm)
    assert all(node.target is torch.flatten for node in nodes)
    assert [node.args[1:] for node in nodes] == [
        (0, 1),
        (0, 1),
        (0, 1),
        (0, 1),
        (0, 1),
        (0, 1),
    ]
    torch.testing.assert_close(_run(gm, x), reference)


def test_unknown_methods_stay_untouched() -> None:
    class UnhandledModel(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x.contiguous().clone()

    model = UnhandledModel().eval()
    gm = _trace(model)

    events = canonicalize_graph(gm)

    assert events == []
    assert [str(node.target) for node in _method_nodes(gm)] == ["contiguous", "clone"]


def test_unknown_rank_leaves_negative_dims_untouched() -> None:
    class DefaultsModel(nn.Module):
        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
            return (
                x.transpose(-1, -2),
                x.transpose(0, 1),
                x.permute(-1, -2),
                x.permute(0, 1),
                x.flatten(),
                x.flatten(0, 1),
            )

    model = DefaultsModel().eval()
    gm = _trace(model)
    # Symbolic tracing records no shapes, so every rank is unknown here.
    for node in gm.graph.nodes:
        node.meta.pop("markat_shape", None)

    events = canonicalize_graph(gm)

    # Only negative dims need a rank; non-negative spellings canonicalize without one.
    assert len(events) == 3
    assert [str(node.target) for node in _method_nodes(gm)] == [
        "transpose",
        "permute",
        "flatten",
    ]
    assert [node.target for node in _function_nodes(gm)] == [
        torch.transpose,
        torch.permute,
        torch.flatten,
    ]


def test_out_of_range_dims_leave_nodes_untouched() -> None:
    # Rank-2 input, so index 5 (positive or negative) is invalid.
    def build(graph: fx.Graph, x: fx.Node) -> Any:
        return (
            graph.call_method("transpose", (x, 0, 5)),
            graph.call_method("transpose", (x, -5, 0)),
            graph.call_method("permute", (x, 0, 5)),
            graph.call_method("permute", (x, -5, 0)),
            graph.call_method("flatten", (x, 0, 5)),
            graph.call_method("flatten", (x, -5, 0)),
        )

    gm = _manual_graph(build)
    events = canonicalize_graph(gm)

    assert events == []
    assert [str(node.target) for node in _method_nodes(gm)] == [
        "transpose",
        "transpose",
        "permute",
        "permute",
        "flatten",
        "flatten",
    ]


def test_rank_from_list_shape_is_supported() -> None:
    # ``markat_shape`` may be stored as a list by callers; rank extraction must
    # still work and normalize negative dims.
    gm = _manual_graph(lambda graph, x: graph.call_method("transpose", (x, -1, -2)))
    placeholder = gm.graph.nodes.__iter__().__next__()
    placeholder.meta["markat_shape"] = [4, 8]

    events = canonicalize_graph(gm)

    assert len(events) == 1
    node = _function_nodes(gm)[0]
    assert node.target is torch.transpose
    assert node.args[1:] == (1, 0)


def test_detach_elision_and_parity() -> None:
    class DetachModel(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            y = x * 3
            return y.detach() + 1

    model = DetachModel().eval()
    x = torch.randn(4, 8)
    reference = _run(model, x)
    gm = _trace(model)
    propagate_metadata(gm, (x,))

    events = canonicalize_graph(gm)

    assert len(events) == 1
    assert events[0].rule_name == "detach_elision"
    assert events[0].nodes_after == 0
    assert _method_nodes(gm) == []
    # The add now consumes the mul directly instead of a detach node.
    add_node = _function_nodes(gm)[-1]
    assert add_node.target is operator.add
    assert add_node.args[0].target is operator.mul
    torch.testing.assert_close(_run(gm, x), reference)


def test_detach_copies_metadata_to_its_input() -> None:
    def build(graph: fx.Graph, x: fx.Node) -> fx.Node:
        return graph.call_method("detach", (x,))

    gm = _manual_graph(build)
    x = gm.graph.nodes.__iter__().__next__()
    x.meta.pop("markat_shape")
    x.meta.pop("markat_dtype")
    x.meta.pop("is_static_const")
    detach = _method_nodes(gm)[0]
    detach.meta["markat_shape"] = (4, 8)
    detach.meta["markat_dtype"] = torch.float16
    detach.meta["is_static_const"] = True

    events = canonicalize_graph(gm)

    assert len(events) == 1
    assert _method_nodes(gm) == []
    assert x.meta["markat_shape"] == (4, 8)
    assert x.meta["markat_dtype"] == torch.float16
    assert x.meta["is_static_const"] is True


def test_malformed_calls_leave_nodes_untouched() -> None:
    def build(graph: fx.Graph, x: fx.Node) -> Any:
        return (
            # view/reshape without a shape argument or with unexpected kwargs.
            graph.call_method("view", (x,)),
            graph.call_method("reshape", (x,)),
            graph.call_method("view", (x, 2, 8), {"foo": 1}),
            graph.call_method("reshape", (x, 2, 8), {"bar": 2}),
            # transpose: missing dims, too many dims, duplicate, unknown kwarg,
            # and non-integer dims.
            graph.call_method("transpose", (x,)),
            graph.call_method("transpose", (x, 0, 1, 2)),
            graph.call_method("transpose", (x, 0), {"dim0": 1, "dim1": 0}),
            graph.call_method("transpose", (x, 0, 1), {"dim2": 2}),
            graph.call_method("transpose", (x, 0.0, 1)),
            graph.call_method("transpose", (x, True, 0)),
            # permute: no dims, empty dims, keyword dims, non-integer dims.
            graph.call_method("permute", (x,)),
            graph.call_method("permute", (x, ())),
            graph.call_method("permute", (x,), {"dims": (0, 1)}),
            graph.call_method("permute", (x, 0.0, 1)),
            # flatten: too many/duplicate args, unknown kwarg, non-integer.
            graph.call_method("flatten", (x, 0, 1, 2)),
            graph.call_method("flatten", (x, 0), {"start_dim": 1}),
            graph.call_method("flatten", (x,), {"dim": 0}),
            graph.call_method("flatten", (x, "start")),
            # detach with extra arguments is not the plain inference no-op.
            graph.call_method("detach", (x, 1)),
            graph.call_method("detach", (x,), {"foo": 1}),
        )

    gm = _manual_graph(build)
    events = canonicalize_graph(gm)

    assert events == []
    assert len(_method_nodes(gm)) == 20

    # A graph whose malformed-kwargs nodes are dead must still run once the
    # dead nodes are removed.
    def build_runnable(graph: fx.Graph, x: fx.Node) -> fx.Node:
        graph.call_method("view", (x, 4, 2), {"foo": 1})
        graph.call_method("reshape", (x, 4, 2), {"bar": 2})
        return x

    runnable = _manual_graph(build_runnable)
    assert canonicalize_graph(runnable) == []
    assert [str(node.target) for node in _method_nodes(runnable)] == ["view", "reshape"]
    runnable.graph.eliminate_dead_code()
    runnable.recompile()
    sample = torch.randn(4, 8)
    torch.testing.assert_close(_run(runnable, sample), sample)

    # Zero-argument call_methods cannot be compiled by FX; exercise the raw
    # graph so the guard is verified without code generation.
    raw = fx.Graph()
    x = raw.placeholder("x")
    transpose = raw.call_method("transpose", ())
    transpose_with_kwargs = raw.call_method("transpose", (), {"dim0": 0, "dim1": 1})
    flatten = raw.call_method("flatten", ())
    raw.output(x)
    holder = _GraphOnly(raw)
    assert canonicalize_graph(holder) == []  # type: ignore[arg-type]
    raw_nodes = _method_nodes(holder)  # type: ignore[arg-type]
    assert [str(node.target) for node in raw_nodes] == ["transpose", "transpose", "flatten"]
    assert raw_nodes == [transpose, transpose_with_kwargs, flatten]
    assert transpose.args == () and transpose.kwargs == {}
    assert transpose_with_kwargs.kwargs == {"dim0": 0, "dim1": 1}
    assert flatten.args == () and flatten.kwargs == {}

    # Removing the malformed dead nodes leaves a runnable graph.
    for node in raw_nodes:
        raw.erase_node(node)
    runnable_raw = fx.GraphModule({}, raw)
    torch.testing.assert_close(_run(runnable_raw, sample), sample)


def test_detach_with_constant_input_is_untouched() -> None:
    graph = fx.Graph()
    graph.placeholder("x")
    detach = graph.call_method("detach", (0,))
    graph.output(detach)

    events = canonicalize_graph(_GraphOnly(graph))  # type: ignore[arg-type]

    assert events == []
    assert [str(node.target) for node in _method_nodes(_GraphOnly(graph))] == ["detach"]


def test_recompile_only_when_something_changed() -> None:
    unchanged = _manual_graph(lambda graph, x: graph.call_method("contiguous", (x,)))
    recompiles: list[int] = []
    unchanged.recompile = lambda: recompiles.append(1)  # type: ignore[method-assign]

    assert canonicalize_graph(unchanged) == []
    assert recompiles == []

    changed = _manual_graph(lambda graph, x: graph.call_method("detach", (x,)))
    changed.recompile = lambda: recompiles.append(1)  # type: ignore[method-assign]

    assert len(canonicalize_graph(changed)) == 1
    assert recompiles == [1]


def test_simplifier_integration_reports_events_and_matches() -> None:
    class PipelineModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(8, 8)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            y = self.proj(x)
            y = y.view(2, 16)
            y = y.transpose(-1, -2)
            y = y.permute(1, 0)
            y = y.flatten()
            return y.detach()

    torch.manual_seed(101)
    model = PipelineModel().eval()
    x = torch.randn(4, 8)
    reference = _run(model, x)

    config = markat.SimplificationConfig(
        robotics=markat.RoboticsConfig(enabled=False),
        algebraic=markat.AlgebraicConfig(enabled=False),
        structural=markat.StructuralConfig(enabled=False),
        quantization=markat.QuantizationConfig(enabled=False),
    )
    gm, report = markat.simplify(model, example_inputs=(x,), config=config)

    canonical_events = [event for event in report.rewrites if event.phase == "canonicalize"]
    assert {event.rule_name for event in canonical_events} == {
        "view_to_reshape",
        "transpose_to_function",
        "permute_to_function",
        "flatten_to_function",
        "detach_elision",
    }
    assert _method_nodes(gm) == []
    functions = _function_nodes(gm)
    assert any(node.target is torch.reshape for node in functions)
    assert any(node.target is torch.flatten for node in functions)
    torch.testing.assert_close(_run(gm, x), reference)
    assert report.fidelity is not None
    assert report.fidelity.cosine_similarity > 0.9999
