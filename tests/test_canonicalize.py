# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Tests for canonical graph normalization (MKT-101, slice 5).

Covers every handled ``call_method`` and ``torch.ops.aten.*`` form: shape ops
(``view``/``reshape``/``flatten`` with tuple/keyword spellings and negative-dim
normalization), selection ops (``split``/``chunk``), copy ops
(``contiguous``/``clone``), ``detach`` elision with metadata preservation, the
rejected/unsafe cases (unknown rank, invalid indices, malformed argument lists,
unknown shapes, unhandled methods/overloads), the simplifier integration, and
the cross-frontend equality test that asserts ``symbolic_trace``,
``torch.export``, and ScriptModule ingestion produce the same canonical node
sequence with numerical parity.
"""

from __future__ import annotations

import operator
from collections.abc import Callable
from typing import Any

import pytest
import torch
import torch.fx as fx
import torch.nn as nn

import markat
import markat.ir.canonicalize as canonicalize_mod
from markat.frontend.ingest import ingest_model
from markat.frontend.metadata import propagate_metadata
from markat.ir import canonicalize_graph, lookup_op
from markat.ir.canonicalize import (
    _aten_chunk_plan,
    _aten_flatten_plan,
    _aten_overload,
    _aten_permute_plan,
    _aten_shape_plan,
    _aten_split_plan,
    _aten_transpose_plan,
    _chunk_plan,
    _chunk_sizes,
    _chunk_split_plan,
    _concrete_shape,
    _reshape_plan,
    _split_plan,
    _tensor_is_contiguous,
)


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
    # Shapes that only collapse adjacent dims (including the identity shape
    # ``(4, 8)`` of the already-shaped input) are exact flattens; the rest stay
    # ``torch.reshape``.
    assert [node.target for node in nodes] == [
        torch.reshape,
        torch.flatten,
        torch.flatten,
        torch.reshape,
        torch.flatten,
        torch.reshape,
        torch.reshape,
    ]
    assert nodes[0].args[1] == (2, 16)
    assert nodes[1].args[1:] == (0, 0)
    assert nodes[2].args[1:] == (0, 0)
    assert nodes[3].args[1] == (2, 16)
    assert nodes[4].args[1:] == (0, 0)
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
            return x.sigmoid().relu()

    model = UnhandledModel().eval()
    gm = _trace(model)

    events = canonicalize_graph(gm)

    assert events == []
    assert [str(node.target) for node in _method_nodes(gm)] == ["sigmoid", "relu"]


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
    unchanged = _manual_graph(lambda graph, x: graph.call_method("sigmoid", (x,)))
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


def test_split_method_spellings_and_dim_normalization() -> None:
    class SplitModel(nn.Module):
        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
            a = x.split(2)
            b = x.split(2, dim=0)
            c = x.split([2, 2], 0)
            d = x.split(2, -1)
            return a[0], a[1], b[0], b[1], c[0], c[1], d[0], d[1], d[2], d[3]

    model = SplitModel().eval()
    x = torch.randn(4, 8)
    reference = _run(model, x)
    gm = _trace(model)
    propagate_metadata(gm, (x,))

    events = canonicalize_graph(gm)

    assert len(events) == 4
    assert {event.rule_name for event in events} == {"split_to_function"}
    assert _method_nodes(gm) == []
    splits = [node for node in _function_nodes(gm) if node.target is torch.split]
    assert len(splits) == 4
    assert [node.args[1] for node in splits] == [2, 2, (2, 2), 2]
    # The negative dim is normalized against the propagated rank.
    assert [node.args[2] for node in splits] == [0, 0, 0, 1]
    torch.testing.assert_close(_run(gm, x), reference)


def test_chunk_methods_lower_to_split_with_exact_sizes() -> None:
    class ChunkModel(nn.Module):
        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
            a = x.chunk(2)
            b = x.chunk(3, dim=1)
            return a[0], a[1], b[0], b[1], b[2]

    model = ChunkModel().eval()
    x = torch.randn(4, 8)
    reference = _run(model, x)
    gm = _trace(model)
    propagate_metadata(gm, (x,))

    events = canonicalize_graph(gm)

    assert len(events) == 2
    assert {event.rule_name for event in events} == {"chunk_to_split"}
    assert _method_nodes(gm) == []
    splits = [node for node in _function_nodes(gm) if node.target is torch.split]
    # chunk(2) on dim 0 of size 4 -> (2, 2); chunk(3) on dim 1 of size 8 -> (3, 3, 2).
    assert [node.args[1] for node in splits] == [(2, 2), (3, 3, 2)]
    assert [node.args[2] for node in splits] == [0, 1]
    torch.testing.assert_close(_run(gm, x), reference)


def test_chunk_with_unknown_shape_falls_back_to_torch_chunk() -> None:
    gm = _manual_graph(lambda graph, x: graph.call_method("chunk", (x, 2)))
    placeholder = gm.graph.nodes.__iter__().__next__()
    placeholder.meta.pop("markat_shape", None)

    events = canonicalize_graph(gm)

    assert len(events) == 1
    assert events[0].rule_name == "chunk_to_function"
    (node,) = _function_nodes(gm)
    assert node.target is torch.chunk
    assert node.args[1:] == (2, 0)


def test_contiguous_and_clone_methods_canonicalize() -> None:
    class CopyModel(nn.Module):
        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
            y = x.transpose(0, 1)
            return y.contiguous(), y.clone(), x.contiguous()

    model = CopyModel().eval()
    x = torch.randn(4, 8)
    reference = _run(model, x)
    gm = _trace(model)
    propagate_metadata(gm, (x,))

    events = canonicalize_graph(gm)

    assert {event.rule_name for event in events} == {
        "transpose_to_function",
        "contiguous_to_function",
        "clone_to_function",
        "contiguous_noop_elision",
    }
    assert _method_nodes(gm) == []
    functions = _function_nodes(gm)
    contiguous = _aten_overload("contiguous", "default")
    assert contiguous is not None
    assert [node.target for node in functions] == [torch.transpose, contiguous, torch.clone]
    # ``x.contiguous()`` on the contiguous placeholder is an eager no-op: the
    # third output is the placeholder itself.
    output = next(node for node in gm.graph.nodes if node.op == "output")
    assert output.args[0][2] is gm.graph.nodes.__iter__().__next__()
    torch.testing.assert_close(_run(gm, x), reference)


def test_aten_contiguous_on_contiguous_input_is_elided() -> None:
    contiguous = _aten_overload("contiguous", "default")
    assert contiguous is not None
    gm = _manual_graph(lambda graph, x: graph.call_function(contiguous, (x,)))
    placeholder = gm.graph.nodes.__iter__().__next__()

    class _TensorMeta:
        shape = (4, 8)
        stride = (8, 1)

    placeholder.meta["tensor_meta"] = _TensorMeta()

    events = canonicalize_graph(gm)

    assert len(events) == 1
    assert events[0].rule_name == "aten_contiguous_noop_elision"
    assert _function_nodes(gm) == []


def test_aten_overloads_normalize_to_function_targets() -> None:
    view = _aten_overload("view", "default")
    reshape = _aten_overload("reshape", "default")
    transpose = _aten_overload("transpose", "int")
    permute = _aten_overload("permute", "default")
    flatten = _aten_overload("flatten", "using_ints")
    split = _aten_overload("split", "Tensor")
    split_sizes = _aten_overload("split_with_sizes", "default")
    chunk = _aten_overload("chunk", "default")
    contiguous = _aten_overload("contiguous", "default")
    clone = _aten_overload("clone", "default")
    detach = _aten_overload("detach", "default")
    for overload in (
        view,
        reshape,
        transpose,
        permute,
        flatten,
        split,
        split_sizes,
        chunk,
        contiguous,
        clone,
        detach,
    ):
        assert overload is not None

    def build(graph: fx.Graph, x: fx.Node) -> Any:
        viewed = graph.call_function(view, (x, [2, 16]))
        reshaped = graph.call_function(reshape, (x, [8, 4]))
        transposed = graph.call_function(transpose, (x, 0, 1))
        permuted = graph.call_function(permute, (x, [1, 0]))
        flattened = graph.call_function(flatten, (x, 0, 1))
        split_node = graph.call_function(split, (x, 2, 0))
        split_sizes_node = graph.call_function(split_sizes, (x, [2, 2], 0))
        chunk_node = graph.call_function(chunk, (x, 2, 0))
        cloned = graph.call_function(clone, (x,))
        contiguous_node = graph.call_function(contiguous, (x,))
        detached = graph.call_function(detach, (x,))
        return (
            viewed,
            reshaped,
            transposed,
            permuted,
            flattened,
            graph.call_function(operator.getitem, (split_node, 0)),
            graph.call_function(operator.getitem, (split_node, 1)),
            graph.call_function(operator.getitem, (split_sizes_node, 0)),
            graph.call_function(operator.getitem, (split_sizes_node, 1)),
            graph.call_function(operator.getitem, (chunk_node, 0)),
            graph.call_function(operator.getitem, (chunk_node, 1)),
            cloned,
            contiguous_node,
            detached,
        )

    gm = _manual_graph(build)
    events = canonicalize_graph(gm)

    assert {event.rule_name for event in events} == {
        "aten_view_to_reshape",
        "aten_reshape_to_reshape",
        "aten_transpose_to_function",
        "aten_permute_to_function",
        "aten_flatten_to_function",
        "aten_split_to_function",
        "aten_chunk_to_split",
        "aten_clone_to_function",
        "aten_detach_elision",
    }
    functions = _function_nodes(gm)
    assert [node.target for node in functions] == [
        torch.reshape,
        torch.reshape,
        torch.transpose,
        torch.permute,
        torch.flatten,
        torch.split,
        torch.split,
        torch.split,
        torch.clone,
        contiguous,
        operator.getitem,
        operator.getitem,
        operator.getitem,
        operator.getitem,
        operator.getitem,
        operator.getitem,
    ]
    assert functions[0].args[1] == (2, 16)
    assert functions[1].args[1] == (8, 4)
    assert functions[3].args[1] == (1, 0)
    assert functions[5].args[1:] == (2, 0)
    assert functions[6].args[1:] == ((2, 2), 0)
    assert functions[7].args[1:] == ((2, 2), 0)
    x = torch.randn(4, 8)
    outputs = _run(gm, x)
    expected = (
        x.reshape(2, 16),
        x.reshape(8, 4),
        x.transpose(0, 1),
        x.permute(1, 0),
        x.flatten(0, 1),
        x.split(2, 0)[0],
        x.split(2, 0)[1],
        x.split([2, 2], 0)[0],
        x.split([2, 2], 0)[1],
        x.chunk(2, 0)[0],
        x.chunk(2, 0)[1],
        x,
        x,
        x,
    )
    for actual, wanted in zip(outputs, expected, strict=True):
        torch.testing.assert_close(actual, wanted)


def test_aten_clone_with_contiguous_memory_format_maps_to_contiguous() -> None:
    clone = _aten_overload("clone", "default")
    contiguous = _aten_overload("contiguous", "default")
    assert clone is not None and contiguous is not None
    gm = _manual_graph(
        lambda graph, x: graph.call_function(
            clone, (x,), {"memory_format": torch.contiguous_format}
        )
    )

    events = canonicalize_graph(gm)

    assert len(events) == 1
    assert events[0].rule_name == "aten_clone_to_contiguous"
    (node,) = _function_nodes(gm)
    assert node.target is contiguous
    assert node.args == (gm.graph.nodes.__iter__().__next__(),)


def test_atten_unsafe_and_malformed_forms_are_untouched() -> None:
    view = _aten_overload("view", "default")
    transpose = _aten_overload("transpose", "int")
    permute = _aten_overload("permute", "default")
    flatten = _aten_overload("flatten", "using_ints")
    split = _aten_overload("split", "Tensor")
    chunk = _aten_overload("chunk", "default")
    clone = _aten_overload("clone", "default")
    contiguous = _aten_overload("contiguous", "default")
    detach = _aten_overload("detach", "default")
    for overload in (view, transpose, permute, flatten, split, chunk, clone, contiguous, detach):
        assert overload is not None

    def build(graph: fx.Graph, x: fx.Node) -> Any:
        # Shape arguments must be concrete int containers; traced containers
        # and non-integer entries cannot be normalized safely.
        graph.call_function(view, (x,))
        graph.call_function(view, (x, x))
        graph.call_function(view, (x, [2, 16.0]))
        graph.call_function(view, (x, [2, 16]), {"foo": 1})
        # Dim arguments must be integers, without duplicate/extra arguments.
        graph.call_function(transpose, (x, 0))
        graph.call_function(transpose, (x, 0.0, 1))
        graph.call_function(permute, (x, [0, 1.0]))
        graph.call_function(flatten, (x, 0, 1, 2))
        graph.call_function(split, (x,))
        graph.call_function(split, (x, "two"))
        graph.call_function(chunk, (x, "two"))
        # Only the plain clone form and the contiguous memory format are copies
        # we can canonicalize; other formats stay put.
        graph.call_function(clone, (x,), {"memory_format": torch.preserve_format})
        graph.call_function(contiguous, (x,), {"memory_format": torch.preserve_format})
        graph.call_function(detach, (x, 1))
        return x

    gm = _manual_graph(build)
    events = canonicalize_graph(gm)

    assert events == []
    assert len(_function_nodes(gm)) == 14


def test_missing_atten_overloads_are_skipped(monkeypatch: pytest.MonkeyPatch) -> None:
    view = _aten_overload("view", "default")
    clone = _aten_overload("clone", "default")
    chunk = _aten_overload("chunk", "default")
    contiguous = _aten_overload("contiguous", "default")
    assert view is not None and clone is not None and chunk is not None
    assert contiguous is not None

    gm = _manual_graph(
        lambda graph, x: (
            graph.call_function(view, (x, [2, 16])),
            graph.call_function(clone, (x,)),
            graph.call_function(chunk, (x, 2)),
            graph.call_method("contiguous", (x,)),
        )
    )
    monkeypatch.setattr(canonicalize_mod, "_ATEN_VIEW", None)
    monkeypatch.setattr(canonicalize_mod, "_ATEN_CLONE", None)
    monkeypatch.setattr(canonicalize_mod, "_ATEN_CHUNK", None)
    monkeypatch.setattr(canonicalize_mod, "_ATEN_CONTIGUOUS", None)

    events = canonicalize_graph(gm)

    # Without a resolved overload the canonicalizer cannot name a target, so
    # every form is left for the registry's unknown-op fallback.
    assert events == []
    assert len(_function_nodes(gm)) == 3
    assert [str(node.target) for node in _method_nodes(gm)] == ["contiguous"]


def test_unregistered_and_unsafe_forms_are_left_untouched() -> None:
    class UnregisteredModel(nn.Module):
        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
            return x.sigmoid(), torch.relu(x), x.softmax(dim=-1)

    gm = _trace(UnregisteredModel())
    propagate_metadata(gm, (torch.randn(4, 8),))
    assert canonicalize_graph(gm) == []
    assert {str(node.target) for node in _method_nodes(gm)} == {"sigmoid", "softmax"}
    assert any(node.target is torch.relu for node in _function_nodes(gm))


def test_cross_frontend_canonical_sequences_and_parity() -> None:
    torch.manual_seed(123)
    model = _CrossFrontendLayoutModel().eval()
    x = torch.randn(4, 8)
    y = torch.randn(4, 8)
    with torch.no_grad():
        reference = model(x, y)

    graph_modules = [
        fx.symbolic_trace(model),
        ingest_model(torch.export.export(model, (x, y), strict=False)),
        ingest_model(torch.jit.script(model), example_inputs=(x, y)),
    ]
    sequences: list[list[tuple[Any, ...]]] = []
    for gm in graph_modules:
        propagate_metadata(gm, (x, y))
        canonicalize_graph(gm)
        propagate_metadata(gm, (x, y))
        assert _method_nodes(gm) == []
        sequences.append(_canonical_sequence(gm))
        with torch.no_grad():
            outputs = gm(x, y)
        assert isinstance(outputs, tuple)
        assert len(outputs) == len(reference)
        for actual, wanted in zip(outputs, reference, strict=True):
            torch.testing.assert_close(actual, wanted)

    assert sequences[0] == sequences[1] == sequences[2]
    names = [entry[1] for entry in sequences[0]]
    assert {
        "reshape",
        "transpose",
        "permute",
        "flatten",
        "contiguous",
        "clone",
        "split",
        "getitem",
    } <= set(names)
    # chunk is the sugar form that ATen lowers to split, so the canonical
    # sequence carries the primitive target on every frontend.
    assert "chunk" not in names


def test_cross_frontend_elides_noop_contiguous() -> None:
    model = _NoopContiguousModel().eval()
    x = torch.randn(4, 8)
    y = torch.randn(4, 8)
    graph_modules = [
        fx.symbolic_trace(model),
        ingest_model(torch.export.export(model, (x, y), strict=False)),
        ingest_model(torch.jit.script(model), example_inputs=(x, y)),
    ]
    sequences: list[list[tuple[Any, ...]]] = []
    for gm in graph_modules:
        propagate_metadata(gm, (x, y))
        events = canonicalize_graph(gm)
        propagate_metadata(gm, (x, y))
        assert all(event.rule_name == "contiguous_noop_elision" for event in events)
        sequences.append(_canonical_sequence(gm))
        with torch.no_grad():
            outputs = gm(x, y)
        torch.testing.assert_close(outputs[0], x)
        torch.testing.assert_close(outputs[1], y)
    assert sequences[0] == sequences[1] == sequences[2]
    assert "contiguous" not in [entry[1] for entry in sequences[0]]


class _CrossFrontendLayoutModel(nn.Module):
    """Tensor-only layout/copy/selection model used by the cross-frontend test."""

    def forward(self, x: torch.Tensor, y: torch.Tensor):
        a = x.view(2, 16)
        b = a.transpose(0, 1)
        c = b.permute(1, 0)
        d = c.flatten()
        e = d.reshape(4, 8)
        f = e.transpose(0, 1).contiguous()
        g = f.clone()
        h = y.detach()
        s1, s2 = e.split(4, dim=1)
        k1, k2 = e.chunk(2, dim=0)
        return a, b, c, d, e, f, g, h, s1, s2, k1, k2


class _NoopContiguousModel(nn.Module):
    """Both inputs are already contiguous, so eager leaves them untouched."""

    def forward(self, x: torch.Tensor, y: torch.Tensor):
        return x.contiguous(), y.contiguous()


def _canonical_sequence(gm: fx.GraphModule) -> list[tuple[Any, ...]]:
    """``(op, canonical name, shape, dtype)`` for every non-boundary node."""
    sequence: list[tuple[Any, ...]] = []
    for node in gm.graph.nodes:
        if node.op in ("placeholder", "output"):
            continue
        descriptor = lookup_op(node)
        if descriptor is not None:
            name: Any = descriptor.name
        elif node.op == "call_method":
            name = str(node.target)
        else:
            name = getattr(node.target, "__name__", str(node.target))
        shape = node.meta.get("markat_shape")
        normalized_shape = tuple(shape) if isinstance(shape, (tuple, list)) else None
        dtype = node.meta.get("markat_dtype")
        sequence.append((node.op, name, normalized_shape, str(dtype)))
    return sequence


def _plan_graph() -> tuple[fx.Graph, fx.Node, Callable[..., fx.Node], Callable[..., fx.Node]]:
    """Raw graph plus ``method``/``function`` node builders over a shaped input."""
    graph = fx.Graph()
    x = graph.placeholder("x")
    x.meta["markat_shape"] = (4, 8)
    x.meta["markat_dtype"] = torch.float32

    def method(name: str, args: tuple[Any, ...], kwargs: dict[str, Any] | None = None) -> fx.Node:
        return graph.call_method(name, args, kwargs or {})

    def function(target: Any, args: tuple[Any, ...], kwargs: dict[str, Any] | None = None) -> fx.Node:
        return graph.call_function(target, args, kwargs or {})

    return graph, x, method, function


def test_plan_helpers_reject_malformed_arguments() -> None:
    graph, x, method, function = _plan_graph()
    view = _aten_overload("view", "default")
    reshape = _aten_overload("reshape", "default")
    transpose = _aten_overload("transpose", "int")
    permute = _aten_overload("permute", "default")
    flatten = _aten_overload("flatten", "using_ints")
    split = _aten_overload("split", "Tensor")
    chunk = _aten_overload("chunk", "default")
    for overload in (view, reshape, transpose, permute, flatten, split, chunk):
        assert overload is not None

    # shape plans
    assert _reshape_plan(method("view", (x,), {"foo": 1})) is None
    assert _concrete_shape(method("view", (x, (4, 8)))) is None
    x.meta["markat_shape"] = (4, "symbolic")
    assert _concrete_shape(x) is None
    x.meta["markat_shape"] = (4, 8)
    assert _aten_shape_plan(function(view, (x,))) is None
    assert _aten_shape_plan(function(reshape, (x, [4, 8.0]))) is None
    assert _aten_shape_plan(function(view, (x, [4, 8]), {"foo": 1})) is None

    # transpose plans
    assert _aten_transpose_plan(function(transpose, (x, 0))) is None
    assert _aten_transpose_plan(function(transpose, (x, 0.0, 1))) is None

    # permute plans
    assert _aten_permute_plan(function(permute, (x, [1, 0]), {"foo": 1})) is None
    assert _aten_permute_plan(function(permute, (x,))) is None
    assert _aten_permute_plan(function(permute, (x, [0, 5]))) is None

    # flatten plans
    assert _aten_flatten_plan(function(flatten, (x, 0, 5))) is None

    # method split plans
    assert _split_plan(method("split", ())) is None
    assert _split_plan(method("split", (x, 2), {"foo": 1})) is None
    assert _split_plan(method("split", (x,))) is None
    assert _split_plan(method("split", (x, 2, 0), {"dim": 1})) is None
    assert _split_plan(method("split", (x, [2, 2.0]))) is None
    assert _split_plan(method("split", (x, "two"))) is None
    assert _split_plan(method("split", (x, 2, 5))) is None

    # ATen split plans
    assert _aten_split_plan(function(split, (x, 2, 0), {"dim": 0})) is None
    assert _aten_split_plan(function(split, (x, 2), {"foo": 1})) is None
    assert _aten_split_plan(function(split, (x,))) is None
    assert _aten_split_plan(function(split, (x, [2, 2.0]))) is None
    assert _aten_split_plan(function(split, (x, 2, 5))) is None
    assert _aten_split_plan(function(split, (x, 2), {"dim": 1})) == (x, 2, 1)

    # method chunk plans
    assert _chunk_plan(method("chunk", ())) is None
    assert _chunk_plan(method("chunk", (x, 2), {"foo": 1})) is None
    assert _chunk_plan(method("chunk", (x,))) is None
    assert _chunk_plan(method("chunk", (x, 2, 0), {"dim": 1})) is None
    assert _chunk_plan(method("chunk", (x, "two"))) is None
    assert _chunk_plan(method("chunk", (x, 2, 5))) is None

    # ATen chunk plans
    assert _aten_chunk_plan(function(chunk, (x,))) is None
    assert _aten_chunk_plan(function(chunk, (x, 2), {"foo": 1})) is None
    assert _aten_chunk_plan(function(chunk, (x, 2, 0), {"dim": 1})) is None
    assert _aten_chunk_plan(function(chunk, (x, "two"))) is None
    assert _aten_chunk_plan(function(chunk, (x, 2, 5))) is None
    assert _aten_chunk_plan(function(chunk, (x, 2), {"dim": 1})) == (x, 2, 1)

    # chunk -> split needs an FX input and a known, non-empty dimension.
    constant_chunk = method("chunk", (0, 2))
    assert _chunk_split_plan(constant_chunk, 2, 0) is None
    unknown = method("chunk", (x, 2))
    x.meta.pop("markat_shape", None)
    assert _chunk_split_plan(unknown, 2, 0) is None
    x.meta["markat_shape"] = (0, 8)
    assert _chunk_split_plan(unknown, 2, 0) is None


def test_atten_overload_resolution_is_defensive() -> None:
    assert _aten_overload("no_such_markat_operator", "default") is None
    assert _aten_overload("view", "no_such_overload") is None


def test_chunk_sizes_boundaries() -> None:
    assert _chunk_sizes(0, 2) is None
    assert _chunk_sizes(4, 0) is None
    assert _chunk_sizes(4, 2) == (2, 2)
    assert _chunk_sizes(8, 3) == (3, 3, 2)
    assert _chunk_sizes(2, 5) == (1, 1)
    assert _chunk_sizes(4, 5) == (1, 1, 1, 1)


def test_tensor_is_contiguous_metadata_guards() -> None:
    graph = fx.Graph()
    node = graph.placeholder("x")
    graph.output(node)

    class _Meta:
        def __init__(self, shape: Any, stride: Any) -> None:
            self.shape = shape
            self.stride = stride

    assert _tensor_is_contiguous(node) is False  # no tensor metadata
    node.meta["tensor_meta"] = _Meta((4, 8), None)
    assert _tensor_is_contiguous(node) is False
    node.meta["tensor_meta"] = _Meta(("bad", 8), (8, 1))
    assert _tensor_is_contiguous(node) is False
    node.meta["tensor_meta"] = _Meta((4, 8), (8,))
    assert _tensor_is_contiguous(node) is False
    node.meta["tensor_meta"] = _Meta((0, 8), (1, 1))
    assert _tensor_is_contiguous(node) is True  # empty tensors are contiguous
    node.meta["tensor_meta"] = _Meta((4, 8), (8, 1))
    assert _tensor_is_contiguous(node) is True
    node.meta["tensor_meta"] = _Meta((4, 8), (1, 8))
    assert _tensor_is_contiguous(node) is False


def test_dispatch_skips_malformed_method_and_atten_nodes() -> None:
    view = _aten_overload("view", "default")
    reshape = _aten_overload("reshape", "default")
    transpose = _aten_overload("transpose", "int")
    permute = _aten_overload("permute", "default")
    flatten = _aten_overload("flatten", "using_ints")
    split = _aten_overload("split", "Tensor")
    chunk = _aten_overload("chunk", "default")
    contiguous = _aten_overload("contiguous", "default")
    clone = _aten_overload("clone", "default")
    for overload in (view, reshape, transpose, permute, flatten, split, chunk, contiguous, clone):
        assert overload is not None

    # A raw graph is used because zero-argument call_method nodes cannot be
    # code-generated; no rewrite happens, so ``_GraphOnly`` never recompiles.
    graph = fx.Graph()
    x = graph.placeholder("x")
    x.meta["markat_shape"] = (4, 8)
    x.meta["markat_dtype"] = torch.float32
    # Malformed method spellings: the plan helpers reject them and the dispatch
    # falls through without an event.
    graph.call_method("split", ())
    graph.call_method("split", (x, 2, 0), {"dim": 1})
    graph.call_method("chunk", ())
    graph.call_method("chunk", (x, "two"))
    # Constant receivers and memory-format overrides are not layout operations.
    graph.call_method("contiguous", (0,))
    graph.call_method("contiguous", (x,), {"memory_format": torch.preserve_format})
    graph.call_method("clone", (0,))
    # Malformed ATen overload spellings.
    graph.call_function(view, (x,))
    graph.call_function(reshape, (x,))
    graph.call_function(transpose, (x, 0))
    graph.call_function(permute, (x,))
    graph.call_function(flatten, (x, 0, 5))
    graph.call_function(split, (x,))
    graph.call_function(chunk, (x,))
    graph.call_function(contiguous, (0,))
    graph.call_function(clone, (0,))
    graph.output(x)
    holder = _GraphOnly(graph)

    assert canonicalize_graph(holder) == []  # type: ignore[arg-type]
    assert len(_function_nodes(holder)) == 9  # type: ignore[arg-type]
    assert len(_method_nodes(holder)) == 7  # type: ignore[arg-type]


def test_atten_chunk_with_unknown_shape_falls_back_to_torch_chunk() -> None:
    chunk = _aten_overload("chunk", "default")
    assert chunk is not None
    gm = _manual_graph(lambda graph, x: graph.call_function(chunk, (x, 2)))
    placeholder = gm.graph.nodes.__iter__().__next__()
    placeholder.meta.pop("markat_shape", None)

    events = canonicalize_graph(gm)

    assert len(events) == 1
    assert events[0].rule_name == "aten_chunk_to_function"
    (node,) = _function_nodes(gm)
    assert node.target is torch.chunk


def test_atten_clone_contiguous_needs_a_resolved_contiguous_overload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clone = _aten_overload("clone", "default")
    assert clone is not None
    gm = _manual_graph(
        lambda graph, x: graph.call_function(
            clone, (x,), {"memory_format": torch.contiguous_format}
        )
    )
    monkeypatch.setattr(canonicalize_mod, "_ATEN_CONTIGUOUS", None)

    assert canonicalize_graph(gm) == []


def test_cdist_and_rfft2_irfft2_simplify_and_onnx_ort_parity() -> None:
    """MKT-1716 (#552): lower cdist(p=2) and static 2D rfft2/irfft2 to ONNX-exportable real ops."""
    import markat

    torch.manual_seed(1716)

    # 1. torch.cdist(p=2) + aten._cdist_forward + ONNX/ORT parity.
    class _CdistNet(nn.Module):
        def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            return torch.cdist(a, b, p=2.0)

    a = torch.randn(2, 5, 3)
    b = torch.randn(2, 7, 3)
    c_mod = _CdistNet().eval()
    gm_c, rep_c = markat.simplify(
        c_mod, (a, b), config=markat.SimplificationConfig(unified_egraph_mode=False)
    )
    assert any(e.rule_name == "cdist_to_l2_norm" for e in rep_c.rewrites)
    markat.export_onnx(gm_c, (a, b), verify_ort=True)
    torch.testing.assert_close(gm_c(a, b), c_mod(a, b), atol=1e-5, rtol=1e-5)

    # Non-p=2 cdist, mismatched feature dims, int dtype, and skip_rewrites are declined.
    class _CdistP1(nn.Module):
        def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            return torch.cdist(x, y, p=1.0)

    gm_p1 = fx.symbolic_trace(_CdistP1())
    propagate_metadata(gm_p1, (a, b))
    assert canonicalize_graph(gm_p1) == []

    gm_cskip = fx.symbolic_trace(_CdistNet())
    propagate_metadata(gm_cskip, (a, b))
    assert canonicalize_graph(gm_cskip, skip_rewrites={"canonicalize:cdist_to_l2_norm:0"}) == []

    # 2. Static-shape 2D FNO (rfft2 -> view_as_complex einsum -> irfft2) + ONNX/ORT parity.
    class _FNO2D(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.randn(2, 2, 8, 5, 2) * 0.1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            ft = torch.fft.rfft2(x, norm="ortho")
            out_ft = torch.einsum("bixy,ioxy->boxy", ft, torch.view_as_complex(self.w))
            return torch.fft.irfft2(out_ft, s=(x.shape[-2], x.shape[-1]), norm="ortho")

    x = torch.randn(1, 2, 8, 8)
    fno_mod = _FNO2D().eval()
    gm_f, rep_f = markat.simplify(
        fno_mod, (x,), config=markat.SimplificationConfig(unified_egraph_mode=False)
    )
    rules_f = {e.rule_name for e in rep_f.rewrites}
    assert {"rfft2_to_real_dft", "irfft2_to_real_idft"} <= rules_f
    markat.export_onnx(gm_f, (x,), verify_ort=True)
    torch.testing.assert_close(gm_f(x), fno_mod(x), atol=1e-5, rtol=1e-5)

    # 3. Direct rfft2 -> .real/.imag + complex mul + view_as_real + irfft2(s=None, norm='forward').
    class _FFTVariants(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("scale_c", torch.complex(torch.ones(1, 2, 6, 4), torch.zeros(1, 2, 6, 4)))

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            ft = torch.fft.rfft2(x, norm="forward")
            scaled = ft * self.scale_c
            rec = torch.fft.irfft2(scaled, norm="forward")
            return rec, torch.view_as_real(ft)

    x_odd = torch.randn(1, 2, 6, 6)
    v_mod = _FFTVariants().eval()
    gm_v = fx.symbolic_trace(v_mod)
    propagate_metadata(gm_v, (x_odd,))
    ev_v = canonicalize_graph(gm_v)
    assert {e.rule_name for e in ev_v} >= {"rfft2_to_real_dft", "irfft2_to_real_idft"}
    rec_out, var_out = gm_v(x_odd)
    rec_ref, var_ref = v_mod(x_odd)
    torch.testing.assert_close(rec_out, rec_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(var_out, var_ref, atol=1e-5, rtol=1e-5)

    # 4. skip_rewrites & missing-shape guard on rfft2.
    gm_fskip = fx.symbolic_trace(fno_mod)
    assert canonicalize_graph(gm_fskip) == []
    propagate_metadata(gm_fskip, (x,))
    assert (
        canonicalize_graph(
            gm_fskip,
            skip_rewrites={
                "canonicalize:rfft2_to_real_dft:0",
                "canonicalize:irfft2_to_real_idft:0",
            },
        )
        == []
    )

    # 5. .real / .imag + torch.complex -> irfft2, plus negative/boundary guards.
    class _RealImagComplex(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            ft = torch.fft.rfft2(x)
            re = ft.real * 2.0
            im = ft.imag * 2.0
            return torch.fft.irfft2(torch.complex(re, im), s=(8, 8))

    ric = _RealImagComplex().eval()
    gm_ric = fx.symbolic_trace(ric)
    propagate_metadata(gm_ric, (x,))
    assert {e.rule_name for e in canonicalize_graph(gm_ric)} >= {
        "rfft2_to_real_dft",
        "irfft2_to_real_idft",
    }
    torch.testing.assert_close(gm_ric(x), ric(x), atol=1e-5, rtol=1e-5)

    # cdist & fft2 negative guards (shape mismatch, int dtype, bad norm/dim/s, unresolved irfft2).
    gm_cd_mm = fx.symbolic_trace(_CdistNet())
    propagate_metadata(gm_cd_mm, (torch.randn(2, 5, 3), torch.randn(2, 7, 4)))
    for n in gm_cd_mm.graph.nodes:
        if n.op == "placeholder":
            n.meta["markat_shape"] = (2, 5, 3) if n.name == "a" else (2, 7, 4)
    assert canonicalize_graph(gm_cd_mm) == []

    gm_cd_int = fx.symbolic_trace(_CdistNet())
    for n in gm_cd_int.graph.nodes:
        if n.op == "placeholder":
            n.meta["markat_shape"] = (2, 5, 3)
            n.meta["markat_dtype"] = torch.int64
    assert canonicalize_graph(gm_cd_int) == []

    class _BadFFT(nn.Module):
        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            a = torch.fft.rfft2(x, dim=(0, 1))
            b = torch.fft.rfft2(x, s=(4, 4))
            c = torch.fft.irfft2(a, s=(4, 4))
            return a, b, c

    gm_bf = fx.symbolic_trace(_BadFFT())
    for n in gm_bf.graph.nodes:
        if n.op == "placeholder":
            n.meta["val"] = torch.zeros(1, 2, 8, 8)
    assert canonicalize_graph(gm_bf) == []

    # irfft2 with standalone view_as_complex input, inferred shape from val, and buffer collision.
    class _StandaloneIRFFT(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("_dft_w_0_re", torch.zeros(1))

        def forward(self, z_ri: torch.Tensor) -> torch.Tensor:
            return torch.fft.irfft2(torch.view_as_complex(z_ri))

    gm_sir = fx.symbolic_trace(_StandaloneIRFFT())
    for n in gm_sir.graph.nodes:
        if n.op == "call_function" and n.target is torch.view_as_complex:
            n.meta["markat_shape"] = (1, 2, 8, 5)
            n.meta["val"] = torch.zeros(1, 2, 8, 5, dtype=torch.complex64)
    assert any(e.rule_name == "irfft2_to_real_idft" for e in canonicalize_graph(gm_sir))

    # rfft2 with integer dtype & invalid norm, and irfft2 with invalid norm / non-complex input.
    g_bad = fx.Graph()
    gx = g_bad.placeholder("x")
    gx.meta["markat_shape"] = (1, 2, 8, 8)
    gx.meta["markat_dtype"] = torch.int32
    g_bad.call_function(torch.fft.rfft2, (gx,))
    gx_f = g_bad.placeholder("xf")
    gx_f.meta["markat_shape"] = (1, 2, 8, 8)
    gx_f.meta["markat_dtype"] = torch.float32
    g_bad.call_function(torch.fft.rfft2, (gx_f,), {"norm": "bad"})
    g_bad.call_function(torch.fft.rfft2, (gx_f,), {"dim": (0, 1)})
    g_bad.call_function(torch.fft.rfft2, (gx_f,), {"s": (4, 4)})
    g_bad.call_function(torch.fft.irfft2, (gx_f,))
    zc = g_bad.call_function(torch.complex, (gx_f, gx_f))
    g_bad.call_function(torch.fft.irfft2, (zc,), {"norm": "bad"})
    g_bad.call_function(torch.fft.irfft2, (zc,))
    g_bad.output(gx_f)
    assert canonicalize_graph(fx.GraphModule(nn.Module(), g_bad)) == []


