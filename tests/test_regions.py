"""Tests for higher-order control-flow region discovery and recursive simplification (MKT-104)."""

from __future__ import annotations

import warnings

import torch
import torch.fx as fx
import torch.nn as nn
from torch._higher_order_ops.scan import scan

import markat
from markat.config import QuantizationConfig, SimplificationConfig
from markat.frontend.ingest import ingest_model
from markat.ir.regions import (
    _region_kind,
    _resolve_subgraph,
    _walk_operands,
    describe_regions,
    discover_regions,
    transform_regions,
)
from markat.simplifier import MarkatSimplifier

_DETACH = torch.ops.aten.detach.default
_RESHAPE = torch.ops.aten.reshape.default
_DETACH_NAME = str(_DETACH)
_RESHAPE_NAME = str(_RESHAPE)


def _node_targets(gm: fx.GraphModule) -> list[str]:
    return [str(node.target) for node in gm.graph.nodes]


def _placeholder_gm(root: nn.Module) -> fx.GraphModule:
    """A compiled module whose extra attributes can be referenced by later get_attr nodes."""
    graph = fx.Graph()
    pred = graph.placeholder("pred")
    x = graph.placeholder("x")
    graph.output((pred, x))
    return fx.GraphModule(root, graph)


def _simplify_ep(ep: torch.export.ExportedProgram, example_inputs: tuple[object, ...]):
    config = SimplificationConfig(quantization=QuantizationConfig(enabled=False))
    return markat.simplify(ep, example_inputs=example_inputs, config=config)


def _region_events(report, kind: str):
    return [
        event
        for event in report.rewrites
        if event.description.startswith(f"[region {kind}")
    ]


class _CondIdentity(nn.Module):
    """``cond`` whose branches both contain a removable inference identity."""

    def forward(self, pred: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        def true_fn(t: torch.Tensor) -> torch.Tensor:
            return (t.detach() * 2 + 0).reshape(3, 4)

        def false_fn(t: torch.Tensor) -> torch.Tensor:
            return t.detach().reshape(3, 4) * 1

        return torch.cond(pred, true_fn, false_fn, (x,))


def test_cond_regions_simplified_with_parity() -> None:
    torch.manual_seed(0)
    model = _CondIdentity().eval()
    x = torch.randn(3, 4)
    pred = torch.tensor(True)
    ep = torch.export.export(model, (pred, x), strict=False)

    # Both exported branches carry detach/reshape identities before simplification.
    assert _DETACH_NAME in _node_targets(ep.module().true_graph_0)
    assert _DETACH_NAME in _node_targets(ep.module().false_graph_0)

    gm, report = _simplify_ep(ep, (pred, x))

    assert str(torch.ops.higher_order.cond) in _node_targets(gm)
    assert describe_regions(gm) == ["cond(true_graph_0, false_graph_0)"]

    for branch in (gm.true_graph_0, gm.false_graph_0):
        targets = _node_targets(branch)
        assert _DETACH_NAME not in targets
        assert _RESHAPE_NAME not in targets

    events = _region_events(report, "cond")
    assert events
    assert {event.rule_name for event in events} >= {"aten_detach_elision"}
    assert any("true_graph_0" in event.description for event in events)
    assert any("false_graph_0" in event.description for event in events)

    with torch.no_grad():
        for value in (True, False):
            expected = model(torch.tensor(value), x)
            actual = gm(torch.tensor(value), x)
            assert actual.shape == (3, 4)
            assert torch.allclose(expected, actual, atol=1e-5)


def _combine(carry: torch.Tensor, x: torch.Tensor):
    updated = carry.detach() + x
    return updated, updated * 2


class _ScanModel(nn.Module):
    """Ten-step ``scan`` with a removable identity in the combine program."""

    def forward(self, xs: torch.Tensor, init: torch.Tensor):
        return scan(_combine, init, xs)


def test_scan_combine_region_simplified_with_parity() -> None:
    torch.manual_seed(1)
    model = _ScanModel().eval()
    xs = torch.randn(10, 3)
    init = torch.zeros(3)
    ep = torch.export.export(model, (xs, init), strict=False)

    assert _DETACH_NAME in _node_targets(ep.module().scan_combine_graph_0)

    gm, report = _simplify_ep(ep, (xs, init))

    # Unrolling is deferred to a later slice: the top-level scan must survive.
    assert str(torch.ops.higher_order.scan) in _node_targets(gm)
    combine = gm.scan_combine_graph_0
    assert _DETACH_NAME not in _node_targets(combine)

    events = _region_events(report, "scan")
    assert events
    assert any("scan_combine_graph_0" in event.description for event in events)
    assert {event.rule_name for event in events} >= {"aten_detach_elision"}

    with torch.no_grad():
        expected_final, expected_stack = model(xs, init)
        actual_final, actual_stack = gm(xs, init)
    assert actual_stack.shape == (10, 3)
    assert torch.allclose(expected_final, actual_final, atol=1e-5)
    assert torch.allclose(expected_stack, actual_stack, atol=1e-5)


class _CondCaptured(nn.Module):
    """``cond`` branch that closes over a registered buffer."""

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("offset", torch.arange(12, dtype=torch.float32).reshape(3, 4))

    def forward(self, pred: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        offset = self.offset
        return torch.cond(
            pred,
            lambda t: t.detach() + offset,
            lambda t: t.detach() - offset,
            (x,),
        )


def test_captured_outer_tensor_preserved() -> None:
    torch.manual_seed(2)
    model = _CondCaptured().eval()
    x = torch.randn(3, 4)
    pred = torch.tensor(True)
    original_offset = model.offset.detach().clone()
    ep = torch.export.export(model, (pred, x), strict=False)

    gm, report = _simplify_ep(ep, (pred, x))

    cond_nodes = [
        node
        for node in gm.graph.nodes
        if node.op == "call_function" and str(node.target) == str(torch.ops.higher_order.cond)
    ]
    assert len(cond_nodes) == 1
    operands = cond_nodes[0].args[3]
    assert isinstance(operands, tuple)
    # The captured buffer stays an explicit outer operand; the region pass does
    # not inline or rewrite it into the branch body.
    assert any(
        isinstance(operand, fx.Node)
        and operand.op == "get_attr"
        and str(operand.target) == "offset"
        for operand in operands
    )
    assert torch.equal(gm.offset, original_offset)

    # The lifted operand is a branch placeholder, not a branch-side constant.
    for branch in (gm.true_graph_0, gm.false_graph_0):
        placeholders = [n for n in branch.graph.nodes if n.op == "placeholder"]
        assert len(placeholders) == 2

    events = _region_events(report, "cond")
    assert any(event.rule_name == "aten_detach_elision" for event in events)

    with torch.no_grad():
        for value in (True, False):
            expected = model(torch.tensor(value), x)
            actual = gm(torch.tensor(value), x)
            assert torch.allclose(expected, actual, atol=1e-5)


class _NestedCond(nn.Module):
    """Outer ``cond`` whose true branch contains a second ``cond``."""

    def forward(self, pred: torch.Tensor, choice: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        def inner(t: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
            return torch.cond(
                u,
                lambda v: v.detach() + 2,
                lambda v: v.detach() * 3,
                (t,),
            )

        def true_fn(t: torch.Tensor) -> torch.Tensor:
            return inner(t, choice)

        def false_fn(t: torch.Tensor) -> torch.Tensor:
            return t.detach() - 1

        return torch.cond(pred, true_fn, false_fn, (x,))


def test_nested_cond_recursion_and_idempotence() -> None:
    torch.manual_seed(3)
    model = _NestedCond().eval()
    x = torch.randn(3, 4)
    pred = torch.tensor(True)
    choice = torch.tensor(True)
    ep = torch.export.export(model, (pred, choice, x), strict=False)
    gm = ingest_model(ep)

    assert describe_regions(gm) == ["cond(true_graph_0, false_graph_0)"]
    inner = gm.true_graph_0.true_graph_0
    assert _DETACH_NAME in _node_targets(inner)

    simplifier = MarkatSimplifier(
        SimplificationConfig(quantization=QuantizationConfig(enabled=False))
    )

    # Non-recursive traversal leaves the region nested inside the branch alone.
    transform_regions(gm, simplifier._simplify_region, recursive=False)
    assert _DETACH_NAME in _node_targets(inner)

    # Recursive traversal reaches it and reports the inner region's rewrite.
    events = transform_regions(gm, simplifier._simplify_region, recursive=True)
    assert _DETACH_NAME not in _node_targets(inner)
    assert any(
        event.description.startswith("[region cond true_graph_0]")
        and event.rule_name == "aten_detach_elision"
        for event in events
    )

    # A further pass is a no-op; region simplification is idempotent.
    assert transform_regions(gm, simplifier._simplify_region, recursive=True) == []

    with torch.no_grad():
        for outer in (True, False):
            for inner_choice in (True, False):
                expected = model(torch.tensor(outer), torch.tensor(inner_choice), x)
                actual = gm(torch.tensor(outer), torch.tensor(inner_choice), x)
                assert torch.allclose(expected, actual, atol=1e-5)


def test_region_kind_matching() -> None:
    graph = fx.Graph()
    placeholder = graph.placeholder("p")

    assert _region_kind(placeholder) is None
    assert _region_kind(graph.call_function(torch.ops.higher_order.cond, (placeholder,))) == "cond"
    assert _region_kind(graph.call_function(torch.ops.higher_order.scan, (placeholder,))) == "scan"
    assert (
        _region_kind(graph.call_function(torch.ops.higher_order.while_loop, (placeholder,)))
        == "while_loop"
    )

    def scan(*args: object) -> None:
        return None

    assert _region_kind(graph.call_function(scan, (placeholder,))) == "scan"

    class _BareName:
        __name__ = "custom"

        def __call__(self, *args: object) -> None:
            return None

        def __str__(self) -> str:
            return "cond"

    class _UnknownQualified:
        __name__ = "custom"

        def __call__(self, *args: object) -> None:
            return None

        def __str__(self) -> str:
            return "torch.ops.higher_order.unknown"

    class _QualifiedCond:
        __name__ = "custom"

        def __call__(self, *args: object) -> None:
            return None

        def __str__(self) -> str:
            return "torch.ops.higher_order.cond"

    assert _region_kind(graph.call_function(_BareName(), (placeholder,))) == "cond"
    assert _region_kind(graph.call_function(_QualifiedCond(), (placeholder,))) == "cond"
    assert _region_kind(graph.call_function(_UnknownQualified(), (placeholder,))) is None
    assert _region_kind(graph.call_function(torch.relu, (placeholder,))) is None

    # Operand walking descends into keyword dictionaries and nested sequences.
    assert list(_walk_operands({"b": (2, [3]), "a": [1]})) == [1, 2, 3]


def test_resolve_subgraph_defensive_paths() -> None:
    gm = _placeholder_gm(nn.Module())
    branch = fx.symbolic_trace(nn.ReLU())
    gm.add_module("branch", branch)
    gm.add_module("plain", nn.Linear(2, 2))
    gm.register_buffer("tensor_attr", torch.zeros(2))
    placeholder = next(n for n in gm.graph.nodes if n.op == "placeholder")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        missing = gm.graph.get_attr("missing_subgraph")
    tensor_attr = gm.graph.get_attr("tensor_attr")
    plain = gm.graph.get_attr("plain")

    assert _resolve_subgraph(gm, placeholder, 0) is None
    assert _resolve_subgraph(gm, missing, 0) is None
    assert _resolve_subgraph(gm, tensor_attr, 0) is None
    assert _resolve_subgraph(gm, plain, 0) is None
    assert _resolve_subgraph(gm, 3, 0) is None

    name, direct = _resolve_subgraph(gm, branch, 7)
    assert name == "direct_7"
    assert direct is branch

    class _GraphHolder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.graph = fx.Graph()

    holder = _GraphHolder()
    name, resolved = _resolve_subgraph(gm, holder, 2)
    assert name == "direct_2"
    assert resolved is holder


def test_shared_branch_module_discovered_once() -> None:
    root = nn.Module()
    root.branch = fx.symbolic_trace(nn.ReLU())
    graph = fx.Graph()
    pred = graph.placeholder("pred")
    x = graph.placeholder("x")
    first = graph.get_attr("branch")
    second = graph.get_attr("branch")
    graph.output(graph.call_function(torch.ops.higher_order.cond, (pred, first, second, (x,))))
    gm = fx.GraphModule(root, graph)

    regions = discover_regions(gm)
    assert len(regions) == 1
    region = regions[0]
    assert region.kind == "cond"
    assert region.names == ("branch",)
    assert region.modules == (root.branch,)
    assert describe_regions(gm) == ["cond(branch)"]


def test_transform_regions_skips_unresolved_and_non_graphmodule() -> None:
    gm = _placeholder_gm(nn.Module())
    gm.add_module("plain", nn.Linear(2, 2))
    gm.register_buffer("tensor_attr", torch.zeros(2))
    graph = gm.graph
    pred = next(n for n in graph.nodes if n.op == "placeholder")
    x = list(graph.nodes)[1]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        missing = graph.get_attr("missing_subgraph")
    tensor_attr = graph.get_attr("tensor_attr")
    plain = graph.get_attr("plain")
    graph.call_function(torch.ops.higher_order.cond, (pred, missing, tensor_attr, (x,)))
    graph.call_function(torch.ops.higher_order.cond, (pred, plain, missing, (x,)))
    before = tuple(graph.nodes)

    def _must_not_run(subgraph: fx.GraphModule):
        raise AssertionError("transform ran on an unresolvable region")

    assert discover_regions(gm) == []
    assert describe_regions(gm) == []
    assert transform_regions(gm, _must_not_run) == []
    assert tuple(gm.graph.nodes) == before


def test_transform_regions_recompiles_mutation_without_events() -> None:
    torch.manual_seed(4)
    model = _CondIdentity().eval()
    x = torch.randn(3, 4)
    pred = torch.tensor(True)
    gm = ingest_model(torch.export.export(model, (pred, x), strict=False))

    def _strip_detach(subgraph: fx.GraphModule):
        for node in list(subgraph.graph.nodes):
            if node.op == "call_function" and node.target is _DETACH:
                node.replace_all_uses_with(node.args[0])
                subgraph.graph.erase_node(node)
        return None

    # The transform returns no events and does not recompile; transform_regions
    # must still refresh the generated code after the structural change.
    assert transform_regions(gm, _strip_detach) == []
    for branch in (gm.true_graph_0, gm.false_graph_0):
        assert _DETACH_NAME not in _node_targets(branch)

    with torch.no_grad():
        expected = model(pred, x)
        actual = gm(pred, x)
    assert torch.allclose(expected, actual, atol=1e-5)


def test_transform_regions_noop_on_plain_graph_and_seen_guard() -> None:
    plain = fx.symbolic_trace(nn.Linear(4, 4).eval())
    before = tuple(plain.graph.nodes)

    def _must_not_run(subgraph: fx.GraphModule):
        raise AssertionError("transform ran on a plain graph")

    assert discover_regions(plain) == []
    assert transform_regions(plain, _must_not_run) == []
    assert tuple(plain.graph.nodes) == before

    # A graph already present in the traversal set is not transformed again.
    assert transform_regions(plain, _must_not_run, _seen={id(plain)}) == []
