"""Tests for higher-order control-flow region discovery and recursive simplification (MKT-104)."""

from __future__ import annotations

import operator
import warnings

import pytest
import torch
import torch.fx as fx
import torch.nn as nn
import sympy
from torch._higher_order_ops.scan import scan
from torch._higher_order_ops.while_loop import while_loop

import markat
from markat.config import QuantizationConfig, SimplificationConfig
from markat.frontend.ingest import ingest_model
from markat.frontend.metadata import propagate_region_metadata
from markat.ir import canonicalize_graph
from markat.ir.regions import (
    _concrete_shape as _region_concrete_shape,
    _dtype as _region_dtype,
    _leaf_list,
    _plan_scan_unroll,
    _region_kind,
    _resolve_subgraph,
    _walk_operands,
    describe_regions,
    discover_regions,
    transform_regions,
    unroll_scan_regions,
)
from markat.passes.identities import (
    _all_equal,
    _all_zero_signbit,
    _arithmetic_kind,
    _concrete_shape as _identity_concrete_shape,
    _dtype as _identity_dtype,
    eliminate_aten_scalar_identities,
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

    # A plain callable named like a higher-order op is not a region target.
    assert _region_kind(graph.call_function(scan, (placeholder,))) is None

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


def _canonical_gm(target, extra_args: tuple[object, ...], shape: tuple[object, ...]):
    """A one-op graph whose placeholder carries ``shape`` as ``markat_shape``."""
    graph = fx.Graph()
    x = graph.placeholder("x")
    x.meta["markat_shape"] = shape
    x.meta["markat_dtype"] = torch.float32
    graph.output(graph.call_function(target, (x, *extra_args)))
    return fx.GraphModule(nn.Module(), graph)


def test_canonicalize_requires_concrete_rank_for_layout_rewrites() -> None:
    symbolic_shape = (sympy.Symbol("s0", integer=True, positive=True), 3, 4, 5)
    cases = [
        (torch.ops.aten.transpose.int, (-1, -2), torch.transpose),
        (torch.ops.aten.permute.default, ([-2, -1, 0, 1],), torch.permute),
        (torch.ops.aten.flatten.using_ints, (), torch.flatten),
        (torch.ops.aten.split.Tensor, (2, -1), torch.split),
        (torch.ops.aten.chunk.default, (2, -1), torch.split),
    ]
    for target, extra_args, expected in cases:
        symbolic = _canonical_gm(target, extra_args, symbolic_shape)
        assert canonicalize_graph(symbolic) == []
        assert all(node.target is not expected for node in symbolic.graph.nodes)

        concrete = _canonical_gm(target, extra_args, (2, 3, 4, 5))
        assert canonicalize_graph(concrete)
        assert any(node.target is expected for node in concrete.graph.nodes)


class _CondTransposeRank4(nn.Module):
    def forward(self, pred: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        return torch.cond(
            pred,
            lambda t: t.detach().transpose(-1, -2) + 0.5,
            lambda t: t.detach().permute(0, 1, 3, 2) + 0.5,
            (x,),
        )


def test_cond_rank4_transpose_and_permute_use_exact_rank() -> None:
    torch.manual_seed(5)
    model = _CondTransposeRank4().eval()
    x = torch.arange(120, dtype=torch.float32).reshape(2, 3, 4, 5)
    pred = torch.tensor(True)
    ep = torch.export.export(model, (pred, x), strict=False)

    gm, report = _simplify_ep(ep, (pred, x))

    transposes = [
        node for node in gm.true_graph_0.graph.nodes if node.target is torch.transpose
    ]
    assert len(transposes) == 1
    assert transposes[0].args[1:] == (3, 2)

    permutes = [node for node in gm.false_graph_0.graph.nodes if node.target is torch.permute]
    assert len(permutes) == 1
    assert permutes[0].args[1] == (0, 1, 3, 2)

    assert _region_events(report, "cond")
    with torch.no_grad():
        for value in (True, False):
            expected = model(torch.tensor(value), x)
            actual = gm(torch.tensor(value), x)
            assert expected.shape == actual.shape == (2, 3, 5, 4)
            assert torch.allclose(expected, actual, atol=1e-5)


class _CondFlattenRank4(nn.Module):
    def forward(self, pred: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        return torch.cond(
            pred,
            lambda t: t.detach().flatten() + 0.5,
            lambda t: t.detach().reshape(-1) + 0.5,
            (x,),
        )


def test_cond_rank4_flatten_uses_exact_rank() -> None:
    torch.manual_seed(6)
    model = _CondFlattenRank4().eval()
    x = torch.arange(120, dtype=torch.float32).reshape(2, 3, 4, 5)
    pred = torch.tensor(True)
    ep = torch.export.export(model, (pred, x), strict=False)

    gm, report = _simplify_ep(ep, (pred, x))

    flattens = [node for node in gm.true_graph_0.graph.nodes if node.target is torch.flatten]
    assert len(flattens) == 1
    assert flattens[0].args[1:] == (0, 3)

    assert _region_events(report, "cond")
    with torch.no_grad():
        for value in (True, False):
            expected = model(torch.tensor(value), x)
            actual = gm(torch.tensor(value), x)
            assert expected.shape == actual.shape == (120,)
            assert torch.allclose(expected, actual, atol=1e-5)


def test_region_metadata_prefers_exact_export_metadata() -> None:
    model = _CondTransposeRank4().eval()
    x = torch.arange(120, dtype=torch.float32).reshape(2, 3, 4, 5)
    ep = torch.export.export(model, (torch.tensor(True), x), strict=False)

    branch = ep.module().true_graph_0
    propagate_region_metadata(branch)
    placeholder = next(node for node in branch.graph.nodes if node.op == "placeholder")
    assert placeholder.meta["markat_shape"] == (2, 3, 4, 5)
    assert placeholder.meta["markat_dtype"] == torch.float32

    # ``val`` is used when ``tensor_meta`` is absent.
    graph = fx.Graph()
    val_node = graph.placeholder("x")
    val_node.meta["val"] = torch.zeros(2, 3, 4, 5)
    graph.output(val_node)
    val_gm = fx.GraphModule(nn.Module(), graph)
    propagate_region_metadata(val_gm)
    val_placeholder = next(node for node in val_gm.graph.nodes if node.op == "placeholder")
    assert val_placeholder.meta["markat_shape"] == (2, 3, 4, 5)

    # Nodes without exact metadata still receive a symbolic fallback shape.
    plain_graph = fx.Graph()
    plain_node = plain_graph.placeholder("x")
    plain_graph.output(plain_node)
    plain_gm = fx.GraphModule(nn.Module(), plain_graph)
    propagate_region_metadata(plain_gm)
    plain_placeholder = next(node for node in plain_gm.graph.nodes if node.op == "placeholder")
    assert len(plain_placeholder.meta["markat_shape"]) == 2

    # A call_module node with exact metadata keeps it too.
    module_graph = fx.Graph()
    module_x = module_graph.placeholder("x")
    module_call = module_graph.call_module("lin", (module_x,))
    module_graph.output(module_call)
    module_root = nn.Module()
    module_root.add_module("lin", nn.Linear(4, 4))
    module_gm = fx.GraphModule(module_root, module_graph)
    module_call.meta["tensor_meta"] = torch.zeros(2, 4)
    propagate_region_metadata(module_gm)
    assert module_call.meta["markat_shape"] == (2, 4)


def test_while_loop_regions_discovered_and_transformed() -> None:
    def cond_fn(carry: torch.Tensor, i: torch.Tensor) -> torch.Tensor:
        return i.detach() < 5

    def body_fn(carry: torch.Tensor, i: torch.Tensor):
        return carry.detach() + 1.0, i + 1

    class _WhileLoopModel(nn.Module):
        def forward(self, carry: torch.Tensor, i: torch.Tensor):
            return while_loop(cond_fn, body_fn, (carry, i))

    carry = torch.zeros(3)
    i = torch.tensor(0)
    ep = torch.export.export(_WhileLoopModel().eval(), (carry, i), strict=False)
    gm = ingest_model(ep)

    assert describe_regions(gm) == [
        "while_loop(while_loop_cond_graph_0, while_loop_body_graph_0)"
    ]

    visited: list[fx.GraphModule] = []

    def _record(subgraph: fx.GraphModule):
        visited.append(subgraph)
        return None

    assert transform_regions(gm, _record) == []
    assert visited == [gm.while_loop_cond_graph_0, gm.while_loop_body_graph_0]

    simplified, report = _simplify_ep(ep, (carry, i))
    for name in ("while_loop_cond_graph_0", "while_loop_body_graph_0"):
        assert _DETACH_NAME not in _node_targets(getattr(simplified, name))
    assert len(_region_events(report, "while_loop")) == 2

    with torch.no_grad():
        expected = _WhileLoopModel().eval()(carry, i)
        actual = simplified(carry, i)
    for expected_tensor, actual_tensor in zip(expected, actual):
        assert torch.allclose(expected_tensor, actual_tensor, atol=1e-5)


def test_transform_regions_recompiles_args_change_without_node_change() -> None:
    torch.manual_seed(7)

    class _AddTwo(nn.Module):
        def forward(self, pred: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
            return torch.cond(
                pred,
                lambda t: t.detach() + 2.0,
                lambda t: t.detach() + 3.0,
                (x,),
            )

    model = _AddTwo().eval()
    x = torch.randn(3)
    pred = torch.tensor(True)
    gm = ingest_model(torch.export.export(model, (pred, x), strict=False))

    def _change_constants(subgraph: fx.GraphModule):
        # Same node objects, same node set; only the constant operand changes.
        for node in subgraph.graph.nodes:
            if node.op == "call_function" and node.target is torch.ops.aten.add.Tensor:
                node.args = (node.args[0], 7.0)
        return None

    assert transform_regions(gm, _change_constants) == []

    with torch.no_grad():
        assert torch.allclose(gm(pred, x), x + 7.0, atol=1e-5)
        assert torch.allclose(gm(torch.tensor(False), x), x + 7.0, atol=1e-5)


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


# ---------------------------------------------------------------------------
# ATen scalar/tensor identity elimination
# ---------------------------------------------------------------------------


def _scalar_identity_gm(
    target,
    scalar,
    *,
    const_first: bool = False,
    x_shape: tuple[object, ...] = (2, 3),
    x_dtype: torch.dtype = torch.float32,
    out_shape: tuple[object, ...] | None = None,
    out_dtype: torch.dtype | None = None,
    kwargs: dict[str, object] | None = None,
):
    graph = fx.Graph()
    x = graph.placeholder("x")
    x.meta["markat_shape"] = x_shape
    x.meta["markat_dtype"] = x_dtype
    args = (scalar, x) if const_first else (x, scalar)
    node = graph.call_function(target, args, kwargs or {})
    node.meta["markat_shape"] = x_shape if out_shape is None else out_shape
    node.meta["markat_dtype"] = x_dtype if out_dtype is None else out_dtype
    graph.output(node)
    return fx.GraphModule(nn.Module(), graph)


def _tensor_identity_gm(
    target,
    constant: object,
    *,
    const_first: bool = False,
    x_shape: tuple[object, ...] = (2, 3),
    x_dtype: torch.dtype = torch.float32,
    out_shape: tuple[object, ...] | None = None,
    out_dtype: torch.dtype | None = None,
    const_attr: str = "c",
):
    root = nn.Module()
    if isinstance(constant, torch.Tensor):
        root.register_buffer(const_attr, constant)
    else:
        setattr(root, const_attr, constant)
    graph = fx.Graph()
    x = graph.placeholder("x")
    x.meta["markat_shape"] = x_shape
    x.meta["markat_dtype"] = x_dtype
    c = graph.get_attr(const_attr)
    args = (c, x) if const_first else (x, c)
    node = graph.call_function(target, args)
    node.meta["markat_shape"] = x_shape if out_shape is None else out_shape
    node.meta["markat_dtype"] = x_dtype if out_dtype is None else out_dtype
    graph.output(node)
    return fx.GraphModule(root, graph)


@pytest.mark.parametrize(
    "target,scalar,const_first",
    [
        # Add zeros use the -0.0 spelling: it is the only zero addend whose
        # elision is exact for a float input (MKT-1306). The +0.0 spelling
        # is pinned as refused by test_scalar_identity_signed_zero.
        (torch.ops.aten.add.Tensor, -0.0, False),
        (torch.ops.aten.add.Tensor, -0.0, True),
        (torch.ops.aten.add.Scalar, -0.0, False),
        (torch.ops.aten.sub.Tensor, 0, False),
        (torch.ops.aten.sub.Scalar, 0, False),
        (torch.ops.aten.mul.Tensor, 1, False),
        (torch.ops.aten.mul.Tensor, 1, True),
        (torch.ops.aten.mul.Scalar, 1, False),
        (torch.ops.aten.div.Tensor, 1, False),
        (torch.ops.aten.div.Scalar, 1, False),
        (operator.add, -0.0, False),
        (operator.sub, 0, False),
        (operator.mul, 1, False),
        (operator.truediv, 1, False),
        (torch.add, -0.0, True),
        (torch.sub, 0, False),
        (torch.mul, 1, False),
        (torch.div, 1, False),
        (torch.true_divide, 1, False),
    ],
)
def test_scalar_identity_targets_are_elided(target, scalar, const_first) -> None:
    gm = _scalar_identity_gm(target, scalar, const_first=const_first)

    events = eliminate_aten_scalar_identities(gm)

    assert len(events) == 1
    assert events[0].phase == "identity_folding"
    assert events[0].rule_name in {"add_identity_elision", "sub_identity_elision", "mul_identity_elision", "div_identity_elision"}
    assert all(node.target is not target for node in gm.graph.nodes)
    # The identity fed the graph output and its surviving input is a
    # placeholder, so an alias-breaking clone replaces it.
    assert any(node.target is torch.clone for node in gm.graph.nodes)
    gm.graph.lint()


@pytest.mark.parametrize(
    "gm",
    [
        _scalar_identity_gm(torch.ops.aten.add.Tensor, 1),
        _scalar_identity_gm(torch.ops.aten.mul.Tensor, 2),
        _scalar_identity_gm(torch.ops.aten.sub.Tensor, 0, const_first=True),
        _scalar_identity_gm(torch.ops.aten.div.Tensor, 1, const_first=True),
        _scalar_identity_gm(torch.ops.aten.add.Tensor, 0, kwargs={"alpha": 2}),
        _scalar_identity_gm(torch.ops.aten.div.Tensor, 1, kwargs={"rounding_mode": "floor"}),
        _scalar_identity_gm(torch.ops.aten.mul.Tensor, 1.0, x_dtype=torch.int64, out_dtype=torch.float32),
        _scalar_identity_gm(torch.ops.aten.div.Tensor, 1, x_dtype=torch.int64, out_dtype=torch.float32),
        _scalar_identity_gm(torch.ops.aten.div.Tensor, 1, x_dtype=torch.int64, out_dtype=torch.int64),
        _scalar_identity_gm(torch.ops.aten.div.Tensor, 1, x_dtype=None),
        _scalar_identity_gm(torch.ops.aten.add.Tensor, True),
        _scalar_identity_gm(torch.ops.aten.add.Tensor, 1 + 0j),
    ],
)
def test_scalar_identity_non_identities_are_kept(gm) -> None:
    before = tuple(gm.graph.nodes)

    assert eliminate_aten_scalar_identities(gm) == []
    assert tuple(gm.graph.nodes) == before


def _metadata_free_scalar_gm(target, scalar):
    graph = fx.Graph()
    x = graph.placeholder("x")
    node = graph.call_function(target, (x, scalar))
    graph.output(node)
    return fx.GraphModule(nn.Module(), graph)


@pytest.mark.parametrize(
    "target,scalar,dtype,out_dtype,expected_events",
    [
        (torch.ops.aten.add.Tensor, 0, torch.int64, torch.int64, 1),
        (torch.ops.aten.mul.Tensor, 1, torch.int64, torch.int64, 1),
        # An int 0 addend on a float tensor acts as +0.0 and would flip a
        # -0.0 input, so it is kept (MKT-1306); ``* 1`` stays exact.
        (torch.ops.aten.add.Tensor, 0, torch.float32, torch.float32, 0),
        (torch.ops.aten.mul.Tensor, 1, torch.float32, torch.float32, 1),
        # bool + 0 and bool * 1 promote to int64 in PyTorch; correct metadata
        # therefore keeps the node.
        (torch.ops.aten.add.Tensor, 0, torch.bool, torch.int64, 0),
        (torch.ops.aten.mul.Tensor, 1, torch.bool, torch.int64, 0),
    ],
)
def test_scalar_identity_requires_input_dtype_metadata(
    target, scalar, dtype, out_dtype, expected_events
) -> None:
    without_metadata = _metadata_free_scalar_gm(target, scalar)
    before = tuple(without_metadata.graph.nodes)
    assert eliminate_aten_scalar_identities(without_metadata) == []
    assert tuple(without_metadata.graph.nodes) == before

    # With metadata the pass elides only when the input and output dtypes agree.
    with_metadata = _scalar_identity_gm(
        target, scalar, x_dtype=dtype, out_dtype=out_dtype
    )
    assert len(eliminate_aten_scalar_identities(with_metadata)) == expected_events


def test_scalar_identity_prefers_exact_metadata_over_markat_dtype() -> None:
    # MKT-1302 round 2: a manufactured ``markat_dtype`` must not override
    # exact export metadata. The placeholder's exact dtype is int32 while
    # its markat_dtype claims float32; ``x + 0.0`` promotes, so the node
    # must be kept.
    graph = fx.Graph()
    x = graph.placeholder("x")
    x.meta["markat_shape"] = (2, 3)
    x.meta["markat_dtype"] = torch.float32
    x.meta["val"] = torch.zeros(2, 3, dtype=torch.int32)
    node = graph.call_function(operator.add, (x, 0.0))
    node.meta["markat_shape"] = (2, 3)
    node.meta["markat_dtype"] = torch.float32
    node.meta["val"] = torch.zeros(2, 3, dtype=torch.float32)
    graph.output(node)
    gm = fx.GraphModule(nn.Module(), graph)
    before = tuple(gm.graph.nodes)

    assert eliminate_aten_scalar_identities(gm) == []
    assert tuple(gm.graph.nodes) == before


def test_tensor_identity_elision_and_commutativity() -> None:
    zero = torch.zeros(2, 3)
    # Only an all-(-0.0) tensor is an exact addend; all-(+0.0) is refused
    # (MKT-1306, pinned by test_tensor_identity_signed_zero_constants).
    neg_zero = torch.full((2, 3), -0.0)
    one = torch.ones(2, 3)
    cases = [
        (torch.ops.aten.add.Tensor, neg_zero, False),
        (torch.ops.aten.add.Tensor, neg_zero, True),
        (torch.ops.aten.sub.Tensor, zero, False),
        (torch.ops.aten.mul.Tensor, one, False),
        (torch.ops.aten.mul.Tensor, one, True),
        (torch.ops.aten.div.Tensor, one, False),
        (torch.add, neg_zero, False),
        (operator.mul, one, True),
    ]
    for target, constant, const_first in cases:
        gm = _tensor_identity_gm(target, constant, const_first=const_first)
        events = eliminate_aten_scalar_identities(gm)
        assert len(events) == 1, (target, const_first)
        assert "tensor operand" in events[0].description
        gm.graph.lint()


@pytest.mark.parametrize(
    "gm",
    [
        # 0 - x and 1 / x are not identities.
        _tensor_identity_gm(torch.ops.aten.sub.Tensor, torch.zeros(2, 3), const_first=True),
        _tensor_identity_gm(torch.ops.aten.div.Tensor, torch.ones(2, 3), const_first=True),
        # Broadcasting a ``(3, 4)`` constant against a ``(1, 4)`` input expands
        # the output and cannot be replaced by the input.
        _tensor_identity_gm(
            torch.ops.aten.add.Tensor,
            torch.zeros(3, 4),
            x_shape=(1, 4),
            out_shape=(3, 4),
        ),
        # A dtype-promoting constant is not an identity.
        _tensor_identity_gm(
            torch.ops.aten.add.Tensor,
            torch.zeros(2, 3, dtype=torch.float64),
            out_dtype=torch.float64,
        ),
        # A matching constant whose declared output dtype differs is refused.
        _tensor_identity_gm(
            torch.ops.aten.add.Tensor,
            torch.zeros(2, 3),
            out_dtype=torch.float64,
        ),
        # Integer true division is not an identity even with integer ones.
        _tensor_identity_gm(
            torch.ops.aten.div.Tensor,
            torch.ones(2, 3, dtype=torch.int64),
            x_dtype=torch.int64,
            out_dtype=torch.int64,
        ),
        # All bits set but not zero.
        _tensor_identity_gm(torch.ops.aten.add.Tensor, torch.ones(2, 3)),
        # No output shape to compare.
        _tensor_identity_gm(
            torch.ops.aten.add.Tensor,
            torch.zeros(2, 3),
            out_shape=(),
        ),
        # A plain attribute is not a tensor constant.
        _tensor_identity_gm(torch.ops.aten.add.Tensor, 3),
    ],
)
def test_tensor_identity_non_identities_are_kept(gm) -> None:
    before = tuple(gm.graph.nodes)

    assert eliminate_aten_scalar_identities(gm) == []
    assert tuple(gm.graph.nodes) == before


def test_tensor_identity_requires_concrete_shapes_and_dtype() -> None:
    symbolic = _tensor_identity_gm(
        torch.ops.aten.add.Tensor,
        torch.zeros(2, 3),
        x_shape=(sympy.Symbol("s0", integer=True, positive=True), 3),
        out_shape=(sympy.Symbol("s0", integer=True, positive=True), 3),
    )
    no_shape = _tensor_identity_gm(torch.ops.aten.add.Tensor, torch.zeros(2, 3))
    for node in no_shape.graph.nodes:
        if node.op == "placeholder":
            node.meta.pop("markat_shape", None)
    no_input_dtype = _tensor_identity_gm(torch.ops.aten.add.Tensor, torch.zeros(2, 3))
    for node in no_input_dtype.graph.nodes:
        if node.op == "placeholder":
            node.meta.pop("markat_dtype", None)
    empty = _tensor_identity_gm(
        torch.ops.aten.add.Tensor,
        torch.zeros(0),
        x_shape=(0,),
        out_shape=(0,),
    )

    for gm in (symbolic, no_shape, no_input_dtype, empty):
        assert eliminate_aten_scalar_identities(gm) == []


def test_identity_elimination_reports_plain_rewire_when_no_alias() -> None:
    graph = fx.Graph()
    x = graph.placeholder("x")
    x.meta["markat_shape"] = (2, 3)
    x.meta["markat_dtype"] = torch.float32
    # -0.0 spelling: the exact addend whose elision this test exercises.
    add = graph.call_function(torch.ops.aten.add.Tensor, (x, -0.0))
    add.meta["markat_shape"] = (2, 3)
    add.meta["markat_dtype"] = torch.float32
    relu = graph.call_function(torch.relu, (add,))
    graph.output(relu)
    gm = fx.GraphModule(nn.Module(), graph)

    events = eliminate_aten_scalar_identities(gm)

    assert len(events) == 1
    assert "uses rewired to x" in events[0].description
    assert all(node.target is not torch.clone for node in gm.graph.nodes)
    assert relu.args[0] is x


def test_identity_helpers_defensive_paths() -> None:
    class _RaisesOnCompare:
        def numel(self) -> int:
            return 1

        def __eq__(self, other: object) -> bool:
            raise RuntimeError("comparison failed")

    assert _arithmetic_kind([]) is None
    assert _identity_concrete_shape(3) is None
    assert _identity_dtype(3) is None
    assert _all_equal(_RaisesOnCompare(), 0) is False

    # _all_zero_signbit (MKT-1306): an empty tensor is not uniformly
    # signed-zero in either direction, a mixed-sign tensor matches
    # neither spelling, and a value whose signbit computation fails is
    # refused rather than assumed safe.
    assert _all_zero_signbit(torch.empty(0), negative=True) is False
    assert _all_zero_signbit(torch.empty(0), negative=False) is False
    assert _all_zero_signbit(torch.tensor([0.0, -0.0]), negative=True) is False
    assert _all_zero_signbit(torch.tensor([0.0, -0.0]), negative=False) is False
    assert _all_zero_signbit(torch.full((2,), -0.0), negative=True) is True
    assert _all_zero_signbit(torch.zeros(2), negative=False) is True

    class _RaisesOnSignbit:
        def numel(self) -> int:
            return 1

    assert _all_zero_signbit(_RaisesOnSignbit(), negative=True) is False
    assert _all_zero_signbit(_RaisesOnSignbit(), negative=False) is False

    graph = fx.Graph()
    tensor_meta_only = graph.placeholder("tensor_meta_only")
    tensor_meta_only.meta["tensor_meta"] = torch.zeros(2, dtype=torch.float64)
    val_only = graph.placeholder("val_only")
    val_only.meta["val"] = torch.zeros(3, dtype=torch.float16)
    opaque_meta = graph.placeholder("opaque_meta")
    opaque_meta.meta["tensor_meta"] = object()
    opaque_meta.meta["val"] = torch.zeros(4)
    graph.output(val_only)

    assert _identity_concrete_shape(tensor_meta_only) == (2,)
    assert _identity_dtype(tensor_meta_only) is torch.float64
    assert _identity_concrete_shape(val_only) == (3,)
    assert _identity_dtype(val_only) is torch.float16
    assert _identity_concrete_shape(opaque_meta) == (4,)
    assert _identity_dtype(opaque_meta) is torch.float32
    assert _identity_concrete_shape(opaque_meta) is not None

    missing = fx.Graph()
    missing_node = missing.placeholder("x")
    constant = missing.get_attr("c")
    add = missing.call_function(torch.ops.aten.add.Tensor, (missing_node, constant))
    missing.output(add)
    missing_root = nn.Module()
    missing_root.register_buffer("c", torch.zeros(2))
    missing_gm = fx.GraphModule(missing_root, missing)
    delattr(missing_gm, "c")
    assert eliminate_aten_scalar_identities(missing_gm) == []


class _CondScalarIdentity(nn.Module):
    """``cond`` whose branches are exact scalar identities."""

    def forward(self, pred: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        # ``t + -0.0`` is the exact (elidable) add spelling; ``t + 0`` would
        # flip a -0.0 input and must be kept (MKT-1306).
        return torch.cond(pred, lambda t: t + -0.0, lambda t: t * 1, (x,))


def test_cond_scalar_identity_branches_removed_with_parity() -> None:
    torch.manual_seed(11)
    model = _CondScalarIdentity().eval()
    x = torch.randn(3, 4)
    pred = torch.tensor(True)
    ep = torch.export.export(model, (pred, x), strict=False)

    assert _DETACH_NAME not in _node_targets(ep.module().true_graph_0)
    gm, report = _simplify_ep(ep, (pred, x))

    identity_targets = {str(torch.ops.aten.add.Tensor), str(torch.ops.aten.mul.Tensor)}
    for branch in (gm.true_graph_0, gm.false_graph_0):
        compute = [
            node
            for node in branch.graph.nodes
            if node.op not in ("placeholder", "output")
        ]
        assert all(str(node.target) not in identity_targets for node in compute)
        assert len(compute) == 1

    identity_events = [
        event for event in _region_events(report, "cond")
        if event.phase == "identity_folding"
    ]
    assert len(identity_events) == 2
    assert {event.rule_name for event in identity_events} == {
        "add_identity_elision",
        "mul_identity_elision",
    }

    with torch.no_grad():
        for value in (True, False):
            expected = model(torch.tensor(value), x)
            actual = gm(torch.tensor(value), x)
            assert torch.allclose(expected, actual, atol=1e-5)


class _CondScalarNonIdentity(nn.Module):
    """``cond`` branches that are deliberately not identities."""

    def forward(self, pred: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        return torch.cond(pred, lambda t: t + 1, lambda t: t * 2, (x,))


def test_cond_scalar_non_identity_branches_kept() -> None:
    torch.manual_seed(12)
    model = _CondScalarNonIdentity().eval()
    x = torch.randn(3, 4)
    pred = torch.tensor(True)
    ep = torch.export.export(model, (pred, x), strict=False)

    gm, report = _simplify_ep(ep, (pred, x))

    assert any(
        node.target is torch.ops.aten.add.Tensor for node in gm.true_graph_0.graph.nodes
    )
    assert any(
        node.target is torch.ops.aten.mul.Tensor for node in gm.false_graph_0.graph.nodes
    )
    assert not any(
        event.phase == "identity_folding" for event in _region_events(report, "cond")
    )

    with torch.no_grad():
        for value in (True, False):
            expected = model(torch.tensor(value), x)
            actual = gm(torch.tensor(value), x)
            assert torch.allclose(expected, actual, atol=1e-5)


# ---------------------------------------------------------------------------
# Signed-zero identity elision (MKT-1306)
# ---------------------------------------------------------------------------
#
# IEEE-754: (-0.0) + (+0.0) == +0.0, so eliding ``x + 0.0`` flips the sign
# of a negative-zero input even though the values compare equal. Only
# ``x + (-0.0)`` is exact for every x; dually ``x - (+0.0)`` is exact and
# ``x - (-0.0)`` flips. An int ``0`` operand on a float tensor materializes
# as ``+0.0``, so it follows the ``+0.0`` spelling. ``x * 1`` and ``x / 1``
# preserve the sign of zero. These tests assert both the structural
# outcome (elided vs kept) and executed ``torch.signbit`` parity.

_SIGNED_ZERO_INPUT = (-0.0, 0.0, 1.0, -1.0)


@pytest.mark.parametrize(
    "target,scalar,const_first,elided",
    [
        (operator.add, 0.0, False, False),
        (operator.add, -0.0, False, True),
        (operator.add, 0.0, True, False),
        (operator.add, -0.0, True, True),
        (operator.add, 0, False, False),
        (operator.add, 0, True, False),
        (operator.sub, 0.0, False, True),
        (operator.sub, -0.0, False, False),
        (operator.sub, 0, False, True),
        (operator.mul, 1.0, False, True),
        (operator.mul, 1, False, True),
        (operator.mul, 1.0, True, True),
        (operator.truediv, 1.0, False, True),
        (operator.truediv, 1, False, True),
    ],
)
def test_scalar_identity_signed_zero(target, scalar, const_first, elided) -> None:
    gm = _scalar_identity_gm(target, scalar, const_first=const_first)
    x = torch.tensor(_SIGNED_ZERO_INPUT, dtype=torch.float32)

    events = eliminate_aten_scalar_identities(gm)

    assert len(events) == (1 if elided else 0), (target, scalar, const_first)
    expected = target(scalar, x) if const_first else target(x, scalar)
    actual = gm(x)
    assert torch.equal(actual, expected)
    assert torch.signbit(actual).tolist() == torch.signbit(expected).tolist()


@pytest.mark.parametrize(
    "target,scalar",
    [
        (operator.add, -0.0),
        (operator.add, 0.0),
        (operator.sub, 0.0),
        (operator.mul, 1.0),
        (operator.truediv, 1.0),
    ],
)
def test_scalar_identity_complex_operands_are_kept(target, scalar) -> None:
    # torch complex add/sub/mul/div do not preserve component zero signs
    # for any of these constants, so no identity elision is provable.
    gm = _scalar_identity_gm(
        target, scalar, x_dtype=torch.complex64, out_dtype=torch.complex64
    )

    assert eliminate_aten_scalar_identities(gm) == []
    assert any(node.target is target for node in gm.graph.nodes)


@pytest.mark.parametrize(
    "target,constant",
    [
        (torch.ops.aten.add.Tensor, torch.zeros(2, 3, dtype=torch.complex64)),
        (torch.ops.aten.sub.Tensor, torch.zeros(2, 3, dtype=torch.complex64)),
        (torch.ops.aten.mul.Tensor, torch.ones(2, 3, dtype=torch.complex64)),
        (torch.ops.aten.div.Tensor, torch.ones(2, 3, dtype=torch.complex64)),
    ],
)
def test_tensor_identity_complex_constants_are_kept(target, constant) -> None:
    # Tensor-constant spellings on complex inputs: same refusal as the
    # literal forms above (MKT-1306) -- no complex identity is sign-exact.
    gm = _tensor_identity_gm(
        target, constant, x_dtype=torch.complex64, out_dtype=torch.complex64
    )

    assert eliminate_aten_scalar_identities(gm) == []
    assert any(node.target is target for node in gm.graph.nodes)


def test_scalar_identity_integer_zero_on_integer_input_elides() -> None:
    # Integer tensors have no negative zero: int 0 spellings stay exact.
    for target, scalar in ((operator.add, 0), (operator.sub, 0)):
        gm = _scalar_identity_gm(
            target, scalar, x_dtype=torch.int64, out_dtype=torch.int64
        )
        assert len(eliminate_aten_scalar_identities(gm)) == 1


def test_tensor_identity_signed_zero_constants() -> None:
    neg_zero = torch.full((2, 3), -0.0)
    pos_zero = torch.zeros(2, 3)
    mixed_zero = torch.tensor([[0.0, -0.0, 0.0], [-0.0, 0.0, -0.0]])
    ones = torch.ones(2, 3)
    cases = [
        (torch.ops.aten.add.Tensor, neg_zero, False, True),
        (torch.ops.aten.add.Tensor, neg_zero, True, True),
        (torch.ops.aten.add.Tensor, pos_zero, False, False),
        (torch.ops.aten.add.Tensor, mixed_zero, False, False),
        (torch.ops.aten.sub.Tensor, pos_zero, False, True),
        (torch.ops.aten.sub.Tensor, neg_zero, False, False),
        (torch.ops.aten.sub.Tensor, mixed_zero, False, False),
        (torch.ops.aten.mul.Tensor, ones, False, True),
        (torch.ops.aten.div.Tensor, ones, False, True),
    ]
    x = torch.tensor([[-0.0, 0.0, 1.0], [-1.0, -0.0, 2.0]], dtype=torch.float32)
    for target, constant, const_first, elided in cases:
        gm = _tensor_identity_gm(target, constant, const_first=const_first)

        events = eliminate_aten_scalar_identities(gm)

        assert len(events) == (1 if elided else 0), (target, const_first, elided)
        expected = target(constant, x) if const_first else target(x, constant)
        actual = gm(x)
        assert torch.equal(actual, expected)
        assert torch.signbit(actual).tolist() == torch.signbit(expected).tolist()


@pytest.mark.parametrize(
    "model_factory,op_fragments,elided",
    [
        (lambda: _SignedZeroAddPos(), ("aten.add.Tensor", "<built-in function add>"), False),
        (lambda: _SignedZeroAddNeg(), ("aten.add.Tensor", "<built-in function add>"), True),
        (lambda: _SignedZeroSubPos(), ("aten.sub.Tensor", "<built-in function sub>"), True),
        (lambda: _SignedZeroSubNeg(), ("aten.sub.Tensor", "<built-in function sub>"), False),
        (lambda: _SignedZeroMulOne(), ("aten.mul.Tensor", "<built-in function mul>"), True),
        (lambda: _SignedZeroDivOne(), ("aten.div.Tensor", "<built-in function truediv>"), True),
    ],
)
def test_simplify_preserves_signed_zero_end_to_end(
    model_factory, op_fragments, elided
) -> None:
    model = model_factory().eval()
    x = torch.tensor(_SIGNED_ZERO_INPUT, dtype=torch.float32)

    gm, _report = markat.simplify(
        model,
        example_inputs=(x,),
        config=SimplificationConfig(quantization=QuantizationConfig(enabled=False)),
    )

    expected = model(x)
    actual = gm(x)
    assert torch.equal(actual, expected)
    assert torch.signbit(actual).tolist() == torch.signbit(expected).tolist()
    targets = [str(node.target) for node in gm.graph.nodes]
    present = any(
        fragment in target for target in targets for fragment in op_fragments
    )
    assert present is not elided


class _SignedZeroAddPos(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + 0.0


class _SignedZeroAddNeg(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + -0.0


class _SignedZeroSubPos(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x - 0.0


class _SignedZeroSubNeg(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x - -0.0


class _SignedZeroMulOne(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * 1.0


class _SignedZeroDivOne(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x / 1.0


# ---------------------------------------------------------------------------
# Bounded static scan unrolling
# ---------------------------------------------------------------------------


class _ScanCombine(nn.Module):
    def forward(self, carry: torch.Tensor, x: torch.Tensor):
        updated = carry + x
        return updated, updated.clone()


def _traced_combine(*, with_meta: bool = True) -> fx.GraphModule:
    combine = fx.symbolic_trace(_ScanCombine())
    if with_meta:
        for node in combine.graph.nodes:
            if node.op == "placeholder":
                node.meta["markat_shape"] = (3,)
                node.meta["markat_dtype"] = torch.float32
        outputs = combine.graph.output_node().args[0]
        for node in outputs:
            node.meta["markat_shape"] = (3,)
            node.meta["markat_dtype"] = torch.float32
    return combine


def _scan_gm(
    *,
    combine: fx.GraphModule | nn.Module | None = None,
    xs_shape: tuple[object, ...] | None = (5, 3),
    init_shape: tuple[object, ...] | None = (3,),
    include_users: bool = True,
    extra_user: bool = False,
    dead_scan: bool = False,
    additional: tuple[object, ...] = (),
):
    graph = fx.Graph()
    init = graph.placeholder("init")
    if init_shape is not None:
        init.meta["markat_shape"] = init_shape
        init.meta["markat_dtype"] = torch.float32
    xs = graph.placeholder("xs")
    if xs_shape is not None:
        xs.meta["markat_shape"] = xs_shape
        xs.meta["markat_dtype"] = torch.float32
    combine_attr = graph.get_attr("combine")
    scan_node = graph.call_function(
        torch.ops.higher_order.scan,
        (combine_attr, [init], [xs], additional),
    )
    outputs: list[fx.Node] = []
    if include_users:
        outputs = [
            graph.call_function(operator.getitem, (scan_node, 0)),
            graph.call_function(operator.getitem, (scan_node, 1)),
        ]
    if extra_user:
        outputs.append(graph.call_function(torch.relu, (scan_node,)))
    if dead_scan:
        graph.output(init)
    else:
        graph.output(tuple(outputs) if outputs else scan_node)
    root = nn.Module()
    root.add_module("combine", _traced_combine() if combine is None else combine)
    return fx.GraphModule(root, graph), scan_node


def test_unroll_scan_regions_success_parity_and_idempotence() -> None:
    gm, scan_node = _scan_gm()
    assert _region_kind(scan_node) == "scan"

    events = unroll_scan_regions(gm)

    assert len(events) == 1
    assert events[0].phase == "scan_unrolling"
    assert events[0].rule_name == "fixed_trip_scan_unroll"
    assert "5 step(s)" in events[0].description
    assert all(str(node.target) != str(torch.ops.higher_order.scan) for node in gm.graph.nodes)
    assert sum(node.target is torch.select for node in gm.graph.nodes) == 5
    assert sum(node.target is torch.stack for node in gm.graph.nodes) == 1
    gm.graph.lint()

    torch.manual_seed(13)
    xs = torch.randn(5, 3)
    init = torch.zeros(3)
    expected_carry = init
    expected_outputs = []
    for step in range(5):
        expected_carry = expected_carry + xs[step]
        expected_outputs.append(expected_carry.clone())
    expected_stack = torch.stack(expected_outputs)

    with torch.no_grad():
        actual_carry, actual_stack = gm(init, xs)
    assert torch.allclose(expected_carry, actual_carry, atol=1e-5)
    assert torch.allclose(expected_stack, actual_stack, atol=1e-5)

    # A second pass is a no-op.
    assert unroll_scan_regions(gm) == []


def test_unroll_scan_refuses_unknown_or_invalid_arguments() -> None:
    # Wrong arity.
    gm, scan_node = _scan_gm()
    scan_node.args = scan_node.args[:3]
    assert _plan_scan_unroll(gm, scan_node, 20) is None

    # A reverse flag or an unknown keyword.
    gm, scan_node = _scan_gm()
    scan_node.kwargs = {"reverse": True}
    assert _plan_scan_unroll(gm, scan_node, 20) is None
    scan_node.kwargs = {"dim": 0}
    assert _plan_scan_unroll(gm, scan_node, 20) is None
    scan_node.kwargs = {"reverse": False}
    assert _plan_scan_unroll(gm, scan_node, 20) is not None

    # The combine operand is not a resolvable graph attribute.
    gm, scan_node = _scan_gm()
    scan_node.args = (3, *scan_node.args[1:])
    assert _plan_scan_unroll(gm, scan_node, 20) is None

    gm, scan_node = _scan_gm(combine=nn.Linear(3, 3))
    assert _plan_scan_unroll(gm, scan_node, 20) is None

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        graph = fx.Graph()
        init = graph.placeholder("init")
        init.meta["markat_shape"] = (3,)
        xs = graph.placeholder("xs")
        xs.meta["markat_shape"] = (5, 3)
        missing = graph.get_attr("missing")
        scan_node = graph.call_function(
            torch.ops.higher_order.scan, (missing, [init], [xs], ())
        )
        first = graph.call_function(operator.getitem, (scan_node, 0))
        second = graph.call_function(operator.getitem, (scan_node, 1))
        graph.output((first, second))
        root = nn.Module()
        root.missing = torch.zeros(1)
        gm_missing = fx.GraphModule(root, graph)
    delattr(gm_missing, "missing")
    assert _plan_scan_unroll(gm_missing, scan_node, 20) is None


def test_unroll_scan_refuses_bad_combine_signature() -> None:
    # One placeholder and one output.
    gm, scan_node = _scan_gm(combine=fx.symbolic_trace(nn.ReLU()))
    assert _plan_scan_unroll(gm, scan_node, 20) is None

    class _SingleOutput(nn.Module):
        def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            return a + b

    # Two placeholders but a single output.
    gm, scan_node = _scan_gm(combine=fx.symbolic_trace(_SingleOutput()))
    assert _plan_scan_unroll(gm, scan_node, 20) is None

    # Two outputs that are not FX nodes.
    graph = fx.Graph()
    arg0 = graph.placeholder("arg0")
    arg1 = graph.placeholder("arg1")
    graph.output(([arg0, arg1], 3))
    gm, scan_node = _scan_gm(combine=fx.GraphModule(nn.Module(), graph))
    assert _plan_scan_unroll(gm, scan_node, 20) is None


def test_unroll_scan_refuses_leaf_and_shape_variants() -> None:
    # init/xs must be leaf lists.
    gm, scan_node = _scan_gm()
    scan_node.args = (scan_node.args[0], scan_node.args[1][0], scan_node.args[2][0], scan_node.args[3])
    assert _plan_scan_unroll(gm, scan_node, 20) is None

    gm, scan_node = _scan_gm()
    scan_node.args = (scan_node.args[0], [3], scan_node.args[2], scan_node.args[3])
    assert _plan_scan_unroll(gm, scan_node, 20) is None

    # Multiple init or xs leaves.
    gm, scan_node = _scan_gm()
    scan_node.args = (scan_node.args[0], [scan_node.args[1][0]] * 2, scan_node.args[2], ())
    assert _plan_scan_unroll(gm, scan_node, 20) is None

    gm, scan_node = _scan_gm()
    scan_node.args = (scan_node.args[0], scan_node.args[1], [scan_node.args[2][0]] * 2, ())
    assert _plan_scan_unroll(gm, scan_node, 20) is None

    # Additional inputs are unsupported.
    gm, scan_node = _scan_gm(additional=(torch.zeros(3),))
    assert _plan_scan_unroll(gm, scan_node, 20) is None

    # Missing, symbolic, too short, or too long xs shapes.
    gm, scan_node = _scan_gm(xs_shape=None)
    assert _plan_scan_unroll(gm, scan_node, 20) is None

    gm, scan_node = _scan_gm(
        xs_shape=(sympy.Symbol("s0", integer=True, positive=True), 3)
    )
    assert _plan_scan_unroll(gm, scan_node, 20) is None

    gm, scan_node = _scan_gm(xs_shape=(0, 3))
    assert _plan_scan_unroll(gm, scan_node, 20) is None

    gm, scan_node = _scan_gm(xs_shape=(21, 3))
    assert _plan_scan_unroll(gm, scan_node, 20) is None

    # Missing combine output metadata.
    gm, scan_node = _scan_gm(combine=_traced_combine(with_meta=False))
    assert _plan_scan_unroll(gm, scan_node, 20) is None

    # combine output shapes come from tensor_meta when markat_shape is absent.
    combine = _traced_combine(with_meta=False)
    outputs = combine.graph.output_node().args[0]
    for node in outputs:
        node.meta["tensor_meta"] = torch.zeros(3)
    gm, scan_node = _scan_gm(combine=combine)
    assert _plan_scan_unroll(gm, scan_node, 20) is not None


def test_unroll_scan_refuses_unknown_user_patterns() -> None:
    gm, _ = _scan_gm(extra_user=True)
    assert unroll_scan_regions(gm) == []
    assert any(
        str(node.target) == str(torch.ops.higher_order.scan) for node in gm.graph.nodes
    )

    gm, _ = _scan_gm(include_users=False)
    assert unroll_scan_regions(gm) == []
    assert any(
        str(node.target) == str(torch.ops.higher_order.scan) for node in gm.graph.nodes
    )

    gm, _ = _scan_gm(include_users=False, dead_scan=True)
    assert unroll_scan_regions(gm) == []
    assert any(
        str(node.target) == str(torch.ops.higher_order.scan) for node in gm.graph.nodes
    )


def test_unroll_scan_allows_missing_dtype_metadata() -> None:
    gm, _ = _scan_gm()
    xs = next(node for node in gm.graph.nodes if node.op == "placeholder" and node.name == "xs")
    xs.meta.pop("markat_dtype")
    combine_outputs = gm.combine.graph.output_node().args[0]
    for node in combine_outputs:
        node.meta.pop("markat_dtype")

    events = unroll_scan_regions(gm)

    assert len(events) == 1
    assert all(
        "markat_dtype" not in node.meta
        for node in gm.graph.nodes
        if node.op == "call_function" and node.target is torch.select
    )


def test_scan_helper_defensive_paths() -> None:
    assert _region_concrete_shape(3) is None
    assert _region_dtype(3) is None
    assert _leaf_list(3) is None
    assert _leaf_list([3]) is None

    graph = fx.Graph()
    tensor_meta_only = graph.placeholder("tensor_meta_only")
    tensor_meta_only.meta["tensor_meta"] = torch.zeros(2, dtype=torch.float64)
    val_only = graph.placeholder("val_only")
    val_only.meta["val"] = torch.zeros(3, dtype=torch.float16)
    graph.output(val_only)

    assert _region_concrete_shape(tensor_meta_only) == (2,)
    assert _region_dtype(tensor_meta_only) is torch.float64
    assert _region_concrete_shape(val_only) == (3,)
    assert _region_dtype(val_only) is torch.float16

    gm, scan_node = _scan_gm(additional=3)
    assert _plan_scan_unroll(gm, scan_node, 20) is None


def test_unroll_scan_skips_non_scan_graphs() -> None:
    gm = fx.symbolic_trace(nn.Linear(3, 3).eval())
    assert unroll_scan_regions(gm) == []
    # ``export_onnx`` also accepts plain modules before tracing.
    assert unroll_scan_regions(nn.Linear(3, 3).eval()) == []


def test_cond_and_while_loop_region_optimization_and_operand_pruning() -> None:
    """MKT-1714 (#550): fold lifted constants, CSE/identity-elide, and prune unused operands."""
    from markat.config import QuantizationConfig, SimplificationConfig
    from markat.ir.regions import collect_lifted_region_constants, prune_unused_region_operands
    from markat.simplifier import MarkatSimplifier

    class _CondOpt(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("c1", torch.full((2, 4), 2.0))
            self.register_buffer("c2", torch.full((2, 4), 3.0))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            def true_fn(t: torch.Tensor) -> torch.Tensor:
                c = self.c1 + self.c2
                a = t + 1.0
                b = t + 1.0
                return a + b + c

            def false_fn(t: torch.Tensor) -> torch.Tensor:
                return (t * 1.0) + (0.0 * self.c1)

            return torch.cond(x.mean() > 0.0, true_fn, false_fn, (x,))

    model_cond = _CondOpt().eval()
    cfg = SimplificationConfig(quantization=QuantizationConfig(enabled=False))
    simplifier = MarkatSimplifier(cfg)
    x_pos = torch.ones(2, 4)
    x_neg = -torch.ones(2, 4)
    gm_cond, report_cond = simplifier.simplify(model_cond, (x_pos,))

    assert any(e.rule_name == "prune_unused_region_operands" for e in report_cond.rewrites)
    assert any("compile_time_const_eval" in e.rule_name for e in report_cond.rewrites)
    cond_node = next(
        n for n in gm_cond.graph.nodes if n.op == "call_function" and "cond" in str(n.target)
    )
    # Only dynamic x remains as a cond operand; lifted c1/c2 were folded & pruned.
    assert len(cond_node.args[3]) == 1
    assert torch.allclose(gm_cond(x_pos), model_cond(x_pos), atol=1e-5, rtol=1e-5)
    assert torch.allclose(gm_cond(x_neg), model_cond(x_neg), atol=1e-5, rtol=1e-5)

    class _WhileOpt(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("c1", torch.full((2, 4), 1.5))
            self.register_buffer("c2", torch.full((2, 4), 2.5))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            i0 = torch.tensor(0)

            def cond_fn(i: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
                return i < 2

            def body_fn(i: torch.Tensor, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                step = self.c1 + self.c2
                return i + 1, (h * 1.0) + step * 0.1

            _, h_out = torch.while_loop(cond_fn, body_fn, (i0, x))
            return h_out

    model_while = _WhileOpt().eval()
    gm_while, report_while = simplifier.simplify(model_while, (x_pos,))
    assert any(e.rule_name == "prune_unused_region_operands" for e in report_while.rewrites)
    while_node = next(
        n for n in gm_while.graph.nodes if n.op == "call_function" and "while_loop" in str(n.target)
    )
    assert len(while_node.args[3]) == 0
    assert torch.allclose(gm_while(x_pos), model_while(x_pos), atol=1e-5, rtol=1e-5)

    # Safety guards: shared branch graphs, max_depth, skip_rewrites, and malformed regions.
    sg_shared = fx.symbolic_trace(nn.Linear(4, 4).eval())
    g_shared = fx.Graph()
    pred = g_shared.placeholder("pred")
    inp = g_shared.placeholder("inp")
    b_attr = g_shared.get_attr("shared_b")
    call = g_shared.call_function(
        torch.ops.higher_order.cond, (pred, b_attr, b_attr, (inp,))
    )
    g_shared.output(call)
    root_shared = nn.Module()
    root_shared.shared_b = sg_shared
    gm_shared = fx.GraphModule(root_shared, g_shared)
    assert collect_lifted_region_constants(gm_shared) == {}
    assert prune_unused_region_operands(gm_shared) == []

    # max_depth=0 stops transform_regions before descending.
    assert transform_regions(gm_shared, lambda _sg: [], max_depth=0) == []

    # Scan region and malformed while_loop / placeholder-mismatch / meta-tensor guards.
    gm_scan, _ = _scan_gm()
    assert prune_unused_region_operands(gm_scan) == []

    g_bad_wl = fx.Graph()
    c_attr_b = g_bad_wl.get_attr("cond_b")
    b_attr_b = g_bad_wl.get_attr("body_b")
    g_bad_wl.call_function(torch.ops.higher_order.while_loop, (c_attr_b, b_attr_b, 3, ()))
    g_bad_wl.output(None)
    root_bad_wl = nn.Module()
    root_bad_wl.cond_b = fx.symbolic_trace(nn.Identity())
    root_bad_wl.body_b = fx.symbolic_trace(nn.Identity())
    gm_bad_wl = fx.GraphModule(root_bad_wl, g_bad_wl)
    assert prune_unused_region_operands(gm_bad_wl) == []

    g_mm = fx.Graph()
    p_mm = g_mm.placeholder("p")
    x_mm = g_mm.placeholder("x")
    t_mm = g_mm.get_attr("t_b")
    f_mm = g_mm.get_attr("f_b")
    g_mm.call_function(torch.ops.higher_order.cond, (p_mm, t_mm, f_mm, (x_mm,)))
    g_mm.output(x_mm)
    root_mm = nn.Module()
    root_mm.t_b = fx.symbolic_trace(nn.Identity())
    root_mm.f_b = fx.GraphModule(nn.Module(), fx.Graph())
    root_mm.f_b.graph.output(None)
    gm_mm = fx.GraphModule(root_mm, g_mm)
    assert prune_unused_region_operands(gm_mm) == []

    sg_t_meta = fx.GraphModule(nn.Module(), fx.Graph())
    mt_x = sg_t_meta.graph.placeholder("x")
    sg_t_meta.graph.output((mt_x,))
    sg_f_meta = fx.GraphModule(nn.Module(), fx.Graph())
    mf_x = sg_f_meta.graph.placeholder("x")
    sg_f_meta.graph.output((mf_x,))
    root_meta = nn.Module()
    root_meta.true_g = sg_t_meta
    root_meta.false_g = sg_f_meta
    root_meta.register_buffer("meta_buf", torch.empty(4, device="meta"))
    g_meta = fx.Graph()
    pm = g_meta.placeholder("pred")
    um = g_meta.get_attr("meta_buf")
    tm = g_meta.get_attr("true_g")
    fm = g_meta.get_attr("false_g")
    g_meta.output(g_meta.call_function(torch.ops.higher_order.cond, (pm, tm, fm, (um,))))
    gm_meta = fx.GraphModule(root_meta, g_meta)
    assert collect_lifted_region_constants(gm_meta) == {}

    # skip_rewrites blocks pruning.
    sg_t = fx.GraphModule(nn.Module(), fx.Graph())
    t_x = sg_t.graph.placeholder("x")
    sg_t.graph.placeholder("unused")
    sg_t.graph.output((t_x,))
    sg_f = fx.GraphModule(nn.Module(), fx.Graph())
    f_x = sg_f.graph.placeholder("x")
    sg_f.graph.placeholder("unused")
    sg_f.graph.output((f_x,))
    gm_skip = fx.GraphModule(nn.Module(), fx.Graph())
    gm_skip.add_submodule("true_g", sg_t)
    gm_skip.add_submodule("false_g", sg_f)
    gm_skip.register_buffer("unused_buf", torch.ones(4))
    p = gm_skip.graph.placeholder("pred")
    x_in = gm_skip.graph.placeholder("x")
    u_attr = gm_skip.graph.get_attr("unused_buf")
    t_attr = gm_skip.graph.get_attr("true_g")
    f_attr = gm_skip.graph.get_attr("false_g")
    c_node = gm_skip.graph.call_function(
        torch.ops.higher_order.cond, (p, t_attr, f_attr, (x_in, u_attr))
    )
    gm_skip.graph.output(c_node)
    assert (
        prune_unused_region_operands(
            gm_skip, skip_rewrites={"region_control_flow:prune_unused_region_operands:0"}
        )
        == []
    )
    assert len(c_node.args[3]) == 2
