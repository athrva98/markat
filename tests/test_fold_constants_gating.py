# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Fold-constants scan gating (MKT-1358): soundness pins, no wall clock.

``fold_constants`` folds a call node iff (mirroring
``passes/folding.py`` exactly) the node is not impure, every node in its
``all_input_nodes`` is already in the compile-time environment when the
single in-order pass reaches it, execution succeeds, and the result is a
tensor/int/float/bool.  The environment starts empty, placeholders and
outputs never enter it, resolvable ``get_attr`` nodes enter it, and folded
calls enter it.  The gate therefore tracks only the ``get_attr`` seeds seen
so far: the first non-impure call whose inputs are all seeds (or which has
no node inputs at all) is a candidate, and if no such call exists no node
can enter the environment, so the folder provably evaluates nothing and
returns ``[]`` without touching the graph.

Predicate pins below cover every sub-case of that definition: literal-only
chains (zero node inputs, zero ``get_attr``), zero-input factories,
``get_attr`` chains (including unresolvable attrs, which the index cannot
disprove and which must stay conservative), impure/in-place exclusions,
placeholder-fed chains, nested-container inputs, sequential order, foreign
op kinds, and untrusted targets.  Integration pins drive the full
simplifier and assert exact structural-phase counters plus event/graph
identity on fold-rich fixtures.
"""

from __future__ import annotations

import operator
from types import SimpleNamespace

import torch
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F

from markat import simplify
from markat.config import QuantizationConfig, SimplificationConfig
from markat.simplifier import MarkatSimplifier
from markat.ir.op_index import OpTypeIndex
from markat.passes.folding import fold_constants, fold_constants_has_candidates

_NO_QUANT = SimplificationConfig(
    unified_egraph_mode=False, quantization=QuantizationConfig(enabled=False)
)


def _index(graph: fx.Graph) -> OpTypeIndex:
    return OpTypeIndex(list(graph.nodes))


def test_fold_gate_placeholder_chains_have_no_candidate() -> None:
    graph = fx.Graph()
    x = graph.placeholder("x")
    y = graph.call_function(torch.relu, (x,))
    # A literal scalar argument does not help: the node input x is live.
    z = graph.call_function(operator.mul, (y, 3))
    stacked = graph.call_function(torch.stack, ([z, x],))
    graph.output(stacked)
    assert fold_constants_has_candidates(_index(graph)) is False


def test_fold_gate_literal_only_chain_is_candidate() -> None:
    # Zero get_attr, zero factory nodes: the mul has no node inputs at all
    # (both operands are literal scalars), so it is the fold seed itself.
    graph = fx.Graph()
    x = graph.placeholder("x")
    lit = graph.call_function(operator.mul, (2, 3))
    chained = graph.call_function(operator.add, (lit, 4))
    graph.output(graph.call_function(operator.add, (x, chained)))
    assert fold_constants_has_candidates(_index(graph)) is True

    single = fx.Graph()
    only = single.call_function(operator.add, (1, 2))
    single.output(only)
    assert fold_constants_has_candidates(_index(single)) is True


def test_fold_gate_zero_input_factory_is_candidate() -> None:
    graph = fx.Graph()
    x = graph.placeholder("x")
    full = graph.call_function(torch.full, ((2, 2), 1.0))
    triu = graph.call_function(torch.triu, (full,))
    graph.output(graph.call_function(operator.add, (x, triu)))
    assert fold_constants_has_candidates(_index(graph)) is True


def test_fold_gate_get_attr_chain_is_candidate() -> None:
    graph = fx.Graph()
    x = graph.placeholder("x")
    a = graph.get_attr("a")
    b = graph.get_attr("a")
    added = graph.call_function(operator.add, (a, b))
    transposed = graph.call_method("t", (added,))
    graph.output(graph.call_function(operator.add, (x, transposed)))
    assert fold_constants_has_candidates(_index(graph)) is True


def test_fold_gate_unresolvable_get_attr_stays_conservative() -> None:
    # The index snapshot cannot prove resolve_attr fails, so a chain rooted
    # at a missing attribute must keep the scan (the folder then runs and
    # finds nothing, exactly as before).
    graph = fx.Graph()
    x = graph.placeholder("x")
    missing = graph.get_attr("missing")
    transposed = graph.call_method("t", (missing,))
    graph.output(graph.call_function(operator.add, (x, transposed)))
    assert fold_constants_has_candidates(_index(graph)) is True


def test_fold_gate_impure_and_inplace_nodes_never_seed() -> None:
    # torch.randn is in the folder's impure target set: neither it nor its
    # consumer can enter the environment.
    graph = fx.Graph()
    x = graph.placeholder("x")
    rand = graph.call_function(torch.randn, (4,))
    summed = graph.call_method("sum", (rand,))
    graph.output(graph.call_function(operator.add, (x, summed)))
    assert fold_constants_has_candidates(_index(graph)) is False

    # torch.empty is likewise impure even with only literal arguments.
    empty_graph = fx.Graph()
    ex = empty_graph.placeholder("x")
    empty = empty_graph.call_function(torch.empty, ((2, 2),))
    empty_graph.output(empty_graph.call_function(operator.add, (ex, empty)))
    assert fold_constants_has_candidates(_index(empty_graph)) is False

    # The ATen rand overload is NOT excluded by the folder's impure test
    # (its __name__ is the dotted "rand.default", matching neither the
    # impure target set nor the impure names), so the folder evaluates it;
    # the gate shares the folder's helper verbatim and keeps the scan.
    aten_graph = fx.Graph()
    ax = aten_graph.placeholder("x")
    arand = aten_graph.call_function(torch.ops.aten.rand.default, ((2,),))
    aten_graph.output(aten_graph.call_function(operator.add, (ax, arand)))
    assert fold_constants_has_candidates(_index(aten_graph)) is True

    # In-place spellings end in "_" and are excluded by the folder.
    inplace_graph = fx.Graph()
    ix = inplace_graph.placeholder("x")
    a = inplace_graph.get_attr("a")
    b = inplace_graph.get_attr("a")
    filled = inplace_graph.call_method("add_", (a, b))
    inplace_graph.output(inplace_graph.call_function(operator.add, (ix, filled)))
    assert fold_constants_has_candidates(_index(inplace_graph)) is False


def test_fold_gate_call_module_zero_input_vs_placeholder_fed() -> None:
    zero = fx.Graph()
    x = zero.placeholder("x")
    made = zero.call_module("proj", ())
    zero.output(zero.call_function(operator.add, (x, made)))
    assert fold_constants_has_candidates(_index(zero)) is True

    fed = fx.Graph()
    fx_ = fed.placeholder("x")
    projected = fed.call_module("proj", (fx_,))
    fed.output(projected)
    assert fold_constants_has_candidates(_index(fed)) is False


def test_fold_gate_nested_container_inputs() -> None:
    graph = fx.Graph()
    a = graph.get_attr("a")
    stacked = graph.call_function(torch.stack, ([a, a],))
    graph.output(stacked)
    assert fold_constants_has_candidates(_index(graph)) is True

    mixed = fx.Graph()
    x = mixed.placeholder("x")
    attr = mixed.get_attr("a")
    bad = mixed.call_function(torch.stack, ([x, attr],))
    mixed.output(bad)
    assert fold_constants_has_candidates(_index(mixed)) is False


def test_fold_gate_sequential_order_and_foreign_op() -> None:
    # The folder is a single in-order pass: a get_attr listed after its
    # consumer is not yet in the environment when the consumer is reached.
    graph = fx.Graph()
    x = graph.placeholder("x")
    a = graph.get_attr("a")
    user = graph.call_function(operator.add, (a, a))
    graph.output(user)
    assert fold_constants_has_candidates(OpTypeIndex([x, user, a])) is False
    # The same graph in its true topological order is a candidate.
    assert fold_constants_has_candidates(_index(graph)) is True

    # A foreign (non-FX) node object, as in test_folding's defensive case,
    # flows through the index without becoming a candidate.
    foreign = SimpleNamespace(
        op="foreign",
        target=object(),
        args=(),
        kwargs={},
        all_input_nodes=[],
    )
    assert fold_constants_has_candidates(OpTypeIndex([foreign])) is False


def test_fold_gate_untrusted_index_stays_conservative() -> None:
    class UnhashableTarget:
        __hash__ = None  # type: ignore[assignment]

        def __call__(self, value: object) -> object:
            return value

    graph = fx.Graph()
    placeholder = graph.placeholder("x")
    bad_node = fx.Node(
        graph, "bad", "call_function", UnhashableTarget(), (placeholder,), {}
    )
    assert fold_constants_has_candidates(OpTypeIndex([bad_node])) is True

    # A call-shaped object whose input structure cannot be read at all
    # (no all_input_nodes) marks the index untrusted instead of raising.
    unreadable = SimpleNamespace(
        op="call_function", target=torch.relu, args=(), kwargs={}
    )
    unreadable_index = OpTypeIndex([unreadable])
    assert unreadable_index.untrusted is True
    assert fold_constants_has_candidates(unreadable_index) is True


def test_fold_gate_execution_failure_node_stays_candidate() -> None:
    # Reshaping a 16-element constant to 3x3 fails at evaluation time; the
    # index cannot know that, so the scan must run (and fold nothing).
    root = nn.Module()
    root.register_buffer("a", torch.randn(4, 4))
    graph = fx.Graph()
    a = graph.get_attr("a")
    bad = graph.call_function(torch.reshape, (a, (3, 3)))
    graph.output(bad)
    assert fold_constants_has_candidates(_index(graph)) is True
    gm = fx.GraphModule(root, graph)
    assert fold_constants(gm) == []


def test_op_index_structure_snapshot_records_call_inputs() -> None:
    graph = fx.Graph()
    x = graph.placeholder("x")
    a = graph.get_attr("a")
    added = graph.call_function(operator.add, (a, a))
    relu = graph.call_function(torch.relu, (x,))
    graph.output(added)
    index = _index(graph)
    structure = index.node_structure
    assert [entry[1] for entry in structure] == [
        "placeholder",
        "get_attr",
        "call_function",
        "call_function",
        "output",
    ]
    # Non-call entries carry no target/inputs in the snapshot.
    assert structure[0] == (x, "placeholder", None, ())
    assert structure[1] == (a, "get_attr", None, ())
    # Call entries snapshot the target and the (deduplicated) input nodes.
    assert structure[2] == (added, "call_function", operator.add, (a,))
    assert structure[3] == (relu, "call_function", torch.relu, (x,))


class _NoFoldNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(8, 8), nn.ReLU(), nn.Linear(8, 8))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def test_no_fold_fixture_skips_fold_scans_with_identical_output() -> None:
    torch.manual_seed(7)
    model = _NoFoldNet().eval()
    x = torch.randn(2, 8)
    with torch.no_grad():
        expected = model(x)
    gm, report = simplify(
        model, example_inputs=(x,), calibration_data=[(x,)], config=_NO_QUANT
    )
    # Identity: no events at all, and the module chain is untouched.
    assert report.rewrites == []
    assert [str(node.target) for node in gm.graph.nodes if node.op == "call_module"] == [
        "net.0",
        "net.1",
        "net.2",
    ]
    with torch.no_grad():
        torch.testing.assert_close(gm(x), expected)

    num_nodes = report.before.num_nodes
    assert num_nodes == 5
    structural = report.cost_attribution["structural_attention"]
    # Only the attention scan runs (call_module candidates exist).  The fold
    # scan is gated on the reused frontend snapshot (every input is
    # placeholder-derived) and the idiom sweep on its post-attention rebuild.
    assert structural.nodes_scanned == num_nodes
    assert structural.counters["pass_invocations"] == 1
    assert structural.counters["scans_skipped_no_candidates"] == 2
    assert structural.counters["op_index_builds"] == 1
    assert structural.counters["op_index_nodes_scanned"] == num_nodes

    # The algebraic fold is gated on a fresh snapshot built at that point
    # (the intervening algebraic passes invalidate any earlier one).
    algebraic = report.cost_attribution["algebraic"]
    assert algebraic.counters["scans_skipped_no_candidates"] == 1
    assert algebraic.counters["op_index_builds"] == 1
    assert algebraic.counters["op_index_nodes_scanned"] == num_nodes


def _hand_literal_gm() -> fx.GraphModule:
    root = nn.Module()
    graph = fx.Graph()
    x = graph.placeholder("x")
    lit = graph.call_function(operator.mul, (2, 3))
    graph.output(graph.call_function(operator.add, (x, lit)))
    return fx.GraphModule(root, graph)


def test_literal_only_fold_still_folds_through_simplify() -> None:
    torch.manual_seed(11)
    x = torch.randn(2, 2)
    gm, report = simplify(
        _hand_literal_gm(), example_inputs=(x,), calibration_data=[(x,)], config=_NO_QUANT
    )
    # Identity on the fold-rich path: the one fold event the ungated folder
    # emitted, the literal folded into the add, and the structural scan
    # counted exactly as before (4 nodes, one invocation).
    assert [ev.rule_name for ev in report.rewrites] == ["compile_time_const_eval"]
    add_nodes = [n for n in gm.graph.nodes if n.op == "call_function"]
    assert len(add_nodes) == 1
    assert add_nodes[0].args[1] == 6
    with torch.no_grad():
        torch.testing.assert_close(gm(x), x + 6)
    structural = report.cost_attribution["structural_attention"]
    assert structural.nodes_scanned == 4
    assert structural.counters["pass_invocations"] == 1
    assert structural.counters["scans_skipped_no_candidates"] == 2
    assert structural.counters["op_index_builds"] == 1
    assert structural.counters["op_index_nodes_scanned"] == 3


def _hand_factory_gm() -> fx.GraphModule:
    root = nn.Module()
    graph = fx.Graph()
    x = graph.placeholder("x")
    full = graph.call_function(torch.full, ((2, 2), 1.0))
    graph.output(graph.call_function(operator.add, (x, full)))
    return fx.GraphModule(root, graph)


def test_zero_input_factory_fold_still_folds_through_simplify() -> None:
    torch.manual_seed(12)
    x = torch.randn(2, 2)
    gm, report = simplify(
        _hand_factory_gm(), example_inputs=(x,), calibration_data=[(x,)], config=_NO_QUANT
    )
    assert [ev.rule_name for ev in report.rewrites] == ["compile_time_const_eval"]
    assert any(
        node.op == "get_attr" and str(node.target) == "_folded_const_0"
        for node in gm.graph.nodes
    )
    with torch.no_grad():
        torch.testing.assert_close(gm(x), x + 1.0)
    structural = report.cost_attribution["structural_attention"]
    assert structural.nodes_scanned == 4
    assert structural.counters["pass_invocations"] == 1
    assert structural.counters["scans_skipped_no_candidates"] == 2
    assert structural.counters["op_index_builds"] == 1
    assert structural.counters["op_index_nodes_scanned"] == 4


class _MixedConstNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.w = nn.Parameter(torch.randn(8, 8))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.w.t()) + x * 2.0


def test_mixed_graph_folds_only_the_constant_part() -> None:
    torch.manual_seed(13)
    model = _MixedConstNet().eval()
    x = torch.randn(2, 8)
    with torch.no_grad():
        expected = model(x)
    gm, report = simplify(
        model, example_inputs=(x,), calibration_data=[(x,)], config=_NO_QUANT
    )
    assert "compile_time_const_eval" in [ev.rule_name for ev in report.rewrites]
    # The constant transpose is gone; the placeholder-fed remainder stays.
    assert not any(str(node.target) == "t" for node in gm.graph.nodes)
    assert not any("transpose" in str(node.target) for node in gm.graph.nodes)
    with torch.no_grad():
        torch.testing.assert_close(gm(x), expected, rtol=1e-5, atol=1e-6)
    structural = report.cost_attribution["structural_attention"]
    # Fold-rich: the fold scan itself is counted exactly as before.  The
    # gate reuses the still-valid frontend snapshot (canonicalize and
    # multistream were both gated on this graph, so nothing invalidated
    # it); the one structural build is the post-fold snapshot the
    # attention/idiom gates share, over the 6-node folded graph.
    assert structural.nodes_scanned == report.before.num_nodes
    assert structural.counters["pass_invocations"] == 1
    assert structural.counters["scans_skipped_no_candidates"] == 2
    assert structural.counters["op_index_builds"] == 1
    assert structural.counters["op_index_nodes_scanned"] == 6


def test_algebraic_fold_gate_runs_when_structural_fold_never_ran() -> None:
    # With structural specialization disabled the algebraic fold is the
    # first (and only) fold: the gate must keep its scan, count its fresh
    # build under "algebraic", and fold exactly as the ungated folder did.
    config = SimplificationConfig(
        unified_egraph_mode=False, quantization=QuantizationConfig(enabled=False)
    )
    config.structural.enabled = False
    torch.manual_seed(14)
    x = torch.randn(2, 2)
    gm, report = simplify(
        _hand_literal_gm(), example_inputs=(x,), calibration_data=[(x,)], config=config
    )
    assert [ev.rule_name for ev in report.rewrites] == ["compile_time_const_eval"]
    with torch.no_grad():
        torch.testing.assert_close(gm(x), x + 6)
    assert "structural_attention" not in report.cost_attribution
    algebraic = report.cost_attribution["algebraic"]
    assert algebraic.counters.get("scans_skipped_no_candidates", 0) == 0
    assert algebraic.counters["op_index_builds"] == 1
    assert algebraic.counters["op_index_nodes_scanned"] == 4


def test_region_fold_gate_keeps_literal_and_skips_placeholder_chains() -> None:
    simplifier = MarkatSimplifier(_NO_QUANT)

    lit_gm = _hand_literal_gm()
    lit_events = simplifier._simplify_region(lit_gm)
    assert [ev.rule_name for ev in lit_events] == ["compile_time_const_eval"]
    add_nodes = [n for n in lit_gm.graph.nodes if n.op == "call_function"]
    assert len(add_nodes) == 1
    assert add_nodes[0].args[1] == 6
    with torch.no_grad():
        torch.testing.assert_close(
            lit_gm(torch.tensor([[1.0, -2.0]])), torch.tensor([[7.0, 4.0]])
        )

    root = nn.Module()
    graph = fx.Graph()
    x = graph.placeholder("x")
    graph.output(graph.call_function(torch.relu, (x,)))
    relu_gm = fx.GraphModule(root, graph)
    assert simplifier._simplify_region(relu_gm) == []
    assert [(n.op, str(n.target)) for n in relu_gm.graph.nodes] == [
        ("placeholder", "x"),
        ("call_function", str(torch.relu)),
        ("output", "output"),
    ]
    with torch.no_grad():
        torch.testing.assert_close(
            relu_gm(torch.tensor([[1.0, -2.0]])), torch.tensor([[1.0, 0.0]])
        )
