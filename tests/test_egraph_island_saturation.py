"""MKT-1376: per-island e-graph saturation + size-aware equal-cost acceptance.

The whole-graph saturation driver skipped the entire graph when the lifted
e-graph reached ``egraph_node_limit`` (measured on the real SmolVLA step:
2804 lifted nodes > 2500, zero rules triggered), and its strict
cost-monotone gate rejected layout-only islands whose work cost tied even
when the extracted form was strictly smaller. These tests pin:

* a whole graph over the node limit still saturates island by island, with
  one event per accepted island and nodes saved per island;
* an island at/over the limit declines individually with a diagnostic while
  sibling islands still land;
* an equal-work-cost layout island is accepted iff its deterministic size
  (materialised e-node count, then parameter/activation bytes) strictly
  improves, with the size delta recorded on the event;
* equal work cost AND equal size stays declined (graph unchanged);
* a single island under the limit keeps its pre-MKT-1376 graph bytes;
* the MKT-1368 dtype guard composes per island (a declined sink in one
  island does not block a sibling island).
"""

from __future__ import annotations

import pytest
import torch
import torch.fx as fx
import torch.nn as nn

from markat.config import AlgebraicConfig, HardwareProfile
from markat.egraph import _rs_bridge
from markat.egraph.core import ClassMeta, ENode
from markat.egraph.pass_runner import (
    _emitted_node_count,
    _rewrite_is_cost_monotone,
    _selection_size,
    run_egraph_simplification,
)
from test_egraph_dtype_guard import _hand_graph_with_liar_meta

HAVE_RS = _rs_bridge.rust_extension_available()
ENGINES = ["rust"] if HAVE_RS else []


def _set_engine(monkeypatch: pytest.MonkeyPatch, engine: str) -> None:
    monkeypatch.delenv("MARKAT_REQUIRE_RS", raising=False)
    monkeypatch.setenv("MARKAT_EGRAPH", engine)


class _Sep(nn.Module):
    """Two double-neg/mul-one islands separated by a non-algebraic Tanh module."""

    def __init__(self) -> None:
        super().__init__()
        self.norm = nn.Tanh()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = -(-x) * 1.0
        b = self.norm(a)
        c = -(-b) * 1.0
        return c + b


class _PermuteReshape(nn.Module):
    """Layout-only island: permute+reshape canonicalises to one layout e-node
    at exactly equal work cost (two realised steps replace two raw ops)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.permute(0, 2, 1).reshape(2, 12)


class _ReshapeTransposeReshape(nn.Module):
    """Layout chain with no smaller equal-cost form: saturation fires, but no
    selection beats the original on work cost or on size."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.reshape(4, 6).transpose(0, 1).reshape(24)


class _SingleIsland(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.transpose(1, 2).transpose(1, 2) * 1.0


def _call_count(gm: fx.GraphModule) -> int:
    return sum(
        1
        for n in gm.graph.nodes
        if n.op in ("call_function", "call_method", "call_module")
    )


@pytest.mark.parametrize("engine", ENGINES)
def test_per_island_saturation_over_whole_graph_limit(
    monkeypatch: pytest.MonkeyPatch, engine: str
) -> None:
    """Whole lifted graph is 10 e-nodes; each island closure is 5-6, so a
    limit of 7 skips the whole graph pre-MKT-1376 but admits both islands."""
    _set_engine(monkeypatch, engine)
    torch.manual_seed(3)
    sample = torch.randn(2, 8)
    module = _Sep().eval()
    gm = fx.symbolic_trace(module)
    with torch.no_grad():
        reference = gm(sample)
    assert _call_count(gm) == 8

    events = run_egraph_simplification(
        gm,
        config=AlgebraicConfig(enabled=True, egraph_node_limit=7),
        hardware=HardwareProfile(),
        example_inputs=(sample,),
    )

    # One accepted event per island, in graph order, each saving nodes.
    assert len(events) == 2, [e.rule_name for e in events]
    for event in events:
        assert "double_neg" in event.rule_name, event.rule_name
        assert event.nodes_after < event.nodes_before, (
            event.nodes_before,
            event.nodes_after,
        )
    # Telescoping deltas: 8 -> 5 -> 2, the same end state as the old
    # whole-graph run under the default limit.
    assert events[0].nodes_before == 8
    assert events[1].nodes_before == events[0].nodes_after
    assert _call_count(gm) == 2
    assert events[1].nodes_after == 2
    with torch.no_grad():
        assert torch.allclose(gm(sample), reference, atol=1e-6)


@pytest.mark.parametrize("engine", ENGINES)
def test_per_island_saturation_over_whole_graph_limit_unified(
    monkeypatch: pytest.MonkeyPatch, engine: str
) -> None:
    _set_engine(monkeypatch, engine)
    torch.manual_seed(3)
    sample = torch.randn(2, 8)
    gm = fx.symbolic_trace(_Sep().eval())
    with torch.no_grad():
        reference = gm(sample)

    events = run_egraph_simplification(
        gm,
        config=AlgebraicConfig(enabled=True, egraph_node_limit=7, unified_egraph_mode=True),
        hardware=HardwareProfile(),
        example_inputs=(sample,),
    )

    assert len(events) == 2, [e.rule_name for e in events]
    assert all("double_neg" in e.rule_name for e in events)
    assert not any(e.rule_name == "egraph_island_declined_node_limit" for e in events)
    with torch.no_grad():
        assert torch.allclose(gm(sample), reference, atol=1e-6)


@pytest.mark.parametrize("engine", ENGINES)
def test_island_at_limit_declines_individually(
    monkeypatch: pytest.MonkeyPatch, engine: str
) -> None:
    """Limit 6: island 1 (5 e-nodes) saturates; island 2 (6 e-nodes) is at
    the limit and declines with a diagnostic, keeping its pre-lift nodes."""
    _set_engine(monkeypatch, engine)
    torch.manual_seed(3)
    sample = torch.randn(2, 8)
    module = _Sep().eval()
    gm = fx.symbolic_trace(module)
    with torch.no_grad():
        reference = gm(sample)

    events = run_egraph_simplification(
        gm,
        config=AlgebraicConfig(enabled=True, egraph_node_limit=6),
        hardware=HardwareProfile(),
        example_inputs=(sample,),
    )

    accepted = [e for e in events if "double_neg" in e.rule_name]
    declines = [e for e in events if e.rule_name == "egraph_island_declined_node_limit"]
    assert len(accepted) == 1, [e.rule_name for e in events]
    assert len(declines) == 1, [e.rule_name for e in events]
    assert "6" in declines[0].description
    # Island 2 keeps its four pre-lift call nodes (neg, neg, mul, add) plus
    # the separator norm: island 1's splice removed exactly its three.
    assert _call_count(gm) == 5
    targets = [str(n.target) for n in gm.graph.nodes if n.op == "call_module"]
    assert targets == ["norm"]
    with torch.no_grad():
        assert torch.allclose(gm(sample), reference, atol=1e-6)


@pytest.mark.parametrize("engine", ENGINES)
def test_equal_cost_layout_island_accepted_on_size(
    monkeypatch: pytest.MonkeyPatch, engine: str
) -> None:
    _set_engine(monkeypatch, engine)
    torch.manual_seed(11)
    sample = torch.randn(2, 3, 4)
    module = _PermuteReshape().eval()
    gm = fx.symbolic_trace(module)
    with torch.no_grad():
        reference = gm(sample)

    events = run_egraph_simplification(
        gm,
        config=AlgebraicConfig(enabled=True),
        hardware=HardwareProfile(),
        example_inputs=(sample,),
    )

    assert len(events) == 1, [e.rule_name for e in events]
    event = events[0]
    assert "layout_canonical_reshape" in event.rule_name, event.rule_name
    # The work costs tie (the description reports them), so acceptance came
    # from the recorded size improvement: 2 e-nodes/288 bytes -> 1/192.
    assert "size" in event.description
    assert "2 -> 1" in event.description
    with torch.no_grad():
        assert torch.equal(gm(sample), reference)


class _SizeArgTranspose(nn.Module):
    """One size()-arg transpose: the lifted form drops the size() producer,
    so the FX artifact shrinks at equal work cost and equal e-graph size."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.transpose(0, x.size(0))


@pytest.mark.parametrize("engine", ENGINES)
def test_size_arg_transpose_island_accepted_on_fx_size(
    monkeypatch: pytest.MonkeyPatch, engine: str
) -> None:
    _set_engine(monkeypatch, engine)
    torch.manual_seed(17)
    sample = torch.randn(2, 3, 4, 5)
    gm = fx.symbolic_trace(_SizeArgTranspose().eval())
    with torch.no_grad():
        reference = gm(sample)
    assert _call_count(gm) == 2  # size() producer + transpose

    events = run_egraph_simplification(
        gm,
        config=AlgebraicConfig(enabled=True),
        hardware=HardwareProfile(),
        example_inputs=(sample,),
    )

    accepted = [e for e in events if e.rule_name.startswith("layout_")]
    assert accepted, [e.rule_name for e in events]
    assert "size 2 -> 1 fx nodes" in accepted[0].description
    assert _call_count(gm) == 1
    remaining = [
        n
        for n in gm.graph.nodes
        if n.op == "call_function" and n.target is torch.transpose
    ]
    assert len(remaining) == 1
    assert remaining[0].args[1:] == (0, 2)
    with torch.no_grad():
        assert torch.equal(gm(sample), reference)


@pytest.mark.parametrize("engine", ENGINES)
def test_equal_cost_and_equal_size_stays_declined(
    monkeypatch: pytest.MonkeyPatch, engine: str
) -> None:
    _set_engine(monkeypatch, engine)
    torch.manual_seed(13)
    sample = torch.randn(24)
    module = _ReshapeTransposeReshape().eval()
    gm = fx.symbolic_trace(module)
    with torch.no_grad():
        reference = gm(sample)
    before = [(n.op, str(n.target), n.name) for n in gm.graph.nodes]

    events = run_egraph_simplification(
        gm,
        config=AlgebraicConfig(enabled=True),
        hardware=HardwareProfile(),
        example_inputs=(sample,),
    )

    assert events == []
    assert [(n.op, str(n.target), n.name) for n in gm.graph.nodes] == before
    with torch.no_grad():
        assert torch.equal(gm(sample), reference)


def test_size_tiebreak_predicate_boundaries() -> None:
    # Equal work cost + strictly smaller size (nodes, then bytes): accept.
    assert (
        _rewrite_is_cost_monotone(
            {(): 10.0}, {(): 10.0}, {}, pre_size=(2, 288), post_size=(1, 192)
        )
        is True
    )
    # Equal nodes, strictly fewer bytes: accept.
    assert (
        _rewrite_is_cost_monotone(
            {(): 10.0}, {(): 10.0}, {}, pre_size=(2, 288), post_size=(2, 192)
        )
        is True
    )
    # E-node count dominates the tuple: fewer e-nodes accepts even with
    # more FX nodes/bytes (a layout form emits as many steps as the ops it
    # replaces while materialising fewer e-nodes).
    assert (
        _rewrite_is_cost_monotone(
            {(): 10.0},
            {(): 10.0},
            {},
            pre_size=(2, 1, 192),
            post_size=(1, 3, 576),
        )
        is True
    )
    # Equal e-nodes, fewer FX nodes accepts (the size()-producer case).
    assert (
        _rewrite_is_cost_monotone(
            {(): 10.0},
            {(): 10.0},
            {},
            pre_size=(1, 2, 192),
            post_size=(1, 1, 576),
        )
        is True
    )
    # Equal cost AND equal size: decline (no churn).
    assert (
        _rewrite_is_cost_monotone(
            {(): 10.0}, {(): 10.0}, {}, pre_size=(2, 288), post_size=(2, 288)
        )
        is False
    )
    # Equal cost, larger size: decline even though bytes alone would shrink
    # is impossible here -- nodes dominate the tuple.
    assert (
        _rewrite_is_cost_monotone(
            {(): 10.0}, {(): 10.0}, {}, pre_size=(2, 288), post_size=(3, 96)
        )
        is False
    )
    # Worse work cost never accepts on size.
    assert (
        _rewrite_is_cost_monotone(
            {(): 10.0}, {(): 10.5}, {}, pre_size=(5, 500), post_size=(1, 100)
        )
        is False
    )
    # Strict work improvement accepts regardless of size (legacy path).
    assert (
        _rewrite_is_cost_monotone(
            {(): 10.0}, {(): 9.0}, {}, pre_size=(1, 100), post_size=(5, 900)
        )
        is True
    )
    # A sampled-endpoint regression blocks the size path too.
    bounds = {"batch": (1, 4, 8)}

    def costs(values: dict[int, float]) -> dict[tuple[tuple[str, int], ...], float]:
        return {(("batch", size),): cost for size, cost in values.items()}

    pre = costs({1: 100.0, 4: 100.0, 8: 200.0})
    post = costs({1: 100.0, 4: 100.0, 8: 210.0})
    assert (
        _rewrite_is_cost_monotone(
            pre, post, bounds, pre_size=(3, 300), post_size=(1, 100)
        )
        is False
    )
    # Without sizes the legacy strict-only predicate is unchanged.
    assert _rewrite_is_cost_monotone({(): 10.0}, {(): 10.0}, {}) is False


@pytest.mark.parametrize("engine", ENGINES)
def test_single_island_under_limit_graph_bytes_unchanged(
    monkeypatch: pytest.MonkeyPatch, engine: str
) -> None:
    """Pins recorded pre-MKT-1376: one island, transpose involution + mul-one
    collapse to the identity placeholder."""
    _set_engine(monkeypatch, engine)
    torch.manual_seed(5)
    sample = torch.randn(2, 3, 4)
    gm = fx.symbolic_trace(_SingleIsland().eval())
    with torch.no_grad():
        reference = gm(sample)

    events = run_egraph_simplification(
        gm,
        config=AlgebraicConfig(enabled=True),
        hardware=HardwareProfile(),
        example_inputs=(sample,),
    )

    assert [(n.op, n.name) for n in gm.graph.nodes] == [
        ("placeholder", "x"),
        ("output", "output"),
    ]
    assert len(events) == 1, [e.rule_name for e in events]
    assert events[0].nodes_before == 3
    assert events[0].nodes_after == 0
    assert "transpose_involution" in events[0].rule_name
    with torch.no_grad():
        assert torch.equal(gm(sample), reference)


def test_selection_helpers_missing_selection_contributes_nothing() -> None:
    """Boundary: a root with no selection entry sizes to zero (the
    ``_fixed_selection_cost`` missing-class contract, for both counters)."""
    eg = _rs_bridge.EGraphEngine()
    leaf = eg.add(
        ENode("leaf", (), ("x",)),
        ClassMeta(shape=(4,), dtype=torch.float32),
    )
    assert _selection_size({}, [leaf], eg, {}) == (0, 0)
    assert _emitted_node_count({}, [leaf], eg) == 0


@pytest.mark.parametrize("engine", ENGINES)
def test_splice_emission_ops_through_islands(
    monkeypatch: pytest.MonkeyPatch, engine: str
) -> None:
    """Per-island splices emit neg / conv2d / contiguous forms exactly as
    the whole-graph splice did (mul-one elimination forces re-emission)."""

    class _NegMul(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return -x * 1.0

    class _ConvMul(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.randn(6, 4, 3, 3))
            self.b = nn.Parameter(torch.randn(6))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return nn.functional.conv2d(x, self.w, self.b) * 1.0

    class _ContigMul(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x.permute(0, 2, 1).contiguous() * 1.0

    _set_engine(monkeypatch, engine)
    cases = [
        (_NegMul(), torch.randn(3, 4), "neg"),
        (_ConvMul(), torch.randn(2, 4, 8, 8), "conv"),
        (_ContigMul(), torch.randn(2, 3, 4), "contiguous"),
    ]
    for module, sample, kind in cases:
        gm = fx.symbolic_trace(module.eval())
        with torch.no_grad():
            reference = gm(sample)
        events = run_egraph_simplification(
            gm,
            config=AlgebraicConfig(enabled=True),
            hardware=HardwareProfile(),
            example_inputs=(sample,),
        )
        assert events, (kind, engine)
        with torch.no_grad():
            assert torch.equal(gm(sample), reference), (kind, engine)


@pytest.mark.parametrize("engine", ENGINES)
def test_leaf_rooted_and_dead_islands_are_skipped_safely(
    monkeypatch: pytest.MonkeyPatch, engine: str
) -> None:
    """Boundary islands: a single-operand cat rooted at a leaf class, a
    dead algebraic branch with no sink, and a graph with no sinks at all
    all pass through unchanged (values exact, no crash)."""
    _set_engine(monkeypatch, engine)

    class _CatLeaf(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.cat([x], dim=0)

    class _DeadBranch(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            _dead = -(-x) * 1.0
            return x * 1.0

    class _NoSink(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            _dead = x * 2.0
            return x

    for module in (_CatLeaf(), _DeadBranch(), _NoSink()):
        sample = torch.randn(2, 4)
        gm = fx.symbolic_trace(module.eval())
        with torch.no_grad():
            reference = gm(sample)
        events = run_egraph_simplification(
            gm,
            config=AlgebraicConfig(enabled=True),
            hardware=HardwareProfile(),
            example_inputs=(sample,),
        )
        assert isinstance(events, list)
        with torch.no_grad():
            assert torch.equal(gm(sample), reference)


@pytest.mark.parametrize("engine", ENGINES)
def test_dtype_guard_composes_per_island(
    monkeypatch: pytest.MonkeyPatch, engine: str
) -> None:
    """The liar-meta island declines its dtype-flipping sink while the
    disconnected Float sibling island still rewrites (MKT-1368 per island)."""
    _set_engine(monkeypatch, engine)
    gm = _hand_graph_with_liar_meta()

    events = run_egraph_simplification(
        gm,
        config=AlgebraicConfig(enabled=True),
        hardware=HardwareProfile(),
        example_inputs=None,
    )

    declines = [
        e for e in events if e.rule_name == "egraph_extraction_declined_dtype_mismatch"
    ]
    assert len(declines) == 1, [e.rule_name for e in events]
    assert declines[0].target_nodes == ("reshape",)
    assert any("mul_const_assoc" in e.rule_name for e in events), [
        e.rule_name for e in events
    ]
    puts = [n for n in gm.graph.nodes if "index_put" in str(n.target)]
    assert puts
    source_names = {a.name for a in puts[0].args[2].all_input_nodes} | {
        puts[0].args[2].name
    }
    assert "reshape" in source_names or puts[0].args[2].name == "index"
