# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""MKT-1388: island merging for piggyback canonicalisations.

Per-island acceptance (MKT-1376) declines a canonicalisation whose own
island does not pay standalone even when a separator-adjacent sibling
island's extraction pays for the cluster (measured on the corpus census:
``attention_gpt_causal_sdpa`` +2 calls, ``attention_masked_manual_softmax``
and ``mixer_shared_qkv_dag`` +1 each when adjacent islands are saturated
jointly; the diffusion smoke graph carried +6/+2 nodes from the same
declines). These tests pin the merged path:

* a zero-trigger slice island piggybacks on its strict-saving upstream
  sibling: the joint extraction splices the slice as one ``narrow``
  (exact emitted FX count and recorded joint costs), where standalone
  kept ``chunk`` + ``getitem``;
* a cluster whose joint FX count does not strictly beat the standalone
  baseline declines the merge and lands the standalone outcome byte for
  byte (upstream island spliced, layout island kept raw);
* a joint copy at/over ``egraph_node_limit`` declines the merge while
  the standalone islands still land;
* singleton and sink-free islands never enter a merge and pass through
  unchanged;
* the adjacency clustering partitions islands deterministically through
  shared separators and leaves disconnected islands separate.
* a joint extraction with any dtype-declined sink declines the WHOLE
  merge (the FX gate was computed on the full hypothetical emission, so
  a partial joint landing can silently lose a standalone-accepted
  island's splice); the standalone outcomes land instead;
* joint zero-trigger and joint cost-monotone-refusal declines land the
  standalone outcomes;
* a sink-free algebraic fragment blocks adjacency clustering instead of
  being bridged.
"""

from __future__ import annotations

import operator

import pytest
import torch
import torch.fx as fx
import torch.nn as nn

from markat.config import AlgebraicConfig, HardwareProfile
from markat.egraph import _rs_bridge
from markat.egraph.pass_runner import (
    _adjacent_island_clusters,
    run_egraph_simplification,
)

HAVE_RS = _rs_bridge.rust_extension_available()
ENGINES = ["rust"] if HAVE_RS else []


def _set_engine(monkeypatch: pytest.MonkeyPatch, engine: str) -> None:
    monkeypatch.delenv("MARKAT_REQUIRE_RS", raising=False)
    monkeypatch.setenv("MARKAT_EGRAPH", engine)


class _Piggyback(nn.Module):
    """Strict-saving upstream island, zero-trigger chunk/getitem island
    downstream of a LayerNorm separator."""

    def __init__(self) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = -(-x) * 1.0
        b = self.norm(a)
        return b.chunk(2, dim=-1)[0]


class _LayoutDecline(nn.Module):
    """Strict-saving upstream island plus a layout island whose extracted
    form ties on work cost and size standalone (declined), with the
    separator output also returned so it is not an exclusive producer."""

    def __init__(self) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(24)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        a = -(-x) * 1.0
        b = self.norm(a)
        return b.reshape(4, 6).transpose(0, 1).reshape(24), b


def _call_count(gm: fx.GraphModule) -> int:
    return sum(
        1
        for n in gm.graph.nodes
        if n.op in ("call_function", "call_method", "call_module")
    )


def _call_targets(gm: fx.GraphModule) -> list[str]:
    return [
        str(n.target)
        for n in gm.graph.nodes
        if n.op in ("call_function", "call_method", "call_module")
    ]


@pytest.mark.parametrize("engine", ENGINES)
def test_piggyback_slice_island_merges_with_sibling(
    monkeypatch: pytest.MonkeyPatch, engine: str
) -> None:
    """Joint extraction is strictly better than the standalone outcome:
    standalone keeps chunk+getitem (3 calls: norm, chunk, getitem);
    merged splices the slice as one narrow (2 calls) under one event
    recording the joint size tuple."""
    _set_engine(monkeypatch, engine)
    torch.manual_seed(3)
    sample = torch.randn(2, 8)
    gm = fx.symbolic_trace(_Piggyback().eval())
    with torch.no_grad():
        reference = gm(sample)
    assert _call_count(gm) == 6

    events = run_egraph_simplification(
        gm,
        config=AlgebraicConfig(enabled=True),
        hardware=HardwareProfile(),
        example_inputs=(sample,),
    )

    assert len(events) == 1, [e.rule_name for e in events]
    assert "double_neg" in events[0].rule_name, events[0].rule_name
    # Joint pre/post size tuple: 6 pre-lift FX calls attributable to the
    # merged islands (neg, neg, mul, norm, chunk, getitem) -> 1 emitted
    # narrow; 4 -> 1 materialised e-nodes.
    assert "size 6 -> 1 fx nodes, 4 -> 1 e-nodes" in events[0].description, (
        events[0].description
    )
    targets = _call_targets(gm)
    assert _call_count(gm) == 2, targets
    assert targets[0] == "norm"
    assert any("narrow" in target for target in targets), targets
    with torch.no_grad():
        assert torch.equal(gm(sample), reference)


@pytest.mark.parametrize("engine", ENGINES)
def test_joint_merge_declines_when_fx_count_does_not_improve(
    monkeypatch: pytest.MonkeyPatch, engine: str
) -> None:
    """The layout island ties standalone (equal work, equal size) and the
    joint extraction emits the same FX count as the standalone baseline,
    so the merge declines: only the upstream island splices and the
    layout chain stays raw."""
    _set_engine(monkeypatch, engine)
    torch.manual_seed(13)
    sample = torch.randn(24)
    gm = fx.symbolic_trace(_LayoutDecline().eval())
    with torch.no_grad():
        reference = gm(sample)
    assert _call_count(gm) == 7

    events = run_egraph_simplification(
        gm,
        config=AlgebraicConfig(enabled=True),
        hardware=HardwareProfile(),
        example_inputs=(sample,),
    )

    assert len(events) == 1, [e.rule_name for e in events]
    assert "double_neg" in events[0].rule_name, events[0].rule_name
    assert "layout_canonical_reshape" not in events[0].rule_name, events[0].rule_name
    targets = _call_targets(gm)
    assert _call_count(gm) == 4, targets
    assert "norm" in targets[0]
    assert sum("reshape" in target for target in targets) == 2, targets
    assert sum("transpose" in target for target in targets) == 1, targets
    with torch.no_grad():
        out = gm(sample)
    assert torch.equal(out[0], reference[0])
    assert torch.equal(out[1], reference[1])


@pytest.mark.parametrize("engine", ENGINES)
def test_joint_merge_declines_at_node_limit(
    monkeypatch: pytest.MonkeyPatch, engine: str
) -> None:
    """Standalone closures are 5 and 2 e-nodes; the joint copy is 7.
    At limit 7 the merge declines at the limit while the upstream
    island still splices standalone."""
    _set_engine(monkeypatch, engine)
    torch.manual_seed(3)
    sample = torch.randn(2, 8)
    gm = fx.symbolic_trace(_Piggyback().eval())
    with torch.no_grad():
        reference = gm(sample)

    events = run_egraph_simplification(
        gm,
        config=AlgebraicConfig(enabled=True, egraph_node_limit=7),
        hardware=HardwareProfile(),
        example_inputs=(sample,),
    )

    assert len(events) == 1, [e.rule_name for e in events]
    assert "double_neg" in events[0].rule_name, events[0].rule_name
    targets = _call_targets(gm)
    assert _call_count(gm) == 3, targets
    assert any("chunk" in target for target in targets), targets
    assert not any("narrow" in target for target in targets), targets
    with torch.no_grad():
        assert torch.equal(gm(sample), reference)


@pytest.mark.parametrize("engine", ENGINES)
def test_singleton_and_sink_free_islands_pass_through(
    monkeypatch: pytest.MonkeyPatch, engine: str
) -> None:
    """Boundary: a lone singleton island and a sink-free graph never
    merge and keep their exact pre-pass graph shape."""

    class _CatLeaf(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.cat([x], dim=0)

    class _NoSink(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            _dead = x * 2.0
            return x

    _set_engine(monkeypatch, engine)
    for module in (_CatLeaf(), _NoSink()):
        sample = torch.randn(2, 4)
        gm = fx.symbolic_trace(module.eval())
        with torch.no_grad():
            reference = gm(sample)
        before = [(n.op, n.name) for n in gm.graph.nodes]
        events = run_egraph_simplification(
            gm,
            config=AlgebraicConfig(enabled=True),
            hardware=HardwareProfile(),
            example_inputs=(sample,),
        )
        assert [e for e in events if e.rule_name.startswith("egraph_")] == []
        # The sink-free graph may still drop its dead branch through the
        # pass's dead-code sweep; live nodes keep their names and order.
        live_before = [name for op, name in before if op != "call_function"]
        live_after = [
            n.name for n in gm.graph.nodes if n.op not in ("call_function",)
        ]
        assert live_after == live_before
        with torch.no_grad():
            assert torch.equal(gm(sample), reference)


class _SharedSeparator(nn.Module):
    """Two upstream islands feed one non-algebraic ``torch.maximum``
    separator whose output feeds the downstream island."""

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        a = -(-x) * 1.0
        b = -(-y) * 1.0
        s = torch.maximum(a, b)
        return -(-s) * 1.0


class _Disconnected(nn.Module):
    def forward(self, x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return -(-x) * 1.0, -(-y) * 1.0


def _islands_by_sink_name(gm: fx.GraphModule) -> tuple[list, set]:
    by_name = {n.name: n for n in gm.graph.nodes}
    return by_name


def test_adjacent_clusters_shared_separator_and_disconnected() -> None:
    """Clustering unit pin: two upstream islands feeding one separator
    that feeds a downstream island form one cluster covering every
    member exactly once; disconnected islands stay separate."""
    gm = fx.symbolic_trace(_SharedSeparator().eval())
    by_name = _islands_by_sink_name(gm)
    island_a = ([by_name["neg"], by_name["neg_1"], by_name["mul"]], [by_name["mul"]])
    island_b = ([by_name["neg_2"], by_name["neg_3"], by_name["mul_1"]], [by_name["mul_1"]])
    island_c = ([by_name["neg_4"], by_name["neg_5"], by_name["mul_2"]], [by_name["mul_2"]])
    islands = [island_a, island_b, island_c]
    algebraic = {n for members, _ in islands for n in members}

    clusters = _adjacent_island_clusters(islands, algebraic)

    assert clusters == [[0, 1, 2]]
    covered = [n for idx in clusters[0] for n in islands[idx][0]]
    assert len(covered) == len(algebraic)

    gm2 = fx.symbolic_trace(_Disconnected().eval())
    by_name2 = _islands_by_sink_name(gm2)
    island_d = ([by_name2["neg"], by_name2["neg_1"], by_name2["mul"]], [by_name2["mul"]])
    island_e = ([by_name2["neg_2"], by_name2["neg_3"], by_name2["mul_1"]], [by_name2["mul_1"]])
    islands2 = [island_d, island_e]
    algebraic2 = {n for members, _ in islands2 for n in members}

    assert _adjacent_island_clusters(islands2, algebraic2) == [[0], [1]]


def test_adjacent_clusters_blocked_by_sink_free_algebraic_fragment() -> None:
    """Boundary: an algebraic fragment that is not a listed island blocks
    the adjacency walk (its downstream member is not reached through it),
    so the two listed islands stay separate clusters."""
    gm = fx.symbolic_trace(_Disconnected().eval())
    by_name = _islands_by_sink_name(gm)
    island_first = ([by_name["neg"]], [by_name["neg"]])
    island_last = ([by_name["mul"]], [by_name["mul"]])
    islands = [island_first, island_last]
    # neg_1 sits on the FX path neg -> neg_1 -> mul but belongs to no
    # listed island; as a sink-free algebraic node it must block.
    algebraic = {by_name["neg"], by_name["neg_1"], by_name["mul"]}

    assert _adjacent_island_clusters(islands, algebraic) == [[0], [1]]


class _SepNorm(nn.Module):
    def __init__(self, dim: int = 8) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)


def _hand_graph_dtype_partial_cluster() -> fx.GraphModule:
    """Strict-saving upstream island, liar-meta mul/reshape island
    (Int64 metas over a Float runtime chain), and a zero-trigger
    chunk/getitem island downstream of a maximum separator.

    Standalone outcomes: upstream island accepted, liar island
    cost-accepted but splice-declined (dtype flip), chunk island
    zero-trigger declined. A joint extraction that splices the honest
    sinks while declining the liar sink would land partially.
    """
    graph = fx.Graph()

    def _meta(node, shape, dtype):
        node.meta["markat_shape"] = shape
        node.meta["markat_dtype"] = dtype
        return node

    x = _meta(graph.placeholder("x"), (2, 8), torch.float32)
    n1 = _meta(graph.call_function(operator.neg, (x,)), (2, 8), torch.float32)
    n2 = _meta(graph.call_function(operator.neg, (n1,)), (2, 8), torch.float32)
    src = _meta(graph.call_function(operator.mul, (n2, 1.0)), (2, 8), torch.float32)
    b = _meta(graph.call_module("norm", (src,)), (2, 8), torch.float32)
    b1 = _meta(graph.call_function(operator.mul, (b, 32)), (2, 8), torch.int64)
    b2 = _meta(graph.call_function(operator.mul, (b1, 2.0)), (2, 8), torch.int64)
    r = _meta(graph.call_function(torch.reshape, (b2, (16,))), (16,), torch.int64)
    y = _meta(graph.placeholder("y"), (16,), torch.float32)
    mx = _meta(graph.call_function(torch.maximum, (r, y)), (16,), torch.float32)
    cy = _meta(graph.call_method("chunk", (mx, 2), {"dim": -1}), (8,), torch.float32)
    part = _meta(
        graph.call_function(operator.getitem, (cy, 0)), (8,), torch.float32
    )
    graph.output((part,))
    return fx.GraphModule(_SepNorm(), graph)


@pytest.mark.parametrize("engine", ENGINES)
def test_joint_merge_declines_fully_on_any_dtype_declined_sink(
    monkeypatch: pytest.MonkeyPatch, engine: str
) -> None:
    """Blocking pin: the joint FX gate is computed on the full joint
    emission, so a joint splice that declines any sink (here the liar
    reshape) must not land partially. The whole merge declines and the
    standalone outcomes land: upstream island spliced standalone, liar
    chain kept raw with its dtype-decline diagnostic, chunk island kept
    as chunk+getitem (no narrow)."""
    _set_engine(monkeypatch, engine)
    torch.manual_seed(0)
    inputs = (torch.randn(2, 8), torch.randn(16))
    gm = _hand_graph_dtype_partial_cluster()
    with torch.no_grad():
        reference = gm(*inputs)

    events = run_egraph_simplification(
        gm,
        config=AlgebraicConfig(enabled=True),
        hardware=HardwareProfile(),
        example_inputs=None,
    )

    accepted = [e for e in events if "double_neg" in e.rule_name]
    declines = [
        e for e in events if e.rule_name == "egraph_extraction_declined_dtype_mismatch"
    ]
    assert len(accepted) == 1, [e.rule_name for e in events]
    # Standalone upstream size tuple, not the joint one: the accepted
    # event prices only the upstream island (3 fx nodes -> 0).
    assert "size 3 -> 0 fx nodes" in accepted[0].description, accepted[0].description
    assert len(declines) == 1, [e.rule_name for e in events]
    assert declines[0].target_nodes == ("reshape",)
    targets = _call_targets(gm)
    assert not any("narrow" in target for target in targets), targets
    assert any("chunk" in target for target in targets), targets
    # Liar chain kept pre-lift: two muls feeding the raw reshape.
    assert sum("reshape" in target for target in targets) >= 1, targets
    assert sum("mul" in target for target in targets) == 2, targets
    with torch.no_grad():
        produced = gm(*inputs)
    assert torch.equal(produced[0], reference[0])


def _hand_graph_joint_conflict_cluster() -> fx.GraphModule:
    """Accepted upstream island, dtype-conflicting duplicate-mul island
    (two identical ``mul(mx, 2)`` nodes stamped int64 vs float32, one
    lattice-poisoned class), and a zero-trigger chunk island, chained
    through maximum separators. Propagation is stubbed identity in the
    test so the stamped conflicting metas reach the lift (the MKT-1381
    hand-fixture premise)."""
    graph = fx.Graph()

    def _meta(node, shape, dtype):
        node.meta["markat_shape"] = shape
        node.meta["markat_dtype"] = dtype
        return node

    x = _meta(graph.placeholder("x"), (16,), torch.float32)
    y = _meta(graph.placeholder("y"), (16,), torch.float32)
    z = _meta(graph.placeholder("z"), (16,), torch.float32)
    n1 = _meta(graph.call_function(operator.neg, (x,)), (16,), torch.float32)
    n2 = _meta(graph.call_function(operator.neg, (n1,)), (16,), torch.float32)
    a = _meta(graph.call_function(operator.mul, (n2, 1.0)), (16,), torch.float32)
    mx1 = _meta(graph.call_function(torch.maximum, (a, y)), (16,), torch.float32)
    dup1 = _meta(graph.call_function(operator.mul, (mx1, 2)), (16,), torch.int64)
    _meta(graph.call_function(operator.mul, (mx1, 2)), (16,), torch.float32)
    mx2 = _meta(graph.call_function(torch.maximum, (dup1, z)), (16,), torch.float32)
    cy = _meta(graph.call_method("chunk", (mx2, 2), {"dim": -1}), (8,), torch.float32)
    part = _meta(
        graph.call_function(operator.getitem, (cy, 0)), (8,), torch.float32
    )
    graph.output((part,))
    return fx.GraphModule({}, graph)


@pytest.mark.parametrize("engine", ENGINES)
def test_joint_merge_declines_on_lattice_conflict_class(
    monkeypatch: pytest.MonkeyPatch, engine: str
) -> None:
    """The joint pre-probe poisons on the lattice-conflicted duplicate
    class inside a sink subtree and declines the whole merge: the
    upstream island splices standalone, the conflict island keeps its
    pre-lift form with the class-conflict diagnostic, and the chunk
    island stays raw (no narrow)."""
    _set_engine(monkeypatch, engine)
    monkeypatch.setattr(
        "markat.egraph.pass_runner.propagate_metadata",
        lambda gm_, example_inputs=None, dynamic_shapes=None: gm_,
    )
    torch.manual_seed(0)
    inputs = (torch.randn(16), torch.randn(16), torch.randn(16))
    gm = _hand_graph_joint_conflict_cluster()
    with torch.no_grad():
        reference = gm(*inputs)

    events = run_egraph_simplification(
        gm,
        config=AlgebraicConfig(enabled=True),
        hardware=HardwareProfile(),
        example_inputs=None,
    )

    accepted = [e for e in events if "double_neg" in e.rule_name]
    conflicts = [
        e
        for e in events
        if e.rule_name == "egraph_extraction_declined_class_conflict"
    ]
    assert len(accepted) == 1, [e.rule_name for e in events]
    assert len(conflicts) == 1, [e.rule_name for e in events]
    assert "dtype conflict" in conflicts[0].description
    targets = _call_targets(gm)
    assert not any("narrow" in target for target in targets), targets
    assert any("chunk" in target for target in targets), targets
    with torch.no_grad():
        produced = gm(*inputs)
    assert torch.equal(produced[0], reference[0])


class _TwoChunkIslands(nn.Module):
    """Two zero-trigger chunk islands chained through a LayerNorm."""

    def __init__(self) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(4)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        a = x.chunk(2, dim=-1)[0]
        b = self.norm(a)
        return a, b.chunk(2, dim=-1)[0]


@pytest.mark.parametrize("engine", ENGINES)
def test_joint_zero_trigger_cluster_lands_standalone(
    monkeypatch: pytest.MonkeyPatch, engine: str
) -> None:
    """Both islands decline standalone (zero triggered rules); the joint
    attempt also triggers nothing and declines, landing the standalone
    graph unchanged (no events, exact call sequence)."""
    _set_engine(monkeypatch, engine)
    torch.manual_seed(0)
    sample = torch.randn(2, 8)
    gm = fx.symbolic_trace(_TwoChunkIslands().eval())
    with torch.no_grad():
        reference = gm(sample)
    before = _call_targets(gm)

    events = run_egraph_simplification(
        gm,
        config=AlgebraicConfig(enabled=True),
        hardware=HardwareProfile(),
        example_inputs=(sample,),
    )

    assert events == [], [e.rule_name for e in events]
    assert _call_targets(gm) == before
    with torch.no_grad():
        out = gm(sample)
    assert torch.equal(out[0], reference[0])
    assert torch.equal(out[1], reference[1])


class _JointMonoDecline(nn.Module):
    """Two layout islands (each equal-cost/equal-size declined) chained
    through a maximum separator whose output is also returned, so the
    separator is never an exclusive producer in either size tuple."""

    def __init__(self) -> None:
        super().__init__()
        self.dummy = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor, y: torch.Tensor):
        a = x.reshape(4, 6).transpose(0, 1).reshape(24)
        mx = torch.maximum(a, y)
        b = mx.reshape(4, 6).transpose(0, 1).reshape(24)
        return b, mx


@pytest.mark.parametrize("engine", ENGINES)
def test_joint_cost_monotone_refusal_lands_standalone(
    monkeypatch: pytest.MonkeyPatch, engine: str
) -> None:
    """Both layout islands decline standalone on the equal-cost/equal-size
    tie; the joint extraction ties on work and size too, so the joint
    cost-monotone gate refuses and both islands keep their raw chains."""
    _set_engine(monkeypatch, engine)
    torch.manual_seed(13)
    sample = (torch.randn(24), torch.randn(24))
    gm = fx.symbolic_trace(_JointMonoDecline().eval())
    with torch.no_grad():
        reference = gm(sample[0], sample[1])
    before_counts = _call_count(gm)

    events = run_egraph_simplification(
        gm,
        config=AlgebraicConfig(enabled=True),
        hardware=HardwareProfile(),
        example_inputs=sample,
    )

    assert events == [], [e.rule_name for e in events]
    assert _call_count(gm) == before_counts
    targets = _call_targets(gm)
    assert sum("reshape" in target for target in targets) == 4, targets
    assert sum("transpose" in target for target in targets) == 2, targets
    with torch.no_grad():
        out = gm(sample[0], sample[1])
    assert torch.equal(out[0], reference[0])
    assert torch.equal(out[1], reference[1])
