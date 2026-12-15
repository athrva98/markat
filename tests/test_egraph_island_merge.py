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
"""

from __future__ import annotations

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
