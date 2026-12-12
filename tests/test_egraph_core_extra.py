"""Additional E-Graph core tests: metadata merge, rebuild constness, limits, and matching."""

from __future__ import annotations

import pytest
import torch

from markat.egraph.core import (
    ClassMeta,
    EClass,
    EGraph,
    ENode,
    PatOp,
    PatVar,
    Pattern,
    RewriteRule,
)
from markat.egraph.rules import build_standard_rules


def _leaf(eg: EGraph, name: str, const: bool = False) -> int:
    return eg.add(
        ENode("leaf", (), (name,)),
        ClassMeta(shape=(2, 2), dtype=torch.float32, is_const=const),
    )


def test_add_existing_node_without_meta_keeps_class() -> None:
    eg = EGraph()
    node = ENode("leaf", (), ("x",))
    first = eg.add(node, ClassMeta(shape=(2, 2)))
    second = eg.add(node)
    assert first == second
    assert eg.num_nodes == 1


def test_enode_equality_contract_and_signed_zero_separation() -> None:
    # ENode equality backs hashconsing, so its contract is behavioral:
    # reflexive (same object), equal for distinct identical nodes, and
    # unequal -- never an error -- against non-ENode values.
    node = ENode("scalar", (), (0.0,))
    same = ENode("scalar", (), (0.0,))
    assert node == node
    assert node == same
    assert hash(node) == hash(same)
    assert node != "scalar"
    assert node != 0
    assert node != object()

    # MKT-1306: +0.0 and -0.0 scalar nodes are different nodes (plain
    # float equality would hashcons them together), as are int-zero and
    # float-zero attributes, including inside nested tuple attributes.
    neg_zero = ENode("scalar", (), (-0.0,))
    assert neg_zero != node
    assert ENode("scalar", (), (0,)) != node
    assert ENode("scalar", (), ((-0.0,),)) != ENode("scalar", (), ((0.0,),))
    registry = {node: "pos"}
    assert neg_zero not in registry
    assert registry[same] == "pos"

    # The engine observes the same separation through its public API.
    eg = EGraph()
    first = eg.add(node)
    assert eg.add(node) == first
    assert eg.add(neg_zero) != first
    assert eg.num_nodes == 2


def test_rebuild_restores_constness_after_merges() -> None:
    eg = EGraph()
    x = _leaf(eg, "x")
    y = _leaf(eg, "y")
    add = eg.add(ENode("add", (x, y)), ClassMeta(shape=(2, 2), is_const=False))
    assert not eg.classes[eg.find(add)].meta.is_const

    cx = eg.add(ENode("leaf", (), ("cx",)), ClassMeta(shape=(2, 2), is_const=True))
    cy = eg.add(ENode("leaf", (), ("cy",)), ClassMeta(shape=(2, 2), is_const=True))
    eg.merge(x, cx)
    eg.merge(y, cy)
    eg.rebuild()
    assert eg.classes[eg.find(add)].meta.is_const is True


def test_match_unknown_pattern_returns_empty() -> None:
    eg = EGraph()
    x = _leaf(eg, "x")
    assert eg._match_pattern_in_class(Pattern(), x, {}) == []


def test_saturate_zero_iterations_and_node_limit() -> None:
    eg = EGraph()
    x = _leaf(eg, "x")
    c = eg.add(ENode("scalar", (), (2.0,)), ClassMeta(shape=(), is_const=True, scalar_val=2.0))
    div = eg.add(ENode("div", (x, c)), ClassMeta(shape=(2, 2), dtype=torch.float32))

    assert eg.saturate(build_standard_rules(), max_iterations=0) == []
    assert eg.find(div) == eg.find(div)

    rules = [r for r in build_standard_rules() if r.name == "div_const_to_mul_recip"]
    triggered = eg.saturate(rules, max_iterations=3, node_limit=4)
    assert triggered == ["div_const_to_mul_recip"]


def test_merge_same_class_is_an_identity() -> None:
    """Merging a class with itself returns the same representative."""
    eg = EGraph()
    x = _leaf(eg, "x")
    assert eg.merge(x, x) == x
    assert eg.find(x) == x


def test_rebuild_skips_worklist_entries_without_a_class() -> None:
    """The worklist may outlive a class; rebuild must not resurrect it."""
    eg = EGraph()
    x = _leaf(eg, "x")
    # A worklist entry is only meaningful while its class exists. Simulate the
    # stale entry left behind when a class was removed before the rebuild.
    eg._worklist.append(x)
    eg.classes.pop(x)

    eg.rebuild()
    assert eg.classes == {}


def test_rebuild_merges_congruent_parents() -> None:
    """Parents that canonicalise to the same node become one equivalence class."""
    eg = EGraph()
    x = _leaf(eg, "x")
    y = _leaf(eg, "y")
    z = _leaf(eg, "z")
    left = eg.add(ENode("add", (x, z)), ClassMeta(shape=(2, 2)))
    right = eg.add(ENode("add", (y, z)), ClassMeta(shape=(2, 2)))
    assert eg.find(left) != eg.find(right)

    eg.merge(x, y)
    eg.rebuild()
    assert eg.find(left) == eg.find(right)


def test_ematch_ignores_stale_non_root_class_entries() -> None:
    """Only representative classes are matched, even if a stale key remains."""
    eg = EGraph()
    x = _leaf(eg, "x")
    y = _leaf(eg, "y")
    z = _leaf(eg, "z")
    root = eg.merge(x, y)
    stale = y if root == x else x
    eg.classes[stale] = EClass(id=stale, nodes=set(), meta=ClassMeta())

    matches = eg.ematch(PatVar("v"))
    assert len(matches) == 2
    assert {eg.find(cid) for cid, _ in matches} == {root, z}
    assert all(cid == eg.find(cid) for cid, _ in matches)


def test_extract_best_ignores_stale_non_root_class_entries() -> None:
    """DP extraction visits each representative class exactly once."""
    eg = EGraph()
    x = _leaf(eg, "x")
    y = _leaf(eg, "y")
    root = eg.merge(x, y)
    stale = y if root == x else x
    eg.classes[stale] = EClass(id=stale, nodes=set(), meta=ClassMeta())

    best = eg.extract_best(lambda enode, graph: 1.0, budget_seconds=1.0)
    assert set(best) == {root}


def test_saturate_stops_when_pending_merges_become_noops() -> None:
    """If a rule applies its own merge, the pending list must not loop forever.

    The standard rules never merge inside ``apply_fn``; a pluggable rule may.
    When every pending pair is already equivalent by the time the merge pass
    runs, ``saturate`` must stop instead of reporting a phantom rewrite.
    """
    eg = EGraph()
    a = _leaf(eg, "a")
    b = _leaf(eg, "b")
    c = _leaf(eg, "c")
    target = _leaf(eg, "target")
    eg.add(ENode("add", (a, b)), ClassMeta(shape=(2, 2)))
    eg.add(ENode("add", (a, c)), ClassMeta(shape=(2, 2)))

    first: dict[str, int] = {}

    def _apply_with_side_effect(
        graph: EGraph, cid: int, subst: dict[str, int]
    ) -> int | None:
        if "cid" not in first:
            first["cid"] = cid
            return target
        # Merge the first pending pair ourselves before the merge pass runs.
        graph.merge(first["cid"], target)
        return cid

    rule = RewriteRule(
        name="side_effect",
        lhs=PatOp("add", (PatVar("x"), PatVar("y"))),
        apply_fn=_apply_with_side_effect,
    )
    assert eg.saturate([rule], max_iterations=3) == []
    assert eg.find(first["cid"]) == eg.find(target)


def test_class_nodes_iterate_in_insertion_order() -> None:
    """E-node iteration is insertion order, not hash or sorted order."""
    eg = EGraph()
    x = _leaf(eg, "x")
    first = eg.add(ENode("neg", (x,)), ClassMeta(shape=(2, 2)))
    second = eg.add(ENode("contiguous", (x,)), ClassMeta(shape=(2, 2)))
    third = eg.add(ENode("add", (x, x)), ClassMeta(shape=(2, 2)))
    survivor = eg.merge(first, second)
    eg.merge(survivor, third)
    eg.rebuild()
    ops = [node.op for node in eg.classes[eg.find(survivor)].nodes]
    assert ops == ["neg", "contiguous", "add"]


def test_add_copies_metadata_instead_of_aliasing_it() -> None:
    """A class owns its metadata; passing another class's meta must copy it."""
    eg = EGraph()
    x = _leaf(eg, "x")
    source = eg.add(ENode("neg", (x,)), ClassMeta(shape=(2, 2), scalar_val=None))
    meta = eg.classes[source].meta
    contiguous = eg.add(ENode("contiguous", (x,)), meta)
    eg.classes[source].meta.scalar_val = 5.0
    assert eg.classes[eg.find(contiguous)].meta.scalar_val is None


def test_deep_double_neg_chain_freezes_a_bounded_snapshot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Freezing a match must snapshot O(1) classes, not O(chain depth).

    ``double_neg`` matches once per nested ``neg`` pair. Walking the transitive
    e-node closure for every match made this workload O(depth**2); this guard
    fails if that walk comes back. The observable is deterministic: every
    ``freeze_match`` call eagerly snapshots exactly the matched class plus the
    substitution classes (two on this chain), never the closure. On the
    development host the 1,200-deep chain measured 15.4 ms after the lazy
    snapshot fix and 810.9 ms with the restored closure walk; the snapshot-size
    pin below fails on that regression without consulting a clock.
    """
    import markat.egraph.rules as rules_module

    eg = EGraph()
    cid = _leaf(eg, "x")
    for _ in range(1_200):
        cid = eg.add(ENode("neg", (cid,)), ClassMeta(shape=(2, 2), dtype=torch.float32))

    rule = [r for r in build_standard_rules() if r.name == "double_neg"]
    real_freeze = rules_module.freeze_match
    snapshot_sizes: list[tuple[int, int]] = []

    def sized_freeze(graph: EGraph, matched_cid: int, subst: dict[str, int]) -> object:
        view = real_freeze(graph, matched_cid, subst)
        snapshot_sizes.append((len(view._metas), len(subst)))  # type: ignore[attr-defined]
        return view

    monkeypatch.setattr(rules_module, "freeze_match", sized_freeze)
    triggered = eg.saturate(rule, max_iterations=8)

    assert triggered == ["double_neg"]
    assert snapshot_sizes, "double_neg must freeze a match per application"
    # The eager snapshot is the matched class plus the substitution classes --
    # here two, never the 1,200-class transitive e-node closure.
    assert max(size for size, _ in snapshot_sizes) <= 1 + max(
        subst_size for _, subst_size in snapshot_sizes
    )
