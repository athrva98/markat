"""Additional E-Graph core tests: metadata merge, rebuild constness, limits, and matching."""

from __future__ import annotations

import torch

from markat.egraph.core import ClassMeta, EGraph, ENode, Pattern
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
