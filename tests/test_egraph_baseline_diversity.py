# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Tests for structural diversity deduplication and guaranteed Option 0 baseline (MKT-1809)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from markat.egraph import _rs_bridge
from markat.egraph.core import ENode
from markat.egraph.extract import (
    MAX_EXACT_EXPANSIONS,
    Island,
    _Node,
    canonical_dag_hash,
    extract_pareto_k,
)

HAVE_RS = _rs_bridge.rust_extension_available()
if _rs_bridge.require_rust_extension() and not HAVE_RS:
    raise RuntimeError(
        "MARKAT_REQUIRE_RS is set but markat._egraph_rs is not importable."
    )


def _dominates(a: tuple[float, ...], b: tuple[float, ...]) -> bool:
    return all(x <= y for x, y in zip(a, b)) and any(x < y for x, y in zip(a, b))


def _make_island_with_enodes(
    num_classes: int,
    specs: list[tuple[int, ENode]],
    roots: list[int],
    *,
    shared: bool = False,
) -> Island:
    nodes = tuple(
        _Node(
            owner=owner,
            cost=0.0,
            refs=enode.args,
            children=tuple(sorted(set(enode.args))),
            enode=enode,
        )
        for owner, enode in specs
    )
    nodes_of = tuple(
        tuple(i for i, n in enumerate(nodes) if n.owner == c)
        for c in range(num_classes)
    )
    return Island(
        class_ids=tuple(range(num_classes)),
        nodes=nodes,
        nodes_of=nodes_of,
        roots=tuple(roots),
        shared=shared,
    )


def test_wrapper_validation_and_canonical_hash_mock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    island = _make_island_with_enodes(
        1,
        [(0, ENode("op", (), ("a",)))],
        [0],
    )
    costs = [(10.0, 10.0, 1.0, 0.0, 0.0)]

    with pytest.raises(ValueError, match="selection length"):
        canonical_dag_hash(island, [])

    with pytest.raises(ValueError, match="baseline_selection length"):
        extract_pareto_k(island, costs, max_k=2, baseline_selection=[])

    fake_backend = SimpleNamespace(canonical_dag_hash=lambda *args: 123456)
    assert canonical_dag_hash(island, [0], backend=fake_backend) == 123456

    monkeypatch.setattr(_rs_bridge, "_rs", None)
    with pytest.raises(RuntimeError, match="markat._egraph_rs is not installed"):
        canonical_dag_hash(island, [0])


def test_canonical_dag_hash_invariance_and_associativity() -> None:
    if not HAVE_RS:
        return

    # c0=const(1), c1=const(2), c2=const(3)
    # c3=add(c0, c1), c4=add(c1, c2)
    # c5 (root):
    #   n5: add(c3, c2) -> (1 + 2) + 3
    #   n6: add(c0, c4) -> 1 + (2 + 3)
    #   n7: sub(c3, c2) -> (1 + 2) - 3
    #   n8: sub(c2, c3) -> 3 - (1 + 2)
    island = _make_island_with_enodes(
        6,
        [
            (0, ENode("const", (), (1,))),
            (1, ENode("const", (), (2,))),
            (2, ENode("const", (), (3,))),
            (3, ENode("add", (0, 1), ())),
            (4, ENode("add", (1, 2), ())),
            (5, ENode("add", (3, 2), ())),
            (5, ENode("add", (0, 4), ())),
            (5, ENode("sub", (3, 2), ())),
            (5, ENode("sub", (2, 3), ())),
        ],
        [5],
    )
    h_left = canonical_dag_hash(island, (0, 1, 2, 3, None, 5))
    h_right = canonical_dag_hash(island, (0, 1, 2, None, 4, 6))
    assert h_left == h_right

    h_sub_lr = canonical_dag_hash(island, (0, 1, 2, 3, None, 7))
    h_sub_rl = canonical_dag_hash(island, (0, 1, 2, 3, None, 8))
    assert h_sub_lr != h_sub_rl
    assert h_sub_lr != h_left

    # Signed zero attrs remain distinct.
    zero_island = _make_island_with_enodes(
        1,
        [
            (0, ENode("const", (), (0.0,))),
            (0, ENode("const", (), (-0.0,))),
        ],
        [0],
    )
    assert canonical_dag_hash(zero_island, (0,)) != canonical_dag_hash(
        zero_island, (1,)
    )


def test_guaranteed_baseline_option_zero_even_when_strictly_dominated() -> None:
    if not HAVE_RS:
        return

    # n0 is the pre-saturation baseline DAG, strictly dominated on ALL 5 axes
    # by n2 and n3. n1 is a structurally isomorphic duplicate of n0.
    island = _make_island_with_enodes(
        1,
        [
            (0, ENode("conv_baseline", (), ("fp32",))),
            (0, ENode("conv_baseline", (), ("fp32",))),
            (0, ENode("conv_fused_low_flops", (), ("fp32",))),
            (0, ENode("conv_fused_low_mem", (), ("fp32",))),
        ],
        [0],
    )
    costs = [
        (500.0, 500.0, 10.0, 4.0, 0.0),  # n0: baseline (strictly dominated!)
        (250.0, 250.0, 5.0, 2.0, 0.0),   # n1: isomorphic duplicate of n0
        (20.0, 200.0, 1.0, 0.0, 0.0),    # n2: distinct pareto alternative
        (200.0, 20.0, 1.0, 0.0, 0.0),     # n3: distinct pareto alternative
    ]
    baseline = (0,)
    frontier = extract_pareto_k(
        island,
        costs,
        max_k=4,
        max_expansions=MAX_EXACT_EXPANSIONS,
        baseline_selection=baseline,
    )

    # Option 0 invariant: candidates[0] MUST be the baseline, even though n2 & n3 dominate it.
    assert frontier[0].selection == baseline
    assert frontier[0].cost_vec == costs[0]
    assert frontier[0].exact is True
    assert frontier[0].expansions == 0
    assert _dominates(frontier[1].cost_vec, frontier[0].cost_vec)

    # Isomorphic duplicate n1 must be deduplicated, leaving only n2 and n3 in 1..K-1.
    assert len(frontier) == 3
    hashes = [canonical_dag_hash(island, c.selection) for c in frontier]
    assert len(set(hashes)) == len(frontier)
    assert {c.selection[0] for c in frontier[1:]} == {2, 3}


def test_associative_deduplication_before_max_k_and_rs_validation() -> None:
    if not HAVE_RS:
        return

    # Root class 5 has:
    #   n5: add(c3, c2) -> baseline ((1+2)+3)
    #   n6: add(c0, c4) -> associative re-parenthesization (1+(2+3)) with different CostVec
    #   n7: fused_add3(c0, c1, c2) -> genuinely distinct op
    island = _make_island_with_enodes(
        6,
        [
            (0, ENode("const", (), (1,))),
            (1, ENode("const", (), (2,))),
            (2, ENode("const", (), (3,))),
            (3, ENode("add", (0, 1), ())),
            (4, ENode("add", (1, 2), ())),
            (5, ENode("add", (3, 2), ())),
            (5, ENode("add", (0, 4), ())),
            (5, ENode("fused_add3", (0, 1, 2), ())),
        ],
        [5],
    )
    costs = [
        (1.0, 4.0, 1.0, 0.0, 4.0),
        (1.0, 4.0, 1.0, 0.0, 4.0),
        (1.0, 4.0, 1.0, 0.0, 4.0),
        (10.0, 20.0, 1.0, 0.0, 20.0),
        (20.0, 10.0, 1.0, 0.0, 10.0),
        (100.0, 100.0, 2.0, 0.0, 100.0),
        (5.0, 50.0, 1.0, 0.0, 50.0),
        (50.0, 5.0, 1.0, 0.0, 5.0),
    ]
    baseline = (0, 1, 2, 3, None, 5)
    frontier = extract_pareto_k(
        island,
        costs,
        max_k=2,
        max_expansions=MAX_EXACT_EXPANSIONS,
        baseline_selection=baseline,
    )
    # n6 hashes identically to baseline n5 via associative flattening, so n7
    # takes slot 1 rather than n6 wasting the max_k=2 budget.
    assert len(frontier) == 2
    assert frontier[0].selection == baseline
    assert frontier[1].selection[5] == 7

    # max_k = 1 pins only baseline.
    k1 = extract_pareto_k(
        island,
        costs,
        max_k=1,
        max_expansions=MAX_EXACT_EXPANSIONS,
        baseline_selection=baseline,
    )
    assert len(k1) == 1
    assert k1[0].selection == baseline

    # Rust FFI validation errors for invalid baseline_selection / node_ops / selection.
    with pytest.raises(ValueError, match="selection length"):
        _rs_bridge._rs.canonical_dag_hash(1, [0], [[]], [[]], [0], [], None)
    with pytest.raises(ValueError, match="baseline_selection length"):
        _rs_bridge._rs.extract_pareto_k(
            1, [0], [(1.0, 1.0, 1.0, 0.0, 0.0)], [[]], [[]], [0], 2, 10, None, [], None
        )
    with pytest.raises(ValueError, match="invalid node index"):
        _rs_bridge._rs.extract_pareto_k(
            1, [0], [(1.0, 1.0, 1.0, 0.0, 0.0)], [[]], [[]], [0], 2, 10, None, [9], None
        )
    with pytest.raises(ValueError, match="node_ops length"):
        _rs_bridge._rs.extract_pareto_k(
            1, [0], [(1.0, 1.0, 1.0, 0.0, 0.0)], [[]], [[]], [0], 2, 10, None, None, []
        )
