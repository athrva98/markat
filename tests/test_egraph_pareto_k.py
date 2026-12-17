# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Unit and parity tests for the Pareto K-frontier DAG extractor (MKT-1808)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from markat.egraph import _rs_bridge
from markat.egraph.core import ENode
from markat.egraph.extract import (
    MAX_EXACT_EXPANSIONS,
    Island,
    ParetoCandidate,
    _Node,
    extract_pareto_k,
)

HAVE_RS = _rs_bridge.rust_extension_available()
if _rs_bridge.require_rust_extension() and not HAVE_RS:
    raise RuntimeError(
        "MARKAT_REQUIRE_RS is set but markat._egraph_rs is not importable."
    )


def _dominates(a: tuple[float, ...], b: tuple[float, ...]) -> bool:
    return all(x <= y for x, y in zip(a, b)) and any(x < y for x, y in zip(a, b))


def _make_island(
    num_classes: int,
    specs: list[tuple[int, tuple[int, ...]]],
    roots: list[int],
    *,
    shared: bool = False,
) -> Island:
    nodes = tuple(
        _Node(
            owner=owner,
            cost=0.0,
            refs=children,
            children=tuple(sorted(set(children))),
            enode=ENode("op", children, (idx,)),
        )
        for idx, (owner, children) in enumerate(specs)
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


def _is_acyclic(island: Island, selection: tuple[int | None, ...]) -> bool:
    state = [0] * island.num_classes

    def dfs(c: int) -> bool:
        if state[c] == 1:
            return False
        if state[c] == 2:
            return True
        state[c] = 1
        chosen = selection[c]
        if chosen is not None:
            for child in island.nodes[chosen].children:
                if not dfs(child):
                    return False
        state[c] = 2
        return True

    return all(dfs(r) for r in island.roots if selection[r] is not None)


def test_wrapper_validation_and_mock_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    island = _make_island(1, [(0, ()), (0, ())], [0])
    costs = [(10.0, 20.0, 1.0, 0.0, 0.0), (20.0, 10.0, 1.0, 0.0, 0.0)]

    with pytest.raises(ValueError, match="does not match island nodes"):
        extract_pareto_k(island, costs[:1], max_k=2)

    with pytest.raises(ValueError, match="non-negative"):
        extract_pareto_k(island, costs, max_k=-1)

    with pytest.raises(ValueError, match="non-negative"):
        extract_pareto_k(island, costs, max_k=2, max_expansions=-1)

    monkeypatch.setattr(_rs_bridge, "_rs", None)
    with pytest.raises(RuntimeError, match="markat._egraph_rs is not installed"):
        extract_pareto_k(island, costs, max_k=2)

    fake_backend = SimpleNamespace(
        extract_pareto_k=lambda *args: [
            ([0], (10.0, 20.0, 1.0, 0.0, 64.0), True, 1),
            ([1], (20.0, 10.0, 1.0, 0.0, 32.0), True, 2),
        ]
    )
    out = extract_pareto_k(
        island,
        costs,
        max_k=4,
        max_expansions=100,
        class_bytes=[64.0],
        backend=fake_backend,
    )
    assert out == [
        ParetoCandidate((0,), (10.0, 20.0, 1.0, 0.0, 64.0), True, 1),
        ParetoCandidate((1,), (20.0, 10.0, 1.0, 0.0, 32.0), True, 2),
    ]


def test_pareto_k_dominance_pruning_and_non_convex_frontier() -> None:
    if not HAVE_RS:
        return
    # Node 0: low flops, high mem
    # Node 1: non-convex middle tradeoff (discovered by Chebyshev)
    # Node 2: high flops, low mem
    # Node 3: strictly dominated by node 0
    island = _make_island(1, [(0, ()), (0, ()), (0, ()), (0, ())], [0])
    costs = [
        (0.0, 100.0, 1.0, 0.0, 0.0),
        (60.0, 60.0, 1.0, 0.0, 0.0),
        (100.0, 0.0, 1.0, 0.0, 0.0),
        (10.0, 120.0, 2.0, 0.0, 0.0),
    ]
    frontier = extract_pareto_k(island, costs, max_k=4, max_expansions=MAX_EXACT_EXPANSIONS)
    assert 1 <= len(frontier) <= 4
    assert len(frontier) == 3
    selected = {c.selection[0] for c in frontier}
    assert selected == {0, 1, 2}
    for i, a in enumerate(frontier):
        assert _is_acyclic(island, a.selection)
        for j, b in enumerate(frontier):
            if i != j:
                assert not _dominates(a.cost_vec, b.cost_vec)


def test_pareto_k_shared_dag_peak_memory_and_parity() -> None:
    if not HAVE_RS:
        return
    # Shared class 0 (large activation) vs class 1 (small activation), root class 2.
    island = _make_island(
        3,
        [(0, ()), (1, ()), (2, (0,)), (2, (1,))],
        [2],
        shared=True,
    )
    costs = [
        (10.0, 10.0, 1.0, 0.0, 1024.0),
        (200.0, 200.0, 2.0, 1.0, 64.0),
        (10.0, 10.0, 1.0, 0.0, 1152.0),
        (50.0, 50.0, 1.0, 0.0, 192.0),
    ]
    class_bytes = [1024.0, 64.0, 128.0]
    frontier = extract_pareto_k(
        island,
        costs,
        max_k=4,
        max_expansions=MAX_EXACT_EXPANSIONS,
        class_bytes=class_bytes,
    )
    assert len(frontier) == 2
    assert all(_is_acyclic(island, c.selection) for c in frontier)
    peaks = {c.cost_vec[4] for c in frontier}
    assert peaks == {1152.0, 192.0}

    # Determinism check
    again = extract_pareto_k(
        island,
        costs,
        max_k=4,
        max_expansions=MAX_EXACT_EXPANSIONS,
        class_bytes=class_bytes,
    )
    assert frontier == again

    # Parity on single-objective flops-only island with extract_dag
    scalar_costs = [c[0] for c in costs]
    sel, *_ = _rs_bridge._rs.extract_dag(
        island.num_classes,
        [n.owner for n in island.nodes],
        scalar_costs,
        [list(n.children) for n in island.nodes],
        [list(n.refs) for n in island.nodes],
        list(island.roots),
        500,
        MAX_EXACT_EXPANSIONS,
    )
    assert tuple(sel) in {c.selection for c in frontier}


def test_pareto_k_budget_and_boundary_inputs() -> None:
    if not HAVE_RS:
        return
    empty = _make_island(0, [], [])
    assert extract_pareto_k(empty, [], max_k=0) == []
    empty_one = extract_pareto_k(empty, [], max_k=3)
    assert len(empty_one) == 1
    assert empty_one[0].cost_vec == (0.0, 0.0, 0.0, 0.0, 0.0)

    island = _make_island(1, [(0, ()), (0, ())], [0])
    costs = [(10.0, 100.0, 1.0, 0.0, 0.0), (100.0, 10.0, 1.0, 0.0, 0.0)]
    zero_exp = extract_pareto_k(island, costs, max_k=4, max_expansions=0)
    assert len(zero_exp) == 1
    assert _is_acyclic(island, zero_exp[0].selection)

    one_k = extract_pareto_k(island, costs, max_k=1)
    assert len(one_k) == 1

    with pytest.raises(ValueError, match="equal length"):
        _rs_bridge._rs.extract_pareto_k(
            1, [0], [], [[]], [[]], [0], 2, 10, None
        )
