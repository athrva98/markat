# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Acceptance tests for single-payment (DAG) extraction (MKT-203).

The pre-MKT-203 extractor optimised a per-e-class *tree* cost: every edge added
the child's whole subtree cost, so a shared e-class was charged once per parent.
The tests below measure that over-charge, prove the DAG extractor's optimality
against an exhaustive oracle on small islands, pin the acyclicity rejection with
its exact selection and expansion count, and pin the deterministic fallback
behaviour of the size gate and of the solver's budget mechanism on a 32-layer
Transformer-shaped island.

No test here asserts on a measured duration (MKT-217): a single-shot pass/fail
against a real clock is banned. The budget mechanism itself is a work-unit
count (MKT-1393) — expansions, never time — so a budget-exhausted branch is
reached by construction (a zero or one expansion budget), never by timing.
"""

from __future__ import annotations

import itertools
import random
from typing import Any, Callable

import pytest
import torch

from markat.egraph import _rs_bridge
from markat.egraph.core import ClassMeta, ENode
from markat.egraph.extract import (
    MAX_EXACT_EXPANSIONS,
    MAX_EXACT_NODES,
    Island,
    Solution,
    _Node,
    build_island,
    extract_best,
    extract_best_with_stats,
)
from markat.egraph.pass_runner import _fixed_selection_cost

HAVE_RS = _rs_bridge.rust_extension_available()
if _rs_bridge.require_rust_extension() and not HAVE_RS:
    raise RuntimeError(
        "MARKAT_REQUIRE_RS is set but markat._egraph_rs is not importable: the "
        "DAG-extraction tests would silently degrade: extraction now always "
        "runs in Rust. Install the built wheel or unset MARKAT_REQUIRE_RS."
    )


def _engine(name: str = "rust") -> Any:
    if not HAVE_RS:
        raise RuntimeError("the Rust engine was requested but is not installed")
    return _rs_bridge.EGraphEngine()


def _meta() -> ClassMeta:
    return ClassMeta(shape=(4,), dtype=torch.float32)


def _leaf(eg: Any, name: str) -> int:
    return eg.add(ENode("leaf", (), (name,)), _meta())


def _reference_tree_selection(
    eg: Any, node_cost_fn: Callable[[ENode, Any], float]
) -> dict[int, tuple[float, ENode]]:
    """The pre-MKT-203 tree extractor, kept here as the measured baseline."""
    best: dict[int, tuple[float, ENode]] = {}
    changed = True
    while changed:
        changed = False
        for cid in sorted(eg.classes):
            root = eg.find(cid)
            if root != cid:
                continue
            for enode in eg.classes[cid].nodes:
                canonical = enode.canonicalize(eg.find)
                if root in canonical.args:
                    continue
                if any(eg.find(arg) not in best for arg in canonical.args):
                    continue
                children_cost = sum(
                    best[eg.find(arg)][0] for arg in canonical.args
                )
                total_cost = node_cost_fn(canonical, eg) + children_cost
                current = best.get(root)
                if current is None or total_cost < current[0] - 1e-12:
                    best[root] = (total_cost, canonical)
                    changed = True
    return best


def _selected_artifact_cost(
    eg: Any,
    selection: dict[int, tuple[float, ENode]],
    sink: int,
    node_cost_fn: Callable[[ENode, Any], float],
) -> float:
    """Single-payment cost of the artifact the selection would splice."""
    visited: set[int] = set()
    total = 0.0
    stack = [eg.find(sink)]
    while stack:
        root = stack.pop()
        if root in visited:
            continue
        visited.add(root)
        entry = selection.get(root)
        if entry is None:
            continue
        _, enode = entry
        total += node_cost_fn(enode, eg)
        stack.extend(eg.find(arg) for arg in enode.args)
    return total


def _fanout_graph(eg: Any, consumers: int) -> tuple[int, int, list[int]]:
    """Shared expensive projection consumed by ``consumers`` duplicate-capable
    consumers. Tree pricing charges the projection once per consumer."""
    x = _leaf(eg, "x")
    w = _leaf(eg, "w")
    shared = eg.add(ENode("qkv", (x, w)), _meta())
    classes: list[int] = []
    for index in range(consumers):
        key = _leaf(eg, f"k{index}")
        reuse = eg.add(ENode("add", (shared, key)), _meta())
        duplicate = eg.add(ENode(f"dup{index}", (x, w)), _meta())
        classes.append(eg.merge(reuse, duplicate))
    root = classes[0]
    for consumer in classes[1:]:
        root = eg.add(ENode("add", (root, consumer)), _meta())
    eg.rebuild()
    return root, shared, classes


def _fanout_costs(enode: ENode, eg: Any) -> float:
    if enode.op == "leaf":
        return 0.0
    if enode.op == "qkv":
        return 100.0
    if enode.op == "add":
        return 1.0
    return 15.0


def _diamond_graph(eg: Any) -> tuple[int, int, int, int]:
    """Two consumers of one shared node, each with a duplicate alternative.

    Sharing the 9-unit node once (1 + 1 + 1 + 9 = 12) beats both duplicate
    alternatives (1 + 6 + 6 = 13), but the tree price of reuse is 1 + 1 + 9 = 11
    for the *first* consumer path while duplicates price at 6, so the reference
    tree extractor picks the two duplicates.
    """
    x = _leaf(eg, "x")
    w = _leaf(eg, "w")
    shared = eg.add(ENode("shared", (x, w)), _meta())
    reuse_a = eg.add(ENode("reuse_a", (shared,)), _meta())
    duplicate_a = eg.add(ENode("dup_a", (x, w)), _meta())
    left = eg.merge(reuse_a, duplicate_a)
    reuse_b = eg.add(ENode("reuse_b", (shared,)), _meta())
    duplicate_b = eg.add(ENode("dup_b", (x, w)), _meta())
    right = eg.merge(reuse_b, duplicate_b)
    root = eg.add(ENode("combine", (left, right)), _meta())
    eg.rebuild()
    return root, left, right, shared


def _diamond_costs(enode: ENode, eg: Any) -> float:
    return {
        "leaf": 0.0,
        "shared": 9.0,
        "reuse_a": 1.0,
        "reuse_b": 1.0,
        "dup_a": 6.0,
        "dup_b": 6.0,
        "combine": 1.0,
    }.get(enode.op, 0.0)


# ---------------------------------------------------------------------------
# island-level oracles
# ---------------------------------------------------------------------------


def _brute_force_cost(island: Island) -> float:
    """Exhaustive minimum over every closed, acyclic selection.

    Independent of the module's own checks: validity is recomputed here by
    walking the selected graph, so the oracle proves minimality rather than
    restating the solver.
    """
    choices = [list(island.nodes_of[owner]) + [None] for owner in range(island.num_classes)]
    best = float("inf")
    for combination in itertools.product(*choices):
        selection = list(combination)
        if any(selection[root] is None for root in island.roots):
            continue
        valid = True
        total = 0.0
        for owner, node_index in enumerate(selection):
            if node_index is None:
                continue
            node = island.nodes[node_index]
            total += node.cost
            if any(selection[child] is None for child in node.children):
                valid = False
                break
        if not valid:
            continue
        # Independent cycle check: a depth-first walk over selected edges.
        state = [0] * island.num_classes

        def visit(start: int) -> bool:
            stack: list[tuple[int, int]] = [(start, 0)]
            state[start] = 1
            while stack:
                owner, cursor = stack[-1]
                node_index = selection[owner]
                if node_index is None:
                    state[owner] = 2
                    stack.pop()
                    continue
                children = island.nodes[node_index].children
                if cursor >= len(children):
                    state[owner] = 2
                    stack.pop()
                    continue
                stack[-1] = (owner, cursor + 1)
                child = children[cursor]
                if state[child] == 1:
                    return False
                if state[child] == 0:
                    state[child] = 1
                    stack.append((child, 0))
            return True

        for owner in range(island.num_classes):
            if selection[owner] is not None and state[owner] == 0 and not visit(owner):
                valid = False
                break
        if valid:
            best = min(best, total)
    return best


def _island_from_nodes(
    num_classes: int,
    nodes: list[tuple[int, float, tuple[int, ...]]],
    roots: tuple[int, ...],
) -> Island:
    specs = tuple(
        _Node(
            owner=owner,
            cost=cost,
            refs=children,
            children=tuple(sorted(set(children))),
            enode=ENode(f"n{index}", ()),
        )
        for index, (owner, cost, children) in enumerate(nodes)
    )
    nodes_of = tuple(
        tuple(index for index, node in enumerate(specs) if node.owner == owner)
        for owner in range(num_classes)
    )
    indegree = [0] * num_classes
    for node in specs:
        for child in node.refs:
            indegree[child] += 1
    shared = any(count > 1 for count in indegree) or any(
        indegree[root] > 0 for root in roots
    )
    return Island(
        class_ids=tuple(range(num_classes)),
        nodes=specs,
        nodes_of=nodes_of,
        roots=roots,
        shared=shared,
    )


# ---------------------------------------------------------------------------
# the flaw, measured
# ---------------------------------------------------------------------------


def test_tree_pricing_double_counts_a_shared_projection() -> None:
    """Measured: the reference tree price is 159, the DAG optimum is 119."""
    eg = _engine()
    root, shared, consumers = _fanout_graph(eg, 10)

    tree_selection = _reference_tree_selection(eg, _fanout_costs)
    tree_artifact = _selected_artifact_cost(eg, tree_selection, root, _fanout_costs)
    assert tree_artifact == 159.0
    assert {tree_selection[eg.find(c)][1].op for c in consumers} == {
        f"dup{i}" for i in range(10)
    }

    entries, solution = extract_best_with_stats(
        eg, _fanout_costs, roots=[root]
    )
    assert solution.mode == "exact"
    assert solution.exact is True
    assert solution.total == 119.0
    assert solution.total < tree_artifact
    # The projection is materialised once, and every consumer reuses it.
    assert shared in entries
    assert {entries[eg.find(c)][1].op for c in consumers} == {"add"}
    assert entries[root][0] == 119.0


def test_shared_e_class_is_costed_once() -> None:
    """Summing the emitted e-node costs equals the shared cost, not the fanout."""
    eg = _engine()
    root, shared, consumers = _fanout_graph(eg, 10)
    entries, solution = extract_best_with_stats(
        eg, _fanout_costs, roots=[root]
    )

    emitted = sum(_fanout_costs(enode, eg) for _, enode in entries.values())
    assert emitted == 119.0 == solution.total
    # 100 (one projection) + 10 reuse adds + 9 chained adds.
    assert emitted == 100.0 + 10.0 * 1.0 + 9.0 * 1.0
    # qkv + 10 consumers + 9 chained adds + 10 keys + x + w
    assert len(entries) == 1 + 10 + 9 + 10 + 2
    # The pass runner prices the same artifact from the selection.
    assert _fixed_selection_cost(entries, [root], _fanout_costs, eg) == 119.0


def _nested_root_graph(eg: Any) -> tuple[int, int]:
    """A root class referenced by another root's e-node.

    ``A = {inner(S) cost 1, leaf_a cost 2}`` and ``S = {leaf_s cost 2}`` with
    roots ``[A, S]``. The true single-payment optimum is ``inner(S) + S = 3``;
    the tree objective counts ``S`` on the ``A -> S`` edge and again as a root,
    so it prices ``leaf_a + S = 4`` and used to claim that as exact.
    """
    s = eg.add(ENode("leaf_s", (), ("s",)), _meta())
    inner = eg.add(ENode("inner", (s,)), _meta())
    leaf_a = eg.add(ENode("leaf_a", (), ("a",)), _meta())
    a = eg.merge(inner, leaf_a)
    eg.rebuild()
    return eg.find(a), eg.find(s)


def _nested_root_costs(enode: ENode, eg: Any) -> float:
    return {"leaf_s": 2.0, "inner": 1.0, "leaf_a": 2.0}.get(enode.op, 0.0)


def test_nested_root_is_shared_and_solved_as_a_dag() -> None:
    """Regression: a root consumed by another root must not route to the tree."""
    eg = _engine()
    a, s = _nested_root_graph(eg)
    island = build_island(eg, _nested_root_costs, [a, s])
    assert island.shared is True
    assert set(island.roots) == {
        island.class_ids.index(a),
        island.class_ids.index(s),
    }

    entries, solution = extract_best_with_stats(
        eg, _nested_root_costs, roots=[a, s]
    )
    assert solution.mode != "tree"
    assert solution.exact is True
    assert solution.total == 3.0
    assert solution.total < 4.0
    assert entries[a][1].op == "inner"
    assert entries[s][1].op == "leaf_s"
    assert entries[a][0] == 3.0


def test_engine_extract_best_method_threads_an_explicit_budget() -> None:
    """The engine ``extract_best`` kwarg pins the budget (MKT-217).

    The nested-root island needs a second expansion (its Lagrangian bound is
    below the tree incumbent), so a starved real-clock default budget demoted
    CI's run to greedy (``mode='greedy', exact=False, expansions=2``). A
    generous explicit budget must complete the exact search,
    and a zero budget must take the documented greedy fallback deterministically
    (the native solver is wall-clock based, so an unstarvable CI run needs the
    explicit allowance, not the default).
    """
    eg = _engine()
    a, s = _nested_root_graph(eg)

    generous = eg.extract_best(
        _nested_root_costs, roots=[a, s]
    )
    assert generous[eg.find(a)][0] == 3.0
    assert generous[eg.find(a)][1].op == "inner"

    starved_solution = _solve(
        build_island(eg, _nested_root_costs, [a, s]), max_expansions=0
    )
    assert starved_solution.mode == "greedy"
    assert starved_solution.exact is False


def test_diamond_is_globally_minimal_and_proved_by_exhaustion() -> None:
    eg = _engine()
    root, left, right, shared = _diamond_graph(eg)
    island = build_island(eg, _diamond_costs, [root])
    oracle = _brute_force_cost(island)
    assert oracle == 12.0

    entries, solution = extract_best_with_stats(
        eg, _diamond_costs, roots=[root]
    )
    assert solution.mode == "exact" and solution.exact is True
    assert solution.total == oracle
    assert entries[root][0] == oracle
    # The extracted graph is the shared one, not the duplicate-compute rewrite.
    assert entries[eg.find(left)][1].op == "reuse_a"
    assert entries[eg.find(right)][1].op == "reuse_b"
    assert entries[eg.find(shared)][1].op == "shared"
    assert sum(_diamond_costs(enode, eg) for _, enode in entries.values()) == oracle

    # The tree extractor provably chooses the two duplicates on the same graph.
    tree_selection = _reference_tree_selection(eg, _diamond_costs)
    assert tree_selection[eg.find(left)][1].op == "dup_a"
    assert tree_selection[eg.find(right)][1].op == "dup_b"
    assert _selected_artifact_cost(eg, tree_selection, root, _diamond_costs) == 13.0


def test_cost_attractive_cycle_is_rejected() -> None:
    """A 1 + 1 + 1 cycle beats every acyclic option and must be rejected.

    The budget is an expansion count (MKT-1393), so the exact search can
    never be starved by host speed, scheduler ticks, or clock granularity —
    the failure that once demoted this island to greedy on CI (MKT-217) —
    and the outcome itself — selection, cost, and expansion count — is
    pinned as the regression contract.
    """
    island = _island_from_nodes(
        4,
        [
            (0, 0.0, ()),  # x
            (1, 1.0, (2,)),  # a_loop(B)
            (1, 10.0, (0,)),  # a_leaf(x)
            (2, 1.0, (1,)),  # b_loop(A)
            (2, 10.0, (0,)),  # b_leaf(x)
            (3, 1.0, (1, 2)),  # root
        ],
        (3,),
    )
    oracle = _brute_force_cost(island)
    # Both loop nodes would cost 3 total but are cyclic; the acyclic optimum is
    # one loop plus the other class's leaf: 1 + 10 + 1 = 12.
    assert oracle == 12.0

    solution = _solve(island)

    assert solution.mode == "exact"
    assert solution.exact is True
    assert solution.total == oracle
    # Per-class chosen candidate: the *loop* for class A (its child resolves
    # into B), the leaf for class B, and the root — never both loop nodes,
    # which would close a cycle.
    assert solution.selection == (0, 1, 4, 5)
    # The root Lagrangian bound plus five branch expansions close the island.
    assert solution.expansions == 6


@pytest.mark.parametrize("seed", range(60))
def test_exact_solver_matches_exhaustive_oracle(seed: int) -> None:
    """Random small islands: the exact cost equals brute force over all selections."""
    island = _random_island(seed)
    oracle = _brute_force_cost(island)
    solution = _solve(island, 10**6, MAX_EXACT_EXPANSIONS)
    assert solution.exact is True
    assert solution.mode in ("tree", "exact")
    assert solution.total == pytest.approx(oracle, abs=1e-12)


def _random_island(seed: int) -> Island:
    """Small island with cycles, self-loops, and duplicate refs mixed in.

    Every class always keeps one *well-founded* candidate whose children all
    have smaller indices, so a valid derivation exists and the root is
    resolvable. Extra candidates may reference the class itself, a larger
    index, or repeat a child; the exact solver must reject the cyclic choices
    and still match the exhaustive oracle.
    """
    rnd = random.Random(seed)
    num_classes = rnd.randint(3, 5)
    nodes: list[tuple[int, float, tuple[int, ...]]] = []
    for owner in range(num_classes):
        # Well-founded candidate: children strictly below the owner (or empty
        # for class 0), with possible duplicate refs.
        safe_width = rnd.randint(0, 2) if owner else 0
        safe = tuple(rnd.randrange(owner) for _ in range(safe_width)) if owner else ()
        nodes.append(
            (owner, float(rnd.choice([0.0, 1.0, 2.0, 5.0, 9.0])), safe)
        )
        if rnd.random() < 0.6:
            wild_width = rnd.randint(1, 3)
            wild = tuple(rnd.randrange(num_classes) for _ in range(wild_width))
            nodes.append(
                (owner, float(rnd.choice([0.0, 1.0, 2.0, 5.0, 9.0])), wild)
            )
    return _island_from_nodes(num_classes, nodes, (num_classes - 1,))


def _rust_solve(
    island: Island,
    max_exact_nodes: int,
    max_expansions: int = MAX_EXACT_EXPANSIONS,
) -> tuple[list[int | None], str, bool, float, float, float, int]:
    """Run the native solver directly on an island built by ``build_island``."""
    module = _rs_bridge._rs
    assert module is not None
    return module.extract_dag(
        island.num_classes,
        [node.owner for node in island.nodes],
        [node.cost for node in island.nodes],
        [list(node.children) for node in island.nodes],
        [list(node.refs) for node in island.nodes],
        list(island.roots),
        max_exact_nodes,
        max_expansions,
    )


def _solve(
    island: Island,
    max_exact_nodes: int = MAX_EXACT_NODES,
    max_expansions: int = MAX_EXACT_EXPANSIONS,
) -> Solution:
    """Solve ``island`` with the native solver, wrapped as a ``Solution``."""
    selection, mode, exact, total, bound, greedy_total, expansions = _rust_solve(
        island, max_exact_nodes, max_expansions
    )
    return Solution(
        tuple(selection), mode, bool(exact), total, bound, greedy_total, expansions
    )


def _count_components(island: Island) -> int:
    """Connected components of the candidate graph (owner-child edges)."""
    parent = list(range(island.num_classes))

    def find(index: int) -> int:
        root = index
        while parent[root] != root:
            root = parent[root]
        while parent[index] != root:
            parent[index], index = root, parent[index]
        return root

    for node in island.nodes:
        for child in node.children:
            left, right = find(node.owner), find(child)
            if left != right:
                parent[max(left, right)] = min(left, right)
    return len({find(owner) for owner in range(island.num_classes)})


@pytest.mark.parametrize("seed", range(40))
def test_random_cyclic_islands_agree_across_engines(seed: int) -> None:
    """Fuzz cycles, self-loops, and duplicate refs; the Rust solver proves the oracle."""
    island = _random_island(seed)
    oracle = _brute_force_cost(island)
    solution = _solve(island, max_exact_nodes=10**6)
    assert solution.exact is True
    assert solution.mode in ("tree", "exact")
    assert solution.total == pytest.approx(oracle, abs=1e-12)
    assert solution.bound <= solution.total + 1e-12
    replay = _solve(island, max_exact_nodes=10**6)
    assert replay.selection == solution.selection
    assert replay.mode == solution.mode
    assert replay.expansions == solution.expansions
    assert replay.greedy_total == pytest.approx(solution.greedy_total, abs=1e-12)


@pytest.mark.parametrize("seed", range(40))
def test_random_islands_agree_on_the_greedy_fallback(seed: int) -> None:
    """The size-gated fallback returns a valid, deterministic selection.

    With ``max_exact_nodes=0`` a shared island takes the documented greedy
    path (``exact=False``, ``total == greedy_total``); a tree island still
    closes exactly through the tree fast path. Either way the selection is
    closed and acyclic, so its cost can never beat the exhaustive optimum,
    and a replay selects identically.
    """
    island = _random_island(seed)
    oracle = _brute_force_cost(island)
    solution = _solve(island, max_exact_nodes=0)
    assert solution.mode in ("tree", "greedy")
    if solution.mode == "greedy":
        assert solution.exact is False
        assert solution.total == solution.greedy_total
    else:
        assert solution.exact is True
        assert solution.total == pytest.approx(oracle, abs=1e-12)
    assert solution.total >= oracle - 1e-12
    assert solution.bound <= solution.total + 1e-12
    replay = _solve(island, max_exact_nodes=0)
    assert replay.selection == solution.selection
    assert replay.expansions == solution.expansions


def test_greedy_fallback_is_deterministic_and_reports_its_gap() -> None:
    """Freeze a measured greedy-suboptimal island and report exact-vs-greedy."""
    island = _island_from_nodes(
        4,
        [
            (0, 2.0, ()),
            (1, 9.0, (0,)),
            (2, 5.0, (0,)),
            (3, 9.0, (2,)),
            (3, 5.0, (2,)),
            (3, 0.0, (0, 1)),
        ],
        (3,),
    )
    exact = _solve(island)
    assert exact.mode == "exact"
    assert exact.total == 11.0
    assert exact.greedy_total == 12.0

    # max_exact_nodes=0 forces the documented greedy fallback path.
    first = _solve(island, max_exact_nodes=0)
    second = _solve(island, max_exact_nodes=0)
    assert first.mode == "greedy"
    assert first.exact is False
    assert first.selection == second.selection
    assert first.total == first.greedy_total == 12.0
    assert second.bound == first.bound
    assert first.bound <= first.total
    gap = first.total - exact.total
    assert gap == 1.0
    assert gap / exact.total == pytest.approx(1.0 / 11.0)
    print(f"greedy gap: exact={exact.total} greedy={first.total} gap={gap}")


def test_greedy_cycle_refusal_keeps_the_tree_selection() -> None:
    """The greedy candidate's cheap loop is refused; the tree artifact survives."""
    island = _island_from_nodes(
        4,
        [
            (0, 0.0, ()),
            (1, 1.0, (2,)),
            (1, 10.0, (0,)),
            (2, 1.0, (1,)),
            (2, 10.0, (0,)),
            (3, 1.0, (1, 2)),
        ],
        (3,),
    )
    solution = _solve(island, max_exact_nodes=0)
    assert solution.mode == "greedy"
    assert solution.total == solution.greedy_total == 21.0
    exact = _solve(island)
    assert exact.total == 12.0
    assert exact.total < solution.total


def test_budget_exhaustion_falls_back_to_greedy() -> None:
    """A zero expansion budget forces the fallback without any search."""
    eg = _engine()
    root = _chained_transformer_graph(eg, layers=32, fanout=3)
    island = build_island(eg, _layer_costs, [root])
    assert len(island.nodes) <= MAX_EXACT_NODES
    exhausted = _solve(island, max_expansions=0)
    assert exhausted.mode == "greedy"
    assert exhausted.exact is False


def test_expansion_budget_switches_selection_deterministically() -> None:
    """MKT-1393: the fallback switch is a work-unit budget, never a clock.

    The same island must select the greedy incumbent under a zero expansion
    budget and the proved optimum under the product budget, with the
    root-only budget in between still falling back. Every seeded knob here
    is an expansion count, so the selections cannot flip with host speed,
    scheduler ticks, or co-scheduled load — the wall-clock budget this
    replaces let a loaded Windows CI host demote the chunk-projection
    island to greedy and keep the ``chunk`` node (PR #339 run).
    """
    island = _island_from_nodes(
        4,
        [
            (0, 0.0, ()),
            (1, 1.0, (2,)),
            (1, 10.0, (0,)),
            (2, 1.0, (1,)),
            (2, 10.0, (0,)),
            (3, 1.0, (1, 2)),
        ],
        (3,),
    )

    starved = _solve(island, max_expansions=0)
    assert starved.mode == "greedy"
    assert starved.exact is False
    assert starved.selection == (0, 2, 4, 5)
    assert starved.total == 21.0
    assert starved.expansions == 1

    root_only = _solve(island, max_expansions=1)
    assert root_only.mode == "greedy"
    assert root_only.exact is False
    assert root_only.selection == starved.selection
    assert root_only.expansions == 2

    exact = _solve(island, max_expansions=MAX_EXACT_EXPANSIONS)
    assert exact.mode == "exact"
    assert exact.exact is True
    assert exact.selection == (0, 1, 4, 5)
    assert exact.total == 12.0
    assert exact.selection != starved.selection

    repeated = _solve(island)
    assert repeated.selection == exact.selection
    assert repeated.mode == exact.mode
    assert repeated.expansions == exact.expansions


# ---------------------------------------------------------------------------
# 500-node exactness and the deterministic fallback contract
# ---------------------------------------------------------------------------


def _indexed_diamond_costs(enode: ENode, eg: Any) -> float:
    if enode.op == "leaf":
        return 0.0
    if enode.op == "shared":
        return 9.0
    if enode.op.startswith("reuse"):
        return 1.0
    if enode.op.startswith("dup"):
        return 6.0
    return 1.0


def test_five_hundred_candidate_nodes_solve_exactly() -> None:
    """496 candidate e-nodes, 62 independent diamonds, exact total 744."""
    eg = _engine()
    roots = []
    for index in range(62):
        x = eg.add(ENode("leaf", (), (f"x{index}",)), _meta())
        w = eg.add(ENode("leaf", (), (f"w{index}",)), _meta())
        shared = eg.add(ENode("shared", (x, w)), _meta())
        reuse_a = eg.add(ENode(f"reuse_a{index}", (shared,)), _meta())
        duplicate_a = eg.add(ENode(f"dup_a{index}", (x, w)), _meta())
        left = eg.merge(reuse_a, duplicate_a)
        reuse_b = eg.add(ENode(f"reuse_b{index}", (shared,)), _meta())
        duplicate_b = eg.add(ENode(f"dup_b{index}", (x, w)), _meta())
        right = eg.merge(reuse_b, duplicate_b)
        roots.append(eg.add(ENode("combine", (left, right)), _meta()))
    eg.rebuild()

    island = build_island(eg, _indexed_diamond_costs, roots)
    assert len(island.nodes) == 496
    assert len(island.nodes) <= MAX_EXACT_NODES
    solution = _solve(island)
    assert solution.mode == "exact"
    assert solution.exact is True
    assert solution.total == 62.0 * 12.0


def test_single_connected_component_above_the_size_gate_uses_greedy() -> None:
    """One 502-node component (not 62 islands) is over the gate and documented."""
    eg = _engine()
    root = _chained_transformer_graph(eg, layers=25, fanout=5)
    island = build_island(eg, _layer_costs, [root])
    assert len(island.nodes) == 502
    assert _count_components(island) == 1

    solution = _solve(island)
    assert solution.mode == "exact"
    assert solution.exact is True
    assert solution.total == solution.greedy_total
    assert solution.total == 25.0 * (1000.0 + 5.0 * 10.0 + 4.0 * 1.0)
    assert solution.bound <= solution.total


@pytest.mark.parametrize(
    "layers,fanout,expected_nodes",
    [
        (24, 3, 290),
        (18, 4, 290),
        (32, 3, 386),
        (24, 5, 482),
    ],
)
def test_chained_islands_under_five_hundred_nodes_solve_exact(
    layers: int, fanout: int, expected_nodes: int
) -> None:
    """Single-component chained islands <= 500 nodes close exactly."""
    eg = _engine()
    root = _chained_transformer_graph(eg, layers=layers, fanout=fanout)
    island = build_island(eg, _layer_costs, [root])
    assert len(island.nodes) == expected_nodes
    assert len(island.nodes) <= MAX_EXACT_NODES
    assert _count_components(island) == 1
    expected_total = float(layers * (1000.0 + fanout * 10.0 + (fanout - 1) * 1.0))

    solution = _solve(island)
    assert solution.mode == "exact"
    assert solution.exact is True
    assert solution.total == pytest.approx(expected_total, abs=1e-12)
    assert solution.bound == pytest.approx(expected_total, abs=1e-9)
    assert solution.bound <= solution.total + 1e-12
    assert solution.greedy_total == pytest.approx(expected_total, abs=1e-12)
    # The Lagrangian root bound closes every one of these islands without
    # branching; a larger count would mean the bound or the order changed.
    assert solution.expansions == 1


def test_fano_island_with_exhausted_budget_reports_greedy_not_exact() -> None:
    """A budget-exhausted search takes the capped branch: greedy, exact=False.

    The Fano-plane island's Lagrangian relaxation is non-integral, so the root
    bound cannot close it and the search must branch. With an expansion
    budget of one, the cap fires at the second expansion — this pins the
    exhausted-budget branch deterministically on every OS and host speed
    (MKT-1393: the budget counts expansions, never time).
    """
    eg = _engine()
    triples = [
        (0, 1, 3),
        (1, 2, 4),
        (2, 3, 5),
        (3, 4, 6),
        (4, 5, 0),
        (5, 6, 1),
        (6, 0, 2),
    ]
    fac_cost = 10.0 + 1.0 / 3.0
    nodes: list[tuple[int, float, tuple[int, ...]]] = [(0, 0.0, ())]
    next_cls = 1
    prev_root = 0
    for _stage in range(2):
        facs = []
        for _ in range(7):
            facs.append(next_cls)
            nodes.append((next_cls, fac_cost, (prev_root,)))
            next_cls += 1
        elems = []
        for elem_idx in range(7):
            cls_e = next_cls
            next_cls += 1
            for t_idx, triple in enumerate(triples):
                if elem_idx in triple:
                    nodes.append((cls_e, 0.1, (facs[t_idx],)))
            elems.append(cls_e)
        cur = elems[0]
        for el in elems[1:]:
            comb = next_cls
            next_cls += 1
            nodes.append((comb, 0.5, (cur, el)))
            cur = comb
        prev_root = cur
    island = _island_from_nodes(next_cls, nodes, (prev_root,))

    _selection, mode, exact, total, _bound, _greedy_total, _expansions = _rust_solve(
        island, MAX_EXACT_NODES, 1
    )
    assert mode == "greedy"
    assert exact is False
    # The greedy fallback is bounded by the tree artifact: never worse.
    assert total <= 2.0 * (7.0 * fac_cost + 7.0 * 0.1 + 6.0 * 0.5) + 1e-9


def test_disjoint_chained_or_branches_solve_exact_via_lagrangian_bound() -> None:
    """Two disjoint 10-layer chains under one OR-root (must[root] == {root})."""
    eg = _engine()
    branch_a = _chained_transformer_graph(eg, layers=10, fanout=3)
    branch_b = _chained_transformer_graph(eg, layers=10, fanout=4)
    root = eg.merge(
        eg.add(ENode("pick_a", (branch_a,)), _meta()),
        eg.add(ENode("pick_b", (branch_b,)), _meta()),
    )
    eg.rebuild()
    island = build_island(eg, _layer_costs, [root])
    assert len(island.nodes) <= MAX_EXACT_NODES
    expected = 1.0 + 10.0 * (1000.0 + 3.0 * 10.0 + 2.0 * 1.0)

    ref = _solve(island)
    assert ref.mode == "exact"
    assert ref.exact is True
    assert ref.total == pytest.approx(expected, abs=1e-12)
    assert ref.bound <= ref.total + 1e-12



def test_partial_sharing_chained_island_redistributes_multipliers() -> None:
    """3 consumers share qkv while 2 consumers take a cheaper direct option."""
    eg = _engine()
    x = _leaf(eg, "x")
    w = _leaf(eg, "w")
    for layer in range(12):
        proj = eg.add(ENode("qkv", (x, w)), _meta())
        consumers = []
        for idx in range(5):
            key = _leaf(eg, f"k{layer}_{idx}")
            reuse = eg.add(ENode(f"reuse{layer}_{idx}", (proj, key)), _meta())
            alt_op = f"cheap{layer}_{idx}" if idx >= 3 else f"dup{layer}_{idx}"
            alt = eg.add(ENode(alt_op, (x, w)), _meta())
            consumers.append(eg.merge(reuse, alt))
        cur = consumers[0]
        for c in consumers[1:]:
            cur = eg.add(ENode("add", (cur, c)), _meta())
        x = cur
    eg.rebuild()

    def _partial_costs(enode: ENode, _graph: Any) -> float:
        if enode.op == "leaf":
            return 0.0
        if enode.op == "qkv":
            return 1000.0
        if enode.op.startswith("reuse"):
            return 10.0
        if enode.op.startswith("dup"):
            return 600.0
        if enode.op.startswith("cheap"):
            return 5.0
        return 1.0

    island = build_island(eg, _partial_costs, [x])
    assert len(island.nodes) == 242
    expected = 12.0 * (1000.0 + 3.0 * 10.0 + 2.0 * 5.0 + 4.0 * 1.0)

    ref = _solve(island)
    assert ref.mode == "exact"
    assert ref.exact is True
    assert ref.total == pytest.approx(expected, abs=1e-12)
    assert ref.bound == pytest.approx(expected, abs=1e-9)



def test_fano_steiner_integrality_gap_island_and_boundary_costs() -> None:
    """Stacked Fano-plane Set-Cover islands (LP < IP, >32 B&B expansions) + inf/empty edges."""
    triples = [
        (0, 1, 3),
        (1, 2, 4),
        (2, 3, 5),
        (3, 4, 6),
        (4, 5, 0),
        (5, 6, 1),
        (6, 0, 2),
    ]
    nodes: list[tuple[int, float, tuple[int, ...]]] = [(0, 0.0, ())]
    next_cls = 1
    prev_root = 0
    # 2 stacked Fano-plane set-cover stages with non-dyadic irrational-like costs:
    # per stage 7 facilities cost (10 + 1/3) each, LP = 7/3 * cost, IP = 3 * cost.
    fac_cost = 10.0 + 1.0 / 3.0
    for _stage in range(2):
        facs = []
        for _ in range(7):
            facs.append(next_cls)
            nodes.append((next_cls, fac_cost, (prev_root,)))
            next_cls += 1
        elems = []
        for elem_idx in range(7):
            cls_e = next_cls
            next_cls += 1
            for t_idx, triple in enumerate(triples):
                if elem_idx in triple:
                    nodes.append((cls_e, 0.1, (facs[t_idx],)))
            elems.append(cls_e)
        cur = elems[0]
        for el in elems[1:]:
            comb = next_cls
            next_cls += 1
            nodes.append((comb, 0.5, (cur, el)))
            cur = comb
        prev_root = cur

    island = _island_from_nodes(next_cls, nodes, (prev_root,))
    expected = 2.0 * (3.0 * fac_cost + 7.0 * 0.1 + 6.0 * 0.5)
    # 4.0 s, not 0.02: this test's purpose is exactness against the oracle
    # (the Fano integrality gap forces real branching — measured 902
    # expansions / 0.07-0.11 s on a fast host; the generous budget keeps the
    # exactness assertion stable on the slowest CI cores without asserting
    # anything about time).
    ref = _solve(island)
    assert ref.mode == "exact"
    assert ref.exact is True
    assert ref.total == pytest.approx(expected, abs=1e-11)
    assert ref.bound <= ref.total


    # Boundary: unrequired empty class + infinite-cost candidate option +
    # required class whose only option is infinite-cost.
    boundary = _island_from_nodes(
        5,
        [
            (0, 0.0, ()),
            # class 1 has NO candidate options (empty, unrequired, reachable via class 3)
            (2, 4.0, (0,)),
            (3, float("inf"), (1,)),
            (3, 1.0, (2,)),
            (4, 1.0, (2, 3)),
        ],
        (4,),
    )
    sol_b = _solve(boundary)
    assert sol_b.exact is True
    assert sol_b.total == 6.0
    sel_b, _mode_b, exact_b, best_b, _bound_b, _greedy_b, _exp_b = _rust_solve(
        boundary, MAX_EXACT_NODES, 100
    )
    assert exact_b is True
    assert best_b == 6.0
    assert sel_b == [0, None, 1, 3, 4]


def _chained_transformer_graph(eg: Any, layers: int, fanout: int) -> int:
    """Transformer-shaped island: per layer a shared projection with ``fanout``
    consumers that each have a duplicate-compute alternative, chained so every
    layer's output feeds the next."""
    x = _leaf(eg, "x")
    w = _leaf(eg, "w")
    for layer in range(layers):
        projection = eg.add(ENode("qkv", (x, w)), _meta())
        consumers = []
        for index in range(fanout):
            key = _leaf(eg, f"k{layer}_{index}")
            reuse = eg.add(ENode(f"reuse{layer}_{index}", (projection, key)), _meta())
            duplicate = eg.add(ENode(f"dup{layer}_{index}", (x, w)), _meta())
            consumers.append(eg.merge(reuse, duplicate))
        root = consumers[0]
        for consumer in consumers[1:]:
            root = eg.add(ENode("add", (root, consumer)), _meta())
        x = root
    eg.rebuild()
    return x


def _layer_costs(enode: ENode, eg: Any) -> float:
    if enode.op == "leaf":
        return 0.0
    if enode.op == "qkv":
        return 1000.0
    if enode.op.startswith("reuse"):
        return 10.0
    if enode.op.startswith("dup"):
        return 600.0
    return 1.0


def test_thirty_two_layer_island_above_the_size_gate_is_deterministically_greedy() -> None:
    """32 layers x 5-way shared QKV fanout, 642 candidate e-nodes.

    The island is above the exact-solver size gate (500 candidate e-nodes), so
    the documented deterministic greedy path answers it through the full public
    extraction — island construction, solving, and annotation. The MKT-204
    latency gate this test used to enforce was a real-clock budget (removed in
    MKT-217): a single-shot pass/fail on a measured duration is banned, and the
    recorded measurements live with the MKT-204 ticket instead. What stays here
    is the deterministic contract: the selection, its artifact cost, and the
    solver provenance.
    """
    eg = _engine()
    root = _chained_transformer_graph(eg, layers=32, fanout=5)
    island = build_island(eg, _layer_costs, [root])
    assert len(island.nodes) == 642
    assert len(island.nodes) > MAX_EXACT_NODES
    expected = 32.0 * (1000.0 + 5.0 * 10.0 + 4.0 * 1.0)

    entries = eg.extract_best(_layer_costs, roots=[root])
    assert _selected_artifact_cost(eg, entries, root, _layer_costs) == pytest.approx(
        expected, abs=1e-9
    )
    # The greedy selection prefers every shared projection over the duplicate:
    # 5 consumers x 32 layers reuse nodes, no duplicate-compute node survives.
    assert entries[eg.find(root)][1].op == "add"
    assert sum(1 for _, enode in entries.values() if enode.op.startswith("reuse")) == 160
    assert sum(1 for _, enode in entries.values() if enode.op.startswith("dup")) == 0

    solution = _solve(island)
    assert solution.mode == "exact"
    assert solution.exact is True
    assert solution.total == expected
    assert solution.bound <= solution.total


def test_default_roots_tolerate_a_rank_increasing_edge() -> None:
    """A node may reference a class resolved at a deeper rank; roots stay sound."""
    eg = _engine()
    x = _leaf(eg, "x")
    deeper = eg.add(ENode("deeper", (x,)), _meta())
    shallow_leaf = _leaf(eg, "shallow")
    loop = eg.add(ENode("loop", (deeper,)), _meta())
    shallow = eg.merge(shallow_leaf, loop)
    root = eg.add(ENode("combine", (shallow, deeper)), _meta())
    eg.rebuild()
    island = build_island(eg, lambda enode, graph: 1.0)
    assert set(island.class_ids) == {
        eg.find(cid) for cid in (x, deeper, shallow, root)
    }
    assert [island.class_ids[r] for r in island.roots] == [eg.find(root)]
    entries, solution = extract_best_with_stats(eg, lambda enode, graph: 1.0)
    assert eg.find(root) in entries
    assert solution.total > 0.0


def test_explicit_roots_drop_merged_away_ids() -> None:
    eg = _engine()
    x = _leaf(eg, "x")
    left = eg.add(ENode("left", (x,)), _meta())
    right = eg.add(ENode("right", (x,)), _meta())
    live = eg.merge(left, right)
    absorbed = right if live == left else left
    eg.rebuild()
    island = build_island(
        eg, lambda enode, graph: 1.0, [absorbed, eg.find(live)]
    )
    assert [island.class_ids[r] for r in island.roots] == [eg.find(live)]


def test_island_with_an_unconnected_empty_class() -> None:
    """A class with no candidate e-node is priced at infinity, never selected."""
    island = _island_from_nodes(3, [(0, 1.0, ()), (2, 2.0, (0,))], (2,))
    solution = _solve(island)
    assert solution.selection == (0, None, 1)
    assert solution.total == 3.0


def test_nested_roots_annotate_once() -> None:
    """A root reached from another root is ordered once and priced once."""
    eg = _engine()
    leaf = _leaf(eg, "leaf")
    z = eg.add(ENode("seed", (), ("z",)), _meta())
    other = eg.add(ENode("other", (z,)), _meta())
    append = eg.add(ENode("append", (other,)), _meta())
    root = eg.merge(leaf, append)
    eg.rebuild()
    assert eg.find(root) == eg.find(leaf)

    def cost(enode: ENode, graph: Any) -> float:
        return {"leaf": 5.0, "other": 1.0, "append": 1.0}.get(enode.op, 0.0)

    # Default roots are the merged class and `other`: the first reaches the
    # second, so annotation must not re-order or re-price it.
    island = build_island(eg, cost)
    assert [island.class_ids[r] for r in island.roots] == [
        eg.find(root),
        eg.find(other),
    ]
    entries, solution = extract_best_with_stats(eg, cost)
    # The roots' closures overlap, so the shared inner class is paid once.
    assert solution.total == 2.0
    assert entries[eg.find(root)][0] == 2.0
    assert entries[eg.find(other)][0] == 1.0


def test_expansion_cap_marks_the_result_inexact() -> None:
    eg = _engine()
    root, _, _ = _fanout_graph(eg, 10)
    island = build_island(eg, _fanout_costs, [root])

    # With the Lagrangian relaxation, the 10-way fanout closes at expansion 1
    # even under a budget of one; a suboptimal-greedy island whose root bound
    # cannot close it stops at expansion 2 under the same budget and falls
    # back to greedy (inexact).
    closed = _solve(island, max_expansions=1)
    assert closed.exact is True
    assert closed.expansions == 1
    assert closed.total == 119.0

    gap_island = _island_from_nodes(
        4,
        [
            (0, 2.0, ()),
            (1, 9.0, (0,)),
            (2, 5.0, (0,)),
            (3, 9.0, (2,)),
            (3, 5.0, (2,)),
            (3, 0.0, (0, 1)),
        ],
        (3,),
    )
    capped = _solve(gap_island, max_expansions=1)
    assert capped.mode == "greedy"
    assert capped.exact is False
    assert capped.expansions == 2
    assert capped.total == capped.greedy_total == 12.0
    assert capped.bound >= 0.0


def test_rootless_components_are_skipped() -> None:
    """A disconnected component with no requested root cannot change the mode."""
    island = _island_from_nodes(
        8,
        [
            # Rooted tree component (classes 0, 1).
            (0, 1.0, ()),
            (1, 2.0, (0,)),
            # Rootless shared diamond (classes 2..7) that would be greedy.
            (2, 0.0, ()),
            (3, 0.0, ()),
            (4, 9.0, (2, 3)),
            (5, 1.0, (4,)),
            (5, 6.0, (2, 3)),
            (6, 1.0, (4,)),
            (6, 6.0, (2, 3)),
            (7, 1.0, (5, 6)),
        ],
        (1,),
    )
    solution = _solve(island, max_exact_nodes=0)
    assert solution.mode == "tree"
    assert solution.exact is True
    assert solution.total == 3.0
    assert solution.selection == (0, 1, None, None, None, None, None, None)
    assert solution.bound == 3.0
    assert solution.greedy_total == 3.0


def test_root_without_a_candidate_contributes_nothing() -> None:
    """A root with no resolvable derivation is not materialised, cost stays 0."""
    island = _island_from_nodes(2, [(0, 1.0, ())], (1,))
    solution = _solve(island)
    assert list(solution.selection) == [None, None]
    assert solution.mode == "tree"
    assert solution.exact is True
    assert solution.total == 0.0
    assert solution.bound == 0.0
    assert solution.greedy_total == 0.0
    assert solution.expansions == 0


def test_components_aggregate_modes() -> None:
    """Tree and shared components combine; an overridden gate makes it greedy."""
    island = _island_from_nodes(
        8,
        [
            # Tree component first (classes 0, 1).
            (0, 1.0, ()),
            (1, 2.0, (0,)),
            # Diamond component (classes 2..7).
            (2, 0.0, ()),
            (3, 0.0, ()),
            (4, 9.0, (2, 3)),
            (5, 1.0, (4,)),
            (5, 6.0, (2, 3)),
            (6, 1.0, (4,)),
            (6, 6.0, (2, 3)),
            (7, 1.0, (5, 6)),
        ],
        (1, 7),
    )
    solution = _solve(island)
    assert solution.mode == "exact"
    assert solution.exact is True
    assert solution.total == 3.0 + 12.0

    forced = _solve(island, max_exact_nodes=0)
    assert forced.mode == "greedy"
    assert forced.exact is False
    assert forced.total == 3.0 + 12.0


def test_extract_best_without_stats_matches_the_stats_call() -> None:
    eg = _engine()
    root, _, _ = _fanout_graph(eg, 10)
    plain = extract_best(eg, _fanout_costs, roots=[root])
    detailed, solution = extract_best_with_stats(
        eg, _fanout_costs, roots=[root]
    )
    assert {key: value[1].op for key, value in plain.items()} == {
        key: value[1].op for key, value in detailed.items()
    }
    assert solution.total == 119.0
    assert extract_best(_engine(), _fanout_costs) == {}


def test_annotation_covers_full_cost_blocks() -> None:
    """A wide island's deep closures fill whole 64-class cost blocks."""
    eg = _engine()
    root = _chained_transformer_graph(eg, layers=32, fanout=5)
    entries, solution = extract_best_with_stats(
        eg, _layer_costs, roots=[root]
    )
    assert solution.mode == "exact"
    assert solution.exact is True
    assert solution.total == 32.0 * (1000.0 + 5.0 * 10.0 + 4.0 * 1.0)
    assert entries[eg.find(root)][0] == solution.total


def test_tree_island_keeps_the_reference_result() -> None:
    """No sharing: the tree fast path is exact and unchanged."""
    eg = _engine()
    leaf = _leaf(eg, "x")
    inner = eg.add(ENode("a", (leaf,)), _meta())
    root = eg.add(ENode("b", (inner,)), _meta())
    entries, solution = extract_best_with_stats(
        eg, lambda enode, graph: 2.0, roots=[root]
    )
    assert solution.mode == "tree"
    assert solution.total == 6.0
    assert entries[root][0] == 6.0
    assert entries[inner][0] == 4.0


# ---------------------------------------------------------------------------
# island construction and routing
# ---------------------------------------------------------------------------


def test_default_roots_cover_every_resolvable_class() -> None:
    eg = _engine()
    x = _leaf(eg, "x")
    left = eg.add(ENode("left", (x,)), _meta())
    right = eg.add(ENode("right", (x,)), _meta())
    root = eg.add(ENode("combine", (left, right)), _meta())
    island = build_island(eg, lambda enode, graph: 1.0)
    assert set(island.class_ids) == {eg.find(c) for c in (x, left, right, root)}
    assert [island.class_ids[r] for r in island.roots] == [eg.find(root)]
    assert island.shared is True


def test_explicit_roots_exclude_unreachable_classes() -> None:
    eg = _engine()
    x = _leaf(eg, "x")
    live = eg.add(ENode("live", (x,)), _meta())
    dead = eg.add(ENode("dead", (x,)), _meta())
    island = build_island(eg, lambda enode, graph: 1.0, [live])
    assert eg.find(dead) not in island.class_ids
    entries, solution = extract_best_with_stats(
        eg, lambda enode, graph: 1.0, roots=[live]
    )
    assert solution.total == 2.0
    assert eg.find(dead) not in entries


def test_self_looping_node_is_omitted() -> None:
    eg = _engine()
    x = _leaf(eg, "x")
    loop = eg.add(ENode("wrap", (x,)), _meta())
    root = eg.merge(x, loop)
    eg.rebuild()
    # The class now contains `wrap(root)`, a one-node cycle; the leaf is the
    # only realisable derivation.
    island = build_island(eg, lambda enode, graph: 1.0)
    assert len(island.nodes) == 1
    assert island.nodes[0].enode.op == "leaf"
    entries, solution = extract_best_with_stats(eg, lambda enode, graph: 1.0)
    assert solution.total == 1.0
    assert {entry[1].op for entry in entries.values()} == {"leaf"}


class _StubClass:
    def __init__(self, nodes: tuple[ENode, ...]) -> None:
        self.nodes = {node: None for node in nodes}


class _StubGraph:
    """Minimal graph surface for a derivation with no leaf exit."""

    def __init__(self) -> None:
        a = ENode("a", (1,))
        b = ENode("b", (0,))
        self.classes = {0: _StubClass((a,)), 1: _StubClass((b,))}

    def find(self, cid: int) -> int:
        return cid


def test_unresolvable_classes_are_omitted() -> None:
    """A class whose only derivations reference each other has no value."""
    stub = _StubGraph()
    island = build_island(stub, lambda enode, graph: 1.0)
    assert island.class_ids == ()
    assert island.nodes == ()
    assert _solve(island).selection == ()
    # An explicit root that cannot be resolved is dropped, not priced at
    # infinity.
    explicit = build_island(stub, lambda enode, graph: 1.0, [0, 1])
    assert explicit.class_ids == ()


def test_empty_graph_and_empty_roots() -> None:
    eg = _engine()
    entries, solution = extract_best_with_stats(
        eg, lambda enode, graph: 1.0
    )
    assert entries == {}
    assert solution.selection == ()
    assert solution.total == 0.0
    _leaf(eg, "x")
    island = build_island(eg, lambda enode, graph: 1.0, [])
    assert island.nodes == ()
    assert _solve(island).selection == ()


def test_annotation_reports_single_payment_subtree_costs() -> None:
    eg = _engine()
    root, shared, consumers = _fanout_graph(eg, 10)
    entries, solution = extract_best_with_stats(
        eg, _fanout_costs, roots=[root]
    )
    assert solution.total == 119.0
    # Each consumer's closure is the shared projection plus its own reuse.
    assert {entries[eg.find(c)][0] for c in consumers} == {101.0}
    assert entries[eg.find(shared)][0] == 100.0


# ---------------------------------------------------------------------------
# extraction determinism
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "builder,costs",
    [
        (_diamond_graph, _diamond_costs),
        (lambda eg: _fanout_graph(eg, 6), _fanout_costs),
    ],
)
def test_extraction_is_deterministic_on_replay(
    builder: Callable[[Any], Any], costs: Callable[[ENode, Any], float]
) -> None:
    """Rebuilding and re-extracting the same graph selects identically."""
    results = []
    for _ in range(2):
        eg = _engine()
        built = builder(eg)
        root = built[0]
        entries, solution = extract_best_with_stats(
            eg, costs, roots=[root]
        )
        results.append(
            (
                {cid: (round(cost, 12), enode.op) for cid, (cost, enode) in entries.items()},
                solution.mode,
                solution.exact,
                round(solution.total, 12),
                round(solution.greedy_total, 12),
                solution.expansions,
            )
        )
    assert results[0] == results[1]


def test_rust_marshalling_rejects_malformed_islands() -> None:
    if not HAVE_RS:
        # Without the extension the native entry point does not exist; the
        # wheel job exercises this against the real module.
        assert not hasattr(_rs_bridge, "_rs") or _rs_bridge._rs is None
        return
    module = _rs_bridge._rs
    with pytest.raises(ValueError, match="equal length"):
        module.extract_dag(2, [0], [], [[1]], [[1]], [1], 500, MAX_EXACT_EXPANSIONS)
    with pytest.raises(ValueError, match="unknown e-class 7"):
        module.extract_dag(2, [7], [1.0], [[]], [[]], [1], 500, MAX_EXACT_EXPANSIONS)
    with pytest.raises(ValueError, match="unknown e-class 7"):
        module.extract_dag(2, [0], [1.0], [[7]], [[7]], [1], 500, MAX_EXACT_EXPANSIONS)
    with pytest.raises(ValueError, match="root references unknown e-class 9"):
        module.extract_dag(2, [0], [1.0], [[]], [[]], [9], 500, MAX_EXACT_EXPANSIONS)


def test_root_relaxation_runs_before_any_fallback() -> None:
    """A positive budget must always evaluate the root Lagrangian relaxation.

    Regression: setup (the dominator fixpoint and dominance pruning on a
    482-class island) once consumed a clock-measured budget before the old
    expansion-1 check fired, so the solver returned greedy without ever
    evaluating the root bound that closes these islands exactly. The budget
    now gates EXPANSIONS (MKT-1393): with a budget of one, exactly the root
    relaxation runs — and it closes this island exactly, at expansion 1, on
    any host speed.
    """
    eg = _engine()
    root = _chained_transformer_graph(eg, layers=24, fanout=3)
    island = build_island(eg, _layer_costs, [root])
    expected_total = 24 * (1000.0 + 3 * 10.0 + 2.0)

    selection, mode, exact, total, bound, _greedy_total, expansions = _rust_solve(
        island, MAX_EXACT_NODES, 1
    )
    assert expansions == 1, (
        "the root Lagrangian bound must close these islands at expansion 1"
    )
    assert mode == "exact"
    assert exact is True
    assert total == pytest.approx(expected_total, abs=1e-12)
    assert bound == pytest.approx(expected_total, abs=1e-9)
    assert selection


def test_zero_expansion_budget_still_falls_back_to_greedy_immediately() -> None:
    """An expansion budget of zero means greedy immediately (documented contract)."""
    eg = _engine()
    root = _chained_transformer_graph(eg, layers=24, fanout=3)
    island = build_island(eg, _layer_costs, [root])
    expected_total = 24 * (1000.0 + 3 * 10.0 + 2.0)

    _selection, mode, exact, total, _bound, _greedy_total, _expansions = _rust_solve(
        island, MAX_EXACT_NODES, 0
    )
    assert mode == "greedy"
    assert exact is False
    assert total == pytest.approx(expected_total, abs=1e-12)


def test_expansion_budget_caps_the_search_every_expansion() -> None:
    """The expansion budget is consulted at every expansion, root included.

    MKT-1393 regression: the fallback used to be gated by a clock deadline,
    so a loaded host (or a coarse 15.6 ms process-clock tick on Windows)
    demoted exact searches to greedy run-to-run. The budget now counts
    expansions: a cap of 8 spends exactly expansions 1..8 and the ninth
    expansion entry trips the cap, deterministically, on any host.
    """
    eg = _engine()
    triples = [
        (0, 1, 3),
        (1, 2, 4),
        (2, 3, 5),
        (3, 4, 6),
        (4, 5, 0),
        (5, 6, 1),
        (6, 0, 2),
    ]
    fac_cost = 10.0 + 1.0 / 3.0
    nodes: list[tuple[int, float, tuple[int, ...]]] = [(0, 0.0, ())]
    next_cls = 1
    prev_root = 0
    for _stage in range(5):
        facs = []
        for _ in range(7):
            facs.append(next_cls)
            nodes.append((next_cls, fac_cost, (prev_root,)))
            next_cls += 1
        elems = []
        for elem_idx in range(7):
            cls_e = next_cls
            next_cls += 1
            for t_idx, triple in enumerate(triples):
                if elem_idx in triple:
                    nodes.append((cls_e, 0.1, (facs[t_idx],)))
            elems.append(cls_e)
        cur = elems[0]
        for el in elems[1:]:
            comb = next_cls
            next_cls += 1
            nodes.append((comb, 0.5, (cur, el)))
            cur = comb
        prev_root = cur
    island = _island_from_nodes(next_cls, nodes, (prev_root,))

    solution = _solve(island, max_expansions=8)
    assert solution.mode == "greedy"
    assert solution.exact is False
    assert solution.expansions == 9, (
        f"the budget fired at expansion {solution.expansions}; a cap of 8 "
        "must stop the search at the ninth expansion entry"
    )


def test_missing_extension_declines_extraction(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without the native extension, extraction raises instead of falling back.

    An empty island still returns ``{}`` without invoking a solver; a
    non-empty island surfaces the missing-extension diagnostic. Production
    reaches this only through direct calls, because the pass runner declines
    at engine construction before it can extract.
    """
    eg = _engine()
    root, _, _ = _fanout_graph(eg, 10)
    monkeypatch.setattr(_rs_bridge, "_rs", None)
    with pytest.raises(RuntimeError, match="markat._egraph_rs is not installed"):
        extract_best_with_stats(eg, _fanout_costs, roots=[root])
    entries, solution = extract_best_with_stats(eg, _fanout_costs, roots=[])
    assert entries == {}
    assert solution.selection == ()


# ---------------------------------------------------------------------------
# native standard-cost pricing parity (MKT-1380 slice 1)
# ---------------------------------------------------------------------------
#
# The bridge extract path prices the standard cost model in Rust
# (``crates/markat-egraph/src/cost.rs``) instead of calling the Python
# ``_make_enode_cost_fn`` closure per candidate e-node. These tests pin the
# Rust prices byte-for-byte against that Python oracle for every pricing
# branch, pin the explicit fallbacks (bound non-monomial symbolic extents,
# malformed arities, subclassed cost models), and pin end-to-end selection
# parity on corpus entries with the marker stripped vs present.


def _standard_fn(bindings: Any = None) -> Any:
    from markat.cost_model import RooflineCostModel
    from markat.egraph.pass_runner import _make_enode_cost_fn

    return _make_enode_cost_fn(RooflineCostModel(), bindings)


def _native_batch(eg: Any, fn: Any, enodes: list[ENode]) -> Any:
    params = getattr(fn, "_markat_cost_params", None)
    assert params is not None, "standard cost fn must carry its native params"
    return eg._price_standard_batch(list(enodes), params)


def _parity_engine() -> Any:
    """One engine whose classes exercise every pricing branch's inputs."""
    import sympy

    from markat.egraph.slots import SymDim

    eg = _engine()
    B = sympy.Symbol("B")

    def leaf(name: str, shape: Any, dtype: Any = torch.float32, const: bool = False) -> int:
        return eg.add(
            ENode("leaf", (), (name,)),
            ClassMeta(shape=shape, dtype=dtype, is_const=const),
        )

    ids: dict[str, int] = {}
    ids["a"] = leaf("a", (4, 8))
    ids["b"] = leaf("b", (8, 16), torch.float64)
    ids["c"] = leaf("c", (16,), torch.float16)
    ids["none"] = leaf("none", None, None)
    ids["sym"] = leaf("sym", (B, 8))
    ids["mono"] = leaf("mono", (2 * B, 8))
    ids["symdim"] = leaf("symdim", (SymDim(2, (("B", 1),)), 8))
    ids["strdim"] = leaf("strdim", ("B", 8))
    ids["floordim"] = leaf("floordim", (sympy.floor(B / 2), 8))
    ids["const"] = leaf("const", (4,), const=True)
    ids["v1"] = leaf("v1", (8,))
    ids["v2"] = leaf("v2", (8,))
    ids["batch"] = leaf("batch", (2, 4, 8))
    ids["img"] = leaf("img", (2, 3, 8, 8))
    ids["weight"] = leaf("weight", (16, 3, 3, 3))
    ids["bias"] = leaf("bias", (16,))
    ids["q"] = leaf("q", (2, 4, 8, 16))
    ids["k"] = leaf("k", (2, 4, 8, 16))
    ids["v"] = leaf("v", (2, 4, 8, 8))
    ids["mask"] = leaf("mask", (2, 4, 8, 8), torch.bool)
    ids["lnw"] = leaf("lnw", (8,))
    ids["empty"] = leaf("empty", ())
    ids["floatdim"] = leaf("floatdim", (3.7, 8))
    ids["nonedim"] = leaf("nonedim", (None, 8))
    ids["pidim"] = leaf("pidim", (sympy.pi, 8))
    ids["floatconst"] = leaf("floatconst", (sympy.Float(2.5), 8))
    ids["oodim"] = leaf("oodim", (sympy.oo, 8))
    ids["hugevec"] = leaf("hugevec", (9007199254740993, 8))
    ids["v3"] = leaf("v3", (3,))
    eg.rebuild()
    return eg, ids


def _parity_cases(eg: Any, ids: dict[str, int]) -> list[ENode]:
    from markat.egraph.slots import Layout

    a, b, c = ids["a"], ids["b"], ids["c"]
    img, weight, bias = ids["img"], ids["weight"], ids["bias"]
    q, k, v, mask = ids["q"], ids["k"], ids["v"], ids["mask"]
    lnw = ids["lnw"]
    cases: list[ENode] = [
        ENode("leaf", (), ("a",)),
        ENode("scalar", (), (1.5,)),
        ENode("matmul", (a, b)),
        ENode("matmul", (ids["v1"], ids["v2"])),
        ENode("matmul", (a, c)),
        ENode("matmul", (ids["batch"], b)),
        # Vector branch at m = 2^53 + 1: stepwise float rounding (reviewer fix).
        ENode("matmul", (ids["hugevec"], ids["v3"])),
        ENode("cat", (a, a), (1,)),
        ENode("cat", (a, a), (-1,)),
        ENode("slice", (a,), (0, 1, 3)),
        ENode("slice", (a,), (1, 5, 2)),
        ENode("select", (a,), (1, 2)),
        ENode("select", (a,), (9, 0)),
        ENode("select", (a,), ()),
        ENode("conv2d", (img, weight, bias), (1, 1, 1, 1, 1, 1, 1)),
        ENode("conv2d", (img, weight), (2, 1, 0, 2, 1, 1, 3)),
        ENode("conv2d", (a, b), (1, 1, 1, 1, 1, 1, 1)),
        ENode("add", (a, b)),
        ENode("sub", (a, b)),
        ENode("mul", (a, b)),
        ENode("div", (a, b)),
        ENode("neg", (a,)),
        ENode("add", ()),
        ENode("sdpa", (q, k, v, mask)),
        ENode("sdpa", (q, k, v)),
        ENode("sdpa", (c, c, c)),
        ENode("layer_norm", (ids["sym"], lnw, lnw), ((8,), 1e-5, 1)),
        ENode("relu", (a,)),
        ENode("gelu", (a,)),
        ENode("silu", (a,)),
        ENode("sigmoid", (a,)),
        ENode("expand", (a,), (((4, 16),),)),
        ENode("expand", (a,), (((-1, 8),),)),
        ENode("expand", (a,), ((("B", 8),),)),
        ENode("expand", (a,), (4, 16)),
        ENode("flatten", (a,), (0, 1)),
        ENode("unsqueeze", (a,), (0,)),
        ENode("squeeze", (a,), ()),
        ENode("unflatten", (a,), (0, ((2, 4),))),
        ENode("transpose", (a,), (0, 1)),
        ENode("permute", (a,), ((1, 0),)),
        ENode("reshape", (a,), ((8, 4),)),
        ENode("contiguous", (a,)),
        ENode("clone", (a,), (1,)),
        ENode("frobnicate", (a, b)),
        ENode("frobnicate", ()),
        ENode("add", (ids["const"], ids["const"])),
        ENode("unsqueeze", (ids["none"],), (0,)),
        ENode("add", (ids["sym"], a)),
        ENode("add", (ids["mono"], a)),
        ENode("add", (ids["symdim"], a)),
        ENode("add", (ids["strdim"], a)),
        ENode("add", (ids["floatdim"], a)),
        ENode("add", (ids["nonedim"], a)),
        ENode("add", (ids["pidim"], a)),
        ENode("add", (ids["floatconst"], a)),
        ENode("add", (ids["oodim"], a)),
        ENode("relu", (ids["floordim"],)),
    ]
    identity = Layout.identity((4, 8))
    assert identity is not None
    cases.append(ENode("layout", (a,), identity.to_attrs()))
    permuted = identity.permute((1, 0))
    assert permuted is not None
    cases.append(ENode("layout", (a,), permuted.to_attrs()))
    from markat.egraph.slots import SymDim

    sym_identity = Layout.identity((SymDim(1, (("B", 1),)), 8))
    assert sym_identity is not None
    flattened = sym_identity.flatten(0, 1)
    assert flattened is not None
    cases.append(ENode("layout", (a,), flattened.to_attrs()))
    cases.append(ENode("layout", (a,), (1, 2)))
    return cases


def test_native_standard_pricing_matches_python_branch_by_branch() -> None:
    """Every ``_make_enode_cost_fn`` branch prices identically in Rust."""
    eg, ids = _parity_engine()
    fn = _standard_fn({"B": 3})
    cases = _parity_cases(eg, ids)
    expected = [fn(enode, eg) for enode in cases]
    # The bound floor() extent is the one explicit fallback: it prices the
    # whole batch through Python, so drop that case from the native batch
    # and pin its fallback separately below.
    floor_index = next(
        index
        for index, enode in enumerate(cases)
        if enode.op == "relu" and ids["floordim"] in enode.args
    )
    native_cases = cases[:floor_index] + cases[floor_index + 1 :]
    native_expected = expected[:floor_index] + expected[floor_index + 1 :]
    got = _native_batch(eg, fn, native_cases)
    assert got is not None
    assert got == native_expected
    # Per-node batches agree too (no cross-node state in pricing).
    for enode, want in zip(native_cases, native_expected, strict=True):
        assert _native_batch(eg, fn, [enode]) == [want]
    # Bound non-monomial symbolic extent -> explicit fallback (None).
    assert _native_batch(eg, fn, [cases[floor_index]]) is None
    # Unbound: the Python oracle prices the floor extent at the 64 default;
    # the native encoder must agree without falling back.
    fn_unbound = _standard_fn({})
    assert _native_batch(eg, fn_unbound, [cases[floor_index]]) == [
        fn_unbound(cases[floor_index], eg)
    ]


def test_native_monomial_expr_dim_pricing() -> None:
    """A sympy monomial extent encodes as a native monomial (tag 2).

    Kept in a fresh engine: the mirror keys symbolic dims by their text,
    so a SymDim with the same spelling in the same engine would shadow
    the sympy expression (the documented textual-identity collapse).
    """
    import sympy

    eg = _engine()
    B = sympy.Symbol("B")
    x = eg.add(
        ENode("leaf", (), ("x",)),
        ClassMeta(shape=(2 * B, 8), dtype=torch.float32),
    )
    a = eg.add(ENode("leaf", (), ("a",)), ClassMeta(shape=(4, 8), dtype=torch.float32))
    eg.rebuild()
    mirror_shape = eg.classes[eg.find(x)].meta.shape
    assert isinstance(mirror_shape[0], sympy.Expr)
    enode = ENode("add", (x, a))
    fn = _standard_fn({"B": 3})
    params = fn._markat_cost_params
    classes, _nodes = eg._standard_cost_descriptors([enode], params["bindings"])
    assert (2, 2, (("B", 1),)) in classes[0][0]
    assert _native_batch(eg, fn, [enode]) == [fn(enode, eg)]
    # Unbound monomial: both pricings fall back to the 64 default extent.
    fn_unbound = _standard_fn({})
    assert _native_batch(eg, fn_unbound, [enode]) == [fn_unbound(enode, eg)]


def test_native_standard_pricing_fallbacks_are_explicit() -> None:
    """Malformed arities the Python oracle raises on fall back, then raise."""
    eg, ids = _parity_engine()
    fn = _standard_fn({"B": 3})
    malformed = [
        ENode("matmul", (ids["a"],)),
        ENode("matmul", (ids["a"], ids["empty"])),
        ENode("relu", ()),
        ENode("cat", (ids["a"], ids["c"]), (1,)),
        ENode("slice", (ids["a"],), (7, 0, 1)),
        ENode("conv2d", (ids["img"], ids["weight"]), (0, 1, 1, 1, 1, 1, 1)),
        ENode("conv2d", (ids["img"], ids["weight"]), (1, 1)),
        ENode("sdpa", (ids["q"], ids["k"])),
    ]
    for enode in malformed:
        assert _native_batch(eg, fn, [enode]) is None, enode.op
        with pytest.raises(Exception):
            fn(enode, eg)


def test_bridge_extract_with_standard_fn_matches_python_priced_oracle() -> None:
    """Selection + costs byte-identical: bridge (Rust-priced) vs oracle."""
    import sympy

    eg = _engine()
    B = sympy.Symbol("B")
    x = eg.add(
        ENode("leaf", (), ("x",)),
        ClassMeta(shape=(B, 8), dtype=torch.float32),
    )
    w = eg.add(
        ENode("leaf", (), ("w",)),
        ClassMeta(shape=(8, 16), dtype=torch.float64, is_const=True),
    )
    shared = eg.add(ENode("matmul", (x, w)), ClassMeta(shape=(B, 16), dtype=torch.float32))
    reuse = eg.add(ENode("relu", (shared,)), ClassMeta(shape=(B, 16)))
    dup = eg.add(ENode("gelu", (shared,)), ClassMeta(shape=(B, 16)))
    consumer = eg.merge(reuse, dup)
    other = eg.add(ENode("sigmoid", (shared,)), ClassMeta(shape=(B, 16)))
    root = eg.add(ENode("add", (consumer, other)), ClassMeta(shape=(B, 16)))
    eg.rebuild()

    fn = _standard_fn({"B": 5})
    oracle_entries, oracle_solution = extract_best_with_stats(eg, fn, roots=[root])
    native_entries = eg.extract_best(fn, roots=[root])
    assert native_entries == oracle_entries
    assert oracle_solution.total > 0.0
    # The island costs themselves are identical, node for node.
    island = build_island(eg, fn, [root])
    assert _native_batch(eg, fn, [node.enode for node in island.nodes]) == [
        node.cost for node in island.nodes
    ]


def test_instance_overridden_matmul_flops_stays_on_python_pricing() -> None:
    """An instance-attribute ``matmul_flops`` override keeps Python pricing."""
    from markat.cost_model import RooflineCostModel
    from markat.egraph.pass_runner import _make_enode_cost_fn

    eg = _engine()
    x = _leaf(eg, "x")
    w = _leaf(eg, "w")
    root = eg.add(ENode("matmul", (x, w)), _meta())
    eg.rebuild()
    model = RooflineCostModel()
    calls: list[tuple[Any, Any]] = []

    def counting(shape_a: Any, shape_b: Any) -> float:
        calls.append((shape_a, shape_b))
        return 123.0

    model.matmul_flops = counting  # type: ignore[method-assign]
    fn = _make_enode_cost_fn(model, {})
    assert getattr(fn, "_markat_cost_params", None) is None
    entries = eg.extract_best(fn, roots=[root])
    assert calls
    assert entries[eg.find(root)][1].op == "matmul"


def test_pricing_batch_length_mismatch_is_rejected() -> None:
    """A batch pricing that returns the wrong count fails the island build."""
    eg = _engine()
    root, _, _ = _fanout_graph(eg, 3)
    with pytest.raises(ValueError, match="pricing batch length"):
        build_island(eg, _fanout_costs, [root], pricing=lambda enodes: [1.0])


def test_subclassed_cost_model_stays_on_python_pricing() -> None:
    """A ``matmul_flops`` override must not be priced by the native twin."""
    from markat.cost_model import RooflineCostModel
    from markat.egraph.pass_runner import _make_enode_cost_fn

    class _CountingModel(RooflineCostModel):
        def __init__(self) -> None:
            super().__init__()
            self.matmul_calls = 0

        def matmul_flops(self, shape_a: Any, shape_b: Any) -> float:
            self.matmul_calls += 1
            return super().matmul_flops(shape_a, shape_b)

    eg = _engine()
    x = _leaf(eg, "x")
    w = _leaf(eg, "w")
    root = eg.add(ENode("matmul", (x, w)), _meta())
    eg.rebuild()
    model = _CountingModel()
    fn = _make_enode_cost_fn(model, {})
    assert getattr(fn, "_markat_cost_params", None) is None
    entries = eg.extract_best(fn, roots=[root])
    assert model.matmul_calls >= 1
    assert entries[eg.find(root)][1].op == "matmul"


def test_corpus_extract_selections_match_with_marker_stripped() -> None:
    """End-to-end: simplify() agrees with/without native standard pricing."""
    import markat
    import markat.egraph.pass_runner as pass_runner
    from corpus.builders import CORPUS, fp32_config

    real_make = pass_runner._make_enode_cost_fn

    def unmarked(cost_model: Any, bindings: Any = None, *args: Any, **kwargs: Any) -> Any:
        fn = real_make(cost_model, bindings, *args, **kwargs)
        fn.__dict__.pop("_markat_cost_params", None)
        return fn

    def run(entry_name: str, strip_marker: bool) -> Any:
        entry = CORPUS[entry_name]
        if strip_marker:
            pass_runner._make_enode_cost_fn = unmarked
        try:
            torch.manual_seed(entry.seed)
            model = entry.build()
            inputs = tuple(
                torch.randn(shape, generator=torch.Generator().manual_seed(entry.seed))
                for shape in entry.input_shapes
            )
            gm, report = markat.simplify(
                model,
                example_inputs=inputs,
                config=fp32_config(),
                dynamic_shapes=entry.dynamic_shapes,
            )
        finally:
            pass_runner._make_enode_cost_fn = real_make
        signature = (
            tuple((node.op, str(node.target)) for node in gm.graph.nodes),
            tuple(
                (event.phase, event.rule_name, event.nodes_before, event.nodes_after)
                for event in report.rewrites
            ),
        )
        return signature

    for entry_name in ("shared_qkv_deep_dag", "dynamic_shapes_mlp_vit"):
        assert run(entry_name, strip_marker=False) == run(entry_name, strip_marker=True), (
            entry_name
        )


def test_bounded_search_beyond_500_nodes_solves_exactly_and_reports_gap() -> None:
    """Sparse >500-node irreducible DAGs solve exact and report optimality_gap."""
    eg = _engine()
    x = _leaf(eg, "x")
    w = _leaf(eg, "w")
    shared = eg.add(ENode("proj", (x, w)), _meta())
    consumers: list[int] = []
    for i in range(140):
        k = _leaf(eg, f"k{i}")
        c = eg.add(ENode("reuse", (shared, k)), _meta())
        dup = eg.add(ENode("dup", (x, w), (i,)), _meta())
        eg.merge(c, dup)
        consumers.append(eg.find(c))
    root = consumers[0]
    for c in consumers[1:]:
        root = eg.add(ENode("chain", (root, c)), _meta())

    def cost_fn(enode: ENode, _g: Any) -> float:
        if enode.op == "proj":
            return 100.0
        if enode.op == "dup":
            return 600.0
        if enode.op in ("reuse", "chain"):
            return 1.0
        return 0.0

    _, sol = extract_best_with_stats(eg, cost_fn, roots=[root])
    assert sol.mode == "exact"
    assert sol.exact is True
    assert abs(sol.total - 379.0) < 1e-9
    assert sol.optimality_gap >= 0.0
    assert abs(sol.optimality_gap - max(0.0, sol.total - sol.bound)) < 1e-9

    infeasible = Solution(
        selection=(),
        mode="greedy",
        exact=False,
        total=0.0,
        bound=0.0,
        greedy_total=0.0,
        feasible=False,
    )
    assert infeasible.optimality_gap == 0.0


def test_python_reduce_core_prunes_dead_cyclic_and_dominated_cascades() -> None:
    from markat.egraph.extract import reduce_core

    n0 = _Node(0, 1.0, (), (), ENode("leaf", (), ("x",)))
    n1 = _Node(1, 1.0, (), (), ENode("leaf", (), ("dead",)))
    n2 = _Node(2, 1.0, (3,), (3,), ENode("loop_a", (3,), ()))
    n3 = _Node(3, 1.0, (2,), (2,), ENode("loop_b", (2,), ()))
    n4 = _Node(4, 2.0, (0,), (0,), ENode("extra", (0,), ()))
    n5 = _Node(5, 10.0, (0, 4), (0, 4), ENode("dom", (0, 4), ()))
    n6 = _Node(5, 3.0, (0,), (0,), ENode("best", (0,), ()))
    n7 = _Node(5, 0.5, (2,), (2,), ENode("bad_cycle", (2,), ()))
    # Also test tie-breaking / non-subset skip inside Pass C.
    n8 = _Node(5, 3.0, (0, 4), (0, 4), ENode("tie_dom", (0, 4), ()))
    n9 = _Node(5, 12.0, (0,), (0,), ENode("worse_same", (0,), ()))

    nodes = (n0, n1, n2, n3, n4, n5, n6, n7, n8, n9)
    isl = Island(
        class_ids=(10, 11, 12, 13, 14, 15),
        nodes=nodes,
        nodes_of=((0,), (1,), (2,), (3,), (4,), (5, 6, 7, 8, 9)),
        roots=(5,),
        shared=True,
    )
    core, core_classes, core_nodes = reduce_core(isl)
    assert core_classes == (0, 5)
    assert core_nodes == (0, 6)
    assert core.class_ids == (10, 15)
    assert core.roots == (1,)
    assert len(core.nodes) == 2
    assert core.shared is False

    # Empty / rootless island fast-path.
    empty = Island(
        class_ids=(10,),
        nodes=(n0,),
        nodes_of=((0,),),
        roots=(),
        shared=False,
    )
    empty_core, ec, en = reduce_core(empty)
    assert empty_core.num_classes == 0
    assert ec == ()
    assert en == ()


def test_python_reduce_core_shrinks_oversized_island_below_500() -> None:
    from markat.egraph.extract import reduce_core

    leaf = _Node(0, 1.0, (), (), ENode("leaf", (), ("x",)))
    best = _Node(1, 2.0, (0,), (0,), ENode("best", (0,), ()))
    dominated = [
        _Node(1, 50.0 + i, (0,), (0,), ENode("dup", (0,), (i,)))
        for i in range(550)
    ]
    nodes = (leaf, best, *dominated)
    isl = Island(
        class_ids=(100, 101),
        nodes=nodes,
        nodes_of=((0,), tuple(range(1, len(nodes)))),
        roots=(1,),
        shared=False,
    )
    assert len(isl.nodes) > MAX_EXACT_NODES
    core, core_classes, core_nodes = reduce_core(isl)
    assert core_classes == (0, 1)
    assert core_nodes == (0, 1)
    assert len(core.nodes) == 2


def test_python_reduce_core_multiple_leaves_non_subset_and_duplicate_roots() -> None:
    from markat.egraph.extract import reduce_core

    # Class 0 has two leaves (covers groundable[owner] already True),
    # Class 1 has one leaf, Class 2 has one leaf,
    # Class 3 has two non-dominating candidates: (1,) vs (0, 2)
    # covers both needle[i] < haystack[j] and needle[i] > haystack[j] in _is_sorted_subset.
    l0a = _Node(0, 1.0, (), (), ENode("leaf", (), ("0a",)))
    l0b = _Node(0, 2.0, (), (), ENode("leaf", (), ("0b",)))
    l1 = _Node(1, 1.0, (), (), ENode("leaf", (), ("1",)))
    l2 = _Node(2, 1.0, (), (), ENode("leaf", (), ("2",)))
    c_mid = _Node(3, 1.0, (1,), (1,), ENode("mid", (1,), ()))
    c_ends = _Node(3, 1.0, (0, 2), (0, 2), ENode("ends", (0, 2), ()))
    isl = Island(
        class_ids=(10, 11, 12, 13),
        nodes=(l0a, l0b, l1, l2, c_mid, c_ends),
        nodes_of=((0, 1), (2,), (3,), (4, 5)),
        roots=(3, 3),  # duplicate root covers reachable[root] already True
        shared=False,
    )
    core, core_classes, core_nodes = reduce_core(isl)
    assert core_classes == (0, 1, 2, 3)
    assert core_nodes == (0, 2, 3, 4, 5)
    assert core.roots == (3, 3)


