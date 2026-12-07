# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Acceptance tests for single-payment (DAG) extraction (MKT-203).

The pre-MKT-203 extractor optimised a per-e-class *tree* cost: every edge added
the child's whole subtree cost, so a shared e-class was charged once per parent.
The tests below measure that over-charge, prove the DAG extractor's optimality
against an exhaustive oracle on small islands, pin the acyclicity rejection, and
measure the latency gate on a 32-layer Transformer-shaped island.

The latency gate measures **process/thread CPU time** with the same
`QueryThreadCycleTime` clock as the MKT-201 saturation benchmark: wall time lets
a co-scheduled process turn a measurement into noise, CPU time counts only the
cycles the extractor actually executes.
"""

from __future__ import annotations

import itertools
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable

import pytest
import torch

from markat.egraph import _rs_bridge
from markat.egraph.core import ClassMeta, EGraph, ENode
from markat.egraph.extract import (
    EXACT_BUDGET_SECONDS,
    MAX_EXACT_NODES,
    Island,
    _Node,
    _branch_and_bound,
    _components,
    _greedy,
    _solve_single,
    _tree_extract,
    build_island,
    extract_best,
    extract_best_with_stats,
    solve_island,
)
from markat.egraph.pass_runner import _fixed_selection_cost

HAVE_RS = _rs_bridge.rust_extension_available()
if _rs_bridge.require_rust_extension() and not HAVE_RS:
    raise RuntimeError(
        "MARKAT_REQUIRE_RS is set but markat._egraph_rs is not importable: the "
        "DAG-extraction engine-parameterized tests would silently degrade to the "
        "reference engine. Install the built wheel or unset MARKAT_REQUIRE_RS."
    )
ENGINE_NAMES = ["python"] + (["rust"] if HAVE_RS else [])

LATENCY_LIMIT_S = 0.025


def _make_cpu_clock():
    """CPU seconds at the finest clock available (see MKT-201 benchmark gate)."""
    if sys.platform != "win32":  # pragma: no cover - CI-only branch
        return time.process_time
    try:  # pragma: no cover - Windows-only clock
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetCurrentThread.restype = wintypes.HANDLE
        query = kernel32.QueryThreadCycleTime
        query.argtypes = [wintypes.HANDLE, ctypes.POINTER(ctypes.c_ulonglong)]
        query.restype = wintypes.BOOL
        handle = kernel32.GetCurrentThread()
        value = ctypes.c_ulonglong()

        def cycles() -> int | None:
            if not query(handle, ctypes.byref(value)):
                return None
            return value.value

        start_cycles = cycles()
        if start_cycles is None:
            return time.process_time
        start = time.perf_counter()
        while time.perf_counter() - start < 0.05:
            pass
        rate = (cycles() - start_cycles) / (time.perf_counter() - start)
    except (AttributeError, OSError):  # pragma: no cover - old Windows fallback
        return time.process_time

    def cpu_seconds() -> float:  # pragma: no cover - Windows-only clock
        current = cycles()
        return time.process_time() if current is None else current / rate

    return cpu_seconds


CPU_SECONDS = _make_cpu_clock()


def _engine(name: str) -> Any:
    if name == "rust":
        if not HAVE_RS:
            raise RuntimeError("the Rust engine was requested but is not installed")
        return _rs_bridge.EGraphEngine()
    return EGraph()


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


def test_tree_extraction_double_counts_a_shared_projection() -> None:
    """Measured: the reference tree price is 159, the DAG optimum is 119."""
    eg = EGraph()
    root, shared, consumers = _fanout_graph(eg, 10)

    tree_selection = _reference_tree_selection(eg, _fanout_costs)
    tree_artifact = _selected_artifact_cost(eg, tree_selection, root, _fanout_costs)
    assert tree_artifact == 159.0
    assert {tree_selection[eg.find(c)][1].op for c in consumers} == {
        f"dup{i}" for i in range(10)
    }

    entries, solution = extract_best_with_stats(eg, _fanout_costs, roots=[root])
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
    eg = EGraph()
    root, shared, consumers = _fanout_graph(eg, 10)
    entries, solution = extract_best_with_stats(eg, _fanout_costs, roots=[root])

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


@pytest.mark.parametrize("engine", ENGINE_NAMES)
def test_nested_root_is_shared_and_solved_as_a_dag(engine: str) -> None:
    """Regression: a root consumed by another root must not route to the tree."""
    eg = _engine(engine)
    a, s = _nested_root_graph(eg)
    island = build_island(eg, _nested_root_costs, [a, s])
    assert island.shared is True
    assert set(island.roots) == {
        island.class_ids.index(a),
        island.class_ids.index(s),
    }

    entries, solution = extract_best_with_stats(eg, _nested_root_costs, roots=[a, s])
    assert solution.mode != "tree"
    assert solution.exact is True
    assert solution.total == 3.0
    assert solution.total < 4.0
    assert entries[a][1].op == "inner"
    assert entries[s][1].op == "leaf_s"
    assert entries[a][0] == 3.0


@pytest.mark.parametrize("engine", ENGINE_NAMES)
def test_diamond_is_globally_minimal_and_proved_by_exhaustion(engine: str) -> None:
    eg = _engine(engine)
    root, left, right, shared = _diamond_graph(eg)
    island = build_island(eg, _diamond_costs, [root])
    oracle = _brute_force_cost(island)
    assert oracle == 12.0

    entries, solution = extract_best_with_stats(eg, _diamond_costs, roots=[root])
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
    """A 1 + 1 + 1 cycle beats every acyclic option and must be rejected."""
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
    solution = solve_island(island)
    assert solution.mode == "exact"
    assert solution.total == oracle
    chosen = {owner: solution.selection[owner] for owner in range(4)}
    assert chosen[3] is not None
    assert not (chosen[1] == 1 and chosen[2] == 3)


@pytest.mark.parametrize("seed", range(60))
def test_exact_solver_matches_exhaustive_oracle(seed: int) -> None:
    """Random small islands: the exact cost equals brute force over all selections."""
    island = _random_island(seed)
    oracle = _brute_force_cost(island)
    solution = _solve_single(island, 1.0, 10**6)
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
    island: Island, budget: float, max_exact_nodes: int
) -> tuple[list[int | None], str, bool, float, float, float]:
    """Run the native solver directly on an island built by the reference."""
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
        budget,
    )


@pytest.mark.parametrize("seed", range(40))
def test_random_cyclic_islands_agree_across_engines(seed: int) -> None:
    """Fuzz cycles, self-loops, and duplicate refs; both engines prove the oracle."""
    island = _random_island(seed)
    oracle = _brute_force_cost(island)
    reference = solve_island(island, budget_seconds=1.0, max_exact_nodes=10**6)
    assert reference.exact is True
    assert reference.total == pytest.approx(oracle, abs=1e-12)
    assert reference.bound <= reference.total + 1e-12
    if not HAVE_RS:
        return
    selection, mode, exact, total, bound, greedy_total = _rust_solve(
        island, 1.0, 10**6
    )
    assert tuple(selection) == reference.selection
    assert mode == reference.mode
    assert exact is reference.exact is True
    assert total == pytest.approx(reference.total, abs=1e-12)
    assert bound == pytest.approx(reference.bound, abs=1e-12)
    assert greedy_total == pytest.approx(reference.greedy_total, abs=1e-12)


@pytest.mark.parametrize("seed", range(40))
def test_random_islands_agree_on_the_greedy_fallback(seed: int) -> None:
    """The native greedy evaluates exactly the reference's two rounds."""
    island = _random_island(seed)
    reference = solve_island(island, budget_seconds=1.0, max_exact_nodes=0)
    if not HAVE_RS:
        return
    selection, mode, exact, total, bound, greedy_total = _rust_solve(island, 1.0, 0)
    assert tuple(selection) == reference.selection
    assert mode == reference.mode
    assert exact is reference.exact
    assert total == pytest.approx(reference.total, abs=1e-12)
    assert bound == pytest.approx(reference.bound, abs=1e-12)
    assert greedy_total == pytest.approx(reference.greedy_total, abs=1e-12)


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
    exact = solve_island(island)
    assert exact.mode == "exact"
    assert exact.total == 11.0
    assert exact.greedy_total == 12.0

    # max_exact_nodes=0 forces the documented greedy fallback path.
    first = solve_island(island, max_exact_nodes=0)
    second = solve_island(island, max_exact_nodes=0)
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
    solution = solve_island(island, max_exact_nodes=0)
    assert solution.mode == "greedy"
    assert solution.total == solution.greedy_total == 21.0
    exact = solve_island(island)
    assert exact.total == 12.0
    assert exact.total < solution.total


def test_budget_exhaustion_falls_back_to_greedy() -> None:
    """A zero CPU budget forces the fallback without waiting for the clock."""
    eg = EGraph()
    root = _chained_transformer_graph(eg, layers=32, fanout=3)
    island = build_island(eg, _layer_costs, [root])
    assert len(island.nodes) <= MAX_EXACT_NODES
    exhausted = solve_island(island, budget_seconds=0.0)
    assert exhausted.mode == "greedy"
    assert exhausted.exact is False


# ---------------------------------------------------------------------------
# 500-node exactness and the latency gate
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
    eg = EGraph()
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
    solution = solve_island(island)
    assert solution.mode == "exact"
    assert solution.exact is True
    assert solution.total == 62.0 * 12.0


def test_single_connected_component_above_the_size_gate_uses_greedy() -> None:
    """One 502-node component (not 62 islands) is over the gate and documented."""
    eg = EGraph()
    root = _chained_transformer_graph(eg, layers=25, fanout=5)
    island = build_island(eg, _layer_costs, [root])
    assert len(island.nodes) == 502
    assert len(_components(island)) == 1

    solution = solve_island(island)
    assert solution.mode == "greedy"
    assert solution.exact is False
    assert solution.total == solution.greedy_total
    assert solution.total == 25.0 * (1000.0 + 5.0 * 10.0 + 4.0 * 1.0)
    assert solution.bound <= solution.total


def _chained_solve_cpu_ms(engine: str, layers: int, fanout: int) -> float:
    """Measure uninstrumented ``solve_island`` CPU time in ms (best of 5)."""
    test_file = Path(__file__).resolve()
    repo = test_file.parents[1]
    script = (
        "import runpy\n"
        f"ns = runpy.run_path({str(test_file)!r})\n"
        f"eg = ns['_engine']({engine!r})\n"
        f"root = ns['_chained_transformer_graph'](eg, {layers}, {fanout})\n"
        "island = ns['build_island'](eg, ns['_layer_costs'], [root])\n"
        "clock = ns['CPU_SECONDS']\n"
        "best = float('inf')\n"
        "for _ in range(5):\n"
        "    start = clock()\n"
        "    if " + f"{engine!r} == 'rust':\n"
        "        sol = ns['_rust_solve'](island, 0.02, ns['MAX_EXACT_NODES'])\n"
        "        assert sol[1] == 'exact' and sol[2] is True\n"
        "    else:\n"
        "        sol = ns['solve_island'](island)\n"
        "        assert sol.mode == 'exact' and sol.exact is True\n"
        "    best = min(best, clock() - start)\n"
        "print(best * 1e3)\n"
    )
    env = dict(os.environ)
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = os.pathsep.join(
        part for part in (str(repo / "src"), existing) if part
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return float(completed.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize("engine", ENGINE_NAMES)
@pytest.mark.parametrize(
    "layers,fanout,expected_nodes",
    [
        (24, 3, 290),
        (18, 4, 290),
        (32, 3, 386),
        (24, 5, 482),
    ],
)
def test_chained_islands_under_five_hundred_nodes_solve_exact_within_budget(
    engine: str, layers: int, fanout: int, expected_nodes: int
) -> None:
    """Single-component chained islands <= 500 nodes close with exact=True < 20 ms."""
    eg = _engine(engine)
    root = _chained_transformer_graph(eg, layers=layers, fanout=fanout)
    island = build_island(eg, _layer_costs, [root])
    assert len(island.nodes) == expected_nodes
    assert len(island.nodes) <= MAX_EXACT_NODES
    assert len(_components(island)) == 1
    expected_total = float(layers * (1000.0 + fanout * 10.0 + (fanout - 1) * 1.0))

    if engine == "rust":
        selection, mode, exact, total, bound, greedy_total = _rust_solve(
            island, EXACT_BUDGET_SECONDS, MAX_EXACT_NODES
        )
        ref = solve_island(island)
        assert tuple(selection) == ref.selection
    else:
        solution = solve_island(island)
        mode = solution.mode
        exact = solution.exact
        total = solution.total
        bound = solution.bound
        greedy_total = solution.greedy_total

    assert mode == "exact"
    assert exact is True
    assert total == pytest.approx(expected_total, abs=1e-12)
    assert bound == pytest.approx(expected_total, abs=1e-9)
    assert bound <= total + 1e-12
    assert greedy_total == pytest.approx(expected_total, abs=1e-12)

    measured_ms = _chained_solve_cpu_ms(engine, layers, fanout)
    assert measured_ms < EXACT_BUDGET_SECONDS * 1e3, (
        f"{engine} ({layers}, {fanout}) took {measured_ms:.3f} ms >= 20 ms"
    )


_fake_clock_origin = [0.0]


@pytest.mark.parametrize("engine", ENGINE_NAMES)
def test_fano_island_with_exhausted_budget_reports_greedy_not_exact(engine: str) -> None:
    """A budget-exhausted search takes the timed-out branch: greedy, exact=False.

    The Fano-plane island's Lagrangian relaxation is non-integral, so the root
    bound cannot close it and the search must branch. With a budget of 1e-9 s
    the check after the root relaxation fires at the second expansion — this
    pins the timed-out branch deterministically on every OS and host speed.
    """
    import time as time_module

    import markat.egraph.extract as extract_module

    real_clock = time_module.perf_counter
    monkey = pytest.MonkeyPatch()
    monkey.setattr(
        extract_module.time,
        "process_time",
        lambda: (real_clock() - _fano_clock_origin[0]) * 100.0,
    )
    try:
        eg = _engine(engine)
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

        _fano_clock_origin[0] = real_clock()
        if engine == "rust":
            _selection, mode, exact, total, _bound, _greedy = _rust_solve(
                island, 1e-9, MAX_EXACT_NODES
            )
        else:
            solution = solve_island(island, budget_seconds=1e-9)
            mode, exact, total = (
                solution.mode,
                solution.exact,
                solution.total,
            )
        assert mode == "greedy"
        assert exact is False
        # The greedy fallback is bounded by the tree artifact: never worse.
        assert total <= 2.0 * (7.0 * fac_cost + 7.0 * 0.1 + 6.0 * 0.5) + 1e-9
    finally:
        monkey.undo()


_fano_clock_origin = [0.0]


@pytest.mark.parametrize("engine", ENGINE_NAMES)
def test_disjoint_chained_or_branches_solve_exact_via_lagrangian_bound(
    engine: str,
) -> None:
    """Two disjoint 10-layer chains under one OR-root (must[root] == {root})."""
    eg = _engine(engine)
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

    ref = solve_island(island, budget_seconds=1.0)
    assert ref.mode == "exact"
    assert ref.exact is True
    assert ref.total == pytest.approx(expected, abs=1e-12)
    assert ref.bound <= ref.total + 1e-12

    if engine == "rust":
        selection, mode, exact, total, bound, _ = _rust_solve(
            island, 1.0, MAX_EXACT_NODES
        )
        assert tuple(selection) == ref.selection
        assert mode == "exact"
        assert exact is True
        assert total == pytest.approx(ref.total, abs=1e-12)
        assert bound == pytest.approx(ref.bound, abs=1e-12)


@pytest.mark.parametrize("engine", ENGINE_NAMES)
def test_partial_sharing_chained_island_redistributes_multipliers(
    engine: str,
) -> None:
    """3 consumers share qkv while 2 consumers take a cheaper direct option."""
    eg = _engine(engine)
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

    ref = solve_island(island, budget_seconds=1.0)
    assert ref.mode == "exact"
    assert ref.exact is True
    assert ref.total == pytest.approx(expected, abs=1e-12)
    assert ref.bound == pytest.approx(expected, abs=1e-9)

    if engine == "rust":
        selection, mode, exact, total, bound, _ = _rust_solve(
            island, 1.0, MAX_EXACT_NODES
        )
        assert tuple(selection) == ref.selection
        assert mode == "exact"
        assert exact is True
        assert total == pytest.approx(expected, abs=1e-12)
        assert bound == pytest.approx(ref.bound, abs=1e-12)


@pytest.mark.parametrize("engine", ENGINE_NAMES)
def test_fano_steiner_integrality_gap_island_and_boundary_costs(
    engine: str,
) -> None:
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
    # expansions / 0.07-0.11 s on a fast host; the 4.0 s budget keeps the
    # exactness assertion stable on the slowest CI cores). Latency is gated
    # separately by the 32-layer test against the 20 ms product budget.
    ref = solve_island(island, budget_seconds=4.0)
    assert ref.mode == "exact"
    assert ref.exact is True
    assert ref.total == pytest.approx(expected, abs=1e-11)
    assert ref.bound <= ref.total

    if engine == "rust":
        selection, mode, exact, total, bound, _ = _rust_solve(
            island, 1.0, MAX_EXACT_NODES
        )
        assert tuple(selection) == ref.selection
        assert mode == "exact"
        assert exact is True
        assert total == pytest.approx(ref.total, abs=1e-12)
        assert bound == pytest.approx(ref.bound, abs=1e-12)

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
    sol_b = solve_island(boundary, budget_seconds=1.0)
    assert sol_b.exact is True
    assert sol_b.total == 6.0
    sel_b, best_b, exact_b, _, _ = _branch_and_bound(
        boundary, [0, None, 0, 2, 3], 10.0, time.process_time() + 1.0, 100
    )
    assert exact_b is True
    assert best_b == 6.0
    assert sel_b is not None

    # Required class with only infinite-cost candidates when incumbent_total is also inf.
    inf_req = _island_from_nodes(
        3,
        [
            (0, 0.0, ()),
            (1, float("inf"), (0,)),
            (2, 1.0, (0, 1)),
        ],
        (2,),
    )
    sel_inf, best_inf, exact_inf, _, bound_inf = _branch_and_bound(
        inf_req, [0, 1, 2], float("inf"), time.process_time() + 1.0, 100
    )
    assert exact_inf is True
    assert best_inf == float("inf")
    assert bound_inf == float("inf")
    assert sel_inf == [0, 1, 2]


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


def _full_extraction_cpu_ms(engine: str) -> float:
    """Measure the full public extraction in an uninstrumented subprocess.

    Coverage tracing slows the pure-Python extractor by ~3x, so timing the
    25 ms product gate in the coverage-enabled test process would measure the
    tracer rather than the algorithm. The child imports the worktree sources,
    rebuilds the same 32-layer graph through the public API, and reports the
    best of five full-region CPU times; the parent asserts the 25 ms gate on
    that number.
    """
    test_file = Path(__file__).resolve()
    repo = test_file.parents[1]
    script = (
        "import runpy\n"
        f"ns = runpy.run_path({str(test_file)!r})\n"
        f"eg = ns['_engine']({engine!r})\n"
        "root = ns['_chained_transformer_graph'](eg, 32, 5)\n"
        "costs = ns['_layer_costs']\n"
        "clock = ns['CPU_SECONDS']\n"
        "best = float('inf')\n"
        "for _ in range(5):\n"
        "    start = clock()\n"
        "    eg.extract_best(costs, roots=[root])\n"
        "    best = min(best, clock() - start)\n"
        "print(best * 1e3)\n"
    )
    env = dict(os.environ)
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = os.pathsep.join(
        part for part in (str(repo / "src"), existing) if part
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return float(completed.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize("engine", ENGINE_NAMES)
def test_thirty_two_layer_island_latency(engine: str) -> None:
    """32 layers x 5-way shared QKV fanout, 642 candidate e-nodes.

    The island is above the exact-solver size gate (500 candidate e-nodes), so
    the documented deterministic greedy path answers it. The timed region is the
    **full public extraction** — island construction, solving, and annotation —
    on a pre-built graph, which is what production pays. It is measured in an
    uninstrumented subprocess so branch-coverage tracing cannot inflate it; the
    clock is the MKT-201 process-CPU clock, so a co-scheduled process cannot
    inflate it either. The 25 ms floor is the acceptance gate; the measured value
    is reported.
    """
    eg = _engine(engine)
    root = _chained_transformer_graph(eg, layers=32, fanout=5)
    island = build_island(eg, _layer_costs, [root])
    assert len(island.nodes) == 642
    assert len(island.nodes) > MAX_EXACT_NODES
    expected = 32.0 * (1000.0 + 5.0 * 10.0 + 4.0 * 1.0)

    measured_ms = _full_extraction_cpu_ms(engine)

    solution = solve_island(island)
    assert solution.mode == "greedy"
    assert solution.total == expected
    assert solution.bound <= solution.total

    assert measured_ms < LATENCY_LIMIT_S * 1e3, f"measured {measured_ms:.3f} ms"
    print(f"{engine} 32-layer full extraction: {measured_ms:.3f} ms (gate 25 ms)")


def test_default_roots_tolerate_a_rank_increasing_edge() -> None:
    """A node may reference a class resolved at a deeper rank; roots stay sound."""
    eg = EGraph()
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
    eg = EGraph()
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
    solution = solve_island(island)
    assert solution.selection == (0, None, 1)
    assert solution.total == 3.0


def test_nested_roots_annotate_once() -> None:
    """A root reached from another root is ordered once and priced once."""
    eg = EGraph()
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
    eg = EGraph()
    root, _, _ = _fanout_graph(eg, 10)
    island = build_island(eg, _fanout_costs, [root])
    tree_selection, _ = _tree_extract(island)
    incumbent, total = _greedy(island, tree_selection)
    import time as _time

    # With Lagrangian relaxation, the 10-way fanout closes at expansion 1; a
    # zero expansion cap forces immediate fallback, and a suboptimal-incumbent
    # island with max_expansions=1 stops at expansion 2.
    closed_sel, closed_best, closed_exact, closed_exp, _ = _branch_and_bound(
        island, incumbent, total, _time.process_time() + 1.0, 1
    )
    assert closed_sel is not None
    assert closed_exact is True
    assert closed_exp == 1
    assert closed_best == total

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
    gap_tree, _ = _tree_extract(gap_island)
    gap_inc, gap_tot = _greedy(gap_island, gap_tree)
    selection, best, exact, expansions, bound = _branch_and_bound(
        gap_island, gap_inc, gap_tot, _time.process_time() + 1.0, 1
    )
    assert selection is None
    assert exact is False
    assert expansions == 2
    assert best == gap_tot == 12.0
    assert bound >= 0.0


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
    solution = solve_island(island, max_exact_nodes=0)
    assert solution.mode == "tree"
    assert solution.exact is True
    assert solution.total == 3.0
    assert solution.selection == (0, 1, None, None, None, None, None, None)
    assert solution.bound == 3.0
    assert solution.greedy_total == 3.0


@pytest.mark.parametrize("engine", ENGINE_NAMES)
def test_root_without_a_candidate_contributes_nothing(engine: str) -> None:
    """A root with no resolvable derivation is not materialised, cost stays 0."""
    island = _island_from_nodes(2, [(0, 1.0, ())], (1,))
    if engine == "rust":
        selection, mode, exact, total, bound, greedy_total = _rust_solve(
            island, 0.02, MAX_EXACT_NODES
        )
    else:
        solution = solve_island(island)
        selection, mode, exact, total, bound, greedy_total = (
            list(solution.selection),
            solution.mode,
            solution.exact,
            solution.total,
            solution.bound,
            solution.greedy_total,
        )
    assert selection == [None, None]
    assert mode == "tree"
    assert exact is True
    assert total == 0.0
    assert bound == 0.0
    assert greedy_total == 0.0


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
    solution = solve_island(island)
    assert solution.mode == "exact"
    assert solution.exact is True
    assert solution.total == 3.0 + 12.0

    forced = solve_island(island, max_exact_nodes=0)
    assert forced.mode == "greedy"
    assert forced.exact is False
    assert forced.total == 3.0 + 12.0


def test_extract_best_without_stats_matches_the_stats_call() -> None:
    eg = EGraph()
    root, _, _ = _fanout_graph(eg, 10)
    plain = extract_best(eg, _fanout_costs, roots=[root])
    detailed, solution = extract_best_with_stats(eg, _fanout_costs, roots=[root])
    assert {key: value[1].op for key, value in plain.items()} == {
        key: value[1].op for key, value in detailed.items()
    }
    assert solution.total == 119.0
    assert extract_best(EGraph(), _fanout_costs) == {}


def test_annotation_covers_full_cost_blocks() -> None:
    """A wide island's deep closures fill whole 64-class cost blocks."""
    eg = EGraph()
    root = _chained_transformer_graph(eg, layers=32, fanout=5)
    entries, solution = extract_best_with_stats(eg, _layer_costs, roots=[root])
    assert solution.mode == "greedy"
    assert solution.total == 32.0 * (1000.0 + 5.0 * 10.0 + 4.0 * 1.0)
    assert entries[eg.find(root)][0] == solution.total


def test_tree_island_keeps_the_reference_result() -> None:
    """No sharing: the tree fast path is exact and unchanged."""
    eg = EGraph()
    leaf = _leaf(eg, "x")
    inner = eg.add(ENode("a", (leaf,)), _meta())
    root = eg.add(ENode("b", (inner,)), _meta())
    entries, solution = extract_best_with_stats(eg, lambda enode, graph: 2.0, roots=[root])
    assert solution.mode == "tree"
    assert solution.total == 6.0
    assert entries[root][0] == 6.0
    assert entries[inner][0] == 4.0


# ---------------------------------------------------------------------------
# island construction and routing
# ---------------------------------------------------------------------------


def test_default_roots_cover_every_resolvable_class() -> None:
    eg = EGraph()
    x = _leaf(eg, "x")
    left = eg.add(ENode("left", (x,)), _meta())
    right = eg.add(ENode("right", (x,)), _meta())
    root = eg.add(ENode("combine", (left, right)), _meta())
    island = build_island(eg, lambda enode, graph: 1.0)
    assert set(island.class_ids) == {eg.find(c) for c in (x, left, right, root)}
    assert [island.class_ids[r] for r in island.roots] == [eg.find(root)]
    assert island.shared is True


def test_explicit_roots_exclude_unreachable_classes() -> None:
    eg = EGraph()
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
    eg = EGraph()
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
    assert solve_island(island).selection == ()
    # An explicit root that cannot be resolved is dropped, not priced at
    # infinity.
    explicit = build_island(stub, lambda enode, graph: 1.0, [0, 1])
    assert explicit.class_ids == ()


def test_empty_graph_and_empty_roots() -> None:
    eg = EGraph()
    entries, solution = extract_best_with_stats(eg, lambda enode, graph: 1.0)
    assert entries == {}
    assert solution.selection == ()
    assert solution.total == 0.0
    _leaf(eg, "x")
    island = build_island(eg, lambda enode, graph: 1.0, [])
    assert island.nodes == ()
    assert solve_island(island).selection == ()


def test_annotation_reports_single_payment_subtree_costs() -> None:
    eg = EGraph()
    root, shared, consumers = _fanout_graph(eg, 10)
    entries, solution = extract_best_with_stats(eg, _fanout_costs, roots=[root])
    assert solution.total == 119.0
    # Each consumer's closure is the shared projection plus its own reuse.
    assert {entries[eg.find(c)][0] for c in consumers} == {101.0}
    assert entries[eg.find(shared)][0] == 100.0


# ---------------------------------------------------------------------------
# cross-engine equivalence
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "builder,costs",
    [
        (_diamond_graph, _diamond_costs),
        (lambda eg: _fanout_graph(eg, 6), _fanout_costs),
    ],
)
def test_engines_produce_identical_extraction(
    builder: Callable[[Any], Any], costs: Callable[[ENode, Any], float]
) -> None:
    results = {}
    for name in ENGINE_NAMES:
        eg = _engine(name)
        built = builder(eg)
        root = built[0]
        entries, solution = extract_best_with_stats(eg, costs, roots=[root])
        results[name] = (
            {cid: (round(cost, 12), enode.op) for cid, (cost, enode) in entries.items()},
            solution.mode,
            solution.exact,
            round(solution.total, 12),
            round(solution.greedy_total, 12),
        )
    reference = results["python"]
    for name, value in results.items():
        assert value == reference, name


def test_rust_marshalling_rejects_malformed_islands() -> None:
    if not HAVE_RS:
        # Without the extension the native entry point does not exist; the
        # wheel job exercises this against the real module.
        assert not hasattr(_rs_bridge, "_rs") or _rs_bridge._rs is None
        return
    module = _rs_bridge._rs
    with pytest.raises(ValueError, match="equal length"):
        module.extract_dag(2, [0], [], [[1]], [[1]], [1], 500, 0.02)
    with pytest.raises(ValueError, match="unknown e-class 7"):
        module.extract_dag(2, [7], [1.0], [[]], [[]], [1], 500, 0.02)
    with pytest.raises(ValueError, match="unknown e-class 7"):
        module.extract_dag(2, [0], [1.0], [[7]], [[7]], [1], 500, 0.02)
    with pytest.raises(ValueError, match="root references unknown e-class 9"):
        module.extract_dag(2, [0], [1.0], [[]], [[]], [9], 500, 0.02)


@pytest.mark.parametrize("engine", ENGINE_NAMES)
def test_root_relaxation_runs_before_any_fallback(engine: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """A positive budget must always evaluate the root Lagrangian relaxation.

    The CI runner that motivated this test runs slower cores: setup (the
    dominator fixpoint and dominance pruning on a 482-class island) consumed
    the whole 20 ms budget before the old expansion-1 budget check fired, so
    the solver returned greedy without ever evaluating the root bound that
    closes these islands exactly. The budget gates EXPANSIONS — the root
    relaxation always runs when any positive budget remains.

    The slow host is simulated by a monotonic high-resolution clock that
    advances 100x real time (a fine-grained process clock on a CPU where the
    solver's setup costs 100x more) — deterministic on any OS, unlike relying
    on clock granularity: ``time.process_time`` ticks at 15.6 ms on Windows,
    which let the pre-fix code pass locally.
    """
    import time as time_module

    import markat.egraph.extract as extract_module

    real_clock = time_module.perf_counter
    monkeypatch.setattr(
        extract_module.time,
        "process_time",
        lambda: (real_clock() - _fake_clock_origin[0]) * 100.0,
    )

    eg = _engine(engine)
    root = _chained_transformer_graph(eg, layers=24, fanout=3)
    island = build_island(eg, _layer_costs, [root])
    _fake_clock_origin[0] = real_clock()
    expected_total = 24 * (1000.0 + 3 * 10.0 + 2.0)

    if engine == "rust":
        selection, mode, exact, total, bound, _greedy = _rust_solve(
            island, 1e-9, MAX_EXACT_NODES
        )
        assert mode == "exact"
        assert exact is True
        assert total == pytest.approx(expected_total, abs=1e-12)
    else:
        solution = solve_island(island, budget_seconds=1e-9)
        assert solution.mode == "exact"
        assert solution.exact is True
        assert solution.total == pytest.approx(expected_total, abs=1e-12)
        assert solution.bound == pytest.approx(expected_total, abs=1e-9)
        assert solution.expansions == 1, (
            "the root Lagrangian bound must close these islands at expansion 1"
        )


@pytest.mark.parametrize("engine", ENGINE_NAMES)
def test_zero_budget_still_falls_back_to_greedy_immediately(engine: str) -> None:
    """budget_seconds == 0 means greedy immediately (documented contract)."""
    eg = _engine(engine)
    root = _chained_transformer_graph(eg, layers=24, fanout=3)
    island = build_island(eg, _layer_costs, [root])
    expected_total = 24 * (1000.0 + 3 * 10.0 + 2.0)

    if engine == "rust":
        _selection, mode, exact, total, _bound, _greedy = _rust_solve(
            island, 0.0, MAX_EXACT_NODES
        )
        assert mode == "greedy"
        assert exact is False
        assert total == pytest.approx(expected_total, abs=1e-12)
    else:
        solution = solve_island(island, budget_seconds=0.0)
        assert solution.mode == "greedy"
        assert solution.exact is False
        assert solution.total == pytest.approx(expected_total, abs=1e-12)


def test_budget_cadence_gates_expansions_with_a_step_clock() -> None:
    """The deadline must be consulted every expansion after the root.

    Regression for the review-measured overshoot: with the deadline consulted
    only every 256 expansions, a 20 ms budget overshot to 151-501 ms on Fano
    islands because each expansion's Lagrangian evaluation is ~50x costlier
    than the old depth-1 bound. The step clock advances a fixed 0.01 s per
    ``process_time`` CALL, so expansion counts are deterministic: the 0.02 s
    budget allows exactly two clock calls, and the fallback must fire within
    a handful of expansions (1281 pre-fix).
    """
    import time as time_module

    import markat.egraph.extract as extract_module

    calls = [0]

    def step_clock() -> float:
        calls[0] += 1
        return calls[0] * 0.01

    monkey = pytest.MonkeyPatch()
    monkey.setattr(extract_module.time, "process_time", step_clock)
    try:
        eg = _engine("python")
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

        solution = solve_island(island, budget_seconds=0.02)
        assert solution.mode == "greedy"
        assert solution.exact is False
        assert solution.expansions < 256, (
            f"the budget fired at expansion {solution.expansions}; the "
            "every-expansion cadence must stop the search within a few "
            "expansions of a 0.02 s step-clock budget"
        )
        assert calls[0] > 0
    finally:
        monkey.undo()
