# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Minimum-cost acyclic DAG extraction from e-graphs (MKT-203).

The pre-MKT-203 extractor minimised a *tree* cost per e-class::

    best[c] = min over n in c  [ cost(n) + sum over args(n) of best[arg] ]

Because every edge adds the child's entire subtree cost, an e-class consumed by
``k`` parents had its subtree counted ``k`` times. Extraction then chose, for
each class independently, the e-node that minimised that inflated tree cost.
The spliced graph is a DAG (the emitter memoises by e-class), so the real
artifact paid the shared subtree once, but the *selection* was made against a
price that did not. For shared sub-expressions (a QKV projection consumed by
three heads, a residual branch) the tree price over-charges the sharing rewrite
and a duplicate-compute rewrite wins.

This module implements the single-payment (DAG) objective instead::

    minimise  sum over selected e-nodes n of cost(n)

where exactly one e-node is chosen for every e-class that is materialised, the
materialised set is closed under the chosen e-nodes' children, it contains every
requested root, and the chosen dependency graph is acyclic. A shared e-class's
e-node is therefore paid **once** regardless of fanout.

Three engines share one island model (candidate e-nodes and their costs), so
their results are comparable:

* :func:`_tree_extract` - the reference bottom-up relaxation, exact when the
  island is a tree (every child has at most one parent). Kept as the reference
  behaviour and the incumbent seed. This is the pre-MKT-203 algorithm.
* :func:`_branch_and_bound` - the exact single-payment solver: binary e-node
  selection with a per-class "single payment" closure, mandatory-closure
  dominator propagation (``must[c]``), acyclicity enforced by
  cycle-reachability checks on the partial selection, and a disaggregated
  Lagrangian-relaxation lower bound warm-started by bottom-up dual ascent and
  tightened via projected Polyak subgradient ascent. Exhaustive search territory
  is bounded by ``max_exact_nodes`` and a CPU-time budget; when either is
  exhausted the greedy fallback is returned instead and the result is reported
  as inexact.
* :func:`_greedy` - the deterministic single-payment heuristic: start from the
  tree selection, then repeatedly re-price e-node choices with the shared
  e-classes' costs amortised, keep the best acyclic selection seen. It refuses
  any selection that would close a cycle.

Exactness is a property of a completed search: the enumeration is complete and
the bound is admissible, so a result reported as exact is proven optimal. The
search is exponential in the number of e-classes with several candidate
e-nodes, so an expansive island can reach the budget/expansion cap first; the
deterministic greedy result is then returned and the solution is marked
inexact rather than claiming optimality.

Routing: an island is handed to the tree relaxation only when the tree price is
provably the single-payment price, which requires every e-class to have at most
one consumer *including the roots as consumers*. A root referenced by another
candidate e-node is consumed twice by the tree objective: once as the child of
that e-node and again as its own root. Treating that root as shared routes the
island to the DAG solver, which pays it once. Everything else also goes through
the DAG solver.

The Rust engine implements the same algorithm in ``extract_dag.rs`` and is
authoritative when the compiled extension is active; it receives exactly the
island built here (candidate sets, costs, children, roots) so a completed exact
search selects the same e-nodes. The native solver measures its fallback budget
with a wall clock while this reference measures CPU time, so under host load
the native search can fall back to the deterministic greedy heuristic earlier;
that result is reported as inexact and may differ from the reference selection.
"""

from __future__ import annotations

import math
import struct
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Protocol, Sequence

from markat.egraph.core import ENode

# A solution is compared to the incumbent with this absolute tolerance. It
# matches the reference extractor's strict-improvement comparison; costs are
# work units of order 1e-5, so 1e-12 is far below any meaningful difference and
# only absorbs floating-point summation noise.
TIE_EPS = 1e-12

# Islands above this many candidate e-nodes are always solved by the greedy
# fallback. The exact search is exponential in the number of e-classes with
# more than one candidate e-node, so the size gate keeps a pathological island
# from spending its whole budget before falling back.
MAX_EXACT_NODES = 500

# CPU-time budget for one island (seconds). Measured with ``process_time``-style
# thread CPU time, matching the MKT-201 benchmark gate: wall time would let a
# co-scheduled process turn an exact solve into a fallback.
EXACT_BUDGET_SECONDS = 0.020

# Deterministic work cap for the exact search, independent of the clock. It is
# the primary exactness/fallback switch; the time budget is a safety valve for
# a host that is much slower than the calibration host. Both are reported.
MAX_EXACT_EXPANSIONS = 250_000


class _ClassView(Protocol):
    nodes: dict[ENode, None]
    meta: Any


class _GraphLike(Protocol):  # pragma: no cover - typing-only protocol
    classes: dict[int, Any]

    def find(self, eclass_id: int) -> int: ...


@dataclass(frozen=True)
class _Node:
    """One candidate e-node: owner class, single-payment cost, children."""

    owner: int
    cost: float
    # Children with multiplicity, in canonical argument order. The tree
    # relaxation sums over this tuple, exactly like the reference extractor.
    refs: tuple[int, ...]
    # Distinct children in ascending order. Paying a class once makes the
    # closure a set, so the DAG model uses this view.
    children: tuple[int, ...]
    enode: ENode


@dataclass(frozen=True)
class Island:
    """A self-contained extraction problem.

    ``class_ids`` maps a dense local index to the e-graph representative id.
    ``nodes`` are ordered by owner class index and then by the e-node insertion
    order inside the class, which is the reference engine's visit order; every
    solver below relies on that order for deterministic ties.
    """

    class_ids: tuple[int, ...]
    nodes: tuple[_Node, ...]
    nodes_of: tuple[tuple[int, ...], ...]
    roots: tuple[int, ...]
    shared: bool

    @property
    def num_classes(self) -> int:
        return len(self.class_ids)


@dataclass(frozen=True)
class Solution:
    """A selection over an island, with the provenance of the search."""

    selection: tuple[int | None, ...]
    mode: str
    exact: bool
    # Cost of the selected roots' closure (single payment). ``0.0`` when no
    # root is materialised (an empty island or an island whose roots have no
    # resolvable derivation).
    total: float
    # Admissible lower bound on the optimum. For a completed exact search it is
    # the root bound the search started from; for the greedy fallback it is the
    # sum of the roots' cheapest e-node costs. Never exceeds ``total`` for the
    # non-negative work-unit costs the extractor prices. ``greedy_total`` is the
    # deterministic fallback's cost, so a caller can report the measured
    # optimality gap.
    bound: float
    greedy_total: float
    # Number of B&B expansions the search used. ``1`` means the root
    # Lagrangian bound alone closed the island (the relaxation was integral);
    # larger counts mean the search branched before proving optimality.
    expansions: int = 0


CostFn = Callable[[ENode, Any], float]
Solver = Callable[[Island, float, int], Solution]


# ---------------------------------------------------------------------------
# island construction
# ---------------------------------------------------------------------------


def build_island(
    graph: _GraphLike,
    node_cost_fn: CostFn,
    roots: Sequence[int] | None = None,
) -> Island:
    """Collect the extraction problem for ``roots`` into an :class:`Island`.

    Candidate e-nodes are canonicalised through ``graph.find``. A node whose
    argument resolves to its own class is dropped: it can never appear in an
    acyclic derivation. Classes are then filtered to those with a well-founded
    derivation (some e-node whose children are all well founded); a class whose
    every e-node needs an unresolvable class has no value and is not extractable.

    When ``roots`` is omitted the roots are the derivations' sources under the
    well-founded rank: a class is a root unless a strictly deeper class's
    candidate e-node references it. Walking those parent edges increases the
    rank, so the walk terminates and every resolvable class is reachable from a
    root; the surface therefore covers every class the reference extractor
    returned an entry for.
    """
    live = sorted(cid for cid in graph.classes if graph.find(cid) == cid)
    index_of = {cid: index for index, cid in enumerate(live)}

    # Canonical candidates: (owner, canonical children, e-node). Children are
    # dense live indices after the canonicalisation.
    raw: list[tuple[int, tuple[int, ...], ENode]] = []
    for cid in live:
        owner = index_of[cid]
        for enode in graph.classes[cid].nodes:
            canonical = enode if not enode.args else enode.canonicalize(graph.find)
            args = canonical.args
            # A self reference is a one-node cycle; it can never be selected.
            if cid in args:
                continue
            if any(arg not in index_of for arg in args):
                # ``find`` returned an identifier outside the live set, which
                # only happens for a corrupt/stale graph; such a node cannot be
                # priced. The reference extractor also treats it as unresolved.
                continue  # pragma: no cover - defensive, live ids are canonical
            raw.append(
                (owner, tuple(index_of[arg] for arg in args), canonical)
            )

    nodes_by_owner: list[list[int]] = [[] for _ in live]
    # ``parents_of[child]`` lists the candidate e-nodes that reference it, as
    # (node id, owner). The well-founded relaxation is a worklist over these.
    parents_of: list[list[tuple[int, int]]] = [[] for _ in live]
    unresolved: list[int] = []
    for node_id, (owner, children, _) in enumerate(raw):
        nodes_by_owner[owner].append(node_id)
        distinct = tuple(dict.fromkeys(children))
        unresolved.append(len(distinct))
        for child in distinct:
            parents_of[child].append((node_id, owner))

    # Well-founded derivations: a class is resolvable once one of its e-nodes
    # has only resolvable children. Leaves resolve immediately; a class in a
    # cycle with no leaf exit never resolves. ``rank`` records the level of the
    # e-node that resolved the class, so every resolvable class has at least one
    # candidate e-node whose children all have a strictly smaller rank. That
    # property makes the default-root choice below well founded even when the
    # raw candidate graph contains a cycle among resolvable classes.
    resolvable = [False] * len(live)
    rank = [-1] * len(live)
    queue: deque[int] = deque()
    for owner, entries in enumerate(nodes_by_owner):
        if any(unresolved[node] == 0 for node in entries):
            queue.append(owner)
    while queue:
        owner = queue.popleft()
        if resolvable[owner]:
            continue
        resolving = next(node for node in nodes_by_owner[owner] if unresolved[node] == 0)
        resolvable[owner] = True
        rank[owner] = 1 + max(
            (rank[child] for child in raw[resolving][1]), default=0
        )
        for node_id, parent_owner in parents_of[owner]:
            unresolved[node_id] -= 1
            if unresolved[node_id] == 0 and not resolvable[parent_owner]:
                queue.append(parent_owner)

    resolvable_index = [index for index in range(len(live)) if resolvable[index]]

    if roots is None:
        # A parent edge q -> c is rank-decreasing when ``rank[q] > rank[c]``.
        # Classes with no such parent are the roots: walking those edges
        # strictly increases the rank, so the walk terminates, and every
        # resolvable class is reachable from the terminal root it reaches.
        has_rank_decreasing_parent = [False] * len(live)
        for owner, children, _ in raw:
            if not resolvable[owner]:
                continue
            for child in children:
                if rank[owner] > rank[child]:
                    has_rank_decreasing_parent[child] = True
        root_set = [
            index for index in resolvable_index if not has_rank_decreasing_parent[index]
        ]
    else:
        root_set = []
        for cid in roots:
            root = graph.find(cid)
            index = index_of.get(root)
            if index is not None and resolvable[index]:
                root_set.append(index)
    roots_dense = sorted(set(root_set))

    # Restrict candidates to the closure of the roots. ``by_owner`` is built
    # from the candidate list in insertion order, so the deterministic ordering
    # of the reference extractor is preserved.
    by_owner: dict[int, list[int]] = {owner: [] for owner in resolvable_index}
    for position, (owner, _, _) in enumerate(raw):
        if not resolvable[owner]:
            continue
        by_owner[owner].append(position)

    in_island = set(roots_dense)
    stack = list(roots_dense)
    while stack:
        owner = stack.pop()
        for position in by_owner[owner]:
            for child in raw[position][1]:
                if child not in in_island:
                    in_island.add(child)
                    stack.append(child)

    island_classes = sorted(in_island)
    local_of_global = {index: local for local, index in enumerate(island_classes)}
    class_ids = tuple(live[index] for index in island_classes)

    nodes: list[_Node] = []
    nodes_of_lists: list[list[int]] = [[] for _ in island_classes]
    for owner in island_classes:
        local_owner = local_of_global[owner]
        for position in by_owner[owner]:
            _, children, enode = raw[position]
            local_children = tuple(local_of_global[child] for child in children)
            node_index = len(nodes)
            nodes.append(
                _Node(
                    owner=local_owner,
                    cost=float(node_cost_fn(enode, graph)),
                    refs=local_children,
                    children=tuple(sorted(set(local_children))),
                    enode=enode,
                )
            )
            nodes_of_lists[local_owner].append(node_index)

    # Sharing is a property of the *candidate* graph as consumed by the roots.
    # An e-class referenced by two e-nodes, or twice by one e-node, has more
    # than one parent. A root is also a consumer: when another candidate e-node
    # references it, the tree objective charges the root's subtree on that edge
    # and then charges the root again as a root, while the artifact pays it
    # once. Both cases make the tree price differ from the single-payment price.
    indegree = [0] * len(island_classes)
    for node in nodes:
        for child in node.refs:
            indegree[child] += 1
    root_indices = tuple(local_of_global[index] for index in roots_dense)
    shared = any(count > 1 for count in indegree) or any(
        indegree[root] > 0 for root in root_indices
    )

    return Island(
        class_ids=class_ids,
        nodes=tuple(nodes),
        nodes_of=tuple(tuple(entries) for entries in nodes_of_lists),
        roots=root_indices,
        shared=shared,
    )


# ---------------------------------------------------------------------------
# shared helpers
# ---------------------------------------------------------------------------


def _min_node_cost(island: Island) -> list[float]:
    """Cheapest e-node cost per class (``inf`` for a class without candidates)."""
    result = [float("inf")] * island.num_classes
    for owner, entries in enumerate(island.nodes_of):
        if entries:
            result[owner] = min(island.nodes[node].cost for node in entries)
    return result


def _closure(island: Island, selection: Sequence[int | None]) -> list[int]:
    """Classes materialised by ``selection`` from the island roots, ascending."""
    seen: list[int] = []
    visited = [False] * island.num_classes
    stack = [root for root in island.roots if selection[root] is not None]
    for root in stack:
        visited[root] = True
    while stack:
        owner = stack.pop()
        seen.append(owner)
        node_index = selection[owner]
        if node_index is None:  # pragma: no cover - roots are pre-filtered
            continue
        for child in island.nodes[node_index].children:
            if not visited[child]:
                visited[child] = True
                stack.append(child)
    seen.sort()
    return seen


def _closure_cost(island: Island, selection: Sequence[int | None]) -> float:
    """Single-payment cost of the roots' closure."""
    total = 0.0
    for owner in _closure(island, selection):
        node_index = selection[owner]
        if node_index is not None:  # pragma: no cover - selected graphs are complete
            total += island.nodes[node_index].cost
    return total


def _is_acyclic(island: Island, selection: Sequence[int | None]) -> bool:
    """Whether the roots' closure of ``selection`` is acyclic."""
    state = [0] * island.num_classes  # 0 unseen, 1 on stack, 2 done

    def visit(start: int) -> bool:
        stack: list[tuple[int, int]] = [(start, 0)]
        state[start] = 1
        while stack:
            owner, cursor = stack[-1]
            node_index = selection[owner]
            if node_index is None:  # pragma: no cover - greedy selections are complete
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

    for root in island.roots:
        if state[root] == 0 and not visit(root):
            return False
    return True


# ---------------------------------------------------------------------------
# tree reference extraction
# ---------------------------------------------------------------------------


def _tree_extract(island: Island) -> tuple[list[int | None], list[float]]:
    """Reference bottom-up relaxation with per-edge subtree costs.

    This is the pre-MKT-203 algorithm restricted to one island: a class is
    assigned once every child class has a value, and the class cost is the
    e-node cost plus the sum of its arguments' *subtree* costs. It is exact on
    a tree island and is the incumbent seed everywhere else.

    The relaxation is a worklist (parents are re-evaluated when a child
    improves) instead of a full pass per improvement, so a deep chain resolves
    in linear rather than quadratic time. Costs only decrease and are taken
    with a strict-improvement comparison, so the fixed point and every
    tie-break match the full-pass reference loop.
    """
    best = [float("inf")] * island.num_classes
    chosen: list[int | None] = [None] * island.num_classes
    parents: list[list[int]] = [[] for _ in range(island.num_classes)]
    for node_index, node in enumerate(island.nodes):
        for child in node.children:
            parents[child].append(node_index)

    queue: deque[int] = deque()
    queued: set[int] = set()
    for node_index, node in enumerate(island.nodes):
        if not node.children:
            queue.append(node_index)
            queued.add(node_index)
    while queue:
        node_index = queue.popleft()
        queued.discard(node_index)
        node = island.nodes[node_index]
        owner = node.owner
        total = node.cost
        resolved = True
        for child in node.refs:
            if best[child] == float("inf"):
                resolved = False
                break
            total += best[child]
        if not resolved:
            continue
        if total < best[owner] - TIE_EPS:
            best[owner] = total
            chosen[owner] = node_index
            for parent in parents[owner]:
                if parent not in queued:
                    queued.add(parent)
                    queue.append(parent)
    return chosen, best


# ---------------------------------------------------------------------------
# greedy single-payment heuristic
# ---------------------------------------------------------------------------


def _greedy(island: Island, tree_selection: list[int | None]) -> tuple[list[int | None], float]:
    """Deterministic single-payment greedy with cycle refusal.

    Round 0 is the tree selection. Later rounds re-price every e-node with the
    "free" e-classes treated as already paid: a class in ``free`` contributes
    nothing when a candidate references it, which is the exact benefit sharing
    offers. All shared classes are freed, then only the shared classes the
    previous round actually materialised, so a facility that no consumer wanted
    stops distorting the choice. A candidate selection that is cyclic is
    discarded (the previous best is kept); the tree seed is acyclic by
    construction, so the greedy always returns a valid selection and never
    costs more than the tree artifact.
    """
    min_cost = _min_node_cost(island)
    indegree = [0] * island.num_classes
    for node in island.nodes:
        for child in node.children:
            indegree[child] += 1

    best_selection = list(tree_selection)
    best_total = _closure_cost(island, best_selection)

    def choose(free: set[int]) -> list[int | None]:
        selection: list[int | None] = [None] * island.num_classes
        for owner in range(island.num_classes):
            best_key: tuple[float, int] | None = None
            best_node: int | None = None
            for node_index in island.nodes_of[owner]:
                node = island.nodes[node_index]
                estimate = node.cost
                for child in node.children:
                    if child not in free:
                        estimate += min_cost[child]
                key = (estimate, node_index)
                if best_key is None or key < best_key:
                    best_key = key
                    best_node = node_index
            selection[owner] = best_node
        return selection

    def evaluate(candidate: list[int | None]) -> None:
        """Keep ``candidate`` when it is acyclic and strictly cheaper."""
        nonlocal best_selection, best_total
        if not _is_acyclic(island, candidate):
            return
        total = _closure_cost(island, candidate)
        if total < best_total - TIE_EPS:
            best_selection = candidate
            best_total = total

    shared_classes = {index for index, count in enumerate(indegree) if count > 1}
    # Round 0: the reference tree selection is already the incumbent.
    # Round 1: free every shared class, the optimistic single-payment view.
    evaluate(choose(shared_classes))
    # Round 2: free only the shared classes the best selection materialises, so
    # an unused facility stops attracting consumers.
    materialised = _closure(island, best_selection)
    evaluate(choose({index for index in materialised if indegree[index] > 1}))
    return best_selection, best_total


# ---------------------------------------------------------------------------
# exact branch and bound
# ---------------------------------------------------------------------------


def _truncate_low20_bits(val: float) -> float:
    """Clear the lowest 20 IEEE-754 mantissa bits of a positive finite float."""
    bits = struct.unpack("<Q", struct.pack("<d", val))[0]
    return struct.unpack("<d", struct.pack("<Q", bits & ~0xFFFFF))[0]


def _two_sum(a: float, b: float) -> tuple[float, float]:
    """Error-free IEEE-754 transformation satisfying ``a + b == s + err``."""
    s = a + b
    v = s - a
    return s, (a - (s - v)) + (b - v)


def _compute_must_classes(
    num_classes: int,
    options: list[list[int]],
    node_children: list[tuple[int, ...]],
) -> list[tuple[int, ...]]:
    """Greatest-fixpoint dataflow dominators ``must[c]`` over candidate DAGs."""
    all_bits = (1 << num_classes) - 1
    must = [all_bits] * num_classes
    changed = True
    while changed:
        changed = False
        for c in range(num_classes):
            opts = options[c]
            if not opts:
                nxt = 1 << c
            else:
                inter = all_bits
                for n in opts:
                    ch_union = 0
                    for d in node_children[n]:
                        ch_union |= must[d]
                    inter &= ch_union
                nxt = inter | (1 << c)
            if nxt != must[c]:
                must[c] = nxt
                changed = True
    result: list[tuple[int, ...]] = []
    for c in range(num_classes):
        bits = must[c]
        items: list[int] = []
        while bits:
            low = bits & -bits
            items.append(low.bit_length() - 1)
            bits ^= low
        result.append(tuple(items))
    return result


def _compute_bottom_up_order(
    num_classes: int,
    options: list[list[int]],
    node_children: list[tuple[int, ...]],
) -> list[int]:
    """Order classes ascending by minimum well-founded derivation height."""
    inf_h = num_classes + 1
    height = [inf_h] * num_classes
    changed = True
    while changed:
        changed = False
        for c in range(num_classes):
            for n in options[c]:
                ch = node_children[n]
                if not ch:
                    h = 0
                else:
                    mx = 0
                    ok = True
                    for d in ch:
                        hd = height[d]
                        if hd >= inf_h:
                            ok = False
                            break
                        if hd > mx:
                            mx = hd
                    if not ok:
                        continue
                    h = 1 + mx
                if h < height[c]:
                    height[c] = h
                    changed = True
    order = list(range(num_classes))
    order.sort(key=lambda c: (height[c], c))
    return order


def _branch_and_bound(
    island: Island,
    incumbent: list[int | None],
    incumbent_total: float,
    deadline: float,
    max_expansions: int,
    *,
    zero_budget: bool = False,
) -> tuple[list[int | None] | None, float, bool, int, float]:
    """Exact single-payment search with Lagrangian-relaxation bounding.

    Enumeration variable: for every materialised class, which candidate e-node
    is chosen (at most one, hence the ``z_c`` single-payment indicator is
    implicit - a class is paid exactly once when it is materialised).

    Closure and dominator propagation: choosing e-node ``n`` of class ``c``
    forces every child class ``d`` of ``n`` and every mandatory-closure
    dominator in ``must[d]`` to be materialised.

    Acyclicity constraint: choosing ``n`` is rejected when some child can
    already reach ``c`` through the partially selected graph.

    Bound: disaggregated Lagrangian relaxation dualising ``sum_{n in p: d in
    ch(n)} x_n <= z_d`` with multipliers ``lambda_{p,d} >= 0``, warm-started via
    bottom-up dual ascent and tightened with projected Polyak subgradient
    ascent. ``_two_sum`` accumulation and 1-ULP downward rounding keep the
    dominant dual-sum residual below ``TIE_EPS`` (verified against
    brute-force optima across the test islands); they do not constitute a
    formal IEEE-754 admissibility proof — ``lb_s`` and the per-class
    compensators accumulate naively, and the residual is
    ``n * eps * sum(cost)``, orders of magnitude below ``TIE_EPS`` at the
    documented ~1e-5 work-unit scale. Matches ``extract_dag.rs``.
    """
    num_classes = island.num_classes
    nodes_of = island.nodes_of
    node_cost = [node.cost for node in island.nodes]
    node_children = [node.children for node in island.nodes]
    min_cost = _min_node_cost(island)

    # Dominance pruning. If e-node b's child set is a subset of a's and b costs
    # no more, a can never be part of a cheaper selection.
    options: list[list[int]] = []
    for owner in range(num_classes):
        kept: list[int] = []
        for node_index in nodes_of[owner]:
            dominated = False
            for other in nodes_of[owner]:
                if other == node_index:
                    continue
                if node_cost[other] > node_cost[node_index] + TIE_EPS:
                    continue
                other_set = set(node_children[other])
                if other_set.issubset(node_children[node_index]):
                    if node_cost[other] < node_cost[node_index] - TIE_EPS or other < node_index:
                        dominated = True
                        break
            if not dominated:
                kept.append(node_index)
        options.append(kept)

    selection: list[int | None] = [None] * num_classes
    required = [False] * num_classes
    min_cost = [
        min((node_cost[node] for node in options[owner]), default=float("inf"))
        if options[owner]
        else min_cost[owner]
        for owner in range(num_classes)
    ]

    must_classes = _compute_must_classes(num_classes, options, node_children)
    bottom_up_order = _compute_bottom_up_order(num_classes, options, node_children)

    edge_parent: list[int] = []
    edge_child: list[int] = []
    in_edges_of_child: list[list[tuple[int, int]]] = [[] for _ in range(num_classes)]
    node_edges: list[tuple[tuple[int, int], ...]] = [() for _ in range(len(island.nodes))]

    for p in range(num_classes):
        edge_map: dict[int, int] = {}
        distinct_children = sorted({d for n in options[p] for d in node_children[n]})
        for d in distinct_children:
            eid = len(edge_parent)
            edge_parent.append(p)
            edge_child.append(d)
            in_edges_of_child[d].append((p, eid))
            edge_map[d] = eid
        for n in options[p]:
            node_edges[n] = tuple((d, edge_map[d]) for d in node_children[n])

    num_edges = len(edge_parent)

    frontier_lower = 0.0
    undecided = 0
    cost = 0.0

    best_selection = list(incumbent)
    best_total = incumbent_total
    root_bound = 0.0
    expansions = 0
    timed_out = False

    def require(owner: int) -> bool:
        """Mark ``owner`` required; return True when this is a new requirement."""
        nonlocal frontier_lower, undecided
        if required[owner]:
            return False
        required[owner] = True
        frontier_lower += min_cost[owner]
        undecided += 1
        return True

    def require_with_must(owner: int, newly_required: list[int]) -> None:
        for m in must_classes[owner]:
            if require(m):
                newly_required.append(m)

    def eval_lagrangian(subgrad_iters: int) -> tuple[float, list[float]]:
        reachable = [False] * num_classes
        stack = [c for c in range(num_classes) if required[c] and selection[c] is None]
        for c in stack:
            reachable[c] = True
        while stack:
            c = stack.pop()
            for n in options[c]:
                for d in node_children[n]:
                    if selection[d] is None and not reachable[d]:
                        reachable[d] = True
                        stack.append(d)

        lam = [0.0] * num_edges
        in_sum = [0.0] * num_classes

        # 1. Bottom-up dual-ascent warm-start.
        for d in bottom_up_order:
            if required[d] or not reachable[d] or not options[d]:
                continue
            m_d = float("inf")
            for n in options[d]:
                c_n = node_cost[n]
                for ch, eid in node_edges[n]:
                    if not required[ch]:
                        c_n += lam[eid]
                if c_n < m_d:
                    m_d = c_n
            slack = m_d - in_sum[d]
            if slack <= 0.0 or not math.isfinite(slack):
                continue
            preferred_parents: list[tuple[int, int]] = []
            for p, eid in in_edges_of_child[d]:
                if selection[p] is None and reachable[p] and options[p]:
                    best_p_cost = float("inf")
                    best_uses_d = False
                    for np in options[p]:
                        cp = node_cost[np]
                        uses_d = False
                        for chp, eidp in node_edges[np]:
                            if chp == d:
                                uses_d = True
                            if not required[chp]:
                                cp += lam[eidp]
                        if cp < best_p_cost - TIE_EPS:
                            best_p_cost = cp
                            best_uses_d = uses_d
                        elif abs(cp - best_p_cost) <= TIE_EPS and uses_d:
                            best_uses_d = True
                    if best_uses_d:
                        preferred_parents.append((p, eid))
            k = len(preferred_parents)
            if k == 0:
                continue
            if k == 1:
                eid = preferred_parents[0][1]
                lam[eid] += slack
                in_sum[d] += slack
            else:
                share = _truncate_low20_bits(slack / float(k))
                used = 0.0
                for _p, eid in preferred_parents[: k - 1]:
                    lam[eid] += share
                    used += share
                rem = slack - used
                lam[preferred_parents[k - 1][1]] += rem
                in_sum[d] += used + rem

        # 2. Evaluate L(lambda) with error-free `_two_sum` compensation and
        # tighten multipliers via projected Polyak subgradient ascent.
        best_lb = float("-inf")
        best_m = list(min_cost)
        mu = 1.5

        it = 0
        while True:
            in_sum_s = [0.0] * num_classes
            in_sum_e = [0.0] * num_classes
            had_inexact = False
            for eid in range(num_edges):
                p = edge_parent[eid]
                d = edge_child[eid]
                if (
                    selection[p] is not None
                    or required[d]
                    or not reachable[p]
                    or not reachable[d]
                ):
                    lam[eid] = 0.0
                else:
                    v = lam[eid]
                    if v != 0.0:
                        s, err = _two_sum(in_sum_s[d], v)
                        in_sum_s[d] = s
                        in_sum_e[d] += err
                        if err != 0.0:
                            had_inexact = True

            m_val = list(min_cost)
            best_node = [-1] * num_classes
            z_lr = [0] * num_classes
            lb_s = cost
            lb_e = 0.0

            for c in range(num_classes):
                if selection[c] is not None:
                    continue
                if not required[c] and not reachable[c]:
                    continue
                best_c_s = float("inf")
                best_c_e = 0.0
                best_n = -1
                for n in options[c]:
                    vs = node_cost[n]
                    if not math.isfinite(vs):
                        continue
                    ve = 0.0
                    for ch, eid in node_edges[n]:
                        if not required[ch]:
                            lv = lam[eid]
                            if lv != 0.0:
                                vs, e1 = _two_sum(vs, lv)
                                ve += e1
                                if e1 != 0.0:
                                    had_inexact = True
                    norm_s, norm_e = _two_sum(vs, ve)
                    if norm_s < best_c_s or (norm_s == best_c_s and norm_e < best_c_e):
                        best_c_s = norm_s
                        best_c_e = norm_e
                        best_n = n
                if best_n < 0:
                    if required[c]:
                        return float("inf"), min_cost
                    continue
                m_val[c] = best_c_s
                best_node[c] = best_n
                phi_s, phi_e1 = _two_sum(best_c_s, -in_sum_s[c])
                phi_e = phi_e1 + best_c_e - in_sum_e[c]
                if phi_e1 != 0.0:
                    had_inexact = True
                phi_norm_s, _ = _two_sum(phi_s, phi_e)
                if required[c] or phi_norm_s < 0.0:
                    z_lr[c] = 1
                    lb_s, lbe1 = _two_sum(lb_s, phi_s)
                    lb_e += lbe1 + phi_e
                    if lbe1 != 0.0:
                        had_inexact = True

            lb = lb_s + lb_e
            if had_inexact:
                lb = math.nextafter(lb, -math.inf)

            if lb > best_lb:
                best_lb = lb
                best_m = m_val
            else:
                mu *= 0.75

            if best_lb >= best_total - TIE_EPS or it == subgrad_iters:
                break

            grad = [0.0] * num_edges
            norm_sq = 0.0
            for eid in range(num_edges):
                p = edge_parent[eid]
                d = edge_child[eid]
                if (
                    selection[p] is not None
                    or required[d]
                    or not reachable[p]
                    or not reachable[d]
                ):
                    continue
                u_pd = 0
                if z_lr[p] == 1 and best_node[p] >= 0:
                    for ch, _ in node_edges[best_node[p]]:
                        if ch == d:
                            u_pd = 1
                            break
                g = float(u_pd - z_lr[d])
                if g != 0.0:
                    if lam[eid] == 0.0 and g < 0.0:
                        continue
                    grad[eid] = g
                    norm_sq += g * g

            if norm_sq == 0.0 or not math.isfinite(best_total):
                break
            step = mu * (best_total - lb) / norm_sq
            for eid in range(num_edges):
                g = grad[eid]
                if g != 0.0:
                    nxt_val = lam[eid] + step * g
                    lam[eid] = nxt_val if nxt_val > 0.0 else 0.0
            it += 1

        return best_lb, best_m

    def reaches(start: int, target: int) -> bool:
        """Whether ``target`` is reachable from ``start`` in the partial selection."""
        stack = [start]
        seen = {start}
        while stack:
            owner = stack.pop()
            if owner == target:
                return True
            node_index = selection[owner]
            if node_index is None:
                continue
            for child in node_children[node_index]:
                if child not in seen:
                    seen.add(child)
                    stack.append(child)
        return False

    def ordered(owner: int, eff_cost: list[float]) -> list[int]:
        ordered_nodes: list[tuple[float, int]] = []
        for node_index in options[owner]:
            estimate = node_cost[node_index]
            for child in node_children[node_index]:
                if not required[child]:
                    estimate += eff_cost[child]
            ordered_nodes.append((estimate, node_index))
        ordered_nodes.sort()
        return [node_index for _, node_index in ordered_nodes]

    def choose_class(eff_cost: list[float]) -> int:
        best_owner = -1
        best_key: tuple[float, float, int] | None = None
        for owner in range(num_classes):
            if not required[owner] or selection[owner] is not None:
                continue
            option_costs = sorted(node_cost[n] for n in options[owner])
            regret = option_costs[1] - option_costs[0] if len(option_costs) > 1 else 0.0
            key = (eff_cost[owner], regret, -owner)
            if best_key is None or key > best_key:
                best_key = key
                best_owner = owner
        return best_owner

    def search() -> None:
        nonlocal cost, frontier_lower, undecided, best_total, best_selection
        nonlocal expansions, timed_out, root_bound
        expansions += 1
        if expansions > max_expansions:
            timed_out = True
            return
        if undecided == 0:
            frontier_lower = 0.0
        fast_lower = (
            cost if undecided == 0 else math.nextafter(cost + frontier_lower, -math.inf)
        )
        if expansions == 1:
            root_bound = fast_lower
        if zero_budget:
            # A zero budget means greedy immediately (documented contract):
            # there is no budget to evaluate even the root relaxation.
            timed_out = True
            return
        if fast_lower >= best_total - TIE_EPS:
            return
        if undecided == 0:
            best_total = cost
            best_selection = list(selection)
            return
        iters = 12 if expansions == 1 else (6 if expansions <= 32 else 2)
        lower, eff_cost = eval_lagrangian(iters)
        if expansions == 1:
            root_bound = lower
        if lower >= best_total - TIE_EPS:
            return
        # The budget gates EXPANSIONS, never the root relaxation: the root
        # Lagrangian bound is deterministic, decisive, and O(nodes + edges),
        # so it must run before any fallback is considered — on a slower host
        # the setup may have consumed the budget, but the root bound still
        # closes these islands exactly. From the second expansion on, the
        # deadline is checked EVERY expansion: the Lagrangian evaluation is
        # ~50x costlier than the old depth-1 bound, and a 256-expansion
        # cadence let a 20 ms budget overshoot to 500 ms.
        if expansions > 1 and time.process_time() > deadline:
            timed_out = True
            return
        owner = choose_class(eff_cost)
        if owner < 0:  # pragma: no cover - undecided > 0 guarantees a class
            return
        for node_index in ordered(owner, eff_cost):
            if any(reaches(child, owner) for child in node_children[node_index]):
                continue
            selection[owner] = node_index
            cost += node_cost[node_index]
            frontier_lower -= min_cost[owner]
            undecided -= 1
            newly_required: list[int] = []
            for child in node_children[node_index]:
                require_with_must(child, newly_required)
            search()
            for child in newly_required:
                required[child] = False
                frontier_lower -= min_cost[child]
                undecided -= 1
            undecided += 1
            frontier_lower += min_cost[owner]
            cost -= node_cost[node_index]
            selection[owner] = None
            if timed_out:
                return

    initial_required: list[int] = []
    for root in island.roots:
        require_with_must(root, initial_required)
    search()
    if timed_out:
        return None, best_total, False, expansions, root_bound
    return best_selection, best_total, True, expansions, root_bound


# ---------------------------------------------------------------------------
# solver entry point
# ---------------------------------------------------------------------------


def _project(island: Island, selection: Sequence[int | None]) -> list[int | None]:
    """Keep only the classes materialised by the island roots.

    Tree and greedy selections assign every island class, including e-classes
    that no root's chosen e-node reaches (alternatives that lost). The artifact
    is the roots' closure, so everything else is dropped before it is emitted or
    priced. Deterministic: the closure is computed from the roots.
    """
    projected: list[int | None] = [None] * island.num_classes
    for owner in _closure(island, selection):
        projected[owner] = selection[owner]
    return projected


def _components(island: Island) -> list[list[int]]:
    """Independent decision components of an island, ordered by first class.

    Two e-classes interact only when one is a child of the other's candidate
    e-nodes, so connected components of that graph are independent extraction
    problems: no e-class is shared across them, no a-node choice couples them,
    and acyclicity is per component. Solving each component separately keeps the
    exact solver tractable on wide graphs made of many small algebraic islands
    (a fused model with dozens of independent regions) without changing the
    optimum.
    """
    parent = list(range(island.num_classes))

    def find(index: int) -> int:
        root = index
        while parent[root] != root:
            root = parent[root]
        while parent[index] != root:
            parent[index], index = root, parent[index]
        return root

    def union(left: int, right: int) -> None:
        left_root, right_root = find(left), find(right)
        if left_root == right_root:
            return
        if left_root < right_root:
            parent[right_root] = left_root
        else:
            parent[left_root] = right_root

    for node in island.nodes:
        for child in node.children:
            union(node.owner, child)

    groups: dict[int, list[int]] = {}
    for owner in range(island.num_classes):
        groups.setdefault(find(owner), []).append(owner)
    return [groups[root] for root in sorted(groups)]


def _sub_island(island: Island, classes: Sequence[int]) -> tuple[Island, tuple[int, ...]]:
    """Re-index ``classes`` (ascending) into a standalone island.

    Returns the sub-island and, for every sub-island node, the node index in the
    parent island, so a sub-solution can be mapped back onto the full selection.
    """
    local = {owner: index for index, owner in enumerate(classes)}
    nodes: list[_Node] = []
    origin: list[int] = []
    nodes_of_lists: list[list[int]] = [[] for _ in classes]
    for owner in classes:
        for node_index in island.nodes_of[owner]:
            node = island.nodes[node_index]
            local_owner = local[owner]
            nodes_of_lists[local_owner].append(len(nodes))
            origin.append(node_index)
            nodes.append(
                _Node(
                    owner=local_owner,
                    cost=node.cost,
                    refs=tuple(local[child] for child in node.refs),
                    children=tuple(local[child] for child in node.children),
                    enode=node.enode,
                )
            )
    indegree = [0] * len(classes)
    for node in nodes:
        for child in node.refs:
            indegree[child] += 1
    roots = tuple(local[root] for root in island.roots if root in local)
    # As in :func:`build_island`, a root consumed by another candidate e-node
    # is shared with respect to the tree objective and must use the DAG solver.
    shared = any(count > 1 for count in indegree) or any(
        indegree[root] > 0 for root in roots
    )
    return (
        Island(
            class_ids=tuple(island.class_ids[owner] for owner in classes),
            nodes=tuple(nodes),
            nodes_of=tuple(tuple(entries) for entries in nodes_of_lists),
            roots=roots,
            shared=shared,
        ),
        tuple(origin),
    )


def _root_lower_bound(island: Island) -> float:
    """Admissible lower bound: every root pays at least its cheapest e-node.

    The roots are distinct classes and each must be materialised with exactly
    one e-node, so the sum of their cheapest e-node costs is a lower bound on
    any closed selection (it ignores the children those e-nodes force, which
    can only add cost). It is the bound reported when the exact search is not
    run, and it never exceeds the greedy total for the non-negative work-unit
    costs the extractor prices.
    """
    min_cost = _min_node_cost(island)
    return sum((min_cost[root] for root in island.roots), 0.0)


def _solve_single(
    island: Island,
    budget_seconds: float,
    max_exact_nodes: int,
) -> Solution:
    """Solve one connected island: tree fast path, exact DAG, greedy fallback."""
    tree_selection, _ = _tree_extract(island)
    greedy_selection, greedy_total = _greedy(island, tree_selection)
    tree_total = _closure_cost(island, tree_selection)

    if not island.shared:
        # No e-class (root or otherwise) has more than one consumer, so every
        # selection is a tree and the tree relaxation is optimal. Behaviour is
        # unchanged from the pre-MKT-203 extractor.
        projected = _project(island, tree_selection)
        return Solution(
            tuple(projected),
            "tree",
            True,
            tree_total,
            tree_total,
            tree_total,
        )

    if len(island.nodes) > max_exact_nodes:
        projected = _project(island, greedy_selection)
        return Solution(
            tuple(projected),
            "greedy",
            False,
            greedy_total,
            _root_lower_bound(island),
            greedy_total,
        )

    # Seed the exact search with the better of the tree and greedy selections.
    if greedy_total < tree_total - TIE_EPS:
        incumbent, incumbent_total = greedy_selection, greedy_total
    else:
        incumbent, incumbent_total = tree_selection, tree_total

    deadline = time.process_time() + max(0.0, budget_seconds)
    selection, total, exact, expansions, root_bound = _branch_and_bound(
        island,
        incumbent,
        incumbent_total,
        deadline,
        MAX_EXACT_EXPANSIONS,
        zero_budget=budget_seconds <= 0.0,
    )
    if selection is None:
        projected = _project(island, incumbent)
        return Solution(
            tuple(projected),
            "greedy",
            False,
            incumbent_total,
            root_bound,
            greedy_total,
            expansions,
        )
    return Solution(
        tuple(_project(island, selection)),
        "exact",
        True,
        total,
        root_bound,
        greedy_total,
        expansions,
    )


def solve_island(
    island: Island,
    budget_seconds: float = EXACT_BUDGET_SECONDS,
    max_exact_nodes: int = MAX_EXACT_NODES,
) -> Solution:
    """Solve an island: split it into independent components, then solve each.

    Components are exact by decomposition: they share no e-class and no e-node
    choice, and each is acyclic independently. Summing the component optima is
    therefore the exact optimum of the whole island, and a wide graph made of
    many small regions does not spend the whole search budget on their product.
    """
    if not island.nodes:
        return Solution((), "tree", True, 0.0, 0.0, 0.0)
    components = _components(island)
    if len(components) <= 1:
        return _solve_single(island, budget_seconds, max_exact_nodes)

    combined: list[int | None] = [None] * island.num_classes
    expansions = 0
    mode = "tree"
    exact = True
    total = 0.0
    bound = 0.0
    greedy_total = 0.0
    for classes in components:
        sub, origin = _sub_island(island, classes)
        if not sub.roots:
            # A component with no requested root is not part of the artifact.
            # Skip it in both engines so a disconnected class can never turn a
            # proven result into a reported fallback or change the mode.
            continue
        solution = _solve_single(sub, budget_seconds, max_exact_nodes)
        for local_owner, node_index in enumerate(solution.selection):
            combined[classes[local_owner]] = (
                None if node_index is None else origin[node_index]
            )
        total += solution.total
        bound += solution.bound
        greedy_total += solution.greedy_total
        exact = exact and solution.exact
        if solution.mode == "greedy":
            mode = "greedy"
        elif solution.mode == "exact" and mode == "tree":
            mode = "exact"
        expansions += solution.expansions
    return Solution(tuple(combined), mode, exact, total, bound, greedy_total, expansions)


def annotation(
    island: Island, selection: Sequence[int | None]
) -> dict[int, tuple[float, ENode]]:
    """Build per-class ``(single-payment subtree cost, e-node)`` entries.

    The subtree cost of a class is the sum of the selected e-node costs in its
    closure, i.e. the price the spliced artifact pays for it: a shared class is
    counted once no matter how many parents reference it. Only materialised
    classes get an entry; a class that no root's selection reaches is not part
    of the artifact.

    Closures are built as bit sets in reverse topological order and each sum is
    accumulated per 64-bit block, so a fully-covered block costs one addition
    instead of one per member. The values are exact and the iteration order is
    fixed, which keeps the reported numbers deterministic.
    """
    num_classes = island.num_classes
    class_cost = [
        0.0 if node_index is None else island.nodes[node_index].cost
        for node_index in selection
    ]
    block_size = 64
    blocks = (num_classes + block_size - 1) // block_size
    block_cost = [
        sum(class_cost[base : base + block_size])
        for base in range(0, num_classes, block_size)
    ]
    full_block = (1 << block_size) - 1

    # Reverse topological order of the materialised graph (children first).
    order: list[int] = []
    state = [0] * num_classes
    stack: list[tuple[int, int]] = []
    for root in island.roots:
        if state[root] != 0:
            # A root reached from an earlier root's traversal is already
            # ordered; roots are requested in ascending order.
            continue
        state[root] = 1
        stack.append((root, 0))
        while stack:
            owner, cursor = stack[-1]
            node_index = selection[owner]
            if node_index is None:  # pragma: no cover - roots are selected
                state[owner] = 2
                stack.pop()
                continue
            children = island.nodes[node_index].children
            if cursor < len(children):
                stack[-1] = (owner, cursor + 1)
                child = children[cursor]
                if state[child] == 0:
                    state[child] = 1
                    stack.append((child, 0))
                continue
            state[owner] = 2
            order.append(owner)
            stack.pop()

    masks = [0] * num_classes
    for owner in order:
        node_index = selection[owner]
        if node_index is None:  # pragma: no cover - order only holds selected
            continue
        mask = 1 << owner
        for child in island.nodes[node_index].children:
            mask |= masks[child]
        masks[owner] = mask

    def mask_cost(mask: int) -> float:
        total = 0.0
        block = 0
        while mask:
            chunk = mask & full_block
            if chunk == full_block:
                total += block_cost[block]
            else:
                base = block * block_size
                while chunk:
                    low = chunk & -chunk
                    total += class_cost[base + low.bit_length() - 1]
                    chunk ^= low
            mask >>= block_size
            block += 1
        return total

    entries: dict[int, tuple[float, ENode]] = {}
    for owner in order:
        node_index = selection[owner]
        if node_index is None:  # pragma: no cover - order only holds selected
            continue
        entries[island.class_ids[owner]] = (
            mask_cost(masks[owner]),
            island.nodes[node_index].enode,
        )
    return entries


def extract_best(
    graph: _GraphLike,
    node_cost_fn: CostFn,
    roots: Sequence[int] | None = None,
    *,
    solver: Solver | None = None,
    budget_seconds: float = EXACT_BUDGET_SECONDS,
    max_exact_nodes: int = MAX_EXACT_NODES,
) -> dict[int, tuple[float, ENode]]:
    """Extract the minimum-cost acyclic DAG for ``roots`` (see module docstring)."""
    island = build_island(graph, node_cost_fn, roots)
    if not island.nodes:
        return {}
    engine = solve_island if solver is None else solver
    solution = engine(island, budget_seconds, max_exact_nodes)
    return annotation(island, solution.selection)


def extract_best_with_stats(
    graph: _GraphLike,
    node_cost_fn: CostFn,
    roots: Sequence[int] | None = None,
    *,
    solver: Solver | None = None,
    budget_seconds: float = EXACT_BUDGET_SECONDS,
    max_exact_nodes: int = MAX_EXACT_NODES,
) -> tuple[dict[int, tuple[float, ENode]], Solution]:
    """Like :func:`extract_best`, also returning the solver's provenance.

    Used by the acceptance tests and the pass-runner diagnostics to report the
    extraction mode, the proven lower bound, and the greedy fallback's cost.
    """
    island = build_island(graph, node_cost_fn, roots)
    if not island.nodes:
        return {}, Solution((), "tree", True, 0.0, 0.0, 0.0)
    engine = solve_island if solver is None else solver
    solution = engine(island, budget_seconds, max_exact_nodes)
    return annotation(island, solution.selection), solution


__all__ = [
    "EXACT_BUDGET_SECONDS",
    "Island",
    "MAX_EXACT_NODES",
    "MAX_EXACT_EXPANSIONS",
    "Solution",
    "TIE_EPS",
    "annotation",
    "build_island",
    "extract_best",
    "extract_best_with_stats",
    "solve_island",
]
