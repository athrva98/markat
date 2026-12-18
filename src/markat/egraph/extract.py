# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Island construction and extraction routing for the Rust e-graph engine.

This module builds the extraction problem (:class:`Island`) for a set of
e-graph roots: candidate e-nodes canonicalised through the union-find,
well-founded filtering, root selection, and single-payment costs. The
selection itself is computed by the native single-payment solver
(``markat._egraph_rs.extract_dag``, implemented in ``extract_dag.rs``),
which receives exactly the island built here (candidate sets, costs,
children, roots) and the same work-unit budget.

There is no Python solver: :func:`extract_best` and
:func:`extract_best_with_stats` always delegate to the native solver
through :func:`_rust_solver` unless a caller supplies an explicit
``solver`` (the Rust bridge's ``EGraphEngine.extract_best`` does, backed
by the same native entry point). When the compiled extension is not
installed the native solver raises ``RuntimeError``; production callers
(the pass runner) never reach extraction in that state because engine
construction declines earlier with a diagnostic and leaves the graph
unchanged.

The objective is the single-payment (DAG) cost: minimise the sum of the
selected e-nodes' costs where exactly one e-node is chosen for every
materialised e-class, the materialised set is closed under the chosen
e-nodes' children, it contains every requested root, and the chosen
dependency graph is acyclic. A shared e-class is therefore paid once
regardless of fanout. The native search is exact when it completes
within its deterministic expansion budget; otherwise it reports the
deterministic greedy fallback as inexact. The budget counts expansions,
never wall-clock time, so the same island selects the same e-nodes on
every host and load level.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Protocol, Sequence

from markat.egraph.core import ENode

# Islands above this many candidate e-nodes are always solved by the greedy
# fallback. The exact search is exponential in the number of e-classes with
# more than one candidate e-node, so the size gate keeps a pathological island
# from spending its whole budget before falling back.
MAX_EXACT_NODES = 500

# Deterministic work budget for the exact search of one island, counted in
# branch-and-bound expansions. This is the only exactness/fallback switch
# besides the ``max_exact_nodes`` size gate: the count is a pure function of
# the island, so the same island selects the same e-nodes on every host, run,
# and load level. A zero budget falls back to greedy immediately; a budget of
# one evaluates only the root relaxation. The count actually spent is reported
# on :class:`Solution`. Calibrated on the suite: every exact close measured
# needs at most ~1.5k expansions, so 8192 keeps >5x headroom.
MAX_EXACT_EXPANSIONS = 8192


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
    # Peak live activation memory (bytes) of the selected DAG (MKT-332).
    peak_memory_bytes: float = 0.0
    # Whether the selection satisfies any requested ``max_peak_memory_bytes``.
    feasible: bool = True

    @property
    def optimality_gap(self) -> float:
        """Non-negative optimality gap ``max(0.0, total - bound)``."""
        if not self.feasible:
            return 0.0
        return max(0.0, self.total - self.bound)


CostVec5 = tuple[float, float, float, float, float]


@dataclass(frozen=True)
class ParetoCandidate:
    """One Pareto-undominated DAG candidate from :func:`extract_pareto_k`."""

    selection: tuple[int | None, ...]
    cost_vec: CostVec5
    exact: bool
    expansions: int


CostFn = Callable[[ENode, Any], float]
Solver = Callable[[Island, int, int], Solution]

# ---------------------------------------------------------------------------
# island construction
# ---------------------------------------------------------------------------


def build_island(
    graph: _GraphLike,
    node_cost_fn: CostFn,
    roots: Sequence[int] | None = None,
    *,
    pricing: Callable[[list[ENode]], Sequence[float] | None] | None = None,
) -> Island:
    """Collect the extraction problem for ``roots`` into an :class:`Island`.

    Candidate e-nodes are canonicalised through ``graph.find``. A node whose
    argument resolves to its own class is dropped: it can never appear in an
    acyclic derivation. Classes are then filtered to those with a well-founded
    derivation (some e-node whose children are all well founded); a class whose
    every e-node needs an unresolvable class has no value and is not extractable.

    Node costs come from ``pricing`` when supplied — one batch call over
    the island's e-nodes in island order, with ``None`` declining the whole
    batch to the per-node ``node_cost_fn`` — and from ``node_cost_fn``
    per node otherwise. Both routes price the same e-nodes in the same
    order.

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

    # Pending candidate rows in island order. Pricing is either the
    # per-node ``node_cost_fn`` calls in that order (the reference path) or
    # one batch ``pricing`` call over the same order (the bridge's native
    # standard-cost path, MKT-1380); a batch that declines (``None``) falls
    # back to the per-node calls for the whole island, so one island is
    # never priced by two models.
    pending: list[tuple[int, tuple[int, ...], ENode]] = []
    for owner in island_classes:
        local_owner = local_of_global[owner]
        for position in by_owner[owner]:
            _, children, enode = raw[position]
            pending.append(
                (
                    local_owner,
                    tuple(local_of_global[child] for child in children),
                    enode,
                )
            )
    costs: Sequence[float] | None = None
    if pricing is not None:
        priced = pricing([enode for _, _, enode in pending])
        if priced is not None:
            costs = [float(cost) for cost in priced]
            if len(costs) != len(pending):
                raise ValueError("pricing batch length does not match island nodes")
    if costs is None:
        costs = [float(node_cost_fn(enode, graph)) for _, _, enode in pending]

    nodes: list[_Node] = []
    nodes_of_lists: list[list[int]] = [[] for _ in island_classes]
    for (local_owner, local_children, enode), cost in zip(pending, costs, strict=True):
        node_index = len(nodes)
        nodes.append(
            _Node(
                owner=local_owner,
                cost=cost,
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


def class_activation_bytes(
    graph: _GraphLike,
    class_ids: Sequence[int],
    bindings: Mapping[str, int] | None = None,
) -> list[float]:
    """Compute per-class dynamic activation bytes for ``class_ids`` (MKT-332).

    Constant classes (``meta.is_const``) and classes without a concrete/bound
    shape contribute ``0.0`` bytes; all other classes contribute
    ``numel(shape, bindings) * dtype_bytes(dtype)``.
    """
    from markat.cost_model import _dtype_bytes, _numel_from_shape

    resolved = {str(name): int(value) for name, value in (bindings or {}).items()}
    sizes: list[float] = []
    for cid in class_ids:
        entry = graph.classes.get(cid)
        if entry is None:
            sizes.append(0.0)
            continue
        meta = entry.meta
        if getattr(meta, "is_const", False) or meta.shape is None:
            sizes.append(0.0)
            continue
        numel = _numel_from_shape(meta.shape, bindings=resolved)
        sizes.append(float(numel * _dtype_bytes(meta.dtype)))
    return sizes


def _rust_solver(
    island: Island,
    max_exact_nodes: int,
    max_expansions: int,
    *,
    class_bytes: Sequence[float] | None = None,
    max_peak_memory_bytes: float | None = None,
) -> Solution:
    """Solve ``island`` with the native single-payment solver.

    This is the only solver behind :func:`extract_best` when no explicit
    ``solver`` is supplied. It marshals the island exactly as built here
    and wraps the native provenance (mode, exactness, bound, greedy total,
    expansion count) into a :class:`Solution`. A missing extension is a
    ``RuntimeError`` naming the build command; the pass runner declines at
    engine construction before it can reach extraction, so this raise is
    reachable only from direct callers in a no-extension environment.
    """
    from markat.egraph import _rs_bridge

    module = _rs_bridge._rs
    if module is None:
        raise RuntimeError(
            "markat._egraph_rs is not installed; build it with "
            "`maturin develop --release` to use the e-graph engine"
        )
    if max_peak_memory_bytes is None:
        (
            selection,
            mode,
            exact,
            total,
            bound,
            greedy_total,
            expansions,
        ) = module.extract_dag(
            island.num_classes,
            [node.owner for node in island.nodes],
            [node.cost for node in island.nodes],
            [list(node.children) for node in island.nodes],
            [list(node.refs) for node in island.nodes],
            list(island.roots),
            max_exact_nodes,
            max_expansions,
        )
        return Solution(
            tuple(selection),
            mode,
            bool(exact),
            float(total),
            float(bound),
            float(greedy_total),
            int(expansions),
        )
    (
        selection,
        mode,
        exact,
        total,
        bound,
        greedy_total,
        expansions,
        peak_memory_bytes,
        feasible,
    ) = module.extract_dag_bounded(
        island.num_classes,
        [node.owner for node in island.nodes],
        [node.cost for node in island.nodes],
        [list(node.children) for node in island.nodes],
        [list(node.refs) for node in island.nodes],
        list(island.roots),
        max_exact_nodes,
        max_expansions,
        list(class_bytes) if class_bytes is not None else None,
        float(max_peak_memory_bytes),
    )
    return Solution(
        tuple(selection),
        mode,
        bool(exact),
        float(total),
        float(bound),
        float(greedy_total),
        int(expansions),
        float(peak_memory_bytes),
        bool(feasible),
    )


def canonical_dag_hash(
    island: Island,
    selection: Sequence[int | None],
    *,
    backend: Any = None,
) -> int:
    """Compute a deterministic canonical structural hash of a selected DAG."""
    if len(selection) != island.num_classes:
        raise ValueError(
            f"selection length {len(selection)} does not match island classes {island.num_classes}"
        )
    from markat.egraph import _rs_bridge

    module = _rs_bridge._rs if backend is None else backend
    if module is None:
        raise RuntimeError(
            "markat._egraph_rs is not installed; build it with "
            "`maturin develop --release` to use the e-graph engine"
        )
    return int(
        module.canonical_dag_hash(
            island.num_classes,
            [node.owner for node in island.nodes],
            [list(node.children) for node in island.nodes],
            [list(node.refs) for node in island.nodes],
            list(island.roots),
            list(selection),
            [(node.enode.op, node.enode.attrs) for node in island.nodes],
        )
    )


def extract_pareto_k(
    island: Island,
    node_costs: Sequence[CostVec5],
    max_k: int = 8,
    max_expansions: int = MAX_EXACT_EXPANSIONS,
    *,
    class_bytes: Sequence[float] | None = None,
    baseline_selection: Sequence[int | None] | None = None,
    backend: Any = None,
) -> list[ParetoCandidate]:
    """Extract up to ``max_k`` Pareto-undominated acyclic DAGs for ``island``.

    Delegates to ``markat._egraph_rs.extract_pareto_k`` (or ``backend`` when
    supplied for testing). When ``baseline_selection`` is provided, it is
    unconditionally pinned as ``candidates[0]`` even when strictly dominated
    by later candidates, and all ``1..K-1`` slots are deduplicated by
    canonical structural DAG hash.
    """
    if len(node_costs) != len(island.nodes):
        raise ValueError(
            f"node_costs length {len(node_costs)} does not match island nodes {len(island.nodes)}"
        )
    if baseline_selection is not None and len(baseline_selection) != island.num_classes:
        raise ValueError(
            f"baseline_selection length {len(baseline_selection)} does not match island classes {island.num_classes}"
        )
    if max_k < 0 or max_expansions < 0:
        raise ValueError("max_k and max_expansions must be non-negative")
    from markat.egraph import _rs_bridge

    module = _rs_bridge._rs if backend is None else backend
    if module is None:
        raise RuntimeError(
            "markat._egraph_rs is not installed; build it with "
            "`maturin develop --release` to use the e-graph engine"
        )
    raw = module.extract_pareto_k(
        island.num_classes,
        [node.owner for node in island.nodes],
        [tuple(float(x) for x in cv) for cv in node_costs],
        [list(node.children) for node in island.nodes],
        [list(node.refs) for node in island.nodes],
        list(island.roots),
        int(max_k),
        int(max_expansions),
        list(class_bytes) if class_bytes is not None else None,
        list(baseline_selection) if baseline_selection is not None else None,
        [(node.enode.op, node.enode.attrs) for node in island.nodes],
    )
    return [
        ParetoCandidate(
            selection=tuple(selection),
            cost_vec=(
                float(cost_vec[0]),
                float(cost_vec[1]),
                float(cost_vec[2]),
                float(cost_vec[3]),
                float(cost_vec[4]),
            ),
            exact=bool(exact),
            expansions=int(expansions),
        )
        for selection, cost_vec, exact, expansions in raw
    ]


def _solve_island(
    graph: _GraphLike,
    island: Island,
    solver: Solver | None,
    max_exact_nodes: int,
    max_expansions: int,
    max_peak_memory_bytes: float | None,
    class_bytes: Sequence[float] | None,
    bindings: Mapping[str, int] | None,
) -> Solution:
    if solver is not None:
        return solver(island, max_exact_nodes, max_expansions)
    if max_peak_memory_bytes is None:
        return _rust_solver(island, max_exact_nodes, max_expansions)
    resolved_bytes = (
        list(class_bytes)
        if class_bytes is not None
        else class_activation_bytes(graph, island.class_ids, bindings=bindings)
    )
    return _rust_solver(
        island,
        max_exact_nodes,
        max_expansions,
        class_bytes=resolved_bytes,
        max_peak_memory_bytes=max_peak_memory_bytes,
    )


def extract_best(
    graph: _GraphLike,
    node_cost_fn: CostFn,
    roots: Sequence[int] | None = None,
    *,
    solver: Solver | None = None,
    max_exact_nodes: int = MAX_EXACT_NODES,
    max_expansions: int = MAX_EXACT_EXPANSIONS,
    pricing: Callable[[list[ENode]], Sequence[float] | None] | None = None,
    max_peak_memory_bytes: float | None = None,
    class_bytes: Sequence[float] | None = None,
    bindings: Mapping[str, int] | None = None,
) -> dict[int, tuple[float, ENode]]:
    """Extract the minimum-cost acyclic DAG for ``roots`` (see module docstring).

    Without an explicit ``solver`` the selection always comes from the
    native Rust solver; an empty island (no candidate e-nodes) returns
    ``{}`` without invoking any solver. ``pricing`` optionally supplies
    batch node costs (see :func:`build_island`); ``None`` prices per node
    through ``node_cost_fn``. When ``max_peak_memory_bytes`` is provided,
    extractions exceeding the peak live activation memory budget are
    rejected (returning ``{}`` if no schedule fits).
    """
    island = build_island(graph, node_cost_fn, roots, pricing=pricing)
    if not island.nodes:
        return {}
    solution = _solve_island(
        graph,
        island,
        solver,
        max_exact_nodes,
        max_expansions,
        max_peak_memory_bytes,
        class_bytes,
        bindings,
    )
    return annotation(island, solution.selection)


def extract_best_with_stats(
    graph: _GraphLike,
    node_cost_fn: CostFn,
    roots: Sequence[int] | None = None,
    *,
    solver: Solver | None = None,
    max_exact_nodes: int = MAX_EXACT_NODES,
    max_expansions: int = MAX_EXACT_EXPANSIONS,
    pricing: Callable[[list[ENode]], Sequence[float] | None] | None = None,
    max_peak_memory_bytes: float | None = None,
    class_bytes: Sequence[float] | None = None,
    bindings: Mapping[str, int] | None = None,
) -> tuple[dict[int, tuple[float, ENode]], Solution]:
    """Like :func:`extract_best`, also returning the solver's provenance.

    Used by the corpus runner and the pass-runner diagnostics to report the
    extraction mode, the proven lower bound, and the greedy fallback's cost.
    ``pricing`` has the same meaning as in :func:`extract_best`.
    """
    island = build_island(graph, node_cost_fn, roots, pricing=pricing)
    if not island.nodes:
        return {}, Solution((), "tree", True, 0.0, 0.0, 0.0)
    solution = _solve_island(
        graph,
        island,
        solver,
        max_exact_nodes,
        max_expansions,
        max_peak_memory_bytes,
        class_bytes,
        bindings,
    )
    return annotation(island, solution.selection), solution


def _is_sorted_subset(needle: tuple[int, ...], haystack: tuple[int, ...]) -> bool:
    i = 0
    j = 0
    while i < len(needle) and j < len(haystack):
        if needle[i] < haystack[j]:
            return False
        if needle[i] == haystack[j]:
            i += 1
        j += 1
    return i == len(needle)


def reduce_core(island: Island) -> tuple[Island, tuple[int, ...], tuple[int, ...]]:
    """Monotone boolean-circuit core reduction preprocessor (MKT-1602).

    Mirrors ``markat_egraph_rs::extract_dag::reduce_core``: iteratively prunes
    non-groundable e-nodes, unreachable classes/e-nodes from ``island.roots``,
    and dominated e-nodes within each class. Returns
    ``(core_island, core_classes, core_nodes)`` mapping reduced indices back
    to ``island``.
    """
    if not island.nodes or not island.roots:
        return (
            Island(
                class_ids=(),
                nodes=(),
                nodes_of=(),
                roots=(),
                shared=False,
            ),
            (),
            (),
        )

    from collections import deque

    num_classes = island.num_classes
    alive = [True] * len(island.nodes)
    reachable = [False] * num_classes
    tie_eps = 1e-12

    while True:
        changed = False

        # Pass A: bottom-up acyclic groundability over surviving e-nodes.
        groundable = [False] * num_classes
        rem = [0] * len(island.nodes)
        consumers: list[list[int]] = [[] for _ in range(num_classes)]
        q: deque[int] = deque()
        for idx, node in enumerate(island.nodes):
            if not alive[idx]:
                continue
            rem[idx] = len(node.children)
            if rem[idx] == 0:
                if not groundable[node.owner]:
                    groundable[node.owner] = True
                    q.append(node.owner)
            else:
                for child in node.children:
                    consumers[child].append(idx)
        while q:
            cls = q.popleft()
            for parent_idx in consumers[cls]:
                rem[parent_idx] -= 1
                if rem[parent_idx] == 0:
                    owner = island.nodes[parent_idx].owner
                    if not groundable[owner]:
                        groundable[owner] = True
                        q.append(owner)
        for idx, node in enumerate(island.nodes):
            if alive[idx] and (
                not groundable[node.owner]
                or any(not groundable[ch] for ch in node.children)
            ):
                alive[idx] = False
                changed = True

        # Pass B: top-down reachability from requested roots.
        reachable = [False] * num_classes
        for root in island.roots:
            if 0 <= root < num_classes and not reachable[root]:
                reachable[root] = True
                q.append(root)
        while q:
            cls = q.popleft()
            for idx in island.nodes_of[cls]:
                if not alive[idx]:
                    continue
                for child in island.nodes[idx].children:
                    if not reachable[child]:
                        reachable[child] = True
                        q.append(child)
        for idx, node in enumerate(island.nodes):
            if alive[idx] and not reachable[node.owner]:
                alive[idx] = False
                changed = True

        # Pass C: dominance pruning within each reachable class.
        for cls in range(num_classes):
            if not reachable[cls]:
                continue
            for idx in island.nodes_of[cls]:
                if not alive[idx]:
                    continue
                node = island.nodes[idx]
                dominated = any(
                    other != idx
                    and alive[other]
                    and island.nodes[other].cost <= node.cost + tie_eps
                    and _is_sorted_subset(island.nodes[other].children, node.children)
                    and (
                        island.nodes[other].cost < node.cost - tie_eps
                        or other < idx
                    )
                    for other in island.nodes_of[cls]
                )
                if dominated:
                    alive[idx] = False
                    changed = True

        if not changed:
            break

    core_classes = tuple(c for c in range(num_classes) if reachable[c])
    class_remap: dict[int, int] = {
        orig_c: new_c for new_c, orig_c in enumerate(core_classes)
    }
    core_nodes = tuple(idx for idx, flag in enumerate(alive) if flag)
    new_nodes: list[_Node] = []
    new_nodes_of: list[list[int]] = [[] for _ in core_classes]
    indegree = [0] * len(core_classes)
    for new_idx, orig_idx in enumerate(core_nodes):
        node = island.nodes[orig_idx]
        new_owner = class_remap[node.owner]
        new_children = tuple(class_remap[c] for c in node.children)
        new_refs = tuple(class_remap[c] for c in node.refs)
        for ref in new_refs:
            indegree[ref] += 1
        new_nodes.append(
            _Node(
                owner=new_owner,
                cost=node.cost,
                refs=new_refs,
                children=new_children,
                enode=node.enode,
            )
        )
        new_nodes_of[new_owner].append(new_idx)
    core_roots = tuple(class_remap[r] for r in island.roots if r in class_remap)
    shared = any(cnt > 1 for cnt in indegree) or any(
        indegree[r] > 0 for r in core_roots
    )
    core = Island(
        class_ids=tuple(island.class_ids[c] for c in core_classes),
        nodes=tuple(new_nodes),
        nodes_of=tuple(tuple(entries) for entries in new_nodes_of),
        roots=core_roots,
        shared=shared,
    )
    return core, core_classes, core_nodes


__all__ = [
    "Island",
    "MAX_EXACT_EXPANSIONS",
    "MAX_EXACT_NODES",
    "Solution",
    "annotation",
    "build_island",
    "extract_best",
    "extract_best_with_stats",
    "reduce_core",
]
