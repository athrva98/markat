//! Minimum-cost acyclic hypergraph (DAG) extraction.
//!
//! The tree extractor prices an e-class as
//! `cost(node) + sum(cost(child))`, so an e-class consumed by `k` parents has
//! its subtree counted `k` times. Extraction then selects the per-class e-node
//! that minimises that inflated price, which over-charges sharing rewrites and
//! can pick a duplicate-compute alternative even though the spliced graph pays
//! the shared e-class once. This module implements the single-payment objective
//! directly:
//!
//! ```text
//! minimise    sum over selected e-nodes n of cost(n)
//! subject to  exactly one selected e-node per materialised e-class
//!             if n is selected, every child class of n is materialised
//!             every requested root class is materialised
//!             the selected e-node dependency graph is acyclic
//! ```
//!
//! In MILP form, `x_n in {0,1}` selects candidate e-node `n`, and the
//! single-payment indicator `z_c in {0,1}` is the class's materialisation:
//! `z_c = sum_{n in c} x_n`, `x_n <= z_child` for every child, `z_root = 1`,
//! minimise `sum_n cost(n) x_n`. A shared class has exactly one `x_n = 1`, so
//! its cost is paid once regardless of fanout. Enforcing integrality is what
//! makes the problem NP-hard (DAG covering), so the solver is a branch-and-bound
//! over the `x_n` variables with the closure and acyclicity constraints
//! propagated.
//!
//! # Acyclicity
//!
//! The MILP encoding uses topological potential variables: integer `p_c` with
//! `p_c >= p_d + 1` whenever a selected e-node of `c` has child `d`, which is
//! exactly the "child potential < parent potential" constraint. In the search
//! the same invariant is maintained structurally: selecting e-node `n` for
//! class `c` is rejected when a child of `n` can already reach `c` through the
//! partially selected graph. Every cycle is closed by the edge that is selected
//! last, and that edge sees the rest of the cycle and is rejected, so the
//! returned selection is acyclic. Cycle-freedom plus "every selected node's
//! children are materialised" gives a valid topological order, which is the
//! witness the potentials would encode.
//!
//! # Bound (exactness)
//!
//! Branch-and-bound propagates mandatory-closure dominators (`must[c]`: classes
//! present in every derivation of `c`), prices future shared-class activations
//! with a disaggregated Lagrangian relaxation (`sum_{n in c: d in ch(n)} x_n <=
//! z_d` dualised with multipliers `lambda_{c,d} >= 0`), warm-starts `lambda` via
//! bottom-up dual ascent, and tightens it with projected Polyak subgradient
//! ascent. Evaluating the relaxed objective decomposes per candidate e-class in
//! `O(|nodes| + |edges|)` time and uses error-free `two_sum` transformations so
//! the dominant dual-sum residual stays far below `TIE_EPS` (this is not a
//! formal admissibility proof: `cost` and the per-class compensators
//! accumulate naively; the residual is `n * eps * sum(cost)` and is verified
//! against brute-force optima across the test islands). Dominated e-nodes
//! are removed up front, classes are branched in decreasing Lagrangian-adjusted
//! cost, and e-node alternatives are tried cheapest-estimate first. When the
//! search completes, the incumbent is optimal; the returned `bound` is the root
//! lower bound so a caller can report the residual gap.
//!
//! # Routing
//!
//! The tree relaxation is exact only when the tree price equals the
//! single-payment price for every materialised class. That requires every
//! e-class to have at most one consumer **counting the roots as consumers**: a
//! root referenced by another candidate e-node is charged once as that e-node's
//! child and again as its own root, while the artifact pays it once. Such an
//! island is routed to the exact DAG solver even when no class has an indegree
//! above one.
//!
//! # Fallback
//!
//! The search is exponential. An island above [`MAX_EXACT_NODES`] candidate
//! e-nodes, or one whose search exceeds the caller's expansion budget, is
//! answered by [`greedy`]: a deterministic single-payment heuristic that seeds
//! with the tree selection, then re-prices choices with shared classes
//! amortised (all shared classes, then only the shared classes the previous
//! round materialised), keeps the best acyclic selection seen, and refuses
//! any selection that would close a cycle. The fallback is bounded by the
//! tree artifact's cost because the tree selection is acyclic and is always
//! a candidate.
//!
//! The budget is counted in expansions ([`MAX_EXACT_EXPANSIONS`]), never in
//! wall-clock or CPU time (MKT-1393): a clock-measured fallback flips
//! equal-cost selections run-to-run with host load and clock granularity.
//! The expansion count is a pure function of the island, and every fallback
//! is reported rather than claimed exact.
//!
//! The algorithms here are mirrored one-for-one by the pure-Python reference in
//! `markat.egraph.extract`; both consume the same island (candidate e-nodes,
//! costs, children, roots) and the same work-unit budget, so exact searches
//! and budget fallbacks select the same e-nodes in both engines.

/// Absolute tolerance for "strictly better". Matches the reference extractor's
/// improvement comparison; costs are work units of order 1e-5.
pub const TIE_EPS: f64 = 1e-12;

/// Islands above this many candidate e-nodes always use the greedy fallback.
pub const MAX_EXACT_NODES: usize = 500;

/// Multiplier extending bounded branch-and-bound beyond [`MAX_EXACT_NODES`]
/// for sparse/moderately oversized islands (up to `max_exact_nodes * 4`
/// candidate e-nodes) under the deterministic [`MAX_EXACT_EXPANSIONS`] cap.
pub const BOUNDED_SEARCH_MULTIPLIER: usize = 4;

/// Deterministic work budget for one exact search, counted in
/// branch-and-bound expansions (MKT-1393). This is the only
/// exactness/fallback switch besides the [`MAX_EXACT_NODES`] size gate: the
/// count is a pure function of the island, so the same island selects the
/// same e-nodes on every host, run, and load level. A zero budget falls back
/// to greedy immediately; a budget of one evaluates only the root relaxation.
/// Calibrated on the mirrored Python suite: every exact close measured needs
/// at most ~1.5k expansions, so 8192 keeps >5x headroom while bounding the
/// pure-Python worst-case island (a search that never closes) to seconds.
pub const MAX_EXACT_EXPANSIONS: usize = 8192;

/// One candidate e-node.
#[derive(Clone, Debug)]
pub struct NodeSpec {
    /// Dense index of the owning e-class.
    pub class: usize,
    /// Work cost paid once when this e-node is materialised.
    pub cost: f64,
    /// Distinct child e-class indices, ascending.
    pub children: Vec<usize>,
    /// Children with multiplicity in canonical argument order. The tree
    /// relaxation sums over this list, matching the reference extractor.
    pub refs: Vec<usize>,
}

/// A self-contained extraction problem.
#[derive(Clone, Debug)]
pub struct Island {
    /// Number of e-classes (dense indices `0..num_classes`).
    pub num_classes: usize,
    /// Candidate e-nodes in deterministic order (owner class, insertion order).
    pub nodes: Vec<NodeSpec>,
    /// Dense indices of the e-classes that must be materialised, ascending.
    pub roots: Vec<usize>,
    /// Optional per-class activation tensor size in bytes (`0.0` when empty or
    /// unspecified). Used by [`solve_island_with_memory_budget`] and
    /// [`peak_live_memory`].
    pub class_bytes: Vec<f64>,
}

/// Which algorithm produced a [`Solution`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// Tree relaxation; exact because no e-class is shared by consumers
    /// (roots count as consumers).
    Tree,
    /// Branch-and-bound completed and proved optimality.
    Exact,
    /// Deterministic single-payment heuristic.
    Greedy,
}

impl Mode {
    /// Stable name for reporting across the FFI boundary.
    pub fn name(self) -> &'static str {
        match self {
            Mode::Tree => "tree",
            Mode::Exact => "exact",
            Mode::Greedy => "greedy",
        }
    }
}

/// A selection over an island plus the provenance of the search.
#[derive(Clone, Debug)]
pub struct Solution {
    /// `Some(node index)` for every materialised class, `None` otherwise.
    pub selection: Vec<Option<usize>>,
    /// Algorithm that produced the selection.
    pub mode: Mode,
    /// Whether `mode == Exact` (optimality proved) or the island was a tree.
    pub exact: bool,
    /// Single-payment cost of the roots' closure (`0.0` when no root is
    /// materialised).
    pub total: f64,
    /// Admissible lower bound on the optimum. For a completed exact search it
    /// is the root lower bound; for a greedy fallback it is the sum of the
    /// roots' cheapest e-node costs. Never exceeds `total` for non-negative
    /// work-unit costs.
    pub bound: f64,
    /// Cost of the deterministic greedy fallback, for gap reporting.
    pub greedy_total: f64,
    /// Number of branch-and-bound expansions the search used; ``0`` on the
    /// tree and oversize-greedy paths, which never enter the search.
    pub expansions: usize,
    /// Peak live activation memory (bytes) of the selected DAG under the
    /// deterministic min-live-delta topological schedule (`0.0` when
    /// `class_bytes` is empty or no root is materialised).
    pub peak_memory_bytes: f64,
    /// Whether the selection satisfies any requested `max_peak_memory_bytes`
    /// constraint (always `true` when unconstrained).
    pub feasible: bool,
}

impl Solution {
    /// Non-negative optimality gap `max(0.0, total - bound)` for feasible
    /// solutions (`0.0` when infeasible).
    pub fn optimality_gap(&self) -> f64 {
        if !self.feasible || !self.total.is_finite() || !self.bound.is_finite() {
            return 0.0;
        }
        (self.total - self.bound).max(0.0)
    }
}

impl Island {
    /// Build an island, normalising the root list.
    pub fn new(num_classes: usize, nodes: Vec<NodeSpec>, roots: Vec<usize>) -> Self {
        let mut roots = roots;
        roots.sort_unstable();
        roots.dedup();
        Self {
            num_classes,
            nodes,
            roots,
            class_bytes: Vec::new(),
        }
    }

    /// Attach per-class activation tensor sizes (bytes) to this island.
    pub fn with_class_bytes(mut self, class_bytes: Vec<f64>) -> Self {
        self.class_bytes = class_bytes;
        self
    }

    #[inline]
    fn class_size(&self, class: usize) -> f64 {
        self.class_bytes.get(class).copied().unwrap_or(0.0)
    }

    fn nodes_of(&self) -> Vec<Vec<usize>> {
        let mut nodes_of = vec![Vec::new(); self.num_classes];
        for (index, node) in self.nodes.iter().enumerate() {
            if node.class < self.num_classes {
                nodes_of[node.class].push(index);
            }
        }
        nodes_of
    }

    fn min_node_cost(&self, nodes_of: &[Vec<usize>]) -> Vec<f64> {
        let mut result = vec![f64::INFINITY; self.num_classes];
        for (owner, entries) in nodes_of.iter().enumerate() {
            let mut cheapest = f64::INFINITY;
            for &node in entries {
                if self.nodes[node].cost < cheapest {
                    cheapest = self.nodes[node].cost;
                }
            }
            result[owner] = cheapest;
        }
        result
    }
}

/// Materialised classes of `selection` reachable from the roots.
fn closure(island: &Island, selection: &[Option<usize>]) -> Vec<bool> {
    let mut visited = vec![false; island.num_classes];
    let mut stack: Vec<usize> = Vec::new();
    for &root in &island.roots {
        if root < island.num_classes && selection[root].is_some() && !visited[root] {
            visited[root] = true;
            stack.push(root);
        }
    }
    while let Some(owner) = stack.pop() {
        let Some(node_index) = selection[owner] else {
            continue;
        };
        for &child in &island.nodes[node_index].children {
            if !visited[child] {
                visited[child] = true;
                stack.push(child);
            }
        }
    }
    // A root is only materialised when the selection gives it an e-node. The
    // island builder only supplies roots with a resolvable derivation, so an
    // absent root here has no candidate and contributes no cost; it is left
    // unmaterialised rather than being marked with an imaginary zero-cost
    // e-node. The Python reference's `_closure` behaves identically.
    visited
}

/// Single-payment cost of the roots' closure.
fn closure_cost(island: &Island, selection: &[Option<usize>]) -> f64 {
    let visited = closure(island, selection);
    let mut total = 0.0;
    for (owner, &seen) in visited.iter().enumerate() {
        if !seen {
            continue;
        }
        if let Some(node_index) = selection[owner] {
            total += island.nodes[node_index].cost;
        }
    }
    total
}

/// Peak live activation memory (bytes) of `selection` under a deterministic
/// min-live-delta topological schedule (MKT-332).
///
/// Each materialised class allocates `island.class_size(c)` when executed, and
/// each child `d` is freed after its last consumer executes (unless `d` is a
/// requested root, which remains live). Among ready classes, the scheduler
/// picks the one minimizing `(alloc - freed, class_id)` so intermediates are
/// retired as early as possible. Returns `0.0` when `class_bytes` is empty or
/// no root is materialised, and `f64::INFINITY` if `selection` is cyclic.
pub fn peak_live_memory(island: &Island, selection: &[Option<usize>]) -> f64 {
    if island.class_bytes.is_empty() {
        return 0.0;
    }
    let visited = closure(island, selection);
    let materialised_count = visited.iter().filter(|&&v| v).count();
    if materialised_count == 0 {
        return 0.0;
    }
    let mut is_root = vec![false; island.num_classes];
    for &root in &island.roots {
        if root < island.num_classes {
            is_root[root] = true;
        }
    }
    let mut rem_uses = vec![0usize; island.num_classes];
    let mut unready_children = vec![0usize; island.num_classes];
    let mut parents_of: Vec<Vec<usize>> = vec![Vec::new(); island.num_classes];
    for (owner, &seen) in visited.iter().enumerate() {
        if !seen {
            continue;
        }
        let Some(node_index) = selection[owner] else {
            continue;
        };
        let children = &island.nodes[node_index].children;
        unready_children[owner] = children.len();
        for &child in children {
            rem_uses[child] += 1;
            parents_of[child].push(owner);
        }
    }

    let mut ready: Vec<usize> = (0..island.num_classes)
        .filter(|&c| visited[c] && unready_children[c] == 0)
        .collect();
    let mut live = 0.0_f64;
    let mut peak = 0.0_f64;
    let mut executed = 0usize;

    while !ready.is_empty() {
        let mut best_pos = 0usize;
        let mut best_key = (f64::INFINITY, usize::MAX);
        for (pos, &c) in ready.iter().enumerate() {
            let alloc = island.class_size(c);
            let mut freed = 0.0_f64;
            if let Some(node_index) = selection[c] {
                for &child in &island.nodes[node_index].children {
                    if !is_root[child] && rem_uses[child] == 1 {
                        freed += island.class_size(child);
                    }
                }
            }
            let key = (alloc - freed, c);
            if key
                .0
                .total_cmp(&best_key.0)
                .then(key.1.cmp(&best_key.1))
                .is_lt()
            {
                best_key = key;
                best_pos = pos;
            }
        }
        let c = ready.swap_remove(best_pos);
        executed += 1;
        live += island.class_size(c);
        if live > peak {
            peak = live;
        }
        if let Some(node_index) = selection[c] {
            for &child in &island.nodes[node_index].children {
                rem_uses[child] -= 1;
                if rem_uses[child] == 0 && !is_root[child] {
                    live = (live - island.class_size(child)).max(0.0);
                }
            }
        }
        for &parent in &parents_of[c] {
            unready_children[parent] -= 1;
            if unready_children[parent] == 0 {
                ready.push(parent);
            }
        }
    }

    if executed != materialised_count {
        return f64::INFINITY;
    }
    peak
}

/// Instantaneous live activation bytes required when `node_index` executes:
/// its own output plus all distinct child tensors.
#[inline]
fn instant_live_bytes(island: &Island, owner: usize, node_index: usize) -> f64 {
    let mut total = island.class_size(owner);
    let children = &island.nodes[node_index].children;
    for (idx, &child) in children.iter().enumerate() {
        if child != owner && !children[..idx].contains(&child) {
            total += island.class_size(child);
        }
    }
    total
}

/// Whether the roots' closure of `selection` is acyclic.
fn is_acyclic(island: &Island, selection: &[Option<usize>]) -> bool {
    let mut state = vec![0u8; island.num_classes];
    let mut stack: Vec<(usize, usize)> = Vec::new();
    for &root in &island.roots {
        if root >= island.num_classes || state[root] != 0 {
            continue;
        }
        state[root] = 1;
        stack.push((root, 0));
        while let Some((owner, cursor)) = stack.last().copied() {
            let Some(node_index) = selection[owner] else {
                state[owner] = 2;
                stack.pop();
                continue;
            };
            let children = &island.nodes[node_index].children;
            if cursor >= children.len() {
                state[owner] = 2;
                stack.pop();
                continue;
            }
            if let Some(top) = stack.last_mut() {
                top.1 = cursor + 1;
            }
            let child = children[cursor];
            if state[child] == 1 {
                return false;
            }
            if state[child] == 0 {
                state[child] = 1;
                stack.push((child, 0));
            }
        }
    }
    true
}

/// Reference bottom-up relaxation with per-edge subtree costs.
///
/// Mirrors the pre-MKT-203 tree extractor: a class is assigned once every child
/// class has a value, and its cost is the e-node cost plus the sum of its
/// arguments' subtree costs. The relaxation is a FIFO worklist (a parent is
/// re-evaluated when a child improves) so a deep chain resolves linearly; costs
/// only decrease and updates use a strict-improvement comparison, so the fixed
/// point and the tie-breaks match the full-pass reference loop exactly.
fn tree_extract(island: &Island) -> (Vec<Option<usize>>, Vec<f64>) {
    let mut parents: Vec<Vec<usize>> = vec![Vec::new(); island.num_classes];
    for (node_index, node) in island.nodes.iter().enumerate() {
        for &child in &node.children {
            parents[child].push(node_index);
        }
    }
    let mut best = vec![f64::INFINITY; island.num_classes];
    let mut chosen: Vec<Option<usize>> = vec![None; island.num_classes];
    let mut queue: std::collections::VecDeque<usize> = std::collections::VecDeque::new();
    let mut queued = vec![false; island.nodes.len()];
    for (node_index, node) in island.nodes.iter().enumerate() {
        if node.children.is_empty() {
            queue.push_back(node_index);
            queued[node_index] = true;
        }
    }
    while let Some(node_index) = queue.pop_front() {
        queued[node_index] = false;
        let node = &island.nodes[node_index];
        let owner = node.class;
        let mut total = node.cost;
        let mut resolved = true;
        for &child in &node.refs {
            let child_cost = best[child];
            if child_cost.is_infinite() {
                resolved = false;
                break;
            }
            total += child_cost;
        }
        if !resolved {
            continue;
        }
        if total < best[owner] - TIE_EPS {
            best[owner] = total;
            chosen[owner] = Some(node_index);
            for &parent in &parents[owner] {
                if !queued[parent] {
                    queued[parent] = true;
                    queue.push_back(parent);
                }
            }
        }
    }
    (chosen, best)
}

/// Deterministic single-payment greedy heuristic with cycle refusal.
fn greedy(
    island: &Island,
    nodes_of: &[Vec<usize>],
    tree_selection: &[Option<usize>],
    max_peak_memory_bytes: Option<f64>,
) -> (Vec<Option<usize>>, f64, bool) {
    let min_cost = island.min_node_cost(nodes_of);
    let mut indegree = vec![0usize; island.num_classes];
    for node in &island.nodes {
        for &child in &node.children {
            indegree[child] += 1;
        }
    }
    let fits_budget = |sel: &[Option<usize>]| -> bool {
        match max_peak_memory_bytes {
            None => true,
            Some(budget) => peak_live_memory(island, sel) <= budget,
        }
    };
    let mut best_feasible = fits_budget(tree_selection);
    let mut best_selection: Vec<Option<usize>> = if best_feasible {
        tree_selection.to_vec()
    } else {
        vec![None; island.num_classes]
    };
    let mut best_total = if best_feasible {
        closure_cost(island, &best_selection)
    } else {
        f64::INFINITY
    };

    let choose = |free: &[bool]| -> Vec<Option<usize>> {
        let mut selection: Vec<Option<usize>> = vec![None; island.num_classes];
        for owner in 0..island.num_classes {
            let mut best_key: Option<(f64, usize)> = None;
            let mut best_node: Option<usize> = None;
            for &node_index in &nodes_of[owner] {
                let node = &island.nodes[node_index];
                let mut estimate = node.cost;
                for &child in &node.children {
                    if !free[child] {
                        estimate += min_cost[child];
                    }
                }
                let key = (estimate, node_index);
                let replace = match best_key {
                    None => true,
                    Some(current) => key
                        .0
                        .total_cmp(&current.0)
                        .then(key.1.cmp(&current.1))
                        .is_lt(),
                };
                if replace {
                    best_key = Some(key);
                    best_node = Some(node_index);
                }
            }
            selection[owner] = best_node;
        }
        selection
    };

    // Two rounds, matching the Python reference exactly:
    //   round 0 frees every shared class (the optimistic single-payment view);
    //   round 1 frees only the shared classes the best selection materialises,
    //   so an unused facility stops attracting consumers.
    // The reference never evaluates a third candidate priced with an empty
    // `free` set, so neither does this engine; evaluating one would let ties
    // select different e-nodes in the two engines.
    let mut free = vec![false; island.num_classes];
    for (index, &count) in indegree.iter().enumerate() {
        free[index] = count > 1;
    }
    for round in 0..2 {
        let candidate = choose(&free);
        if is_acyclic(island, &candidate) && fits_budget(&candidate) {
            let total = closure_cost(island, &candidate);
            if !best_feasible || total < best_total - TIE_EPS {
                best_selection = candidate;
                best_total = total;
                best_feasible = true;
            }
        }
        match round {
            0 => {
                let visited = closure(island, &best_selection);
                for index in 0..island.num_classes {
                    free[index] = visited[index] && indegree[index] > 1;
                }
            }
            _ => break,
        }
    }

    // When a peak-memory budget is active and cost-greedy rounds did not fit,
    // try a deterministic minimum-instant-live selection so oversize islands or
    // tight expansion caps can still find a feasible schedule.
    if max_peak_memory_bytes.is_some() && !best_feasible {
        let mut selection: Vec<Option<usize>> = vec![None; island.num_classes];
        for owner in 0..island.num_classes {
            let mut best_key: Option<(f64, f64, usize)> = None;
            let mut best_node: Option<usize> = None;
            for &node_index in &nodes_of[owner] {
                let key = (
                    instant_live_bytes(island, owner, node_index),
                    island.nodes[node_index].cost,
                    node_index,
                );
                let replace = match best_key {
                    None => true,
                    Some(current) => key
                        .0
                        .total_cmp(&current.0)
                        .then(key.1.total_cmp(&current.1))
                        .then(key.2.cmp(&current.2))
                        .is_lt(),
                };
                if replace {
                    best_key = Some(key);
                    best_node = Some(node_index);
                }
            }
            selection[owner] = best_node;
        }
        if is_acyclic(island, &selection) && fits_budget(&selection) {
            best_total = closure_cost(island, &selection);
            best_selection = selection;
            best_feasible = true;
        }
    }

    (best_selection, best_total, best_feasible)
}

/// Drop classes no root's selection reaches.
fn project(island: &Island, selection: &[Option<usize>]) -> Vec<Option<usize>> {
    let visited = closure(island, selection);
    let mut projected = vec![None; island.num_classes];
    for owner in 0..island.num_classes {
        if visited[owner] {
            projected[owner] = selection[owner];
        }
    }
    projected
}

fn truncate_low20_bits(val: f64) -> f64 {
    f64::from_bits(val.to_bits() & !0xFFFFF_u64)
}

fn next_down_f64(val: f64) -> f64 {
    if val.is_nan() || val == f64::NEG_INFINITY {
        return val;
    }
    if val == 0.0 {
        return f64::from_bits((-0.0_f64).to_bits() + 1);
    }
    let bits = val.to_bits();
    if val > 0.0 {
        f64::from_bits(bits - 1)
    } else {
        f64::from_bits(bits + 1)
    }
}

fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let v = s - a;
    (s, (a - (s - v)) + (b - v))
}

fn compute_must_classes(
    num_classes: usize,
    options: &[Vec<usize>],
    island: &Island,
) -> Vec<Vec<usize>> {
    let words = num_classes.div_ceil(64);
    if words == 0 {
        return Vec::new();
    }
    let last_bits = num_classes % 64;
    let last_mask = if last_bits == 0 {
        u64::MAX
    } else {
        (1u64 << last_bits) - 1
    };
    let mut must = vec![u64::MAX; num_classes * words];
    for c in 0..num_classes {
        must[c * words + (words - 1)] = last_mask;
    }
    let mut inter = vec![0u64; words];
    let mut ch_union = vec![0u64; words];
    let mut changed = true;
    while changed {
        changed = false;
        for (c, opts) in options.iter().enumerate() {
            inter.fill(0);
            if !opts.is_empty() {
                inter.fill(u64::MAX);
                inter[words - 1] = last_mask;
                for &n in opts {
                    ch_union.fill(0);
                    for &d in &island.nodes[n].children {
                        let d_base = d * words;
                        for (u_slot, &m_word) in
                            ch_union.iter_mut().zip(&must[d_base..d_base + words])
                        {
                            *u_slot |= m_word;
                        }
                    }
                    for (i_slot, &u_word) in inter.iter_mut().zip(&ch_union) {
                        *i_slot &= u_word;
                    }
                }
            }
            inter[c / 64] |= 1u64 << (c % 64);
            let c_base = c * words;
            if must[c_base..c_base + words] != inter[..] {
                must[c_base..c_base + words].copy_from_slice(&inter);
                changed = true;
            }
        }
    }
    let mut result = vec![Vec::new(); num_classes];
    for (c, items) in result.iter_mut().enumerate() {
        let c_base = c * words;
        for w in 0..words {
            let mut bits = must[c_base + w];
            while bits != 0 {
                let bit = bits.trailing_zeros() as usize;
                items.push(w * 64 + bit);
                bits &= bits - 1;
            }
        }
    }
    result
}

fn compute_bottom_up_order(
    num_classes: usize,
    options: &[Vec<usize>],
    island: &Island,
) -> Vec<usize> {
    let inf_h = num_classes + 1;
    let mut height = vec![inf_h; num_classes];
    let mut changed = true;
    while changed {
        changed = false;
        for (c, opts) in options.iter().enumerate() {
            for &n in opts {
                let ch = &island.nodes[n].children;
                let h = if ch.is_empty() {
                    0
                } else {
                    let mut mx = 0usize;
                    let mut ok = true;
                    for &d in ch {
                        let hd = height[d];
                        if hd >= inf_h {
                            ok = false;
                            break;
                        }
                        if hd > mx {
                            mx = hd;
                        }
                    }
                    if !ok {
                        continue;
                    }
                    1 + mx
                };
                if h < height[c] {
                    height[c] = h;
                    changed = true;
                }
            }
        }
    }
    let mut order: Vec<usize> = (0..num_classes).collect();
    order.sort_by_key(|&c| (height[c], c));
    order
}

struct Search<'a> {
    island: &'a Island,
    options: Vec<Vec<usize>>,
    node_cost: Vec<f64>,
    min_cost: Vec<f64>,
    must_classes: Vec<Vec<usize>>,
    bottom_up_order: Vec<usize>,
    edge_parent: Vec<usize>,
    edge_child: Vec<usize>,
    in_edges_of_child: Vec<Vec<(usize, usize)>>,
    node_edges: Vec<Vec<(usize, usize)>>,
    selection: Vec<Option<usize>>,
    required: Vec<bool>,
    frontier_lower: f64,
    undecided: usize,
    cost: f64,
    best_selection: Vec<Option<usize>>,
    best_total: f64,
    expansions: usize,
    max_expansions: usize,
    timed_out: bool,
    root_bound: f64,
    visit_stamp: Vec<u32>,
    stamp: u32,
    max_peak_memory_bytes: Option<f64>,
    min_instant_live: Vec<f64>,
}

impl<'a> Search<'a> {
    fn new(
        island: &'a Island,
        nodes_of: &'a [Vec<usize>],
        incumbent: &[Option<usize>],
        incumbent_total: f64,
        max_expansions: usize,
        max_peak_memory_bytes: Option<f64>,
    ) -> Self {
        let node_cost: Vec<f64> = island.nodes.iter().map(|node| node.cost).collect();
        let mut min_cost = island.min_node_cost(nodes_of);

        // Dominance pruning: e-node `other` dominates `node` when it costs no
        // more and needs a subset of `node`'s children. On a full tie the
        // earlier e-node survives, preserving the reference extractor's first
        // choice.
        let mut options: Vec<Vec<usize>> = vec![Vec::new(); island.num_classes];
        for owner in 0..island.num_classes {
            for &node_index in &nodes_of[owner] {
                let mut dominated = false;
                for &other in &nodes_of[owner] {
                    if other == node_index {
                        continue;
                    }
                    if node_cost[other] > node_cost[node_index] + TIE_EPS {
                        continue;
                    }
                    let subset = island.nodes[other]
                        .children
                        .iter()
                        .all(|child| island.nodes[node_index].children.contains(child));
                    if !subset {
                        continue;
                    }
                    if node_cost[other] < node_cost[node_index] - TIE_EPS || other < node_index {
                        dominated = true;
                        break;
                    }
                }
                if !dominated {
                    options[owner].push(node_index);
                }
            }
        }
        for owner in 0..island.num_classes {
            if !options[owner].is_empty() {
                let mut cheapest = f64::INFINITY;
                for &node_index in &options[owner] {
                    if node_cost[node_index] < cheapest {
                        cheapest = node_cost[node_index];
                    }
                }
                min_cost[owner] = cheapest;
            }
        }

        let must_classes = compute_must_classes(island.num_classes, &options, island);
        let bottom_up_order = compute_bottom_up_order(island.num_classes, &options, island);

        let mut edge_parent: Vec<usize> = Vec::new();
        let mut edge_child: Vec<usize> = Vec::new();
        let mut in_edges_of_child: Vec<Vec<(usize, usize)>> = vec![Vec::new(); island.num_classes];
        let mut node_edges: Vec<Vec<(usize, usize)>> = vec![Vec::new(); island.nodes.len()];
        let mut distinct_children: Vec<usize> = Vec::new();

        for (p, opts) in options.iter().enumerate() {
            distinct_children.clear();
            for &n in opts {
                for &d in &island.nodes[n].children {
                    distinct_children.push(d);
                }
            }
            distinct_children.sort_unstable();
            distinct_children.dedup();
            let base_eid = edge_parent.len();
            for (offset, &d) in distinct_children.iter().enumerate() {
                let eid = base_eid + offset;
                edge_parent.push(p);
                edge_child.push(d);
                in_edges_of_child[d].push((p, eid));
            }
            for &n in opts {
                node_edges[n] = island.nodes[n]
                    .children
                    .iter()
                    .filter_map(|&d| {
                        distinct_children
                            .binary_search(&d)
                            .ok()
                            .map(|pos| (d, base_eid + pos))
                    })
                    .collect();
            }
        }

        let mut min_instant_live = vec![0.0_f64; island.num_classes];
        if max_peak_memory_bytes.is_some() {
            for owner in 0..island.num_classes {
                let mut best_inst = f64::INFINITY;
                for &n in &options[owner] {
                    let inst = instant_live_bytes(island, owner, n);
                    if inst < best_inst {
                        best_inst = inst;
                    }
                }
                min_instant_live[owner] = best_inst;
            }
        }

        Self {
            island,
            options,
            node_cost,
            min_cost,
            must_classes,
            bottom_up_order,
            edge_parent,
            edge_child,
            in_edges_of_child,
            node_edges,
            selection: vec![None; island.num_classes],
            required: vec![false; island.num_classes],
            frontier_lower: 0.0,
            undecided: 0,
            cost: 0.0,
            best_selection: incumbent.to_vec(),
            best_total: incumbent_total,
            expansions: 0,
            max_expansions,
            timed_out: false,
            root_bound: 0.0,
            visit_stamp: vec![0; island.num_classes],
            stamp: 0,
            max_peak_memory_bytes,
            min_instant_live,
        }
    }

    fn require(&mut self, owner: usize) -> bool {
        if self.required[owner] {
            return false;
        }
        self.required[owner] = true;
        self.frontier_lower += self.min_cost[owner];
        self.undecided += 1;
        true
    }

    fn require_with_must(&mut self, owner: usize, newly_required: &mut Vec<usize>) {
        let end = self.must_classes[owner].len();
        for idx in 0..end {
            let m = self.must_classes[owner][idx];
            if self.require(m) {
                newly_required.push(m);
            }
        }
    }

    fn eval_lagrangian(&self, subgrad_iters: usize) -> (f64, Vec<f64>) {
        let num_classes = self.island.num_classes;
        let num_edges = self.edge_parent.len();

        let mut reachable = vec![false; num_classes];
        let mut stack: Vec<usize> = Vec::new();
        for (c, &req) in self.required.iter().enumerate() {
            if req && self.selection[c].is_none() {
                reachable[c] = true;
                stack.push(c);
            }
        }
        while let Some(c) = stack.pop() {
            for &n in &self.options[c] {
                for &d in &self.island.nodes[n].children {
                    if self.selection[d].is_none() && !reachable[d] {
                        reachable[d] = true;
                        stack.push(d);
                    }
                }
            }
        }

        let mut lam = vec![0.0; num_edges];
        let mut in_sum = vec![0.0; num_classes];
        let mut preferred_parents: Vec<(usize, usize)> = Vec::new();

        // 1. Bottom-up dual-ascent warm-start: distribute each non-required
        // class's slack across active parents whose current cheapest option
        // consumes `d`.
        for &d in &self.bottom_up_order {
            if self.required[d] || !reachable[d] || self.options[d].is_empty() {
                continue;
            }
            let mut m_d = f64::INFINITY;
            for &n in &self.options[d] {
                let mut c_n = self.node_cost[n];
                for &(ch, eid) in &self.node_edges[n] {
                    if !self.required[ch] {
                        c_n += lam[eid];
                    }
                }
                if c_n < m_d {
                    m_d = c_n;
                }
            }
            let slack = m_d - in_sum[d];
            if slack <= 0.0 || !slack.is_finite() {
                continue;
            }
            preferred_parents.clear();
            for &(p, eid) in &self.in_edges_of_child[d] {
                if self.selection[p].is_none() && reachable[p] && !self.options[p].is_empty() {
                    let mut best_p_cost = f64::INFINITY;
                    let mut best_uses_d = false;
                    for &np in &self.options[p] {
                        let mut cp = self.node_cost[np];
                        let mut uses_d = false;
                        for &(chp, eidp) in &self.node_edges[np] {
                            if chp == d {
                                uses_d = true;
                            }
                            if !self.required[chp] {
                                cp += lam[eidp];
                            }
                        }
                        if cp < best_p_cost - TIE_EPS {
                            best_p_cost = cp;
                            best_uses_d = uses_d;
                        } else if (cp - best_p_cost).abs() <= TIE_EPS && uses_d {
                            best_uses_d = true;
                        }
                    }
                    if best_uses_d {
                        preferred_parents.push((p, eid));
                    }
                }
            }
            let k = preferred_parents.len();
            if k == 0 {
                continue;
            }
            if k == 1 {
                let eid = preferred_parents[0].1;
                lam[eid] += slack;
                in_sum[d] += slack;
            } else {
                let share = truncate_low20_bits(slack / (k as f64));
                let mut used = 0.0;
                for &(_p, eid) in &preferred_parents[..k - 1] {
                    lam[eid] += share;
                    used += share;
                }
                let rem = slack - used;
                lam[preferred_parents[k - 1].1] += rem;
                in_sum[d] += used + rem;
            }
        }

        // 2. Evaluate L(lambda) with error-free `two_sum` compensation and
        // tighten multipliers via projected Polyak subgradient ascent.
        let mut best_lb = f64::NEG_INFINITY;
        let mut best_m = self.min_cost.clone();
        let mut mu = 1.5;
        let mut in_sum_s = vec![0.0; num_classes];
        let mut in_sum_e = vec![0.0; num_classes];
        let mut best_node = vec![usize::MAX; num_classes];
        let mut z_lr = vec![0i32; num_classes];
        let mut grad = vec![0.0; num_edges];

        for it in 0..=subgrad_iters {
            in_sum_s.fill(0.0);
            in_sum_e.fill(0.0);
            let mut had_inexact = false;
            for (eid, lam_slot) in lam.iter_mut().enumerate() {
                let p = self.edge_parent[eid];
                let d = self.edge_child[eid];
                if self.selection[p].is_some() || self.required[d] || !reachable[p] || !reachable[d]
                {
                    *lam_slot = 0.0;
                } else {
                    let v = *lam_slot;
                    if v != 0.0 {
                        let (s, err) = two_sum(in_sum_s[d], v);
                        in_sum_s[d] = s;
                        in_sum_e[d] += err;
                        if err != 0.0 {
                            had_inexact = true;
                        }
                    }
                }
            }

            let mut m_val = self.min_cost.clone();
            best_node.fill(usize::MAX);
            z_lr.fill(0);
            let mut lb_s = self.cost;
            let mut lb_e = 0.0;

            for c in 0..num_classes {
                if self.selection[c].is_some() {
                    continue;
                }
                if !self.required[c] && !reachable[c] {
                    continue;
                }
                let mut best_c_s = f64::INFINITY;
                let mut best_c_e = 0.0;
                let mut best_n = usize::MAX;
                for &n in &self.options[c] {
                    let mut vs = self.node_cost[n];
                    if !vs.is_finite() {
                        continue;
                    }
                    let mut ve = 0.0;
                    for &(ch, eid) in &self.node_edges[n] {
                        if !self.required[ch] {
                            let lv = lam[eid];
                            if lv != 0.0 {
                                let (s, e1) = two_sum(vs, lv);
                                vs = s;
                                ve += e1;
                                if e1 != 0.0 {
                                    had_inexact = true;
                                }
                            }
                        }
                    }
                    let (norm_s, norm_e) = two_sum(vs, ve);
                    if norm_s < best_c_s || (norm_s == best_c_s && norm_e < best_c_e) {
                        best_c_s = norm_s;
                        best_c_e = norm_e;
                        best_n = n;
                    }
                }
                if best_n == usize::MAX {
                    if self.required[c] {
                        return (f64::INFINITY, self.min_cost.clone());
                    }
                    continue;
                }
                m_val[c] = best_c_s;
                best_node[c] = best_n;
                let (phi_s, phi_e1) = two_sum(best_c_s, -in_sum_s[c]);
                let phi_e = phi_e1 + best_c_e - in_sum_e[c];
                if phi_e1 != 0.0 {
                    had_inexact = true;
                }
                let (phi_norm_s, _) = two_sum(phi_s, phi_e);
                if self.required[c] || phi_norm_s < 0.0 {
                    z_lr[c] = 1;
                    let (ns, lbe1) = two_sum(lb_s, phi_s);
                    lb_s = ns;
                    lb_e += lbe1 + phi_e;
                    if lbe1 != 0.0 {
                        had_inexact = true;
                    }
                }
            }

            let mut lb = lb_s + lb_e;
            if had_inexact {
                lb = next_down_f64(lb);
            }

            if lb > best_lb {
                best_lb = lb;
                best_m = m_val;
            } else {
                mu *= 0.75;
            }

            if best_lb >= self.best_total - TIE_EPS || it == subgrad_iters {
                break;
            }

            grad.fill(0.0);
            let mut norm_sq = 0.0;
            for eid in 0..num_edges {
                let p = self.edge_parent[eid];
                let d = self.edge_child[eid];
                if self.selection[p].is_some() || self.required[d] || !reachable[p] || !reachable[d]
                {
                    continue;
                }
                let mut u_pd = 0i32;
                if z_lr[p] == 1 && best_node[p] != usize::MAX {
                    for &(ch, _) in &self.node_edges[best_node[p]] {
                        if ch == d {
                            u_pd = 1;
                            break;
                        }
                    }
                }
                let g = (u_pd - z_lr[d]) as f64;
                if g != 0.0 {
                    if lam[eid] == 0.0 && g < 0.0 {
                        continue;
                    }
                    grad[eid] = g;
                    norm_sq += g * g;
                }
            }

            if norm_sq == 0.0 || !self.best_total.is_finite() {
                break;
            }
            let step = mu * (self.best_total - lb) / norm_sq;
            for eid in 0..num_edges {
                let g = grad[eid];
                if g != 0.0 {
                    let nxt_val = lam[eid] + step * g;
                    lam[eid] = if nxt_val > 0.0 { nxt_val } else { 0.0 };
                }
            }
        }

        (best_lb, best_m)
    }

    fn reaches(&mut self, start: usize, target: usize) -> bool {
        self.stamp = self.stamp.wrapping_add(1);
        if self.stamp == 0 {
            self.visit_stamp.iter_mut().for_each(|slot| *slot = 0);
            self.stamp = 1;
        }
        let stamp = self.stamp;
        let mut stack = vec![start];
        self.visit_stamp[start] = stamp;
        while let Some(owner) = stack.pop() {
            if owner == target {
                return true;
            }
            let Some(node_index) = self.selection[owner] else {
                continue;
            };
            for &child in &self.island.nodes[node_index].children {
                if self.visit_stamp[child] != stamp {
                    self.visit_stamp[child] = stamp;
                    stack.push(child);
                }
            }
        }
        false
    }

    fn ordered(&self, owner: usize, eff_cost: &[f64]) -> Vec<usize> {
        let mut ordered: Vec<(f64, usize)> = Vec::with_capacity(self.options[owner].len());
        for &node_index in &self.options[owner] {
            let mut estimate = self.node_cost[node_index];
            for &child in &self.island.nodes[node_index].children {
                if !self.required[child] {
                    estimate += eff_cost[child];
                }
            }
            ordered.push((estimate, node_index));
        }
        ordered.sort_by(|left, right| left.0.total_cmp(&right.0).then(left.1.cmp(&right.1)));
        ordered.into_iter().map(|(_, node)| node).collect()
    }

    fn choose_class(&self, eff_cost: &[f64]) -> Option<usize> {
        use std::cmp::Reverse;

        let mut best_owner: Option<usize> = None;
        // The third key is `Reverse(owner)` so the lexicographic maximum breaks
        // ties toward the *smallest* class id, matching the Python reference's
        // maximisation of `-owner`.
        let mut best_key: Option<(f64, f64, Reverse<usize>)> = None;
        for (owner, &eff) in eff_cost.iter().enumerate() {
            if !self.required[owner] || self.selection[owner].is_some() {
                continue;
            }
            let mut option_costs: Vec<f64> = self.options[owner]
                .iter()
                .map(|&node| self.node_cost[node])
                .collect();
            option_costs.sort_by(f64::total_cmp);
            let regret = if option_costs.len() > 1 {
                option_costs[1] - option_costs[0]
            } else {
                0.0
            };
            let key = (eff, regret, Reverse(owner));
            let replace = match best_key {
                None => true,
                Some((min, regret_best, owner_best)) => key
                    .0
                    .total_cmp(&min)
                    .then(key.1.total_cmp(&regret_best))
                    .then(key.2.cmp(&owner_best))
                    .is_gt(),
            };
            if replace {
                best_key = Some(key);
                best_owner = Some(owner);
            }
        }
        best_owner
    }

    fn search(&mut self) {
        self.expansions += 1;
        if self.undecided == 0 {
            self.frontier_lower = 0.0;
        }
        let fast_lower = if self.undecided == 0 {
            self.cost
        } else {
            next_down_f64(self.cost + self.frontier_lower)
        };
        if self.expansions == 1 {
            self.root_bound = fast_lower;
        }
        // The budget is counted in expansions (MKT-1393) and checked at every
        // expansion, root included: a zero budget falls back to greedy
        // immediately (the documented contract, with the fast root bound
        // still reported), and a pathologically large search stops exactly
        // at the cap. The count depends only on the island, never on a clock.
        if self.expansions > self.max_expansions {
            self.timed_out = true;
            return;
        }
        if fast_lower >= self.best_total - TIE_EPS {
            return;
        }
        if self.undecided == 0 {
            if let Some(budget) = self.max_peak_memory_bytes {
                if peak_live_memory(self.island, &self.selection) > budget {
                    return;
                }
            }
            self.best_total = self.cost;
            self.best_selection = self.selection.clone();
            return;
        }
        let iters = if self.expansions == 1 {
            12
        } else if self.expansions <= 32 {
            6
        } else {
            2
        };
        let (lower, eff_cost) = self.eval_lagrangian(iters);
        if self.expansions == 1 {
            self.root_bound = lower;
        }
        if lower >= self.best_total - TIE_EPS {
            return;
        }
        let Some(owner) = self.choose_class(&eff_cost) else {
            return;
        };
        for node_index in self.ordered(owner, &eff_cost) {
            if let Some(budget) = self.max_peak_memory_bytes {
                if instant_live_bytes(self.island, owner, node_index) > budget {
                    continue;
                }
            }
            let children = self.island.nodes[node_index].children.clone();
            if children.iter().any(|&child| self.reaches(child, owner)) {
                continue;
            }
            self.selection[owner] = Some(node_index);
            self.cost += self.node_cost[node_index];
            self.frontier_lower -= self.min_cost[owner];
            self.undecided -= 1;
            let mut newly_required: Vec<usize> = Vec::new();
            for &child in &children {
                if child != owner {
                    self.require_with_must(child, &mut newly_required);
                }
            }
            let mem_pruned = match self.max_peak_memory_bytes {
                Some(budget) => newly_required
                    .iter()
                    .any(|&m| self.min_instant_live[m] > budget),
                None => false,
            };
            if !mem_pruned {
                self.search();
            }
            for &child in &newly_required {
                self.required[child] = false;
                self.frontier_lower -= self.min_cost[child];
                self.undecided -= 1;
            }
            self.undecided += 1;
            self.frontier_lower += self.min_cost[owner];
            self.cost -= self.node_cost[node_index];
            self.selection[owner] = None;
            if self.timed_out {
                return;
            }
        }
    }
}

/// Solve one island: tree fast path, exact branch-and-bound, greedy fallback.
///
/// `max_expansions` is the deterministic work budget (MKT-1393): a zero
/// budget falls back to greedy immediately, one evaluates only the root
/// relaxation. Exposed explicitly so tests can exercise the fallback
/// deterministically on a host of any speed.
pub fn solve_island(island: &Island, max_exact_nodes: usize, max_expansions: usize) -> Solution {
    solve_island_with_memory_budget(island, max_exact_nodes, max_expansions, None)
}

/// Solve one island with an optional peak live activation memory constraint
/// (MKT-332). When `max_peak_memory_bytes` is `None`, behavior is identical to
/// [`solve_island`]. When `Some(budget)` is given, selections exceeding
/// `budget` are rejected; if no feasible schedule fits, returns an empty
/// selection with `feasible = false` and `exact = false`.
pub fn solve_island_with_memory_budget(
    island: &Island,
    max_exact_nodes: usize,
    max_expansions: usize,
    max_peak_memory_bytes: Option<f64>,
) -> Solution {
    solve_island_components(
        island,
        max_exact_nodes,
        max_expansions,
        max_peak_memory_bytes,
    )
}

/// Independent decision components, ordered by their smallest class index.
///
/// Two e-classes interact only when one is a child of the other's candidate
/// e-nodes, so connected components of that graph are independent extraction
/// problems (no cross-component sharing and no cross-component cycle). Solving
/// them separately is exact and keeps a graph made of many small regions from
/// spending the whole search budget on their product.
fn components(island: &Island) -> Vec<Vec<usize>> {
    let mut parent: Vec<usize> = (0..island.num_classes).collect();
    fn find(parent: &mut [usize], mut index: usize) -> usize {
        let mut root = index;
        while parent[root] != root {
            root = parent[root];
        }
        while parent[index] != root {
            let next = parent[index];
            parent[index] = root;
            index = next;
        }
        root
    }
    for node in &island.nodes {
        for &child in &node.children {
            let left = find(&mut parent, node.class);
            let right = find(&mut parent, child);
            if left == right {
                continue;
            }
            if left < right {
                parent[right] = left;
            } else {
                parent[left] = right;
            }
        }
    }
    let mut groups: Vec<Vec<usize>> = Vec::new();
    let mut slot_of: Vec<Option<usize>> = vec![None; island.num_classes];
    for owner in 0..island.num_classes {
        let root = find(&mut parent, owner);
        let slot = match slot_of[root] {
            Some(slot) => slot,
            None => {
                let slot = groups.len();
                groups.push(Vec::new());
                slot_of[root] = Some(slot);
                slot
            }
        };
        groups[slot].push(owner);
    }
    groups
}

/// Re-index ``classes`` (ascending) into a standalone island.
///
/// Returns the sub-island and, for every sub-island node, its node index in the
/// parent island, so a sub-solution maps back onto the full selection.
fn sub_island(island: &Island, classes: &[usize]) -> (Island, Vec<usize>) {
    let mut local = vec![usize::MAX; island.num_classes];
    for (index, &owner) in classes.iter().enumerate() {
        local[owner] = index;
    }
    let nodes_of = island.nodes_of();
    let mut nodes: Vec<NodeSpec> = Vec::new();
    let mut origin: Vec<usize> = Vec::new();
    for &owner in classes {
        for &node_index in &nodes_of[owner] {
            let node = &island.nodes[node_index];
            origin.push(node_index);
            nodes.push(NodeSpec {
                class: local[owner],
                cost: node.cost,
                children: node.children.iter().map(|&child| local[child]).collect(),
                refs: node.refs.iter().map(|&child| local[child]).collect(),
            });
        }
    }
    let roots: Vec<usize> = island
        .roots
        .iter()
        .filter(|&&root| local[root] != usize::MAX)
        .map(|&root| local[root])
        .collect();
    let class_bytes = if island.class_bytes.is_empty() {
        Vec::new()
    } else {
        classes.iter().map(|&c| island.class_size(c)).collect()
    };
    (
        Island::new(classes.len(), nodes, roots).with_class_bytes(class_bytes),
        origin,
    )
}

fn solve_island_components(
    island: &Island,
    max_exact_nodes: usize,
    max_expansions: usize,
    max_peak_memory_bytes: Option<f64>,
) -> Solution {
    if island.nodes.is_empty() {
        return Solution {
            selection: vec![None; island.num_classes],
            mode: Mode::Tree,
            exact: true,
            total: 0.0,
            bound: 0.0,
            greedy_total: 0.0,
            expansions: 0,
            peak_memory_bytes: 0.0,
            feasible: true,
        };
    }
    let groups = components(island);
    if groups.len() <= 1 {
        return solve_single(
            island,
            max_exact_nodes,
            max_expansions,
            max_peak_memory_bytes,
        );
    }
    let mut combined: Vec<Option<usize>> = vec![None; island.num_classes];
    let mut mode = Mode::Tree;
    let mut exact = true;
    let mut total = 0.0;
    let mut bound = 0.0;
    let mut greedy_total = 0.0;
    let mut expansions = 0usize;
    let mut feasible = true;
    for classes in &groups {
        let (sub, origin) = sub_island(island, classes);
        if sub.roots.is_empty() {
            // A component with no requested root is not part of the artifact.
            // Skip it in both engines so a disconnected class can never change
            // the reported mode; the Python reference does the same.
            continue;
        }
        let solution = solve_single(&sub, max_exact_nodes, max_expansions, max_peak_memory_bytes);
        if !solution.feasible {
            feasible = false;
            exact = false;
            expansions += solution.expansions;
            continue;
        }
        for (local_owner, node_index) in solution.selection.iter().enumerate() {
            combined[classes[local_owner]] = node_index.map(|index| origin[index]);
        }
        total += solution.total;
        bound += solution.bound;
        greedy_total += solution.greedy_total;
        expansions += solution.expansions;
        exact = exact && solution.exact;
        match solution.mode {
            Mode::Greedy => mode = Mode::Greedy,
            Mode::Exact if mode == Mode::Tree => mode = Mode::Exact,
            _ => {}
        }
    }
    let peak_memory_bytes =
        if feasible && (max_peak_memory_bytes.is_some() || !island.class_bytes.is_empty()) {
            peak_live_memory(island, &combined)
        } else {
            0.0
        };
    if let Some(budget) = max_peak_memory_bytes {
        if peak_memory_bytes > budget {
            feasible = false;
        }
    }
    if !feasible {
        return Solution {
            selection: vec![None; island.num_classes],
            mode: Mode::Greedy,
            exact: false,
            total: 0.0,
            bound: 0.0,
            greedy_total: 0.0,
            expansions,
            peak_memory_bytes: 0.0,
            feasible: false,
        };
    }
    Solution {
        selection: combined,
        mode,
        exact,
        total,
        bound,
        greedy_total,
        expansions,
        peak_memory_bytes,
        feasible,
    }
}

fn is_sorted_subset(needle: &[usize], haystack: &[usize]) -> bool {
    let mut i = 0usize;
    let mut j = 0usize;
    while i < needle.len() && j < haystack.len() {
        match needle[i].cmp(&haystack[j]) {
            std::cmp::Ordering::Less => return false,
            std::cmp::Ordering::Equal => {
                i += 1;
                j += 1;
            }
            std::cmp::Ordering::Greater => j += 1,
        }
    }
    i == needle.len()
}

/// Monotone boolean-circuit core reduction preprocessor (MKT-1602).
///
/// Iteratively prunes provably-irrelevant e-nodes before extraction:
/// 1. Non-groundable e-nodes (any child class with no acyclic derivation).
/// 2. Unreachable classes/e-nodes not reachable from `island.roots`.
/// 3. Dominated e-nodes within each class (`other.cost <= node.cost + TIE_EPS`,
///    `other.children` subset of `node.children`, strictly cheaper or earlier).
///
/// Returns `(core_island, core_classes, core_nodes)` mapping reduced class and
/// node indices back to `island`.
pub fn reduce_core(island: &Island) -> (Island, Vec<usize>, Vec<usize>) {
    if island.nodes.is_empty() || island.roots.is_empty() {
        return (
            Island::new(0, Vec::new(), Vec::new()),
            Vec::new(),
            Vec::new(),
        );
    }

    let nodes_of = island.nodes_of();
    let mut alive = vec![true; island.nodes.len()];
    let mut reachable = vec![false; island.num_classes];

    loop {
        let mut changed = false;

        // Pass A: bottom-up acyclic groundability over surviving e-nodes.
        let mut groundable = vec![false; island.num_classes];
        let mut rem = vec![0usize; island.nodes.len()];
        let mut consumers: Vec<Vec<usize>> = vec![Vec::new(); island.num_classes];
        let mut q = std::collections::VecDeque::new();
        for (idx, node) in island.nodes.iter().enumerate() {
            if !alive[idx] {
                continue;
            }
            rem[idx] = node.children.len();
            if rem[idx] == 0 {
                if !groundable[node.class] {
                    groundable[node.class] = true;
                    q.push_back(node.class);
                }
            } else {
                for &child in &node.children {
                    consumers[child].push(idx);
                }
            }
        }
        while let Some(class) = q.pop_front() {
            for &parent_node in &consumers[class] {
                rem[parent_node] -= 1;
                if rem[parent_node] == 0 {
                    let owner = island.nodes[parent_node].class;
                    if !groundable[owner] {
                        groundable[owner] = true;
                        q.push_back(owner);
                    }
                }
            }
        }
        for (idx, node) in island.nodes.iter().enumerate() {
            if alive[idx]
                && (!groundable[node.class] || node.children.iter().any(|&ch| !groundable[ch]))
            {
                alive[idx] = false;
                changed = true;
            }
        }

        // Pass B: top-down reachability from requested roots.
        reachable.fill(false);
        for &root in &island.roots {
            if root < island.num_classes && !reachable[root] {
                reachable[root] = true;
                q.push_back(root);
            }
        }
        while let Some(class) = q.pop_front() {
            for &idx in &nodes_of[class] {
                if !alive[idx] {
                    continue;
                }
                for &child in &island.nodes[idx].children {
                    if !reachable[child] {
                        reachable[child] = true;
                        q.push_back(child);
                    }
                }
            }
        }
        for (idx, node) in island.nodes.iter().enumerate() {
            if alive[idx] && !reachable[node.class] {
                alive[idx] = false;
                changed = true;
            }
        }

        // Pass C: dominance pruning within each reachable class.
        for class in 0..island.num_classes {
            if !reachable[class] {
                continue;
            }
            for &idx in &nodes_of[class] {
                if !alive[idx] {
                    continue;
                }
                let node = &island.nodes[idx];
                let dominated = nodes_of[class].iter().any(|&other| {
                    if other == idx || !alive[other] {
                        return false;
                    }
                    let cand = &island.nodes[other];
                    cand.cost <= node.cost + TIE_EPS
                        && is_sorted_subset(&cand.children, &node.children)
                        && (cand.cost < node.cost - TIE_EPS || other < idx)
                });
                if dominated {
                    alive[idx] = false;
                    changed = true;
                }
            }
        }

        if !changed {
            break;
        }
    }

    let core_classes: Vec<usize> = (0..island.num_classes).filter(|&c| reachable[c]).collect();
    let mut class_remap = vec![None; island.num_classes];
    for (new_c, &orig_c) in core_classes.iter().enumerate() {
        class_remap[orig_c] = Some(new_c);
    }
    let core_nodes: Vec<usize> = (0..island.nodes.len()).filter(|&i| alive[i]).collect();
    let specs = core_nodes
        .iter()
        .filter_map(|&orig_idx| {
            let node = &island.nodes[orig_idx];
            let class = class_remap[node.class]?;
            Some(NodeSpec {
                class,
                cost: node.cost,
                children: node
                    .children
                    .iter()
                    .filter_map(|&c| class_remap[c])
                    .collect(),
                refs: node.refs.iter().filter_map(|&c| class_remap[c]).collect(),
            })
        })
        .collect();
    let core_roots = island
        .roots
        .iter()
        .filter_map(|&r| class_remap.get(r).and_then(|&x| x))
        .collect();
    let mut core = Island::new(core_classes.len(), specs, core_roots);
    if !island.class_bytes.is_empty() {
        let core_bytes = core_classes
            .iter()
            .map(|&c| island.class_bytes.get(c).copied().unwrap_or(0.0))
            .collect();
        core = core.with_class_bytes(core_bytes);
    }
    (core, core_classes, core_nodes)
}

fn solve_single(
    island: &Island,
    max_exact_nodes: usize,
    max_expansions: usize,
    max_peak_memory_bytes: Option<f64>,
) -> Solution {
    if island.nodes.is_empty() {
        return Solution {
            selection: vec![None; island.num_classes],
            mode: Mode::Tree,
            exact: true,
            total: 0.0,
            bound: 0.0,
            greedy_total: 0.0,
            expansions: 0,
            peak_memory_bytes: 0.0,
            feasible: true,
        };
    }
    if max_exact_nodes == 0 || island.nodes.len() <= max_exact_nodes {
        return solve_single_core(
            island,
            max_exact_nodes,
            max_expansions,
            max_peak_memory_bytes,
        );
    }
    let (core, core_classes, core_nodes) = reduce_core(island);
    if core_nodes.len() == island.nodes.len() && core_classes.len() == island.num_classes {
        return solve_single_core(
            island,
            max_exact_nodes,
            max_expansions,
            max_peak_memory_bytes,
        );
    }
    let mut solution = solve_single_core(
        &core,
        max_exact_nodes,
        max_expansions,
        max_peak_memory_bytes,
    );
    let mut remapped = vec![None; island.num_classes];
    for (core_c, &orig_c) in core_classes.iter().enumerate() {
        remapped[orig_c] = solution.selection[core_c].map(|core_n| core_nodes[core_n]);
    }
    solution.selection = remapped;
    solution
}

fn solve_single_core(
    island: &Island,
    max_exact_nodes: usize,
    max_expansions: usize,
    max_peak_memory_bytes: Option<f64>,
) -> Solution {
    if island.nodes.is_empty() {
        return Solution {
            selection: vec![None; island.num_classes],
            mode: Mode::Tree,
            exact: true,
            total: 0.0,
            bound: 0.0,
            greedy_total: 0.0,
            expansions: 0,
            peak_memory_bytes: 0.0,
            feasible: true,
        };
    }
    let nodes_of = island.nodes_of();
    let (tree_selection, _) = tree_extract(island);
    let (greedy_selection, greedy_total, greedy_feasible) =
        greedy(island, &nodes_of, &tree_selection, max_peak_memory_bytes);
    let tree_total = closure_cost(island, &tree_selection);
    let min_cost = island.min_node_cost(&nodes_of);

    let mut indegree = vec![0usize; island.num_classes];
    for node in &island.nodes {
        for &child in &node.refs {
            indegree[child] += 1;
        }
    }
    // A root referenced by another candidate e-node is a consumer of itself in
    // the tree objective: that edge adds its subtree cost and the root is then
    // charged again as a root. Count roots as consumers when deciding whether
    // the tree price is exact.
    let root_consumed = island
        .roots
        .iter()
        .any(|&root| indegree.get(root).copied().unwrap_or(0) > 0);
    let shared = indegree.iter().any(|&count| count > 1) || root_consumed;
    let tree_peak = if max_peak_memory_bytes.is_some() || !island.class_bytes.is_empty() {
        peak_live_memory(island, &tree_selection)
    } else {
        0.0
    };
    let tree_fits = match max_peak_memory_bytes {
        None => true,
        Some(budget) => tree_peak <= budget,
    };
    if !shared && tree_fits {
        return Solution {
            selection: project(island, &tree_selection),
            mode: Mode::Tree,
            exact: true,
            total: tree_total,
            bound: tree_total,
            greedy_total: tree_total,
            expansions: 0,
            peak_memory_bytes: tree_peak,
            feasible: true,
        };
    }
    if max_exact_nodes == 0
        || island.nodes.len() > max_exact_nodes.saturating_mul(BOUNDED_SEARCH_MULTIPLIER)
    {
        // Admissible bound for the fallback: every root must materialise one
        // e-node, so the sum of their cheapest e-node costs cannot exceed any
        // closed selection's total. The tree total is *not* a lower bound (the
        // greedy result can be cheaper than it), so it must not be reported as
        // `bound`.
        let root_bound: f64 = island
            .roots
            .iter()
            .map(|&root| min_cost.get(root).copied().unwrap_or(f64::INFINITY))
            .sum();
        if !greedy_feasible {
            return Solution {
                selection: vec![None; island.num_classes],
                mode: Mode::Greedy,
                exact: false,
                total: 0.0,
                bound: root_bound,
                greedy_total: 0.0,
                expansions: 0,
                peak_memory_bytes: 0.0,
                feasible: false,
            };
        }
        let sel = project(island, &greedy_selection);
        let peak = peak_live_memory(island, &sel);
        return Solution {
            selection: sel,
            mode: Mode::Greedy,
            exact: false,
            total: greedy_total,
            bound: root_bound,
            greedy_total,
            expansions: 0,
            peak_memory_bytes: peak,
            feasible: true,
        };
    }
    let (incumbent, incumbent_total) = if max_peak_memory_bytes.is_none() {
        if greedy_total < tree_total - TIE_EPS {
            (greedy_selection, greedy_total)
        } else {
            (tree_selection, tree_total)
        }
    } else {
        match (greedy_feasible, tree_fits) {
            (true, true) => {
                if greedy_total < tree_total - TIE_EPS {
                    (greedy_selection, greedy_total)
                } else {
                    (tree_selection, tree_total)
                }
            }
            (true, false) => (greedy_selection, greedy_total),
            (false, true) => (tree_selection, tree_total),
            (false, false) => (vec![None; island.num_classes], f64::INFINITY),
        }
    };
    let mut search = Search::new(
        island,
        &nodes_of,
        &incumbent,
        incumbent_total,
        max_expansions,
        max_peak_memory_bytes,
    );
    let mut initial_required: Vec<usize> = Vec::new();
    let mut init_mem_pruned = false;
    for &root in &island.roots {
        search.require_with_must(root, &mut initial_required);
    }
    if let Some(budget) = max_peak_memory_bytes {
        if initial_required
            .iter()
            .any(|&m| search.min_instant_live[m] > budget)
        {
            init_mem_pruned = true;
        }
    }
    if !init_mem_pruned {
        search.search();
    }
    if search.timed_out {
        if !search.best_total.is_finite() {
            return Solution {
                selection: vec![None; island.num_classes],
                mode: Mode::Greedy,
                exact: false,
                total: 0.0,
                bound: search.root_bound,
                greedy_total: 0.0,
                expansions: search.expansions,
                peak_memory_bytes: 0.0,
                feasible: false,
            };
        }
        let sel = project(island, &search.best_selection);
        let peak = peak_live_memory(island, &sel);
        return Solution {
            selection: sel,
            mode: Mode::Greedy,
            exact: false,
            total: search.best_total,
            bound: search.root_bound,
            greedy_total,
            expansions: search.expansions,
            peak_memory_bytes: peak,
            feasible: true,
        };
    }
    if !search.best_total.is_finite() {
        return Solution {
            selection: vec![None; island.num_classes],
            mode: Mode::Greedy,
            exact: false,
            total: 0.0,
            bound: search.root_bound,
            greedy_total: 0.0,
            expansions: search.expansions,
            peak_memory_bytes: 0.0,
            feasible: false,
        };
    }
    let selection = project(island, &search.best_selection);
    let peak = peak_live_memory(island, &selection);
    Solution {
        selection,
        mode: Mode::Exact,
        exact: true,
        total: search.best_total,
        bound: search.root_bound,
        greedy_total,
        expansions: search.expansions,
        peak_memory_bytes: peak,
        feasible: true,
    }
}

/// One Pareto-undominated DAG candidate returned by [`extract_pareto_k`].
#[derive(Clone, Debug, PartialEq)]
pub struct ParetoCandidate {
    /// `Some(node_index)` (into the input `island.nodes`) for each materialised
    /// e-class, `None` otherwise.
    pub selection: Vec<Option<usize>>,
    /// Exact 5-axis DAG cost vector evaluated on `island` via `dag_cost_vec`.
    pub cost_vec: crate::cost::CostVec,
    /// Whether the underlying scalarized solve proved optimality.
    pub exact: bool,
    /// Branch-and-bound expansions spent by the solve that produced this candidate.
    pub expansions: usize,
}

#[derive(Clone, Copy)]
enum ScalarMode {
    WeightedSum,
    Chebyshev,
}

#[inline]
fn cost_vec_axes(v: &crate::cost::CostVec) -> [f64; 5] {
    [
        v.flops,
        v.mem_bytes,
        v.op_launches,
        v.layout_copies,
        v.peak_live_bytes,
    ]
}

fn normalize_cost_vecs(costs: &[crate::cost::CostVec]) -> Vec<[f64; 5]> {
    let mut min_ax = [f64::INFINITY; 5];
    let mut max_ax = [f64::NEG_INFINITY; 5];
    for c in costs {
        for (a, &val) in cost_vec_axes(c).iter().enumerate() {
            if val.is_finite() {
                if val < min_ax[a] {
                    min_ax[a] = val;
                }
                if val > max_ax[a] {
                    max_ax[a] = val;
                }
            }
        }
    }
    let mut normed = Vec::with_capacity(costs.len());
    for c in costs {
        let mut row = [0.0_f64; 5];
        for (a, &val) in cost_vec_axes(c).iter().enumerate() {
            if !val.is_finite() {
                row[a] = 1e6;
            } else {
                let range = max_ax[a] - min_ax[a];
                row[a] = if range > 0.0 {
                    (val - min_ax[a]) / range
                } else {
                    0.0
                };
            }
        }
        normed.push(row);
    }
    normed
}

fn prune_dominated_enodes(
    island: &Island,
    node_costs: &[crate::cost::CostVec],
) -> (Island, Vec<usize>, Vec<crate::cost::CostVec>) {
    let nodes_of = island.nodes_of();
    let mut alive = vec![true; island.nodes.len()];
    for class_nodes in &nodes_of {
        for &j in class_nodes {
            for &i in class_nodes {
                if i != j
                    && island.nodes[i].children == island.nodes[j].children
                    && node_costs[i].dominates(&node_costs[j])
                {
                    alive[j] = false;
                    break;
                }
            }
        }
    }
    let kept_orig_indices: Vec<usize> = (0..island.nodes.len()).filter(|&i| alive[i]).collect();
    let mut pruned_nodes = Vec::with_capacity(kept_orig_indices.len());
    let mut pruned_costs = Vec::with_capacity(kept_orig_indices.len());
    for &orig_idx in &kept_orig_indices {
        pruned_nodes.push(island.nodes[orig_idx].clone());
        pruned_costs.push(node_costs[orig_idx]);
    }
    let mut pruned_island = Island::new(island.num_classes, pruned_nodes, island.roots.clone());
    if !island.class_bytes.is_empty() {
        pruned_island = pruned_island.with_class_bytes(island.class_bytes.clone());
    }
    (pruned_island, kept_orig_indices, pruned_costs)
}

fn pareto_scalar_schedule() -> Vec<(ScalarMode, [f64; 5], bool)> {
    const AUG: f64 = 1e-4;
    let mut schedule = Vec::new();
    // 1. Balanced baseline.
    schedule.push((ScalarMode::WeightedSum, [0.2; 5], false));
    // 2. Five augmented corner weights.
    for axis in 0..5 {
        let mut w = [AUG; 5];
        w[axis] = 1.0;
        schedule.push((ScalarMode::WeightedSum, w, false));
    }
    // 3. Balanced Chebyshev.
    schedule.push((ScalarMode::Chebyshev, [0.2; 5], false));
    // 4. Pairwise Chebyshev weights across all 10 axis pairs.
    for a in 0..5 {
        for b in (a + 1)..5 {
            let mut w = [AUG; 5];
            w[a] = 0.5;
            w[b] = 0.5;
            schedule.push((ScalarMode::Chebyshev, w, false));
        }
    }
    // 5. Skewed Chebyshev weights per axis.
    for axis in 0..5 {
        let mut w = [0.075; 5];
        w[axis] = 0.7;
        schedule.push((ScalarMode::Chebyshev, w, false));
    }
    schedule
}

#[inline]
fn hash_mix_u64(state: u64, value: u64) -> u64 {
    let mut z = state ^ value;
    z = z.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    z ^= z >> 30;
    z = z.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z ^= z >> 27;
    z = z.wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

#[inline]
fn hash_bytes(mut state: u64, bytes: &[u8]) -> u64 {
    state = hash_mix_u64(state, bytes.len() as u64);
    for &b in bytes {
        state = hash_mix_u64(state, b as u64);
    }
    state
}

fn hash_attr(state: u64, attr: &crate::egraph::Attr) -> u64 {
    match attr {
        crate::egraph::Attr::Str(s) => hash_bytes(hash_mix_u64(state, 1), s.as_bytes()),
        crate::egraph::Attr::Int(v) => hash_mix_u64(hash_mix_u64(state, 2), *v as u64),
        crate::egraph::Attr::Float(bits) => hash_mix_u64(hash_mix_u64(state, 3), *bits),
        crate::egraph::Attr::Tuple(items) => {
            let mut s = hash_mix_u64(hash_mix_u64(state, 4), items.len() as u64);
            for item in items {
                s = hash_attr(s, item);
            }
            s
        }
        crate::egraph::Attr::Other(o) => hash_bytes(hash_mix_u64(state, 5), o.as_bytes()),
        crate::egraph::Attr::Bool(b) => hash_mix_u64(hash_mix_u64(state, 6), u64::from(*b)),
    }
}

#[derive(Clone)]
struct CachedDagHash {
    hash: u64,
    assoc_op: Option<&'static str>,
    flat_children: Vec<u64>,
}

fn associative_op_tag(op: &str, attrs: &[crate::egraph::Attr]) -> Option<&'static str> {
    if !attrs.is_empty() {
        return None;
    }
    match op {
        "add" => Some("add"),
        "mul" => Some("mul"),
        _ => None,
    }
}

/// Compute a deterministic canonical structural hash of the selected DAG
/// rooted at `island.roots` (MKT-1809).
///
/// The hash covers the reachable DAG topology, ordered operand references
/// (`NodeSpec::refs`), and optional `(op, attrs)` metadata from `node_ops`.
/// It is invariant to e-node index ordering and flattens trivial
/// re-parenthesizations of associative elementwise ops (`add`, `mul` with
/// empty attributes).
pub fn canonical_dag_hash(
    island: &Island,
    selection: &[Option<usize>],
    node_ops: Option<&[(String, Vec<crate::egraph::Attr>)]>,
) -> u64 {
    const NONE_SENTINEL: u64 = 0x243f_6a88_85a3_08d3;
    const CYCLE_SENTINEL: u64 = 0x1319_8a2e_0370_7344;

    fn visit(
        c: usize,
        island: &Island,
        selection: &[Option<usize>],
        node_ops: Option<&[(String, Vec<crate::egraph::Attr>)]>,
        state: &mut [u8],
        memo: &mut [Option<CachedDagHash>],
    ) -> CachedDagHash {
        if c >= island.num_classes || c >= selection.len() {
            return CachedDagHash {
                hash: NONE_SENTINEL,
                assoc_op: None,
                flat_children: Vec::new(),
            };
        }
        if state[c] == 2 {
            if let Some(cached) = &memo[c] {
                return cached.clone();
            }
        }
        if state[c] == 1 {
            return CachedDagHash {
                hash: CYCLE_SENTINEL,
                assoc_op: None,
                flat_children: Vec::new(),
            };
        }
        let Some(node_idx) = selection[c] else {
            return CachedDagHash {
                hash: NONE_SENTINEL,
                assoc_op: None,
                flat_children: Vec::new(),
            };
        };
        if node_idx >= island.nodes.len() {
            return CachedDagHash {
                hash: NONE_SENTINEL,
                assoc_op: None,
                flat_children: Vec::new(),
            };
        }
        state[c] = 1;

        let (op_name, attrs, fallback_id): (&str, &[crate::egraph::Attr], Option<usize>) =
            match node_ops {
                Some(ops) if node_idx < ops.len() => (&ops[node_idx].0, &ops[node_idx].1, None),
                _ => ("", &[], Some(node_idx)),
            };
        let assoc_op = if fallback_id.is_none() {
            associative_op_tag(op_name, attrs)
        } else {
            None
        };

        let mut flat_children = Vec::new();
        for &child_class in &island.nodes[node_idx].refs {
            let child = visit(child_class, island, selection, node_ops, state, memo);
            if let (Some(p_op), Some(c_op)) = (assoc_op, child.assoc_op) {
                if p_op == c_op {
                    flat_children.extend_from_slice(&child.flat_children);
                    continue;
                }
            }
            flat_children.push(child.hash);
        }

        let mut h = 0xcbf2_9ce4_8422_2325_u64;
        if let Some(fid) = fallback_id {
            h = hash_mix_u64(h, fid as u64);
        } else {
            h = hash_bytes(h, op_name.as_bytes());
        }
        h = hash_mix_u64(h, attrs.len() as u64);
        for attr in attrs {
            h = hash_attr(h, attr);
        }
        h = hash_mix_u64(h, flat_children.len() as u64);
        for &ch in &flat_children {
            h = hash_mix_u64(h, ch);
        }

        let entry = CachedDagHash {
            hash: h,
            assoc_op,
            flat_children,
        };
        state[c] = 2;
        memo[c] = Some(entry.clone());
        entry
    }

    let mut state = vec![0u8; island.num_classes];
    let mut memo: Vec<Option<CachedDagHash>> = vec![None; island.num_classes];
    let mut root_hashes = Vec::with_capacity(island.roots.len());
    for &r in &island.roots {
        root_hashes.push(visit(r, island, selection, node_ops, &mut state, &mut memo).hash);
    }
    let mut acc = hash_mix_u64(0x517c_c1b7_2722_0a95, root_hashes.len() as u64);
    for rh in root_hashes {
        acc = hash_mix_u64(acc, rh);
    }
    acc
}

fn try_insert_pareto_candidate(
    frontier: &mut Vec<ParetoCandidate>,
    cand: ParetoCandidate,
    pin_baseline: bool,
) -> bool {
    if frontier
        .iter()
        .any(|c| c.cost_vec.dominates(&cand.cost_vec))
    {
        return false;
    }
    if pin_baseline && !frontier.is_empty() {
        let mut idx = 1;
        while idx < frontier.len() {
            if cand.cost_vec.dominates(&frontier[idx].cost_vec) {
                frontier.remove(idx);
            } else {
                idx += 1;
            }
        }
    } else {
        frontier.retain(|c| !cand.cost_vec.dominates(&c.cost_vec));
    }
    frontier.push(cand);
    true
}

/// Extract up to `max_k` structurally distinct, Pareto-undominated acyclic
/// DAGs under 5-axis [`crate::cost::CostVec`] using the default thread count
/// (MKT-1808, MKT-1809).
pub fn extract_pareto_k(
    island: &Island,
    node_costs: &[crate::cost::CostVec],
    max_k: usize,
    max_expansions: usize,
    baseline_selection: Option<&[Option<usize>]>,
    node_ops: Option<&[(String, Vec<crate::egraph::Attr>)]>,
) -> Vec<ParetoCandidate> {
    extract_pareto_k_with_threads(
        island,
        node_costs,
        max_k,
        max_expansions,
        baseline_selection,
        node_ops,
        crate::parallel::resolve_num_threads(None),
    )
}

#[allow(clippy::too_many_arguments)]
fn solve_scalar_pass(
    pruned_island: &Island,
    normed: &[[f64; 5]],
    is_choice_class: &[bool],
    kept_orig_indices: &[usize],
    mode: ScalarMode,
    weights: [f64; 5],
    penalties: Option<&[usize]>,
    pass_budget: usize,
) -> (Vec<Option<usize>>, Vec<Option<usize>>, bool, usize) {
    let mut weighted_island = pruned_island.clone();
    for (p, node) in weighted_island.nodes.iter_mut().enumerate() {
        let row = &normed[p];
        let sum_norm: f64 = row.iter().sum();
        let base = match mode {
            ScalarMode::WeightedSum => row
                .iter()
                .zip(weights.iter())
                .map(|(&r, &w)| r * w)
                .sum::<f64>(),
            ScalarMode::Chebyshev => {
                let max_term = row
                    .iter()
                    .zip(weights.iter())
                    .map(|(&r, &w)| r * w)
                    .fold(0.0_f64, f64::max);
                max_term + 1e-4 * sum_norm
            }
        };
        let penalty = match penalties {
            Some(counts) if is_choice_class[node.class] && counts[p] > 0 => {
                0.5 * (counts[p] as f64)
            }
            _ => 0.0,
        };
        node.cost = (base + penalty).max(0.0);
    }
    let sol = solve_island(&weighted_island, MAX_EXACT_NODES, pass_budget);
    let orig_selection: Vec<Option<usize>> = sol
        .selection
        .iter()
        .map(|opt| opt.map(|p| kept_orig_indices[p]))
        .collect();
    (sol.selection, orig_selection, sol.exact, sol.expansions)
}

/// Parallel portfolio variant of [`extract_pareto_k`] using up to `num_threads`
/// scoped threads.
///
/// Each scalarization direction receives an independent deterministic
/// `max_expansions` budget so later Chebyshev / non-convex directions are never
/// starved by earlier passes, and results are folded in exact canonical
/// schedule order so `1T` and `NT` produce bit-for-bit identical frontiers.
pub fn extract_pareto_k_with_threads(
    island: &Island,
    node_costs: &[crate::cost::CostVec],
    max_k: usize,
    max_expansions: usize,
    baseline_selection: Option<&[Option<usize>]>,
    node_ops: Option<&[(String, Vec<crate::egraph::Attr>)]>,
    num_threads: usize,
) -> Vec<ParetoCandidate> {
    assert_eq!(
        node_costs.len(),
        island.nodes.len(),
        "node_costs length must match island.nodes length"
    );
    if let Some(base) = baseline_selection {
        assert_eq!(
            base.len(),
            island.num_classes,
            "baseline_selection length must match island.num_classes"
        );
    }
    if max_k == 0 {
        return Vec::new();
    }
    if island.num_classes == 0 || island.nodes.is_empty() || island.roots.is_empty() {
        let sel = baseline_selection
            .map(|b| b.to_vec())
            .unwrap_or_else(|| vec![None; island.num_classes]);
        return vec![ParetoCandidate {
            selection: sel,
            cost_vec: crate::cost::CostVec::zero(),
            exact: true,
            expansions: 0,
        }];
    }

    let pin_baseline = baseline_selection.is_some();
    let mut frontier: Vec<ParetoCandidate> = Vec::new();
    let mut seen_selections: Vec<Vec<Option<usize>>> = Vec::new();
    let mut seen_hashes: std::collections::HashSet<u64> = std::collections::HashSet::new();

    if let Some(base) = baseline_selection {
        let base_vec = base.to_vec();
        let base_hash = canonical_dag_hash(island, &base_vec, node_ops);
        let base_cost = crate::cost::dag_cost_vec(island, &base_vec, node_costs);
        seen_selections.push(base_vec.clone());
        seen_hashes.insert(base_hash);
        frontier.push(ParetoCandidate {
            selection: base_vec,
            cost_vec: base_cost,
            exact: true,
            expansions: 0,
        });
        if frontier.len() >= max_k {
            return frontier;
        }
    }

    let (pruned_island, kept_orig_indices, pruned_costs) =
        prune_dominated_enodes(island, node_costs);

    let pruned_nodes_of = pruned_island.nodes_of();
    let is_choice_class: Vec<bool> = pruned_nodes_of.iter().map(|ns| ns.len() >= 2).collect();
    let normed = normalize_cost_vecs(&pruned_costs);

    let mut non_baseline_penalties = vec![0usize; pruned_island.nodes.len()];
    let mut baseline_pruned_selection: Option<Vec<Option<usize>>> = None;

    let schedule = pareto_scalar_schedule();
    // Gate thread spawning so tiny tree islands avoid OS thread-spawn overhead
    // while hard shared-DAG branch-and-bound islands exploit multi-core search.
    let has_sharing = {
        let mut ref_count = vec![0usize; pruned_island.num_classes];
        for node in &pruned_island.nodes {
            for &ch in &node.children {
                if let Some(slot) = ref_count.get_mut(ch) {
                    *slot += 1;
                }
            }
        }
        ref_count.iter().any(|&c| c > 1)
    };
    let pareto_threads = if num_threads > 1
        && ((has_sharing && pruned_island.nodes.len() >= 64) || pruned_island.nodes.len() >= 128)
    {
        num_threads.min(schedule.len()).min(8)
    } else {
        1
    };
    let phase_a_results = if max_expansions == 0 {
        vec![solve_scalar_pass(
            &pruned_island,
            &normed,
            &is_choice_class,
            &kept_orig_indices,
            schedule[0].0,
            schedule[0].1,
            None,
            0,
        )]
    } else {
        crate::parallel::par_map_indexed(&schedule, pareto_threads, |_idx, &(mode, weights, _)| {
            solve_scalar_pass(
                &pruned_island,
                &normed,
                &is_choice_class,
                &kept_orig_indices,
                mode,
                weights,
                None,
                max_expansions,
            )
        })
    };

    for (pruned_sel, orig_sel, exact, expansions) in phase_a_results {
        if frontier.len() >= max_k {
            break;
        }
        if baseline_pruned_selection.is_none() {
            baseline_pruned_selection = Some(pruned_sel.clone());
        } else {
            for (c, opt) in pruned_sel.iter().enumerate() {
                if let Some(p) = *opt {
                    if is_choice_class[c] {
                        let is_base =
                            baseline_pruned_selection.as_ref().and_then(|b| b[c]) == Some(p);
                        if !is_base {
                            non_baseline_penalties[p] += 1;
                        }
                    }
                }
            }
        }
        if seen_selections.iter().any(|s| s == &orig_sel) {
            continue;
        }
        seen_selections.push(orig_sel.clone());
        let dag_hash = canonical_dag_hash(island, &orig_sel, node_ops);
        if !seen_hashes.insert(dag_hash) {
            continue;
        }
        let cost_vec = crate::cost::dag_cost_vec(island, &orig_sel, node_costs);
        try_insert_pareto_candidate(
            &mut frontier,
            ParetoCandidate {
                selection: orig_sel,
                cost_vec,
                exact,
                expansions,
            },
            pin_baseline,
        );
    }

    // Exclusion-penalized diversification passes on choice-class nodes,
    // executed in deterministic parallel batches over the 6 directions.
    let div_weights: [(ScalarMode, [f64; 5]); 6] = [
        (ScalarMode::Chebyshev, [0.2; 5]),
        (ScalarMode::Chebyshev, [1.0, 1e-4, 1e-4, 1e-4, 1e-4]),
        (ScalarMode::Chebyshev, [1e-4, 1.0, 1e-4, 1e-4, 1e-4]),
        (ScalarMode::Chebyshev, [1e-4, 1e-4, 1.0, 1e-4, 1e-4]),
        (ScalarMode::Chebyshev, [1e-4, 1e-4, 1e-4, 1.0, 1e-4]),
        (ScalarMode::Chebyshev, [1e-4, 1e-4, 1e-4, 1e-4, 1.0]),
    ];
    let max_div_batches = if max_expansions == 0 {
        0
    } else {
        max_k.saturating_mul(2).clamp(3, 6)
    };
    for _batch in 0..max_div_batches {
        if frontier.len() >= max_k {
            break;
        }
        let mut active_penalties = non_baseline_penalties.clone();
        if active_penalties.iter().all(|&c| c == 0) {
            if let Some(ref base_sel) = baseline_pruned_selection {
                for (c, opt) in base_sel.iter().enumerate() {
                    if let Some(p) = *opt {
                        if is_choice_class[c] {
                            active_penalties[p] = 1;
                        }
                    }
                }
            }
        }
        let div_threads = pareto_threads.min(div_weights.len());
        let batch_results = crate::parallel::par_map_indexed(
            &div_weights,
            div_threads,
            |_idx, &(mode, weights)| {
                solve_scalar_pass(
                    &pruned_island,
                    &normed,
                    &is_choice_class,
                    &kept_orig_indices,
                    mode,
                    weights,
                    Some(&active_penalties),
                    max_expansions,
                )
            },
        );
        for (pruned_sel, orig_sel, exact, expansions) in batch_results {
            if frontier.len() >= max_k {
                break;
            }
            for (c, opt) in pruned_sel.iter().enumerate() {
                if let Some(p) = *opt {
                    if is_choice_class[c] {
                        non_baseline_penalties[p] += 1;
                    }
                }
            }
            if seen_selections.iter().any(|s| s == &orig_sel) {
                continue;
            }
            seen_selections.push(orig_sel.clone());
            let dag_hash = canonical_dag_hash(island, &orig_sel, node_ops);
            if !seen_hashes.insert(dag_hash) {
                continue;
            }
            let cost_vec = crate::cost::dag_cost_vec(island, &orig_sel, node_costs);
            try_insert_pareto_candidate(
                &mut frontier,
                ParetoCandidate {
                    selection: orig_sel,
                    cost_vec,
                    exact,
                    expansions,
                },
                pin_baseline,
            );
        }
    }

    debug_assert!(frontier.len() <= max_k);
    frontier
}

/// Convenience alias for [`extract_pareto_k`] with an explicit baseline
/// selection pinned unconditionally at `candidates[0]` (MKT-1809).
pub fn extract_pareto_k_with_baseline(
    island: &Island,
    node_costs: &[crate::cost::CostVec],
    max_k: usize,
    max_expansions: usize,
    baseline_selection: Option<&[Option<usize>]>,
    node_ops: Option<&[(String, Vec<crate::egraph::Attr>)]>,
) -> Vec<ParetoCandidate> {
    extract_pareto_k(
        island,
        node_costs,
        max_k,
        max_expansions,
        baseline_selection,
        node_ops,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn node(class: usize, cost: f64, children: Vec<usize>) -> NodeSpec {
        NodeSpec {
            class,
            cost,
            refs: children.clone(),
            children,
        }
    }

    #[test]
    fn root_consumer_routes_to_the_exact_solver() {
        // A = {inner(S) 1, leaf_a 2}, S = {leaf_s 2}, roots [A, S].
        let island = Island::new(
            2,
            vec![
                node(0, 1.0, vec![1]),
                node(0, 2.0, vec![]),
                node(1, 2.0, vec![]),
            ],
            vec![0, 1],
        );
        let solution = solve_island(&island, MAX_EXACT_NODES, MAX_EXACT_EXPANSIONS);
        assert_eq!(solution.mode, Mode::Exact);
        assert!(solution.exact);
        assert_eq!(solution.total, 3.0);
        assert_eq!(solution.selection[0], Some(0));
        assert_eq!(solution.selection[1], Some(2));
    }

    #[test]
    fn choose_class_ties_toward_the_smallest_class() {
        let island = Island::new(
            2,
            vec![node(0, 1.0, vec![]), node(1, 1.0, vec![])],
            vec![0, 1],
        );
        let nodes_of = island.nodes_of();
        let mut search = Search::new(&island, &nodes_of, &[None; 2], 0.0, 1000, None);
        assert!(search.require(0));
        assert!(search.require(1));
        let eff_cost = search.min_cost.clone();
        assert_eq!(search.choose_class(&eff_cost), Some(0));
    }

    #[test]
    fn rootless_components_are_skipped() {
        let island = Island::new(
            8,
            vec![
                node(0, 1.0, vec![]),
                node(1, 2.0, vec![0]),
                node(2, 0.0, vec![]),
                node(3, 0.0, vec![]),
                node(4, 9.0, vec![2, 3]),
                node(5, 1.0, vec![4]),
                node(5, 6.0, vec![2, 3]),
                node(6, 1.0, vec![4]),
                node(6, 6.0, vec![2, 3]),
                node(7, 1.0, vec![5, 6]),
            ],
            vec![1],
        );
        let solution = solve_island(&island, 0, MAX_EXACT_EXPANSIONS);
        assert_eq!(solution.mode, Mode::Tree);
        assert!(solution.exact);
        assert_eq!(solution.total, 3.0);
        assert_eq!(solution.bound, 3.0);
        assert_eq!(solution.greedy_total, 3.0);
        for slot in &solution.selection[2..8] {
            assert_eq!(*slot, None);
        }
    }

    #[test]
    fn greedy_fallback_reports_an_admissible_bound() {
        let island = Island::new(
            2,
            vec![
                node(0, 1.0, vec![1]),
                node(0, 2.0, vec![]),
                node(1, 2.0, vec![]),
            ],
            vec![0, 1],
        );
        let solution = solve_island(&island, 0, MAX_EXACT_EXPANSIONS);
        assert_eq!(solution.mode, Mode::Greedy);
        assert!(!solution.exact);
        assert!(solution.bound <= solution.total);
        assert_eq!(solution.total, solution.greedy_total);
    }

    #[test]
    fn root_without_a_candidate_is_not_materialised() {
        let island = Island::new(2, vec![node(0, 1.0, vec![])], vec![1]);
        let solution = solve_island(&island, MAX_EXACT_NODES, MAX_EXACT_EXPANSIONS);
        assert_eq!(solution.mode, Mode::Tree);
        assert!(solution.exact);
        assert_eq!(solution.total, 0.0);
        assert_eq!(solution.selection, vec![None, None]);
    }

    #[test]
    fn pareto_k_prunes_dominated_enodes_and_extracts_tradeoffs() {
        use crate::cost::CostVec;
        // Class 0 has 3 leaves: n0 (low mem), n1 (low flops), n2 (strictly dominated by n0).
        let island = Island::new(
            1,
            vec![
                node(0, 0.0, vec![]),
                node(0, 0.0, vec![]),
                node(0, 0.0, vec![]),
            ],
            vec![0],
        );
        let costs = vec![
            CostVec::new(100.0, 10.0, 1.0, 0.0, 0.0),
            CostVec::new(10.0, 100.0, 1.0, 0.0, 0.0),
            CostVec::new(120.0, 20.0, 2.0, 0.0, 0.0),
        ];
        let frontier = extract_pareto_k(&island, &costs, 4, MAX_EXACT_EXPANSIONS, None, None);
        assert_eq!(frontier.len(), 2);
        let selected_nodes: Vec<usize> = frontier
            .iter()
            .map(|c| c.selection[0].expect("root must be materialised"))
            .collect();
        assert!(selected_nodes.contains(&0));
        assert!(selected_nodes.contains(&1));
        assert!(!selected_nodes.contains(&2));
        for (i, a) in frontier.iter().enumerate() {
            for (j, b) in frontier.iter().enumerate() {
                if i != j {
                    assert!(!a.cost_vec.dominates(&b.cost_vec));
                }
            }
        }
    }

    #[test]
    fn pareto_k_chebyshev_discovers_non_convex_frontier() {
        use crate::cost::CostVec;
        // (60, 60) is in the non-convex interior of {(0, 100), (100, 0)} and
        // cannot be optimal for any linear weighted sum, but Chebyshev finds it.
        let island = Island::new(
            1,
            vec![
                node(0, 0.0, vec![]),
                node(0, 0.0, vec![]),
                node(0, 0.0, vec![]),
            ],
            vec![0],
        );
        let costs = vec![
            CostVec::new(0.0, 100.0, 1.0, 0.0, 0.0),
            CostVec::new(60.0, 60.0, 1.0, 0.0, 0.0),
            CostVec::new(100.0, 0.0, 1.0, 0.0, 0.0),
        ];
        let frontier = extract_pareto_k(&island, &costs, 3, MAX_EXACT_EXPANSIONS, None, None);
        assert_eq!(frontier.len(), 3);
        let selected: Vec<usize> = frontier.iter().map(|c| c.selection[0].unwrap()).collect();
        assert!(selected.contains(&0));
        assert!(selected.contains(&1));
        assert!(selected.contains(&2));
    }

    #[test]
    fn pareto_k_shared_dag_and_peak_memory_tradeoff() {
        use crate::cost::{dag_cost_vec, CostVec};
        // Diamond-like island:
        // class 0 (leaf), class 1 (leaf), class 2 (root) has two choices:
        //   node 2: children [0] -> low flops, high peak_live_bytes (class 0 is huge)
        //   node 3: children [1] -> high flops, low peak_live_bytes (class 1 is small)
        let island = Island::new(
            3,
            vec![
                node(0, 0.0, vec![]),
                node(1, 0.0, vec![]),
                node(2, 0.0, vec![0]),
                node(2, 0.0, vec![1]),
            ],
            vec![2],
        )
        .with_class_bytes(vec![1024.0, 64.0, 128.0]);
        let costs = vec![
            CostVec::new(10.0, 10.0, 1.0, 0.0, 1024.0),
            CostVec::new(200.0, 200.0, 2.0, 1.0, 64.0),
            CostVec::new(10.0, 10.0, 1.0, 0.0, 1152.0),
            CostVec::new(50.0, 50.0, 1.0, 0.0, 192.0),
        ];
        let frontier = extract_pareto_k(&island, &costs, 4, MAX_EXACT_EXPANSIONS, None, None);
        assert_eq!(frontier.len(), 2);
        for cand in &frontier {
            assert!(is_acyclic(&island, &cand.selection));
            assert_eq!(
                cand.cost_vec,
                dag_cost_vec(&island, &cand.selection, &costs)
            );
        }
        let peak_values: Vec<f64> = frontier
            .iter()
            .map(|c| c.cost_vec.peak_live_bytes)
            .collect();
        assert!(peak_values.contains(&1152.0));
        assert!(peak_values.contains(&192.0));
    }

    #[test]
    fn pareto_k_determinism_budget_and_boundary_cases() {
        use crate::cost::CostVec;
        let empty = Island::new(0, vec![], vec![]);
        assert!(extract_pareto_k(&empty, &[], 0, MAX_EXACT_EXPANSIONS, None, None).is_empty());
        let empty_one = extract_pareto_k(&empty, &[], 3, MAX_EXACT_EXPANSIONS, None, None);
        assert_eq!(empty_one.len(), 1);
        assert_eq!(empty_one[0].cost_vec, CostVec::zero());

        let island = Island::new(
            2,
            vec![
                node(0, 0.0, vec![]),
                node(1, 0.0, vec![0]),
                node(1, 0.0, vec![0]),
                node(1, 0.0, vec![0]),
            ],
            vec![1],
        );
        let costs = vec![
            CostVec::new(1.0, 1.0, 1.0, 0.0, 0.0),
            CostVec::new(10.0, 100.0, 1.0, 0.0, 0.0),
            CostVec::new(50.0, 50.0, 1.0, 0.0, 0.0),
            CostVec::new(100.0, 10.0, 1.0, 0.0, 0.0),
        ];
        // Zero expansion budget still returns 1 valid acyclic candidate.
        let zero_budget = extract_pareto_k(&island, &costs, 3, 0, None, None);
        assert_eq!(zero_budget.len(), 1);
        assert!(is_acyclic(&island, &zero_budget[0].selection));

        // max_k = 1 bounds frontier to 1.
        let one = extract_pareto_k(&island, &costs, 1, MAX_EXACT_EXPANSIONS, None, None);
        assert_eq!(one.len(), 1);

        // Deterministic across repeated calls.
        let run1 = extract_pareto_k(&island, &costs, 3, MAX_EXACT_EXPANSIONS, None, None);
        let run2 = extract_pareto_k(&island, &costs, 3, MAX_EXACT_EXPANSIONS, None, None);
        assert_eq!(run1, run2);
        assert_eq!(run1.len(), 3);
    }

    #[test]
    fn pareto_k_diversification_and_non_finite_costs() {
        use crate::cost::CostVec;
        // Class 2 has two choices with DIFFERENT children ([0] vs [1]), so neither
        // is pruned at the e-node level, even though node 2 strictly dominates node 3.
        // Unpenalized passes only pick node 2; the diversification loop penalizes
        // baseline choice node 2, discovers node 3, and prunes it via
        // try_insert_pareto_candidate. Node 1 also exercises non-finite axis handling.
        let island = Island::new(
            3,
            vec![
                node(0, 0.0, vec![]),
                node(1, 0.0, vec![]),
                node(2, 0.0, vec![0]),
                node(2, 0.0, vec![1]),
            ],
            vec![2],
        );
        let costs = vec![
            CostVec::new(1.0, 1.0, 1.0, 0.0, 0.0),
            CostVec::new(f64::INFINITY, 50.0, 2.0, 1.0, 0.0),
            CostVec::new(5.0, 5.0, 1.0, 0.0, 0.0),
            CostVec::new(100.0, 100.0, 2.0, 1.0, 0.0),
        ];
        let frontier = extract_pareto_k(&island, &costs, 4, MAX_EXACT_EXPANSIONS, None, None);
        assert_eq!(frontier.len(), 1);
        assert_eq!(frontier[0].selection[2], Some(2));
    }

    #[test]
    fn canonical_dag_hash_invariance_associativity_and_boundaries() {
        use crate::egraph::Attr;

        // Build an island with:
        // c0: const(1), c1: const(2), c2: const(3)
        // c3: add(c0, c1), c4: add(c1, c2)
        // c5 (root):
        //   n5: add(c3, c2)         -> (1 + 2) + 3
        //   n6: add(c0, c4)         -> 1 + (2 + 3)
        //   n7: sub(c3, c2)         -> (1 + 2) - 3
        //   n8: sub(c2, c3)         -> 3 - (1 + 2)
        let island = Island::new(
            6,
            vec![
                node(0, 0.0, vec![]),
                node(1, 0.0, vec![]),
                node(2, 0.0, vec![]),
                node(3, 0.0, vec![0, 1]),
                node(4, 0.0, vec![1, 2]),
                node(5, 0.0, vec![3, 2]),
                node(5, 0.0, vec![0, 4]),
                node(5, 0.0, vec![3, 2]),
                node(5, 0.0, vec![2, 3]),
            ],
            vec![5],
        );
        let ops = vec![
            ("const".to_string(), vec![Attr::Int(1)]),
            (
                "const".to_string(),
                vec![Attr::float(0.0), Attr::Str("x".to_string())],
            ),
            (
                "const".to_string(),
                vec![
                    Attr::Tuple(vec![Attr::Int(3)]),
                    Attr::Other("sym".to_string()),
                ],
            ),
            ("add".to_string(), vec![]),
            ("add".to_string(), vec![]),
            ("add".to_string(), vec![]),
            ("add".to_string(), vec![]),
            ("sub".to_string(), vec![]),
            ("sub".to_string(), vec![]),
        ];

        let left_assoc = vec![Some(0), Some(1), Some(2), Some(3), None, Some(5)];
        let right_assoc = vec![Some(0), Some(1), Some(2), None, Some(4), Some(6)];
        assert_eq!(
            canonical_dag_hash(&island, &left_assoc, Some(&ops)),
            canonical_dag_hash(&island, &right_assoc, Some(&ops))
        );

        // Non-associative op order matters.
        let sub_lr = vec![Some(0), Some(1), Some(2), Some(3), None, Some(7)];
        let sub_rl = vec![Some(0), Some(1), Some(2), Some(3), None, Some(8)];
        assert_ne!(
            canonical_dag_hash(&island, &sub_lr, Some(&ops)),
            canonical_dag_hash(&island, &sub_rl, Some(&ops))
        );

        // +0.0 vs -0.0 in Attr::float must produce distinct hashes.
        let zero_island = Island::new(1, vec![node(0, 0.0, vec![]), node(0, 0.0, vec![])], vec![0]);
        let zero_ops = vec![
            ("const".to_string(), vec![Attr::float(0.0)]),
            ("const".to_string(), vec![Attr::float(-0.0)]),
        ];
        assert_ne!(
            canonical_dag_hash(&zero_island, &[Some(0)], Some(&zero_ops)),
            canonical_dag_hash(&zero_island, &[Some(1)], Some(&zero_ops))
        );

        // Cycle, None, and out-of-bounds selection entries are handled safely.
        let cyc_island = Island::new(1, vec![node(0, 0.0, vec![0])], vec![0]);
        let _ = canonical_dag_hash(&cyc_island, &[Some(0)], None);
        let _ = canonical_dag_hash(&cyc_island, &[None], None);
        let _ = canonical_dag_hash(&cyc_island, &[Some(99)], None);
        let _ = canonical_dag_hash(&cyc_island, &[], None);

        // Diamond DAG hits memoized state[c] == 2, and mixed add(mul(...), ...)
        // hits the non-matching associative op branch.
        let diamond = Island::new(
            3,
            vec![
                node(0, 0.0, vec![]),
                node(1, 0.0, vec![0, 0]),
                node(2, 0.0, vec![1, 0]),
            ],
            vec![2],
        );
        let diamond_ops = vec![
            ("const".to_string(), vec![Attr::Int(7)]),
            ("mul".to_string(), vec![]),
            ("add".to_string(), vec![]),
        ];
        let h_diamond =
            canonical_dag_hash(&diamond, &[Some(0), Some(1), Some(2)], Some(&diamond_ops));
        assert_ne!(h_diamond, 0);
    }

    #[test]
    fn try_insert_pareto_candidate_and_diversification_dedup() {
        use crate::cost::CostVec;

        // Direct test of try_insert_pareto_candidate with pin_baseline=true:
        // frontier[0] (baseline) is preserved even when cand dominates both frontier[0] and frontier[1],
        // while dominated frontier[1] is removed.
        let mut frontier = vec![
            ParetoCandidate {
                selection: vec![Some(0)],
                cost_vec: CostVec::new(100.0, 100.0, 5.0, 1.0, 0.0),
                exact: true,
                expansions: 0,
            },
            ParetoCandidate {
                selection: vec![Some(1)],
                cost_vec: CostVec::new(50.0, 50.0, 3.0, 1.0, 0.0),
                exact: true,
                expansions: 1,
            },
        ];
        let better = ParetoCandidate {
            selection: vec![Some(2)],
            cost_vec: CostVec::new(10.0, 10.0, 1.0, 0.0, 0.0),
            exact: true,
            expansions: 1,
        };
        assert!(try_insert_pareto_candidate(&mut frontier, better, true));
        assert_eq!(frontier.len(), 2);
        assert_eq!(frontier[0].selection, vec![Some(0)]);
        assert_eq!(frontier[1].selection, vec![Some(2)]);

        // Equal-cost alternatives force the diversification loop to run:
        // n0="op_a" (baseline), n1="op_a" (isomorphic dup deduplicated in div loop),
        // n2="op_b" (distinct alternative inserted in div loop).
        let island = Island::new(
            1,
            vec![
                node(0, 0.0, vec![]),
                node(0, 0.0, vec![]),
                node(0, 0.0, vec![]),
            ],
            vec![0],
        );
        let ops = vec![
            ("op_a".to_string(), vec![]),
            ("op_a".to_string(), vec![]),
            ("op_b".to_string(), vec![]),
        ];
        let costs = vec![
            CostVec::new(10.0, 10.0, 1.0, 0.0, 0.0),
            CostVec::new(10.0, 10.0, 1.0, 0.0, 0.0),
            CostVec::new(10.0, 10.0, 1.0, 0.0, 0.0),
        ];
        let div_frontier = extract_pareto_k_with_baseline(
            &island,
            &costs,
            3,
            MAX_EXACT_EXPANSIONS,
            Some(&[Some(0)]),
            Some(&ops),
        );
        assert_eq!(div_frontier.len(), 2);
        assert_eq!(div_frontier[0].selection, vec![Some(0)]);
        assert_eq!(div_frontier[1].selection, vec![Some(2)]);
    }

    #[test]
    fn pareto_k_pins_strictly_dominated_baseline_and_deduplicates_isomorphic() {
        use crate::cost::CostVec;
        use crate::egraph::Attr;

        // Class 0 (root) has 4 nodes:
        // n0: baseline op "base" -> strictly dominated on all 5 axes!
        // n1: duplicate "base" at a different index -> must be deduplicated!
        // n2: "alt_a" (low flops, high mem)
        // n3: "alt_b" (high flops, low mem)
        let island = Island::new(
            1,
            vec![
                node(0, 0.0, vec![]),
                node(0, 0.0, vec![]),
                node(0, 0.0, vec![]),
                node(0, 0.0, vec![]),
            ],
            vec![0],
        );
        let ops = vec![
            ("base".to_string(), vec![Attr::Str("v1".to_string())]),
            ("base".to_string(), vec![Attr::Str("v1".to_string())]),
            ("alt_a".to_string(), vec![]),
            ("alt_b".to_string(), vec![]),
        ];
        let costs = vec![
            CostVec::new(1000.0, 1000.0, 10.0, 5.0, 0.0),
            CostVec::new(50.0, 50.0, 2.0, 1.0, 0.0),
            CostVec::new(10.0, 100.0, 1.0, 0.0, 0.0),
            CostVec::new(100.0, 10.0, 1.0, 0.0, 0.0),
        ];
        let baseline = vec![Some(0)];
        let frontier = extract_pareto_k_with_baseline(
            &island,
            &costs,
            4,
            MAX_EXACT_EXPANSIONS,
            Some(&baseline),
            Some(&ops),
        );
        // candidates[0] MUST be the baseline even though n2 and n3 strictly dominate it!
        assert_eq!(frontier[0].selection, baseline);
        assert_eq!(frontier[0].cost_vec, costs[0]);
        assert!(frontier[0].exact);
        assert_eq!(frontier[0].expansions, 0);
        // n1 has the same canonical hash as n0 ("base", "v1"), so it must be excluded.
        // Only n2 and n3 are genuinely distinct alternatives.
        assert_eq!(frontier.len(), 3);
        let alt_selected: Vec<usize> = frontier[1..]
            .iter()
            .map(|c| c.selection[0].unwrap())
            .collect();
        assert!(!alt_selected.contains(&1));
        assert!(alt_selected.contains(&2));
        assert!(alt_selected.contains(&3));

        // max_k = 1 returns only the pinned baseline.
        let k1 = extract_pareto_k_with_baseline(
            &island,
            &costs,
            1,
            MAX_EXACT_EXPANSIONS,
            Some(&baseline),
            Some(&ops),
        );
        assert_eq!(k1.len(), 1);
        assert_eq!(k1[0].selection, baseline);
    }

    #[test]
    fn mode_names_and_empty_solve_single_core() {
        assert_eq!(Mode::Tree.name(), "tree");
        assert_eq!(Mode::Exact.name(), "exact");
        assert_eq!(Mode::Greedy.name(), "greedy");

        let empty = Island {
            num_classes: 1,
            nodes: vec![],
            roots: vec![],
            class_bytes: vec![0.0],
        };
        let sol = solve_single_core(&empty, 16, 100, None);
        assert_eq!(sol.mode, Mode::Tree);
        assert!(sol.exact);
        assert!(sol.feasible);
        assert_eq!(sol.total, 0.0);
        assert_eq!(sol.selection, vec![None]);
    }
}
