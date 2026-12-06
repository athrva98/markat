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
//! Branch-and-bound explores materialised classes in decreasing cheapest-node
//! cost and prunes with
//!
//! ```text
//! lower = accumulated node costs + sum over required-but-undecided classes
//!                                   of that class's cheapest e-node cost
//! ```
//!
//! Any completion materialises every required class and pays at least its
//! cheapest e-node, so `lower` is admissible. Two refinements tighten the
//! search: dominated e-nodes are removed up front (an e-node is dominated when
//! another e-node of the same class costs no more and needs a subset of its
//! children, so it can be substituted without raising the cost or adding a
//! cycle), and e-node alternatives are tried cheapest-estimate first so the
//! incumbent improves early. When the search completes, the incumbent is
//! optimal (proved by exhaustiveness plus the admissible bound); the returned
//! `bound` is the root lower bound so a caller can report the residual gap.
//!
//! # Fallback
//!
//! The search is exponential. An island above [`MAX_EXACT_NODES`] candidate
//! e-nodes, or one whose search exceeds the caller's time budget or expansion
//! cap, is answered by [`greedy`]: a deterministic single-payment heuristic
//! that seeds with the tree selection, then re-prices choices with shared
//! classes amortised (all shared classes, then only the shared classes the
//! previous round materialised), keeps the best acyclic selection seen, and
//! refuses any selection that would close a cycle. The fallback is bounded by
//! the tree artifact's cost because the tree selection is acyclic and is always
//! a candidate.
//!
//! The algorithms here are mirrored one-for-one by the pure-Python reference in
//! `markat.egraph.extract`; both consume the same island (candidate e-nodes,
//! costs, children, roots), so their selections are directly comparable.

use std::time::Instant;

/// Absolute tolerance for "strictly better". Matches the reference extractor's
/// improvement comparison; costs are work units of order 1e-5.
pub const TIE_EPS: f64 = 1e-12;

/// Islands above this many candidate e-nodes always use the greedy fallback.
pub const MAX_EXACT_NODES: usize = 500;

/// Default time budget for one exact search.
///
/// The native solver measures the budget with a monotonic clock
/// ([`Instant`]): reading thread CPU time portably without `unsafe` or a
/// platform crate is not possible, and both are excluded here. The budget is a
/// safety valve on *work*; the clock-independent [`MAX_EXACT_EXPANSIONS`] cap is
/// the primary switch, and the acceptance gate measures the extraction's process
/// CPU time from Python (MKT-201 benchmark style).
pub const EXACT_BUDGET_SECONDS: f64 = 0.020;

/// Deterministic expansion cap for the exact search (clock-independent switch).
pub const MAX_EXACT_EXPANSIONS: usize = 250_000;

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
}

/// Which algorithm produced a [`Solution`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// Tree relaxation; exact because no e-class is shared.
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
    /// Single-payment cost of the roots' closure.
    pub total: f64,
    /// Root lower bound of the exact search (tree/greedy cost when not run).
    pub bound: f64,
    /// Cost of the deterministic greedy fallback, for gap reporting.
    pub greedy_total: f64,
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
        }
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
    // Roots that have no candidate e-node are still "materialised" in the sense
    // that they are part of the requested surface; they contribute no cost, so
    // marking them keeps the closure symmetric with the Python reference.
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
            stack.last_mut().expect("stack is non-empty").1 = cursor + 1;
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
) -> (Vec<Option<usize>>, f64) {
    let min_cost = island.min_node_cost(nodes_of);
    let mut indegree = vec![0usize; island.num_classes];
    for node in &island.nodes {
        for &child in &node.children {
            indegree[child] += 1;
        }
    }
    let mut best_selection: Vec<Option<usize>> = tree_selection.to_vec();
    let mut best_total = closure_cost(island, &best_selection);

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

    let mut free = vec![false; island.num_classes];
    for round in 0..3 {
        let candidate = choose(&free);
        if is_acyclic(island, &candidate) {
            let total = closure_cost(island, &candidate);
            if total < best_total - TIE_EPS {
                best_selection = candidate;
                best_total = total;
            }
        }
        match round {
            0 => {
                for (index, &count) in indegree.iter().enumerate() {
                    free[index] = count > 1;
                }
            }
            1 => {
                let visited = closure(island, &best_selection);
                for index in 0..island.num_classes {
                    free[index] = visited[index] && indegree[index] > 1;
                }
            }
            _ => break,
        }
    }
    (best_selection, best_total)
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

struct Search<'a> {
    island: &'a Island,
    options: Vec<Vec<usize>>,
    node_cost: Vec<f64>,
    min_cost: Vec<f64>,
    selection: Vec<Option<usize>>,
    required: Vec<bool>,
    frontier_lower: f64,
    undecided: usize,
    cost: f64,
    best_selection: Vec<Option<usize>>,
    best_total: f64,
    expansions: usize,
    max_expansions: usize,
    deadline: Instant,
    timed_out: bool,
    root_bound: f64,
    visit_stamp: Vec<u32>,
    stamp: u32,
}

impl<'a> Search<'a> {
    fn new(
        island: &'a Island,
        nodes_of: &'a [Vec<usize>],
        incumbent: &[Option<usize>],
        incumbent_total: f64,
        deadline: Instant,
        max_expansions: usize,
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

        Self {
            island,
            options,
            node_cost,
            min_cost,
            selection: vec![None; island.num_classes],
            required: vec![false; island.num_classes],
            frontier_lower: 0.0,
            undecided: 0,
            cost: 0.0,
            best_selection: incumbent.to_vec(),
            best_total: incumbent_total,
            expansions: 0,
            max_expansions,
            deadline,
            timed_out: false,
            root_bound: 0.0,
            visit_stamp: vec![0; island.num_classes],
            stamp: 0,
        }
    }

    fn require(&mut self, owner: usize) -> bool {
        if self.required[owner] {
            return false;
        }
        self.required[owner] = true;
        if self.selection[owner].is_none() {
            self.frontier_lower += self.min_cost[owner];
            self.undecided += 1;
        }
        true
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

    fn ordered(&self, owner: usize) -> Vec<usize> {
        let mut ordered: Vec<(f64, usize)> = Vec::with_capacity(self.options[owner].len());
        for &node_index in &self.options[owner] {
            let mut estimate = self.node_cost[node_index];
            for &child in &self.island.nodes[node_index].children {
                if !self.required[child] {
                    estimate += self.min_cost[child];
                }
            }
            ordered.push((estimate, node_index));
        }
        ordered.sort_by(|left, right| left.0.total_cmp(&right.0).then(left.1.cmp(&right.1)));
        ordered.into_iter().map(|(_, node)| node).collect()
    }

    fn choose_class(&self) -> Option<usize> {
        let mut best_owner: Option<usize> = None;
        let mut best_key: Option<(f64, f64, usize)> = None;
        for owner in 0..self.island.num_classes {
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
            let key = (self.min_cost[owner], regret, owner);
            let replace = match best_key {
                None => true,
                Some((min, regret_best, owner_best)) => key
                    .0
                    .total_cmp(&min)
                    .then(key.1.total_cmp(&regret_best))
                    .then(owner_best.cmp(&key.2))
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
        if self.expansions > self.max_expansions {
            self.timed_out = true;
            return;
        }
        if self.expansions & 0xFF == 0 && Instant::now() >= self.deadline {
            self.timed_out = true;
            return;
        }
        let lower = self.cost + self.frontier_lower;
        if self.expansions == 1 {
            self.root_bound = lower;
        }
        if lower >= self.best_total - TIE_EPS {
            return;
        }
        if self.undecided == 0 {
            self.best_total = self.cost;
            self.best_selection = self.selection.clone();
            return;
        }
        let Some(owner) = self.choose_class() else {
            return;
        };
        for node_index in self.ordered(owner) {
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
                if child != owner && self.require(child) {
                    newly_required.push(child);
                }
            }
            self.search();
            for &child in &newly_required {
                // A newly required child was unselected when it was required
                // (a selected class is already required and returns early), and
                // the deeper search unwinds its own assignments before this
                // point, so it is unselected here again.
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
pub fn solve_island(island: &Island, budget_seconds: f64, max_exact_nodes: usize) -> Solution {
    solve_island_components(
        island,
        budget_seconds,
        max_exact_nodes,
        MAX_EXACT_EXPANSIONS,
    )
}

/// Like [`solve_island`] with an explicit exact-search expansion cap.
///
/// The cap is the clock-independent fallback switch; `budget_seconds` is the
/// CPU-time safety valve. Exposed so tests can exercise the fallback
/// deterministically on a host of any speed.
pub fn solve_island_with_limit(
    island: &Island,
    budget_seconds: f64,
    max_exact_nodes: usize,
    max_expansions: usize,
) -> Solution {
    solve_island_components(island, budget_seconds, max_exact_nodes, max_expansions)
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
    (Island::new(classes.len(), nodes, roots), origin)
}

fn solve_island_components(
    island: &Island,
    budget_seconds: f64,
    max_exact_nodes: usize,
    max_expansions: usize,
) -> Solution {
    if island.nodes.is_empty() {
        return Solution {
            selection: vec![None; island.num_classes],
            mode: Mode::Tree,
            exact: true,
            total: 0.0,
            bound: 0.0,
            greedy_total: 0.0,
        };
    }
    let groups = components(island);
    if groups.len() <= 1 {
        return solve_single(island, budget_seconds, max_exact_nodes, max_expansions);
    }
    let mut combined: Vec<Option<usize>> = vec![None; island.num_classes];
    let mut mode = Mode::Tree;
    let mut exact = true;
    let mut total = 0.0;
    let mut bound = 0.0;
    let mut greedy_total = 0.0;
    for classes in &groups {
        let (sub, origin) = sub_island(island, classes);
        if sub.roots.is_empty() {
            continue;
        }
        let solution = solve_single(&sub, budget_seconds, max_exact_nodes, max_expansions);
        for (local_owner, node_index) in solution.selection.iter().enumerate() {
            combined[classes[local_owner]] = node_index.map(|index| origin[index]);
        }
        total += solution.total;
        bound += solution.bound;
        greedy_total += solution.greedy_total;
        exact = exact && solution.exact;
        match solution.mode {
            Mode::Greedy => mode = Mode::Greedy,
            Mode::Exact if mode == Mode::Tree => mode = Mode::Exact,
            _ => {}
        }
    }
    Solution {
        selection: combined,
        mode,
        exact,
        total,
        bound,
        greedy_total,
    }
}

fn solve_single(
    island: &Island,
    budget_seconds: f64,
    max_exact_nodes: usize,
    max_expansions: usize,
) -> Solution {
    if island.nodes.is_empty() {
        return Solution {
            selection: vec![None; island.num_classes],
            mode: Mode::Tree,
            exact: true,
            total: 0.0,
            bound: 0.0,
            greedy_total: 0.0,
        };
    }
    let nodes_of = island.nodes_of();
    let (tree_selection, _) = tree_extract(island);
    let (greedy_selection, greedy_total) = greedy(island, &nodes_of, &tree_selection);
    let tree_total = closure_cost(island, &tree_selection);

    let mut indegree = vec![0usize; island.num_classes];
    for node in &island.nodes {
        for &child in &node.refs {
            indegree[child] += 1;
        }
    }
    let shared = indegree.iter().any(|&count| count > 1);
    if !shared {
        return Solution {
            selection: project(island, &tree_selection),
            mode: Mode::Tree,
            exact: true,
            total: tree_total,
            bound: tree_total,
            greedy_total: tree_total,
        };
    }
    if island.nodes.len() > max_exact_nodes {
        return Solution {
            selection: project(island, &greedy_selection),
            mode: Mode::Greedy,
            exact: false,
            total: greedy_total,
            bound: tree_total,
            greedy_total,
        };
    }
    let (incumbent, incumbent_total) = if greedy_total < tree_total - TIE_EPS {
        (greedy_selection, greedy_total)
    } else {
        (tree_selection, tree_total)
    };
    let deadline = Instant::now() + std::time::Duration::from_secs_f64(budget_seconds.max(0.0));
    let mut search = Search::new(
        island,
        &nodes_of,
        &incumbent,
        incumbent_total,
        deadline,
        max_expansions,
    );
    for &root in &island.roots {
        search.require(root);
    }
    search.search();
    if search.timed_out {
        return Solution {
            selection: project(island, &incumbent),
            mode: Mode::Greedy,
            exact: false,
            total: incumbent_total,
            bound: search.root_bound,
            greedy_total,
        };
    }
    let selection = project(island, &search.best_selection);
    Solution {
        selection,
        mode: Mode::Exact,
        exact: true,
        total: search.best_total,
        bound: search.root_bound,
        greedy_total,
    }
}
