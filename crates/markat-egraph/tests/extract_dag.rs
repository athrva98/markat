//! Acceptance tests for single-payment (DAG) extraction (MKT-203).
//!
//! These mirror the Python acceptance suite on the same islands: the measured
//! tree-vs-DAG gap, exactness proved against an exhaustive oracle, acyclicity,
//! the deterministic greedy fallback's measured gap, exactness at 500 candidate
//! e-nodes, and the 32-layer latency gate. The extraction budget is an
//! expansion count (MKT-1393), never a clock; the latency measured here is a
//! reported benchmark number, not a budget.

use std::time::Instant;

use markat_egraph_rs::extract_dag::{
    peak_live_memory, reduce_core, solve_island, solve_island_with_memory_budget, Island, Mode,
    NodeSpec, BOUNDED_SEARCH_MULTIPLIER, MAX_EXACT_EXPANSIONS, MAX_EXACT_NODES, TIE_EPS,
};

/// Build an island from `(class, cost, children)` triples.
fn island(num_classes: usize, nodes: &[(usize, f64, &[usize])], roots: &[usize]) -> Island {
    let specs = nodes
        .iter()
        .map(|(class, cost, children)| NodeSpec {
            class: *class,
            cost: *cost,
            children: children.to_vec(),
            refs: children.to_vec(),
        })
        .collect();
    Island::new(num_classes, specs, roots.to_vec())
}

fn nodes_of(island: &Island) -> Vec<Vec<usize>> {
    let mut nodes_of = vec![Vec::new(); island.num_classes];
    for (index, node) in island.nodes.iter().enumerate() {
        nodes_of[node.class].push(index);
    }
    nodes_of
}

/// Exhaustive optimum over every closed, acyclic selection.
fn brute_force(island: &Island) -> f64 {
    let nodes_of = nodes_of(island);
    let mut choices: Vec<Vec<Option<usize>>> = Vec::new();
    for entries in &nodes_of {
        let mut options: Vec<Option<usize>> = entries.iter().map(|&index| Some(index)).collect();
        options.push(None);
        choices.push(options);
    }
    let mut selection = vec![None; island.num_classes];
    let mut best = f64::INFINITY;
    fn is_acyclic(island: &Island, selection: &[Option<usize>]) -> bool {
        // Kahn: peel classes with no unpeeled parent until none remain; a
        // residue means a closed cycle inside the selected set.
        let mut indegree = vec![0usize; island.num_classes];
        let mut parents_of: Vec<Vec<usize>> = vec![Vec::new(); island.num_classes];
        for (owner, &node_index) in selection.iter().enumerate() {
            if let Some(n) = node_index {
                for &child in &island.nodes[n].children {
                    indegree[owner] += 1;
                    parents_of[child].push(owner);
                }
            }
        }
        let mut queue: Vec<usize> = (0..island.num_classes)
            .filter(|&c| selection[c].is_some() && indegree[c] == 0)
            .collect();
        let mut peeled = 0usize;
        while let Some(class) = queue.pop() {
            peeled += 1;
            for &parent in &parents_of[class] {
                indegree[parent] -= 1;
                if indegree[parent] == 0 {
                    queue.push(parent);
                }
            }
        }
        selection.iter().filter(|s| s.is_some()).count() == peeled
    }
    fn recurse(
        island: &Island,
        choices: &[Vec<Option<usize>>],
        selection: &mut Vec<Option<usize>>,
        index: usize,
        best: &mut f64,
    ) {
        if index == island.num_classes {
            if island.roots.iter().any(|&root| selection[root].is_none()) {
                return;
            }
            if !is_acyclic(island, selection) {
                return;
            }
            let mut total = 0.0;
            for &node_index in selection.iter().flatten() {
                total += island.nodes[node_index].cost;
                if island.nodes[node_index]
                    .children
                    .iter()
                    .any(|&child| selection[child].is_none())
                {
                    return;
                }
            }
            // Independent cycle check over every selected class.
            let mut state = vec![0u8; island.num_classes];
            for start in 0..island.num_classes {
                if selection[start].is_none() || state[start] != 0 {
                    continue;
                }
                let mut stack: Vec<(usize, usize)> = vec![(start, 0)];
                state[start] = 1;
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
                    stack.last_mut().expect("non-empty").1 = cursor + 1;
                    let child = children[cursor];
                    if state[child] == 1 {
                        return;
                    }
                    if state[child] == 0 {
                        state[child] = 1;
                        stack.push((child, 0));
                    }
                }
            }
            if total < *best {
                *best = total;
            }
            return;
        }
        for &option in &choices[index] {
            selection[index] = option;
            recurse(island, choices, selection, index + 1, best);
        }
        selection[index] = None;
    }
    recurse(island, &choices, &mut selection, 0, &mut best);
    best
}

fn selected_cost(solution: &markat_egraph_rs::extract_dag::Solution, island: &Island) -> Vec<f64> {
    solution
        .selection
        .iter()
        .map(|entry| match entry {
            Some(index) => island.nodes[*index].cost,
            None => f64::NAN,
        })
        .collect()
}

fn diamond() -> Island {
    // x, w, shared(9), left{reuse(1), dup(6)}, right{reuse(1), dup(6)}, root(1)
    island(
        6,
        &[
            (0, 0.0, &[]),
            (1, 0.0, &[]),
            (2, 9.0, &[0, 1]),
            (3, 1.0, &[2]),
            (3, 6.0, &[0, 1]),
            (4, 1.0, &[2]),
            (4, 6.0, &[0, 1]),
            (5, 1.0, &[3, 4]),
        ],
        &[5],
    )
}

fn acyclic_fixture() -> Island {
    // x, A{a_loop(B)=1, a_leaf(x)=10}, B{b_loop(A)=1, b_leaf(x)=10}, root=1
    island(
        4,
        &[
            (0, 0.0, &[]),
            (1, 1.0, &[2]),
            (1, 10.0, &[0]),
            (2, 1.0, &[1]),
            (2, 10.0, &[0]),
            (3, 1.0, &[1, 2]),
        ],
        &[3],
    )
}

fn greedy_gap_fixture() -> Island {
    // Measured: exact 11, greedy 12. The greedy's share-aware round frees the
    // shared classes but not the 9-unit hook it would have to pay to use them.
    island(
        4,
        &[
            (0, 2.0, &[]),
            (1, 9.0, &[0]),
            (2, 5.0, &[0]),
            (3, 9.0, &[2]),
            (3, 5.0, &[2]),
            (3, 0.0, &[0, 1]),
        ],
        &[3],
    )
}

fn fanout_island(consumers: usize, duplicate_cost: f64) -> Island {
    // x(0), w(1), projection(2)=100, consumer classes {reuse(1), dup}, chain adds.
    let mut nodes: Vec<(usize, f64, Vec<usize>)> =
        vec![(0, 0.0, vec![]), (1, 0.0, vec![]), (2, 100.0, vec![0, 1])];
    let mut class = 3;
    let mut consumer_classes = Vec::new();
    for _ in 0..consumers {
        let key = class;
        nodes.push((key, 0.0, vec![]));
        class += 1;
        nodes.push((class, 1.0, vec![2, key]));
        nodes.push((class, duplicate_cost, vec![0, 1]));
        consumer_classes.push(class);
        class += 1;
    }
    let mut root = consumer_classes[0];
    for consumer in consumer_classes.iter().skip(1) {
        nodes.push((class, 1.0, vec![root, *consumer]));
        root = class;
        class += 1;
    }
    let borrowed: Vec<(usize, f64, &[usize])> = nodes
        .iter()
        .map(|(owner, cost, children)| (*owner, *cost, children.as_slice()))
        .collect();
    island(class, &borrowed, &[root])
}

#[test]
fn diamond_is_globally_minimal() {
    let island = diamond();
    let oracle = brute_force(&island);
    assert_eq!(oracle, 12.0);
    let solution = solve_island(&island, MAX_EXACT_NODES, MAX_EXACT_EXPANSIONS);
    assert_eq!(solution.mode, Mode::Exact);
    assert!(solution.exact);
    assert_eq!(solution.total, oracle);
    // Paid cost per class: root 1, shared 9, both consumers reuse (1 each).
    assert_eq!(
        selected_cost(&solution, &island),
        vec![0.0, 0.0, 9.0, 1.0, 1.0, 1.0]
    );
}

#[test]
fn shared_projection_is_paid_once() {
    // Ten consumers make sharing beat the 15-unit duplicate rewrite
    // (100 + 10 + 9 = 119 versus 10 * 15 + 9 = 159).
    let island = fanout_island(10, 15.0);
    let solution = solve_island(&island, MAX_EXACT_NODES, MAX_EXACT_EXPANSIONS);
    assert_eq!(solution.total, 119.0);
    let paid = selected_cost(&solution, &island)
        .iter()
        .filter(|value| !value.is_nan())
        .sum::<f64>();
    assert_eq!(paid, 119.0);

    // Three consumers with a 600-unit duplicate: sharing is still optimal
    // (100 + 3 * 1 + 2 = 105 versus 3 * 600 + 2).
    let island = fanout_island(3, 600.0);
    let solution = solve_island(&island, MAX_EXACT_NODES, MAX_EXACT_EXPANSIONS);
    assert_eq!(solution.total, 100.0 + 3.0 + 2.0);
}

#[test]
fn cost_attractive_cycle_is_rejected() {
    let island = acyclic_fixture();
    assert_eq!(brute_force(&island), 12.0);
    let solution = solve_island(&island, MAX_EXACT_NODES, MAX_EXACT_EXPANSIONS);
    assert_eq!(solution.mode, Mode::Exact);
    assert_eq!(solution.total, 12.0);
    // At most one of the two 1-unit loop nodes is selected.
    let a_loop = solution.selection[1] == Some(1);
    let b_loop = solution.selection[2] == Some(3);
    assert!(!(a_loop && b_loop));
}

#[test]
fn tree_island_uses_the_reference_relaxation() {
    let island = island(3, &[(0, 2.0, &[]), (1, 2.0, &[0]), (2, 2.0, &[1])], &[2]);
    let solution = solve_island(&island, MAX_EXACT_NODES, MAX_EXACT_EXPANSIONS);
    assert_eq!(solution.mode, Mode::Tree);
    assert!(solution.exact);
    assert_eq!(solution.total, 6.0);
}

#[test]
fn greedy_fallback_reports_its_measured_gap() {
    let island = greedy_gap_fixture();
    let exact = solve_island(&island, MAX_EXACT_NODES, MAX_EXACT_EXPANSIONS);
    assert_eq!(exact.mode, Mode::Exact);
    assert_eq!(exact.total, 11.0);
    assert_eq!(exact.greedy_total, 12.0);

    let fallback = solve_island(&island, MAX_EXACT_NODES, 1);
    let replay = solve_island(&island, MAX_EXACT_NODES, 1);
    assert_eq!(fallback.mode, Mode::Greedy);
    assert!(!fallback.exact);
    assert_eq!(fallback.selection, replay.selection);
    assert_eq!(fallback.total, 12.0);
    assert_eq!(fallback.total - exact.total, 1.0);
    println!(
        "rust greedy gap: exact={} greedy={} gap={}",
        exact.total,
        fallback.total,
        fallback.total - exact.total
    );
}

#[test]
fn oversized_island_skips_the_exact_solver() {
    let island = fanout_island(3, 600.0);
    assert!(island.nodes.len() < MAX_EXACT_NODES);
    let forced = solve_island(&island, 0, MAX_EXACT_EXPANSIONS);
    assert_eq!(forced.mode, Mode::Greedy);
    assert!(!forced.exact);
}

#[test]
fn five_hundred_candidate_nodes_solve_exactly() {
    // 62 independent diamonds: 62 * 8 = 496 candidate e-nodes.
    let mut nodes: Vec<(usize, f64, Vec<usize>)> = Vec::new();
    let mut roots = Vec::new();
    let mut class = 0usize;
    for _ in 0..62 {
        let x = class;
        let w = class + 1;
        let shared = class + 2;
        let left = class + 3;
        let right = class + 4;
        let root = class + 5;
        nodes.push((x, 0.0, vec![]));
        nodes.push((w, 0.0, vec![]));
        nodes.push((shared, 9.0, vec![x, w]));
        nodes.push((left, 1.0, vec![shared]));
        nodes.push((left, 6.0, vec![x, w]));
        nodes.push((right, 1.0, vec![shared]));
        nodes.push((right, 6.0, vec![x, w]));
        nodes.push((root, 1.0, vec![left, right]));
        roots.push(root);
        class += 6;
    }
    let borrowed: Vec<(usize, f64, &[usize])> = nodes
        .iter()
        .map(|(owner, cost, children)| (*owner, *cost, children.as_slice()))
        .collect();
    let island = island(class, &borrowed, &roots);
    assert_eq!(island.nodes.len(), 496);
    assert!(island.nodes.len() <= MAX_EXACT_NODES);
    let solution = solve_island(&island, MAX_EXACT_NODES, MAX_EXACT_EXPANSIONS);
    assert_eq!(solution.mode, Mode::Exact);
    assert!(solution.exact);
    assert_eq!(solution.total, 62.0 * 12.0);
}

fn xorshift(state: &mut u64) -> u64 {
    let mut value = *state;
    value ^= value << 13;
    value ^= value >> 7;
    value ^= value << 17;
    *state = value;
    value
}

#[test]
fn random_islands_match_the_exhaustive_oracle() {
    for seed in 0..200u64 {
        let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let num_classes = 3 + (xorshift(&mut state) % 3) as usize;
        let mut nodes: Vec<(usize, f64, Vec<usize>)> = Vec::new();
        for owner in 0..num_classes {
            let count = 1 + (xorshift(&mut state) % 2) as usize;
            for _ in 0..count {
                let mut children = Vec::new();
                if owner > 0 {
                    let child_count = 1 + (xorshift(&mut state) % 2) as usize;
                    for _ in 0..child_count {
                        // Mostly smaller-index (acyclic) but every ~6th child
                        // may reference owner itself or a LATER class, so the
                        // random oracle exercises cyclic/self-loop rejection
                        // exactly like the Python fuzz.
                        let child = if xorshift(&mut state) % 6 == 0 {
                            (owner + 1 + (xorshift(&mut state) % 3) as usize)
                                .min(num_classes.saturating_sub(1))
                        } else {
                            (xorshift(&mut state) as usize) % owner
                        };
                        if child == owner || children.contains(&child) {
                            continue;
                        }
                        children.push(child);
                    }
                }
                let costs = [0.0, 1.0, 2.0, 5.0, 9.0];
                let cost = costs[(xorshift(&mut state) as usize) % costs.len()];
                nodes.push((owner, cost, children));
            }
        }
        let borrowed: Vec<(usize, f64, &[usize])> = nodes
            .iter()
            .map(|(owner, cost, children)| (*owner, *cost, children.as_slice()))
            .collect();
        let island = island(num_classes, &borrowed, &[num_classes - 1]);
        let oracle = brute_force(&island);
        let solution = solve_island(&island, MAX_EXACT_NODES, MAX_EXACT_EXPANSIONS);
        assert!(solution.exact, "seed {seed} did not close");
        if oracle.is_infinite() {
            // Infeasible island (every root option reaches a cycle): the
            // documented contract is the empty selection costing 0.0.
            assert_eq!(solution.total, 0.0, "seed {seed}: infeasible island");
            continue;
        }
        assert!(
            (solution.total - oracle).abs() <= TIE_EPS,
            "seed {seed}: solver {} oracle {}",
            solution.total,
            oracle
        );
    }
}

fn chained_transformer_island(layers: usize, fanout: usize) -> Island {
    // Matches `_chained_transformer_graph` in `tests/test_egraph_extract_dag.py`.
    let mut nodes: Vec<(usize, f64, Vec<usize>)> = vec![(0, 0.0, vec![]), (1, 0.0, vec![])];
    let mut next = 2usize;
    let mut x = 0usize;
    for _ in 0..layers {
        let projection = next;
        nodes.push((projection, 1000.0, vec![x, 1]));
        next += 1;
        let mut consumers = Vec::new();
        for _ in 0..fanout {
            let key = next;
            let consumer = next + 1;
            nodes.push((key, 0.0, vec![]));
            nodes.push((consumer, 10.0, vec![projection, key]));
            nodes.push((consumer, 600.0, vec![x, 1]));
            consumers.push(consumer);
            next += 2;
        }
        let mut root = consumers[0];
        for consumer in consumers.iter().skip(1) {
            nodes.push((next, 1.0, vec![root, *consumer]));
            root = next;
            next += 1;
        }
        x = root;
    }
    let borrowed: Vec<(usize, f64, &[usize])> = nodes
        .iter()
        .map(|(owner, cost, children)| (*owner, *cost, children.as_slice()))
        .collect();
    island(next, &borrowed, &[x])
}

#[test]
fn chained_islands_under_five_hundred_nodes_solve_exact_within_budget() {
    // The budget is an expansion count (MKT-1393), not a clock: these islands
    // close at the root relaxation (expansion 1), so exactness holds by
    // construction on any host speed.
    for (layers, fanout, expected_nodes) in [(24, 3, 290), (18, 4, 290), (32, 3, 386), (24, 5, 482)]
    {
        let island = chained_transformer_island(layers, fanout);
        assert_eq!(island.nodes.len(), expected_nodes);
        assert!(island.nodes.len() <= MAX_EXACT_NODES);
        let expected_total =
            (layers as f64) * (1000.0 + (fanout as f64) * 10.0 + ((fanout - 1) as f64) * 1.0);

        let solution = solve_island(&island, MAX_EXACT_NODES, MAX_EXACT_EXPANSIONS);

        assert_eq!(
            solution.mode,
            Mode::Exact,
            "({layers}, {fanout}) fell back to greedy"
        );
        assert!(solution.exact);
        assert!((solution.total - expected_total).abs() <= TIE_EPS);
        assert!((solution.bound - expected_total).abs() <= 1e-9);
    }
}

#[test]
fn zero_expansion_budget_falls_back_to_greedy() {
    let island = chained_transformer_island(24, 3);
    let solution = solve_island(&island, MAX_EXACT_NODES, 0);
    assert_eq!(solution.mode, Mode::Greedy);
    assert!(!solution.exact);
    assert!(solution.bound <= solution.total);
}

#[test]
fn thirty_two_layer_island_latency() {
    // 32 layers x 5-way shared projection fanout, chained: 642 candidate nodes.
    let mut nodes: Vec<(usize, f64, Vec<usize>)> = vec![(0, 0.0, vec![]), (1, 0.0, vec![])];
    let mut next = 2usize;
    let mut x = 0usize;
    for _ in 0..32 {
        let projection = next;
        nodes.push((projection, 1000.0, vec![x, 1]));
        next += 1;
        let mut consumers = Vec::new();
        for _ in 0..5 {
            let key = next;
            let consumer = next + 1;
            nodes.push((key, 0.0, vec![]));
            nodes.push((consumer, 10.0, vec![projection, key]));
            nodes.push((consumer, 600.0, vec![x, 1]));
            consumers.push(consumer);
            next += 3;
        }
        let mut root = consumers[0];
        for consumer in consumers.iter().skip(1) {
            nodes.push((next, 1.0, vec![root, *consumer]));
            root = next;
            next += 1;
        }
        x = root;
    }
    let borrowed: Vec<(usize, f64, &[usize])> = nodes
        .iter()
        .map(|(owner, cost, children)| (*owner, *cost, children.as_slice()))
        .collect();
    let island = island(next, &borrowed, &[x]);
    assert_eq!(island.nodes.len(), 642);
    assert!(island.nodes.len() > MAX_EXACT_NODES);

    let mut best = f64::INFINITY;
    let mut solution = solve_island(&island, MAX_EXACT_NODES, MAX_EXACT_EXPANSIONS);
    for _ in 0..5 {
        let start = Instant::now();
        solution = solve_island(&island, MAX_EXACT_NODES, MAX_EXACT_EXPANSIONS);
        best = best.min(start.elapsed().as_secs_f64());
    }
    assert_eq!(solution.mode, Mode::Exact);
    assert!(solution.exact);
    assert!(solution.expansions >= 1);
    assert_eq!(solution.total, 32.0 * (1000.0 + 5.0 * 10.0 + 4.0 * 1.0));
    // MKT-217 / MKT-1414: pin deterministic solver mode, expansion count, and
    // total cost; report measured latency without a flaky wall-clock gate.
    println!("rust 32-layer extraction: {:.3} ms", best * 1e3);
}

#[test]
fn selection_is_deterministic() {
    let island = fanout_island(10, 15.0);
    let first = solve_island(&island, MAX_EXACT_NODES, MAX_EXACT_EXPANSIONS);
    let second = solve_island(&island, MAX_EXACT_NODES, MAX_EXACT_EXPANSIONS);
    assert_eq!(first.selection, second.selection);
    assert_eq!(first.total, second.total);
    assert_eq!(first.mode, second.mode);
}

#[test]
fn empty_island_is_empty() {
    let island = Island::new(0, Vec::new(), Vec::new());
    let solution = solve_island(&island, MAX_EXACT_NODES, MAX_EXACT_EXPANSIONS);
    assert_eq!(solution.mode, Mode::Tree);
    assert!(solution.selection.is_empty());
    assert_eq!(solution.total, 0.0);
}

#[test]
fn peak_memory_budget_flips_to_lower_memory_schedule() {
    // Class 0: leaf (100 B, cost 1.0)
    // Class 1: wide_a(0) (1000 B, cost 2.0)
    // Class 2: wide_b(0) (1000 B, cost 2.0)
    // Class 3 (root, 100 B):
    //   - option 3: wide_pair(1, 2) cost 1.0 -> total 6.0, peak 1000+1000+100 = 2100 B
    //   - option 4: narrow_use(4) cost 5.0 -> total 8.0, peak max(100+200, 200+100) = 300 B
    // Class 4: narrow(0) (200 B, cost 2.0)
    let mut isl = island(
        5,
        &[
            (0, 1.0, &[]),
            (1, 2.0, &[0]),
            (2, 2.0, &[0]),
            (3, 1.0, &[1, 2]),
            (3, 5.0, &[4]),
            (4, 2.0, &[0]),
        ],
        &[3],
    );
    isl.class_bytes = vec![100.0, 1000.0, 1000.0, 100.0, 200.0];

    let unconstrained =
        solve_island_with_memory_budget(&isl, MAX_EXACT_NODES, MAX_EXACT_EXPANSIONS, None);
    assert_eq!(unconstrained.mode, Mode::Exact);
    assert!(unconstrained.exact);
    assert!(unconstrained.feasible);
    assert_eq!(unconstrained.total, 6.0);
    assert_eq!(unconstrained.selection[3], Some(3));
    assert_eq!(unconstrained.peak_memory_bytes, 2100.0);

    let bounded =
        solve_island_with_memory_budget(&isl, MAX_EXACT_NODES, MAX_EXACT_EXPANSIONS, Some(500.0));
    assert_eq!(bounded.mode, Mode::Exact);
    assert!(bounded.exact);
    assert!(bounded.feasible);
    assert_eq!(bounded.total, 8.0);
    assert_eq!(bounded.selection[3], Some(4));
    assert_eq!(bounded.selection[4], Some(5));
    assert!(bounded.peak_memory_bytes <= 500.0);
    assert_eq!(
        peak_live_memory(&isl, &bounded.selection),
        bounded.peak_memory_bytes
    );
}

#[test]
fn peak_memory_budget_tree_island_flips_when_cheapest_exceeds_budget() {
    // Pure tree (no shared classes: each leaf has indegree 1):
    // Class 0: leaf_a (50 B, cost 1.0)
    // Class 1: big_mid(0) (800 B, cost 1.0)
    // Class 2: small_mid(4) (100 B, cost 10.0)
    // Class 3 (root, 50 B):
    //   - option 3: use_big(1) cost 1.0 -> total 3.0, peak 850 B
    //   - option 4: use_small(2) cost 1.0 -> total 12.0, peak 150 B
    // Class 4: leaf_b (50 B, cost 1.0)
    let mut isl = island(
        5,
        &[
            (0, 1.0, &[]),
            (1, 1.0, &[0]),
            (2, 10.0, &[4]),
            (3, 1.0, &[1]),
            (3, 1.0, &[2]),
            (4, 1.0, &[]),
        ],
        &[3],
    );
    isl.class_bytes = vec![50.0, 800.0, 100.0, 50.0, 50.0];

    let unconstrained =
        solve_island_with_memory_budget(&isl, MAX_EXACT_NODES, MAX_EXACT_EXPANSIONS, None);
    assert_eq!(unconstrained.mode, Mode::Tree);
    assert_eq!(unconstrained.total, 3.0);
    assert_eq!(unconstrained.selection[3], Some(3));

    let bounded =
        solve_island_with_memory_budget(&isl, MAX_EXACT_NODES, MAX_EXACT_EXPANSIONS, Some(200.0));
    assert!(bounded.feasible);
    assert_eq!(bounded.total, 12.0);
    assert_eq!(bounded.selection[3], Some(4));
    assert!(bounded.peak_memory_bytes <= 200.0);
}

#[test]
fn peak_memory_budget_declines_deterministically_when_infeasible() {
    let mut isl = island(2, &[(0, 1.0, &[]), (1, 1.0, &[0])], &[1]);
    isl.class_bytes = vec![100.0, 100.0];

    let infeasible =
        solve_island_with_memory_budget(&isl, MAX_EXACT_NODES, MAX_EXACT_EXPANSIONS, Some(50.0));
    assert!(!infeasible.feasible);
    assert!(!infeasible.exact);
    assert_eq!(infeasible.selection, vec![None, None]);
    assert_eq!(infeasible.peak_memory_bytes, 0.0);
}

#[test]
fn peak_memory_budget_does_not_double_count_duplicate_children() {
    // Class 0: leaf (60 B, cost 1.0)
    // Class 1 (root, 40 B): mul(0, 0) with duplicate child [0, 0] (cost 1.0)
    // Distinct live tensors at class 1 = 60 + 40 = 100 B (not 60 + 60 + 40 = 160 B).
    let mut isl = island(2, &[(0, 1.0, &[]), (1, 1.0, &[0, 0])], &[1]);
    isl.class_bytes = vec![60.0, 40.0];

    let sol =
        solve_island_with_memory_budget(&isl, MAX_EXACT_NODES, MAX_EXACT_EXPANSIONS, Some(100.0));
    assert!(sol.feasible);
    assert_eq!(sol.selection, vec![Some(0), Some(1)]);
    assert_eq!(sol.peak_memory_bytes, 100.0);
}

#[test]
fn peak_memory_budget_enforces_combined_multi_component_root_liveness() {
    // Two disconnected components, each with a 60 B root:
    // Component A: class 0 (60 B) -> root 0
    // Component B: class 1 (60 B) -> root 1
    // Individually each is 60 B <= 100 B, but both roots stay live
    // simultaneously so combined peak is 120 B > 100 B.
    let mut isl = island(2, &[(0, 1.0, &[]), (1, 1.0, &[])], &[0, 1]);
    isl.class_bytes = vec![60.0, 60.0];

    let unconstrained =
        solve_island_with_memory_budget(&isl, MAX_EXACT_NODES, MAX_EXACT_EXPANSIONS, None);
    assert!(unconstrained.feasible);
    assert_eq!(unconstrained.peak_memory_bytes, 120.0);

    let infeasible =
        solve_island_with_memory_budget(&isl, MAX_EXACT_NODES, MAX_EXACT_EXPANSIONS, Some(100.0));
    assert!(!infeasible.feasible);
    assert!(!infeasible.exact);
    assert_eq!(infeasible.selection, vec![None, None]);
    assert_eq!(infeasible.peak_memory_bytes, 0.0);

    let tight_ok =
        solve_island_with_memory_budget(&isl, MAX_EXACT_NODES, MAX_EXACT_EXPANSIONS, Some(120.0));
    assert!(tight_ok.feasible);
    assert_eq!(tight_ok.peak_memory_bytes, 120.0);
}

#[test]
fn bounded_search_solves_sparse_beyond_500_nodes_exactly() {
    // 140 consumers on fanout_island -> 140*4 + 2 = 562 irreducible candidate
    // e-nodes (> MAX_EXACT_NODES = 500), connected as one component.
    let isl = fanout_island(140, 600.0);
    assert!(isl.nodes.len() > MAX_EXACT_NODES);
    assert!(isl.nodes.len() <= MAX_EXACT_NODES * BOUNDED_SEARCH_MULTIPLIER);

    let sol = solve_island(&isl, MAX_EXACT_NODES, MAX_EXACT_EXPANSIONS);
    assert_eq!(sol.mode, Mode::Exact);
    assert!(sol.exact);
    // 100.0 (shared proj) + 140 * 1.0 (reuse) + 139 * 1.0 (chain adds) = 379.0.
    assert!((sol.total - 379.0).abs() < TIE_EPS);
    assert!(sol.optimality_gap() >= 0.0);
    assert!(sol.expansions >= 1);
}

#[test]
fn bounded_search_reports_gap_on_timeout_and_skips_above_multiplier() {
    // Combine greedy_gap_fixture with a 130-consumer fanout_island (>500 nodes)
    // under one root so the component is irreducible and > MAX_EXACT_NODES.
    let mut isl = fanout_island(130, 600.0);
    let base = isl.num_classes;
    // Embed greedy_gap_fixture at classes base..base+4: exact=11, greedy=12.
    isl.nodes.push(NodeSpec {
        class: base,
        cost: 2.0,
        children: vec![],
        refs: vec![],
    });
    isl.nodes.push(NodeSpec {
        class: base + 1,
        cost: 9.0,
        children: vec![base],
        refs: vec![base],
    });
    isl.nodes.push(NodeSpec {
        class: base + 2,
        cost: 5.0,
        children: vec![base],
        refs: vec![base],
    });
    isl.nodes.push(NodeSpec {
        class: base + 3,
        cost: 5.0,
        children: vec![base + 2],
        refs: vec![base + 2],
    });
    isl.nodes.push(NodeSpec {
        class: base + 3,
        cost: 0.0,
        children: vec![base, base + 1],
        refs: vec![base, base + 1],
    });
    let fanout_root = isl.roots[0];
    let combined_root = base + 4;
    isl.nodes.push(NodeSpec {
        class: combined_root,
        cost: 1.0,
        children: vec![fanout_root, base + 3],
        refs: vec![fanout_root, base + 3],
    });
    isl = Island::new(base + 5, isl.nodes, vec![combined_root]);
    assert!(isl.nodes.len() > MAX_EXACT_NODES);

    // Full budget closes exact: 359.0 (fanout) + 11.0 (gap fixture) + 1.0 = 371.0.
    let exact = solve_island(&isl, MAX_EXACT_NODES, MAX_EXACT_EXPANSIONS);
    assert_eq!(exact.mode, Mode::Exact);
    assert!(exact.exact);
    assert!((exact.total - 371.0).abs() < TIE_EPS);

    // 0-expansion timeout returns Mode::Greedy with tight Lagrangian root bound.
    let timed_out = solve_island(&isl, MAX_EXACT_NODES, 0);
    assert_eq!(timed_out.mode, Mode::Greedy);
    assert!(!timed_out.exact);
    assert!(timed_out.total <= timed_out.greedy_total + TIE_EPS);
    assert!(
        (timed_out.optimality_gap() - (timed_out.total - timed_out.bound).max(0.0)).abs() < TIE_EPS
    );

    // Above MAX_EXACT_NODES * BOUNDED_SEARCH_MULTIPLIER -> immediate greedy (0 expansions).
    let huge = fanout_island(520, 600.0);
    assert!(huge.nodes.len() > MAX_EXACT_NODES * BOUNDED_SEARCH_MULTIPLIER);
    let skipped = solve_island(&huge, MAX_EXACT_NODES, MAX_EXACT_EXPANSIONS);
    assert_eq!(skipped.mode, Mode::Greedy);
    assert!(!skipped.exact);
    assert_eq!(skipped.expansions, 0);

    // Infeasible solution reports 0.0 optimality gap.
    let mut mem_isl = island(2, &[(0, 1.0, &[]), (1, 1.0, &[0])], &[1]);
    mem_isl.class_bytes = vec![100.0, 100.0];
    let infeasible =
        solve_island_with_memory_budget(&mem_isl, MAX_EXACT_NODES, MAX_EXACT_EXPANSIONS, Some(1.0));
    assert!(!infeasible.feasible);
    assert_eq!(infeasible.optimality_gap(), 0.0);
}

#[test]
fn reduce_core_prunes_dead_cyclic_and_dominated_cascades() {
    // Class 0: leaf (cost 1.0)
    // Class 1: dead unreachable leaf (cost 1.0)
    // Class 2: cyclic-only pair with class 3 (non-groundable)
    // Class 4: exclusive child of dominated node in root (cost 2.0)
    // Class 5 (root):
    //   - node 5: cost 10.0, children [0, 4] (dominated by node 6!)
    //   - node 6: cost 3.0, children [0]
    //   - node 7: cost 0.5, children [2] (non-groundable because class 2 is cyclic-only)
    // Pruning node 5 makes class 4 unreachable, cascading to prune node 4.
    let mut isl = island(
        6,
        &[
            (0, 1.0, &[]),
            (1, 1.0, &[]),
            (2, 1.0, &[3]),
            (3, 1.0, &[2]),
            (4, 2.0, &[0]),
            (5, 10.0, &[0, 4]),
            (5, 3.0, &[0]),
            (5, 0.5, &[2]),
        ],
        &[5],
    );
    isl.class_bytes = vec![10.0, 20.0, 30.0, 40.0, 50.0, 60.0];

    let (core, core_classes, core_nodes) = reduce_core(&isl);
    assert_eq!(core_classes, vec![0, 5]);
    assert_eq!(core_nodes, vec![0, 6]);
    assert_eq!(core.num_classes, 2);
    assert_eq!(core.nodes.len(), 2);
    assert_eq!(core.roots, vec![1]);
    assert_eq!(core.class_bytes, vec![10.0, 60.0]);

    // Empty / rootless islands reduce to empty core.
    let empty = island(1, &[(0, 1.0, &[])], &[]);
    let (empty_core, ec, en) = reduce_core(&empty);
    assert_eq!(empty_core.num_classes, 0);
    assert!(ec.is_empty());
    assert!(en.is_empty());
}

#[test]
fn reduce_core_solves_oversized_island_exactly_beyond_500_nodes() {
    // Build a diamond DAG with 5 shared-projection consumers (~22 nodes) plus
    // 550 dominated/unreachable candidate e-nodes (total > MAX_EXACT_NODES = 500).
    // Before core reduction this would hit the 500-node greedy cliff; after
    // reduce_core it shrinks below 500 and solves Mode::Exact with optimal cost.
    let mut isl = fanout_island(5, 600.0);
    let base_nodes = isl.nodes.len();
    assert!(base_nodes < 50);

    // Add 550 dominated alternatives on class 2 (cost 200.0 > 100.0, same children [0, 1])
    // and an unreachable component.
    for _ in 0..550 {
        isl.nodes.push(NodeSpec {
            class: 2,
            cost: 200.0,
            children: vec![0, 1],
            refs: vec![0, 1],
        });
    }
    assert!(isl.nodes.len() > MAX_EXACT_NODES);

    let sol = solve_island(&isl, MAX_EXACT_NODES, MAX_EXACT_EXPANSIONS);
    assert_eq!(sol.mode, Mode::Exact);
    assert!(sol.exact);
    // Optimal single-payment cost: projection(100) + 5*reuse(1) + 4*add(1) = 109.0.
    assert!((sol.total - 109.0).abs() < TIE_EPS);
    assert_eq!(sol.selection.len(), isl.num_classes);
}
