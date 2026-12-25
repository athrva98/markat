//! Deterministic equivalence and portfolio-quality tests for parallel
//! Rust e-graph matching and Pareto-K extraction (1.0.1).
//!
//! No wall-clock pass/fail assertions (MKT-217); every assertion pins
//! deterministic outputs (`1T == NT`, frontier contents, rule-fire order).

use markat_egraph_rs::cost::CostVec;
use markat_egraph_rs::egraph::{Attr, ClassMeta, Dim, EGraph, ENode};
use markat_egraph_rs::extract_dag::{extract_pareto_k_with_threads, Island, NodeSpec};
use markat_egraph_rs::parallel::resolve_num_threads;
use markat_egraph_rs::rules::RULE_NAMES;
use markat_egraph_rs::saturation::{
    saturate_step_with_threads, saturate_stratified_report_with_threads,
    saturate_stratified_with_threads, saturate_with_threads,
};

fn meta(shape: &[i64], is_const: bool) -> ClassMeta {
    ClassMeta {
        shape: Some(shape.iter().map(|&d| Dim::Int(d)).collect()),
        dtype: Some("torch.float32".to_string()),
        is_const,
        ..ClassMeta::default()
    }
}

/// Build an e-graph with >= 1050 candidate classes per hot op so parallel
/// within-rule candidate-class matching (`candidates.len() >= 1024`) executes.
fn build_multi_rule_graph() -> EGraph {
    let mut eg = EGraph::new();
    for i in 0..550 {
        let a = eg.add(
            ENode::new("leaf", vec![], vec![Attr::Str(format!("a{i}"))]),
            Some(meta(&[2, 3], false)),
        );
        let b = eg.add(
            ENode::new("leaf", vec![], vec![Attr::Str(format!("b{i}"))]),
            Some(meta(&[3, 4], false)),
        );
        let c = eg.add(
            ENode::new("leaf", vec![], vec![Attr::Str(format!("c{i}"))]),
            Some(meta(&[4, 5], false)),
        );
        let neg_a = eg.add(
            ENode::new("neg", vec![a], vec![]),
            Some(meta(&[2, 3], false)),
        );
        let dneg_a = eg.add(
            ENode::new("neg", vec![neg_a], vec![]),
            Some(meta(&[2, 3], false)),
        );
        let ab = eg.add(
            ENode::new("matmul", vec![dneg_a, b], vec![]),
            Some(meta(&[2, 4], false)),
        );
        let _abc = eg.add(
            ENode::new("matmul", vec![ab, c], vec![]),
            Some(meta(&[2, 5], false)),
        );
        let two = eg.add(
            ENode::new("scalar", vec![], vec![Attr::float(2.0)]),
            Some(ClassMeta {
                is_const: true,
                scalar_val: Some(2.0),
                ..meta(&[], true)
            }),
        );
        let _div = eg.add(
            ENode::new("div", vec![a, two], vec![]),
            Some(meta(&[2, 3], false)),
        );
    }
    eg
}

fn node(class: usize, cost: f64, children: Vec<usize>) -> NodeSpec {
    NodeSpec {
        class,
        cost,
        refs: children.clone(),
        children,
    }
}

#[test]
fn saturate_unpressured_and_pressured_are_identical_across_threads() {
    let rules: Vec<String> = RULE_NAMES.iter().map(|s| (*s).to_string()).collect();

    // Unpressured saturation: generous node budget.
    let mut eg1 = build_multi_rule_graph();
    let mut eg4 = build_multi_rule_graph();
    let t1 = saturate_with_threads(&mut eg1, &rules, 8, 50_000, 1);
    let t4 = saturate_with_threads(&mut eg4, &rules, 8, 50_000, 4);
    assert_eq!(t1, t4);
    assert_eq!(eg1.num_nodes(), eg4.num_nodes());
    assert_eq!(eg1.num_classes(), eg4.num_classes());
    assert!(!t1.is_empty());

    // CERES-pressured saturation: tight node limit triggers scheduled order + quotas.
    let mut peg1 = build_multi_rule_graph();
    let mut peg4 = build_multi_rule_graph();
    let tight_limit = peg1.num_nodes() + 10;
    let pt1 = saturate_with_threads(&mut peg1, &rules, 6, tight_limit, 1);
    let pt4 = saturate_with_threads(&mut peg4, &rules, 6, tight_limit, 4);
    assert_eq!(pt1, pt4);
    assert_eq!(peg1.num_nodes(), peg4.num_nodes());
    assert_eq!(peg1.num_classes(), peg4.num_classes());
}

#[test]
fn saturate_step_and_stratified_match_across_threads() {
    let rules: Vec<String> = vec![
        "matmul_assoc_right".into(),
        "double_neg".into(),
        "div_const_to_mul_recip".into(),
    ];

    let mut s1 = build_multi_rule_graph();
    let mut s4 = build_multi_rule_graph();
    assert_eq!(
        saturate_step_with_threads(&mut s1, &rules, 50_000, 1),
        saturate_step_with_threads(&mut s4, &rules, 50_000, 4)
    );
    assert_eq!(s1.num_nodes(), s4.num_nodes());
    assert_eq!(s1.num_classes(), s4.num_classes());

    let mut st1 = build_multi_rule_graph();
    let mut st4 = build_multi_rule_graph();
    let r1 = saturate_stratified_report_with_threads(&mut st1, &rules, 8, 50_000, 8, 50_000, 1);
    let r4 = saturate_stratified_report_with_threads(&mut st4, &rules, 8, 50_000, 8, 50_000, 4);
    assert_eq!(r1, r4);

    let mut sw1 = build_multi_rule_graph();
    let mut sw4 = build_multi_rule_graph();
    assert_eq!(
        saturate_stratified_with_threads(&mut sw1, &rules, 8, 50_000, 8, 50_000, 1),
        saturate_stratified_with_threads(&mut sw4, &rules, 8, 50_000, 8, 50_000, 4)
    );
}

#[test]
fn pareto_k_parallel_matches_single_thread_and_preserves_non_convex_frontier() {
    // Non-convex interior + two extremes + strictly dominated baseline.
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
    let costs = vec![
        CostVec::new(1000.0, 1000.0, 10.0, 5.0, 0.0), // pinned baseline (dominated)
        CostVec::new(0.0, 100.0, 1.0, 0.0, 0.0),      // extreme mem
        CostVec::new(60.0, 60.0, 1.0, 0.0, 0.0),      // non-convex interior
        CostVec::new(100.0, 0.0, 1.0, 0.0, 0.0),      // extreme flops
    ];
    let ops = vec![
        ("base".to_string(), vec![]),
        ("mem_opt".to_string(), vec![]),
        ("balanced".to_string(), vec![]),
        ("flops_opt".to_string(), vec![]),
    ];
    let baseline = vec![Some(0)];

    // Tight per-pass expansion budget still discovers all 4 entries (baseline +
    // both extremes + non-convex interior) because each portfolio direction gets
    // an independent budget instead of being starved by earlier passes.
    let f1 = extract_pareto_k_with_threads(&island, &costs, 4, 64, Some(&baseline), Some(&ops), 1);
    let f4 = extract_pareto_k_with_threads(&island, &costs, 4, 64, Some(&baseline), Some(&ops), 4);
    assert_eq!(f1.len(), 4);
    assert_eq!(f1.len(), f4.len());
    for (a, b) in f1.iter().zip(f4.iter()) {
        assert_eq!(a.selection, b.selection);
        assert_eq!(a.cost_vec, b.cost_vec);
        assert_eq!(a.exact, b.exact);
        assert_eq!(a.expansions, b.expansions);
    }
    assert_eq!(f1[0].selection[0], Some(0));
    let selected: Vec<usize> = f1.iter().map(|c| c.selection[0].unwrap()).collect();
    assert!(selected.contains(&1));
    assert!(selected.contains(&2));
    assert!(selected.contains(&3));

    // Zero expansion budget runs only pass 0 deterministically across threads.
    let z1 = extract_pareto_k_with_threads(&island, &costs, 4, 0, None, Some(&ops), 1);
    let z4 = extract_pareto_k_with_threads(&island, &costs, 4, 0, None, Some(&ops), 4);
    assert_eq!(z1.len(), 1);
    assert_eq!(z1[0].selection, z4[0].selection);
    assert_eq!(z1[0].cost_vec, z4[0].cost_vec);
}

#[test]
fn pareto_k_parallel_diversification_is_deterministic() {
    // Distinct children prevent e-node-level pruning so diversification runs.
    let island = Island::new(
        4,
        vec![
            node(0, 0.0, vec![]),
            node(1, 0.0, vec![]),
            node(2, 0.0, vec![]),
            node(3, 0.0, vec![0]),
            node(3, 0.0, vec![1]),
            node(3, 0.0, vec![2]),
        ],
        vec![3],
    );
    let costs = vec![
        CostVec::new(1.0, 1.0, 1.0, 0.0, 0.0),
        CostVec::new(1.0, 1.0, 1.0, 0.0, 0.0),
        CostVec::new(1.0, 1.0, 1.0, 0.0, 0.0),
        CostVec::new(10.0, 90.0, 1.0, 0.0, 0.0),
        CostVec::new(50.0, 50.0, 1.0, 0.0, 0.0),
        CostVec::new(90.0, 10.0, 1.0, 0.0, 0.0),
    ];
    let f1 = extract_pareto_k_with_threads(&island, &costs, 4, 128, None, None, 1);
    let f8 = extract_pareto_k_with_threads(&island, &costs, 4, 128, None, None, 8);
    assert_eq!(f1.len(), 3);
    assert_eq!(f1.len(), f8.len());
    for (a, b) in f1.iter().zip(f8.iter()) {
        assert_eq!(a.selection, b.selection);
        assert_eq!(a.cost_vec, b.cost_vec);
    }
    assert_eq!(resolve_num_threads(Some(0)), 1);
    assert_eq!(resolve_num_threads(Some(4)), 4);
}
