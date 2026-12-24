//! Behavioral coverage tests for `markat_egraph_rs::saturation`.

use markat_egraph_rs::egraph::{Attr, ClassMeta, Dim, EGraph, ENode};
use markat_egraph_rs::saturation::{pending_merges, saturate, saturate_step};

fn shape(values: &[i64]) -> Option<Vec<Dim>> {
    Some(values.iter().map(|value| Dim::Int(*value)).collect())
}

fn meta(values: &[i64], is_const: bool) -> ClassMeta {
    ClassMeta {
        conflict: None,
        shape: shape(values),
        dtype: Some("torch.float32".to_string()),
        is_const,
        scalar_val: None,
        const_bounds: None,
        interval: None,
        contiguity: None,
        fanout: 0,
        error_bound: None,
    }
}

fn leaf(eg: &mut EGraph, name: &str, values: &[i64], is_const: bool) -> usize {
    eg.add(
        ENode::new("leaf", Vec::new(), vec![Attr::Str(name.to_string())]),
        Some(meta(values, is_const)),
    )
}

fn scalar(eg: &mut EGraph, value: f64) -> usize {
    eg.add(
        ENode::new("scalar", Vec::new(), vec![Attr::float(value)]),
        Some(ClassMeta {
            conflict: None,
            shape: Some(Vec::new()),
            dtype: Some("torch.float32".to_string()),
            is_const: true,
            scalar_val: Some(value),
            const_bounds: None,
            interval: None,
            contiguity: None,
            fanout: 0,
            error_bound: None,
        }),
    )
}

#[test]
fn unknown_rule_names_are_skipped_in_unpressured_and_pressured_modes() {
    let mut eg = EGraph::new();
    let x = leaf(&mut eg, "x", &[2, 2], false);
    let two = scalar(&mut eg, 2.0);
    let div = eg.add(
        ENode::new("div", vec![x, two], Vec::new()),
        Some(meta(&[2, 2], false)),
    );

    // Unpressured: 2 * 3 = 6 < 100.
    let rules = vec![
        "nonexistent_rule_alpha".to_string(),
        "div_const_to_mul_recip".to_string(),
    ];
    let pending_unpressured = pending_merges(&mut eg, &rules, 100);
    assert_eq!(pending_unpressured.len(), 1);
    assert_eq!(pending_unpressured[0].0, div);
    assert_eq!(pending_unpressured[0].2, "div_const_to_mul_recip");

    // Pressured: 2 * num_nodes >= node_limit, while num_nodes < node_limit.
    let mut eg_pressured = EGraph::new();
    let px = leaf(&mut eg_pressured, "x", &[2, 2], false);
    let ptwo = scalar(&mut eg_pressured, 2.0);
    let pdiv = eg_pressured.add(
        ENode::new("div", vec![px, ptwo], Vec::new()),
        Some(meta(&[2, 2], false)),
    );
    let limit = eg_pressured.num_nodes() * 2;
    let pending_pressured = pending_merges(&mut eg_pressured, &rules, limit);
    assert_eq!(pending_pressured.len(), 1);
    assert_eq!(pending_pressured[0].0, pdiv);
    assert_eq!(pending_pressured[0].2, "div_const_to_mul_recip");
}

#[test]
fn unpressured_pending_merges_stops_at_node_limit_and_keeps_epoch() {
    let mut eg = EGraph::new();
    let two = scalar(&mut eg, 2.0);
    for idx in 0..4 {
        let name = format!("x_{idx}");
        let x = leaf(&mut eg, &name, &[2, 2], false);
        eg.add(
            ENode::new("div", vec![x, two], Vec::new()),
            Some(meta(&[2, 2], false)),
        );
    }
    // 1 scalar + 4 leaves + 4 divs = 9 nodes.
    // node_limit = 19 -> 2 * 9 = 18 < 19 (unpressured).
    // Each div_const_to_mul_recip application adds 2 nodes (recip scalar + mul),
    // so by match 4: num_nodes (17) + pending.len() (4) = 21 >= 19.
    assert_eq!(eg.num_nodes(), 9);
    let node_limit = 19;
    let rules = vec![
        "div_const_to_mul_recip".to_string(),
        "add_zero_right".to_string(),
    ];
    let pending = pending_merges(&mut eg, &rules, node_limit);
    assert_eq!(pending.len(), 4);
    assert!(eg.num_nodes() + pending.len() >= node_limit);
    // Epoch must remain unconsumed (0) because the rule hit the node limit.
    assert_eq!(eg.rule_last_epoch("div_const_to_mul_recip"), 0);
}

#[test]
fn pressured_collect_matches_skips_declined_rule_applications() {
    let mut eg = EGraph::new();
    let x = leaf(&mut eg, "x", &[2, 2], false);
    let zero = scalar(&mut eg, 0.0);
    eg.add(
        ENode::new("div", vec![x, zero], Vec::new()),
        Some(meta(&[2, 2], false)),
    );
    // Pressured: 2 * 3 = 6 >= 6.
    let limit = eg.num_nodes() * 2;
    let rules = vec!["div_const_to_mul_recip".to_string()];
    let pending = pending_merges(&mut eg, &rules, limit);
    assert!(pending.is_empty());
    // All matches were inspected (declined by guard), so epoch advances.
    assert!(eg.rule_last_epoch("div_const_to_mul_recip") > 0);
}

#[test]
fn pressured_expansive_rule_handles_empty_candidates() {
    // Empty matches -> returns true, advances rule epoch.
    let mut eg = EGraph::new();
    leaf(&mut eg, "x", &[2, 2], false);
    let limit = eg.num_nodes() * 2;
    let rules = vec!["matmul_assoc_right".to_string()];
    let pending = pending_merges(&mut eg, &rules, limit);
    assert!(pending.is_empty());
    assert!(eg.rule_last_epoch("matmul_assoc_right") > 0);
}

#[test]
fn pressured_expansive_rule_skips_declined_rule_applications() {
    let mut eg = EGraph::new();
    // Incompatible inner contraction dimensions (b: [2, 3], c: [4, 2]) match
    // the pattern but `apply_rule` declines them.
    let a = leaf(&mut eg, "a", &[2, 2], false);
    let b = leaf(&mut eg, "b", &[2, 3], false);
    let c = leaf(&mut eg, "c", &[4, 2], false);
    let ab = eg.add(ENode::new("matmul", vec![a, b], Vec::new()), None);
    eg.add(ENode::new("matmul", vec![ab, c], Vec::new()), None);
    let limit = eg.num_nodes() * 2;
    let rules = vec!["matmul_assoc_right".to_string()];
    let pending = pending_merges(&mut eg, &rules, limit);
    assert!(pending.is_empty());
}

#[test]
fn saturate_step_returns_none_on_budget_exhausted_and_when_saturated() {
    let mut eg = EGraph::new();
    let x = leaf(&mut eg, "x", &[2, 2], false);
    let two = scalar(&mut eg, 2.0);
    let div = eg.add(
        ENode::new("div", vec![x, two], Vec::new()),
        Some(meta(&[2, 2], false)),
    );
    let rules = vec!["div_const_to_mul_recip".to_string()];

    // Budget already exhausted: num_nodes >= node_limit.
    let limit = eg.num_nodes();
    let exhausted = saturate_step(&mut eg, &rules, limit);
    assert_eq!(exhausted, None);
    assert_eq!(eg.num_nodes(), limit);

    // One step applies `div_const_to_mul_recip` and merges `div` with `mul(x, 0.5)`.
    let first = saturate_step(&mut eg, &rules, 100);
    assert_eq!(first, Some(vec!["div_const_to_mul_recip".to_string()]));
    let root = eg.find(div);
    let has_mul = eg
        .class(root)
        .is_some_and(|c| c.nodes.iter().any(|n| n.op == "mul"));
    assert!(has_mul);

    // Saturate to fixpoint, then verify saturate_step finds nothing pending.
    let _ = saturate(&mut eg, &rules, 4, 100);
    assert_eq!(saturate_step(&mut eg, &rules, 100), None);
}

#[test]
fn scheduler_expansive_quota_shift_overflow_and_iteration_counter() {
    use markat_egraph_rs::scheduler::{expansive_quota, SchedulerState};

    assert_eq!(expansive_quota(usize::BITS), 1);
    assert_eq!(expansive_quota(usize::BITS + 4), 1);

    let mut state = SchedulerState::new();
    assert_eq!(state.iteration(), 0);
    assert_eq!(state.begin_iteration(), 1);
    assert_eq!(state.iteration(), 1);
}
