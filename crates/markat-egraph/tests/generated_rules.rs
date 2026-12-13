//! Parity tests for the generated Rust rules (MKT-1386 spike).
//!
//! These tests are handwritten on purpose: the generator emits only the
//! production module, and this file pins its behavior — pattern identity
//! with the hand-written rules plus the malformed-attribute cases where
//! both generated engines must decline identically.

use markat_egraph_rs::egraph::{Attr, ClassMeta, Dim, EGraph, ENode};
use markat_egraph_rs::ematching::Subst;
use markat_egraph_rs::generated_rules::{
    apply_generated_rule, pattern_for_generated, GENERATED_RULE_NAMES,
};
use markat_egraph_rs::rules::{pattern_for, RULE_NAMES};

fn leaf(eg: &mut EGraph, name: &str, shape: Vec<i64>) -> usize {
    eg.add(
        ENode::new("leaf", Vec::new(), vec![Attr::Str(name.to_string())]),
        Some(ClassMeta {
            shape: Some(shape.into_iter().map(Dim::Int).collect()),
            dtype: Some("torch.float32".to_string()),
            is_const: false,
            scalar_val: None,
            const_bounds: None,
        }),
    )
}

fn scalar(eg: &mut EGraph, value: f64) -> usize {
    eg.add(
        ENode::new("scalar", Vec::new(), vec![Attr::float(value)]),
        Some(ClassMeta {
            shape: Some(Vec::new()),
            dtype: Some("torch.float32".to_string()),
            is_const: true,
            scalar_val: Some(value),
            const_bounds: None,
        }),
    )
}

fn subst(pairs: Vec<(&str, usize)>) -> Subst {
    pairs
        .into_iter()
        .map(|(name, id)| (name.to_string(), id))
        .collect()
}

fn meta_of(shape: Vec<i64>) -> ClassMeta {
    ClassMeta {
        shape: Some(shape.into_iter().map(Dim::Int).collect()),
        dtype: Some("torch.float32".to_string()),
        is_const: false,
        scalar_val: None,
        const_bounds: None,
    }
}

#[test]
fn generated_patterns_match_handwritten_patterns() {
    assert_eq!(GENERATED_RULE_NAMES.len(), 15);
    for name in GENERATED_RULE_NAMES {
        assert!(RULE_NAMES.contains(&name), "{name} is a handwritten rule");
        assert_eq!(
            pattern_for_generated(name),
            pattern_for(name),
            "{name} pattern drifted from the hand-written rule"
        );
    }
    assert_eq!(pattern_for_generated("matmul_assoc_right"), None);
    assert_eq!(
        apply_generated_rule(&mut EGraph::new(), "nope", 0, &Vec::new()),
        None
    );
}

#[test]
fn double_neg_returns_base() {
    let mut eg = EGraph::new();
    let x = leaf(&mut eg, "x", vec![4, 8]);
    let inner = eg.add(
        ENode::new("neg", vec![x], Vec::new()),
        Some(meta_of(vec![4, 8])),
    );
    let outer = eg.add(
        ENode::new("neg", vec![inner], Vec::new()),
        Some(meta_of(vec![4, 8])),
    );
    assert_eq!(
        apply_generated_rule(&mut eg, "double_neg", outer, &subst(vec![("x", x)])),
        Some(x)
    );
}

#[test]
fn add_zero_right_signed_zero() {
    let mut eg = EGraph::new();
    let x = leaf(&mut eg, "x", vec![4, 8]);
    let neg_zero = scalar(&mut eg, -0.0);
    let outer = eg.add(
        ENode::new("add", vec![x, neg_zero], Vec::new()),
        Some(meta_of(vec![4, 8])),
    );
    assert_eq!(
        apply_generated_rule(
            &mut eg,
            "add_zero_right",
            outer,
            &subst(vec![("x", x), ("y", neg_zero)])
        ),
        Some(x)
    );
    let pos_zero = scalar(&mut eg, 0.0);
    let outer_pos = eg.add(
        ENode::new("add", vec![x, pos_zero], Vec::new()),
        Some(meta_of(vec![4, 8])),
    );
    assert_eq!(
        apply_generated_rule(
            &mut eg,
            "add_zero_right",
            outer_pos,
            &subst(vec![("x", x), ("y", pos_zero)])
        ),
        None
    );
}

#[test]
fn transpose_involution_skips_malformed_attrs() {
    let mut eg = EGraph::new();
    let x = leaf(&mut eg, "x", vec![2, 3, 4]);
    let inner = eg.add(
        ENode::new("transpose", vec![x], vec![Attr::Int(0), Attr::Int(1)]),
        Some(meta_of(vec![3, 2, 4])),
    );
    let outer = eg.add(
        ENode::new("transpose", vec![inner], vec![Attr::Int(1)]),
        Some(meta_of(vec![2, 3, 4])),
    );
    assert_eq!(
        apply_generated_rule(
            &mut eg,
            "transpose_involution",
            outer,
            &subst(vec![("x", x)])
        ),
        None
    );
}

#[test]
fn transpose_involution_fires_on_matching_axes() {
    let mut eg = EGraph::new();
    let x = leaf(&mut eg, "x", vec![2, 3, 4]);
    let inner = eg.add(
        ENode::new("transpose", vec![x], vec![Attr::Int(0), Attr::Int(1)]),
        Some(meta_of(vec![3, 2, 4])),
    );
    let outer = eg.add(
        ENode::new("transpose", vec![inner], vec![Attr::Int(1), Attr::Int(0)]),
        Some(meta_of(vec![2, 3, 4])),
    );
    assert_eq!(
        apply_generated_rule(
            &mut eg,
            "transpose_involution",
            outer,
            &subst(vec![("x", x)])
        ),
        Some(x)
    );
}

#[test]
fn permute_composition_skips_missing_attrs() {
    let mut eg = EGraph::new();
    let x = leaf(&mut eg, "x", vec![2, 3, 4]);
    let inner = eg.add(
        ENode::new(
            "permute",
            vec![x],
            vec![Attr::Tuple(vec![Attr::Int(1), Attr::Int(0), Attr::Int(2)])],
        ),
        Some(meta_of(vec![3, 2, 4])),
    );
    let outer = eg.add(
        ENode::new("permute", vec![inner], Vec::new()),
        Some(meta_of(vec![2, 3, 4])),
    );
    assert_eq!(
        apply_generated_rule(
            &mut eg,
            "permute_composition",
            outer,
            &subst(vec![("x", x)])
        ),
        None
    );
}

#[test]
fn reshape_collapse_skips_missing_outer_attr() {
    let mut eg = EGraph::new();
    let x = leaf(&mut eg, "x", vec![4, 8]);
    let inner = eg.add(
        ENode::new(
            "reshape",
            vec![x],
            vec![Attr::Tuple(vec![Attr::Int(2), Attr::Int(16)])],
        ),
        Some(meta_of(vec![2, 16])),
    );
    let outer = eg.add(
        ENode::new("reshape", vec![inner], Vec::new()),
        Some(meta_of(vec![32])),
    );
    assert_eq!(
        apply_generated_rule(&mut eg, "reshape_collapse", outer, &subst(vec![("x", x)])),
        None
    );
}

#[test]
fn transpose_matmul_duality_constructs_matmul() {
    let mut eg = EGraph::new();
    let x = leaf(&mut eg, "x", vec![4, 8]);
    let y = leaf(&mut eg, "y", vec![8, 16]);
    let mm = eg.add(
        ENode::new("matmul", vec![x, y], Vec::new()),
        Some(meta_of(vec![4, 16])),
    );
    let outer = eg.add(
        ENode::new("transpose", vec![mm], vec![Attr::Int(0), Attr::Int(1)]),
        Some(meta_of(vec![16, 4])),
    );
    let root = apply_generated_rule(
        &mut eg,
        "transpose_matmul_duality",
        outer,
        &subst(vec![("x", x), ("y", y)]),
    )
    .expect("duality fires");
    assert!(eg
        .class(root)
        .expect("result class")
        .nodes
        .iter()
        .any(|node| node.op == "matmul"));
}

#[test]
fn matmul_branch_merge_constructs_merged_weight() {
    let mut eg = EGraph::new();
    let x = leaf(&mut eg, "x", vec![4, 8]);
    let y = leaf(&mut eg, "y", vec![8, 16]);
    let z = leaf(&mut eg, "z", vec![8, 16]);
    let left = eg.add(
        ENode::new("matmul", vec![x, y], Vec::new()),
        Some(meta_of(vec![4, 16])),
    );
    let right = eg.add(
        ENode::new("matmul", vec![x, z], Vec::new()),
        Some(meta_of(vec![4, 16])),
    );
    let outer = eg.add(
        ENode::new("add", vec![left, right], Vec::new()),
        Some(meta_of(vec![4, 16])),
    );
    let root = apply_generated_rule(
        &mut eg,
        "matmul_branch_merge",
        outer,
        &subst(vec![("x", x), ("y", y), ("z", z)]),
    )
    .expect("branch merge fires");
    assert!(eg
        .class(root)
        .expect("result class")
        .nodes
        .iter()
        .any(|node| node.op == "matmul"));
}
