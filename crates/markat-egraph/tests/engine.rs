//! Unit tests mirroring the pure-Python e-graph engine tests.

use markat_egraph_rs::egraph::{Attr, ClassMeta, Dim, EGraph, ENode};
use markat_egraph_rs::ematching::{ematch, Pattern};
use markat_egraph_rs::rules::{
    apply_layout_node, apply_rule, canonical_slot_class, class_layout, is_native_rule, pattern_for,
    LAYOUT_OPS, RULE_NAMES,
};
use markat_egraph_rs::saturation::saturate;
use markat_egraph_rs::slots::{Layout, SymDim};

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

fn apply(eg: &mut EGraph, name: &str) -> Vec<String> {
    saturate(eg, &[name.to_string()], 3, 2500)
}

fn names() -> Vec<String> {
    RULE_NAMES.iter().map(|name| (*name).to_string()).collect()
}

fn node_ops(eg: &mut EGraph, cid: usize) -> Vec<String> {
    let root = eg.find(cid);
    eg.class(root)
        .map(|class| class.nodes.iter().map(|node| node.op.clone()).collect())
        .unwrap_or_default()
}

#[test]
fn add_existing_node_without_meta_keeps_class() {
    let mut eg = EGraph::new();
    let node = ENode::new("leaf", Vec::new(), vec![Attr::Str("x".into())]);
    let first = eg.add(node.clone(), Some(meta(&[2, 2], false)));
    let second = eg.add(node, None);
    assert_eq!(first, second);
    assert_eq!(eg.num_nodes(), 1);
}

#[test]
fn merge_same_class_is_an_identity() {
    let mut eg = EGraph::new();
    let x = leaf(&mut eg, "x", &[2, 2], false);
    assert_eq!(eg.merge(x, x), x);
    assert_eq!(eg.find(x), x);
}

#[test]
fn rebuild_merges_congruent_parents() {
    let mut eg = EGraph::new();
    let x = leaf(&mut eg, "x", &[2, 2], false);
    let y = leaf(&mut eg, "y", &[2, 2], false);
    let z = leaf(&mut eg, "z", &[2, 2], false);
    let left = eg.add(
        ENode::new("add", vec![x, z], Vec::new()),
        Some(meta(&[2, 2], false)),
    );
    let right = eg.add(
        ENode::new("add", vec![y, z], Vec::new()),
        Some(meta(&[2, 2], false)),
    );
    assert_ne!(eg.find(left), eg.find(right));
    eg.merge(x, y);
    eg.rebuild();
    assert_eq!(eg.find(left), eg.find(right));
}

#[test]
fn rebuild_restores_constness_after_merges() {
    let mut eg = EGraph::new();
    let x = leaf(&mut eg, "x", &[2, 2], false);
    let y = leaf(&mut eg, "y", &[2, 2], false);
    let add = eg.add(
        ENode::new("add", vec![x, y], Vec::new()),
        Some(meta(&[2, 2], false)),
    );
    assert!(!eg.meta(add).is_const);
    let cx = leaf(&mut eg, "cx", &[2, 2], true);
    let cy = leaf(&mut eg, "cy", &[2, 2], true);
    eg.merge(x, cx);
    eg.merge(y, cy);
    eg.rebuild();
    assert!(eg.meta(add).is_const);
}

fn typed_meta(shape_values: &[i64], dtype: &str) -> ClassMeta {
    ClassMeta {
        shape: shape(shape_values),
        dtype: Some(dtype.to_string()),
        is_const: false,
        scalar_val: None,
        const_bounds: None,
        interval: None,
        conflict: None,
        contiguity: None,
        fanout: 0,
        error_bound: None,
    }
}

#[test]
fn dtype_conflict_poisons_merged_class() {
    // MKT-1381: merging float32 and int64 classes records the conflict
    // instead of silently discarding one dtype (first-wins pre-fix).
    let mut eg = EGraph::new();
    let a = eg.add(
        ENode::new("leaf", Vec::new(), vec![Attr::Str("fa".into())]),
        Some(typed_meta(&[4], "torch.float32")),
    );
    let b = eg.add(
        ENode::new("leaf", Vec::new(), vec![Attr::Str("ib".into())]),
        Some(typed_meta(&[4], "torch.int64")),
    );
    eg.merge(a, b);
    let conflict = eg.meta(a).conflict.clone().expect("dtype conflict");
    assert!(conflict.contains("dtype"), "{conflict}");
    assert!(conflict.contains("float32"), "{conflict}");
    assert!(conflict.contains("int64"), "{conflict}");
    // The stored dtype stays first-wins for downstream rules, and the
    // poison is monotone through later merges and rebuilds.
    assert_eq!(eg.meta(a).dtype.as_deref(), Some("torch.float32"));
    let c = eg.add(
        ENode::new("leaf", Vec::new(), vec![Attr::Str("fc".into())]),
        Some(typed_meta(&[4], "torch.float32")),
    );
    eg.merge(a, c);
    eg.rebuild();
    assert_eq!(eg.meta(a).conflict.as_deref(), Some(conflict.as_str()));
}

#[test]
fn shape_conflict_poisons_and_propagates_through_rebuild() {
    let mut eg = EGraph::new();
    let a = leaf(&mut eg, "a", &[2, 3], false);
    let b = eg.add(
        ENode::new("leaf", Vec::new(), vec![Attr::Str("b".into())]),
        Some(typed_meta(&[4, 3], "torch.float32")),
    );
    let pa = eg.add(
        ENode::new("neg", vec![a], Vec::new()),
        Some(meta(&[2, 3], false)),
    );
    let pb = eg.add(
        ENode::new("neg", vec![b], Vec::new()),
        Some(typed_meta(&[4, 3], "torch.float32")),
    );
    eg.merge(a, b);
    eg.rebuild();
    assert_eq!(eg.find(pa), eg.find(pb));
    let conflict = eg.meta(a).conflict.clone().expect("shape conflict");
    assert!(conflict.contains("shape"), "{conflict}");
    assert!(conflict.contains("(2, 3)"), "{conflict}");
    assert!(conflict.contains("(4, 3)"), "{conflict}");
    // Congruence merged the parents; the poison reached them too.
    assert!(eg.meta(pa).conflict.is_some());
}

#[test]
fn single_kind_conflict_reasons_are_byte_identical() {
    // MKT-1397 boundary pin: single-kind reason formats are unchanged.
    let mut eg = EGraph::new();
    let a = eg.add(
        ENode::new("leaf", Vec::new(), vec![Attr::Str("da".into())]),
        Some(typed_meta(&[4], "torch.float32")),
    );
    let b = eg.add(
        ENode::new("leaf", Vec::new(), vec![Attr::Str("db".into())]),
        Some(typed_meta(&[4], "torch.int64")),
    );
    eg.merge(a, b);
    assert_eq!(
        eg.meta(a).conflict.as_deref(),
        Some("dtype conflict: torch.float32 vs torch.int64")
    );
    let c = eg.add(
        ENode::new("leaf", Vec::new(), vec![Attr::Str("dc".into())]),
        Some(typed_meta(&[2, 3], "torch.float32")),
    );
    let d = eg.add(
        ENode::new("leaf", Vec::new(), vec![Attr::Str("dd".into())]),
        Some(typed_meta(&[4, 3], "torch.float32")),
    );
    eg.merge(c, d);
    assert_eq!(
        eg.meta(c).conflict.as_deref(),
        Some("shape conflict: (2, 3) vs (4, 3)")
    );
}

#[test]
fn double_conflict_dtype_dominates_shape() {
    // MKT-1397: a merge conflicting on BOTH shape and dtype records the
    // dtype reason; pre-fix the shape check ran first and masked it.
    let typed_leaf = |eg: &mut EGraph, name: &str, dims: &[i64], dtype: &str| {
        eg.add(
            ENode::new("leaf", Vec::new(), vec![Attr::Str(name.into())]),
            Some(typed_meta(dims, dtype)),
        )
    };
    let mut eg = EGraph::new();
    let a = typed_leaf(&mut eg, "da", &[2, 3], "torch.float32");
    let b = typed_leaf(&mut eg, "ib", &[4, 3], "torch.int64");
    eg.merge(a, b);
    assert_eq!(
        eg.meta(a).conflict.as_deref(),
        Some("dtype conflict: torch.float32 vs torch.int64")
    );
    // Stored values stay first-wins.
    assert_eq!(eg.meta(a).shape, shape(&[2, 3]));
    assert_eq!(eg.meta(a).dtype.as_deref(), Some("torch.float32"));
    // Reverse merge order still records the dtype reason.
    let mut eg = EGraph::new();
    let c = typed_leaf(&mut eg, "dc", &[4, 3], "torch.int64");
    let d = typed_leaf(&mut eg, "fd", &[2, 3], "torch.float32");
    eg.merge(c, d);
    assert_eq!(
        eg.meta(c).conflict.as_deref(),
        Some("dtype conflict: torch.int64 vs torch.float32")
    );
}

#[test]
fn double_conflict_sequential_and_inherited_dtype_dominates() {
    let typed_leaf = |eg: &mut EGraph, name: &str, dims: &[i64], dtype: &str| {
        eg.add(
            ENode::new("leaf", Vec::new(), vec![Attr::Str(name.into())]),
            Some(typed_meta(dims, dtype)),
        )
    };
    // Shape poison first, then a dtype conflict upgrades the reason.
    let mut eg = EGraph::new();
    let a = typed_leaf(&mut eg, "sa", &[2, 3], "torch.float32");
    let b = typed_leaf(&mut eg, "sb", &[4, 3], "torch.float32");
    eg.merge(a, b);
    assert_eq!(
        eg.meta(a).conflict.as_deref(),
        Some("shape conflict: (2, 3) vs (4, 3)")
    );
    let c = typed_leaf(&mut eg, "sc", &[2, 3], "torch.int64");
    eg.merge(a, c);
    assert_eq!(
        eg.meta(a).conflict.as_deref(),
        Some("dtype conflict: torch.float32 vs torch.int64")
    );
    // Dtype poison first, then a shape conflict keeps the dtype reason.
    let mut eg = EGraph::new();
    let x = typed_leaf(&mut eg, "xa", &[2, 3], "torch.float32");
    let y = typed_leaf(&mut eg, "yb", &[2, 3], "torch.int64");
    eg.merge(x, y);
    let z = typed_leaf(&mut eg, "za", &[4, 3], "torch.float32");
    eg.merge(x, z);
    assert_eq!(
        eg.meta(x).conflict.as_deref(),
        Some("dtype conflict: torch.float32 vs torch.int64")
    );
    // Inherited: shape-poisoned class merged with dtype-poisoned class
    // (concrete values agreeing) records the dtype reason, both orders.
    for shape_first in [true, false] {
        let mut eg = EGraph::new();
        let sa = typed_leaf(&mut eg, "sa", &[2, 3], "torch.float32");
        let sb = typed_leaf(&mut eg, "sb", &[4, 3], "torch.float32");
        eg.merge(sa, sb);
        let da = typed_leaf(&mut eg, "da", &[2, 3], "torch.float32");
        let db = typed_leaf(&mut eg, "db", &[2, 3], "torch.int64");
        eg.merge(da, db);
        if shape_first {
            eg.merge(sa, da);
        } else {
            eg.merge(da, sa);
        }
        assert_eq!(
            eg.meta(sa).conflict.as_deref(),
            Some("dtype conflict: torch.float32 vs torch.int64"),
            "shape_first={shape_first}"
        );
    }
}

#[test]
fn benign_joins_stay_clean() {
    let mut eg = EGraph::new();
    let unknown = eg.add(
        ENode::new("leaf", Vec::new(), vec![Attr::Str("u".into())]),
        Some(ClassMeta::default()),
    );
    let concrete = eg.add(
        ENode::new("leaf", Vec::new(), vec![Attr::Str("c".into())]),
        Some(typed_meta(&[4], "torch.float32")),
    );
    eg.merge(unknown, concrete);
    assert!(eg.meta(unknown).conflict.is_none());
    assert_eq!(eg.meta(unknown).dtype.as_deref(), Some("torch.float32"));
    assert_eq!(eg.meta(unknown).shape, shape(&[4]));
    let same = eg.add(
        ENode::new("leaf", Vec::new(), vec![Attr::Str("s".into())]),
        Some(typed_meta(&[4], "torch.float32")),
    );
    eg.merge(unknown, same);
    assert!(eg.meta(unknown).conflict.is_none());
}

#[test]
fn ematch_checks_repeated_variables_and_unknown_patterns() {
    let mut eg = EGraph::new();
    let a = leaf(&mut eg, "a", &[2, 2], false);
    let b = leaf(&mut eg, "b", &[2, 2], false);
    eg.add(
        ENode::new("sub", vec![a, a], Vec::new()),
        Some(meta(&[2, 2], false)),
    );
    eg.add(
        ENode::new("sub", vec![a, b], Vec::new()),
        Some(meta(&[2, 2], false)),
    );

    let pattern = pattern_for("sub_self").unwrap();
    let matches = ematch(&mut eg, &pattern);
    assert_eq!(matches.len(), 1);

    let variable = Pattern::var("v");
    assert_eq!(ematch(&mut eg, &variable).len(), eg.num_classes());

    let missing = Pattern::op("not-an-op", Vec::new());
    assert!(ematch(&mut eg, &missing).is_empty());
}

#[test]
fn double_neg_and_contiguous_collapse() {
    let mut eg = EGraph::new();
    let x = leaf(&mut eg, "x", &[4, 8], false);
    let inner = eg.add(
        ENode::new("neg", vec![x], Vec::new()),
        Some(meta(&[4, 8], false)),
    );
    let outer = eg.add(
        ENode::new("neg", vec![inner], Vec::new()),
        Some(meta(&[4, 8], false)),
    );
    eg.add(
        ENode::new("contiguous", vec![x], Vec::new()),
        Some(meta(&[4, 8], false)),
    );
    let mut triggered = saturate(&mut eg, &["double_neg".into()], 3, 2500);
    triggered.extend(saturate(&mut eg, &["redundant_contiguous".into()], 3, 2500));
    assert!(triggered.contains(&"double_neg".to_string()));
    assert_eq!(eg.find(outer), eg.find(x));
}

#[test]
fn div_const_becomes_mul_reciprocal() {
    let mut eg = EGraph::new();
    let x = leaf(&mut eg, "x", &[4, 8], false);
    let c = scalar(&mut eg, 2.0);
    let div = eg.add(
        ENode::new("div", vec![x, c], Vec::new()),
        Some(meta(&[4, 8], false)),
    );
    assert_eq!(
        apply(&mut eg, "div_const_to_mul_recip"),
        vec!["div_const_to_mul_recip"]
    );
    let ops = node_ops(&mut eg, div);
    assert!(ops.contains(&"mul".to_string()));
}

#[test]
fn div_by_zero_is_rejected() {
    let mut eg = EGraph::new();
    let x = leaf(&mut eg, "x", &[4, 8], false);
    let zero = scalar(&mut eg, 0.0);
    eg.add(
        ENode::new("div", vec![x, zero], Vec::new()),
        Some(meta(&[4, 8], false)),
    );
    assert!(apply(&mut eg, "div_const_to_mul_recip").is_empty());
}

#[test]
fn per_channel_scale_absorption_reshares_scale() {
    let mut eg = EGraph::new();
    let x = leaf(&mut eg, "x", &[4, 8], false);
    // Ordinary bounded constants (MKT-1331): scale*weight cannot overflow.
    let scale = eg.add(
        ENode::new("leaf", Vec::new(), vec![Attr::Str("scale".to_string())]),
        Some(ClassMeta {
            conflict: None,
            shape: shape(&[8]),
            dtype: Some("torch.float32".to_string()),
            is_const: true,
            scalar_val: None,
            const_bounds: Some((2.0, 2.0, false)),
            interval: None,
            contiguity: None,
            fanout: 0,
            error_bound: None,
        }),
    );
    let weight = eg.add(
        ENode::new("leaf", Vec::new(), vec![Attr::Str("w".to_string())]),
        Some(ClassMeta {
            conflict: None,
            shape: shape(&[8, 16]),
            dtype: Some("torch.float32".to_string()),
            is_const: true,
            scalar_val: None,
            const_bounds: Some((0.5, 0.25, false)),
            interval: None,
            contiguity: None,
            fanout: 0,
            error_bound: None,
        }),
    );
    let scaled = eg.add(
        ENode::new("mul", vec![x, scale], Vec::new()),
        Some(meta(&[4, 8], false)),
    );
    let mm = eg.add(
        ENode::new("matmul", vec![scaled, weight], Vec::new()),
        Some(meta(&[4, 16], false)),
    );
    assert_eq!(
        apply(&mut eg, "absorb_scale_into_matmul"),
        vec!["absorb_scale_into_matmul"]
    );
    let ops = node_ops(&mut eg, mm);
    assert!(ops.contains(&"matmul".to_string()));
}

#[test]
fn matmul_associativity_both_directions() {
    let mut eg = EGraph::new();
    let x = leaf(&mut eg, "x", &[4, 8], false);
    let y = leaf(&mut eg, "y", &[8, 16], true);
    let z = leaf(&mut eg, "z", &[16, 32], true);
    let inner = eg.add(
        ENode::new("matmul", vec![x, y], Vec::new()),
        Some(meta(&[4, 16], false)),
    );
    let outer = eg.add(
        ENode::new("matmul", vec![inner, z], Vec::new()),
        Some(meta(&[4, 32], false)),
    );
    assert_eq!(
        apply(&mut eg, "matmul_assoc_right"),
        vec!["matmul_assoc_right"]
    );
    assert!(node_ops(&mut eg, outer).contains(&"matmul".to_string()));

    let mut eg2 = EGraph::new();
    let x2 = leaf(&mut eg2, "x", &[4, 8], false);
    let y2 = leaf(&mut eg2, "y", &[8, 16], true);
    let z2 = leaf(&mut eg2, "z", &[16, 32], true);
    let inner2 = eg2.add(
        ENode::new("matmul", vec![y2, z2], Vec::new()),
        Some(meta(&[8, 32], true)),
    );
    let outer2 = eg2.add(
        ENode::new("matmul", vec![x2, inner2], Vec::new()),
        Some(meta(&[4, 32], false)),
    );
    assert_eq!(
        apply(&mut eg2, "matmul_assoc_left"),
        vec!["matmul_assoc_left"]
    );
    assert!(node_ops(&mut eg2, outer2).contains(&"matmul".to_string()));
}

#[test]
fn matmul_associativity_rejects_unknown_shapes() {
    let mut eg = EGraph::new();
    let x = leaf(&mut eg, "x", &[4, 8], false);
    let y = eg.add(
        ENode::new("leaf", Vec::new(), vec![Attr::Str("y".into())]),
        Some(ClassMeta::default()),
    );
    let z = leaf(&mut eg, "z", &[16, 32], true);
    let inner = eg.add(
        ENode::new("matmul", vec![x, y], Vec::new()),
        Some(meta(&[4, 16], false)),
    );
    eg.add(
        ENode::new("matmul", vec![inner, z], Vec::new()),
        Some(meta(&[4, 32], false)),
    );
    assert!(apply(&mut eg, "matmul_assoc_right").is_empty());

    let mut unknown_left = EGraph::new();
    let x2 = eg_add_unknown_shape(&mut unknown_left, "x2");
    let y2 = leaf(&mut unknown_left, "y2", &[8, 16], true);
    let z2 = leaf(&mut unknown_left, "z2", &[16, 32], true);
    let inner2 = unknown_left.add(
        ENode::new("matmul", vec![x2, y2], Vec::new()),
        Some(ClassMeta::default()),
    );
    unknown_left.add(
        ENode::new("matmul", vec![inner2, z2], Vec::new()),
        Some(ClassMeta::default()),
    );
    assert!(apply(&mut unknown_left, "matmul_assoc_right").is_empty());
}

#[test]
fn batched_matmul_associativity() {
    // MKT-1352: equal batch prefixes on every operand, both directions.
    let mut eg = EGraph::new();
    let x = leaf(&mut eg, "x", &[2, 3, 4, 8], false);
    let a = leaf(&mut eg, "a", &[2, 3, 8, 16], true);
    let b = leaf(&mut eg, "b", &[2, 3, 16, 32], true);
    let inner = eg.add(
        ENode::new("matmul", vec![x, a], Vec::new()),
        Some(meta(&[2, 3, 4, 16], false)),
    );
    let outer = eg.add(
        ENode::new("matmul", vec![inner, b], Vec::new()),
        Some(meta(&[2, 3, 4, 32], false)),
    );
    assert_eq!(
        apply(&mut eg, "matmul_assoc_right"),
        vec!["matmul_assoc_right"]
    );
    assert!(node_ops(&mut eg, outer).contains(&"matmul".to_string()));

    let mut eg2 = EGraph::new();
    let x2 = leaf(&mut eg2, "x", &[2, 3, 4, 8], false);
    let a2 = leaf(&mut eg2, "a", &[2, 3, 8, 16], true);
    let b2 = leaf(&mut eg2, "b", &[2, 3, 16, 32], true);
    let inner2 = eg2.add(
        ENode::new("matmul", vec![a2, b2], Vec::new()),
        Some(meta(&[2, 3, 8, 32], true)),
    );
    let outer2 = eg2.add(
        ENode::new("matmul", vec![x2, inner2], Vec::new()),
        Some(meta(&[2, 3, 4, 32], false)),
    );
    assert_eq!(
        apply(&mut eg2, "matmul_assoc_left"),
        vec!["matmul_assoc_left"]
    );
    assert!(node_ops(&mut eg2, outer2).contains(&"matmul".to_string()));

    // Unequal batch prefix declines.
    let mut uneven = EGraph::new();
    let x3 = leaf(&mut uneven, "x", &[2, 3, 4, 8], false);
    let a3 = leaf(&mut uneven, "a", &[1, 3, 8, 16], true);
    let b3 = leaf(&mut uneven, "b", &[2, 3, 16, 32], true);
    let inner3 = uneven.add(
        ENode::new("matmul", vec![x3, a3], Vec::new()),
        Some(meta(&[2, 3, 4, 16], false)),
    );
    uneven.add(
        ENode::new("matmul", vec![inner3, b3], Vec::new()),
        Some(meta(&[2, 3, 4, 32], false)),
    );
    assert!(apply(&mut uneven, "matmul_assoc_right").is_empty());

    // Symbolic batch extent is not concrete and declines.
    let mut symbolic = EGraph::new();
    let x4 = leaf(&mut symbolic, "x", &[2, 3, 4, 8], false);
    let a4 = symbolic.add(
        ENode::new("leaf", Vec::new(), vec![Attr::Str("a".into())]),
        Some(ClassMeta {
            conflict: None,
            shape: Some(vec![
                Dim::Other("B".into()),
                Dim::Int(3),
                Dim::Int(8),
                Dim::Int(16),
            ]),
            dtype: Some("torch.float32".to_string()),
            is_const: true,
            scalar_val: None,
            const_bounds: None,
            interval: None,
            contiguity: None,
            fanout: 0,
            error_bound: None,
        }),
    );
    let b4 = leaf(&mut symbolic, "b", &[2, 3, 16, 32], true);
    let inner4 = symbolic.add(
        ENode::new("matmul", vec![x4, a4], Vec::new()),
        Some(meta(&[2, 3, 4, 16], false)),
    );
    symbolic.add(
        ENode::new("matmul", vec![inner4, b4], Vec::new()),
        Some(meta(&[2, 3, 4, 32], false)),
    );
    assert!(apply(&mut symbolic, "matmul_assoc_right").is_empty());
}

#[test]
fn branch_merges_and_shape_guards() {
    let mut eg = EGraph::new();
    let x = leaf(&mut eg, "x", &[4, 8], false);
    let a = leaf(&mut eg, "a", &[8, 16], true);
    let b = leaf(&mut eg, "b", &[8, 16], true);
    let bias = leaf(&mut eg, "bias", &[16], true);
    let m1 = eg.add(
        ENode::new("matmul", vec![x, a], Vec::new()),
        Some(meta(&[4, 16], false)),
    );
    let affine = eg.add(
        ENode::new("add", vec![m1, bias], Vec::new()),
        Some(meta(&[4, 16], false)),
    );
    let m2 = eg.add(
        ENode::new("matmul", vec![x, b], Vec::new()),
        Some(meta(&[4, 16], false)),
    );
    let merged = eg.add(
        ENode::new("add", vec![affine, m2], Vec::new()),
        Some(meta(&[4, 16], false)),
    );
    assert_eq!(
        apply(&mut eg, "affine_branch_lora_merge"),
        vec!["affine_branch_lora_merge"]
    );
    assert!(node_ops(&mut eg, merged).contains(&"add".to_string()));

    let mut bad = EGraph::new();
    let xb = leaf(&mut bad, "x", &[4, 8], false);
    let ab = leaf(&mut bad, "a", &[8, 16], true);
    let bb = leaf(&mut bad, "b", &[8, 17], true);
    let m1b = bad.add(
        ENode::new("matmul", vec![xb, ab], Vec::new()),
        Some(meta(&[4, 16], false)),
    );
    let m2b = bad.add(
        ENode::new("matmul", vec![xb, bb], Vec::new()),
        Some(meta(&[4, 17], false)),
    );
    bad.add(
        ENode::new("add", vec![m1b, m2b], Vec::new()),
        Some(meta(&[4, 16], false)),
    );
    assert!(apply(&mut bad, "matmul_branch_merge").is_empty());
}

fn bounded_const(eg: &mut EGraph, name: &str, values: &[i64], bounds: (f64, f64, bool)) -> usize {
    eg.add(
        ENode::new("leaf", Vec::new(), vec![Attr::Str(name.to_string())]),
        Some(ClassMeta {
            conflict: None,
            shape: shape(values),
            dtype: Some("torch.float32".to_string()),
            is_const: true,
            scalar_val: None,
            const_bounds: Some(bounds),
            interval: None,
            contiguity: None,
            fanout: 0,
            error_bound: None,
        }),
    )
}

/// MKT-1364: synthesized matmul/add intermediates (assoc `Y @ Z`, affine
/// collapse `A @ B` / `b @ B`, branch merge `A + B`) are refused when their
/// MKT-1331 const_bounds cross the float32 maximum; a bound exactly at the
/// maximum still fires.
#[test]
fn merges_refuse_overflowing_const_intermediates() {
    let huge = (1e20, 1e20, false);
    let mut eg = EGraph::new();
    let x = leaf(&mut eg, "x", &[4, 8], false);
    let y = bounded_const(&mut eg, "y", &[8, 16], huge);
    let z = bounded_const(&mut eg, "z", &[16, 32], huge);
    let inner = eg.add(
        ENode::new("matmul", vec![x, y], Vec::new()),
        Some(meta(&[4, 16], false)),
    );
    eg.add(
        ENode::new("matmul", vec![inner, z], Vec::new()),
        Some(meta(&[4, 32], false)),
    );
    assert!(apply(&mut eg, "matmul_assoc_right").is_empty());

    let mut boundary = EGraph::new();
    let x = leaf(&mut boundary, "x", &[4, 8], false);
    let y = bounded_const(&mut boundary, "y", &[8, 16], (2.0, 2.0, false));
    let z_max = 3.4028234663852886e38 / 32.0;
    let z = bounded_const(&mut boundary, "z", &[16, 32], (z_max, z_max, false));
    let inner = boundary.add(
        ENode::new("matmul", vec![x, y], Vec::new()),
        Some(meta(&[4, 16], false)),
    );
    boundary.add(
        ENode::new("matmul", vec![inner, z], Vec::new()),
        Some(meta(&[4, 32], false)),
    );
    assert_eq!(
        apply(&mut boundary, "matmul_assoc_right"),
        vec!["matmul_assoc_right"]
    );

    let mut branches = EGraph::new();
    let x = leaf(&mut branches, "x", &[4, 8], false);
    let a = bounded_const(&mut branches, "a", &[8, 16], (2e38, 2e38, false));
    let b = bounded_const(&mut branches, "b", &[8, 16], (2e38, 2e38, false));
    let m1 = branches.add(
        ENode::new("matmul", vec![x, a], Vec::new()),
        Some(meta(&[4, 16], false)),
    );
    let m2 = branches.add(
        ENode::new("matmul", vec![x, b], Vec::new()),
        Some(meta(&[4, 16], false)),
    );
    branches.add(
        ENode::new("add", vec![m1, m2], Vec::new()),
        Some(meta(&[4, 16], false)),
    );
    assert!(apply(&mut branches, "matmul_branch_merge").is_empty());

    // Affine collapse: only the b @ B intermediate overflows (A @ B bound = 16).
    let mut collapse = EGraph::new();
    let x = leaf(&mut collapse, "x", &[4, 8], false);
    let a = bounded_const(&mut collapse, "a", &[8, 16], (1e-20, 1e-20, false));
    let b = bounded_const(&mut collapse, "b", &[16, 32], huge);
    let bias = bounded_const(&mut collapse, "bias", &[16], huge);
    let inner = collapse.add(
        ENode::new("matmul", vec![x, a], Vec::new()),
        Some(meta(&[4, 16], false)),
    );
    let affine = collapse.add(
        ENode::new("add", vec![inner, bias], Vec::new()),
        Some(meta(&[4, 16], false)),
    );
    collapse.add(
        ENode::new("matmul", vec![affine, b], Vec::new()),
        Some(meta(&[4, 32], false)),
    );
    assert!(apply(&mut collapse, "affine_matmul_collapse").is_empty());
}

#[test]
fn transpose_involution_positive_and_negative_dims() {
    for dims in [(1i64, 2i64), (-1, -2)] {
        let mut eg = EGraph::new();
        let x = leaf(&mut eg, "x", &[2, 3, 4], false);
        let inner = eg.add(
            ENode::new(
                "transpose",
                vec![x],
                vec![Attr::Int(dims.0), Attr::Int(dims.1)],
            ),
            Some(meta(&[2, 4, 3], false)),
        );
        let outer = eg.add(
            ENode::new(
                "transpose",
                vec![inner],
                vec![Attr::Int(dims.0), Attr::Int(dims.1)],
            ),
            Some(meta(&[2, 3, 4], false)),
        );
        assert_eq!(
            apply(&mut eg, "transpose_involution"),
            vec!["transpose_involution"]
        );
        assert_eq!(eg.find(outer), eg.find(x));
    }
}

#[test]
fn permute_and_reshape_composition() {
    let mut eg = EGraph::new();
    let x = leaf(&mut eg, "x", &[2, 3, 4], false);
    let inner = eg.add(
        ENode::new(
            "permute",
            vec![x],
            vec![Attr::Tuple(vec![Attr::Int(1), Attr::Int(0), Attr::Int(2)])],
        ),
        Some(meta(&[3, 2, 4], false)),
    );
    let outer = eg.add(
        ENode::new(
            "permute",
            vec![inner],
            vec![Attr::Tuple(vec![Attr::Int(1), Attr::Int(2), Attr::Int(0)])],
        ),
        Some(meta(&[2, 4, 3], false)),
    );
    assert_eq!(
        apply(&mut eg, "permute_composition"),
        vec!["permute_composition"]
    );
    let outer_root = eg.find(outer);
    let class = eg.class(outer_root).unwrap();
    assert!(class.nodes.iter().any(|node| {
        node.op == "permute"
            && node.attrs == vec![Attr::Tuple(vec![Attr::Int(0), Attr::Int(2), Attr::Int(1)])]
    }));

    let mut eg2 = EGraph::new();
    let y = leaf(&mut eg2, "y", &[4, 8], false);
    let r1 = eg2.add(
        ENode::new(
            "reshape",
            vec![y],
            vec![Attr::Tuple(vec![Attr::Int(2), Attr::Int(16)])],
        ),
        Some(meta(&[2, 16], false)),
    );
    let r2 = eg2.add(
        ENode::new(
            "reshape",
            vec![r1],
            vec![Attr::Tuple(vec![Attr::Int(4), Attr::Int(8)])],
        ),
        Some(meta(&[4, 8], false)),
    );
    assert_eq!(
        apply(&mut eg2, "reshape_collapse"),
        vec!["reshape_collapse"]
    );
    assert_eq!(eg2.find(r2), eg2.find(y));
}

#[test]
fn malformed_permute_attributes_are_skipped_not_raised() {
    // The reference engine indexes `outer.attrs[0]` and raises IndexError for
    // this graph. The crate-level divergence note promises that the native
    // rule skips the malformed node and keeps saturating instead.
    let mut eg = EGraph::new();
    let x = leaf(&mut eg, "x", &[2, 3], false);
    let inner = eg.add(
        ENode::new(
            "permute",
            vec![x],
            vec![Attr::Tuple(vec![Attr::Int(1), Attr::Int(0)])],
        ),
        Some(meta(&[3, 2], false)),
    );
    let outer = eg.add(
        ENode::new("permute", vec![inner], Vec::new()),
        Some(meta(&[3, 2], false)),
    );

    let pattern = pattern_for("permute_composition").unwrap();
    let matches = ematch(&mut eg, &pattern);
    assert_eq!(matches.len(), 1);
    let (cid, subst) = &matches[0];
    assert!(apply_rule(&mut eg, "permute_composition", *cid, subst).is_none());
    assert!(apply(&mut eg, "permute_composition").is_empty());
    assert_eq!(eg.find(outer), outer);
}

#[test]
fn reshape_identity_and_guard() {
    let mut eg = EGraph::new();
    let x = leaf(&mut eg, "x", &[4, 8], false);
    let r = eg.add(
        ENode::new(
            "reshape",
            vec![x],
            vec![Attr::Tuple(vec![Attr::Int(4), Attr::Int(8)])],
        ),
        Some(meta(&[4, 8], false)),
    );
    assert_eq!(apply(&mut eg, "reshape_identity"), vec!["reshape_identity"]);
    assert_eq!(eg.find(r), eg.find(x));

    let mut bad = EGraph::new();
    let y = eg_add_unknown_shape(&mut bad, "y");
    bad.add(
        ENode::new(
            "reshape",
            vec![y],
            vec![Attr::Tuple(vec![Attr::Int(4), Attr::Int(8)])],
        ),
        Some(ClassMeta::default()),
    );
    assert!(apply(&mut bad, "reshape_identity").is_empty());
}

fn eg_add_unknown_shape(eg: &mut EGraph, name: &str) -> usize {
    eg.add(
        ENode::new("leaf", Vec::new(), vec![Attr::Str(name.to_string())]),
        Some(ClassMeta::default()),
    )
}

#[test]
fn transpose_matmul_duality() {
    let mut eg = EGraph::new();
    let x = leaf(&mut eg, "x", &[4, 8], false);
    let y = leaf(&mut eg, "y", &[8, 16], false);
    let mm = eg.add(
        ENode::new("matmul", vec![x, y], Vec::new()),
        Some(meta(&[4, 16], false)),
    );
    let tr = eg.add(
        ENode::new("transpose", vec![mm], vec![Attr::Int(0), Attr::Int(1)]),
        Some(meta(&[16, 4], false)),
    );
    assert_eq!(
        apply(&mut eg, "transpose_matmul_duality"),
        vec!["transpose_matmul_duality"]
    );
    assert!(node_ops(&mut eg, tr).contains(&"matmul".to_string()));
}

#[test]
fn batched_transpose_matmul_duality() {
    // MKT-1352: rank-4 operands with equal batch prefixes, last-two transpose.
    let mut eg = EGraph::new();
    let x = leaf(&mut eg, "x", &[2, 3, 4, 8], false);
    let y = leaf(&mut eg, "y", &[2, 3, 8, 16], false);
    let mm = eg.add(
        ENode::new("matmul", vec![x, y], Vec::new()),
        Some(meta(&[2, 3, 4, 16], false)),
    );
    let tr = eg.add(
        ENode::new("transpose", vec![mm], vec![Attr::Int(-2), Attr::Int(-1)]),
        Some(meta(&[2, 3, 16, 4], false)),
    );
    assert_eq!(
        apply(&mut eg, "transpose_matmul_duality"),
        vec!["transpose_matmul_duality"]
    );
    assert!(node_ops(&mut eg, tr).contains(&"matmul".to_string()));

    // Wrong axes (batch dims) decline.
    let mut bad = EGraph::new();
    let x2 = leaf(&mut bad, "x", &[2, 3, 4, 8], false);
    let y2 = leaf(&mut bad, "y", &[2, 3, 8, 16], false);
    let mm2 = bad.add(
        ENode::new("matmul", vec![x2, y2], Vec::new()),
        Some(meta(&[2, 3, 4, 16], false)),
    );
    bad.add(
        ENode::new("transpose", vec![mm2], vec![Attr::Int(0), Attr::Int(1)]),
        Some(meta(&[3, 2, 4, 16], false)),
    );
    assert!(apply(&mut bad, "transpose_matmul_duality").is_empty());

    // Unequal (broadcastable) batch prefix declines.
    let mut uneven = EGraph::new();
    let x3 = leaf(&mut uneven, "x", &[2, 3, 4, 8], false);
    let y3 = leaf(&mut uneven, "y", &[1, 3, 8, 16], false);
    let mm3 = uneven.add(
        ENode::new("matmul", vec![x3, y3], Vec::new()),
        Some(meta(&[2, 3, 4, 16], false)),
    );
    uneven.add(
        ENode::new("transpose", vec![mm3], vec![Attr::Int(-2), Attr::Int(-1)]),
        Some(meta(&[2, 3, 16, 4], false)),
    );
    assert!(apply(&mut uneven, "transpose_matmul_duality").is_empty());
}

#[test]
fn saturate_zero_iterations_and_node_limit() {
    let mut eg = EGraph::new();
    let x = leaf(&mut eg, "x", &[4, 8], false);
    let c = scalar(&mut eg, 2.0);
    eg.add(
        ENode::new("div", vec![x, c], Vec::new()),
        Some(meta(&[4, 8], false)),
    );
    assert!(saturate(&mut eg, &names(), 0, 2500).is_empty());
    assert_eq!(
        saturate(&mut eg, &["div_const_to_mul_recip".into()], 3, 4),
        vec!["div_const_to_mul_recip"]
    );
    assert!(saturate(&mut eg, &names(), 4, 1).is_empty());
}

#[test]
fn full_standard_ruleset_reaches_a_fixpoint() {
    let mut eg = EGraph::new();
    let x = leaf(&mut eg, "x", &[4, 8], false);
    let y = leaf(&mut eg, "y", &[8, 16], true);
    let z = leaf(&mut eg, "z", &[16, 32], true);
    let inner = eg.add(
        ENode::new("matmul", vec![x, y], Vec::new()),
        Some(meta(&[4, 16], false)),
    );
    eg.add(
        ENode::new("matmul", vec![inner, z], Vec::new()),
        Some(meta(&[4, 32], false)),
    );
    // -0.0 is the exact zero addend (MKT-1306); +0.0 must not fire.
    let zero = scalar(&mut eg, -0.0);
    let one = scalar(&mut eg, 1.0);
    eg.add(
        ENode::new("add", vec![x, zero], Vec::new()),
        Some(meta(&[4, 8], false)),
    );
    eg.add(
        ENode::new("mul", vec![x, one], Vec::new()),
        Some(meta(&[4, 8], false)),
    );
    let triggered = saturate(&mut eg, &names(), 8, 2500);
    assert!(triggered.contains(&"add_zero_right".to_string()));
    assert!(triggered.contains(&"mul_one_right".to_string()));
    assert!(triggered.contains(&"matmul_assoc_right".to_string()));
}

#[test]
fn rebuild_prunes_merged_away_ids_from_the_operator_index() {
    let mut eg = EGraph::new();
    let x = leaf(&mut eg, "x", &[4], false);
    let y = leaf(&mut eg, "y", &[4], false);
    let left = eg.add(
        ENode::new("neg", vec![x], Vec::new()),
        Some(meta(&[4], false)),
    );
    let right = eg.add(
        ENode::new("neg", vec![y], Vec::new()),
        Some(meta(&[4], false)),
    );
    assert_eq!(eg.classes_with_op("neg"), vec![left, right]);

    let survivor = eg.merge(left, right);
    eg.rebuild();

    // The absorbed id is gone; the survivor is indexed for the merged op.
    assert_eq!(eg.classes_with_op("neg"), vec![survivor]);
    let pattern = Pattern::op("neg", vec![Pattern::var("child")]);
    let matches = ematch(&mut eg, &pattern);
    assert_eq!(matches.len(), 2);
    assert!(matches.iter().all(|(cid, _)| *cid == survivor));
}

#[test]
fn nodes_keep_insertion_order_through_merge_and_rebuild() {
    let mut eg = EGraph::new();
    let x = leaf(&mut eg, "x", &[4, 8], false);
    let neg = eg.add(
        ENode::new("neg", vec![x], Vec::new()),
        Some(meta(&[4, 8], false)),
    );
    let contiguous = eg.add(
        ENode::new("contiguous", vec![x], Vec::new()),
        Some(meta(&[4, 8], false)),
    );
    // Equal parent counts keep the first argument as the survivor.
    let survivor = eg.merge(neg, contiguous);
    eg.rebuild();
    assert_eq!(survivor, neg);
    assert_eq!(
        node_ops(&mut eg, survivor),
        vec!["neg".to_string(), "contiguous".to_string()]
    );
}

#[test]
fn rule_metadata_is_snapshotted_at_rule_entry() {
    // A class holding `scalar(1.0)` whose metadata does not yet record the
    // scalar value. Applying the div rule adds a scalar(1.0) node, which
    // hashconses onto this class and merges `scalar_val = 1.0` into it. The
    // rule must compute the reciprocal from the entry snapshot (`None`), not
    // from the metadata its own add just merged.
    let mut eg = EGraph::new();
    let x = leaf(&mut eg, "x", &[4, 8], false);
    let one = eg.add(
        ENode::new("scalar", Vec::new(), vec![Attr::float(1.0)]),
        Some(ClassMeta {
            conflict: None,
            shape: Some(Vec::new()),
            dtype: None,
            is_const: true,
            scalar_val: None,
            const_bounds: Some((1.0, 1.0, false)),
            interval: None,
            contiguity: None,
            fanout: 0,
            error_bound: None,
        }),
    );
    eg.add(
        ENode::new("div", vec![x, one], Vec::new()),
        Some(meta(&[4, 8], false)),
    );
    let pattern = pattern_for("div_const_to_mul_recip").unwrap();
    let matches = ematch(&mut eg, &pattern);
    assert_eq!(matches.len(), 1);
    let (cid, subst) = matches[0].clone();
    let result = apply_rule(&mut eg, "div_const_to_mul_recip", cid, &subst).unwrap();

    assert_eq!(eg.meta(one).scalar_val, Some(1.0));
    let recip_node = eg
        .class(result)
        .and_then(|class| {
            class
                .nodes
                .iter()
                .find(|node| node.op == "mul")
                .and_then(|node| node.args.get(1).copied())
        })
        .expect("the rule adds a mul node over the reciprocal");
    let recip = eg.lookup(&ENode::new("div", vec![one, one], Vec::new()));
    assert_eq!(recip.map(|cid| eg.find(cid)), Some(eg.find(recip_node)));
    assert_eq!(eg.meta(recip_node).scalar_val, None);
}

// -- MKT-205: contraction, concat, slice, and conv rules ---------------------

fn cat_node(eg: &mut EGraph, first: usize, second: usize, dim: i64, values: &[i64]) -> usize {
    eg.add(
        ENode::new("cat", vec![first, second], vec![Attr::Int(dim)]),
        Some(meta(values, false)),
    )
}

#[test]
fn concat_matmul_fuse_and_split_add_both_directions() {
    let mut eg = EGraph::new();
    let x = leaf(&mut eg, "x", &[4, 8], false);
    let y = leaf(&mut eg, "y", &[4, 8], false);
    let wx = leaf(&mut eg, "wx", &[8, 16], true);
    let wy = leaf(&mut eg, "wy", &[8, 16], true);
    let cat_x = cat_node(&mut eg, x, y, 1, &[4, 16]);
    let cat_w = cat_node(&mut eg, wx, wy, 0, &[16, 16]);
    let mm = eg.add(
        ENode::new("matmul", vec![cat_x, cat_w], Vec::new()),
        Some(meta(&[4, 16], false)),
    );
    assert_eq!(
        apply(&mut eg, "concat_matmul_fuse"),
        vec!["concat_matmul_fuse"]
    );
    let ops = node_ops(&mut eg, mm);
    assert!(ops.contains(&"add".to_string()), "{ops:?}");
    assert_eq!(eg.meta(mm).shape, shape(&[4, 16]));

    // The reverse rule fuses two products into one concatenated matmul.
    let a = leaf(&mut eg, "a", &[4, 8], false);
    let b = leaf(&mut eg, "b", &[4, 8], false);
    let wx2 = leaf(&mut eg, "wx2", &[8, 16], true);
    let wy2 = leaf(&mut eg, "wy2", &[8, 16], true);
    let m1 = eg.add(
        ENode::new("matmul", vec![a, wx2], Vec::new()),
        Some(meta(&[4, 16], false)),
    );
    let m2 = eg.add(
        ENode::new("matmul", vec![b, wy2], Vec::new()),
        Some(meta(&[4, 16], false)),
    );
    let sum = eg.add(
        ENode::new("add", vec![m1, m2], Vec::new()),
        Some(meta(&[4, 16], false)),
    );
    assert_eq!(
        apply(&mut eg, "concat_matmul_split"),
        vec!["concat_matmul_split"]
    );
    let ops = node_ops(&mut eg, sum);
    assert!(ops.contains(&"matmul".to_string()), "{ops:?}");
}

#[test]
fn concat_matmul_rules_reject_wrong_axes_and_shapes() {
    let mut eg = EGraph::new();
    let x = leaf(&mut eg, "x", &[4, 8], false);
    let y = leaf(&mut eg, "y", &[4, 8], false);
    let wx = leaf(&mut eg, "wx", &[8, 16], true);
    let wy = leaf(&mut eg, "wy", &[8, 17], true);
    let cat_x = cat_node(&mut eg, x, y, 0, &[8, 8]);
    let cat_w = cat_node(&mut eg, wx, wy, 0, &[16, 16]);
    let mm = eg.add(
        ENode::new("matmul", vec![cat_x, cat_w], Vec::new()),
        Some(meta(&[8, 16], false)),
    );
    assert!(apply(&mut eg, "concat_matmul_fuse").is_empty());
    assert_eq!(node_ops(&mut eg, mm), vec!["matmul".to_string()]);
}

#[test]
fn matmul_concat_fuse_adds_one_matmul_with_a_cat_weight() {
    let mut eg = EGraph::new();
    let x = leaf(&mut eg, "x", &[4, 8], false);
    let w1 = leaf(&mut eg, "w1", &[8, 16], true);
    let w2 = leaf(&mut eg, "w2", &[8, 24], true);
    let m1 = eg.add(
        ENode::new("matmul", vec![x, w1], Vec::new()),
        Some(meta(&[4, 16], false)),
    );
    let m2 = eg.add(
        ENode::new("matmul", vec![x, w2], Vec::new()),
        Some(meta(&[4, 24], false)),
    );
    let cat = cat_node(&mut eg, m1, m2, 1, &[4, 40]);
    assert_eq!(
        apply(&mut eg, "matmul_concat_fuse"),
        vec!["matmul_concat_fuse"]
    );
    let ops = node_ops(&mut eg, cat);
    assert!(ops.contains(&"matmul".to_string()), "{ops:?}");
    assert_eq!(eg.meta(cat).shape, shape(&[4, 40]));
}

#[test]
fn slice_matmul_prunes_only_a_guarded_slice() {
    let mut eg = EGraph::new();
    let x = leaf(&mut eg, "x", &[4, 32], false);
    let w = leaf(&mut eg, "w", &[32, 64], true);
    let mm = eg.add(
        ENode::new("matmul", vec![x, w], Vec::new()),
        Some(meta(&[4, 64], false)),
    );
    let prunable = eg.add(
        ENode::new(
            "slice",
            vec![mm],
            vec![Attr::Int(1), Attr::Int(0), Attr::Int(16), Attr::Int(1)],
        ),
        Some(meta(&[4, 16], false)),
    );
    assert_eq!(apply(&mut eg, "slice_matmul"), vec!["slice_matmul"]);
    let ops = node_ops(&mut eg, prunable);
    assert!(ops.contains(&"matmul".to_string()), "{ops:?}");

    // The plain guard value never rewrites, and an out-of-range end declines.
    let plain = eg.add(
        ENode::new(
            "slice",
            vec![mm],
            vec![Attr::Int(1), Attr::Int(16), Attr::Int(64), Attr::Int(0)],
        ),
        Some(meta(&[4, 48], false)),
    );
    assert!(apply(&mut eg, "slice_matmul").is_empty());
    assert_eq!(node_ops(&mut eg, plain), vec!["slice".to_string()]);
    let out_of_range = eg.add(
        ENode::new(
            "slice",
            vec![mm],
            vec![Attr::Int(1), Attr::Int(0), Attr::Int(99), Attr::Int(1)],
        ),
        Some(meta(&[4, 99], false)),
    );
    assert!(apply(&mut eg, "slice_matmul").is_empty());
    assert_eq!(node_ops(&mut eg, out_of_range), vec!["slice".to_string()]);
}

#[test]
fn conv2d_1x1_rewrites_but_strided_or_large_kernels_do_not() {
    let mut eg = EGraph::new();
    let x = leaf(&mut eg, "x", &[2, 4, 3, 5], false);
    let w = leaf(&mut eg, "w", &[6, 4, 1, 1], true);
    let bias = leaf(&mut eg, "b", &[6], true);
    let conv = eg.add(
        ENode::new(
            "conv2d",
            vec![x, w, bias],
            vec![
                Attr::Int(1),
                Attr::Int(1),
                Attr::Int(0),
                Attr::Int(0),
                Attr::Int(1),
                Attr::Int(1),
                Attr::Int(1),
            ],
        ),
        Some(meta(&[2, 6, 3, 5], false)),
    );
    assert_eq!(
        apply(&mut eg, "conv2d_1x1_bias_to_matmul"),
        vec!["conv2d_1x1_bias_to_matmul"]
    );
    let ops = node_ops(&mut eg, conv);
    assert!(ops.contains(&"permute".to_string()), "{ops:?}");
    assert_eq!(eg.meta(conv).shape, shape(&[2, 6, 3, 5]));

    let mut guarded = EGraph::new();
    let gx = leaf(&mut guarded, "gx", &[2, 4, 3, 5], false);
    let gw = leaf(&mut guarded, "gw", &[6, 4, 3, 3], true);
    let gconv = guarded.add(
        ENode::new(
            "conv2d",
            vec![gx, gw],
            vec![
                Attr::Int(1),
                Attr::Int(1),
                Attr::Int(1),
                Attr::Int(1),
                Attr::Int(1),
                Attr::Int(1),
                Attr::Int(1),
            ],
        ),
        Some(meta(&[2, 6, 3, 5], false)),
    );
    assert!(apply(&mut guarded, "conv2d_1x1_to_matmul").is_empty());
    assert_eq!(node_ops(&mut guarded, gconv), vec!["conv2d".to_string()]);
}

// -- MKT-1408 closure (#415): rules.rs branch coverage -----------------------
// Direct `apply_rule` probes use hand-built substitutions and class metadata
// to reach guards that pattern binding alone cannot (missing bindings,
// malformed attributes, dtype/shape mismatches). Every probe asserts the
// returned class or `None`, never merely that the call returns.

fn subst_of(pairs: &[(&str, usize)]) -> Vec<(String, usize)> {
    pairs
        .iter()
        .map(|(name, cid)| (name.to_string(), *cid))
        .collect()
}

fn meta_full(
    dims: Option<Vec<Dim>>,
    dtype: Option<&str>,
    is_const: bool,
    scalar_val: Option<f64>,
    const_bounds: Option<(f64, f64, bool)>,
) -> ClassMeta {
    ClassMeta {
        conflict: None,
        shape: dims,
        dtype: dtype.map(str::to_string),
        is_const,
        scalar_val,
        const_bounds,
        interval: None,
        contiguity: None,
        fanout: 0,
        error_bound: None,
    }
}

fn dims_of_ints(values: &[i64]) -> Vec<Dim> {
    values.iter().map(|value| Dim::Int(*value)).collect()
}

fn typed_leaf(
    eg: &mut EGraph,
    name: &str,
    dims: Option<Vec<Dim>>,
    dtype: Option<&str>,
    is_const: bool,
    scalar_val: Option<f64>,
    bounds: Option<(f64, f64, bool)>,
) -> usize {
    eg.add(
        ENode::new("leaf", Vec::new(), vec![Attr::Str(name.to_string())]),
        Some(meta_full(dims, dtype, is_const, scalar_val, bounds)),
    )
}

fn add_op(eg: &mut EGraph, op: &str, args: Vec<usize>, attrs: Vec<Attr>, dims: &[i64]) -> usize {
    eg.add(ENode::new(op, args, attrs), Some(meta(dims, false)))
}

fn tuple_ints(values: &[i64]) -> Attr {
    Attr::Tuple(values.iter().map(|value| Attr::Int(*value)).collect())
}

fn nodes_vec(eg: &mut EGraph, cid: usize) -> Vec<ENode> {
    let root = eg.find(cid);
    eg.class(root)
        .map(|class| class.nodes.iter().cloned().collect())
        .unwrap_or_default()
}

fn has_op(eg: &mut EGraph, cid: usize, op: &str) -> bool {
    nodes_vec(eg, cid).iter().any(|node| node.op == op)
}

fn sym_shape(values: &[i64]) -> Vec<SymDim> {
    values.iter().map(|value| SymDim::Int(*value)).collect()
}

#[test]
fn is_native_rule_and_pattern_for_cover_every_standard_name() {
    for name in RULE_NAMES {
        assert!(is_native_rule(name), "{name}");
        assert!(pattern_for(name).is_some(), "{name}");
    }
    for op in LAYOUT_OPS {
        let canonical = format!("layout_canonical_{op}");
        assert!(is_native_rule(&canonical));
        assert!(pattern_for(&canonical).is_some());
    }
    for layout_op in ["transpose", "permute", "reshape"] {
        for ew_op in ["relu", "gelu", "silu", "neg", "mul", "add"] {
            let name = format!("layout_pushdown_{layout_op}_{ew_op}");
            assert!(is_native_rule(&name));
            assert!(pattern_for(&name).is_some(), "{name}");
        }
    }
    assert!(!is_native_rule(""));
    assert!(!is_native_rule("add_zero"));
    assert!(!is_native_rule("layout_canonical_bogus"));
    assert!(!is_native_rule("unknown_rule"));
}

#[test]
fn pattern_for_declines_unknown_and_malformed_layout_names() {
    assert!(pattern_for("").is_none());
    assert!(pattern_for("unknown_rule").is_none());
    assert!(pattern_for("layout_canonical_bogus").is_none());
    assert!(pattern_for("layout_canonical_").is_none());
    assert!(pattern_for("layout_pushdown_flatten_relu").is_none());
    assert!(pattern_for("layout_pushdown_transpose_bogus").is_none());
    assert!(pattern_for("layout_pushdown_transpose").is_none());
    assert!(pattern_for("layout_pushdown_").is_none());
    // A valid pushdown pattern is the layout op over the elementwise op.
    let pattern = pattern_for("layout_pushdown_reshape_silu").unwrap();
    assert!(matches!(&pattern, Pattern::Op(op, inner) if op == "reshape" && inner.len() == 1));
    let pattern = pattern_for("layout_pushdown_permute_add").unwrap();
    assert!(matches!(&pattern, Pattern::Op(op, inner) if op == "permute"
        && matches!(&inner[0], Pattern::Op(ew, args) if ew == "add" && args.len() == 2)));
}

#[test]
fn apply_rule_requires_x_and_declines_unknown_rules() {
    let mut eg = EGraph::new();
    let x = leaf(&mut eg, "x", &[4], false);
    assert!(apply_rule(&mut eg, "double_neg", x, &Vec::new()).is_none());
    assert!(apply_rule(&mut eg, "no_such_rule", x, &subst_of(&[("x", x)])).is_none());
    assert!(apply_rule(
        &mut eg,
        "layout_pushdown_transpose",
        x,
        &subst_of(&[("x", x)])
    )
    .is_none());
    // Unknown pushdown elementwise op: no inner node can match it.
    let inner = add_op(&mut eg, "relu", vec![x], Vec::new(), &[4]);
    let outer = add_op(
        &mut eg,
        "transpose",
        vec![inner],
        vec![Attr::Int(0), Attr::Int(1)],
        &[4],
    );
    assert!(apply_rule(
        &mut eg,
        "layout_pushdown_transpose_bogus",
        outer,
        &subst_of(&[("x", x)])
    )
    .is_none());
}

#[test]
fn apply_layout_node_covers_every_layout_op_and_malformed_attrs() {
    let base = Layout::identity(&sym_shape(&[2, 3, 4])).unwrap();
    let node = |op: &str, attrs: Vec<Attr>| ENode::new(op, vec![0], attrs);
    let permuted =
        apply_layout_node(&base, &node("permute", vec![tuple_ints(&[2, 0, 1])])).unwrap();
    assert_eq!(permuted.shape, sym_shape(&[4, 2, 3]));
    assert!(apply_layout_node(&base, &node("permute", Vec::new())).is_none());
    let transposed =
        apply_layout_node(&base, &node("transpose", vec![Attr::Int(0), Attr::Int(2)])).unwrap();
    assert_eq!(transposed.shape, sym_shape(&[4, 3, 2]));
    assert!(apply_layout_node(&base, &node("transpose", vec![Attr::Int(0)])).is_none());
    assert!(apply_layout_node(
        &base,
        &node("transpose", vec![Attr::Int(0), Attr::Int(1), Attr::Int(2)])
    )
    .is_none());
    let reshaped = apply_layout_node(&base, &node("reshape", vec![tuple_ints(&[6, 4])])).unwrap();
    assert_eq!(reshaped.shape, sym_shape(&[6, 4]));
    // Symbolic tuple items parse; float items and non-tuples decline.
    let symbolic = apply_layout_node(
        &base,
        &node(
            "reshape",
            vec![Attr::Tuple(vec![
                Attr::Str("B".to_string()),
                Attr::Int(3),
                Attr::Int(4),
            ])],
        ),
    );
    assert!(
        symbolic.is_none(),
        "2*3*4 over symbolic B cannot be proven equal to the base total"
    );
    assert!(apply_layout_node(
        &base,
        &node(
            "reshape",
            vec![Attr::Tuple(vec![Attr::Int(6), Attr::float(4.0)])]
        )
    )
    .is_none());
    assert!(apply_layout_node(&base, &node("reshape", vec![Attr::Int(6)])).is_none());
    // flatten: 0 attrs merges everything, 1 attr merges to the end, 2 attrs merge the range.
    assert_eq!(
        apply_layout_node(&base, &node("flatten", Vec::new()))
            .unwrap()
            .shape,
        sym_shape(&[24])
    );
    assert_eq!(
        apply_layout_node(&base, &node("flatten", vec![Attr::Int(1)]))
            .unwrap()
            .shape,
        sym_shape(&[2, 12])
    );
    assert_eq!(
        apply_layout_node(&base, &node("flatten", vec![Attr::Int(0), Attr::Int(1)]))
            .unwrap()
            .shape,
        sym_shape(&[6, 4])
    );
    let unflattened = apply_layout_node(
        &base,
        &node("unflatten", vec![Attr::Int(1), tuple_ints(&[3, 1])]),
    )
    .unwrap();
    assert_eq!(unflattened.shape, sym_shape(&[2, 3, 1, 4]));
    assert!(apply_layout_node(&base, &node("unflatten", vec![Attr::Int(1)])).is_none());
    assert_eq!(
        apply_layout_node(&base, &node("unsqueeze", vec![Attr::Int(1)]))
            .unwrap()
            .shape,
        sym_shape(&[2, 1, 3, 4])
    );
    assert!(apply_layout_node(&base, &node("unsqueeze", Vec::new())).is_none());
    let unit_base = Layout::identity(&sym_shape(&[1, 3, 4])).unwrap();
    assert_eq!(
        apply_layout_node(&unit_base, &node("squeeze", Vec::new()))
            .unwrap()
            .shape,
        sym_shape(&[3, 4])
    );
    assert_eq!(
        apply_layout_node(&unit_base, &node("squeeze", vec![Attr::Int(0)]))
            .unwrap()
            .shape,
        sym_shape(&[3, 4])
    );
    assert!(apply_layout_node(
        &unit_base,
        &node("squeeze", vec![Attr::Str("a".to_string())])
    )
    .is_none());
    assert!(apply_layout_node(&base, &node("relu", Vec::new())).is_none());
}

#[test]
fn class_layout_direct_probes() {
    let mut eg = EGraph::new();
    let x = leaf(&mut eg, "x", &[2, 3, 4], false);
    let (base, layout) = class_layout(&mut eg, x).unwrap();
    assert_eq!(base, eg.find(x));
    assert!(layout.is_identity());
    let permuted = add_op(
        &mut eg,
        "permute",
        vec![x],
        vec![tuple_ints(&[2, 0, 1])],
        &[4, 2, 3],
    );
    let (base, layout) = class_layout(&mut eg, permuted).unwrap();
    assert_eq!(base, eg.find(x));
    assert_eq!(layout.permutation(), Some(vec![2, 0, 1]));
    assert_eq!(layout.shape, sym_shape(&[4, 2, 3]));

    // A canonical layout node is read back directly.
    let split = add_op(
        &mut eg,
        "reshape",
        vec![x],
        vec![tuple_ints(&[6, 4])],
        &[6, 4],
    );
    assert_eq!(
        apply(&mut eg, "layout_canonical_reshape"),
        vec!["layout_canonical_reshape"]
    );
    let (base, layout) = class_layout(&mut eg, split).unwrap();
    assert_eq!(base, eg.find(x));
    assert_eq!(layout.shape, sym_shape(&[6, 4]));
    assert_eq!(layout.base_shape, sym_shape(&[2, 3, 4]));

    // A mismatched layout node is skipped; the class is its own root.
    let mut eg2 = EGraph::new();
    let y = leaf(&mut eg2, "y", &[2, 3], false);
    let wrong = Layout::identity(&sym_shape(&[6])).unwrap();
    let mismatched = eg2.add(
        ENode::new("layout", vec![y], wrong.to_attrs()),
        Some(meta(&[6], false)),
    );
    let (base, layout) = class_layout(&mut eg2, mismatched).unwrap();
    assert_eq!(base, eg2.find(mismatched));
    assert!(layout.is_identity());

    // Symbolic monomial shapes compose; non-monomial shapes decline.
    let symbolic = typed_leaf(
        &mut eg2,
        "s",
        Some(vec![Dim::Other("B".to_string()), Dim::Int(3)]),
        Some("torch.float32"),
        false,
        None,
        None,
    );
    let (base, layout) = class_layout(&mut eg2, symbolic).unwrap();
    assert_eq!(base, eg2.find(symbolic));
    assert!(layout.is_identity());
    let permuted_symbolic = eg2.add(
        ENode::new("permute", vec![symbolic], vec![tuple_ints(&[1, 0])]),
        Some(meta_full(
            Some(vec![Dim::Int(3), Dim::Other("B".to_string())]),
            Some("torch.float32"),
            false,
            None,
            None,
        )),
    );
    let (_, layout) = class_layout(&mut eg2, permuted_symbolic).unwrap();
    assert_eq!(layout.permutation(), Some(vec![1, 0]));

    let non_monomial = typed_leaf(
        &mut eg2,
        "nm",
        Some(vec![Dim::Other("B+C".to_string()), Dim::Int(3)]),
        Some("torch.float32"),
        false,
        None,
        None,
    );
    assert!(class_layout(&mut eg2, non_monomial).is_none());

    // Unknown shape declines.
    let unknown = eg_add_unknown_shape(&mut eg2, "u");
    assert!(class_layout(&mut eg2, unknown).is_none());

    // A self-referential layout class terminates on the identity fallback.
    let mut eg3 = EGraph::new();
    let root = leaf(&mut eg3, "root", &[2, 3, 4], false);
    let looped = add_op(
        &mut eg3,
        "permute",
        vec![root],
        vec![tuple_ints(&[0, 1, 2])],
        &[2, 3, 4],
    );
    eg3.merge(looped, root);
    eg3.rebuild();
    let (base, layout) = class_layout(&mut eg3, root).unwrap();
    assert_eq!(eg3.find(base), eg3.find(root));
    assert!(layout.is_identity());

    // A layout-op node with no arguments is skipped, identity fallback applies.
    let mut eg4 = EGraph::new();
    let leaf4 = leaf(&mut eg4, "leaf4", &[2, 3], false);
    let empty_perm = eg4.add(
        ENode::new("permute", Vec::new(), vec![tuple_ints(&[1, 0])]),
        Some(meta(&[2, 3], false)),
    );
    eg4.merge(leaf4, empty_perm);
    let (base, layout) = class_layout(&mut eg4, leaf4).unwrap();
    assert_eq!(base, eg4.find(leaf4));
    assert!(layout.is_identity());

    // A layout node whose composition fails falls back to identity on its root.
    let mut eg5 = EGraph::new();
    let leaf5 = leaf(&mut eg5, "leaf5", &[2, 3], false);
    let bad = add_op(
        &mut eg5,
        "permute",
        vec![leaf5],
        vec![tuple_ints(&[1, 0, 2])],
        &[2, 3],
    );
    let (base, layout) = class_layout(&mut eg5, bad).unwrap();
    assert_eq!(base, eg5.find(bad));
    assert!(layout.is_identity());
}

#[test]
fn canonical_slot_class_direct_probes() {
    let mut eg = EGraph::new();
    let bounds = Some((3.0, 1.5, true));
    let base = typed_leaf(
        &mut eg,
        "base",
        Some(dims_of_ints(&[2, 3])),
        Some("torch.float32"),
        true,
        None,
        bounds,
    );
    let identity = Layout::identity(&sym_shape(&[2, 3])).unwrap();
    assert_eq!(
        canonical_slot_class(&mut eg, base, &identity),
        Some(eg.find(base))
    );

    // Base shape mismatch (and unknown base shape) decline.
    let other = Layout::identity(&sym_shape(&[4, 5])).unwrap();
    assert!(canonical_slot_class(&mut eg, base, &other).is_none());
    let unknown = eg_add_unknown_shape(&mut eg, "u");
    assert!(canonical_slot_class(&mut eg, unknown, &identity).is_none());

    // A permutation layout materialises as a permute node keeping the bounds.
    let permuted_layout = identity.permute(&[1, 0]).unwrap();
    let slot = canonical_slot_class(&mut eg, base, &permuted_layout).unwrap();
    assert!(has_op(&mut eg, slot, "permute"));
    assert_eq!(eg.meta(slot).shape, shape(&[3, 2]));
    assert_eq!(eg.meta(slot).const_bounds, bounds);
    assert!(eg.meta(slot).is_const);

    // A split layout materialises as a canonical layout node.
    let flat = typed_leaf(
        &mut eg,
        "flat",
        Some(dims_of_ints(&[6])),
        Some("torch.float32"),
        false,
        None,
        None,
    );
    let split = Layout::identity(&sym_shape(&[6]))
        .unwrap()
        .reshape(&sym_shape(&[2, 3]))
        .unwrap();
    let slot = canonical_slot_class(&mut eg, flat, &split).unwrap();
    assert!(
        has_op(&mut eg, slot, "layout"),
        "{:?}",
        node_ops(&mut eg, slot)
    );
    assert_eq!(eg.meta(slot).shape, shape(&[2, 3]));
}

fn signed_zero_graph(
    eg: &mut EGraph,
    op: &str,
    x_dtype: &str,
    cid_dtype: Option<&str>,
    cid_shape: &[i64],
    zero: f64,
    zero_first: bool,
) -> (usize, usize, usize) {
    let x = typed_leaf(
        eg,
        "x",
        Some(dims_of_ints(&[4, 8])),
        Some(x_dtype),
        false,
        None,
        None,
    );
    let y = typed_leaf(
        eg,
        "y",
        Some(Vec::new()),
        Some("torch.float32"),
        true,
        Some(zero),
        None,
    );
    let args = if zero_first { vec![y, x] } else { vec![x, y] };
    let cid = eg.add(
        ENode::new(op, args, Vec::new()),
        Some(meta_full(
            Some(dims_of_ints(cid_shape)),
            cid_dtype,
            false,
            None,
            None,
        )),
    );
    (x, y, cid)
}

#[test]
fn signed_zero_rules_fire_only_for_the_exact_zero_sign() {
    // add with a -0.0 right operand fires; +0.0 and nonzero decline.
    for (zero, fires) in [(-0.0, true), (0.0, false), (1.0, false)] {
        let mut eg = EGraph::new();
        let (x, y, cid) = signed_zero_graph(
            &mut eg,
            "add",
            "torch.float32",
            Some("torch.float32"),
            &[4, 8],
            zero,
            false,
        );
        let result = apply_rule(
            &mut eg,
            "add_zero_right",
            cid,
            &subst_of(&[("x", x), ("y", y)]),
        );
        assert_eq!(
            result.map(|r| eg.find(r)),
            fires.then(|| eg.find(x)),
            "zero={zero}"
        );
    }
    // add_zero_left: the zero is the left operand.
    let mut eg = EGraph::new();
    let (x, y, cid) = signed_zero_graph(
        &mut eg,
        "add",
        "torch.float32",
        Some("torch.float32"),
        &[4, 8],
        -0.0,
        true,
    );
    let result = apply_rule(
        &mut eg,
        "add_zero_left",
        cid,
        &subst_of(&[("x", x), ("y", y)]),
    )
    .unwrap();
    assert_eq!(eg.find(result), eg.find(x));
    let mut eg = EGraph::new();
    let (x, y, cid) = signed_zero_graph(
        &mut eg,
        "add",
        "torch.float32",
        Some("torch.float32"),
        &[4, 8],
        0.0,
        true,
    );
    assert!(apply_rule(
        &mut eg,
        "add_zero_left",
        cid,
        &subst_of(&[("x", x), ("y", y)])
    )
    .is_none());

    // sub fires only for a +0.0 subtrahend.
    for (zero, fires) in [(0.0, true), (-0.0, false), (-1.0, false)] {
        let mut eg = EGraph::new();
        let (x, y, cid) = signed_zero_graph(
            &mut eg,
            "sub",
            "torch.float32",
            Some("torch.float32"),
            &[4, 8],
            zero,
            false,
        );
        let result = apply_rule(&mut eg, "sub_zero", cid, &subst_of(&[("x", x), ("y", y)]));
        assert_eq!(
            result.map(|r| eg.find(r)),
            fires.then(|| eg.find(x)),
            "zero={zero}"
        );
    }

    // Missing y binding and a scalar-free operand decline.
    let mut eg = EGraph::new();
    let (x, y, cid) = signed_zero_graph(
        &mut eg,
        "add",
        "torch.float32",
        Some("torch.float32"),
        &[4, 8],
        -0.0,
        false,
    );
    assert!(apply_rule(&mut eg, "add_zero_right", cid, &subst_of(&[("x", x)])).is_none());
    let plain = typed_leaf(
        &mut eg,
        "plain",
        Some(Vec::new()),
        Some("torch.float32"),
        true,
        None,
        None,
    );
    assert!(apply_rule(
        &mut eg,
        "add_zero_right",
        cid,
        &subst_of(&[("x", x), ("y", plain)])
    )
    .is_none());
    let _ = y;
}

#[test]
fn identity_rules_refuse_complex_and_dtype_or_shape_mismatch() {
    // Complex x declines even with the exact zero sign (bare and torch. tags).
    for dtype in ["torch.complex64", "complex128", "torch.complex128"] {
        let mut eg = EGraph::new();
        let (x, y, cid) =
            signed_zero_graph(&mut eg, "add", dtype, Some(dtype), &[4, 8], -0.0, false);
        assert!(
            apply_rule(
                &mut eg,
                "add_zero_right",
                cid,
                &subst_of(&[("x", x), ("y", y)])
            )
            .is_none(),
            "{dtype}"
        );
    }
    // Result dtype differs from x, result dtype missing, and shape mismatch decline.
    let mut eg = EGraph::new();
    let (x, y, cid) = signed_zero_graph(
        &mut eg,
        "add",
        "torch.float32",
        Some("torch.float64"),
        &[4, 8],
        -0.0,
        false,
    );
    assert!(apply_rule(
        &mut eg,
        "add_zero_right",
        cid,
        &subst_of(&[("x", x), ("y", y)])
    )
    .is_none());
    let mut eg = EGraph::new();
    let (x, y, cid) =
        signed_zero_graph(&mut eg, "add", "torch.float32", None, &[4, 8], -0.0, false);
    assert!(apply_rule(
        &mut eg,
        "add_zero_right",
        cid,
        &subst_of(&[("x", x), ("y", y)])
    )
    .is_none());
    let mut eg = EGraph::new();
    let (x, y, cid) = signed_zero_graph(
        &mut eg,
        "add",
        "torch.float32",
        Some("torch.float32"),
        &[8, 4],
        -0.0,
        false,
    );
    assert!(apply_rule(
        &mut eg,
        "add_zero_right",
        cid,
        &subst_of(&[("x", x), ("y", y)])
    )
    .is_none());
    // The torch. prefix is stripped for the comparison: bare float32 x fires
    // against a torch.float32 result.
    let mut eg = EGraph::new();
    let (x, y, cid) = signed_zero_graph(
        &mut eg,
        "add",
        "float32",
        Some("torch.float32"),
        &[4, 8],
        -0.0,
        false,
    );
    assert!(apply_rule(
        &mut eg,
        "add_zero_right",
        cid,
        &subst_of(&[("x", x), ("y", y)])
    )
    .is_some());
}

#[test]
fn mul_one_left_and_div_one_fire_and_decline() {
    // mul_one_left: pattern mul(y, x), the one is the left operand.
    let mut eg = EGraph::new();
    let x = leaf(&mut eg, "x", &[4, 8], false);
    let one = scalar(&mut eg, 1.0);
    let cid = add_op(&mut eg, "mul", vec![one, x], Vec::new(), &[4, 8]);
    let result = apply_rule(
        &mut eg,
        "mul_one_left",
        cid,
        &subst_of(&[("x", x), ("y", one)]),
    )
    .unwrap();
    assert_eq!(eg.find(result), eg.find(x));
    assert_eq!(apply(&mut eg, "mul_one_left"), vec!["mul_one_left"]);

    // mul_one_right declines for a non-one, a scalar-free operand, complex x.
    for bad in [2.0, 1.0 + 2e-9] {
        let mut eg = EGraph::new();
        let x = leaf(&mut eg, "x", &[4, 8], false);
        let v = scalar(&mut eg, bad);
        let cid = add_op(&mut eg, "mul", vec![x, v], Vec::new(), &[4, 8]);
        assert!(
            apply_rule(
                &mut eg,
                "mul_one_right",
                cid,
                &subst_of(&[("x", x), ("y", v)])
            )
            .is_none(),
            "{bad}"
        );
    }
    let mut eg = EGraph::new();
    let x = leaf(&mut eg, "x", &[4, 8], false);
    let plain = typed_leaf(
        &mut eg,
        "p",
        Some(Vec::new()),
        Some("torch.float32"),
        true,
        None,
        None,
    );
    let cid = add_op(&mut eg, "mul", vec![x, plain], Vec::new(), &[4, 8]);
    assert!(apply_rule(
        &mut eg,
        "mul_one_right",
        cid,
        &subst_of(&[("x", x), ("y", plain)])
    )
    .is_none());
    // Exactly at the 1e-9 tolerance boundary on the inside fires.
    let mut eg = EGraph::new();
    let x = leaf(&mut eg, "x", &[4, 8], false);
    let near = scalar(&mut eg, 1.0 + 5e-10);
    let cid = add_op(&mut eg, "mul", vec![x, near], Vec::new(), &[4, 8]);
    assert!(apply_rule(
        &mut eg,
        "mul_one_right",
        cid,
        &subst_of(&[("x", x), ("y", near)])
    )
    .is_some());
    let mut eg = EGraph::new();
    let x = typed_leaf(
        &mut eg,
        "xc",
        Some(dims_of_ints(&[4, 8])),
        Some("torch.complex64"),
        false,
        None,
        None,
    );
    let one = scalar(&mut eg, 1.0);
    let cid = eg.add(
        ENode::new("mul", vec![x, one], Vec::new()),
        Some(meta_full(
            Some(dims_of_ints(&[4, 8])),
            Some("torch.complex64"),
            false,
            None,
            None,
        )),
    );
    assert!(apply_rule(
        &mut eg,
        "mul_one_right",
        cid,
        &subst_of(&[("x", x), ("y", one)])
    )
    .is_none());

    // div_one fires for a unit divisor and declines otherwise / without y.
    let mut eg = EGraph::new();
    let x = leaf(&mut eg, "x", &[4, 8], false);
    let one = scalar(&mut eg, 1.0);
    let cid = add_op(&mut eg, "div", vec![x, one], Vec::new(), &[4, 8]);
    assert_eq!(apply(&mut eg, "div_one"), vec!["div_one"]);
    assert_eq!(eg.find(cid), eg.find(x));
    let mut eg = EGraph::new();
    let x = leaf(&mut eg, "x", &[4, 8], false);
    let two = scalar(&mut eg, 2.0);
    let cid = add_op(&mut eg, "div", vec![x, two], Vec::new(), &[4, 8]);
    assert!(apply_rule(&mut eg, "div_one", cid, &subst_of(&[("x", x), ("y", two)])).is_none());
    assert!(apply_rule(&mut eg, "div_one", cid, &subst_of(&[("x", x)])).is_none());
    assert!(apply_rule(&mut eg, "mul_one_right", cid, &subst_of(&[("x", x)])).is_none());
}

#[test]
fn sub_self_fires_for_float_scalars_and_declines_otherwise() {
    // Scalar float x - x becomes the Python float scalar 0.0 class.
    let mut eg = EGraph::new();
    let x = typed_leaf(
        &mut eg,
        "xs",
        Some(Vec::new()),
        Some("torch.float32"),
        false,
        None,
        None,
    );
    let cid = eg.add(
        ENode::new("sub", vec![x, x], Vec::new()),
        Some(meta_full(
            Some(Vec::new()),
            Some("torch.float32"),
            false,
            None,
            None,
        )),
    );
    let result = apply_rule(&mut eg, "sub_self", cid, &subst_of(&[("x", x)])).unwrap();
    assert_eq!(eg.meta(result).scalar_val, Some(0.0));
    assert_eq!(eg.meta(result).shape, Some(Vec::new()));
    assert!(eg.meta(result).is_const);
    assert!(has_op(&mut eg, result, "scalar"));
    assert_eq!(apply(&mut eg, "sub_self"), vec!["sub_self"]);
    assert_eq!(eg.find(cid), eg.find(result));

    // Non-scalar shapes decline even for float dtypes.
    let mut eg = EGraph::new();
    let x = leaf(&mut eg, "x", &[4], false);
    let cid = add_op(&mut eg, "sub", vec![x, x], Vec::new(), &[4]);
    assert!(apply_rule(&mut eg, "sub_self", cid, &subst_of(&[("x", x)])).is_none());

    // Integral result dtype declines (the emitted float would promote).
    for dtype in ["torch.int32", "torch.int64", "torch.uint8", "int16"] {
        let mut eg = EGraph::new();
        let x = typed_leaf(
            &mut eg,
            "xs",
            Some(Vec::new()),
            Some(dtype),
            false,
            None,
            None,
        );
        let cid = eg.add(
            ENode::new("sub", vec![x, x], Vec::new()),
            Some(meta_full(Some(Vec::new()), Some(dtype), false, None, None)),
        );
        assert!(
            apply_rule(&mut eg, "sub_self", cid, &subst_of(&[("x", x)])).is_none(),
            "{dtype}"
        );
    }
    // Float dtype mismatch between result and x declines.
    let mut eg = EGraph::new();
    let x = typed_leaf(
        &mut eg,
        "xs",
        Some(Vec::new()),
        Some("torch.float64"),
        false,
        None,
        None,
    );
    let cid = eg.add(
        ENode::new("sub", vec![x, x], Vec::new()),
        Some(meta_full(
            Some(Vec::new()),
            Some("torch.float32"),
            false,
            None,
            None,
        )),
    );
    assert!(apply_rule(&mut eg, "sub_self", cid, &subst_of(&[("x", x)])).is_none());
    // Every floating tag in the allowed set fires.
    for dtype in ["float16", "bfloat16", "float32", "float64"] {
        let mut eg = EGraph::new();
        let full = format!("torch.{dtype}");
        let x = typed_leaf(
            &mut eg,
            "xs",
            Some(Vec::new()),
            Some(&full),
            false,
            None,
            None,
        );
        let cid = eg.add(
            ENode::new("sub", vec![x, x], Vec::new()),
            Some(meta_full(Some(Vec::new()), Some(&full), false, None, None)),
        );
        assert!(
            apply_rule(&mut eg, "sub_self", cid, &subst_of(&[("x", x)])).is_some(),
            "{dtype}"
        );
    }
}

#[test]
fn expand_identity_covers_right_aligned_sizes_and_declines() {
    // Exact target and right-aligned shorter sizes fire.
    for sizes in [&[-1, 3, 4][..], &[3, 4][..], &[2, 3, 4][..]] {
        let mut eg = EGraph::new();
        let x = leaf(&mut eg, "x", &[2, 3, 4], false);
        let cid = add_op(
            &mut eg,
            "expand",
            vec![x],
            vec![tuple_ints(sizes)],
            &[2, 3, 4],
        );
        assert_eq!(
            apply(&mut eg, "expand_identity"),
            vec!["expand_identity"],
            "{sizes:?}"
        );
        assert_eq!(eg.find(cid), eg.find(x));
    }
    // A true broadcast target declines (cid shape differs from x).
    let mut eg = EGraph::new();
    let x = leaf(&mut eg, "x", &[2, 3, 4], false);
    let cid = add_op(
        &mut eg,
        "expand",
        vec![x],
        vec![tuple_ints(&[5, 3, 4])],
        &[5, 3, 4],
    );
    assert!(apply(&mut eg, "expand_identity").is_empty());
    assert_eq!(node_ops(&mut eg, cid), vec!["expand".to_string()]);
    // Same cid shape but sizes resolving elsewhere decline.
    let mut eg = EGraph::new();
    let x = leaf(&mut eg, "x", &[2, 3, 4], false);
    eg.add(
        ENode::new("expand", vec![x], vec![tuple_ints(&[9, 3, 4])]),
        Some(meta(&[2, 3, 4], false)),
    );
    assert!(apply(&mut eg, "expand_identity").is_empty());
    // Longer sizes pad leading ones and resolve against the padded input.
    let mut eg = EGraph::new();
    let x = leaf(&mut eg, "x", &[3, 4], false);
    eg.add(
        ENode::new("expand", vec![x], vec![tuple_ints(&[1, -1, 4])]),
        Some(meta(&[3, 4], false)),
    );
    assert!(apply(&mut eg, "expand_identity").is_empty());
    // A size below -1 declines outright.
    let mut eg = EGraph::new();
    let x = leaf(&mut eg, "x", &[2, 3, 4], false);
    eg.add(
        ENode::new("expand", vec![x], vec![tuple_ints(&[-2, 3, 4])]),
        Some(meta(&[2, 3, 4], false)),
    );
    assert!(apply(&mut eg, "expand_identity").is_empty());
    // Missing sizes attribute declines via the tuple probe.
    let mut eg = EGraph::new();
    let x = leaf(&mut eg, "x", &[2, 3, 4], false);
    let cid = add_op(&mut eg, "expand", vec![x], Vec::new(), &[2, 3, 4]);
    assert!(apply_rule(&mut eg, "expand_identity", cid, &subst_of(&[("x", x)])).is_none());
    // Unknown x shape and unknown cid shape decline on the concrete probes.
    let mut eg = EGraph::new();
    let x = eg_add_unknown_shape(&mut eg, "x");
    let cid = add_op(
        &mut eg,
        "expand",
        vec![x],
        vec![tuple_ints(&[2, 3, 4])],
        &[2, 3, 4],
    );
    assert!(apply_rule(&mut eg, "expand_identity", cid, &subst_of(&[("x", x)])).is_none());
    let mut eg = EGraph::new();
    let x = leaf(&mut eg, "x", &[2, 3, 4], false);
    let cid = eg.add(
        ENode::new("expand", vec![x], vec![tuple_ints(&[2, 3, 4])]),
        Some(ClassMeta::default()),
    );
    assert!(apply_rule(&mut eg, "expand_identity", cid, &subst_of(&[("x", x)])).is_none());
    // An expand of a different operand in cid is skipped.
    let mut eg = EGraph::new();
    let x = leaf(&mut eg, "x", &[2, 3, 4], false);
    let other = leaf(&mut eg, "other", &[2, 3, 4], false);
    let cid = add_op(
        &mut eg,
        "expand",
        vec![other],
        vec![tuple_ints(&[2, 3, 4])],
        &[2, 3, 4],
    );
    assert!(apply_rule(&mut eg, "expand_identity", cid, &subst_of(&[("x", x)])).is_none());
    // Non-expand nodes and multi-arg expand nodes are skipped.
    assert!(apply_rule(&mut eg, "expand_identity", x, &subst_of(&[("x", x)])).is_none());
    let wide = add_op(
        &mut eg,
        "expand",
        vec![x, other],
        vec![tuple_ints(&[2, 3, 4])],
        &[2, 3, 4],
    );
    assert!(apply_rule(&mut eg, "expand_identity", wide, &subst_of(&[("x", x)])).is_none());
}

struct ConstSpec {
    dtype: &'static str,
    dims: Option<Vec<i64>>,
    scalar: Option<f64>,
    bounds: Option<(f64, f64, bool)>,
    is_const: bool,
}

fn scalar_spec(dtype: &'static str, value: f64) -> ConstSpec {
    ConstSpec {
        dtype,
        dims: Some(Vec::new()),
        scalar: Some(value),
        bounds: None,
        is_const: true,
    }
}

fn tensor_spec(dtype: &'static str, dims: &[i64], bounds: Option<(f64, f64, bool)>) -> ConstSpec {
    ConstSpec {
        dtype,
        dims: Some(dims.to_vec()),
        scalar: None,
        bounds,
        is_const: true,
    }
}

fn const_leaf(eg: &mut EGraph, name: &str, spec: &ConstSpec) -> usize {
    typed_leaf(
        eg,
        name,
        spec.dims.as_ref().map(|dims| dims_of_ints(dims)),
        Some(spec.dtype),
        spec.is_const,
        spec.scalar,
        spec.bounds,
    )
}

/// Build `outer(inner(x, y), z)` in a fresh graph and apply `rule` directly.
fn const_binary_apply(
    rule: &str,
    inner_op: &str,
    cid_dtype: Option<&str>,
    y: &ConstSpec,
    z: &ConstSpec,
) -> (EGraph, Option<usize>, usize, usize) {
    let mut eg = EGraph::new();
    let x = leaf(&mut eg, "x", &[4, 8], false);
    let y_cid = const_leaf(&mut eg, "y", y);
    let z_cid = const_leaf(&mut eg, "z", z);
    let inner = add_op(&mut eg, inner_op, vec![x, y_cid], Vec::new(), &[4, 8]);
    let cid = eg.add(
        ENode::new(inner_op, vec![inner, z_cid], Vec::new()),
        Some(meta_full(
            Some(dims_of_ints(&[4, 8])),
            cid_dtype,
            false,
            None,
            None,
        )),
    );
    let result = apply_rule(
        &mut eg,
        rule,
        cid,
        &subst_of(&[("x", x), ("y", y_cid), ("z", z_cid)]),
    );
    (eg, result, y_cid, z_cid)
}

fn combined_meta(eg: &mut EGraph, op: &str, y: usize, z: usize) -> Option<ClassMeta> {
    let node = ENode::new(op, vec![y, z], Vec::new());
    eg.lookup(&node).map(|cid| eg.meta(cid).clone())
}

#[test]
fn mul_const_assoc_scalar_refusals_per_dtype() {
    let f32 = "torch.float32";
    // Happy path records the combined scalar value.
    let (mut eg, result, y, z) = const_binary_apply(
        "mul_const_assoc",
        "mul",
        Some(f32),
        &scalar_spec(f32, 2.0),
        &scalar_spec(f32, 3.0),
    );
    assert!(result.is_some());
    assert_eq!(
        combined_meta(&mut eg, "mul", y, z).unwrap().scalar_val,
        Some(6.0)
    );

    // A zero operand makes a zero product legitimately, no refusal either way.
    let (mut eg, result, y, z) = const_binary_apply(
        "mul_const_assoc",
        "mul",
        Some(f32),
        &scalar_spec(f32, 0.0),
        &scalar_spec(f32, 5.0),
    );
    assert!(result.is_some());
    assert_eq!(
        combined_meta(&mut eg, "mul", y, z).unwrap().scalar_val,
        Some(0.0)
    );

    // Non-finite product (float64 extremes arm).
    let f64t = "torch.float64";
    let (_, result, _, _) = const_binary_apply(
        "mul_const_assoc",
        "mul",
        Some(f64t),
        &scalar_spec(f64t, 1e200),
        &scalar_spec(f64t, 1e200),
    );
    assert!(result.is_none());

    // Nonzero operands underflowing to a zero product refuse.
    let (_, result, _, _) = const_binary_apply(
        "mul_const_assoc",
        "mul",
        Some(f64t),
        &scalar_spec(f64t, 1e-200),
        &scalar_spec(f64t, 1e-200),
    );
    assert!(result.is_none());

    // Unknown dtype tag: extremes are None, the fold fires (int32 ring).
    let (mut eg, result, y, z) = const_binary_apply(
        "mul_const_assoc",
        "mul",
        Some("torch.int32"),
        &scalar_spec("torch.int32", 2.0),
        &scalar_spec("torch.int32", 3.0),
    );
    assert!(result.is_some());
    assert_eq!(
        combined_meta(&mut eg, "mul", y, z).unwrap().scalar_val,
        Some(6.0)
    );

    // float32: product beyond the largest finite value refuses.
    let (_, result, _, _) = const_binary_apply(
        "mul_const_assoc",
        "mul",
        Some(f32),
        &scalar_spec(f32, 1e20),
        &scalar_spec(f32, 1e20),
    );
    assert!(result.is_none());
    // float32: product at/below half the smallest subnormal refuses.
    let (_, result, _, _) = const_binary_apply(
        "mul_const_assoc",
        "mul",
        Some(f32),
        &scalar_spec(f32, 1e-25),
        &scalar_spec(f32, 1e-25),
    );
    assert!(result.is_none());
    // float32: nonzero product below the smallest normal refuses.
    let (_, result, _, _) = const_binary_apply(
        "mul_const_assoc",
        "mul",
        Some(f32),
        &scalar_spec(f32, 1e-20),
        &scalar_spec(f32, 1e-20),
    );
    assert!(result.is_none());
    // float32: an operand beyond the largest finite value refuses even when
    // the product itself is normal.
    let (_, result, _, _) = const_binary_apply(
        "mul_const_assoc",
        "mul",
        Some(f32),
        &scalar_spec(f32, 1e39),
        &scalar_spec(f32, 1e-30),
    );
    assert!(result.is_none());
    // float32: a subnormal operand refuses even when the product is normal.
    let (_, result, _, _) = const_binary_apply(
        "mul_const_assoc",
        "mul",
        Some(f32),
        &scalar_spec(f32, 1e-40),
        &scalar_spec(f32, 1e38),
    );
    assert!(result.is_none());

    // One overflowing product per remaining float-extremes arm.
    for (dtype, value) in [
        ("torch.float16", 300.0),
        ("torch.bfloat16", 1e20),
        ("torch.float8_e4m3fn", 100.0),
        ("torch.float8_e5m2", 1000.0),
    ] {
        let (_, result, _, _) = const_binary_apply(
            "mul_const_assoc",
            "mul",
            Some(dtype),
            &scalar_spec(dtype, value),
            &scalar_spec(dtype, value),
        );
        assert!(result.is_none(), "{dtype}");
    }
    // float64 happy path reaches its extremes arm without refusing.
    let (_, result, _, _) = const_binary_apply(
        "mul_const_assoc",
        "mul",
        Some(f64t),
        &scalar_spec(f64t, 2.0),
        &scalar_spec(f64t, 3.0),
    );
    assert!(result.is_some());

    // Fallback tag: a non-float result dtype defers to the constant dtype.
    let (_, result, _, _) = const_binary_apply(
        "mul_const_assoc",
        "mul",
        Some("torch.int32"),
        &scalar_spec(f32, 1e20),
        &scalar_spec(f32, 1e20),
    );
    assert!(result.is_none());
    let (_, result, _, _) = const_binary_apply(
        "mul_const_assoc",
        "mul",
        None,
        &scalar_spec(f32, 2.0),
        &scalar_spec(f32, 3.0),
    );
    assert!(result.is_some());

    // Non-constant operand and missing bindings decline.
    let mut nonconst = scalar_spec(f32, 2.0);
    nonconst.is_const = false;
    let (_, result, _, _) = const_binary_apply(
        "mul_const_assoc",
        "mul",
        Some(f32),
        &nonconst,
        &scalar_spec(f32, 3.0),
    );
    assert!(result.is_none());
    let mut eg = EGraph::new();
    let x = leaf(&mut eg, "x", &[4, 8], false);
    let y = scalar(&mut eg, 2.0);
    let cid = add_op(&mut eg, "mul", vec![x, y], Vec::new(), &[4, 8]);
    assert!(apply_rule(
        &mut eg,
        "mul_const_assoc",
        cid,
        &subst_of(&[("x", x), ("y", y)])
    )
    .is_none());
}

#[test]
fn mul_const_assoc_shapes_and_tensor_path() {
    let f32 = "torch.float32";
    // Incompatible constant shapes decline before any arithmetic.
    let mut y = scalar_spec(f32, 2.0);
    y.dims = Some(vec![2, 3]);
    let mut z = scalar_spec(f32, 3.0);
    z.dims = Some(vec![4, 5]);
    let (_, result, _, _) = const_binary_apply("mul_const_assoc", "mul", Some(f32), &y, &z);
    assert!(result.is_none());

    // Broadcastable shapes record the broadcast combined shape.
    let mut y = scalar_spec(f32, 2.0);
    y.dims = Some(vec![1, 8]);
    let mut z = scalar_spec(f32, 3.0);
    z.dims = Some(vec![4, 8]);
    let (mut eg, result, y_cid, z_cid) =
        const_binary_apply("mul_const_assoc", "mul", Some(f32), &y, &z);
    assert!(result.is_some());
    assert_eq!(
        combined_meta(&mut eg, "mul", y_cid, z_cid).unwrap().shape,
        shape(&[4, 8])
    );

    // Right-longer shapes keep the longer operand's leading axes.
    let mut y = scalar_spec(f32, 2.0);
    y.dims = Some(vec![8]);
    let mut z = scalar_spec(f32, 3.0);
    z.dims = Some(vec![4, 8]);
    let (mut eg, result, y_cid, z_cid) =
        const_binary_apply("mul_const_assoc", "mul", Some(f32), &y, &z);
    assert!(result.is_some());
    assert_eq!(
        combined_meta(&mut eg, "mul", y_cid, z_cid).unwrap().shape,
        shape(&[4, 8])
    );

    // Both shapes unknown: the combined shape stays unknown and the fold fires.
    let mut y = scalar_spec(f32, 2.0);
    y.dims = None;
    let mut z = scalar_spec(f32, 3.0);
    z.dims = None;
    let (mut eg, result, y_cid, z_cid) =
        const_binary_apply("mul_const_assoc", "mul", Some(f32), &y, &z);
    assert!(result.is_some());
    assert_eq!(
        combined_meta(&mut eg, "mul", y_cid, z_cid).unwrap().shape,
        None
    );

    // One shape unknown defers to the other operand's shape.
    let mut y = scalar_spec(f32, 2.0);
    y.dims = None;
    let (mut eg, result, y_cid, z_cid) = const_binary_apply(
        "mul_const_assoc",
        "mul",
        Some(f32),
        &y,
        &scalar_spec(f32, 3.0),
    );
    assert!(result.is_some());
    assert_eq!(
        combined_meta(&mut eg, "mul", y_cid, z_cid).unwrap().shape,
        Some(Vec::new())
    );

    // Tensor path: unknown bounds decline.
    let (_, result, _, _) = const_binary_apply(
        "mul_const_assoc",
        "mul",
        Some(f32),
        &tensor_spec(f32, &[4, 8], None),
        &tensor_spec(f32, &[4, 8], Some((3.0, 3.0, false))),
    );
    assert!(result.is_none());

    // Tensor path: a broadcast product beyond the float32 maximum refuses.
    let (_, result, _, _) = const_binary_apply(
        "mul_const_assoc",
        "mul",
        Some(f32),
        &tensor_spec(f32, &[4, 8], Some((1e20, 1.0, false))),
        &tensor_spec(f32, &[4, 8], Some((1e20, 1.0, false))),
    );
    assert!(result.is_none());

    // Tensor path: a non-finite broadcast product refuses (float64 tag).
    let f64t = "torch.float64";
    let (_, result, _, _) = const_binary_apply(
        "mul_const_assoc",
        "mul",
        Some(f64t),
        &tensor_spec(f64t, &[4, 8], Some((1e308, 1.0, false))),
        &tensor_spec(f64t, &[4, 8], Some((10.0, 1.0, false))),
    );
    assert!(result.is_none());

    // Tensor path: the smallest possible product lands below the smallest
    // normal float32 and refuses.
    let (_, result, _, _) = const_binary_apply(
        "mul_const_assoc",
        "mul",
        Some(f32),
        &tensor_spec(f32, &[4, 8], Some((2.0, 1e-20, false))),
        &tensor_spec(f32, &[4, 8], Some((2.0, 1e-20, false))),
    );
    assert!(result.is_none());

    // Tensor path: a subnormal scalar operand on either side refuses.
    let (_, result, _, _) = const_binary_apply(
        "mul_const_assoc",
        "mul",
        Some(f32),
        &scalar_spec(f32, 1e-40),
        &tensor_spec(f32, &[4, 8], Some((3.0, 3.0, false))),
    );
    assert!(result.is_none());
    let (_, result, _, _) = const_binary_apply(
        "mul_const_assoc",
        "mul",
        Some(f32),
        &tensor_spec(f32, &[4, 8], Some((3.0, 3.0, false))),
        &scalar_spec(f32, 1e39),
    );
    assert!(result.is_none());

    // Tensor path happy: combined bounds are the componentwise product.
    let (mut eg, result, y_cid, z_cid) = const_binary_apply(
        "mul_const_assoc",
        "mul",
        Some(f32),
        &tensor_spec(f32, &[4, 8], Some((2.0, 1.0, false))),
        &tensor_spec(f32, &[4, 8], Some((3.0, 1.5, true))),
    );
    assert!(result.is_some());
    let comb = combined_meta(&mut eg, "mul", y_cid, z_cid).unwrap();
    assert_eq!(comb.const_bounds, Some((6.0, 1.5, true)));
    assert_eq!(comb.scalar_val, None);

    // Tensor path happy with one scalar operand: bounds derive from the scalar.
    let (mut eg, result, y_cid, z_cid) = const_binary_apply(
        "mul_const_assoc",
        "mul",
        Some(f32),
        &scalar_spec(f32, 2.0),
        &tensor_spec(f32, &[4, 8], Some((3.0, 3.0, false))),
    );
    assert!(result.is_some());
    assert_eq!(
        combined_meta(&mut eg, "mul", y_cid, z_cid)
            .unwrap()
            .const_bounds,
        Some((6.0, 6.0, false))
    );

    // Tensor path with an unknown tag only checks float64-level finiteness.
    let (mut eg, result, y_cid, z_cid) = const_binary_apply(
        "mul_const_assoc",
        "mul",
        Some("torch.int32"),
        &tensor_spec("torch.int32", &[4, 8], Some((2.0, 2.0, false))),
        &tensor_spec("torch.int32", &[4, 8], Some((3.0, 3.0, false))),
    );
    assert!(result.is_some());
    assert_eq!(
        combined_meta(&mut eg, "mul", y_cid, z_cid)
            .unwrap()
            .const_bounds,
        Some((6.0, 6.0, false))
    );
}

#[test]
fn add_const_assoc_scalar_and_tensor_guards() {
    let f32 = "torch.float32";
    let (mut eg, result, y, z) = const_binary_apply(
        "add_const_assoc",
        "add",
        Some(f32),
        &scalar_spec(f32, 2.0),
        &scalar_spec(f32, 3.0),
    );
    assert!(result.is_some());
    let comb = combined_meta(&mut eg, "add", y, z).unwrap();
    assert!(comb.is_const);
    assert_eq!(comb.scalar_val, None);
    assert_eq!(comb.shape, Some(Vec::new()));

    // Non-constant operand declines.
    let mut nonconst = scalar_spec(f32, 2.0);
    nonconst.is_const = false;
    let (_, result, _, _) = const_binary_apply(
        "add_const_assoc",
        "add",
        Some(f32),
        &nonconst,
        &scalar_spec(f32, 3.0),
    );
    assert!(result.is_none());

    // Incompatible shapes decline (the broadcast probe's None propagates).
    let mut y = scalar_spec(f32, 2.0);
    y.dims = Some(vec![2, 3]);
    let mut z = scalar_spec(f32, 3.0);
    z.dims = Some(vec![4, 5]);
    let (_, result, _, _) = const_binary_apply("add_const_assoc", "add", Some(f32), &y, &z);
    assert!(result.is_none());

    // Scalar sum overflow refuses per dtype: non-finite float64 and
    // beyond-maximum float32.
    let f64t = "torch.float64";
    let (_, result, _, _) = const_binary_apply(
        "add_const_assoc",
        "add",
        Some(f64t),
        &scalar_spec(f64t, 1e308),
        &scalar_spec(f64t, 1e308),
    );
    assert!(result.is_none());
    let (_, result, _, _) = const_binary_apply(
        "add_const_assoc",
        "add",
        Some(f32),
        &scalar_spec(f32, 1e39),
        &scalar_spec(f32, 1e39),
    );
    assert!(result.is_none());
    // Unknown tag: only float64-level finiteness is checked, small ints fire.
    let (_, result, _, _) = const_binary_apply(
        "add_const_assoc",
        "add",
        Some("torch.int32"),
        &scalar_spec("torch.int32", 2.0),
        &scalar_spec("torch.int32", 3.0),
    );
    assert!(result.is_some());

    // Tensor path: unknown bounds decline; an overflowing broadcast sum refuses.
    let (_, result, _, _) = const_binary_apply(
        "add_const_assoc",
        "add",
        Some(f32),
        &tensor_spec(f32, &[4, 8], None),
        &tensor_spec(f32, &[4, 8], Some((3.0, 3.0, false))),
    );
    assert!(result.is_none());
    let (_, result, _, _) = const_binary_apply(
        "add_const_assoc",
        "add",
        Some(f32),
        &tensor_spec(f32, &[4, 8], Some((2e38, 1.0, false))),
        &tensor_spec(f32, &[4, 8], Some((2e38, 1.0, false))),
    );
    assert!(result.is_none());
    // Unknown tag tensor path checks against the float64 maximum.
    let (_, result, _, _) = const_binary_apply(
        "add_const_assoc",
        "add",
        Some("torch.int32"),
        &tensor_spec("torch.int32", &[4, 8], Some((2.0, 1.0, false))),
        &tensor_spec("torch.int32", &[4, 8], Some((3.0, 1.0, false))),
    );
    assert!(result.is_some());
    let (_, result, _, _) = const_binary_apply(
        "add_const_assoc",
        "add",
        Some("torch.int32"),
        &tensor_spec("torch.int32", &[4, 8], Some((1e308, 1.0, false))),
        &tensor_spec("torch.int32", &[4, 8], Some((1e308, 1.0, false))),
    );
    assert!(result.is_none());
    // Tensor happy path fires.
    let (_, result, _, _) = const_binary_apply(
        "add_const_assoc",
        "add",
        Some(f32),
        &tensor_spec(f32, &[4, 8], Some((2.0, 1.0, false))),
        &tensor_spec(f32, &[4, 8], Some((3.0, 1.0, true))),
    );
    assert!(result.is_some());
}

fn div_const_apply(cid_dtype: Option<&str>, spec: &ConstSpec) -> (EGraph, Option<usize>, usize) {
    let mut eg = EGraph::new();
    let x = leaf(&mut eg, "x", &[4, 8], false);
    let y = const_leaf(&mut eg, "y", spec);
    let cid = eg.add(
        ENode::new("div", vec![x, y], Vec::new()),
        Some(meta_full(
            Some(dims_of_ints(&[4, 8])),
            cid_dtype,
            false,
            None,
            None,
        )),
    );
    let result = apply_rule(
        &mut eg,
        "div_const_to_mul_recip",
        cid,
        &subst_of(&[("x", x), ("y", y)]),
    );
    (eg, result, y)
}

#[test]
fn div_const_reciprocal_refusals_scalar_and_tensor() {
    let f32 = "torch.float32";
    let f64t = "torch.float64";
    // Happy scalar path records the reciprocal value on the div(1, y) node.
    let (mut eg, result, y) = div_const_apply(Some(f32), &scalar_spec(f32, 2.0));
    assert!(result.is_some());
    let one = eg
        .lookup(&ENode::new("scalar", Vec::new(), vec![Attr::float(1.0)]))
        .unwrap();
    let recip = eg
        .lookup(&ENode::new("div", vec![one, y], Vec::new()))
        .unwrap();
    assert_eq!(eg.meta(recip).scalar_val, Some(0.5));

    // The legacy |c| > 1e-12 gate is strict at the boundary.
    let (_, result, _) = div_const_apply(Some(f64t), &scalar_spec(f64t, 1e-12));
    assert!(result.is_none());
    let (_, result, _) = div_const_apply(Some(f64t), &scalar_spec(f64t, 2e-12));
    assert!(result.is_some());
    // Non-constant divisor declines.
    let mut nonconst = scalar_spec(f32, 2.0);
    nonconst.is_const = false;
    let (_, result, _) = div_const_apply(Some(f32), &nonconst);
    assert!(result.is_none());

    // An infinite constant has a zero reciprocal and refuses.
    let (_, result, _) = div_const_apply(Some(f64t), &scalar_spec(f64t, f64::INFINITY));
    assert!(result.is_none());

    // float8 tags bound the reciprocal / constant magnitudes.
    let f8 = "torch.float8_e4m3fn";
    let (_, result, _) = div_const_apply(Some(f8), &scalar_spec(f8, 0.001));
    assert!(
        result.is_none(),
        "reciprocal 1000 exceeds the float8 maximum"
    );
    let (_, result, _) = div_const_apply(Some(f8), &scalar_spec(f8, 1000.0));
    assert!(
        result.is_none(),
        "reciprocal 0.001 is below the float8 smallest normal"
    );
    let (_, result, _) = div_const_apply(Some(f8), &scalar_spec(f8, 2.0));
    assert!(result.is_some());

    // Unknown tag keeps only the float64-level reciprocal checks.
    let (_, result, _) = div_const_apply(Some("torch.int32"), &scalar_spec("torch.int32", 2.0));
    assert!(result.is_some());

    // Tensor path: unknown bounds decline.
    let (_, result, _) = div_const_apply(Some(f32), &tensor_spec(f32, &[4, 8], None));
    assert!(result.is_none());
    // Tensor path: a possibly-zero element refuses (has_zero).
    let (_, result, _) = div_const_apply(
        Some(f32),
        &tensor_spec(f32, &[4, 8], Some((2.0, 1.0, true))),
    );
    assert!(result.is_none());
    // Tensor path: the largest reciprocal overflows float32 / is non-finite.
    let (_, result, _) = div_const_apply(
        Some(f32),
        &tensor_spec(f32, &[4, 8], Some((2.0, 1e-40, false))),
    );
    assert!(result.is_none());
    let (_, result, _) = div_const_apply(
        Some(f64t),
        &tensor_spec(f64t, &[4, 8], Some((2.0, 1e-320, false))),
    );
    assert!(result.is_none());
    // Tensor path: an infinite max bound makes the smallest reciprocal zero.
    let (_, result, _) = div_const_apply(
        Some(f32),
        &tensor_spec(f32, &[4, 8], Some((f64::INFINITY, 2.0, false))),
    );
    assert!(result.is_none());
    // Tensor path: the smallest reciprocal lands below the float32 smallest
    // normal and refuses.
    let (_, result, _) = div_const_apply(
        Some(f32),
        &tensor_spec(f32, &[4, 8], Some((1e39, 1.0, false))),
    );
    assert!(result.is_none());

    // Tensor happy path records reciprocal bounds (1/min, 1/max, no zero).
    let (mut eg, result, y) = div_const_apply(
        Some(f32),
        &tensor_spec(f32, &[4, 8], Some((4.0, 2.0, false))),
    );
    assert!(result.is_some());
    let one = eg
        .lookup(&ENode::new("scalar", Vec::new(), vec![Attr::float(1.0)]))
        .unwrap();
    let recip = eg
        .lookup(&ENode::new("div", vec![one, y], Vec::new()))
        .unwrap();
    assert_eq!(eg.meta(recip).const_bounds, Some((0.5, 0.25, false)));
    assert_eq!(eg.meta(recip).scalar_val, None);

    // Tensor happy path under an unknown tag fires with the same bounds.
    let (_, result, _) = div_const_apply(
        Some("torch.int32"),
        &tensor_spec("torch.int32", &[4, 8], Some((4.0, 2.0, false))),
    );
    assert!(result.is_some());
}

fn absorb_apply(scale: &ConstSpec, weight: &ConstSpec) -> Option<usize> {
    let mut eg = EGraph::new();
    let x = leaf(&mut eg, "x", &[4, 8], false);
    let y = const_leaf(&mut eg, "scale", scale);
    let z = const_leaf(&mut eg, "w", weight);
    let scaled = add_op(&mut eg, "mul", vec![x, y], Vec::new(), &[4, 8]);
    let cid = add_op(&mut eg, "matmul", vec![scaled, z], Vec::new(), &[4, 16]);
    apply_rule(
        &mut eg,
        "absorb_scale_into_matmul",
        cid,
        &subst_of(&[("x", x), ("y", y), ("z", z)]),
    )
}

#[test]
fn absorb_scale_into_matmul_scalar_and_channel_paths() {
    let f32 = "torch.float32";
    let weight = tensor_spec(f32, &[8, 16], Some((0.5, 0.25, false)));

    // Scalar scale (shape []) folds straight into the weight.
    assert!(absorb_apply(&scalar_spec(f32, 2.0), &weight).is_some());
    // Unit scale (shape [1]) takes the same scalar branch.
    let mut unit = tensor_spec(f32, &[1], Some((2.0, 2.0, false)));
    unit.scalar = None;
    assert!(absorb_apply(&unit, &weight).is_some());
    // Per-channel scale (shape [8] over weight rows) is reshaped to a column.
    let channel = tensor_spec(f32, &[8], Some((2.0, 2.0, false)));
    assert!(absorb_apply(&channel, &weight).is_some());

    // Non-constant scale or weight declines before the tensor guard.
    let mut scale = scalar_spec(f32, 2.0);
    scale.is_const = false;
    assert!(absorb_apply(&scale, &weight).is_none());
    let mut w = tensor_spec(f32, &[8, 16], Some((0.5, 0.25, false)));
    w.is_const = false;
    assert!(absorb_apply(&scalar_spec(f32, 2.0), &w).is_none());

    // Unknown scale bounds decline on the tensor guard's `?`.
    let unknown = tensor_spec(f32, &[], None);
    assert!(absorb_apply(&unknown, &weight).is_none());

    // An overflowing scale*weight broadcast product refuses.
    let big_scale = tensor_spec(f32, &[], Some((1e20, 1e20, false)));
    let big_weight = tensor_spec(f32, &[8, 16], Some((1e20, 1e20, false)));
    assert!(absorb_apply(&big_scale, &big_weight).is_none());

    // A subnormal or beyond-maximum scalar scale operand refuses.
    assert!(absorb_apply(&scalar_spec(f32, 1e-40), &weight).is_none());
    assert!(absorb_apply(&scalar_spec(f32, 1e39), &weight).is_none());

    // Weight shape must be known and rank-2.
    let mut shapeless = tensor_spec(f32, &[8, 16], Some((0.5, 0.25, false)));
    shapeless.dims = None;
    assert!(absorb_apply(&scalar_spec(f32, 2.0), &shapeless).is_none());
    let rank1 = tensor_spec(f32, &[8], Some((0.5, 0.25, false)));
    assert!(absorb_apply(&scalar_spec(f32, 2.0), &rank1).is_none());

    // A channel scale that does not match the weight rows falls through.
    let wrong_channel = tensor_spec(f32, &[7], Some((2.0, 2.0, false)));
    assert!(absorb_apply(&wrong_channel, &weight).is_none());
    // A rank-2 scale is neither scalar nor per-channel: falls through.
    let rank2_scale = tensor_spec(f32, &[8, 1], Some((2.0, 2.0, false)));
    assert!(absorb_apply(&rank2_scale, &weight).is_none());

    // Missing bindings decline.
    let mut eg = EGraph::new();
    let x = leaf(&mut eg, "x", &[4, 8], false);
    let y = scalar(&mut eg, 2.0);
    let scaled = add_op(&mut eg, "mul", vec![x, y], Vec::new(), &[4, 8]);
    let cid = add_op(&mut eg, "matmul", vec![scaled, x], Vec::new(), &[4, 16]);
    assert!(apply_rule(
        &mut eg,
        "absorb_scale_into_matmul",
        cid,
        &subst_of(&[("x", x), ("y", y)])
    )
    .is_none());
}

#[allow(clippy::too_many_arguments)]
fn const_cancel_setup(
    rule_inner: &str,
    rule_outer: &str,
    outer_dtype: &str,
    inner_dtype: &str,
    x_dims: &[i64],
    cid_dims: &[i64],
    y_scalar: Option<f64>,
    y_const: bool,
    z_scalar: Option<f64>,
    z_const: bool,
    same_class: bool,
) -> (EGraph, usize, usize, usize, usize) {
    let mut eg = EGraph::new();
    let x = typed_leaf(
        &mut eg,
        "x",
        Some(dims_of_ints(x_dims)),
        Some(outer_dtype),
        false,
        None,
        None,
    );
    let y = typed_leaf(
        &mut eg,
        "c1",
        Some(dims_of_ints(cid_dims)),
        Some(inner_dtype),
        y_const,
        y_scalar,
        Some((3.0, 3.0, false)),
    );
    let z = if same_class {
        y
    } else {
        typed_leaf(
            &mut eg,
            "c2",
            Some(dims_of_ints(cid_dims)),
            Some(inner_dtype),
            z_const,
            z_scalar,
            Some((3.0, 3.0, false)),
        )
    };
    let inner = eg.add(
        ENode::new(rule_inner, vec![x, y], Vec::new()),
        Some(meta_full(
            Some(dims_of_ints(cid_dims)),
            Some(inner_dtype),
            false,
            None,
            None,
        )),
    );
    let cid = eg.add(
        ENode::new(rule_outer, vec![inner, z], Vec::new()),
        Some(meta_full(
            Some(dims_of_ints(cid_dims)),
            Some(outer_dtype),
            false,
            None,
            None,
        )),
    );
    (eg, cid, x, y, z)
}

#[test]
fn const_cancel_fires_for_exact_integer_pairs() {
    let int32 = "torch.int32";
    // Same constant class on both sides.
    let (mut eg, cid, x, y, z) = const_cancel_setup(
        "add",
        "sub",
        int32,
        int32,
        &[4],
        &[4],
        Some(3.0),
        true,
        Some(3.0),
        true,
        true,
    );
    let result = apply_rule(
        &mut eg,
        "add_const_cancel",
        cid,
        &subst_of(&[("x", x), ("y", y), ("z", z)]),
    )
    .unwrap();
    assert_eq!(eg.find(result), eg.find(x));
    // Distinct constant classes with equal integer scalars.
    let (mut eg, cid, x, y, z) = const_cancel_setup(
        "add",
        "sub",
        int32,
        int32,
        &[4],
        &[4],
        Some(-7.0),
        true,
        Some(-7.0),
        true,
        false,
    );
    assert!(apply_rule(
        &mut eg,
        "add_const_cancel",
        cid,
        &subst_of(&[("x", x), ("y", y), ("z", z)])
    )
    .is_some());
    // The 2^53 exactness boundary itself still fires.
    let boundary = 9_007_199_254_740_992.0;
    let (mut eg, cid, x, y, z) = const_cancel_setup(
        "add",
        "sub",
        int32,
        int32,
        &[4],
        &[4],
        Some(boundary),
        true,
        Some(boundary),
        true,
        false,
    );
    assert!(apply_rule(
        &mut eg,
        "add_const_cancel",
        cid,
        &subst_of(&[("x", x), ("y", y), ("z", z)])
    )
    .is_some());
    // Symmetric sub_const_cancel (add over sub) fires for distinct equal pairs.
    let (mut eg, cid, x, y, z) = const_cancel_setup(
        "sub",
        "add",
        int32,
        int32,
        &[4],
        &[4],
        Some(5.0),
        true,
        Some(5.0),
        true,
        false,
    );
    let result = apply_rule(
        &mut eg,
        "sub_const_cancel",
        cid,
        &subst_of(&[("x", x), ("y", y), ("z", z)]),
    )
    .unwrap();
    assert_eq!(eg.find(result), eg.find(x));

    // Extra nodes in the outer and inner classes are skipped, not fatal:
    // a leaf merged into the outer class and a mul merged into the inner.
    let (mut eg, cid, x, y, z) = const_cancel_setup(
        "add",
        "sub",
        int32,
        int32,
        &[4],
        &[4],
        Some(3.0),
        true,
        Some(3.0),
        true,
        false,
    );
    let extra_outer = typed_leaf(
        &mut eg,
        "extra",
        Some(dims_of_ints(&[4])),
        Some(int32),
        false,
        None,
        None,
    );
    eg.merge(cid, extra_outer);
    let cid_root = eg.find(cid);
    let inner_root = eg
        .class(cid_root)
        .and_then(|class| {
            class
                .nodes
                .iter()
                .find(|n| n.op == "sub")
                .map(|n| n.args[0])
        })
        .unwrap();
    let mul_extra = eg.add(
        ENode::new("mul", vec![x, y], Vec::new()),
        Some(meta_full(
            Some(dims_of_ints(&[4])),
            Some(int32),
            false,
            None,
            None,
        )),
    );
    eg.merge(inner_root, mul_extra);
    eg.rebuild();
    assert!(apply_rule(
        &mut eg,
        "add_const_cancel",
        cid,
        &subst_of(&[("x", x), ("y", y), ("z", z)])
    )
    .is_some());
}

#[test]
fn const_cancel_declines_every_guard() {
    let int32 = "torch.int32";
    // Floating outer dtype: subtraction does not cancel in binary FP.
    let (mut eg, cid, x, y, z) = const_cancel_setup(
        "add",
        "sub",
        "torch.float32",
        "torch.float32",
        &[4],
        &[4],
        Some(3.0),
        true,
        Some(3.0),
        true,
        true,
    );
    assert!(apply_rule(
        &mut eg,
        "add_const_cancel",
        cid,
        &subst_of(&[("x", x), ("y", y), ("z", z)])
    )
    .is_none());
    // Empty outer tag declines the same way.
    let (mut eg, cid, x, y, z) = const_cancel_setup(
        "add",
        "sub",
        "",
        "",
        &[4],
        &[4],
        Some(3.0),
        true,
        Some(3.0),
        true,
        true,
    );
    assert!(apply_rule(
        &mut eg,
        "add_const_cancel",
        cid,
        &subst_of(&[("x", x), ("y", y), ("z", z)])
    )
    .is_none());
    // Inner/outer ring width mismatch declines.
    let (mut eg, cid, x, y, z) = const_cancel_setup(
        "add",
        "sub",
        int32,
        "torch.int16",
        &[4],
        &[4],
        Some(3.0),
        true,
        Some(3.0),
        true,
        true,
    );
    assert!(apply_rule(
        &mut eg,
        "add_const_cancel",
        cid,
        &subst_of(&[("x", x), ("y", y), ("z", z)])
    )
    .is_none());
    // Result shape differs from x's shape.
    let (mut eg, cid, x, y, z) = const_cancel_setup(
        "add",
        "sub",
        int32,
        int32,
        &[8],
        &[4],
        Some(3.0),
        true,
        Some(3.0),
        true,
        true,
    );
    assert!(apply_rule(
        &mut eg,
        "add_const_cancel",
        cid,
        &subst_of(&[("x", x), ("y", y), ("z", z)])
    )
    .is_none());
    // Either constant not constant declines.
    for (y_const, z_const) in [(false, true), (true, false)] {
        let (mut eg, cid, x, y, z) = const_cancel_setup(
            "add",
            "sub",
            int32,
            int32,
            &[4],
            &[4],
            Some(3.0),
            y_const,
            Some(3.0),
            z_const,
            false,
        );
        assert!(apply_rule(
            &mut eg,
            "add_const_cancel",
            cid,
            &subst_of(&[("x", x), ("y", y), ("z", z)])
        )
        .is_none());
    }
    // Distinct unequal, fractional, beyond-2^53, and scalar-free pairs decline.
    for (vy, vz) in [
        (Some(3.0), Some(4.0)),
        (Some(3.5), Some(3.5)),
        (Some(9_007_199_254_740_994.0), Some(9_007_199_254_740_994.0)),
        (None, None),
    ] {
        let (mut eg, cid, x, y, z) = const_cancel_setup(
            "add",
            "sub",
            int32,
            int32,
            &[4],
            &[4],
            vy,
            true,
            vz,
            true,
            false,
        );
        assert!(
            apply_rule(
                &mut eg,
                "add_const_cancel",
                cid,
                &subst_of(&[("x", x), ("y", y), ("z", z)])
            )
            .is_none(),
            "{vy:?} vs {vz:?}"
        );
    }
    // The outer node must actually subtract the bound z class.
    let (mut eg, cid, x, y, z) = const_cancel_setup(
        "add",
        "sub",
        int32,
        int32,
        &[4],
        &[4],
        Some(3.0),
        true,
        Some(3.0),
        true,
        false,
    );
    let other = typed_leaf(
        &mut eg,
        "other",
        Some(dims_of_ints(&[4])),
        Some(int32),
        true,
        Some(3.0),
        None,
    );
    assert!(apply_rule(
        &mut eg,
        "add_const_cancel",
        cid,
        &subst_of(&[("x", x), ("y", y), ("z", other)])
    )
    .is_none());
    let _ = z;
}

#[allow(clippy::too_many_arguments)]
fn assoc_apply(
    right: bool,
    sx: Option<Vec<Dim>>,
    sy: Option<Vec<Dim>>,
    sz: Option<Vec<Dim>>,
    cid_dims: &[i64],
    x_bounds: Option<(f64, f64, bool)>,
    y_bounds: Option<(f64, f64, bool)>,
    z_bounds: Option<(f64, f64, bool)>,
) -> Option<usize> {
    let mut eg = EGraph::new();
    let mk = |eg: &mut EGraph,
              name: &str,
              shape_dims: &Option<Vec<Dim>>,
              bounds: Option<(f64, f64, bool)>| {
        typed_leaf(
            eg,
            name,
            shape_dims.clone(),
            Some("torch.float32"),
            bounds.is_some(),
            None,
            bounds,
        )
    };
    let x = mk(&mut eg, "x", &sx, x_bounds);
    let y = mk(&mut eg, "y", &sy, y_bounds);
    let z = mk(&mut eg, "z", &sz, z_bounds);
    let cid = typed_leaf(
        &mut eg,
        "cid",
        Some(dims_of_ints(cid_dims)),
        Some("torch.float32"),
        false,
        None,
        None,
    );
    let rule = if right {
        "matmul_assoc_right"
    } else {
        "matmul_assoc_left"
    };
    apply_rule(
        &mut eg,
        rule,
        cid,
        &subst_of(&[("x", x), ("y", y), ("z", z)]),
    )
}

#[test]
fn matmul_assoc_batched_and_refusal_declines() {
    let huge = Some((1e20, 1e20, false));
    let s = |dims: &[i64]| Some(dims_of_ints(dims));

    // Right: unknown operand shape declines on the shape probe.
    assert!(assoc_apply(
        true,
        None,
        s(&[8, 16]),
        s(&[16, 32]),
        &[4, 32],
        None,
        None,
        None
    )
    .is_none());
    assert!(assoc_apply(
        true,
        s(&[4, 8]),
        s(&[8, 16]),
        None,
        &[4, 32],
        None,
        None,
        None
    )
    .is_none());
    // Right batched tier: rank below 2 declines.
    assert!(assoc_apply(
        true,
        s(&[4]),
        s(&[8, 16]),
        s(&[99, 32]),
        &[4, 32],
        None,
        None,
        None
    )
    .is_none());
    // Right batched tier: contraction mismatch declines.
    assert!(assoc_apply(
        true,
        s(&[2, 4, 8]),
        s(&[2, 8, 16]),
        s(&[2, 99, 32]),
        &[2, 4, 32],
        None,
        None,
        None
    )
    .is_none());
    // Right batched tier: batch prefix mismatch declines.
    assert!(assoc_apply(
        true,
        s(&[2, 4, 8]),
        s(&[3, 8, 16]),
        s(&[2, 16, 32]),
        &[2, 4, 32],
        None,
        None,
        None
    )
    .is_none());
    // Right batched tier: symbolic batch extent is not concrete.
    let symbolic = Some(vec![Dim::Other("B".to_string()), Dim::Int(8), Dim::Int(16)]);
    assert!(assoc_apply(
        true,
        s(&[2, 4, 8]),
        symbolic,
        s(&[2, 16, 32]),
        &[2, 4, 32],
        None,
        None,
        None
    )
    .is_none());
    // Right batched tier: result shape differing from the reassociation declines.
    assert!(assoc_apply(
        true,
        s(&[2, 4, 8]),
        s(&[2, 8, 16]),
        s(&[2, 16, 32]),
        &[2, 4, 99],
        None,
        None,
        None
    )
    .is_none());
    // Right batched tier: an overflowing Y@Z intermediate bound refuses.
    assert!(assoc_apply(
        true,
        s(&[2, 4, 8]),
        s(&[2, 8, 16]),
        s(&[2, 16, 32]),
        &[2, 4, 32],
        None,
        huge,
        huge
    )
    .is_none());
    // Right batched tier: a subnormal-sized Y@Z bound refuses too.
    let tiny = Some((1e-20, 1e-20, false));
    assert!(assoc_apply(
        true,
        s(&[2, 4, 8]),
        s(&[2, 8, 16]),
        s(&[2, 16, 32]),
        &[2, 4, 32],
        None,
        tiny,
        tiny
    )
    .is_none());
    // Right batched tier: a zero Y@Z bound is not subnormal and fires.
    let zero = Some((0.0, f64::INFINITY, true));
    assert!(assoc_apply(
        true,
        s(&[2, 4, 8]),
        s(&[2, 8, 16]),
        s(&[2, 16, 32]),
        &[2, 4, 32],
        None,
        zero,
        huge
    )
    .is_some());

    // Left 2D tier: an overflowing X@Y intermediate bound refuses.
    assert!(assoc_apply(
        false,
        s(&[4, 8]),
        s(&[8, 16]),
        s(&[16, 32]),
        &[4, 32],
        huge,
        huge,
        None
    )
    .is_none());
    // Left: unknown operand shape declines.
    assert!(assoc_apply(
        false,
        s(&[4, 8]),
        s(&[8, 16]),
        None,
        &[4, 32],
        None,
        None,
        None
    )
    .is_none());
    // Left batched tier: rank below 2 declines.
    assert!(assoc_apply(
        false,
        s(&[4]),
        s(&[8, 16]),
        s(&[2, 16, 32]),
        &[4, 32],
        None,
        None,
        None
    )
    .is_none());
    // Left batched tier: symbolic batch extent declines.
    let symbolic_y = Some(vec![Dim::Other("B".to_string()), Dim::Int(8), Dim::Int(16)]);
    assert!(assoc_apply(
        false,
        s(&[2, 4, 8]),
        symbolic_y,
        s(&[2, 16, 32]),
        &[2, 4, 32],
        None,
        None,
        None
    )
    .is_none());
    // Left batched tier: batch prefix mismatch declines.
    assert!(assoc_apply(
        false,
        s(&[2, 3, 4, 8]),
        s(&[1, 3, 8, 16]),
        s(&[2, 3, 16, 32]),
        &[2, 3, 4, 32],
        None,
        None,
        None
    )
    .is_none());
    // Left batched tier: contraction mismatch declines.
    assert!(assoc_apply(
        false,
        s(&[2, 4, 9]),
        s(&[2, 8, 16]),
        s(&[2, 16, 32]),
        &[2, 4, 32],
        None,
        None,
        None
    )
    .is_none());
    assert!(assoc_apply(
        false,
        s(&[2, 4, 8]),
        s(&[2, 8, 16]),
        s(&[2, 99, 32]),
        &[2, 4, 32],
        None,
        None,
        None
    )
    .is_none());
    // Left batched tier: result shape mismatch declines.
    assert!(assoc_apply(
        false,
        s(&[2, 4, 8]),
        s(&[2, 8, 16]),
        s(&[2, 16, 32]),
        &[2, 4, 99],
        None,
        None,
        None
    )
    .is_none());
    // Left batched tier: an overflowing X@Y intermediate bound refuses.
    assert!(assoc_apply(
        false,
        s(&[2, 4, 8]),
        s(&[2, 8, 16]),
        s(&[2, 16, 32]),
        &[2, 4, 32],
        huge,
        huge,
        None
    )
    .is_none());
    // Left batched happy path fires through the direct probe as well.
    assert!(assoc_apply(
        false,
        s(&[2, 4, 8]),
        s(&[2, 8, 16]),
        s(&[2, 16, 32]),
        &[2, 4, 32],
        None,
        None,
        None
    )
    .is_some());
}

#[allow(clippy::too_many_arguments)]
fn affine_collapse_graph(
    y_dims: Option<Vec<i64>>,
    w_dims: Option<Vec<i64>>,
    z_dims: Option<Vec<i64>>,
    y_bounds: Option<(f64, f64, bool)>,
    w_bounds: Option<(f64, f64, bool)>,
    z_bounds: Option<(f64, f64, bool)>,
) -> (EGraph, usize, usize, usize, usize, usize) {
    let mut eg = EGraph::new();
    let x = leaf(&mut eg, "x", &[4, 8], false);
    let mk =
        |eg: &mut EGraph, name: &str, dims: &Option<Vec<i64>>, bounds: Option<(f64, f64, bool)>| {
            typed_leaf(
                eg,
                name,
                dims.as_ref().map(|d| dims_of_ints(d)),
                Some("torch.float32"),
                bounds.is_some(),
                None,
                bounds,
            )
        };
    let y = mk(&mut eg, "y", &y_dims, y_bounds);
    let w = mk(&mut eg, "w", &w_dims, w_bounds);
    let z = mk(&mut eg, "z", &z_dims, z_bounds);
    let inner = add_op(&mut eg, "matmul", vec![x, y], Vec::new(), &[4, 16]);
    let affine = add_op(&mut eg, "add", vec![inner, w], Vec::new(), &[4, 16]);
    let outer = add_op(&mut eg, "matmul", vec![affine, z], Vec::new(), &[4, 32]);
    (eg, outer, x, y, w, z)
}

#[test]
fn affine_matmul_collapse_fires_and_declines() {
    let small = Some((1.0, 1.0, false));
    let (mut eg, outer, x, y, w, z) = affine_collapse_graph(
        Some(vec![8, 16]),
        Some(vec![16]),
        Some(vec![16, 32]),
        small,
        small,
        small,
    );
    assert_eq!(
        apply(&mut eg, "affine_matmul_collapse"),
        vec!["affine_matmul_collapse"]
    );
    assert!(
        has_op(&mut eg, outer, "add"),
        "{:?}",
        node_ops(&mut eg, outer)
    );
    let _ = (x, y, w, z);

    // The AB intermediate alone overflowing refuses the collapse.
    let (mut eg, _, _, _, _, _) = affine_collapse_graph(
        Some(vec![8, 16]),
        Some(vec![16]),
        Some(vec![16, 32]),
        Some((1e20, 1e20, false)),
        Some((1e-30, 1e-30, false)),
        Some((1e20, 1e20, false)),
    );
    assert!(apply(&mut eg, "affine_matmul_collapse").is_empty());

    // Shape guards: operand ranks and both contraction axes must line up.
    let cases = [
        (Some(vec![8]), Some(vec![16]), Some(vec![16, 32])),
        (Some(vec![8, 16]), Some(vec![16, 1]), Some(vec![16, 32])),
        (Some(vec![8, 16]), Some(vec![16]), Some(vec![16])),
        (Some(vec![8, 17]), Some(vec![16]), Some(vec![16, 32])),
        (Some(vec![8, 16]), Some(vec![99]), Some(vec![16, 32])),
        (None, Some(vec![16]), Some(vec![16, 32])),
    ];
    for (y_dims, w_dims, z_dims) in cases {
        let (mut eg, outer, _, _, _, _) =
            affine_collapse_graph(y_dims, w_dims, z_dims, small, small, small);
        assert!(apply(&mut eg, "affine_matmul_collapse").is_empty());
        assert_eq!(node_ops(&mut eg, outer), vec!["matmul".to_string()]);
    }

    // Missing w binding declines directly.
    let (mut eg, outer, x, y, w, z) = affine_collapse_graph(
        Some(vec![8, 16]),
        Some(vec![16]),
        Some(vec![16, 32]),
        small,
        small,
        small,
    );
    assert!(apply_rule(
        &mut eg,
        "affine_matmul_collapse",
        outer,
        &subst_of(&[("x", x), ("y", y), ("z", z)])
    )
    .is_none());
    let _ = w;
}

#[test]
fn matmul_branch_merge_fires_and_declines_rank3() {
    let mut eg = EGraph::new();
    let x = leaf(&mut eg, "x", &[4, 8], false);
    let a = leaf(&mut eg, "a", &[8, 16], true);
    let b = leaf(&mut eg, "b", &[8, 16], true);
    let m1 = add_op(&mut eg, "matmul", vec![x, a], Vec::new(), &[4, 16]);
    let m2 = add_op(&mut eg, "matmul", vec![x, b], Vec::new(), &[4, 16]);
    let sum = add_op(&mut eg, "add", vec![m1, m2], Vec::new(), &[4, 16]);
    assert_eq!(
        apply(&mut eg, "matmul_branch_merge"),
        vec!["matmul_branch_merge"]
    );
    assert!(has_op(&mut eg, sum, "matmul"));

    // Equal rank-3 weight shapes are outside the rank-2 merge tier.
    let mut eg = EGraph::new();
    let x = leaf(&mut eg, "x", &[4, 8], false);
    let a = leaf(&mut eg, "a", &[8, 16, 1], true);
    let b = leaf(&mut eg, "b", &[8, 16, 1], true);
    let m1 = add_op(&mut eg, "matmul", vec![x, a], Vec::new(), &[4, 16]);
    let m2 = add_op(&mut eg, "matmul", vec![x, b], Vec::new(), &[4, 16]);
    eg.add(
        ENode::new("add", vec![m1, m2], Vec::new()),
        Some(meta(&[4, 16], false)),
    );
    assert!(apply(&mut eg, "matmul_branch_merge").is_empty());
}

fn lora_graph(
    a_dims: &[i64],
    b_dims: &[i64],
    a_bounds: Option<(f64, f64, bool)>,
    b_bounds: Option<(f64, f64, bool)>,
) -> (EGraph, usize) {
    let mut eg = EGraph::new();
    let x = leaf(&mut eg, "x", &[4, 8], false);
    let mk = |eg: &mut EGraph, name: &str, dims: &[i64], bounds: Option<(f64, f64, bool)>| {
        typed_leaf(
            eg,
            name,
            Some(dims_of_ints(dims)),
            Some("torch.float32"),
            bounds.is_some(),
            None,
            bounds,
        )
    };
    let a = mk(&mut eg, "a", a_dims, a_bounds);
    let b = mk(&mut eg, "b", b_dims, b_bounds);
    let bias = leaf(&mut eg, "bias", &[16], true);
    let m1 = add_op(&mut eg, "matmul", vec![x, a], Vec::new(), &[4, 16]);
    let affine = add_op(&mut eg, "add", vec![m1, bias], Vec::new(), &[4, 16]);
    let m2 = add_op(&mut eg, "matmul", vec![x, b], Vec::new(), &[4, 16]);
    let outer = add_op(&mut eg, "add", vec![affine, m2], Vec::new(), &[4, 16]);
    (eg, outer)
}

#[test]
fn affine_branch_lora_merge_declines() {
    // A+B intermediate overflowing the float32 maximum refuses.
    let huge = Some((2e38, 2e38, false));
    let (mut eg, _) = lora_graph(&[8, 16], &[8, 16], huge, huge);
    assert!(apply(&mut eg, "affine_branch_lora_merge").is_empty());
    // Mismatched branch weight shapes decline.
    let (mut eg, outer) = lora_graph(&[8, 16], &[8, 17], None, None);
    assert!(apply(&mut eg, "affine_branch_lora_merge").is_empty());
    assert_eq!(node_ops(&mut eg, outer), vec!["add".to_string()]);
}

#[allow(clippy::too_many_arguments)]
fn double_affine_graph(
    a_dims: Option<Vec<i64>>,
    b_dims: &[i64],
    w_dims: &[i64],
    b2_dims: &[i64],
    a_bounds: Option<(f64, f64, bool)>,
    b_bounds: Option<(f64, f64, bool)>,
    w_bounds: Option<(f64, f64, bool)>,
    b2_bounds: Option<(f64, f64, bool)>,
) -> (EGraph, usize, usize, usize, usize, usize, usize) {
    let mut eg = EGraph::new();
    let x = leaf(&mut eg, "x", &[4, 8], false);
    let mk =
        |eg: &mut EGraph, name: &str, dims: Option<Vec<i64>>, bounds: Option<(f64, f64, bool)>| {
            typed_leaf(
                eg,
                name,
                dims.map(|d| dims_of_ints(&d)),
                Some("torch.float32"),
                bounds.is_some(),
                None,
                bounds,
            )
        };
    let a = mk(&mut eg, "a", a_dims.clone(), a_bounds);
    let b = mk(&mut eg, "b", Some(b_dims.to_vec()), b_bounds);
    let w = mk(&mut eg, "w", Some(w_dims.to_vec()), w_bounds);
    let b2 = mk(&mut eg, "b2", Some(b2_dims.to_vec()), b2_bounds);
    let m1 = add_op(&mut eg, "matmul", vec![x, a], Vec::new(), &[4, 16]);
    let left = add_op(&mut eg, "add", vec![m1, w], Vec::new(), &[4, 16]);
    let m2 = add_op(&mut eg, "matmul", vec![x, b], Vec::new(), &[4, 16]);
    let right = add_op(&mut eg, "add", vec![m2, b2], Vec::new(), &[4, 16]);
    let outer = add_op(&mut eg, "add", vec![left, right], Vec::new(), &[4, 16]);
    (eg, outer, x, a, b, w, b2)
}

#[test]
fn double_affine_branch_merge_fires_and_declines() {
    // Happy path, plus a broadcastable second bias ([16] with [1]).
    for b2_dims in [&[16][..], &[1][..]] {
        let (mut eg, outer, _, _, _, _, _) = double_affine_graph(
            Some(vec![8, 16]),
            &[8, 16],
            &[16],
            b2_dims,
            None,
            None,
            None,
            None,
        );
        assert_eq!(
            apply(&mut eg, "double_affine_branch_merge"),
            vec!["double_affine_branch_merge"],
            "b2={b2_dims:?}"
        );
        assert!(has_op(&mut eg, outer, "add"));
    }

    // Weight shape mismatch declines.
    let (mut eg, _, _, _, _, _, _) = double_affine_graph(
        Some(vec![8, 17]),
        &[8, 16],
        &[16],
        &[16],
        None,
        None,
        None,
        None,
    );
    assert!(apply(&mut eg, "double_affine_branch_merge").is_empty());
    // Incompatible bias shapes (no broadcast) decline.
    let (mut eg, _, _, _, _, _, _) = double_affine_graph(
        Some(vec![8, 16]),
        &[8, 16],
        &[16],
        &[17],
        None,
        None,
        None,
        None,
    );
    assert!(apply(&mut eg, "double_affine_branch_merge").is_empty());
    // Unknown first weight shape declines.
    let (mut eg, _, _, _, _, _, _) =
        double_affine_graph(None, &[8, 16], &[16], &[16], None, None, None, None);
    assert!(apply(&mut eg, "double_affine_branch_merge").is_empty());

    // Overflowing A+B weights refuse; overflowing b1+b2 biases refuse.
    let huge = Some((2e38, 2e38, false));
    let (mut eg, _, _, _, _, _, _) = double_affine_graph(
        Some(vec![8, 16]),
        &[8, 16],
        &[16],
        &[16],
        huge,
        huge,
        None,
        None,
    );
    assert!(apply(&mut eg, "double_affine_branch_merge").is_empty());
    let (mut eg, _, _, _, _, _, _) = double_affine_graph(
        Some(vec![8, 16]),
        &[8, 16],
        &[16],
        &[16],
        None,
        None,
        huge,
        huge,
    );
    assert!(apply(&mut eg, "double_affine_branch_merge").is_empty());

    // Missing b2 binding declines directly.
    let (mut eg, outer, x, a, b, w, b2) = double_affine_graph(
        Some(vec![8, 16]),
        &[8, 16],
        &[16],
        &[16],
        None,
        None,
        None,
        None,
    );
    assert!(apply_rule(
        &mut eg,
        "double_affine_branch_merge",
        outer,
        &subst_of(&[("x", x), ("y", a), ("z", b), ("w", w)])
    )
    .is_none());
    let _ = b2;
}

fn layout_node(eg: &mut EGraph, op: &str, child: usize, attrs: Vec<Attr>, dims: &[i64]) -> usize {
    eg.add(ENode::new(op, vec![child], attrs), Some(meta(dims, false)))
}

#[test]
fn layout_canonical_composes_chains_for_every_op() {
    // Permute chain composing to the identity.
    let mut eg = EGraph::new();
    let x = leaf(&mut eg, "x", &[2, 3, 4], false);
    let p1 = layout_node(
        &mut eg,
        "permute",
        x,
        vec![tuple_ints(&[1, 2, 0])],
        &[3, 4, 2],
    );
    let p2 = layout_node(
        &mut eg,
        "permute",
        p1,
        vec![tuple_ints(&[1, 2, 0])],
        &[4, 2, 3],
    );
    let p3 = layout_node(
        &mut eg,
        "permute",
        p2,
        vec![tuple_ints(&[1, 2, 0])],
        &[2, 3, 4],
    );
    assert_eq!(
        apply(&mut eg, "layout_canonical_permute"),
        vec!["layout_canonical_permute"]
    );
    assert_eq!(eg.find(p3), eg.find(x));

    // Double transpose cancels; reshape->flatten->unflatten round-trips.
    let t = layout_node(
        &mut eg,
        "transpose",
        x,
        vec![Attr::Int(0), Attr::Int(1)],
        &[3, 2, 4],
    );
    let tt = layout_node(
        &mut eg,
        "transpose",
        t,
        vec![Attr::Int(0), Attr::Int(1)],
        &[2, 3, 4],
    );
    // The reference test saturates the whole layout rule set here: on the
    // class already merged by the permute chain, the transpose rule alone
    // composes onto an intermediate layout, and the remaining layout rules
    // are what repair the root back to x.
    let layout_rules: Vec<String> = names()
        .into_iter()
        .filter(|name| name.starts_with("layout_"))
        .collect();
    let triggered = saturate(&mut eg, &layout_rules, 8, 2500);
    assert!(triggered.contains(&"layout_canonical_transpose".to_string()));
    assert_eq!(eg.find(tt), eg.find(x));
    let reshaped = layout_node(&mut eg, "reshape", x, vec![tuple_ints(&[6, 4])], &[6, 4]);
    let flattened = layout_node(
        &mut eg,
        "flatten",
        reshaped,
        vec![Attr::Int(0), Attr::Int(1)],
        &[24],
    );
    let unflattened = layout_node(
        &mut eg,
        "unflatten",
        flattened,
        vec![Attr::Int(0), tuple_ints(&[2, 3, 4])],
        &[2, 3, 4],
    );
    let triggered = saturate(&mut eg, &layout_rules, 8, 2500);
    assert!(triggered.contains(&"layout_canonical_flatten".to_string()));
    assert!(triggered.contains(&"layout_canonical_unflatten".to_string()));
    assert_eq!(eg.find(unflattened), eg.find(x));

    // Unsqueeze materialises a slot over the base; squeeze returns to it.
    let mut eg = EGraph::new();
    let x = leaf(&mut eg, "x", &[2, 3], false);
    let unsq = layout_node(&mut eg, "unsqueeze", x, vec![Attr::Int(1)], &[2, 1, 3]);
    assert_eq!(
        apply(&mut eg, "layout_canonical_unsqueeze"),
        vec!["layout_canonical_unsqueeze"]
    );
    let (base, layout) = class_layout(&mut eg, unsq).unwrap();
    assert_eq!(eg.find(base), eg.find(x));
    assert_eq!(layout.shape, sym_shape(&[2, 1, 3]));

    let mut eg = EGraph::new();
    let x = leaf(&mut eg, "x", &[2, 1, 3], false);
    let sq = layout_node(&mut eg, "squeeze", x, vec![Attr::Int(1)], &[2, 3]);
    assert_eq!(
        apply(&mut eg, "layout_canonical_squeeze"),
        vec!["layout_canonical_squeeze"]
    );
    // The squeezed shape is a layout slot over x, not x itself.
    assert!(has_op(&mut eg, sq, "layout"));
    let (base, layout) = class_layout(&mut eg, sq).unwrap();
    assert_eq!(eg.find(base), eg.find(x));
    assert_eq!(layout.shape, sym_shape(&[2, 3]));
    // Squeeze with no attribute removes every unit axis the same way.
    let bare = eg.add(
        ENode::new("squeeze", vec![x], Vec::new()),
        Some(meta(&[2, 3], false)),
    );
    assert_eq!(
        apply(&mut eg, "layout_canonical_squeeze"),
        vec!["layout_canonical_squeeze"]
    );
    assert_eq!(eg.find(bare), eg.find(sq));
    // Flatten with no attributes merges the whole shape through the slot map.
    let flat = eg.add(
        ENode::new("flatten", vec![x], Vec::new()),
        Some(meta(&[6], false)),
    );
    assert_eq!(
        apply(&mut eg, "layout_canonical_flatten"),
        vec!["layout_canonical_flatten"]
    );
    let (base, layout) = class_layout(&mut eg, flat).unwrap();
    assert_eq!(eg.find(base), eg.find(x));
    assert_eq!(layout.shape, sym_shape(&[6]));
}

#[test]
fn layout_canonical_declines_malformed_or_unrepresentable_nodes() {
    // Child shape is non-monomial: no slot layout exists to compose onto.
    let mut eg = EGraph::new();
    let x = typed_leaf(
        &mut eg,
        "x",
        Some(vec![Dim::Other("B+C".to_string()), Dim::Int(3)]),
        Some("torch.float32"),
        false,
        None,
        None,
    );
    layout_node(&mut eg, "permute", x, vec![tuple_ints(&[1, 0])], &[3, 3]);
    assert!(apply(&mut eg, "layout_canonical_permute").is_empty());

    // A permute tuple of the wrong length does not compose.
    let mut eg = EGraph::new();
    let x = leaf(&mut eg, "x", &[2, 3, 4], false);
    layout_node(
        &mut eg,
        "permute",
        x,
        vec![tuple_ints(&[1, 0, 5])],
        &[3, 2, 4],
    );
    assert!(apply(&mut eg, "layout_canonical_permute").is_empty());

    // A squeeze with a non-integer attribute does not compose.
    let mut eg = EGraph::new();
    let x = leaf(&mut eg, "x", &[2, 1, 3], false);
    eg.add(
        ENode::new("squeeze", vec![x], vec![Attr::Str("a".to_string())]),
        Some(meta(&[2, 3], false)),
    );
    assert!(apply(&mut eg, "layout_canonical_squeeze").is_empty());

    // Direct probe: a layout node with no arguments is skipped.
    let mut eg = EGraph::new();
    let x = leaf(&mut eg, "x", &[2, 3], false);
    let cid = eg.add(
        ENode::new("permute", Vec::new(), vec![tuple_ints(&[1, 0])]),
        Some(meta(&[2, 3], false)),
    );
    assert!(apply_rule(
        &mut eg,
        "layout_canonical_permute",
        cid,
        &subst_of(&[("x", x)])
    )
    .is_none());
}

fn outer_layout(eg: &mut EGraph, layout_op: &str, child: usize) -> (usize, Vec<i64>) {
    match layout_op {
        "transpose" => (
            layout_node(
                eg,
                "transpose",
                child,
                vec![Attr::Int(0), Attr::Int(2)],
                &[4, 3, 2],
            ),
            vec![4, 3, 2],
        ),
        "permute" => (
            layout_node(
                eg,
                "permute",
                child,
                vec![tuple_ints(&[2, 0, 1])],
                &[4, 2, 3],
            ),
            vec![4, 2, 3],
        ),
        _ => (
            layout_node(eg, "reshape", child, vec![tuple_ints(&[6, 4])], &[6, 4]),
            vec![6, 4],
        ),
    }
}

#[test]
fn layout_pushdown_unary_fires_for_every_combination() {
    for layout_op in ["transpose", "permute", "reshape"] {
        for ew_op in ["relu", "gelu", "silu", "neg"] {
            let mut eg = EGraph::new();
            let x = leaf(&mut eg, "x", &[2, 3, 4], false);
            let active = add_op(&mut eg, ew_op, vec![x], Vec::new(), &[2, 3, 4]);
            let (outer, _) = outer_layout(&mut eg, layout_op, active);
            let rule = format!("layout_pushdown_{layout_op}_{ew_op}");
            assert_eq!(apply(&mut eg, &rule), vec![rule], "{layout_op}/{ew_op}");
            assert!(has_op(&mut eg, outer, ew_op), "{layout_op}/{ew_op}");
        }
    }
}

#[test]
fn layout_pushdown_binary_fires_for_scalars_both_orders() {
    for layout_op in ["transpose", "permute", "reshape"] {
        for ew_op in ["mul", "add"] {
            for scalar_first in [false, true] {
                let mut eg = EGraph::new();
                let x = leaf(&mut eg, "x", &[2, 3, 4], false);
                let s = scalar(&mut eg, 2.0);
                let args = if scalar_first { vec![s, x] } else { vec![x, s] };
                let combined = add_op(&mut eg, ew_op, args, Vec::new(), &[2, 3, 4]);
                let (outer, _) = outer_layout(&mut eg, layout_op, combined);
                let rule = format!("layout_pushdown_{layout_op}_{ew_op}");
                assert_eq!(
                    apply(&mut eg, &rule),
                    vec![rule],
                    "{layout_op}/{ew_op}/{scalar_first}"
                );
                assert!(has_op(&mut eg, outer, ew_op));
            }
        }
    }
}

#[test]
fn layout_pushdown_binary_broadcast_adjusts_the_other_operand() {
    for layout_op in ["transpose", "permute"] {
        for bias_dims in [&[4][..], &[1, 1, 4][..]] {
            let mut eg = EGraph::new();
            let x = leaf(&mut eg, "x", &[2, 3, 4], false);
            let bias = typed_leaf(
                &mut eg,
                "bias",
                Some(dims_of_ints(bias_dims)),
                Some("torch.float32"),
                true,
                None,
                None,
            );
            let combined = add_op(&mut eg, "mul", vec![x, bias], Vec::new(), &[2, 3, 4]);
            let (outer, _) = outer_layout(&mut eg, layout_op, combined);
            let rule = format!("layout_pushdown_{layout_op}_mul");
            assert_eq!(
                apply(&mut eg, &rule),
                vec![rule],
                "{layout_op}/{bias_dims:?}"
            );
            let pushed = nodes_vec(&mut eg, outer)
                .into_iter()
                .filter(|node| node.op == "mul")
                .next_back()
                .expect("pushed mul exists");
            // The broadcast operand was re-laid-out, not reused raw.
            assert!(!pushed.args.contains(&eg.find(bias)), "{layout_op}");
            assert!(!pushed.args.contains(&eg.find(x)), "{layout_op}");
        }
    }

    // An all-ones broadcast operand rides through unchanged.
    let mut eg = EGraph::new();
    let x = leaf(&mut eg, "x", &[2, 3, 4], false);
    let ones = typed_leaf(
        &mut eg,
        "ones",
        Some(dims_of_ints(&[1, 1, 1])),
        Some("torch.float32"),
        true,
        None,
        None,
    );
    let combined = add_op(&mut eg, "mul", vec![x, ones], Vec::new(), &[2, 3, 4]);
    let (outer, _) = outer_layout(&mut eg, "transpose", combined);
    assert_eq!(
        apply(&mut eg, "layout_pushdown_transpose_mul"),
        vec!["layout_pushdown_transpose_mul"]
    );
    let pushed = nodes_vec(&mut eg, outer)
        .into_iter()
        .filter(|node| node.op == "mul")
        .next_back()
        .expect("pushed mul exists");
    assert!(pushed.args.contains(&eg.find(ones)));

    // A reshape-moved operand has no permutation for a real broadcast: decline.
    let mut eg = EGraph::new();
    let x = leaf(&mut eg, "x", &[2, 3, 4], false);
    let bias = typed_leaf(
        &mut eg,
        "bias",
        Some(dims_of_ints(&[4])),
        Some("torch.float32"),
        true,
        None,
        None,
    );
    let combined = add_op(&mut eg, "mul", vec![x, bias], Vec::new(), &[2, 3, 4]);
    let (outer, _) = outer_layout(&mut eg, "reshape", combined);
    assert!(apply(&mut eg, "layout_pushdown_reshape_mul").is_empty());
    assert!(
        !has_op(&mut eg, outer, "mul") || node_ops(&mut eg, outer) == vec!["reshape".to_string()]
    );

    // A broadcast operand of higher rank than the moved layout declines.
    let mut eg = EGraph::new();
    let x = leaf(&mut eg, "x", &[2, 3, 4], false);
    let bias = typed_leaf(
        &mut eg,
        "bias",
        Some(dims_of_ints(&[1, 1, 1, 4])),
        Some("torch.float32"),
        true,
        None,
        None,
    );
    let combined = add_op(&mut eg, "mul", vec![x, bias], Vec::new(), &[2, 3, 4]);
    let (outer, _) = outer_layout(&mut eg, "transpose", combined);
    assert!(apply(&mut eg, "layout_pushdown_transpose_mul").is_empty());
    let _ = outer;

    // A zero-extent broadcast operand cannot build an identity layout: decline.
    let mut eg = EGraph::new();
    let x = leaf(&mut eg, "x", &[2, 3, 4], false);
    let bias = typed_leaf(
        &mut eg,
        "bias",
        Some(dims_of_ints(&[0, 4])),
        Some("torch.float32"),
        true,
        None,
        None,
    );
    let combined = add_op(&mut eg, "mul", vec![x, bias], Vec::new(), &[2, 3, 4]);
    let (outer, _) = outer_layout(&mut eg, "transpose", combined);
    assert!(apply(&mut eg, "layout_pushdown_transpose_mul").is_empty());
    let _ = outer;

    // An unknown-shape broadcast operand declines on the concrete probe.
    let mut eg = EGraph::new();
    let x = leaf(&mut eg, "x", &[2, 3, 4], false);
    let bias = eg_add_unknown_shape(&mut eg, "bias");
    let combined = add_op(&mut eg, "mul", vec![x, bias], Vec::new(), &[2, 3, 4]);
    let (outer, _) = outer_layout(&mut eg, "transpose", combined);
    assert!(apply(&mut eg, "layout_pushdown_transpose_mul").is_empty());
    let _ = outer;
}

#[test]
fn layout_pushdown_second_candidate_fires_when_first_cannot_move() {
    // x is rank-2, so transpose(0, 2) cannot move it (out of range for its
    // layout); y is rank-3 and moves, with x adjusted as the other operand.
    let mut eg = EGraph::new();
    let x = leaf(&mut eg, "x", &[3, 4], false);
    let y = leaf(&mut eg, "y", &[2, 3, 4], false);
    let combined = add_op(&mut eg, "mul", vec![x, y], Vec::new(), &[2, 3, 4]);
    let outer = layout_node(
        &mut eg,
        "transpose",
        combined,
        vec![Attr::Int(0), Attr::Int(2)],
        &[4, 3, 2],
    );
    assert_eq!(
        apply(&mut eg, "layout_pushdown_transpose_mul"),
        vec!["layout_pushdown_transpose_mul"]
    );
    let pushed = nodes_vec(&mut eg, outer)
        .into_iter()
        .filter(|node| node.op == "mul")
        .next_back()
        .expect("pushed mul exists");
    // main_first = false: the moved y operand is the second argument, as a
    // permute slot; the adjusted x operand carries a unit axis, so its slot
    // is a canonical layout node rather than a plain permute.
    assert!(has_op(&mut eg, pushed.args[0], "layout"));
    assert!(has_op(&mut eg, pushed.args[1], "permute"));
}

#[test]
fn layout_pushdown_direct_declines_cover_every_guard() {
    // Layout node with no arguments.
    let mut eg = EGraph::new();
    let x = leaf(&mut eg, "x", &[4], false);
    let cid = eg.add(
        ENode::new("transpose", Vec::new(), vec![Attr::Int(0), Attr::Int(1)]),
        Some(meta(&[4], false)),
    );
    assert!(apply_rule(
        &mut eg,
        "layout_pushdown_transpose_relu",
        cid,
        &subst_of(&[("x", x)])
    )
    .is_none());

    // No elementwise node under the layout node.
    let mut eg = EGraph::new();
    let x = leaf(&mut eg, "x", &[2, 3], false);
    let outer = layout_node(
        &mut eg,
        "transpose",
        x,
        vec![Attr::Int(0), Attr::Int(1)],
        &[3, 2],
    );
    assert!(apply_rule(
        &mut eg,
        "layout_pushdown_transpose_relu",
        outer,
        &subst_of(&[("x", x)])
    )
    .is_none());

    // Binary inner node with the wrong arity.
    let mut eg = EGraph::new();
    let x = leaf(&mut eg, "x", &[2, 3], false);
    let y = leaf(&mut eg, "y", &[2, 3], false);
    let inner = add_op(&mut eg, "mul", vec![x], Vec::new(), &[2, 3]);
    let outer = layout_node(
        &mut eg,
        "transpose",
        inner,
        vec![Attr::Int(0), Attr::Int(1)],
        &[3, 2],
    );
    assert!(apply_rule(
        &mut eg,
        "layout_pushdown_transpose_mul",
        outer,
        &subst_of(&[("x", x), ("y", y)])
    )
    .is_none());

    // Unary inner node over a different operand than the bound x.
    let mut eg = EGraph::new();
    let x = leaf(&mut eg, "x", &[2, 3], false);
    let other = leaf(&mut eg, "other", &[2, 3], false);
    let inner = add_op(&mut eg, "relu", vec![other], Vec::new(), &[2, 3]);
    let outer = layout_node(
        &mut eg,
        "transpose",
        inner,
        vec![Attr::Int(0), Attr::Int(1)],
        &[3, 2],
    );
    assert!(apply_rule(
        &mut eg,
        "layout_pushdown_transpose_relu",
        outer,
        &subst_of(&[("x", x)])
    )
    .is_none());

    // Binary inner operands are neither (x, y) nor (y, x).
    let mut eg = EGraph::new();
    let x = leaf(&mut eg, "x", &[2, 3], false);
    let a = leaf(&mut eg, "a", &[2, 3], false);
    let b = leaf(&mut eg, "b", &[2, 3], false);
    let inner = add_op(&mut eg, "mul", vec![a, b], Vec::new(), &[2, 3]);
    let outer = layout_node(
        &mut eg,
        "transpose",
        inner,
        vec![Attr::Int(0), Attr::Int(1)],
        &[3, 2],
    );
    assert!(apply_rule(
        &mut eg,
        "layout_pushdown_transpose_mul",
        outer,
        &subst_of(&[("x", x), ("y", a)])
    )
    .is_none());

    // Binary rule without a y binding.
    let mut eg = EGraph::new();
    let x = leaf(&mut eg, "x", &[2, 3], false);
    let y = leaf(&mut eg, "y", &[2, 3], false);
    let inner = add_op(&mut eg, "mul", vec![x, y], Vec::new(), &[2, 3]);
    let outer = layout_node(
        &mut eg,
        "transpose",
        inner,
        vec![Attr::Int(0), Attr::Int(1)],
        &[3, 2],
    );
    assert!(apply_rule(
        &mut eg,
        "layout_pushdown_transpose_mul",
        outer,
        &subst_of(&[("x", x)])
    )
    .is_none());

    // The moved operand has no slot layout (non-monomial shape).
    let mut eg = EGraph::new();
    let x = typed_leaf(
        &mut eg,
        "x",
        Some(vec![Dim::Other("B+C".to_string()), Dim::Int(3)]),
        Some("torch.float32"),
        false,
        None,
        None,
    );
    let inner = eg.add(
        ENode::new("relu", vec![x], Vec::new()),
        Some(meta(&[3, 3], false)),
    );
    let outer = layout_node(
        &mut eg,
        "transpose",
        inner,
        vec![Attr::Int(0), Attr::Int(1)],
        &[3, 3],
    );
    assert!(apply_rule(
        &mut eg,
        "layout_pushdown_transpose_relu",
        outer,
        &subst_of(&[("x", x)])
    )
    .is_none());

    // The layout node cannot be applied to the operand's layout (bad axis).
    let mut eg = EGraph::new();
    let x = leaf(&mut eg, "x", &[2, 3], false);
    let inner = add_op(&mut eg, "relu", vec![x], Vec::new(), &[2, 3]);
    let outer = layout_node(
        &mut eg,
        "transpose",
        inner,
        vec![Attr::Int(0), Attr::Int(5)],
        &[3, 2],
    );
    assert!(apply_rule(
        &mut eg,
        "layout_pushdown_transpose_relu",
        outer,
        &subst_of(&[("x", x)])
    )
    .is_none());
}

#[allow(clippy::too_many_arguments)]
fn ln_graph(
    in_dims: Option<Vec<Dim>>,
    affine_dims: &[Vec<i64>],
    normalized_attr: Attr,
    cudnn_attr: Attr,
    ln_attr_count: usize,
    extra_arg: bool,
    in_dtype: &str,
    ln_dtype: Option<&str>,
    cid_dtype: Option<&str>,
    outer_op: &str,
    outer_attrs: Vec<Attr>,
    outer_dims: &[i64],
    with_ln: bool,
) -> (EGraph, usize, usize) {
    let mut eg = EGraph::new();
    let input = typed_leaf(
        &mut eg,
        "x",
        in_dims.clone(),
        Some(in_dtype),
        false,
        None,
        None,
    );
    let child = if with_ln {
        let mut args = vec![input];
        for (index, dims) in affine_dims.iter().enumerate() {
            let affine = leaf(&mut eg, &format!("a{index}"), dims, false);
            args.push(affine);
        }
        if extra_arg {
            let extra = leaf(&mut eg, "extra", &[8], false);
            args.push(extra);
        }
        let mut attrs = vec![normalized_attr, Attr::float(1e-5), cudnn_attr];
        attrs.truncate(ln_attr_count);
        eg.add(
            ENode::new("layer_norm", args, attrs),
            Some(meta_full(in_dims.clone(), ln_dtype, false, None, None)),
        )
    } else {
        input
    };
    let cid = eg.add(
        ENode::new(outer_op, vec![child], outer_attrs),
        Some(meta_full(
            Some(dims_of_ints(outer_dims)),
            cid_dtype,
            false,
            None,
            None,
        )),
    );
    (eg, cid, child)
}

fn ln_happy_graph(outer_op: &str) -> (EGraph, usize, usize, usize, usize) {
    // Returns (eg, cid, ln_cid, input, first affine w) for the standard
    // (2, 6, 8) -> layer_norm((8,), w, b) -> outer shape.
    let (outer_attrs, outer_dims): (Vec<Attr>, &[i64]) = match outer_op {
        "transpose" => (vec![Attr::Int(0), Attr::Int(1)], &[6, 2, 8]),
        "permute" => (vec![tuple_ints(&[1, 0, 2])], &[6, 2, 8]),
        _ => (vec![tuple_ints(&[2, 3, 2, 8])], &[2, 3, 2, 8]),
    };
    let (mut eg, cid, ln) = ln_graph(
        Some(dims_of_ints(&[2, 6, 8])),
        &[vec![8], vec![8]],
        tuple_ints(&[8]),
        Attr::Int(0),
        3,
        false,
        "torch.float32",
        Some("torch.float32"),
        Some("torch.float32"),
        outer_op,
        outer_attrs,
        outer_dims,
        true,
    );
    let ln_root = eg.find(ln);
    let ln_node = eg
        .class(ln_root)
        .and_then(|class| class.nodes.iter().find(|n| n.op == "layer_norm").cloned())
        .unwrap();
    let input = ln_node.args[0];
    let w = ln_node.args[1];
    (eg, cid, ln, input, w)
}

#[test]
fn layer_norm_outer_layout_commutes_for_every_outer_op() {
    for outer_op in ["transpose", "permute", "reshape"] {
        let (mut eg, cid, ln, input, w) = ln_happy_graph(outer_op);
        let rule = format!("layer_norm_{outer_op}_outer");
        assert_eq!(apply(&mut eg, &rule), vec![rule], "{outer_op}");
        let cid_root = eg.find(cid);
        let pushed = nodes_vec(&mut eg, cid_root)
            .into_iter()
            .filter(|node| node.op == "layer_norm")
            .next_back()
            .expect("pushed layer_norm exists");
        assert_ne!(eg.find(pushed.args[0]), eg.find(input), "{outer_op}");
        assert_eq!(eg.find(pushed.args[1]), eg.find(w), "{outer_op}");
        let _ = ln;
    }

    // Negative transpose/permute axes normalise to the same outer swap.
    for (op, attrs) in [
        ("transpose", vec![Attr::Int(-3), Attr::Int(-2)]),
        ("permute", vec![tuple_ints(&[-2, -3, -1])]),
    ] {
        let (mut eg, cid, ln) = ln_graph(
            Some(dims_of_ints(&[2, 6, 8])),
            &[],
            tuple_ints(&[8]),
            Attr::Int(0),
            3,
            false,
            "torch.float32",
            Some("torch.float32"),
            Some("torch.float32"),
            op,
            attrs,
            &[6, 2, 8],
            true,
        );
        let rule = format!("layer_norm_{op}_outer");
        assert_eq!(apply(&mut eg, &rule), vec![rule], "{op}");
        assert!(has_op(&mut eg, cid, "layer_norm"));
        let _ = ln;
    }

    // An inferred reshape extent resolving to the input shape pushes the
    // original layer_norm node, merging the outer class into the LN class.
    let (mut eg, cid, ln) = ln_graph(
        Some(dims_of_ints(&[2, 6, 8])),
        &[],
        tuple_ints(&[8]),
        Attr::Int(0),
        3,
        false,
        "torch.float32",
        Some("torch.float32"),
        Some("torch.float32"),
        "reshape",
        vec![tuple_ints(&[2, -1, 8])],
        &[2, 6, 8],
        true,
    );
    assert_eq!(
        apply(&mut eg, "layer_norm_reshape_outer"),
        vec!["layer_norm_reshape_outer"]
    );
    assert_eq!(eg.find(cid), eg.find(ln));
}

#[test]
fn layer_norm_outer_compose_falls_back_to_a_direct_layout_node() {
    // The LN input is itself a reshape split of a (6, 8) base into
    // (2, 3, 8); swapping its first two axes would reorder the split
    // base axis's own blocks, so the slot composition declines and the
    // pushed form carries a direct transpose node over the input instead.
    let mut eg = EGraph::new();
    let base = leaf(&mut eg, "base", &[6, 8], false);
    let input = layout_node(
        &mut eg,
        "reshape",
        base,
        vec![tuple_ints(&[2, 3, 8])],
        &[2, 3, 8],
    );
    let ln = eg.add(
        ENode::new(
            "layer_norm",
            vec![input],
            vec![tuple_ints(&[8]), Attr::float(1e-5), Attr::Int(0)],
        ),
        Some(meta(&[2, 3, 8], false)),
    );
    let cid = layout_node(
        &mut eg,
        "transpose",
        ln,
        vec![Attr::Int(0), Attr::Int(1)],
        &[3, 2, 8],
    );
    assert_eq!(
        apply(&mut eg, "layer_norm_transpose_outer"),
        vec!["layer_norm_transpose_outer"]
    );
    let pushed = nodes_vec(&mut eg, cid)
        .into_iter()
        .filter(|node| node.op == "layer_norm")
        .next_back()
        .expect("pushed layer_norm exists");
    assert!(has_op(&mut eg, pushed.args[0], "transpose"));
    assert!(!has_op(&mut eg, pushed.args[0], "layout"));
}

#[test]
fn layer_norm_outer_declines_cover_every_guard() {
    let f32 = "torch.float32";

    // Attr arity 2 and cudnn truthy decline.
    for (normalized, count, cudnn) in [
        (tuple_ints(&[8]), 2usize, Attr::Int(0)),
        (tuple_ints(&[8]), 3, Attr::Int(1)),
        (Attr::Int(8), 3, Attr::Int(0)),
        (tuple_ints(&[]), 3, Attr::Int(0)),
    ] {
        let (mut eg, _cid, ln) = ln_graph(
            Some(dims_of_ints(&[2, 6, 8])),
            &[],
            normalized,
            cudnn,
            count,
            false,
            f32,
            Some(f32),
            Some(f32),
            "transpose",
            vec![Attr::Int(0), Attr::Int(1)],
            &[6, 2, 8],
            true,
        );
        assert!(apply(&mut eg, "layer_norm_transpose_outer").is_empty());
        assert_eq!(node_ops(&mut eg, ln), vec!["layer_norm".to_string()]);
    }

    // Normalized shape longer than the input rank.
    let (mut eg, _, ln) = ln_graph(
        Some(dims_of_ints(&[8])),
        &[],
        tuple_ints(&[2, 8]),
        Attr::Int(0),
        3,
        false,
        f32,
        Some(f32),
        Some(f32),
        "transpose",
        vec![Attr::Int(0), Attr::Int(0)],
        &[8],
        true,
    );
    assert!(apply(&mut eg, "layer_norm_transpose_outer").is_empty());
    assert_eq!(node_ops(&mut eg, ln), vec!["layer_norm".to_string()]);

    // Suffix mismatch between input shape and normalized shape.
    let (mut eg, _, _) = ln_graph(
        Some(dims_of_ints(&[2, 6, 4])),
        &[],
        tuple_ints(&[8]),
        Attr::Int(0),
        3,
        false,
        f32,
        Some(f32),
        Some(f32),
        "transpose",
        vec![Attr::Int(0), Attr::Int(1)],
        &[6, 2, 4],
        true,
    );
    assert!(apply(&mut eg, "layer_norm_transpose_outer").is_empty());

    // Affine operand shape mismatch.
    let (mut eg, _, _) = ln_graph(
        Some(dims_of_ints(&[2, 6, 8])),
        &[vec![4]],
        tuple_ints(&[8]),
        Attr::Int(0),
        3,
        false,
        f32,
        Some(f32),
        Some(f32),
        "transpose",
        vec![Attr::Int(0), Attr::Int(1)],
        &[6, 2, 8],
        true,
    );
    assert!(apply(&mut eg, "layer_norm_transpose_outer").is_empty());

    // LN node with four arguments declines on the arity guard.
    let (mut eg, _, _) = ln_graph(
        Some(dims_of_ints(&[2, 6, 8])),
        &[vec![8], vec![8]],
        tuple_ints(&[8]),
        Attr::Int(0),
        3,
        true,
        f32,
        Some(f32),
        Some(f32),
        "transpose",
        vec![Attr::Int(0), Attr::Int(1)],
        &[6, 2, 8],
        true,
    );
    assert!(apply(&mut eg, "layer_norm_transpose_outer").is_empty());

    // Unknown input shape declines.
    let (mut eg, _, _) = ln_graph(
        None,
        &[],
        tuple_ints(&[8]),
        Attr::Int(0),
        3,
        false,
        f32,
        Some(f32),
        Some(f32),
        "transpose",
        vec![Attr::Int(0), Attr::Int(1)],
        &[6, 2, 8],
        true,
    );
    assert!(apply(&mut eg, "layer_norm_transpose_outer").is_empty());

    // Dtype guards: empty result tag, result/input mismatch, LN-class mismatch.
    for (in_dtype, ln_dtype, cid_dtype) in [
        (f32, Some(f32), None),
        (f32, Some(f32), Some("torch.float64")),
        (f32, Some("torch.float16"), Some(f32)),
    ] {
        let (mut eg, _, _) = ln_graph(
            Some(dims_of_ints(&[2, 6, 8])),
            &[],
            tuple_ints(&[8]),
            Attr::Int(0),
            3,
            false,
            in_dtype,
            ln_dtype,
            cid_dtype,
            "transpose",
            vec![Attr::Int(0), Attr::Int(1)],
            &[6, 2, 8],
            true,
        );
        assert!(apply(&mut eg, "layer_norm_transpose_outer").is_empty());
    }

    // Transpose guards: attr arity, non-integer attr, out-of-range axis,
    // and an axis touching the normalized suffix.
    for attrs in [
        vec![Attr::Int(0)],
        vec![Attr::Int(0), Attr::Str("a".to_string())],
        vec![Attr::Int(0), Attr::Int(7)],
        vec![Attr::Int(1), Attr::Int(2)],
    ] {
        let (mut eg, _, _) = ln_graph(
            Some(dims_of_ints(&[2, 6, 8])),
            &[],
            tuple_ints(&[8]),
            Attr::Int(0),
            3,
            false,
            f32,
            Some(f32),
            Some(f32),
            "transpose",
            attrs,
            &[6, 2, 8],
            true,
        );
        assert!(apply(&mut eg, "layer_norm_transpose_outer").is_empty());
    }

    // Permute guards: wrong length, out-of-range, duplicate, suffix contact.
    for perm in [&[0, 1][..], &[1, 0, 9][..], &[0, 0, 2][..], &[0, 2, 1][..]] {
        let (mut eg, _, _) = ln_graph(
            Some(dims_of_ints(&[2, 6, 8])),
            &[],
            tuple_ints(&[8]),
            Attr::Int(0),
            3,
            false,
            f32,
            Some(f32),
            Some(f32),
            "permute",
            vec![tuple_ints(perm)],
            &[6, 2, 8],
            true,
        );
        assert!(
            apply(&mut eg, "layer_norm_permute_outer").is_empty(),
            "{perm:?}"
        );
    }

    // Reshape guards: missing target, double/other-negative inference,
    // overflowing known product, zero known product, indivisible inference,
    // exact-product mismatch, and suffix mismatches.
    let reshape_targets: Vec<Vec<i64>> = vec![
        vec![2, -1, -1, 8],
        vec![2, -2, 8],
        vec![i64::MAX, 2, 8],
        vec![0, -1, 8],
        vec![7, -1, 8],
        vec![4, 8],
        vec![2, 48],
    ];
    for target in reshape_targets {
        let (mut eg, _, _) = ln_graph(
            Some(dims_of_ints(&[2, 6, 8])),
            &[],
            tuple_ints(&[8]),
            Attr::Int(0),
            3,
            false,
            f32,
            Some(f32),
            Some(f32),
            "reshape",
            vec![tuple_ints(&target)],
            &[2, 6, 8],
            true,
        );
        assert!(
            apply(&mut eg, "layer_norm_reshape_outer").is_empty(),
            "{target:?}"
        );
    }
    // Reshape target shorter than the normalized suffix.
    let (mut eg, _, _) = ln_graph(
        Some(dims_of_ints(&[2, 6, 8])),
        &[],
        tuple_ints(&[6, 8]),
        Attr::Int(0),
        3,
        false,
        f32,
        Some(f32),
        Some(f32),
        "reshape",
        vec![tuple_ints(&[48])],
        &[48],
        true,
    );
    assert!(apply(&mut eg, "layer_norm_reshape_outer").is_empty());
    // Reshape with no attributes at all.
    let (mut eg, _, _) = ln_graph(
        Some(dims_of_ints(&[2, 6, 8])),
        &[],
        tuple_ints(&[8]),
        Attr::Int(0),
        3,
        false,
        f32,
        Some(f32),
        Some(f32),
        "reshape",
        Vec::new(),
        &[2, 6, 8],
        true,
    );
    assert!(apply(&mut eg, "layer_norm_reshape_outer").is_empty());
    // Overflowing input extent product declines in the reshape total.
    let (mut eg, _, _) = ln_graph(
        Some(dims_of_ints(&[4_611_686_018_427_387_904, 8])),
        &[],
        tuple_ints(&[8]),
        Attr::Int(0),
        3,
        false,
        f32,
        Some(f32),
        Some(f32),
        "reshape",
        vec![tuple_ints(&[2, 8])],
        &[2, 8],
        true,
    );
    assert!(apply(&mut eg, "layer_norm_reshape_outer").is_empty());

    // Result class shape disagrees with the computed pushed shape.
    let (mut eg, _, _) = ln_graph(
        Some(dims_of_ints(&[2, 6, 8])),
        &[],
        tuple_ints(&[8]),
        Attr::Int(0),
        3,
        false,
        f32,
        Some(f32),
        Some(f32),
        "transpose",
        vec![Attr::Int(0), Attr::Int(1)],
        &[9, 9, 8],
        true,
    );
    assert!(apply(&mut eg, "layer_norm_transpose_outer").is_empty());

    // No layer_norm kernel under the outer layout.
    let (mut eg, _, _) = ln_graph(
        Some(dims_of_ints(&[2, 6, 8])),
        &[],
        tuple_ints(&[8]),
        Attr::Int(0),
        3,
        false,
        f32,
        Some(f32),
        Some(f32),
        "transpose",
        vec![Attr::Int(0), Attr::Int(1)],
        &[6, 2, 8],
        false,
    );
    assert!(apply(&mut eg, "layer_norm_transpose_outer").is_empty());

    // Direct probes: wrong child class, argument-less outer node, and a
    // zero-argument layer_norm node.
    let (mut eg, _cid, ln, _, _) = ln_happy_graph("transpose");
    let other = leaf(&mut eg, "other", &[2, 6, 8], false);
    let wrong_cid = layout_node(
        &mut eg,
        "transpose",
        other,
        vec![Attr::Int(0), Attr::Int(1)],
        &[6, 2, 8],
    );
    assert!(apply_rule(
        &mut eg,
        "layer_norm_transpose_outer",
        wrong_cid,
        &subst_of(&[("x", ln)])
    )
    .is_none());
    let empty_outer = eg.add(
        ENode::new("transpose", Vec::new(), vec![Attr::Int(0), Attr::Int(1)]),
        Some(meta(&[6, 2, 8], false)),
    );
    assert!(apply_rule(
        &mut eg,
        "layer_norm_transpose_outer",
        empty_outer,
        &subst_of(&[("x", ln)])
    )
    .is_none());
    let kernel0 = eg.add(
        ENode::new(
            "layer_norm",
            Vec::new(),
            vec![tuple_ints(&[8]), Attr::float(1e-5), Attr::Int(0)],
        ),
        Some(meta(&[2, 6, 8], false)),
    );
    let cid0 = layout_node(
        &mut eg,
        "transpose",
        kernel0,
        vec![Attr::Int(0), Attr::Int(1)],
        &[6, 2, 8],
    );
    assert!(apply_rule(
        &mut eg,
        "layer_norm_transpose_outer",
        cid0,
        &subst_of(&[("x", kernel0)])
    )
    .is_none());
}

#[allow(clippy::too_many_arguments)]
fn sdpa_graph(
    q_dims: Option<Vec<Dim>>,
    k_dims: Option<Vec<Dim>>,
    v_dims: Option<Vec<Dim>>,
    mask_dims: Option<Option<Vec<Dim>>>,
    sdpa_attrs: Vec<Attr>,
    sdpa_dtype: Option<&str>,
    cid_dtype: Option<&str>,
    outer_op: &str,
    outer_attrs: Vec<Attr>,
    cid_dims: &[i64],
    with_sdpa: bool,
    sdpa_arg_count: usize,
    extra_arg: bool,
) -> (EGraph, usize, usize, usize, Option<usize>) {
    let mut eg = EGraph::new();
    let f32 = Some("torch.float32");
    let q = typed_leaf(&mut eg, "q", q_dims.clone(), f32, false, None, None);
    let k = typed_leaf(&mut eg, "k", k_dims, f32, false, None, None);
    let v = typed_leaf(&mut eg, "v", v_dims, f32, false, None, None);
    let mask =
        mask_dims.map(|dims| typed_leaf(&mut eg, "m", dims, Some("torch.bool"), false, None, None));
    let child = if with_sdpa {
        let mut args = vec![q, k, v];
        if let Some(mask_cid) = mask {
            args.push(mask_cid);
        }
        if extra_arg {
            let extra = leaf(&mut eg, "extra", &[4], false);
            args.push(extra);
        }
        args.truncate(sdpa_arg_count);
        eg.add(
            ENode::new("sdpa", args, sdpa_attrs),
            Some(meta_full(q_dims, sdpa_dtype, false, None, None)),
        )
    } else {
        q
    };
    let cid = eg.add(
        ENode::new(outer_op, vec![child], outer_attrs),
        Some(meta_full(
            Some(dims_of_ints(cid_dims)),
            cid_dtype,
            false,
            None,
            None,
        )),
    );
    (eg, cid, child, q, mask)
}

fn sdpa_attrs(causal: i64) -> Vec<Attr> {
    vec![Attr::Int(causal), Attr::Int(1), Attr::float(0.5)]
}

fn sdpa_happy_graph(outer_op: &str) -> (EGraph, usize, usize, usize, Option<usize>) {
    let (outer_attrs, cid_dims): (Vec<Attr>, &[i64]) = match outer_op {
        "transpose" => (vec![Attr::Int(0), Attr::Int(1)], &[3, 2, 4, 8]),
        "permute" => (vec![tuple_ints(&[1, 0, 2, 3])], &[3, 2, 4, 8]),
        _ => (vec![tuple_ints(&[6, 4, 8])], &[6, 4, 8]),
    };
    sdpa_graph(
        Some(dims_of_ints(&[2, 3, 4, 8])),
        Some(dims_of_ints(&[2, 3, 4, 8])),
        Some(dims_of_ints(&[2, 3, 4, 8])),
        Some(Some(dims_of_ints(&[2, 3, 4, 4]))),
        sdpa_attrs(0),
        Some("torch.float32"),
        Some("torch.float32"),
        outer_op,
        outer_attrs,
        cid_dims,
        true,
        4,
        false,
    )
}

#[test]
fn sdpa_batch_layout_commutes_for_every_outer_op() {
    for outer_op in ["transpose", "permute", "reshape"] {
        let (mut eg, cid, _sdpa, q, _mask) = sdpa_happy_graph(outer_op);
        let rule = format!("sdpa_{outer_op}_batch");
        assert_eq!(apply(&mut eg, &rule), vec![rule], "{outer_op}");
        let pushed = nodes_vec(&mut eg, cid)
            .into_iter()
            .filter(|node| node.op == "sdpa")
            .next_back()
            .expect("pushed sdpa exists");
        assert_ne!(eg.find(pushed.args[0]), eg.find(q), "{outer_op}");
    }

    // Rank-2 mask rides through untouched under a transpose; the GQA-style
    // broadcast batch (1 head on k/v) still fires.
    let (mut eg, cid, _sdpa, q, mask) = sdpa_graph(
        Some(dims_of_ints(&[2, 3, 4, 8])),
        Some(dims_of_ints(&[2, 1, 4, 8])),
        Some(dims_of_ints(&[2, 1, 4, 8])),
        Some(Some(dims_of_ints(&[4, 4]))),
        sdpa_attrs(0),
        Some("torch.float32"),
        Some("torch.float32"),
        "transpose",
        vec![Attr::Int(0), Attr::Int(1)],
        &[3, 2, 4, 8],
        true,
        4,
        false,
    );
    assert_eq!(
        apply(&mut eg, "sdpa_transpose_batch"),
        vec!["sdpa_transpose_batch"]
    );
    let pushed = nodes_vec(&mut eg, cid)
        .into_iter()
        .filter(|node| node.op == "sdpa")
        .next_back()
        .expect("pushed sdpa exists");
    assert_eq!(eg.find(pushed.args[3]), eg.find(mask.unwrap()));
    let _ = q;

    // Rank-2 mask also passes through a batch reshape.
    let (mut eg, cid, _sdpa, _q, mask) = sdpa_graph(
        Some(dims_of_ints(&[2, 3, 4, 8])),
        Some(dims_of_ints(&[2, 3, 4, 8])),
        Some(dims_of_ints(&[2, 3, 4, 8])),
        Some(Some(dims_of_ints(&[4, 4]))),
        sdpa_attrs(0),
        Some("torch.float32"),
        Some("torch.float32"),
        "reshape",
        vec![tuple_ints(&[6, 4, 8])],
        &[6, 4, 8],
        true,
        4,
        false,
    );
    assert_eq!(
        apply(&mut eg, "sdpa_reshape_batch"),
        vec!["sdpa_reshape_batch"]
    );
    let pushed = nodes_vec(&mut eg, cid)
        .into_iter()
        .filter(|node| node.op == "sdpa")
        .next_back()
        .expect("pushed sdpa exists");
    assert_eq!(eg.find(pushed.args[3]), eg.find(mask.unwrap()));

    // An inferred reshape extent resolves against the broadcast total.
    let (mut eg, cid, _sdpa, _q, _m) = sdpa_graph(
        Some(dims_of_ints(&[2, 3, 4, 8])),
        Some(dims_of_ints(&[2, 3, 4, 8])),
        Some(dims_of_ints(&[2, 3, 4, 8])),
        Some(Some(dims_of_ints(&[2, 3, 4, 4]))),
        sdpa_attrs(0),
        Some("torch.float32"),
        Some("torch.float32"),
        "reshape",
        vec![tuple_ints(&[6, -1, 8])],
        &[6, 4, 8],
        true,
        4,
        false,
    );
    assert_eq!(
        apply(&mut eg, "sdpa_reshape_batch"),
        vec!["sdpa_reshape_batch"]
    );
    assert!(has_op(&mut eg, cid, "sdpa"));

    // Rank-2 operands have an empty batch prefix; a trailing-pair reshape fires.
    let (mut eg, cid, _sdpa, _q, _m) = sdpa_graph(
        Some(dims_of_ints(&[4, 8])),
        Some(dims_of_ints(&[4, 8])),
        Some(dims_of_ints(&[4, 8])),
        None,
        sdpa_attrs(0),
        Some("torch.float32"),
        Some("torch.float32"),
        "reshape",
        vec![tuple_ints(&[4, 8])],
        &[4, 8],
        true,
        3,
        false,
    );
    assert_eq!(
        apply(&mut eg, "sdpa_reshape_batch"),
        vec!["sdpa_reshape_batch"]
    );
    assert!(has_op(&mut eg, cid, "sdpa"));
}

#[test]
fn sdpa_batch_compose_falls_back_to_a_direct_layout_node() {
    // q is a reshape split of a (6, 4, 8) base into (2, 3, 4, 8); swapping
    // its two batch axes would reorder the split base axis's own blocks, so
    // composition declines and the pushed form uses a direct transpose.
    let mut eg = EGraph::new();
    let base = leaf(&mut eg, "base", &[6, 4, 8], false);
    let q = layout_node(
        &mut eg,
        "reshape",
        base,
        vec![tuple_ints(&[2, 3, 4, 8])],
        &[2, 3, 4, 8],
    );
    let k = leaf(&mut eg, "k", &[2, 3, 4, 8], false);
    let v = leaf(&mut eg, "v", &[2, 3, 4, 8], false);
    let sdpa = eg.add(
        ENode::new("sdpa", vec![q, k, v], sdpa_attrs(0)),
        Some(meta(&[2, 3, 4, 8], false)),
    );
    let cid = layout_node(
        &mut eg,
        "transpose",
        sdpa,
        vec![Attr::Int(0), Attr::Int(1)],
        &[3, 2, 4, 8],
    );
    assert_eq!(
        apply(&mut eg, "sdpa_transpose_batch"),
        vec!["sdpa_transpose_batch"]
    );
    let pushed = nodes_vec(&mut eg, cid)
        .into_iter()
        .filter(|node| node.op == "sdpa")
        .next_back()
        .expect("pushed sdpa exists");
    assert!(has_op(&mut eg, pushed.args[0], "transpose"));
}

#[test]
fn sdpa_batch_declines_cover_every_guard() {
    let f32 = "torch.float32";
    let q4 = || Some(dims_of_ints(&[2, 3, 4, 8]));
    let m4 = || Some(Some(dims_of_ints(&[2, 3, 4, 4])));
    // (q, k, v, mask, attrs, arg_count, extra_arg, sdpa_dtype, cid_dtype,
    //  outer_op, outer_attrs, cid_dims, rule)
    type Case = (
        Option<Vec<Dim>>,
        Option<Vec<Dim>>,
        Option<Vec<Dim>>,
        Option<Option<Vec<Dim>>>,
        Vec<Attr>,
        usize,
        bool,
        Option<&'static str>,
        Option<&'static str>,
        &'static str,
        Vec<Attr>,
        Vec<i64>,
        &'static str,
    );
    let transpose = |attrs: Vec<Attr>| ("transpose", attrs, vec![3, 2, 4, 8]);
    let cases: Vec<Case> = vec![
        // Malformed SDPA node: two operands, five operands, attr arity.
        (
            q4(),
            q4(),
            q4(),
            None,
            sdpa_attrs(0),
            2,
            false,
            Some(f32),
            Some(f32),
            transpose(vec![Attr::Int(0), Attr::Int(1)]).0,
            transpose(vec![Attr::Int(0), Attr::Int(1)]).1,
            transpose(vec![Attr::Int(0), Attr::Int(1)]).2,
            "sdpa_transpose_batch",
        ),
        (
            q4(),
            q4(),
            q4(),
            m4(),
            sdpa_attrs(0),
            5,
            true,
            Some(f32),
            Some(f32),
            "transpose",
            vec![Attr::Int(0), Attr::Int(1)],
            vec![3, 2, 4, 8],
            "sdpa_transpose_batch",
        ),
        (
            q4(),
            q4(),
            q4(),
            m4(),
            vec![Attr::Int(0), Attr::Int(1)],
            4,
            false,
            Some(f32),
            Some(f32),
            "transpose",
            vec![Attr::Int(0), Attr::Int(1)],
            vec![3, 2, 4, 8],
            "sdpa_transpose_batch",
        ),
        // Causal SDPA declines outright.
        (
            q4(),
            q4(),
            q4(),
            m4(),
            sdpa_attrs(1),
            4,
            false,
            Some(f32),
            Some(f32),
            "transpose",
            vec![Attr::Int(0), Attr::Int(1)],
            vec![3, 2, 4, 8],
            "sdpa_transpose_batch",
        ),
        // Unknown q shape, symbolic q extent.
        (
            None,
            q4(),
            q4(),
            m4(),
            sdpa_attrs(0),
            4,
            false,
            Some(f32),
            Some(f32),
            "transpose",
            vec![Attr::Int(0), Attr::Int(1)],
            vec![3, 2, 4, 8],
            "sdpa_transpose_batch",
        ),
        (
            Some(vec![
                Dim::Int(2),
                Dim::Other("s0".to_string()),
                Dim::Int(4),
                Dim::Int(8),
            ]),
            q4(),
            q4(),
            m4(),
            sdpa_attrs(0),
            4,
            false,
            Some(f32),
            Some(f32),
            "transpose",
            vec![Attr::Int(0), Attr::Int(1)],
            vec![3, 2, 4, 8],
            "sdpa_transpose_batch",
        ),
        // Rank below the batch/seq pair.
        (
            Some(dims_of_ints(&[4])),
            Some(dims_of_ints(&[4])),
            Some(dims_of_ints(&[4])),
            None,
            sdpa_attrs(0),
            3,
            false,
            Some(f32),
            Some(f32),
            "transpose",
            vec![Attr::Int(0), Attr::Int(1)],
            vec![4],
            "sdpa_transpose_batch",
        ),
        // Rank-mismatched k and v.
        (
            q4(),
            Some(dims_of_ints(&[2, 4, 8])),
            q4(),
            None,
            sdpa_attrs(0),
            3,
            false,
            Some(f32),
            Some(f32),
            "transpose",
            vec![Attr::Int(0), Attr::Int(1)],
            vec![3, 2, 4, 8],
            "sdpa_transpose_batch",
        ),
        (
            q4(),
            q4(),
            Some(dims_of_ints(&[2, 4, 8])),
            None,
            sdpa_attrs(0),
            3,
            false,
            Some(f32),
            Some(f32),
            "transpose",
            vec![Attr::Int(0), Attr::Int(1)],
            vec![3, 2, 4, 8],
            "sdpa_transpose_batch",
        ),
        // Head-dim and seq_k contraction mismatches.
        (
            q4(),
            Some(dims_of_ints(&[2, 3, 4, 4])),
            q4(),
            None,
            sdpa_attrs(0),
            3,
            false,
            Some(f32),
            Some(f32),
            "transpose",
            vec![Attr::Int(0), Attr::Int(1)],
            vec![3, 2, 4, 8],
            "sdpa_transpose_batch",
        ),
        (
            q4(),
            q4(),
            Some(dims_of_ints(&[2, 3, 9, 8])),
            None,
            sdpa_attrs(0),
            3,
            false,
            Some(f32),
            Some(f32),
            "transpose",
            vec![Attr::Int(0), Attr::Int(1)],
            vec![3, 2, 4, 8],
            "sdpa_transpose_batch",
        ),
        // Broadcast batch conflict between q and k prefixes.
        (
            q4(),
            Some(dims_of_ints(&[3, 2, 4, 8])),
            q4(),
            None,
            sdpa_attrs(0),
            3,
            false,
            Some(f32),
            Some(f32),
            "transpose",
            vec![Attr::Int(0), Attr::Int(1)],
            vec![3, 2, 4, 8],
            "sdpa_transpose_batch",
        ),
        // Dtype guards: empty result, result/q mismatch, sdpa-class/q mismatch.
        (
            q4(),
            q4(),
            q4(),
            m4(),
            sdpa_attrs(0),
            4,
            false,
            Some(f32),
            None,
            "transpose",
            vec![Attr::Int(0), Attr::Int(1)],
            vec![3, 2, 4, 8],
            "sdpa_transpose_batch",
        ),
        (
            q4(),
            q4(),
            q4(),
            m4(),
            sdpa_attrs(0),
            4,
            false,
            Some(f32),
            Some("torch.float16"),
            "transpose",
            vec![Attr::Int(0), Attr::Int(1)],
            vec![3, 2, 4, 8],
            "sdpa_transpose_batch",
        ),
        (
            q4(),
            q4(),
            q4(),
            m4(),
            sdpa_attrs(0),
            4,
            false,
            Some("torch.float16"),
            Some(f32),
            "transpose",
            vec![Attr::Int(0), Attr::Int(1)],
            vec![3, 2, 4, 8],
            "sdpa_transpose_batch",
        ),
        // Mask shape unknown / symbolic extent.
        (
            q4(),
            q4(),
            q4(),
            Some(None),
            sdpa_attrs(0),
            4,
            false,
            Some(f32),
            Some(f32),
            "transpose",
            vec![Attr::Int(0), Attr::Int(1)],
            vec![3, 2, 4, 8],
            "sdpa_transpose_batch",
        ),
        (
            q4(),
            q4(),
            q4(),
            Some(Some(vec![
                Dim::Int(2),
                Dim::Int(3),
                Dim::Other("s1".to_string()),
                Dim::Int(4),
            ])),
            sdpa_attrs(0),
            4,
            false,
            Some(f32),
            Some(f32),
            "transpose",
            vec![Attr::Int(0), Attr::Int(1)],
            vec![3, 2, 4, 8],
            "sdpa_transpose_batch",
        ),
        // Rank-<=2 mask guards: length 1, and seq mismatches on either axis.
        (
            q4(),
            q4(),
            q4(),
            Some(Some(dims_of_ints(&[4]))),
            sdpa_attrs(0),
            4,
            false,
            Some(f32),
            Some(f32),
            "transpose",
            vec![Attr::Int(0), Attr::Int(1)],
            vec![3, 2, 4, 8],
            "sdpa_transpose_batch",
        ),
        (
            q4(),
            q4(),
            q4(),
            Some(Some(dims_of_ints(&[5, 4]))),
            sdpa_attrs(0),
            4,
            false,
            Some(f32),
            Some(f32),
            "transpose",
            vec![Attr::Int(0), Attr::Int(1)],
            vec![3, 2, 4, 8],
            "sdpa_transpose_batch",
        ),
        (
            q4(),
            q4(),
            q4(),
            Some(Some(dims_of_ints(&[4, 9]))),
            sdpa_attrs(0),
            4,
            false,
            Some(f32),
            Some(f32),
            "transpose",
            vec![Attr::Int(0), Attr::Int(1)],
            vec![3, 2, 4, 8],
            "sdpa_transpose_batch",
        ),
        // Partial-rank mask under transpose (len != rank in the mask branch).
        (
            q4(),
            q4(),
            q4(),
            Some(Some(dims_of_ints(&[3, 4, 4]))),
            sdpa_attrs(0),
            4,
            false,
            Some(f32),
            Some(f32),
            "transpose",
            vec![Attr::Int(0), Attr::Int(1)],
            vec![3, 2, 4, 8],
            "sdpa_transpose_batch",
        ),
        // Transpose guards: arity, non-integer, out-of-range, seq/head contact.
        (
            q4(),
            q4(),
            q4(),
            m4(),
            sdpa_attrs(0),
            4,
            false,
            Some(f32),
            Some(f32),
            "transpose",
            vec![Attr::Int(0)],
            vec![3, 2, 4, 8],
            "sdpa_transpose_batch",
        ),
        (
            q4(),
            q4(),
            q4(),
            m4(),
            sdpa_attrs(0),
            4,
            false,
            Some(f32),
            Some(f32),
            "transpose",
            vec![Attr::Int(0), Attr::Str("a".to_string())],
            vec![3, 2, 4, 8],
            "sdpa_transpose_batch",
        ),
        (
            q4(),
            q4(),
            q4(),
            m4(),
            sdpa_attrs(0),
            4,
            false,
            Some(f32),
            Some(f32),
            "transpose",
            vec![Attr::Int(0), Attr::Int(7)],
            vec![3, 2, 4, 8],
            "sdpa_transpose_batch",
        ),
        (
            q4(),
            q4(),
            q4(),
            m4(),
            sdpa_attrs(0),
            4,
            false,
            Some(f32),
            Some(f32),
            "transpose",
            vec![Attr::Int(1), Attr::Int(2)],
            vec![2, 4, 3, 8],
            "sdpa_transpose_batch",
        ),
        // Full-rank mask with a bad seq extent under transpose.
        (
            q4(),
            q4(),
            q4(),
            Some(Some(dims_of_ints(&[2, 3, 9, 4]))),
            sdpa_attrs(0),
            4,
            false,
            Some(f32),
            Some(f32),
            "transpose",
            vec![Attr::Int(0), Attr::Int(1)],
            vec![3, 2, 4, 8],
            "sdpa_transpose_batch",
        ),
        // Permute guards: length, out-of-range, duplicate, seq/head contact.
        (
            q4(),
            q4(),
            q4(),
            m4(),
            sdpa_attrs(0),
            4,
            false,
            Some(f32),
            Some(f32),
            "permute",
            vec![tuple_ints(&[1, 0, 2])],
            vec![3, 2, 4, 8],
            "sdpa_permute_batch",
        ),
        (
            q4(),
            q4(),
            q4(),
            m4(),
            sdpa_attrs(0),
            4,
            false,
            Some(f32),
            Some(f32),
            "permute",
            vec![tuple_ints(&[1, 0, 2, 9])],
            vec![3, 2, 4, 8],
            "sdpa_permute_batch",
        ),
        (
            q4(),
            q4(),
            q4(),
            m4(),
            sdpa_attrs(0),
            4,
            false,
            Some(f32),
            Some(f32),
            "permute",
            vec![tuple_ints(&[0, 0, 2, 3])],
            vec![3, 2, 4, 8],
            "sdpa_permute_batch",
        ),
        (
            q4(),
            q4(),
            q4(),
            m4(),
            sdpa_attrs(0),
            4,
            false,
            Some(f32),
            Some(f32),
            "permute",
            vec![tuple_ints(&[0, 2, 1, 3])],
            vec![2, 4, 3, 8],
            "sdpa_permute_batch",
        ),
        // Full-rank mask with a bad seq extent under permute.
        (
            q4(),
            q4(),
            q4(),
            Some(Some(dims_of_ints(&[2, 3, 4, 9]))),
            sdpa_attrs(0),
            4,
            false,
            Some(f32),
            Some(f32),
            "permute",
            vec![tuple_ints(&[1, 0, 2, 3])],
            vec![3, 2, 4, 8],
            "sdpa_permute_batch",
        ),
        // Reshape guards: bad total, short target, trailing-pair mismatch.
        (
            q4(),
            q4(),
            q4(),
            m4(),
            sdpa_attrs(0),
            4,
            false,
            Some(f32),
            Some(f32),
            "reshape",
            vec![tuple_ints(&[7, 4, 8])],
            vec![7, 4, 8],
            "sdpa_reshape_batch",
        ),
        (
            q4(),
            q4(),
            q4(),
            m4(),
            sdpa_attrs(0),
            4,
            false,
            Some(f32),
            Some(f32),
            "reshape",
            vec![tuple_ints(&[192])],
            vec![192],
            "sdpa_reshape_batch",
        ),
        (
            q4(),
            q4(),
            q4(),
            m4(),
            sdpa_attrs(0),
            4,
            false,
            Some(f32),
            Some(f32),
            "reshape",
            vec![tuple_ints(&[2, 3, 32])],
            vec![2, 3, 32],
            "sdpa_reshape_batch",
        ),
        // Reshape with a broadcast operand prefix unequal to the batch.
        (
            q4(),
            Some(dims_of_ints(&[2, 1, 4, 8])),
            Some(dims_of_ints(&[2, 1, 4, 8])),
            None,
            sdpa_attrs(0),
            3,
            false,
            Some(f32),
            Some(f32),
            "reshape",
            vec![tuple_ints(&[6, 4, 8])],
            vec![6, 4, 8],
            "sdpa_reshape_batch",
        ),
        // Reshape mask guards: batch prefix and seq extent mismatches.
        (
            q4(),
            q4(),
            q4(),
            Some(Some(dims_of_ints(&[1, 1, 4, 4]))),
            sdpa_attrs(0),
            4,
            false,
            Some(f32),
            Some(f32),
            "reshape",
            vec![tuple_ints(&[6, 4, 8])],
            vec![6, 4, 8],
            "sdpa_reshape_batch",
        ),
        (
            q4(),
            q4(),
            q4(),
            Some(Some(dims_of_ints(&[2, 3, 9, 4]))),
            sdpa_attrs(0),
            4,
            false,
            Some(f32),
            Some(f32),
            "reshape",
            vec![tuple_ints(&[6, 4, 8])],
            vec![6, 4, 8],
            "sdpa_reshape_batch",
        ),
        (
            q4(),
            q4(),
            q4(),
            Some(Some(dims_of_ints(&[3, 4, 4]))),
            sdpa_attrs(0),
            4,
            false,
            Some(f32),
            Some(f32),
            "reshape",
            vec![tuple_ints(&[6, 4, 8])],
            vec![6, 4, 8],
            "sdpa_reshape_batch",
        ),
        // Result class shape disagrees with the computed pushed shape.
        (
            q4(),
            q4(),
            q4(),
            m4(),
            sdpa_attrs(0),
            4,
            false,
            Some(f32),
            Some(f32),
            "transpose",
            vec![Attr::Int(0), Attr::Int(1)],
            vec![9, 9, 4, 8],
            "sdpa_transpose_batch",
        ),
    ];
    for case in cases {
        let (
            q_dims,
            k_dims,
            v_dims,
            mask_dims,
            attrs,
            arg_count,
            extra_arg,
            sdpa_dtype,
            cid_dtype,
            outer_op,
            outer_attrs,
            cid_dims,
            rule,
        ) = case;
        let (mut eg, _cid, _sdpa, _q, _m) = sdpa_graph(
            q_dims,
            k_dims,
            v_dims,
            mask_dims,
            attrs,
            sdpa_dtype,
            cid_dtype,
            outer_op,
            outer_attrs,
            &cid_dims,
            true,
            arg_count,
            extra_arg,
        );
        assert!(apply(&mut eg, rule).is_empty(), "{rule} case");
    }

    // No sdpa kernel under the outer layout, plus direct wrong-child and
    // argument-less-outer probes.
    let (mut eg, _cid, _sdpa, _q, _m) = sdpa_graph(
        q4(),
        q4(),
        q4(),
        m4(),
        sdpa_attrs(0),
        Some(f32),
        Some(f32),
        "transpose",
        vec![Attr::Int(0), Attr::Int(1)],
        &[3, 2, 4, 8],
        false,
        4,
        false,
    );
    assert!(apply(&mut eg, "sdpa_transpose_batch").is_empty());

    let (mut eg, _cid, sdpa, _q, _m) = sdpa_happy_graph("transpose");
    let other = leaf(&mut eg, "other", &[2, 3, 4, 8], false);
    let wrong_cid = layout_node(
        &mut eg,
        "transpose",
        other,
        vec![Attr::Int(0), Attr::Int(1)],
        &[3, 2, 4, 8],
    );
    assert!(apply_rule(
        &mut eg,
        "sdpa_transpose_batch",
        wrong_cid,
        &subst_of(&[("x", sdpa)])
    )
    .is_none());
    let empty_outer = eg.add(
        ENode::new("transpose", Vec::new(), vec![Attr::Int(0), Attr::Int(1)]),
        Some(meta(&[3, 2, 4, 8], false)),
    );
    assert!(apply_rule(
        &mut eg,
        "sdpa_transpose_batch",
        empty_outer,
        &subst_of(&[("x", sdpa)])
    )
    .is_none());
}

fn set_dtype(eg: &mut EGraph, cid: usize, dtype: Option<&str>) {
    let root = eg.find(cid);
    if let Some(class) = eg.class_mut(root) {
        class.meta.dtype = dtype.map(str::to_string);
    }
}

fn set_bounds(eg: &mut EGraph, cid: usize, bounds: (f64, f64, bool)) {
    let root = eg.find(cid);
    if let Some(class) = eg.class_mut(root) {
        class.meta.const_bounds = Some(bounds);
        class.meta.is_const = true;
    }
}

fn permute_duality_graph(
    x_dims: Option<Vec<Dim>>,
    y_dims: &[i64],
    perm: &[i64],
    outer_dims: &[i64],
) -> (EGraph, usize, usize, usize) {
    let mut eg = EGraph::new();
    let x = typed_leaf(
        &mut eg,
        "x",
        x_dims,
        Some("torch.float32"),
        false,
        None,
        None,
    );
    let y = leaf(&mut eg, "y", y_dims, false);
    let mm = add_op(&mut eg, "matmul", vec![x, y], Vec::new(), &[2, 4, 16]);
    let outer = layout_node(&mut eg, "permute", mm, vec![tuple_ints(perm)], outer_dims);
    (eg, outer, x, y)
}

#[test]
fn permute_matmul_duality_fires_rank3_and_rank2() {
    // Rank-3 with a batch prefix.
    let (mut eg, outer, _x, _y) = permute_duality_graph(
        Some(dims_of_ints(&[2, 4, 8])),
        &[2, 8, 16],
        &[0, 2, 1],
        &[2, 16, 4],
    );
    assert_eq!(
        apply(&mut eg, "permute_matmul_duality"),
        vec!["permute_matmul_duality"]
    );
    assert!(has_op(&mut eg, outer, "matmul"));

    // Rank-2 with an empty batch prefix.
    let mut eg = EGraph::new();
    let x = leaf(&mut eg, "x", &[4, 8], false);
    let y = leaf(&mut eg, "y", &[8, 16], false);
    let mm = add_op(&mut eg, "matmul", vec![x, y], Vec::new(), &[4, 16]);
    let outer = layout_node(&mut eg, "permute", mm, vec![tuple_ints(&[1, 0])], &[16, 4]);
    assert_eq!(
        apply(&mut eg, "permute_matmul_duality"),
        vec!["permute_matmul_duality"]
    );
    assert!(has_op(&mut eg, outer, "matmul"));
}

#[test]
fn permute_matmul_duality_declines_cover_every_guard() {
    // Outer class is not a permute at all (direct probe on the matmul class).
    let (mut eg, outer, x, y) = permute_duality_graph(
        Some(dims_of_ints(&[2, 4, 8])),
        &[2, 8, 16],
        &[0, 2, 1],
        &[2, 16, 4],
    );
    let mm_root = nodes_vec(&mut eg, outer)[0].args[0];
    assert!(apply_rule(
        &mut eg,
        "permute_matmul_duality",
        mm_root,
        &subst_of(&[("x", x), ("y", y)])
    )
    .is_none());

    // Inner product is matmul(x, other), not matmul(x, y).
    let mut eg = EGraph::new();
    let x = leaf(&mut eg, "x", &[2, 4, 8], false);
    let y = leaf(&mut eg, "y", &[2, 8, 16], false);
    let other = leaf(&mut eg, "other", &[2, 8, 16], false);
    let mm = add_op(&mut eg, "matmul", vec![x, other], Vec::new(), &[2, 4, 16]);
    let outer = layout_node(
        &mut eg,
        "permute",
        mm,
        vec![tuple_ints(&[0, 2, 1])],
        &[2, 16, 4],
    );
    assert!(apply_rule(
        &mut eg,
        "permute_matmul_duality",
        outer,
        &subst_of(&[("x", x), ("y", y)])
    )
    .is_none());

    // Unknown x shape.
    let (mut eg, outer, x, y) = permute_duality_graph(None, &[2, 8, 16], &[0, 2, 1], &[2, 16, 4]);
    assert!(apply_rule(
        &mut eg,
        "permute_matmul_duality",
        outer,
        &subst_of(&[("x", x), ("y", y)])
    )
    .is_none());

    // Rank-1 x and rank-mismatched operands decline.
    let (mut eg, outer, x, y) =
        permute_duality_graph(Some(dims_of_ints(&[8])), &[8, 16], &[1, 0], &[16, 8]);
    assert!(apply_rule(
        &mut eg,
        "permute_matmul_duality",
        outer,
        &subst_of(&[("x", x), ("y", y)])
    )
    .is_none());
    let (mut eg, outer, x, y) =
        permute_duality_graph(Some(dims_of_ints(&[4, 8])), &[2, 8, 16], &[1, 0], &[16, 4]);
    assert!(apply_rule(
        &mut eg,
        "permute_matmul_duality",
        outer,
        &subst_of(&[("x", x), ("y", y)])
    )
    .is_none());

    // Permute that is not the last-two swap declines.
    let (mut eg, outer, x, y) = permute_duality_graph(
        Some(dims_of_ints(&[2, 4, 8])),
        &[2, 8, 16],
        &[2, 0, 1],
        &[8, 2, 4],
    );
    assert!(apply_rule(
        &mut eg,
        "permute_matmul_duality",
        outer,
        &subst_of(&[("x", x), ("y", y)])
    )
    .is_none());

    // Batch prefix mismatch and contraction mismatch decline.
    let (mut eg, outer, x, y) = permute_duality_graph(
        Some(dims_of_ints(&[3, 4, 8])),
        &[2, 8, 16],
        &[0, 2, 1],
        &[3, 16, 4],
    );
    assert!(apply_rule(
        &mut eg,
        "permute_matmul_duality",
        outer,
        &subst_of(&[("x", x), ("y", y)])
    )
    .is_none());
    let (mut eg, outer, x, y) = permute_duality_graph(
        Some(dims_of_ints(&[2, 4, 9])),
        &[2, 8, 16],
        &[0, 2, 1],
        &[2, 16, 4],
    );
    assert!(apply_rule(
        &mut eg,
        "permute_matmul_duality",
        outer,
        &subst_of(&[("x", x), ("y", y)])
    )
    .is_none());

    // Outer class shape differs from the dual result shape.
    let (mut eg, outer, x, y) = permute_duality_graph(
        Some(dims_of_ints(&[2, 4, 8])),
        &[2, 8, 16],
        &[0, 2, 1],
        &[2, 16, 99],
    );
    assert!(apply_rule(
        &mut eg,
        "permute_matmul_duality",
        outer,
        &subst_of(&[("x", x), ("y", y)])
    )
    .is_none());

    // Dtype not proven: missing tag and mismatched tag both decline.
    for dtype in [None, Some("torch.int64")] {
        let (mut eg, outer, x, y) = permute_duality_graph(
            Some(dims_of_ints(&[2, 4, 8])),
            &[2, 8, 16],
            &[0, 2, 1],
            &[2, 16, 4],
        );
        set_dtype(&mut eg, y, dtype);
        assert!(apply_rule(
            &mut eg,
            "permute_matmul_duality",
            outer,
            &subst_of(&[("x", x), ("y", y)])
        )
        .is_none());
    }

    // A permute node with two arguments is skipped by the arity guard.
    let mut eg = EGraph::new();
    let x = leaf(&mut eg, "x", &[2, 4, 8], false);
    let y = leaf(&mut eg, "y", &[2, 8, 16], false);
    let mm = add_op(&mut eg, "matmul", vec![x, y], Vec::new(), &[2, 4, 16]);
    let outer = eg.add(
        ENode::new("permute", vec![mm, x], vec![tuple_ints(&[0, 2, 1])]),
        Some(meta(&[2, 16, 4], false)),
    );
    assert!(apply_rule(
        &mut eg,
        "permute_matmul_duality",
        outer,
        &subst_of(&[("x", x), ("y", y)])
    )
    .is_none());
}

#[allow(clippy::too_many_arguments)]
fn layout_assoc_right_graph(
    x_dims: &[i64],
    y_dims: &[i64],
    z_dims: &[i64],
    outer_dims: &[i64],
    layout_op: &str,
    layout_attrs: Vec<Attr>,
) -> (EGraph, usize, usize, usize, usize) {
    let mut eg = EGraph::new();
    let x = leaf(&mut eg, "x", x_dims, false);
    let y = leaf(&mut eg, "y", y_dims, false);
    let z = leaf(&mut eg, "z", z_dims, false);
    let mm = add_op(&mut eg, "matmul", vec![x, y], Vec::new(), &[2, 4, 16]);
    let laid = eg.add(
        ENode::new(layout_op, vec![mm], layout_attrs),
        Some(meta(&[2, 16, 4], false)),
    );
    let outer = eg.add(
        ENode::new("matmul", vec![laid, z], Vec::new()),
        Some(meta(outer_dims, false)),
    );
    (eg, outer, x, y, z)
}

#[allow(clippy::too_many_arguments)]
fn layout_assoc_left_graph(
    x_dims: &[i64],
    y_dims: &[i64],
    z_dims: &[i64],
    outer_dims: &[i64],
    layout_op: &str,
    layout_attrs: Vec<Attr>,
) -> (EGraph, usize, usize, usize, usize) {
    let mut eg = EGraph::new();
    let x = leaf(&mut eg, "x", x_dims, false);
    let y = leaf(&mut eg, "y", y_dims, false);
    let z = leaf(&mut eg, "z", z_dims, false);
    let inner = add_op(&mut eg, "matmul", vec![y, z], Vec::new(), &[2, 8, 32]);
    let laid = eg.add(
        ENode::new(layout_op, vec![inner], layout_attrs),
        Some(meta(&[2, 32, 8], false)),
    );
    let outer = eg.add(
        ENode::new("matmul", vec![x, laid], Vec::new()),
        Some(meta(outer_dims, false)),
    );
    (eg, outer, x, y, z)
}

#[test]
fn matmul_layout_assoc_fires_both_directions_and_layouts() {
    // Right through transpose(matmul(x, y)) @ z. (201st line anchor)
    let (mut eg, outer, _x, _y, _z) = layout_assoc_right_graph(
        &[2, 4, 8],
        &[2, 8, 16],
        &[2, 4, 32],
        &[2, 16, 32],
        "transpose",
        vec![Attr::Int(1), Attr::Int(2)],
    );
    assert_eq!(
        apply(&mut eg, "matmul_transpose_assoc_right"),
        vec!["matmul_transpose_assoc_right"]
    );
    assert!(has_op(&mut eg, outer, "matmul"));

    // Swapped transpose axes are the same last-two swap.
    let (mut eg, outer, _x, _y, _z) = layout_assoc_right_graph(
        &[2, 4, 8],
        &[2, 8, 16],
        &[2, 4, 32],
        &[2, 16, 32],
        "transpose",
        vec![Attr::Int(2), Attr::Int(1)],
    );
    assert_eq!(
        apply(&mut eg, "matmul_transpose_assoc_right"),
        vec!["matmul_transpose_assoc_right"]
    );
    assert!(has_op(&mut eg, outer, "matmul"));

    // Right through permute(matmul(x, y)) @ z.
    let (mut eg, outer, _x, _y, _z) = layout_assoc_right_graph(
        &[2, 4, 8],
        &[2, 8, 16],
        &[2, 4, 32],
        &[2, 16, 32],
        "permute",
        vec![tuple_ints(&[0, 2, 1])],
    );
    assert_eq!(
        apply(&mut eg, "matmul_permute_assoc_right"),
        vec!["matmul_permute_assoc_right"]
    );
    assert!(has_op(&mut eg, outer, "matmul"));

    // Left through x @ transpose(y @ z).
    let (mut eg, outer, _x, _y, _z) = layout_assoc_left_graph(
        &[2, 4, 32],
        &[2, 8, 16],
        &[2, 16, 32],
        &[2, 4, 8],
        "transpose",
        vec![Attr::Int(1), Attr::Int(2)],
    );
    assert_eq!(
        apply(&mut eg, "matmul_transpose_assoc_left"),
        vec!["matmul_transpose_assoc_left"]
    );
    assert!(has_op(&mut eg, outer, "matmul"));

    // Left through x @ permute(y @ z).
    let (mut eg, outer, _x, _y, _z) = layout_assoc_left_graph(
        &[2, 4, 32],
        &[2, 8, 16],
        &[2, 16, 32],
        &[2, 4, 8],
        "permute",
        vec![tuple_ints(&[0, 2, 1])],
    );
    assert_eq!(
        apply(&mut eg, "matmul_permute_assoc_left"),
        vec!["matmul_permute_assoc_left"]
    );
    assert!(has_op(&mut eg, outer, "matmul"));
}

#[test]
fn matmul_layout_assoc_right_declines_cover_every_guard() {
    let valid = |eg: &mut EGraph, outer: usize, x: usize, y: usize, z: usize| {
        apply_rule(
            eg,
            "matmul_transpose_assoc_right",
            outer,
            &subst_of(&[("x", x), ("y", y), ("z", z)]),
        )
    };
    let attrs = || vec![Attr::Int(1), Attr::Int(2)];

    // Batch prefix mismatch between y and the rest.
    let (mut eg, outer, x, y, z) = layout_assoc_right_graph(
        &[2, 4, 8],
        &[3, 8, 16],
        &[2, 4, 32],
        &[2, 16, 32],
        "transpose",
        attrs(),
    );
    assert!(valid(&mut eg, outer, x, y, z).is_none());

    // Right contraction: sx[-1] != sy[-2], then sx[-2] != sz[-2].
    let (mut eg, outer, x, y, z) = layout_assoc_right_graph(
        &[2, 4, 9],
        &[2, 8, 16],
        &[2, 4, 32],
        &[2, 16, 32],
        "transpose",
        attrs(),
    );
    assert!(valid(&mut eg, outer, x, y, z).is_none());
    let (mut eg, outer, x, y, z) = layout_assoc_right_graph(
        &[2, 4, 8],
        &[2, 8, 16],
        &[2, 99, 32],
        &[2, 16, 32],
        "transpose",
        attrs(),
    );
    assert!(valid(&mut eg, outer, x, y, z).is_none());

    // Result class shape differs from the reassociated shape.
    let (mut eg, outer, x, y, z) = layout_assoc_right_graph(
        &[2, 4, 8],
        &[2, 8, 16],
        &[2, 4, 32],
        &[2, 16, 99],
        "transpose",
        attrs(),
    );
    assert!(valid(&mut eg, outer, x, y, z).is_none());

    // Dtype not proven (missing z tag, then mismatched z tag).
    for dtype in [None, Some("torch.int64")] {
        let (mut eg, outer, x, y, z) = layout_assoc_right_graph(
            &[2, 4, 8],
            &[2, 8, 16],
            &[2, 4, 32],
            &[2, 16, 32],
            "transpose",
            attrs(),
        );
        set_dtype(&mut eg, z, dtype);
        assert!(valid(&mut eg, outer, x, y, z).is_none());
    }

    // Bound z is not the outer matmul's second operand (wrong substitution).
    let (mut eg, outer, x, y, z) = layout_assoc_right_graph(
        &[2, 4, 8],
        &[2, 8, 16],
        &[2, 4, 32],
        &[2, 16, 32],
        "transpose",
        attrs(),
    );
    let other = leaf(&mut eg, "other", &[2, 4, 32], false);
    assert!(valid(&mut eg, outer, x, y, other).is_none());
    let _ = z;

    // Layout node is a batch swap, not the last-two swap.
    let (mut eg, outer, x, y, z) = layout_assoc_right_graph(
        &[2, 4, 8],
        &[2, 8, 16],
        &[2, 4, 32],
        &[2, 16, 32],
        "transpose",
        vec![Attr::Int(0), Attr::Int(1)],
    );
    assert!(valid(&mut eg, outer, x, y, z).is_none());

    // Layout node missing its second transpose attribute.
    let (mut eg, outer, x, y, z) = layout_assoc_right_graph(
        &[2, 4, 8],
        &[2, 8, 16],
        &[2, 4, 32],
        &[2, 16, 32],
        "transpose",
        vec![Attr::Int(1)],
    );
    assert!(valid(&mut eg, outer, x, y, z).is_none());

    // Inner product binds a different y than the substitution carries.
    let (mut eg, outer, x, y, z) = layout_assoc_right_graph(
        &[2, 4, 8],
        &[2, 8, 16],
        &[2, 4, 32],
        &[2, 16, 32],
        "transpose",
        attrs(),
    );
    let other_y = leaf(&mut eg, "other_y", &[2, 8, 16], false);
    assert!(valid(&mut eg, outer, x, other_y, z).is_none());
    let _ = y;

    // Overflowing x-inside-z intermediate bound refuses (right tier).
    let (mut eg, outer, x, y, z) = layout_assoc_right_graph(
        &[2, 4, 8],
        &[2, 8, 16],
        &[2, 4, 32],
        &[2, 16, 32],
        "transpose",
        attrs(),
    );
    set_bounds(&mut eg, x, (1e20, 1e20, false));
    set_bounds(&mut eg, z, (1e20, 1e20, false));
    assert!(valid(&mut eg, outer, x, y, z).is_none());

    // Unknown operand shape and rank-1 operand decline on the shape probes.
    let (mut eg, outer, x, y, z) = layout_assoc_right_graph(
        &[2, 4, 8],
        &[2, 8, 16],
        &[2, 4, 32],
        &[2, 16, 32],
        "transpose",
        attrs(),
    );
    set_dtype(&mut eg, x, Some("torch.float32"));
    let x_root = eg.find(x);
    if let Some(class) = eg.class_mut(x_root) {
        class.meta.shape = None;
    }
    assert!(valid(&mut eg, outer, x, y, z).is_none());
    let (mut eg, outer, x, y, z) =
        layout_assoc_right_graph(&[8], &[8, 16], &[16, 32], &[4, 32], "transpose", attrs());
    assert!(valid(&mut eg, outer, x, y, z).is_none());

    // A non-matching outer matmul node in cid is skipped before the match.
    let (mut eg, outer, x, y, z) = layout_assoc_right_graph(
        &[2, 4, 8],
        &[2, 8, 16],
        &[2, 4, 32],
        &[2, 16, 32],
        "transpose",
        attrs(),
    );
    let laid_root = nodes_vec(&mut eg, outer)[0].args[0];
    let other_z = leaf(&mut eg, "other_z", &[2, 4, 32], false);
    let other_outer = eg.add(
        ENode::new("matmul", vec![laid_root, other_z], Vec::new()),
        Some(meta(&[2, 16, 32], false)),
    );
    let survivor = eg.merge(other_outer, outer);
    assert!(valid(&mut eg, survivor, x, y, z).is_some());
}

#[test]
fn matmul_layout_assoc_left_declines_cover_every_guard() {
    let valid = |eg: &mut EGraph, outer: usize, x: usize, y: usize, z: usize| {
        apply_rule(
            eg,
            "matmul_permute_assoc_left",
            outer,
            &subst_of(&[("x", x), ("y", y), ("z", z)]),
        )
    };
    let perm = || vec![tuple_ints(&[0, 2, 1])];

    // Batch prefix mismatch.
    let (mut eg, outer, x, y, z) = layout_assoc_left_graph(
        &[2, 4, 32],
        &[3, 8, 16],
        &[2, 16, 32],
        &[2, 4, 8],
        "permute",
        perm(),
    );
    assert!(valid(&mut eg, outer, x, y, z).is_none());

    // Left contraction: sy[-1] != sz[-2], then sz[-1] != sx[-1].
    let (mut eg, outer, x, y, z) = layout_assoc_left_graph(
        &[2, 4, 32],
        &[2, 8, 16],
        &[2, 99, 32],
        &[2, 4, 8],
        "permute",
        perm(),
    );
    assert!(valid(&mut eg, outer, x, y, z).is_none());
    let (mut eg, outer, x, y, z) = layout_assoc_left_graph(
        &[2, 4, 7],
        &[2, 8, 16],
        &[2, 16, 32],
        &[2, 4, 8],
        "permute",
        perm(),
    );
    assert!(valid(&mut eg, outer, x, y, z).is_none());

    // Result class shape mismatch.
    let (mut eg, outer, x, y, z) = layout_assoc_left_graph(
        &[2, 4, 32],
        &[2, 8, 16],
        &[2, 16, 32],
        &[2, 4, 99],
        "permute",
        perm(),
    );
    assert!(valid(&mut eg, outer, x, y, z).is_none());

    // Dtype not proven.
    let (mut eg, outer, x, y, z) = layout_assoc_left_graph(
        &[2, 4, 32],
        &[2, 8, 16],
        &[2, 16, 32],
        &[2, 4, 8],
        "permute",
        perm(),
    );
    set_dtype(&mut eg, y, None);
    assert!(valid(&mut eg, outer, x, y, z).is_none());

    // Permute that is not the last-two swap, and a permute with no tuple.
    let (mut eg, outer, x, y, z) = layout_assoc_left_graph(
        &[2, 4, 32],
        &[2, 8, 16],
        &[2, 16, 32],
        &[2, 4, 8],
        "permute",
        vec![tuple_ints(&[1, 0, 2])],
    );
    assert!(valid(&mut eg, outer, x, y, z).is_none());
    let (mut eg, outer, x, y, z) = layout_assoc_left_graph(
        &[2, 4, 32],
        &[2, 8, 16],
        &[2, 16, 32],
        &[2, 4, 8],
        "permute",
        Vec::new(),
    );
    assert!(valid(&mut eg, outer, x, y, z).is_none());

    // Overflowing x-inside-z intermediate bound refuses (left tier).
    let (mut eg, outer, x, y, z) = layout_assoc_left_graph(
        &[2, 4, 32],
        &[2, 8, 16],
        &[2, 16, 32],
        &[2, 4, 8],
        "permute",
        perm(),
    );
    set_bounds(&mut eg, x, (1e20, 1e20, false));
    set_bounds(&mut eg, z, (1e20, 1e20, false));
    assert!(valid(&mut eg, outer, x, y, z).is_none());

    // Bound x is not the outer matmul's first operand (wrong substitution).
    let (mut eg, outer, x, y, z) = layout_assoc_left_graph(
        &[2, 4, 32],
        &[2, 8, 16],
        &[2, 16, 32],
        &[2, 4, 8],
        "permute",
        perm(),
    );
    let other = leaf(&mut eg, "other", &[2, 4, 32], false);
    assert!(valid(&mut eg, outer, other, y, z).is_none());
    let _ = x;
}

#[test]
fn transpose_involution_declines_and_unknown_ndim() {
    // Unknown base ndim: raw axis equality decides (the ndim == 0 branch).
    let mut eg = EGraph::new();
    let x = eg_add_unknown_shape(&mut eg, "x");
    let inner = layout_node(
        &mut eg,
        "transpose",
        x,
        vec![Attr::Int(0), Attr::Int(1)],
        &[3, 2],
    );
    let outer = layout_node(
        &mut eg,
        "transpose",
        inner,
        vec![Attr::Int(1), Attr::Int(0)],
        &[2, 3],
    );
    assert_eq!(
        apply(&mut eg, "transpose_involution"),
        vec!["transpose_involution"]
    );
    assert_eq!(eg.find(outer), eg.find(x));

    // Mismatched swaps decline.
    let mut eg = EGraph::new();
    let x = leaf(&mut eg, "x", &[2, 3, 4], false);
    let inner = layout_node(
        &mut eg,
        "transpose",
        x,
        vec![Attr::Int(0), Attr::Int(1)],
        &[3, 2, 4],
    );
    layout_node(
        &mut eg,
        "transpose",
        inner,
        vec![Attr::Int(0), Attr::Int(2)],
        &[4, 2, 3],
    );
    assert!(apply(&mut eg, "transpose_involution").is_empty());

    // A transpose node missing its second attribute is skipped.
    let mut eg = EGraph::new();
    let x = leaf(&mut eg, "x", &[2, 3, 4], false);
    let inner = layout_node(&mut eg, "transpose", x, vec![Attr::Int(0)], &[3, 2, 4]);
    layout_node(
        &mut eg,
        "transpose",
        inner,
        vec![Attr::Int(0), Attr::Int(1)],
        &[2, 3, 4],
    );
    assert!(apply(&mut eg, "transpose_involution").is_empty());

    // Direct probes: outer class without a transpose, inner without transpose.
    let mut eg = EGraph::new();
    let x = leaf(&mut eg, "x", &[2, 3], false);
    assert!(apply_rule(&mut eg, "transpose_involution", x, &subst_of(&[("x", x)])).is_none());
    let outer = layout_node(
        &mut eg,
        "transpose",
        x,
        vec![Attr::Int(0), Attr::Int(1)],
        &[3, 2],
    );
    assert!(apply_rule(
        &mut eg,
        "transpose_involution",
        outer,
        &subst_of(&[("x", x)])
    )
    .is_none());
}

#[test]
fn permute_composition_declines_and_identity() {
    // Composing a permute with its inverse returns the base class.
    let mut eg = EGraph::new();
    let x = leaf(&mut eg, "x", &[2, 3, 4], false);
    let p1 = layout_node(
        &mut eg,
        "permute",
        x,
        vec![tuple_ints(&[1, 0, 2])],
        &[3, 2, 4],
    );
    let p2 = layout_node(
        &mut eg,
        "permute",
        p1,
        vec![tuple_ints(&[1, 0, 2])],
        &[2, 3, 4],
    );
    assert_eq!(
        apply(&mut eg, "permute_composition"),
        vec!["permute_composition"]
    );
    assert_eq!(eg.find(p2), eg.find(x));

    // Length-mismatched permute tuples decline.
    let mut eg = EGraph::new();
    let x = leaf(&mut eg, "x", &[2, 3, 4], false);
    let p1 = layout_node(&mut eg, "permute", x, vec![tuple_ints(&[1, 0])], &[3, 2]);
    layout_node(
        &mut eg,
        "permute",
        p1,
        vec![tuple_ints(&[1, 0, 2])],
        &[4, 3, 2],
    );
    assert!(apply(&mut eg, "permute_composition").is_empty());

    // Out-of-range and negative outer indices decline.
    for perm in [&[5, 1, 0][..], &[-1, 1, 0][..]] {
        let mut eg = EGraph::new();
        let x = leaf(&mut eg, "x", &[2, 3, 4], false);
        let p1 = layout_node(
            &mut eg,
            "permute",
            x,
            vec![tuple_ints(&[1, 0, 2])],
            &[3, 2, 4],
        );
        layout_node(&mut eg, "permute", p1, vec![tuple_ints(perm)], &[4, 2, 3]);
        assert!(apply(&mut eg, "permute_composition").is_empty(), "{perm:?}");
    }

    // Direct probes: outer not permute, inner not permute.
    let mut eg = EGraph::new();
    let x = leaf(&mut eg, "x", &[2, 3, 4], false);
    assert!(apply_rule(&mut eg, "permute_composition", x, &subst_of(&[("x", x)])).is_none());
    let outer = layout_node(
        &mut eg,
        "permute",
        x,
        vec![tuple_ints(&[1, 0, 2])],
        &[3, 2, 4],
    );
    assert!(apply_rule(
        &mut eg,
        "permute_composition",
        outer,
        &subst_of(&[("x", x)])
    )
    .is_none());
}

#[test]
fn reshape_collapse_adds_a_single_reshape() {
    // Base shape differs from the outer shape: one reshape replaces the chain.
    let mut eg = EGraph::new();
    let y = leaf(&mut eg, "y", &[2, 3, 4], false);
    let r1 = layout_node(&mut eg, "reshape", y, vec![tuple_ints(&[4, 6])], &[4, 6]);
    let r2 = layout_node(&mut eg, "reshape", r1, vec![tuple_ints(&[3, 8])], &[3, 8]);
    assert_eq!(apply(&mut eg, "reshape_collapse"), vec!["reshape_collapse"]);
    assert!(nodes_vec(&mut eg, r2).iter().any(|node| {
        node.op == "reshape"
            && node.args.len() == 1
            && eg.find(node.args[0]) == eg.find(y)
            && node.attrs == vec![tuple_ints(&[3, 8])]
    }));

    // Unknown base shape takes the same single-reshape branch.
    let mut eg = EGraph::new();
    let y = eg_add_unknown_shape(&mut eg, "y");
    let r1 = layout_node(&mut eg, "reshape", y, vec![tuple_ints(&[2, 16])], &[2, 16]);
    let r2 = layout_node(&mut eg, "reshape", r1, vec![tuple_ints(&[4, 8])], &[4, 8]);
    assert_eq!(apply(&mut eg, "reshape_collapse"), vec!["reshape_collapse"]);
    assert!(nodes_vec(&mut eg, r2).iter().any(|node| {
        node.op == "reshape" && node.args.len() == 1 && eg.find(node.args[0]) == eg.find(y)
    }));

    // An outer reshape without attributes declines (the port skips it).
    let mut eg = EGraph::new();
    let y = leaf(&mut eg, "y", &[4, 8], false);
    let r1 = layout_node(&mut eg, "reshape", y, vec![tuple_ints(&[2, 16])], &[2, 16]);
    eg.add(
        ENode::new("reshape", vec![r1], Vec::new()),
        Some(meta(&[4, 8], false)),
    );
    assert!(apply(&mut eg, "reshape_collapse").is_empty());

    // Direct probes: outer not reshape, inner not reshape.
    let mut eg = EGraph::new();
    let y = leaf(&mut eg, "y", &[4, 8], false);
    assert!(apply_rule(&mut eg, "reshape_collapse", y, &subst_of(&[("x", y)])).is_none());
    let r = layout_node(&mut eg, "reshape", y, vec![tuple_ints(&[2, 16])], &[2, 16]);
    assert!(apply_rule(&mut eg, "reshape_collapse", r, &subst_of(&[("x", y)])).is_none());

    // reshape_identity declines on shape mismatch and symbolic shapes.
    let mut eg = EGraph::new();
    let x = leaf(&mut eg, "x", &[4, 8], false);
    layout_node(&mut eg, "reshape", x, vec![tuple_ints(&[4, 8])], &[2, 16]);
    assert!(apply(&mut eg, "reshape_identity").is_empty());
    let mut eg = EGraph::new();
    let x = typed_leaf(
        &mut eg,
        "x",
        Some(vec![Dim::Other("B".to_string()), Dim::Int(3)]),
        Some("torch.float32"),
        false,
        None,
        None,
    );
    eg.add(
        ENode::new("reshape", vec![x], vec![tuple_ints(&[3, 3])]),
        Some(meta_full(
            Some(vec![Dim::Other("B".to_string()), Dim::Int(3)]),
            Some("torch.float32"),
            false,
            None,
            None,
        )),
    );
    assert!(apply(&mut eg, "reshape_identity").is_empty());
}

#[test]
fn transpose_matmul_duality_declines_cover_every_guard() {
    let build = |x_dims: Option<Vec<Dim>>, y_dims: &[i64], attrs: Vec<Attr>, outer_dims: &[i64]| {
        let mut eg = EGraph::new();
        let x = typed_leaf(
            &mut eg,
            "x",
            x_dims,
            Some("torch.float32"),
            false,
            None,
            None,
        );
        let y = leaf(&mut eg, "y", y_dims, false);
        let mm = add_op(&mut eg, "matmul", vec![x, y], Vec::new(), &[4, 16]);
        let tr = eg.add(
            ENode::new("transpose", vec![mm], attrs),
            Some(meta(outer_dims, false)),
        );
        (eg, tr, x, y, mm)
    };
    let probe = |eg: &mut EGraph, cid: usize, x: usize, y: usize| {
        apply_rule(
            eg,
            "transpose_matmul_duality",
            cid,
            &subst_of(&[("x", x), ("y", y)]),
        )
    };

    // Swapped axis order fires (the other disjunct of the axes check).
    let (mut eg, tr, x, y, _mm) = build(
        Some(dims_of_ints(&[4, 8])),
        &[8, 16],
        vec![Attr::Int(1), Attr::Int(0)],
        &[16, 4],
    );
    assert!(probe(&mut eg, tr, x, y).is_some());

    // Outer class without a transpose node.
    let (mut eg, _tr, x, y, mm) = build(
        Some(dims_of_ints(&[4, 8])),
        &[8, 16],
        vec![Attr::Int(0), Attr::Int(1)],
        &[16, 4],
    );
    assert!(probe(&mut eg, mm, x, y).is_none());

    // Transpose node missing an attribute.
    let (mut eg, tr, x, y, _mm) = build(
        Some(dims_of_ints(&[4, 8])),
        &[8, 16],
        vec![Attr::Int(0)],
        &[16, 4],
    );
    assert!(probe(&mut eg, tr, x, y).is_none());

    // Unknown x shape, rank-1 x, and symbolic x extent.
    let (mut eg, tr, x, y, _mm) = build(None, &[8, 16], vec![Attr::Int(0), Attr::Int(1)], &[16, 4]);
    assert!(probe(&mut eg, tr, x, y).is_none());
    let (mut eg, tr, x, y, _mm) = build(
        Some(dims_of_ints(&[8])),
        &[8, 16],
        vec![Attr::Int(0), Attr::Int(1)],
        &[16, 8],
    );
    assert!(probe(&mut eg, tr, x, y).is_none());
    let (mut eg, tr, x, y, _mm) = build(
        Some(vec![Dim::Other("B".to_string()), Dim::Int(8)]),
        &[8, 16],
        vec![Attr::Int(0), Attr::Int(1)],
        &[16, 4],
    );
    assert!(probe(&mut eg, tr, x, y).is_none());

    // Outer class shape differs from the dual result shape.
    let (mut eg, tr, x, y, _mm) = build(
        Some(dims_of_ints(&[4, 8])),
        &[8, 16],
        vec![Attr::Int(0), Attr::Int(1)],
        &[99, 4],
    );
    assert!(probe(&mut eg, tr, x, y).is_none());
}

fn concat_fuse_graph(
    x_dims: &[i64],
    y_dims: &[i64],
    wx_dims: &[i64],
    wy_dims: Option<Vec<i64>>,
    cat_x_attrs: Vec<Attr>,
    cat_x_args_order: bool,
    cat_w_dim: i64,
) -> (EGraph, usize, usize, usize, usize, usize) {
    let mut eg = EGraph::new();
    let x = leaf(&mut eg, "x", x_dims, false);
    let y = leaf(&mut eg, "y", y_dims, false);
    let wx = leaf(&mut eg, "wx", wx_dims, true);
    let wy = match &wy_dims {
        Some(dims) => leaf(&mut eg, "wy", dims, true),
        None => eg_add_unknown_shape(&mut eg, "wy"),
    };
    let (cx_args, cx_dims) = if cat_x_args_order {
        (vec![x, y], vec![4, 16])
    } else {
        (vec![y, x], vec![4, 16])
    };
    let cat_x = eg.add(
        ENode::new("cat", cx_args, cat_x_attrs),
        Some(meta(&cx_dims, false)),
    );
    let cat_w = cat_node(&mut eg, wx, wy, cat_w_dim, &[16, 16]);
    let mm = add_op(&mut eg, "matmul", vec![cat_x, cat_w], Vec::new(), &[4, 16]);
    (eg, mm, x, y, wx, wy)
}

#[test]
fn concat_matmul_fuse_declines_cover_every_guard() {
    let good_attrs = || vec![Attr::Int(1)];
    // Unknown wy shape declines on the shapes probe.
    let (mut eg, _, _, _, _, _) =
        concat_fuse_graph(&[4, 8], &[4, 8], &[8, 16], None, good_attrs(), true, 0);
    assert!(apply(&mut eg, "concat_matmul_fuse").is_empty());
    // Rank and prefix guards.
    for (x_dims, y_dims, wx_dims) in [
        (&[8][..], &[8][..], &[8, 16][..]),
        (&[4, 8][..], &[4, 8, 2][..], &[8, 16][..]),
        (&[4, 8][..], &[4, 8][..], &[8, 16, 1][..]),
        (&[4, 8][..], &[5, 8][..], &[8, 16][..]),
        (&[4, 8][..], &[5, 8][..], &[8, 16][..]),
        (&[4, 8][..], &[4, 8][..], &[9, 16][..]),
    ] {
        let (mut eg, _, _, _, _, _) = concat_fuse_graph(
            x_dims,
            y_dims,
            wx_dims,
            Some(vec![8, 16]),
            good_attrs(),
            true,
            0,
        );
        assert!(
            apply(&mut eg, "concat_matmul_fuse").is_empty(),
            "{x_dims:?}/{y_dims:?}/{wx_dims:?}"
        );
    }
    // Left cat dim is not the contraction axis.
    let (mut eg, _, _, _, _, _) = concat_fuse_graph(
        &[4, 8],
        &[4, 8],
        &[8, 16],
        Some(vec![8, 16]),
        vec![Attr::Int(0)],
        true,
        0,
    );
    assert!(apply(&mut eg, "concat_matmul_fuse").is_empty());
    // Left cat node carries an extra attribute: not a one-attr cat.
    let (mut eg, _, _, _, _, _) = concat_fuse_graph(
        &[4, 8],
        &[4, 8],
        &[8, 16],
        Some(vec![8, 16]),
        vec![Attr::Int(1), Attr::Int(99)],
        true,
        0,
    );
    assert!(apply(&mut eg, "concat_matmul_fuse").is_empty());
    // Left class holding a reversed cat before the correctly ordered one:
    // cat_dim_for skips the reversed node and finds the ordered cat.
    let mut eg = EGraph::new();
    let x = leaf(&mut eg, "x", &[4, 8], false);
    let y = leaf(&mut eg, "y", &[4, 8], false);
    let wx = leaf(&mut eg, "wx", &[8, 16], true);
    let wy = leaf(&mut eg, "wy", &[8, 16], true);
    let cat_rev = cat_node(&mut eg, y, x, 1, &[4, 16]);
    // Two parents on the reversed cat class make it the merge survivor, so
    // its node precedes the ordered cat in the merged class.
    add_op(&mut eg, "neg", vec![cat_rev], Vec::new(), &[4, 16]);
    add_op(&mut eg, "relu", vec![cat_rev], Vec::new(), &[4, 16]);
    let cat_ok = cat_node(&mut eg, x, y, 1, &[4, 16]);
    let cat_w = cat_node(&mut eg, wx, wy, 0, &[16, 16]);
    let mm = add_op(&mut eg, "matmul", vec![cat_ok, cat_w], Vec::new(), &[4, 16]);
    eg.merge(cat_rev, cat_ok);
    assert_eq!(
        apply(&mut eg, "concat_matmul_fuse"),
        vec!["concat_matmul_fuse"]
    );
    assert!(has_op(&mut eg, mm, "add"));
    // Right cat dim is not axis 0.
    let (mut eg, _, _, _, _, _) = concat_fuse_graph(
        &[4, 8],
        &[4, 8],
        &[8, 16],
        Some(vec![8, 16]),
        good_attrs(),
        true,
        1,
    );
    assert!(apply(&mut eg, "concat_matmul_fuse").is_empty());
}

#[test]
fn concat_matmul_split_declines_cover_every_guard() {
    let build = |x_dims: &[i64], y_dims: &[i64], wx_dims: &[i64], wy_dims: &[i64]| {
        let mut eg = EGraph::new();
        let x = leaf(&mut eg, "x", x_dims, false);
        let y = leaf(&mut eg, "y", y_dims, false);
        let wx = leaf(&mut eg, "wx", wx_dims, true);
        let wy = leaf(&mut eg, "wy", wy_dims, true);
        let m1 = add_op(&mut eg, "matmul", vec![x, wx], Vec::new(), &[4, 16]);
        let m2 = add_op(&mut eg, "matmul", vec![y, wy], Vec::new(), &[4, 16]);
        let sum = add_op(&mut eg, "add", vec![m1, m2], Vec::new(), &[4, 16]);
        (eg, sum)
    };
    for (x_dims, y_dims, wx_dims, wy_dims) in [
        (&[8][..], &[8][..], &[8, 16][..], &[8, 16][..]),
        (&[4, 8][..], &[4, 8, 2][..], &[8, 16][..], &[8, 16][..]),
        (&[4, 8][..], &[4, 8][..], &[8, 16, 1][..], &[8, 16][..]),
        (&[4, 8][..], &[5, 8][..], &[8, 16][..], &[8, 16][..]),
        (&[4, 8][..], &[4, 8][..], &[8, 16][..], &[8, 17][..]),
        (&[4, 8][..], &[4, 8][..], &[9, 16][..], &[8, 16][..]),
    ] {
        let (mut eg, _sum) = build(x_dims, y_dims, wx_dims, wy_dims);
        assert!(
            apply(&mut eg, "concat_matmul_split").is_empty(),
            "{x_dims:?}/{y_dims:?}/{wx_dims:?}/{wy_dims:?}"
        );
    }
}

fn matmul_concat_graph(
    x_dims: &[i64],
    w1_dims: &[i64],
    w2_dims: &[i64],
    cat_attrs: Vec<Attr>,
) -> (EGraph, usize, usize, usize, usize, usize) {
    let mut eg = EGraph::new();
    let x = typed_leaf(
        &mut eg,
        "x",
        Some(dims_of_ints(x_dims)),
        Some("torch.float32"),
        false,
        None,
        None,
    );
    let w1 = typed_leaf(
        &mut eg,
        "w1",
        Some(dims_of_ints(w1_dims)),
        Some("torch.float32"),
        true,
        None,
        None,
    );
    let w2 = typed_leaf(
        &mut eg,
        "w2",
        Some(dims_of_ints(w2_dims)),
        Some("torch.float32"),
        true,
        None,
        None,
    );
    let m1 = add_op(&mut eg, "matmul", vec![x, w1], Vec::new(), &[4, 16]);
    let m2 = add_op(&mut eg, "matmul", vec![x, w2], Vec::new(), &[4, 24]);
    let cat = eg.add(
        ENode::new("cat", vec![m1, m2], cat_attrs),
        Some(meta(&[4, 40], false)),
    );
    (eg, cat, x, w1, w2, m1)
}

#[test]
fn matmul_concat_fuse_declines_cover_every_guard() {
    let dim1 = || vec![Attr::Int(1)];
    // Empty x shape and rank-1 w1 decline on the shape guards.
    let (mut eg, _, _, _, _, _) = matmul_concat_graph(&[], &[8, 16], &[8, 24], dim1());
    assert!(apply(&mut eg, "matmul_concat_fuse").is_empty());
    let (mut eg, _, _, _, _, _) = matmul_concat_graph(&[4, 8], &[8], &[8, 24], dim1());
    assert!(apply(&mut eg, "matmul_concat_fuse").is_empty());
    // w1/w2 row mismatch and x/w1 contraction mismatch decline.
    let (mut eg, _, _, _, _, _) = matmul_concat_graph(&[4, 8], &[8, 16], &[9, 24], dim1());
    assert!(apply(&mut eg, "matmul_concat_fuse").is_empty());
    let (mut eg, _, _, _, _, _) = matmul_concat_graph(&[4, 7], &[8, 16], &[8, 24], dim1());
    assert!(apply(&mut eg, "matmul_concat_fuse").is_empty());
    // Cat dim is not the last axis.
    let (mut eg, _, _, _, _, _) =
        matmul_concat_graph(&[4, 8], &[8, 16], &[8, 24], vec![Attr::Int(0)]);
    assert!(apply(&mut eg, "matmul_concat_fuse").is_empty());
    // Cat node with two attributes is not a one-attr cat.
    let (mut eg, _, _, _, _, _) = matmul_concat_graph(
        &[4, 8],
        &[8, 16],
        &[8, 24],
        vec![Attr::Int(1), Attr::Int(0)],
    );
    assert!(apply(&mut eg, "matmul_concat_fuse").is_empty());

    // Direct probes: wrong w1 / wrong w2 bindings find no first matmul, and
    // a cid class with no cat node at all never matches.
    let (mut eg, cat, x, w1, w2, _m1) = matmul_concat_graph(&[4, 8], &[8, 16], &[8, 24], dim1());
    let other1 = leaf(&mut eg, "other1", &[8, 16], true);
    assert!(apply_rule(
        &mut eg,
        "matmul_concat_fuse",
        cat,
        &subst_of(&[("x", x), ("w1", other1), ("w2", w2)])
    )
    .is_none());
    let other2 = leaf(&mut eg, "other2", &[8, 24], true);
    assert!(apply_rule(
        &mut eg,
        "matmul_concat_fuse",
        cat,
        &subst_of(&[("x", x), ("w1", w1), ("w2", other2)])
    )
    .is_none());
    assert!(apply_rule(
        &mut eg,
        "matmul_concat_fuse",
        x,
        &subst_of(&[("x", x), ("w1", w1), ("w2", w2)])
    )
    .is_none());

    // The left matmul class also holds a leaf node first (merge survivor by
    // parent count): first_matmul skips it and still finds the matmul.
    let mut eg = EGraph::new();
    let x = leaf(&mut eg, "x", &[4, 8], false);
    let w1 = leaf(&mut eg, "w1", &[8, 16], true);
    let w2 = leaf(&mut eg, "w2", &[8, 24], true);
    let m1 = add_op(&mut eg, "matmul", vec![x, w1], Vec::new(), &[4, 16]);
    let extra = leaf(&mut eg, "extra", &[4, 16], false);
    add_op(&mut eg, "neg", vec![extra], Vec::new(), &[4, 16]);
    add_op(&mut eg, "relu", vec![extra], Vec::new(), &[4, 16]);
    eg.merge(extra, m1);
    let m2 = add_op(&mut eg, "matmul", vec![x, w2], Vec::new(), &[4, 24]);
    let cat = cat_node(&mut eg, m1, m2, 1, &[4, 40]);
    assert_eq!(
        apply(&mut eg, "matmul_concat_fuse"),
        vec!["matmul_concat_fuse"]
    );
    assert!(has_op(&mut eg, cat, "matmul"));
}

fn slice_graph(
    x_dims: &[i64],
    w_dims: Option<Vec<i64>>,
    slice_attrs: Vec<Attr>,
) -> (EGraph, usize, usize, usize, usize) {
    let mut eg = EGraph::new();
    let x = leaf(&mut eg, "x", x_dims, false);
    let w = match &w_dims {
        Some(dims) => leaf(&mut eg, "w", dims, true),
        None => eg_add_unknown_shape(&mut eg, "w"),
    };
    let mm = add_op(&mut eg, "matmul", vec![x, w], Vec::new(), &[4, 64]);
    let cid = eg.add(
        ENode::new("slice", vec![mm], slice_attrs),
        Some(meta(&[4, 16], false)),
    );
    (eg, cid, x, w, mm)
}

#[test]
fn slice_matmul_declines_cover_every_guard() {
    let prunable = || vec![Attr::Int(1), Attr::Int(0), Attr::Int(16), Attr::Int(1)];
    // Shape guards: rank, weight rank, contraction, unknown weight shape.
    for (x_dims, w_dims) in [
        (&[32][..], Some(vec![32, 64])),
        (&[4, 32][..], Some(vec![32, 64, 1])),
        (&[4, 31][..], Some(vec![32, 64])),
        (&[4, 32][..], None),
    ] {
        let (mut eg, _, _, _, _) = slice_graph(x_dims, w_dims, prunable());
        assert!(apply(&mut eg, "slice_matmul").is_empty());
    }
    // Non-integer slice attributes decline on the int_attrs probe.
    let (mut eg, _, _, _, _) = slice_graph(
        &[4, 32],
        Some(vec![32, 64]),
        vec![
            Attr::Str("a".to_string()),
            Attr::Int(0),
            Attr::Int(16),
            Attr::Int(1),
        ],
    );
    assert!(apply(&mut eg, "slice_matmul").is_empty());
    // Slice attribute arity other than four declines.
    let (mut eg, _, _, _, _) = slice_graph(
        &[4, 32],
        Some(vec![32, 64]),
        vec![Attr::Int(1), Attr::Int(0), Attr::Int(16)],
    );
    assert!(apply(&mut eg, "slice_matmul").is_empty());
    // Bounds guards: wrong axis, empty range, negative start.
    for attrs in [
        vec![Attr::Int(0), Attr::Int(0), Attr::Int(16), Attr::Int(1)],
        vec![Attr::Int(1), Attr::Int(16), Attr::Int(16), Attr::Int(1)],
        vec![Attr::Int(1), Attr::Int(-1), Attr::Int(16), Attr::Int(1)],
    ] {
        let (mut eg, _, _, _, _) = slice_graph(&[4, 32], Some(vec![32, 64]), attrs);
        assert!(apply(&mut eg, "slice_matmul").is_empty());
    }

    // Direct probes: cid is the matmul class itself (no slice node), and the
    // sliced child is a matmul over a different weight.
    let (mut eg, cid, x, w, mm) = slice_graph(&[4, 32], Some(vec![32, 64]), prunable());
    assert!(apply_rule(
        &mut eg,
        "slice_matmul",
        mm,
        &subst_of(&[("x", x), ("w", w)])
    )
    .is_none());
    let other_w = leaf(&mut eg, "other_w", &[32, 64], true);
    let other_mm = add_op(&mut eg, "matmul", vec![x, other_w], Vec::new(), &[4, 64]);
    let other_slice = eg.add(
        ENode::new("slice", vec![other_mm], prunable()),
        Some(meta(&[4, 16], false)),
    );
    assert!(apply_rule(
        &mut eg,
        "slice_matmul",
        other_slice,
        &subst_of(&[("x", x), ("w", w)])
    )
    .is_none());
    let _ = cid;
}

#[allow(clippy::too_many_arguments)]
fn conv_graph(
    x_dims: &[i64],
    w_dims: Option<Vec<i64>>,
    bias_dims: Option<Vec<i64>>,
    attrs: Vec<i64>,
    x_const: bool,
    w_const: bool,
    biased: bool,
) -> (EGraph, usize, usize, usize, Option<usize>) {
    let mut eg = EGraph::new();
    let mk = |eg: &mut EGraph, name: &str, dims: Option<Vec<i64>>, is_const: bool| {
        typed_leaf(
            eg,
            name,
            dims.map(|d| dims_of_ints(&d)),
            Some("torch.float32"),
            is_const,
            None,
            None,
        )
    };
    let x_dims_opt = if x_dims.is_empty() {
        None
    } else {
        Some(x_dims.to_vec())
    };
    let x = mk(&mut eg, "x", x_dims_opt, x_const);
    let w = mk(&mut eg, "w", w_dims, w_const);
    let mut args = vec![x, w];
    let bias = if biased {
        let b = mk(&mut eg, "b", bias_dims, true);
        args.push(b);
        Some(b)
    } else {
        None
    };
    let conv = eg.add(
        ENode::new(
            "conv2d",
            args,
            attrs.iter().map(|v| Attr::Int(*v)).collect(),
        ),
        Some(meta(&[2, 6, 3, 5], false)),
    );
    (eg, conv, x, w, bias)
}

#[test]
fn conv2d_1x1_unbiased_and_all_const_fire() {
    let good = vec![1, 1, 0, 0, 1, 1, 1];
    // Plain (unbiased, non-const inputs) rewrite.
    let (mut eg, conv, _, _, _) = conv_graph(
        &[2, 4, 3, 5],
        Some(vec![6, 4, 1, 1]),
        None,
        good.clone(),
        false,
        false,
        false,
    );
    assert_eq!(
        apply(&mut eg, "conv2d_1x1_to_matmul"),
        vec!["conv2d_1x1_to_matmul"]
    );
    assert!(has_op(&mut eg, conv, "permute"));
    // All-constant inputs take the combined-const path (unbiased).
    let (mut eg, conv, _, _, _) = conv_graph(
        &[2, 4, 3, 5],
        Some(vec![6, 4, 1, 1]),
        None,
        good.clone(),
        true,
        true,
        false,
    );
    assert_eq!(
        apply(&mut eg, "conv2d_1x1_to_matmul"),
        vec!["conv2d_1x1_to_matmul"]
    );
    assert!(has_op(&mut eg, conv, "permute"));
    // All-constant biased rewrite.
    let (mut eg, conv, _, _, _) = conv_graph(
        &[2, 4, 3, 5],
        Some(vec![6, 4, 1, 1]),
        Some(vec![6]),
        good,
        true,
        true,
        true,
    );
    assert_eq!(
        apply(&mut eg, "conv2d_1x1_bias_to_matmul"),
        vec!["conv2d_1x1_bias_to_matmul"]
    );
    assert!(has_op(&mut eg, conv, "permute"));
}

#[test]
fn conv2d_1x1_declines_cover_every_guard() {
    let good = vec![1, 1, 0, 0, 1, 1, 1];
    // Attribute arity other than seven declines immediately.
    let (mut eg, _, _, _, _) = conv_graph(
        &[2, 4, 3, 5],
        Some(vec![6, 4, 1, 1]),
        None,
        vec![1, 1, 0, 0, 1, 1],
        false,
        false,
        false,
    );
    assert!(apply(&mut eg, "conv2d_1x1_to_matmul").is_empty());
    // Pointwise guard values: stride 2 declines.
    let (mut eg, _, _, _, _) = conv_graph(
        &[2, 4, 3, 5],
        Some(vec![6, 4, 1, 1]),
        None,
        vec![1, 1, 0, 0, 2, 1, 1],
        false,
        false,
        false,
    );
    assert!(apply(&mut eg, "conv2d_1x1_to_matmul").is_empty());
    // Unknown weight shape declines on the shapes probe.
    let (mut eg, _, _, _, _) =
        conv_graph(&[2, 4, 3, 5], None, None, good.clone(), false, false, false);
    assert!(apply(&mut eg, "conv2d_1x1_to_matmul").is_empty());
    // Input/weight rank other than four declines.
    let (mut eg, _, _, _, _) = conv_graph(
        &[2, 4, 5],
        Some(vec![6, 4, 1, 1]),
        None,
        good.clone(),
        false,
        false,
        false,
    );
    assert!(apply(&mut eg, "conv2d_1x1_to_matmul").is_empty());
    let (mut eg, _, _, _, _) = conv_graph(
        &[2, 4, 3, 5],
        Some(vec![6, 4, 1]),
        None,
        good.clone(),
        false,
        false,
        false,
    );
    assert!(apply(&mut eg, "conv2d_1x1_to_matmul").is_empty());
    // Kernel larger than 1x1 and channel mismatch decline.
    let (mut eg, _, _, _, _) = conv_graph(
        &[2, 4, 3, 5],
        Some(vec![6, 4, 3, 1]),
        None,
        good.clone(),
        false,
        false,
        false,
    );
    assert!(apply(&mut eg, "conv2d_1x1_to_matmul").is_empty());
    let (mut eg, _, _, _, _) = conv_graph(
        &[2, 4, 3, 5],
        Some(vec![6, 5, 1, 1]),
        None,
        good.clone(),
        false,
        false,
        false,
    );
    assert!(apply(&mut eg, "conv2d_1x1_to_matmul").is_empty());
    // Biased: wrong bias length and unknown bias shape decline.
    let (mut eg, _, _, _, _) = conv_graph(
        &[2, 4, 3, 5],
        Some(vec![6, 4, 1, 1]),
        Some(vec![7]),
        good.clone(),
        false,
        false,
        true,
    );
    assert!(apply(&mut eg, "conv2d_1x1_bias_to_matmul").is_empty());
    let (mut eg, _, _, _, _) = conv_graph(
        &[2, 4, 3, 5],
        Some(vec![6, 4, 1, 1]),
        None,
        good.clone(),
        false,
        false,
        true,
    );
    assert!(apply(&mut eg, "conv2d_1x1_bias_to_matmul").is_empty());

    // Direct probes: cid without a conv2d node, and conv over other inputs.
    let (mut eg, conv, x, w, _) = conv_graph(
        &[2, 4, 3, 5],
        Some(vec![6, 4, 1, 1]),
        None,
        good,
        false,
        false,
        false,
    );
    assert!(apply_rule(
        &mut eg,
        "conv2d_1x1_to_matmul",
        x,
        &subst_of(&[("x", x), ("w", w)])
    )
    .is_none());
    let other_x = leaf(&mut eg, "other_x", &[2, 4, 3, 5], false);
    assert!(apply_rule(
        &mut eg,
        "conv2d_1x1_to_matmul",
        conv,
        &subst_of(&[("x", other_x), ("w", w)])
    )
    .is_none());
}

#[test]
fn leftover_branch_probes() {
    // Symbolic contraction extent: matmul_const_bounds declines to None and
    // the 2D associativity tiers still fire with unbounded intermediates.
    let mut eg = EGraph::new();
    let x = leaf(&mut eg, "x", &[4, 8], false);
    let y = typed_leaf(
        &mut eg,
        "y",
        Some(vec![Dim::Int(8), Dim::Other("K".to_string())]),
        Some("torch.float32"),
        true,
        None,
        Some((2.0, 2.0, false)),
    );
    let z = typed_leaf(
        &mut eg,
        "z",
        Some(vec![Dim::Other("K".to_string()), Dim::Int(32)]),
        Some("torch.float32"),
        true,
        None,
        Some((3.0, 3.0, false)),
    );
    let cid = typed_leaf(
        &mut eg,
        "cid",
        Some(dims_of_ints(&[4, 32])),
        Some("torch.float32"),
        false,
        None,
        None,
    );
    assert!(apply_rule(
        &mut eg,
        "matmul_assoc_right",
        cid,
        &subst_of(&[("x", x), ("y", y), ("z", z)])
    )
    .is_some());

    // Scalar operand under an unknown tag: absorb keeps the legacy fire.
    let mut eg = EGraph::new();
    let x = leaf(&mut eg, "x", &[4, 8], false);
    let scale = typed_leaf(
        &mut eg,
        "scale",
        Some(Vec::new()),
        Some("torch.int32"),
        true,
        Some(2.0),
        None,
    );
    let weight = typed_leaf(
        &mut eg,
        "w",
        Some(dims_of_ints(&[8, 16])),
        Some("torch.int32"),
        true,
        None,
        Some((0.5, 0.25, false)),
    );
    let scaled = add_op(&mut eg, "mul", vec![x, scale], Vec::new(), &[4, 8]);
    let cid = eg.add(
        ENode::new("matmul", vec![scaled, weight], Vec::new()),
        Some(meta_full(
            Some(dims_of_ints(&[4, 16])),
            Some("torch.int32"),
            false,
            None,
            None,
        )),
    );
    assert!(apply_rule(
        &mut eg,
        "absorb_scale_into_matmul",
        cid,
        &subst_of(&[("x", x), ("y", scale), ("z", weight)])
    )
    .is_some());

    // Bounded intermediates under an unknown (int) tag: matmul_intermediate
    // keeps only the float64-level bound and the fold fires.
    let mut eg = EGraph::new();
    let mk = |eg: &mut EGraph, name: &str, dims: &[i64], bounds: Option<(f64, f64, bool)>| {
        typed_leaf(
            eg,
            name,
            Some(dims_of_ints(dims)),
            Some("torch.int32"),
            bounds.is_some(),
            None,
            bounds,
        )
    };
    let x = mk(&mut eg, "x", &[4, 8], None);
    let y = mk(&mut eg, "y", &[8, 16], Some((2.0, 2.0, false)));
    let z = mk(&mut eg, "z", &[16, 32], Some((3.0, 3.0, false)));
    let cid = mk(&mut eg, "cid", &[4, 32], None);
    assert!(apply_rule(
        &mut eg,
        "matmul_assoc_right",
        cid,
        &subst_of(&[("x", x), ("y", y), ("z", z)])
    )
    .is_some());

    // Broadcast with the unknown shape on the right operand.
    let f32 = "torch.float32";
    let mut y = scalar_spec(f32, 2.0);
    y.dims = Some(vec![4, 8]);
    let mut z = scalar_spec(f32, 3.0);
    z.dims = None;
    let (mut eg, result, y_cid, z_cid) =
        const_binary_apply("mul_const_assoc", "mul", Some(f32), &y, &z);
    assert!(result.is_some());
    assert_eq!(
        combined_meta(&mut eg, "mul", y_cid, z_cid).unwrap().shape,
        shape(&[4, 8])
    );

    // class_layout: a layout node whose shape differs from the class shape
    // is skipped, leaving the class as its own identity root.
    let mut eg = EGraph::new();
    let base = leaf(&mut eg, "base", &[2, 3], false);
    let layout23 = Layout::identity(&sym_shape(&[2, 3])).unwrap();
    let node = eg.add(
        ENode::new("layout", vec![base], layout23.to_attrs()),
        Some(meta(&[6], false)),
    );
    let (root, layout) = class_layout(&mut eg, node).unwrap();
    assert_eq!(eg.find(root), eg.find(node));
    assert!(layout.is_identity());

    // class_layout: a canonical layout node alone is read back directly.
    let mut eg = EGraph::new();
    let flat = leaf(&mut eg, "flat", &[6], false);
    let split = Layout::identity(&sym_shape(&[6]))
        .unwrap()
        .reshape(&sym_shape(&[2, 3]))
        .unwrap();
    let slot = canonical_slot_class(&mut eg, flat, &split).unwrap();
    let (root, layout) = class_layout(&mut eg, slot).unwrap();
    assert_eq!(eg.find(root), eg.find(flat));
    assert_eq!(layout.shape, sym_shape(&[2, 3]));
    assert_eq!(layout.base_shape, sym_shape(&[6]));

    // Pushdown broadcast with wildly mismatched operand shapes declines at
    // the broadcast-shape check on both candidates.
    let mut eg = EGraph::new();
    let x = leaf(&mut eg, "x", &[2, 3, 4], false);
    let p = layout_node(
        &mut eg,
        "permute",
        x,
        vec![tuple_ints(&[2, 0, 1])],
        &[4, 2, 3],
    );
    let wild = leaf(&mut eg, "wild", &[5, 7, 9], false);
    let combined = add_op(&mut eg, "add", vec![p, wild], Vec::new(), &[4, 2, 3]);
    layout_node(
        &mut eg,
        "transpose",
        combined,
        vec![Attr::Int(0), Attr::Int(2)],
        &[3, 2, 4],
    );
    assert!(apply(&mut eg, "layout_pushdown_transpose_add").is_empty());
}

#[test]
fn merged_class_node_skip_probes() {
    // A non-matmul node merged ahead of the matmul in the matched class is
    // skipped by the concat-fuse scan, which still finds the matmul.
    let mut eg = EGraph::new();
    let x = leaf(&mut eg, "x", &[4, 8], false);
    let y = leaf(&mut eg, "y", &[4, 8], false);
    let wx = leaf(&mut eg, "wx", &[8, 16], true);
    let wy = leaf(&mut eg, "wy", &[8, 16], true);
    let cat_x = cat_node(&mut eg, x, y, 1, &[4, 16]);
    let cat_w = cat_node(&mut eg, wx, wy, 0, &[16, 16]);
    let mm = add_op(&mut eg, "matmul", vec![cat_x, cat_w], Vec::new(), &[4, 16]);
    let extra = leaf(&mut eg, "extra", &[4, 16], false);
    add_op(&mut eg, "neg", vec![extra], Vec::new(), &[4, 16]);
    add_op(&mut eg, "relu", vec![extra], Vec::new(), &[4, 16]);
    eg.merge(extra, mm);
    assert_eq!(
        apply(&mut eg, "concat_matmul_fuse"),
        vec!["concat_matmul_fuse"]
    );
    assert!(has_op(&mut eg, mm, "add"));

    // Layout-assoc right: a non-matmul node ahead of the outer matmul in cid
    // is skipped; a permute node ahead of the transpose in the layout class
    // is skipped by the layout-op check. Both still match.
    let (mut eg, outer, x, y, z) = layout_assoc_right_graph(
        &[2, 4, 8],
        &[2, 8, 16],
        &[2, 4, 32],
        &[2, 16, 32],
        "transpose",
        vec![Attr::Int(1), Attr::Int(2)],
    );
    let laid_root = nodes_vec(&mut eg, outer)[0].args[0];
    let mm_root = nodes_vec(&mut eg, laid_root)[0].args[0];
    let permuted = eg.add(
        ENode::new("permute", vec![mm_root], vec![tuple_ints(&[0, 2, 1])]),
        Some(meta(&[2, 16, 4], false)),
    );
    add_op(&mut eg, "neg", vec![permuted], Vec::new(), &[2, 16, 4]);
    add_op(&mut eg, "relu", vec![permuted], Vec::new(), &[2, 16, 4]);
    eg.merge(permuted, laid_root);
    let extra = leaf(&mut eg, "extra", &[2, 16, 32], false);
    add_op(&mut eg, "neg", vec![extra], Vec::new(), &[2, 16, 32]);
    add_op(&mut eg, "relu", vec![extra], Vec::new(), &[2, 16, 32]);
    let survivor = eg.merge(extra, outer);
    let result = apply_rule(
        &mut eg,
        "matmul_transpose_assoc_right",
        survivor,
        &subst_of(&[("x", x), ("y", y), ("z", z)]),
    );
    assert!(result.is_some());
}

#[test]
fn sdpa_permute_without_mask_fires() {
    let (mut eg, cid, _sdpa, _q, _m) = sdpa_graph(
        Some(dims_of_ints(&[2, 3, 4, 8])),
        Some(dims_of_ints(&[2, 3, 4, 8])),
        Some(dims_of_ints(&[2, 3, 4, 8])),
        None,
        sdpa_attrs(0),
        Some("torch.float32"),
        Some("torch.float32"),
        "permute",
        vec![tuple_ints(&[1, 0, 2, 3])],
        &[3, 2, 4, 8],
        true,
        3,
        false,
    );
    assert_eq!(
        apply(&mut eg, "sdpa_permute_batch"),
        vec!["sdpa_permute_batch"]
    );
    let pushed = nodes_vec(&mut eg, cid)
        .into_iter()
        .filter(|node| node.op == "sdpa")
        .next_back()
        .expect("pushed sdpa exists");
    assert_eq!(pushed.args.len(), 3);
}

#[test]
fn sdpa_head_split_transpose_and_permute_restructure_mha_gqa_and_masks() {
    use markat_egraph_rs::rules::SDPA_HEAD_RULE_NAMES;

    let mut eg = EGraph::new();
    let q_bshd = leaf(&mut eg, "q_bshd", &[2, 16, 8, 64], false);
    let k_bshd = leaf(&mut eg, "k_bshd", &[2, 16, 2, 64], false); // GQA: 8 % 2 == 0
    let v_bshd = leaf(&mut eg, "v_bshd", &[2, 16, 2, 64], false);
    let mask_2d = leaf(&mut eg, "mask_2d", &[16, 16], false);

    let q_bh = eg.add(
        ENode::new("transpose", vec![q_bshd], vec![Attr::Int(1), Attr::Int(2)]),
        Some(meta(&[2, 8, 16, 64], false)),
    );
    let k_bh = eg.add(
        ENode::new(
            "permute",
            vec![k_bshd],
            vec![Attr::Tuple(vec![
                Attr::Int(0),
                Attr::Int(2),
                Attr::Int(1),
                Attr::Int(3),
            ])],
        ),
        Some(meta(&[2, 2, 16, 64], false)),
    );
    let v_bh = eg.add(
        ENode::new("transpose", vec![v_bshd], vec![Attr::Int(1), Attr::Int(2)]),
        Some(meta(&[2, 2, 16, 64], false)),
    );
    let sdpa = eg.add(
        ENode::new(
            "sdpa",
            vec![q_bh, k_bh, v_bh, mask_2d],
            vec![Attr::Int(0), Attr::Int(1), Attr::float(0.125)],
        ),
        Some(meta(&[2, 8, 16, 64], false)),
    );
    let head_merge = eg.add(
        ENode::new("transpose", vec![sdpa], vec![Attr::Int(1), Attr::Int(2)]),
        Some(meta(&[2, 16, 8, 64], false)),
    );

    // Declining guard: 3D partial mask must not rewrite.
    let bad_mask = leaf(&mut eg, "bad_mask", &[2, 16, 16], false);
    let bad_sdpa = eg.add(
        ENode::new(
            "sdpa",
            vec![q_bh, k_bh, v_bh, bad_mask],
            vec![Attr::Int(0), Attr::Int(0), Attr::float(0.0)],
        ),
        Some(meta(&[2, 8, 16, 64], false)),
    );
    let bad_merge = eg.add(
        ENode::new(
            "permute",
            vec![bad_sdpa],
            vec![Attr::Tuple(vec![
                Attr::Int(0),
                Attr::Int(2),
                Attr::Int(1),
                Attr::Int(3),
            ])],
        ),
        Some(meta(&[2, 16, 8, 64], false)),
    );

    let rules: Vec<String> = SDPA_HEAD_RULE_NAMES
        .iter()
        .map(|s| (*s).to_string())
        .collect();
    let triggered = saturate(&mut eg, &rules, 3, 500);
    assert_eq!(triggered, vec!["sdpa_head_split_transpose".to_string()]);
    assert!(node_ops(&mut eg, head_merge).contains(&"sdpa_bshd".to_string()));
    assert!(!node_ops(&mut eg, bad_merge).contains(&"sdpa_bshd".to_string()));
}

#[test]
fn quarot_equational_conjugation_commutes_and_telescopes() {
    use markat_egraph_rs::rules::QUAROT_RULE_NAMES;

    let mut eg = EGraph::new();
    let x = leaf(&mut eg, "x", &[1, 3, 8, 8], false);
    let w_conv = leaf(&mut eg, "w_conv", &[32, 3, 4, 4], true);
    let q = leaf(&mut eg, "q", &[32, 32], true);
    let w_lin = leaf(&mut eg, "w_lin", &[32, 32], true);

    let conv = eg.add(
        ENode::new(
            "conv2d",
            vec![x, w_conv],
            vec![
                Attr::Int(4),
                Attr::Int(4),
                Attr::Int(0),
                Attr::Int(0),
                Attr::Int(1),
                Attr::Int(1),
                Attr::Int(1),
            ],
        ),
        Some(meta(&[1, 32, 2, 2], false)),
    );
    let rotated_conv = eg.add(
        ENode::new("ortho_mul", vec![conv, q], Vec::new()),
        Some(meta(&[1, 32, 2, 2], false)),
    );
    let norm_in = eg.add(
        ENode::new("ortho_mul", vec![conv, q], Vec::new()),
        Some(meta(&[1, 32, 2, 2], false)),
    );
    let normed = eg.add(
        ENode::new("rms_norm", vec![norm_in], Vec::new()),
        Some(meta(&[1, 32, 2, 2], false)),
    );
    let mm = eg.add(
        ENode::new("matmul", vec![norm_in, w_lin], Vec::new()),
        Some(meta(&[1, 32, 2, 2], false)),
    );
    let double_rot = eg.add(
        ENode::new("ortho_mul", vec![norm_in, q], Vec::new()),
        Some(meta(&[1, 32, 2, 2], false)),
    );

    let q_in = leaf(&mut eg, "q_in", &[1, 4, 8, 32], false);
    let k_in = leaf(&mut eg, "k_in", &[1, 4, 8, 32], false);
    let v_in = leaf(&mut eg, "v_in", &[1, 4, 8, 32], false);
    let rq = eg.add(
        ENode::new("ortho_mul", vec![q_in, q], Vec::new()),
        Some(meta(&[1, 4, 8, 32], false)),
    );
    let rk = eg.add(
        ENode::new("ortho_mul", vec![k_in, q], Vec::new()),
        Some(meta(&[1, 4, 8, 32], false)),
    );
    let sdpa_rot = eg.add(
        ENode::new("sdpa", vec![rq, rk, v_in], Vec::new()),
        Some(meta(&[1, 4, 8, 32], false)),
    );
    let sdpa_orig = eg.add(
        ENode::new("sdpa", vec![q_in, k_in, v_in], Vec::new()),
        Some(meta(&[1, 4, 8, 32], false)),
    );

    let rules: Vec<String> = QUAROT_RULE_NAMES.iter().map(|s| (*s).to_string()).collect();
    let triggered = saturate(&mut eg, &rules, 4, 1000);
    assert!(triggered.contains(&"ortho_mul_conv2d".to_string()));
    assert!(triggered.contains(&"ortho_mul_rms_norm".to_string()));
    assert!(triggered.contains(&"ortho_mul_matmul".to_string()));
    assert!(triggered.contains(&"ortho_mul_cancel".to_string()));
    assert!(triggered.contains(&"ortho_mul_sdpa".to_string()));

    assert!(node_ops(&mut eg, rotated_conv).contains(&"conv2d".to_string()));
    assert!(node_ops(&mut eg, normed).contains(&"ortho_mul".to_string()));
    assert_eq!(eg.find(double_rot), eg.find(conv));
    assert_eq!(eg.find(sdpa_rot), eg.find(sdpa_orig));
    let _ = mm;
}

#[test]
fn eager_intern_simplifies_orientable_identities_and_scalars() {
    let mut eg = EGraph::new().with_eager_simplify(true);
    let x = leaf(&mut eg, "x", &[2, 4], false);
    let neg_zero = scalar(&mut eg, -0.0);
    let pos_zero = scalar(&mut eg, 0.0);
    let one = scalar(&mut eg, 1.0);

    assert_eq!(
        eg.add(
            ENode::new("add", vec![x, neg_zero], Vec::new()),
            Some(meta(&[2, 4], false))
        ),
        x
    );
    assert_eq!(
        eg.add(
            ENode::new("add", vec![neg_zero, x], Vec::new()),
            Some(meta(&[2, 4], false))
        ),
        x
    );
    assert_eq!(
        eg.add(
            ENode::new("sub", vec![x, pos_zero], Vec::new()),
            Some(meta(&[2, 4], false))
        ),
        x
    );
    assert_eq!(
        eg.add(
            ENode::new("mul", vec![x, one], Vec::new()),
            Some(meta(&[2, 4], false))
        ),
        x
    );
    assert_eq!(
        eg.add(
            ENode::new("mul", vec![one, x], Vec::new()),
            Some(meta(&[2, 4], false))
        ),
        x
    );
    assert_eq!(
        eg.add(
            ENode::new("div", vec![x, one], Vec::new()),
            Some(meta(&[2, 4], false))
        ),
        x
    );

    let nx = eg.add(
        ENode::new("neg", vec![x], Vec::new()),
        Some(meta(&[2, 4], false)),
    );
    assert_ne!(nx, x);
    assert_eq!(
        eg.add(
            ENode::new("neg", vec![nx], Vec::new()),
            Some(meta(&[2, 4], false))
        ),
        x
    );

    assert_eq!(
        eg.add(
            ENode::new(
                "reshape",
                vec![x],
                vec![Attr::Tuple(vec![Attr::Int(2), Attr::Int(4)])],
            ),
            Some(meta(&[2, 4], false)),
        ),
        x
    );

    // Scalar literal arithmetic.
    let two = scalar(&mut eg, 2.0);
    let three = scalar(&mut eg, 3.0);
    let s_meta = ClassMeta {
        conflict: None,
        shape: Some(Vec::new()),
        dtype: Some("torch.float32".to_string()),
        is_const: true,
        scalar_val: None,
        const_bounds: None,
        interval: None,
        contiguity: None,
        fanout: 0,
        error_bound: None,
    };
    let five = eg.add(
        ENode::new("add", vec![two, three], Vec::new()),
        Some(s_meta.clone()),
    );
    assert_eq!(eg.meta(five).scalar_val, Some(5.0));
    let sub_c = eg.add(
        ENode::new("sub", vec![five, two], Vec::new()),
        Some(s_meta.clone()),
    );
    assert_eq!(eg.meta(sub_c).scalar_val, Some(3.0));
    let mul_c = eg.add(
        ENode::new("mul", vec![two, three], Vec::new()),
        Some(s_meta.clone()),
    );
    assert_eq!(eg.meta(mul_c).scalar_val, Some(6.0));
    let div_c = eg.add(
        ENode::new("div", vec![mul_c, two], Vec::new()),
        Some(s_meta.clone()),
    );
    assert_eq!(eg.meta(div_c).scalar_val, Some(3.0));
    let neg_c = eg.add(
        ENode::new("neg", vec![two], Vec::new()),
        Some(s_meta.clone()),
    );
    assert_eq!(eg.meta(neg_c).scalar_val, Some(-2.0));

    // Guards: +0.0 on add, dtype mismatch, shape mismatch, div by 0 must not fold.
    assert_ne!(
        eg.add(
            ENode::new("add", vec![x, pos_zero], Vec::new()),
            Some(meta(&[2, 4], false))
        ),
        x
    );
    let xi = eg.add(
        ENode::new("leaf", Vec::new(), vec![Attr::Str("xi".to_string())]),
        Some(ClassMeta {
            conflict: None,
            shape: shape(&[2, 4]),
            dtype: Some("torch.int32".to_string()),
            is_const: false,
            scalar_val: None,
            const_bounds: None,
            interval: None,
            contiguity: None,
            fanout: 0,
            error_bound: None,
        }),
    );
    assert_ne!(
        eg.add(
            ENode::new("mul", vec![xi, one], Vec::new()),
            Some(meta(&[2, 4], false)),
        ),
        xi
    );
    assert_ne!(
        eg.add(
            ENode::new("reshape", vec![x], vec![Attr::Tuple(vec![Attr::Int(8)])],),
            Some(meta(&[8], false)),
        ),
        x
    );
    let div_zero = eg.add(
        ENode::new("div", vec![two, pos_zero], Vec::new()),
        Some(s_meta),
    );
    assert_eq!(eg.meta(div_zero).scalar_val, None);
}

#[test]
fn semi_naive_delta_matching_examines_only_delta_on_subsequent_iterations() {
    use markat_egraph_rs::ematching::ematch_delta;
    use markat_egraph_rs::saturation::saturate_step;

    let mut eg = EGraph::new();
    for i in 0..200 {
        let a = leaf(&mut eg, &format!("a{i}"), &[4], false);
        eg.add(
            ENode::new("add", vec![a, a], Vec::new()),
            Some(meta(&[4], false)),
        );
    }
    let x = leaf(&mut eg, "x", &[4], false);
    let n1 = eg.add(
        ENode::new("neg", vec![x], Vec::new()),
        Some(meta(&[4], false)),
    );
    let n2 = eg.add(
        ENode::new("neg", vec![n1], Vec::new()),
        Some(meta(&[4], false)),
    );

    let rules = vec!["double_neg".to_string(), "add_zero_right".to_string()];
    let step1 = saturate_step(&mut eg, &rules, 10_000);
    assert_eq!(step1, Some(vec!["double_neg".to_string()]));
    assert_eq!(eg.find(n2), eg.find(x));

    // After step 1, add_zero_right has no delta nodes -> 0 inspected nodes.
    let add_pat = pattern_for("add_zero_right").unwrap();
    let since = eg.rule_last_epoch("add_zero_right");
    let (matches, inspected) = ematch_delta(&mut eg, &add_pat, since);
    assert!(matches.is_empty());
    assert_eq!(inspected, 0);
}

#[test]
fn flat_ac_const_cancel_collapses_twelve_term_chain() {
    let int_meta = || ClassMeta {
        conflict: None,
        shape: shape(&[4]),
        dtype: Some("torch.int32".to_string()),
        is_const: false,
        scalar_val: None,
        const_bounds: None,
        interval: None,
        contiguity: None,
        fanout: 0,
        error_bound: None,
    };
    let int_const = |eg: &mut EGraph, v: f64| {
        eg.add(
            ENode::new("scalar", Vec::new(), vec![Attr::float(v)]),
            Some(ClassMeta {
                conflict: None,
                shape: Some(Vec::new()),
                dtype: Some("torch.int32".to_string()),
                is_const: true,
                scalar_val: Some(v),
                const_bounds: None,
                interval: None,
                contiguity: None,
                fanout: 0,
                error_bound: None,
            }),
        )
    };
    let mut eg = EGraph::new();
    let x = eg.add(
        ENode::new("leaf", Vec::new(), vec![Attr::Str("x".to_string())]),
        Some(int_meta()),
    );
    let consts: Vec<usize> = (1..=6).map(|k| int_const(&mut eg, k as f64)).collect();
    let mut cur = x;
    for &c in &consts {
        cur = eg.add(
            ENode::new("add", vec![cur, c], Vec::new()),
            Some(int_meta()),
        );
    }
    for &c in consts.iter().rev() {
        cur = eg.add(
            ENode::new("sub", vec![cur, c], Vec::new()),
            Some(int_meta()),
        );
    }
    let nodes_before = eg.num_nodes();
    let rules = vec![
        "add_const_cancel".to_string(),
        "sub_const_cancel".to_string(),
    ];
    let triggered = saturate(&mut eg, &rules, 2, 500);
    assert!(!triggered.is_empty());
    assert_eq!(eg.find(cur), eg.find(x));
    assert!(eg.num_nodes() <= nodes_before + 12);
}

#[test]
fn flat_ac_eight_way_concat_matmul_fuses_in_at_most_two_iterations() {
    let mut eg = EGraph::new();
    let xs: Vec<usize> = (0..8)
        .map(|i| leaf(&mut eg, &format!("x{i}"), &[2, 4], false))
        .collect();
    let ws: Vec<usize> = (0..8)
        .map(|i| leaf(&mut eg, &format!("w{i}"), &[4, 8], true))
        .collect();
    let cat_x = eg.add(
        ENode::new("cat", xs, vec![Attr::Int(1)]),
        Some(meta(&[2, 32], false)),
    );
    let cat_w = eg.add(
        ENode::new("cat", ws, vec![Attr::Int(0)]),
        Some(meta(&[32, 8], true)),
    );
    let mm = eg.add(
        ENode::new("matmul", vec![cat_x, cat_w], Vec::new()),
        Some(meta(&[2, 8], false)),
    );
    let triggered = saturate(&mut eg, &["concat_matmul_fuse".to_string()], 2, 500);
    assert_eq!(triggered, vec!["concat_matmul_fuse".to_string()]);
    assert!(node_ops(&mut eg, mm).contains(&"add".to_string()));
}

// --- MKT-1385 CERES scheduler -------------------------------------------------

#[test]
fn scheduler_classification_partitions_standard_rules() {
    use markat_egraph_rs::scheduler::{classify_rule, RuleClass};
    let mut expansive = Vec::new();
    for name in RULE_NAMES {
        match classify_rule(name) {
            RuleClass::Expansive => expansive.push(name),
            RuleClass::Shrinking | RuleClass::Bridge => {}
        }
    }
    expansive.sort_unstable();
    assert_eq!(
        expansive,
        vec![
            "affine_matmul_collapse",
            "concat_matmul_fuse",
            "matmul_assoc_left",
            "matmul_assoc_right",
            "matmul_permute_assoc_left",
            "matmul_permute_assoc_right",
            "matmul_transpose_assoc_left",
            "matmul_transpose_assoc_right",
        ]
    );
    // Per-rewrite reads (rules.rs): concat_matmul_fuse turns one matmul
    // over cats into add(matmul, matmul) -- expansive; the other two
    // collapse two matmuls into one -- shrinking.
    assert_eq!(classify_rule("concat_matmul_fuse"), RuleClass::Expansive);
    assert_eq!(classify_rule("concat_matmul_split"), RuleClass::Shrinking);
    assert_eq!(classify_rule("matmul_concat_fuse"), RuleClass::Shrinking);
    assert_eq!(classify_rule("ortho_mul_cancel"), RuleClass::Shrinking);
    assert_eq!(classify_rule("ortho_mul_sdpa"), RuleClass::Shrinking);
    assert_eq!(classify_rule("ortho_mul_add"), RuleClass::Bridge);
    assert_eq!(classify_rule("ortho_mul_rms_norm"), RuleClass::Bridge);
    assert_eq!(classify_rule("ortho_mul_conv2d"), RuleClass::Bridge);
    assert_eq!(classify_rule("ortho_mul_matmul"), RuleClass::Bridge);
    assert_eq!(
        classify_rule("sdpa_head_split_transpose"),
        RuleClass::Bridge
    );
    assert_eq!(classify_rule("sdpa_head_split_permute"), RuleClass::Bridge);
    assert_eq!(classify_rule("double_neg"), RuleClass::Shrinking);
    assert_eq!(
        classify_rule("layout_canonical_reshape"),
        RuleClass::Shrinking
    );
    assert_eq!(classify_rule("transpose_matmul_duality"), RuleClass::Bridge);
    assert_eq!(
        classify_rule("layout_pushdown_transpose_relu"),
        RuleClass::Bridge
    );
    assert_eq!(classify_rule("no_such_rule"), RuleClass::Bridge);
    assert_eq!(classify_rule(""), RuleClass::Bridge);
    assert_eq!(classify_rule("layout_canonical_nope"), RuleClass::Bridge);
}

#[test]
fn scheduler_order_is_stable_partition_and_pressure_boundary_is_exact() {
    use markat_egraph_rs::scheduler::{is_pressured, scheduled_rule_names};
    let names: Vec<String> = [
        "matmul_assoc_left",
        "double_neg",
        "transpose_matmul_duality",
        "matmul_assoc_right",
        "sub_zero",
        "double_neg",
        "no_such_rule",
    ]
    .iter()
    .map(|name| name.to_string())
    .collect();
    assert_eq!(
        scheduled_rule_names(&names),
        vec![
            "double_neg",
            "sub_zero",
            "double_neg",
            "transpose_matmul_duality",
            "no_such_rule",
            "matmul_assoc_left",
            "matmul_assoc_right",
        ]
    );
    assert!(is_pressured(20, 40));
    assert!(!is_pressured(19, 40));
    assert!(!is_pressured(0, 10));
    assert!(!is_pressured(10, 0));
}

#[test]
fn scheduler_backoff_ban_window_and_quota() {
    use markat_egraph_rs::scheduler::{expansive_quota, SchedulerState, BASE_EXPANSIVE_QUOTA};
    assert_eq!(expansive_quota(0), BASE_EXPANSIVE_QUOTA);
    assert_eq!(expansive_quota(1), BASE_EXPANSIVE_QUOTA / 2);
    assert_eq!(expansive_quota(30), 1);
    let mut state = SchedulerState::new();
    assert_eq!(state.begin_iteration(), 1);
    state.record_exceed("matmul_assoc_right", &[7]);
    assert!(state.is_banned("matmul_assoc_right", 7));
    assert!(!state.is_banned("matmul_assoc_right", 8));
    assert_eq!(state.ban_exponent("matmul_assoc_right", 7), 1);
    assert_eq!(state.banned_until("matmul_assoc_right", 7), Some(3));
    assert_eq!(state.quota("matmul_assoc_right"), BASE_EXPANSIVE_QUOTA / 2);
    assert_eq!(state.begin_iteration(), 2);
    assert!(state.is_banned("matmul_assoc_right", 7));
    assert_eq!(state.begin_iteration(), 3);
    assert!(state.is_banned("matmul_assoc_right", 7));
    assert_eq!(state.begin_iteration(), 4);
    assert!(!state.is_banned("matmul_assoc_right", 7));
    state.record_exceed("matmul_assoc_right", &[]);
    assert_eq!(state.rule_exponent("matmul_assoc_right"), 1);
    // Duplicate deferred classes are one exceed for that pair, not two.
    state.record_exceed("matmul_assoc_right", &[8, 8, 8]);
    assert_eq!(state.ban_exponent("matmul_assoc_right", 8), 1);
    assert_eq!(state.rule_exponent("matmul_assoc_right"), 2);
}

#[test]
fn pressured_saturation_runs_shrinking_before_expansive() {
    // 8-matrix left-nested chain + a double negation: 20 e-nodes at the
    // start, so a 40-node cap pressures the budget (2 * 20 >= 40). The
    // caller lists the expansive assoc rule first; legacy flat order
    // exhausts the cap on it and double_neg never fires, while the
    // scheduled order merges the double negation in iteration 1.
    let mut eg = EGraph::new();
    let mut current = leaf(&mut eg, "X", &[8, 8], false);
    for index in 0..8 {
        let factor = leaf(&mut eg, &format!("M{index}"), &[8, 8], false);
        current = eg.add(
            ENode::new("matmul", vec![current, factor], Vec::new()),
            Some(meta(&[8, 8], false)),
        );
    }
    let neg_leaf = leaf(&mut eg, "dnx", &[8, 8], false);
    let inner = eg.add(
        ENode::new("neg", vec![neg_leaf], Vec::new()),
        Some(meta(&[8, 8], false)),
    );
    let top = eg.add(
        ENode::new("neg", vec![inner], Vec::new()),
        Some(meta(&[8, 8], false)),
    );
    assert_eq!(eg.num_nodes(), 20);
    let triggered = saturate(
        &mut eg,
        &[
            "matmul_assoc_right".to_string(),
            "matmul_assoc_left".to_string(),
            "double_neg".to_string(),
        ],
        8,
        40,
    );
    assert_eq!(triggered.first().map(String::as_str), Some("double_neg"));
    assert_eq!(eg.find(top), eg.find(neg_leaf));
    // Scheduled saturation runs to a fixpoint at 38 e-nodes, under the cap;
    // the legacy order pins at the 40 cap with the chain unexplored.
    assert_eq!(eg.num_nodes(), 38);
}

#[test]
fn flat_ac_mul_const_assoc_gathers_constants_and_guards() {
    let f32_meta = |s: &[i64], is_const: bool| ClassMeta {
        shape: shape(s),
        dtype: Some("torch.float32".to_string()),
        is_const,
        ..ClassMeta::default()
    };
    let f32_scalar = |eg: &mut EGraph, v: f64| {
        eg.add(
            ENode::new("scalar", Vec::new(), vec![Attr::float(v)]),
            Some(ClassMeta {
                shape: Some(Vec::new()),
                dtype: Some("torch.float32".to_string()),
                is_const: true,
                scalar_val: Some(v),
                ..ClassMeta::default()
            }),
        )
    };

    // Happy path: mul(mul(c1, x), mul(c2, mul(c3, y))) gathers all 3 constants in 1 iteration.
    let mut eg = EGraph::new();
    let x = leaf(&mut eg, "x", &[4], false);
    let y = leaf(&mut eg, "y", &[4], false);
    let c1 = f32_scalar(&mut eg, 2.0);
    let c2 = f32_scalar(&mut eg, 3.0);
    let c3 = f32_scalar(&mut eg, 4.0);
    let c1x = eg.add(
        ENode::new("mul", vec![c1, x], Vec::new()),
        Some(f32_meta(&[4], false)),
    );
    let c3y = eg.add(
        ENode::new("mul", vec![c3, y], Vec::new()),
        Some(f32_meta(&[4], false)),
    );
    let c2c3y = eg.add(
        ENode::new("mul", vec![c2, c3y], Vec::new()),
        Some(f32_meta(&[4], false)),
    );
    let root = eg.add(
        ENode::new("mul", vec![c1x, c2c3y], Vec::new()),
        Some(f32_meta(&[4], false)),
    );

    let triggered = saturate(&mut eg, &["mul_const_assoc".to_string()], 1, 200);
    assert_eq!(triggered, vec!["mul_const_assoc".to_string()]);
    let root_id = eg.find(root);
    let root_nodes = eg.class(root_id).expect("root").nodes.clone();
    let found_gathered = root_nodes.iter().any(|n| {
        n.op == "mul"
            && n.args.len() == 2
            && eg.meta(n.args[1]).scalar_val == Some(24.0)
            && eg.meta(n.args[1]).is_const
    });
    assert!(
        found_gathered,
        "expected gathered constant 24.0 in {root_nodes:?}"
    );

    // Tensor-constant path with const_bounds + finite interval path.
    let mut eg_tc = EGraph::new();
    let bounded_act = |eg: &mut EGraph, name: &str| {
        eg.add(
            ENode::new("leaf", Vec::new(), vec![Attr::Str(name.to_string())]),
            Some(ClassMeta {
                shape: shape(&[4]),
                dtype: Some("torch.float32".to_string()),
                interval: Some((0.5, 2.0)),
                ..ClassMeta::default()
            }),
        )
    };
    let bounded_mul = || {
        Some(ClassMeta {
            shape: shape(&[4]),
            dtype: Some("torch.float32".to_string()),
            interval: Some((0.5, 4.0)),
            ..ClassMeta::default()
        })
    };
    let tx = bounded_act(&mut eg_tc, "tx");
    let ty = bounded_act(&mut eg_tc, "ty");
    let mk_tc = |eg: &mut EGraph, name: &str, lo: f64, hi: f64| {
        eg.add(
            ENode::new("const", Vec::new(), vec![Attr::Str(name.to_string())]),
            Some(ClassMeta {
                shape: shape(&[4]),
                dtype: Some("torch.float32".to_string()),
                is_const: true,
                const_bounds: Some((hi, lo, false)),
                interval: Some((lo, hi)),
                ..ClassMeta::default()
            }),
        )
    };
    let tc1 = mk_tc(&mut eg_tc, "tc1", 1.0, 2.0);
    let tc2 = mk_tc(&mut eg_tc, "tc2", 1.0, 3.0);
    let tc3 = mk_tc(&mut eg_tc, "tc3", 1.0, 4.0);
    let t1x = eg_tc.add(ENode::new("mul", vec![tc1, tx], Vec::new()), bounded_mul());
    let t3y = eg_tc.add(ENode::new("mul", vec![tc3, ty], Vec::new()), bounded_mul());
    let t23y = eg_tc.add(ENode::new("mul", vec![tc2, t3y], Vec::new()), bounded_mul());
    let troot = eg_tc.add(
        ENode::new("mul", vec![t1x, t23y], Vec::new()),
        bounded_mul(),
    );
    let triggered_tc = saturate(&mut eg_tc, &["mul_const_assoc".to_string()], 1, 200);
    assert_eq!(triggered_tc, vec!["mul_const_assoc".to_string()]);
    let troot_id = eg_tc.find(troot);
    let tc_nodes = eg_tc.class(troot_id).expect("troot").nodes.clone();
    assert!(tc_nodes.iter().any(|n| {
        n.op == "mul"
            && n.args.len() == 2
            && eg_tc.meta(n.args[1]).const_bounds == Some((24.0, 1.0, false))
            && eg_tc.meta(n.args[1]).interval == Some((1.0, 24.0))
    }));

    // Refusal guards: each must decline without adding nodes.
    let assert_declines = |setup: &dyn Fn(&mut EGraph)| {
        let mut eg_r = EGraph::new();
        setup(&mut eg_r);
        let before = eg_r.num_nodes();
        let fired = saturate(&mut eg_r, &["mul_const_assoc".to_string()], 1, 200);
        assert!(fired.is_empty(), "expected decline, got {fired:?}");
        assert_eq!(eg_r.num_nodes(), before, "declined rule mutated e-graph");
    };

    // 1. Overflowing scalar product (1e20 * 1e20 * 2.0 in float32).
    assert_declines(&|g| {
        let a = leaf(g, "a", &[4], false);
        let b = leaf(g, "b", &[4], false);
        let c1 = f32_scalar(g, 1e20);
        let c2 = f32_scalar(g, 1e20);
        let c3 = f32_scalar(g, 2.0);
        let l = g.add(
            ENode::new("mul", vec![c1, a], Vec::new()),
            Some(f32_meta(&[4], false)),
        );
        let r0 = g.add(
            ENode::new("mul", vec![c3, b], Vec::new()),
            Some(f32_meta(&[4], false)),
        );
        let r = g.add(
            ENode::new("mul", vec![c2, r0], Vec::new()),
            Some(f32_meta(&[4], false)),
        );
        g.add(
            ENode::new("mul", vec![l, r], Vec::new()),
            Some(f32_meta(&[4], false)),
        );
    });

    // 2. Subnormal scalar product (1e-22 * 1e-22 * 2.0 in float32).
    assert_declines(&|g| {
        let a = leaf(g, "a", &[4], false);
        let b = leaf(g, "b", &[4], false);
        let c1 = f32_scalar(g, 1e-22);
        let c2 = f32_scalar(g, 1e-22);
        let c3 = f32_scalar(g, 2.0);
        let l = g.add(
            ENode::new("mul", vec![c1, a], Vec::new()),
            Some(f32_meta(&[4], false)),
        );
        let r0 = g.add(
            ENode::new("mul", vec![c3, b], Vec::new()),
            Some(f32_meta(&[4], false)),
        );
        let r = g.add(
            ENode::new("mul", vec![c2, r0], Vec::new()),
            Some(f32_meta(&[4], false)),
        );
        g.add(
            ENode::new("mul", vec![l, r], Vec::new()),
            Some(f32_meta(&[4], false)),
        );
    });

    // 3. Non-broadcastable tensor constants (3,) vs (4,).
    assert_declines(&|g| {
        let a = leaf(g, "a", &[1], false);
        let b = leaf(g, "b", &[1], false);
        let mk = |g: &mut EGraph, n: &str, d: i64| {
            g.add(
                ENode::new("const", Vec::new(), vec![Attr::Str(n.to_string())]),
                Some(ClassMeta {
                    shape: shape(&[d]),
                    dtype: Some("torch.float32".to_string()),
                    is_const: true,
                    const_bounds: Some((2.0, 1.0, false)),
                    ..ClassMeta::default()
                }),
            )
        };
        let c1 = mk(g, "c1", 3);
        let c2 = mk(g, "c2", 4);
        let c3 = mk(g, "c3", 1);
        let l = g.add(
            ENode::new("mul", vec![c1, a], Vec::new()),
            Some(f32_meta(&[3], false)),
        );
        let r0 = g.add(
            ENode::new("mul", vec![c3, b], Vec::new()),
            Some(f32_meta(&[1], false)),
        );
        let r = g.add(
            ENode::new("mul", vec![c2, r0], Vec::new()),
            Some(f32_meta(&[4], false)),
        );
        g.add(
            ENode::new("mul", vec![l, r], Vec::new()),
            Some(f32_meta(&[4], false)),
        );
    });

    // 4. Mixed dtype tag (float16 constant inside float32 mul).
    assert_declines(&|g| {
        let a = leaf(g, "a", &[4], false);
        let b = leaf(g, "b", &[4], false);
        let c1 = f32_scalar(g, 2.0);
        let c2 = f32_scalar(g, 3.0);
        let c3_f16 = g.add(
            ENode::new("scalar", Vec::new(), vec![Attr::float(4.0)]),
            Some(ClassMeta {
                shape: Some(Vec::new()),
                dtype: Some("torch.float16".to_string()),
                is_const: true,
                scalar_val: Some(4.0),
                ..ClassMeta::default()
            }),
        );
        let l = g.add(
            ENode::new("mul", vec![c1, a], Vec::new()),
            Some(f32_meta(&[4], false)),
        );
        let r0 = g.add(
            ENode::new("mul", vec![c3_f16, b], Vec::new()),
            Some(f32_meta(&[4], false)),
        );
        let r = g.add(
            ENode::new("mul", vec![c2, r0], Vec::new()),
            Some(f32_meta(&[4], false)),
        );
        g.add(
            ENode::new("mul", vec![l, r], Vec::new()),
            Some(f32_meta(&[4], false)),
        );
    });

    // 5. Unbounded interval on non-const term declines.
    assert_declines(&|g| {
        let a = g.add(
            ENode::new("leaf", Vec::new(), vec![Attr::Str("a".to_string())]),
            Some(ClassMeta {
                shape: shape(&[4]),
                dtype: Some("torch.float32".to_string()),
                interval: Some((f64::NEG_INFINITY, f64::INFINITY)),
                ..ClassMeta::default()
            }),
        );
        let b = leaf(g, "b", &[4], false);
        let c1 = f32_scalar(g, 2.0);
        let c2 = f32_scalar(g, 3.0);
        let c3 = f32_scalar(g, 4.0);
        let l = g.add(
            ENode::new("mul", vec![c1, a], Vec::new()),
            Some(f32_meta(&[4], false)),
        );
        let r0 = g.add(
            ENode::new("mul", vec![c3, b], Vec::new()),
            Some(f32_meta(&[4], false)),
        );
        let r = g.add(
            ENode::new("mul", vec![c2, r0], Vec::new()),
            Some(f32_meta(&[4], false)),
        );
        g.add(
            ENode::new("mul", vec![l, r], Vec::new()),
            Some(f32_meta(&[4], false)),
        );
    });

    // 6. Missing const_bounds on tensor constant declines.
    assert_declines(&|g| {
        let a = leaf(g, "a", &[4], false);
        let b = leaf(g, "b", &[4], false);
        let mk = |g: &mut EGraph, n: &str| {
            g.add(
                ENode::new("const", Vec::new(), vec![Attr::Str(n.to_string())]),
                Some(f32_meta(&[4], true)),
            )
        };
        let c1 = mk(g, "c1");
        let c2 = mk(g, "c2");
        let c3 = mk(g, "c3");
        let l = g.add(
            ENode::new("mul", vec![c1, a], Vec::new()),
            Some(f32_meta(&[4], false)),
        );
        let r0 = g.add(
            ENode::new("mul", vec![c3, b], Vec::new()),
            Some(f32_meta(&[4], false)),
        );
        let r = g.add(
            ENode::new("mul", vec![c2, r0], Vec::new()),
            Some(f32_meta(&[4], false)),
        );
        g.add(
            ENode::new("mul", vec![l, r], Vec::new()),
            Some(f32_meta(&[4], false)),
        );
    });

    // 7. Boundary: only 2 non-adjacent constants declines flat AC path.
    assert_declines(&|g| {
        let a = leaf(g, "a", &[4], false);
        let b = leaf(g, "b", &[4], false);
        let c1 = f32_scalar(g, 2.0);
        let c2 = f32_scalar(g, 3.0);
        let l = g.add(
            ENode::new("mul", vec![c1, a], Vec::new()),
            Some(f32_meta(&[4], false)),
        );
        let r = g.add(
            ENode::new("mul", vec![c2, b], Vec::new()),
            Some(f32_meta(&[4], false)),
        );
        g.add(
            ENode::new("mul", vec![l, r], Vec::new()),
            Some(f32_meta(&[4], false)),
        );
    });
}

#[test]
fn semi_naive_delta_depth2_and_thread_determinism() {
    use markat_egraph_rs::ematching::{ematch, ematch_delta, ematch_delta_with_threads, Pattern};

    // Empty graph fallback.
    let mut empty = EGraph::new();
    let pat = Pattern::op(
        "add",
        vec![
            Pattern::op(
                "mul",
                vec![
                    Pattern::op("neg", vec![Pattern::var("x")]),
                    Pattern::var("y"),
                ],
            ),
            Pattern::var("z"),
        ],
    );
    assert_eq!(ematch_delta(&mut empty, &pat, 0), (Vec::new(), 0));
    assert_eq!(ematch_delta(&mut empty, &pat, 1), (Vec::new(), 0));

    // Build background subgraphs at epoch 1.
    let mut eg = EGraph::new();
    for i in 0..8 {
        let x = leaf(&mut eg, &format!("x{i}"), &[4], false);
        let y = leaf(&mut eg, &format!("y{i}"), &[4], false);
        let z = leaf(&mut eg, &format!("z{i}"), &[4], false);
        let nx = eg.add(
            ENode::new("neg", vec![x], Vec::new()),
            Some(meta(&[4], false)),
        );
        let m = eg.add(
            ENode::new("mul", vec![nx, y], Vec::new()),
            Some(meta(&[4], false)),
        );
        eg.add(
            ENode::new("add", vec![m, z], Vec::new()),
            Some(meta(&[4], false)),
        );
    }
    let full_e1 = ematch(&mut eg, &pat);
    assert_eq!(full_e1.len(), 8);
    let e1 = eg.advance_epoch();
    let (none_after, none_inspected) = ematch_delta(&mut eg, &pat, e1);
    assert!(none_after.is_empty());
    assert_eq!(none_inspected, 0);

    // Update ONLY the deepest `neg` class (depth 2) of item 3 by merging in a new leaf-neg.
    let target_x = leaf(&mut eg, "x3", &[4], false);
    let target_nx = eg.add(
        ENode::new("neg", vec![target_x], Vec::new()),
        Some(meta(&[4], false)),
    );
    let fresh = leaf(&mut eg, "fresh", &[4], false);
    let fresh_nx = eg.add(
        ENode::new("neg", vec![fresh], Vec::new()),
        Some(meta(&[4], false)),
    );
    eg.merge(target_nx, fresh_nx);
    eg.rebuild();

    let (delta_matches, delta_inspected) = ematch_delta(&mut eg, &pat, e1);
    assert!(!delta_matches.is_empty());
    assert!(
        delta_inspected < 8 * 3,
        "expected delta scan, got {delta_inspected}"
    );
    let target_root = full_e1[3].0;
    assert!(delta_matches
        .iter()
        .all(|(cid, _)| eg.find(*cid) == eg.find(target_root)));

    // Exact determinism across thread counts and Pattern::Var fallback with since_epoch > 0.
    let (m1, i1) = ematch_delta_with_threads(&mut eg, &pat, 0, 1);
    let (m4, i4) = ematch_delta_with_threads(&mut eg, &pat, 0, 4);
    assert_eq!(m1, m4);
    assert_eq!(i1, i4);
    let (d1, di1) = ematch_delta_with_threads(&mut eg, &pat, e1, 1);
    let (d4, di4) = ematch_delta_with_threads(&mut eg, &pat, e1, 4);
    assert_eq!(d1, d4);
    assert_eq!(di1, di4);

    let var_pat = Pattern::var("any");
    let (v0, _) = ematch_delta(&mut eg, &var_pat, 0);
    let (v_pos, _) = ematch_delta(&mut eg, &var_pat, e1);
    assert_eq!(v0, v_pos);
}

#[test]
fn flat_ac_nested_cat_negative_axis_matmul_fuses_in_one_iteration() {
    let mut eg = EGraph::new();
    let x0 = leaf(&mut eg, "x0", &[2, 3], false);
    let x1 = leaf(&mut eg, "x1", &[2, 5], false);
    let x2 = leaf(&mut eg, "x2", &[2, 4], false);
    let w0 = leaf(&mut eg, "w0", &[3, 6], true);
    let w1 = leaf(&mut eg, "w1", &[5, 6], true);
    let w2 = leaf(&mut eg, "w2", &[4, 6], true);
    let cat_x01 = eg.add(
        ENode::new("cat", vec![x0, x1], vec![Attr::Int(-1)]),
        Some(meta(&[2, 8], false)),
    );
    let cat_x = eg.add(
        ENode::new("cat", vec![cat_x01, x2], vec![Attr::Int(-1)]),
        Some(meta(&[2, 12], false)),
    );
    let cat_w12 = eg.add(
        ENode::new("cat", vec![w1, w2], vec![Attr::Int(0)]),
        Some(meta(&[9, 6], true)),
    );
    let cat_w = eg.add(
        ENode::new("cat", vec![w0, cat_w12], vec![Attr::Int(0)]),
        Some(meta(&[12, 6], true)),
    );
    let mm = eg.add(
        ENode::new("matmul", vec![cat_x, cat_w], Vec::new()),
        Some(meta(&[2, 6], false)),
    );
    let triggered = saturate(&mut eg, &["concat_matmul_fuse".to_string()], 1, 500);
    assert_eq!(triggered, vec!["concat_matmul_fuse".to_string()]);
    assert!(node_ops(&mut eg, mm).contains(&"add".to_string()));
}
