//! Unit tests mirroring the pure-Python e-graph engine tests.

use markat_egraph_rs::egraph::{Attr, ClassMeta, Dim, EGraph, ENode};
use markat_egraph_rs::ematching::{ematch, Pattern};
use markat_egraph_rs::rules::{apply_rule, pattern_for, RULE_NAMES};
use markat_egraph_rs::saturation::saturate;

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
        conflict: None,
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
