//! Behavioral coverage tests for `markat_egraph_rs::egraph`.

use markat_egraph_rs::egraph::{dim_to_attr, Attr, ClassMeta, Dim, EGraph, ENode, NodeSet};

fn tensor_meta(shape: Vec<Dim>, dtype: &str, is_const: bool) -> ClassMeta {
    ClassMeta {
        conflict: None,
        shape: Some(shape),
        dtype: Some(dtype.to_string()),
        is_const,
        scalar_val: None,
        const_bounds: None,
    }
}

fn scalar_meta(value: f64, dtype: &str) -> ClassMeta {
    ClassMeta {
        conflict: None,
        shape: Some(Vec::new()),
        dtype: Some(dtype.to_string()),
        is_const: true,
        scalar_val: Some(value),
        const_bounds: None,
    }
}

#[test]
fn attr_and_dim_accessors_and_conversions() {
    assert_eq!(Attr::float(2.5).as_float(), Some(2.5));
    assert_eq!(Attr::Int(2).as_float(), None);
    assert_eq!(Attr::Str("x".to_string()).as_float(), None);
    assert!(Attr::float(f64::NAN)
        .as_float()
        .expect("nan float attr")
        .is_nan());

    assert_eq!(dim_to_attr(&Dim::Int(4)), Attr::Int(4));
    assert_eq!(
        dim_to_attr(&Dim::Other("B".to_string())),
        Attr::Str("B".to_string())
    );
}

#[test]
fn nodeset_len_is_empty_and_dedup() {
    let mut set = NodeSet::new();
    assert!(set.is_empty());
    assert_eq!(set.len(), 0);

    let n1 = ENode::new("leaf", Vec::new(), vec![Attr::Str("a".to_string())]);
    let n2 = ENode::new("leaf", Vec::new(), vec![Attr::Str("b".to_string())]);

    let single = NodeSet::singleton(n1.clone());
    assert!(!single.is_empty());
    assert_eq!(single.len(), 1);

    assert!(set.insert(n1.clone()));
    assert!(!set.insert(n1));
    assert_eq!(set.len(), 1);
    assert!(!set.is_empty());

    assert!(set.insert(n2));
    assert_eq!(set.len(), 2);
}

#[test]
fn class_meta_merge_shape_conflicts_and_const_bounds() {
    let mut sym_1d = tensor_meta(vec![Dim::Other("N".to_string())], "torch.float32", false);
    let int_1d = tensor_meta(vec![Dim::Int(4)], "torch.float32", false);
    sym_1d.merge_from(&int_1d);
    assert_eq!(
        sym_1d.conflict.as_deref(),
        Some("shape conflict: ('N',) vs (4,)")
    );

    // Inherit a non-dtype conflict when self has no conflict.
    let mut clean = tensor_meta(vec![Dim::Int(4)], "torch.float32", false);
    clean.merge_from(&sym_1d);
    assert_eq!(
        clean.conflict.as_deref(),
        Some("shape conflict: ('N',) vs (4,)")
    );

    // Agreeing concrete shapes stay clean.
    let mut a = tensor_meta(vec![Dim::Int(2), Dim::Int(3)], "torch.float32", false);
    let b = tensor_meta(vec![Dim::Int(2), Dim::Int(3)], "torch.float32", false);
    a.merge_from(&b);
    assert_eq!(a.conflict, None);

    // Const bounds adoption from None and conservative union when both present.
    let mut m1 = ClassMeta::default();
    let m2 = ClassMeta {
        const_bounds: Some((3.0, 0.5, true)),
        ..Default::default()
    };
    m1.merge_from(&m2);
    assert_eq!(m1.const_bounds, Some((3.0, 0.5, true)));

    let m3 = ClassMeta {
        const_bounds: Some((5.0, 1.0, false)),
        ..Default::default()
    };
    m1.merge_from(&m3);
    assert_eq!(m1.const_bounds, Some((5.0, 0.5, true)));
}

#[test]
fn egraph_default_epoch_ids_and_eager_toggle() {
    let mut eg = EGraph::default();
    assert_eq!(eg.current_epoch(), 1);
    assert_eq!(eg.num_ids(), 0);
    assert_eq!(eg.num_nodes(), 0);
    assert_eq!(eg.num_classes(), 0);

    assert_eq!(eg.advance_epoch(), 1);
    assert_eq!(eg.current_epoch(), 2);

    let x_meta = tensor_meta(vec![Dim::Int(2), Dim::Int(3)], "torch.float32", false);
    let x = eg.add(
        ENode::new("leaf", Vec::new(), vec![Attr::Str("x".to_string())]),
        Some(x_meta.clone()),
    );
    let y = eg.add(
        ENode::new("leaf", Vec::new(), vec![Attr::Str("y".to_string())]),
        Some(x_meta.clone()),
    );
    assert_eq!(eg.num_ids(), 2);
    assert_eq!(eg.num_classes(), 2);

    eg.merge(x, y);
    assert_eq!(eg.num_ids(), 2);
    assert_eq!(eg.num_classes(), 1);

    // add_eager enables eager simplify for one call and restores prior state (false).
    let neg_x = eg.add_eager(ENode::new("neg", vec![x], Vec::new()), Some(x_meta.clone()));
    let folded = eg.add_eager(
        ENode::new("neg", vec![neg_x], Vec::new()),
        Some(x_meta.clone()),
    );
    assert_eq!(folded, eg.find(x));

    // Prior state was false, so subsequent add does not fold neg(neg(x)).
    let not_folded = eg.add(
        ENode::new("neg", vec![neg_x], Vec::new()),
        Some(x_meta.clone()),
    );
    assert_ne!(not_folded, eg.find(x));

    // set_eager_simplify(true) persists across add calls.
    eg.set_eager_simplify(true);
    let folded_again = eg.add(ENode::new("neg", vec![neg_x], Vec::new()), Some(x_meta));
    assert_eq!(folded_again, eg.find(x));
}

#[test]
fn eager_fold_guards_and_declines() {
    let mut eg = EGraph::new().with_eager_simplify(true);
    let x_meta = tensor_meta(
        vec![Dim::Other("B".to_string()), Dim::Int(4)],
        "torch.float32",
        false,
    );
    let x = eg.add(
        ENode::new("leaf", Vec::new(), vec![Attr::Str("x".to_string())]),
        Some(x_meta.clone()),
    );

    // add(x, -0.0) with meta=None declines because eager_identity_ok(None, _) is false.
    let neg_zero = eg.add(
        ENode::new("scalar", Vec::new(), vec![Attr::float(-0.0)]),
        Some(scalar_meta(-0.0, "torch.float32")),
    );
    let add_no_meta = eg.add(ENode::new("add", vec![x, neg_zero], Vec::new()), None);
    assert_ne!(add_no_meta, x);

    // neg(neg(x)) with mismatched meta declines to fold back to x.
    let neg_x = eg.add(ENode::new("neg", vec![x], Vec::new()), Some(x_meta.clone()));
    let mismatched_meta = tensor_meta(vec![Dim::Int(4), Dim::Int(4)], "torch.float32", false);
    let neg_neg_mismatch = eg.add(
        ENode::new("neg", vec![neg_x], Vec::new()),
        Some(mismatched_meta),
    );
    assert_ne!(neg_neg_mismatch, x);

    // neg of non-scalar or non-finite scalar_val declines scalar folding.
    let non_scalar_const = eg.add(
        ENode::new("leaf", Vec::new(), vec![Attr::Str("c1d".to_string())]),
        Some(ClassMeta {
            conflict: None,
            shape: Some(vec![Dim::Int(2)]),
            dtype: Some("torch.float32".to_string()),
            is_const: true,
            scalar_val: Some(2.0),
            const_bounds: None,
        }),
    );
    let neg_1d = eg.add(ENode::new("neg", vec![non_scalar_const], Vec::new()), None);
    assert_eq!(eg.meta(neg_1d).scalar_val, None);

    let inf_scalar = eg.add(
        ENode::new("scalar", Vec::new(), vec![Attr::float(f64::INFINITY)]),
        Some(scalar_meta(f64::INFINITY, "torch.float32")),
    );
    let neg_inf = eg.add(ENode::new("neg", vec![inf_scalar], Vec::new()), None);
    assert_ne!(
        eg.class(neg_inf)
            .expect("neg_inf")
            .nodes
            .iter()
            .next()
            .unwrap()
            .op,
        "scalar"
    );

    // reshape eager fold: symbolic dim tuple matches, non-tuple or non-int/str attr declines.
    let reshape_sym = eg.add(
        ENode::new(
            "reshape",
            vec![x],
            vec![Attr::Tuple(vec![Attr::Str("B".to_string()), Attr::Int(4)])],
        ),
        Some(x_meta.clone()),
    );
    assert_eq!(reshape_sym, x);

    let reshape_non_tuple = eg.add(
        ENode::new("reshape", vec![x], vec![Attr::Int(4)]),
        Some(x_meta.clone()),
    );
    assert_ne!(reshape_non_tuple, x);

    let reshape_bad_elem = eg.add(
        ENode::new(
            "reshape",
            vec![x],
            vec![Attr::Tuple(vec![Attr::float(1.0)])],
        ),
        Some(x_meta.clone()),
    );
    assert_ne!(reshape_bad_elem, x);

    // Scalar binary op declines: div by zero and non-finite (inf + -inf).
    let one = eg.add(
        ENode::new("scalar", Vec::new(), vec![Attr::float(1.0)]),
        Some(scalar_meta(1.0, "torch.float32")),
    );
    let pos_zero = eg.add(
        ENode::new("scalar", Vec::new(), vec![Attr::float(0.0)]),
        Some(scalar_meta(0.0, "torch.float32")),
    );
    let div_zero = eg.add(ENode::new("div", vec![one, pos_zero], Vec::new()), None);
    assert_eq!(eg.meta(div_zero).scalar_val, None);

    let neg_inf_s = eg.add(
        ENode::new("scalar", Vec::new(), vec![Attr::float(f64::NEG_INFINITY)]),
        Some(scalar_meta(f64::NEG_INFINITY, "torch.float32")),
    );
    let nan_add = eg.add(
        ENode::new("add", vec![inf_scalar, neg_inf_s], Vec::new()),
        None,
    );
    assert_eq!(eg.meta(nan_add).scalar_val, None);

    // sub(x, +0.0) and div(x, 1.0): decline with meta=None, fold with matching meta.
    let sub_no_meta = eg.add(ENode::new("sub", vec![x, pos_zero], Vec::new()), None);
    assert_ne!(sub_no_meta, x);
    let sub_ok = eg.add(
        ENode::new("sub", vec![x, pos_zero], Vec::new()),
        Some(x_meta.clone()),
    );
    assert_eq!(sub_ok, x);

    let div_no_meta = eg.add(ENode::new("div", vec![x, one], Vec::new()), None);
    assert_ne!(div_no_meta, x);
    let div_ok = eg.add(ENode::new("div", vec![x, one], Vec::new()), Some(x_meta));
    assert_eq!(div_ok, x);
}

#[test]
fn element_preserving_ops_inherit_const_bounds() {
    let mut eg = EGraph::new();

    // Zero scalar child -> (0.0, inf, true).
    let zero = eg.add(
        ENode::new("scalar", Vec::new(), vec![Attr::float(0.0)]),
        Some(scalar_meta(0.0, "torch.float32")),
    );
    let reshaped_zero = eg.add(
        ENode::new("reshape", vec![zero], vec![Attr::Tuple(vec![Attr::Int(1)])]),
        Some(tensor_meta(vec![Dim::Int(1)], "torch.float32", true)),
    );
    assert_eq!(
        eg.meta(reshaped_zero).const_bounds,
        Some((0.0, f64::INFINITY, true))
    );

    // Nonzero scalar child -> (|v|, |v|, false).
    let neg_val = eg.add(
        ENode::new("scalar", Vec::new(), vec![Attr::float(-3.5)]),
        Some(scalar_meta(-3.5, "torch.float32")),
    );
    let neg_node = eg.add(
        ENode::new("neg", vec![neg_val], Vec::new()),
        Some(tensor_meta(Vec::new(), "torch.float32", true)),
    );
    assert_eq!(eg.meta(neg_node).const_bounds, Some((3.5, 3.5, false)));

    // Tensor const child with explicit const_bounds and no scalar_val.
    let mut tensor_const_meta = tensor_meta(vec![Dim::Int(2), Dim::Int(2)], "torch.float32", true);
    tensor_const_meta.const_bounds = Some((4.0, 0.25, true));
    let tensor_const = eg.add(
        ENode::new("leaf", Vec::new(), vec![Attr::Str("w".to_string())]),
        Some(tensor_const_meta),
    );
    let transposed = eg.add(
        ENode::new(
            "transpose",
            vec![tensor_const],
            vec![Attr::Int(0), Attr::Int(1)],
        ),
        Some(tensor_meta(
            vec![Dim::Int(2), Dim::Int(2)],
            "torch.float32",
            true,
        )),
    );
    assert_eq!(eg.meta(transposed).const_bounds, Some((4.0, 0.25, true)));
}

#[test]
fn rebuild_const_propagation_updates_grandparent_epoch() {
    let mut eg = EGraph::new();
    let m_var = tensor_meta(vec![Dim::Int(2)], "torch.float32", false);
    let m_const = tensor_meta(vec![Dim::Int(2)], "torch.float32", true);

    let a = eg.add(
        ENode::new("leaf", Vec::new(), vec![Attr::Str("a".to_string())]),
        Some(m_var.clone()),
    );
    let b = eg.add(
        ENode::new("leaf", Vec::new(), vec![Attr::Str("b".to_string())]),
        Some(m_const.clone()),
    );
    let y = eg.add(
        ENode::new("leaf", Vec::new(), vec![Attr::Str("y".to_string())]),
        Some(m_var.clone()),
    );
    let c = eg.add(
        ENode::new("leaf", Vec::new(), vec![Attr::Str("c".to_string())]),
        Some(m_const),
    );

    let p = eg.add(
        ENode::new("add", vec![a, b], Vec::new()),
        Some(m_var.clone()),
    );
    let gp = eg.add(ENode::new("mul", vec![p, y], Vec::new()), Some(m_var));
    assert!(!eg.meta(p).is_const);
    assert_eq!(eg.class(gp).expect("gp").max_epoch, 1);

    eg.advance_epoch();
    eg.advance_epoch();
    assert_eq!(eg.current_epoch(), 3);

    // Merging `a` with constant `c` makes `p` constant during rebuild,
    // which must bump grandparent `gp`'s max_epoch to 3.
    eg.merge(a, c);
    eg.rebuild();

    assert!(eg.meta(p).is_const);
    assert_eq!(eg.class(gp).expect("gp").max_epoch, 3);
    assert_eq!(eg.delta_classes_for_op("mul", 2), vec![gp]);
}
