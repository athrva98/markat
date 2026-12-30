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
        interval: None,
        contiguity: None,
        fanout: 0,
        error_bound: None,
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
        interval: None,
        contiguity: None,
        fanout: 0,
        error_bound: None,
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
        interval: None,
        ..Default::default()
    };
    m1.merge_from(&m2);
    assert_eq!(m1.const_bounds, Some((3.0, 0.5, true)));

    let m3 = ClassMeta {
        const_bounds: Some((5.0, 1.0, false)),
        interval: None,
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
            interval: None,
            contiguity: None,
            fanout: 0,
            error_bound: None,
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

#[test]
fn interval_lattice_join_neg_derived_and_reassoc_guards() {
    use markat_egraph_rs::egraph::{derived_interval, interval_join, interval_neg};
    use markat_egraph_rs::rules::interval_reassoc_check;
    use markat_egraph_rs::saturation::saturate;

    // Semilattice join: None is bottom, finite/inf widen, NaN/inverted poison.
    assert_eq!(interval_join(None, Some((1.0, 2.0))), Some((1.0, 2.0)));
    assert_eq!(interval_join(Some((1.0, 2.0)), None), Some((1.0, 2.0)));
    assert_eq!(
        interval_join(Some((-1.0, 2.0)), Some((0.5, 4.0))),
        Some((-1.0, 4.0))
    );
    assert_eq!(
        interval_join(Some((f64::NEG_INFINITY, 1.0)), Some((0.0, 5.0))),
        Some((f64::NEG_INFINITY, 5.0))
    );
    let nan_lr = interval_join(Some((f64::NAN, 1.0)), Some((0.0, 2.0))).unwrap();
    assert!(nan_lr.0.is_nan() && nan_lr.1.is_nan());
    let nan_rl = interval_join(Some((0.0, 2.0)), Some((1.0, f64::NAN))).unwrap();
    assert!(nan_rl.0.is_nan() && nan_rl.1.is_nan());
    let inv = interval_join(Some((5.0, 1.0)), Some((0.0, 2.0))).unwrap();
    assert!(inv.0.is_nan() && inv.1.is_nan());

    // interval_neg & derived_interval.
    assert_eq!(interval_neg(None), None);
    assert_eq!(interval_neg(Some((-2.0, 5.0))), Some((-5.0, 2.0)));
    assert!(interval_neg(Some((f64::NAN, 1.0))).unwrap().0.is_nan());
    assert_eq!(
        derived_interval(&ClassMeta {
            interval: Some((-1.0, 3.0)),
            ..ClassMeta::default()
        }),
        Some((-1.0, 3.0))
    );
    assert!(derived_interval(&ClassMeta {
        scalar_val: Some(f64::NAN),
        ..ClassMeta::default()
    })
    .unwrap()
    .0
    .is_nan());
    assert!(derived_interval(&ClassMeta {
        const_bounds: Some((f64::NAN, 1.0, false)),
        ..ClassMeta::default()
    })
    .unwrap()
    .0
    .is_nan());

    // interval_reassoc_check: bounded-safe vs unbounded/NaN/overflow/subnormal/cancellation.
    let iv_meta = |iv: Option<(f64, f64)>| ClassMeta {
        interval: iv,
        ..ClassMeta::default()
    };
    assert!(interval_reassoc_check(
        "add",
        [
            &iv_meta(Some((-1.0, 1.0))),
            &iv_meta(Some((0.5, 2.0))),
            &iv_meta(Some((-0.5, 1.5)))
        ],
        "float32",
        1,
        1
    )
    .is_ok());
    assert!(interval_reassoc_check(
        "mul",
        [
            &iv_meta(Some((1.0, 4.0))),
            &iv_meta(Some((0.5, 2.0))),
            &iv_meta(Some((2.0, 3.0)))
        ],
        "float16",
        1,
        1
    )
    .is_ok());
    assert!(interval_reassoc_check(
        "matmul",
        [
            &iv_meta(Some((0.0, 2.0))),
            &iv_meta(Some((0.5, 1.5))),
            &iv_meta(Some((1.0, 2.0)))
        ],
        "bfloat16",
        4,
        4
    )
    .is_ok());
    assert!(interval_reassoc_check(
        "add",
        [
            &iv_meta(None),
            &iv_meta(Some((1.0, 2.0))),
            &iv_meta(Some((1.0, 2.0)))
        ],
        "float32",
        1,
        1
    )
    .is_err());
    assert!(interval_reassoc_check(
        "add",
        [
            &iv_meta(Some((f64::NAN, 1.0))),
            &iv_meta(Some((1.0, 2.0))),
            &iv_meta(Some((1.0, 2.0)))
        ],
        "float32",
        1,
        1
    )
    .is_err());
    assert!(interval_reassoc_check(
        "mul",
        [
            &iv_meta(Some((f64::NEG_INFINITY, 1.0))),
            &iv_meta(Some((1.0, 2.0))),
            &iv_meta(Some((1.0, 2.0)))
        ],
        "float32",
        1,
        1
    )
    .is_err());
    assert!(interval_reassoc_check(
        "add",
        [
            &iv_meta(Some((70000.0, 70000.0))),
            &iv_meta(Some((1.0, 1.0))),
            &iv_meta(Some((1.0, 1.0)))
        ],
        "float16",
        1,
        1
    )
    .is_err());
    assert!(interval_reassoc_check(
        "add",
        [
            &iv_meta(Some((40000.0, 50000.0))),
            &iv_meta(Some((20000.0, 30000.0))),
            &iv_meta(Some((1.0, 1.0)))
        ],
        "float16",
        1,
        1
    )
    .is_err());
    assert!(interval_reassoc_check(
        "mul",
        [
            &iv_meta(Some((200.0, 300.0))),
            &iv_meta(Some((200.0, 300.0))),
            &iv_meta(Some((1.0, 1.0)))
        ],
        "float16",
        1,
        1
    )
    .is_err());
    assert!(interval_reassoc_check(
        "mul",
        [
            &iv_meta(Some((1e-3, 1e-3))),
            &iv_meta(Some((1e-2, 1e-2))),
            &iv_meta(Some((1.0, 1.0)))
        ],
        "float16",
        1,
        1
    )
    .is_err());
    assert!(interval_reassoc_check(
        "add",
        [
            &iv_meta(Some((1e8, 1e8))),
            &iv_meta(Some((-1e8, -1e8))),
            &iv_meta(Some((1.0, 1.0)))
        ],
        "float32",
        1,
        1
    )
    .is_err());
    assert!(interval_reassoc_check(
        "matmul",
        [
            &iv_meta(Some((100.0, 100.0))),
            &iv_meta(Some((100.0, 100.0))),
            &iv_meta(Some((1.0, 1.0)))
        ],
        "float16",
        16,
        16
    )
    .is_err());
    assert!(interval_reassoc_check(
        "matmul",
        [
            &iv_meta(Some((-2.0, 2.0))),
            &iv_meta(Some((-2.0, 2.0))),
            &iv_meta(Some((-2.0, 2.0)))
        ],
        "float16",
        64,
        64
    )
    .is_err());
    assert!(interval_reassoc_check(
        "div",
        [
            &iv_meta(Some((1.0, 2.0))),
            &iv_meta(Some((1.0, 2.0))),
            &iv_meta(Some((1.0, 2.0)))
        ],
        "float32",
        1,
        1
    )
    .is_err());

    // End-to-end saturate: element-preserving neg propagates interval and bounded-safe add_const_assoc fires.
    let mut eg = EGraph::new();
    let x = eg.add(
        ENode::new("leaf", Vec::new(), vec![Attr::Str("x".to_string())]),
        Some(ClassMeta {
            shape: Some(vec![Dim::Int(4)]),
            dtype: Some("torch.float32".to_string()),
            interval: Some((-1.0, 1.0)),
            ..ClassMeta::default()
        }),
    );
    let neg_x = eg.add(
        ENode::new("neg", vec![x], Vec::new()),
        Some(tensor_meta(vec![Dim::Int(4)], "torch.float32", false)),
    );
    assert_eq!(eg.meta(neg_x).interval, Some((-1.0, 1.0)));
    let c1 = eg.add(
        ENode::new("scalar", Vec::new(), vec![Attr::float(2.0)]),
        Some(ClassMeta {
            interval: Some((2.0, 2.0)),
            ..scalar_meta(2.0, "torch.float32")
        }),
    );
    let c2 = eg.add(
        ENode::new("scalar", Vec::new(), vec![Attr::float(-1.0)]),
        Some(scalar_meta(-1.0, "torch.float32")),
    );
    let inner = eg.add(
        ENode::new("add", vec![neg_x, c1], Vec::new()),
        Some(tensor_meta(vec![Dim::Int(4)], "torch.float32", false)),
    );
    eg.add(
        ENode::new("add", vec![inner, c2], Vec::new()),
        Some(tensor_meta(vec![Dim::Int(4)], "torch.float32", false)),
    );
    let fired = saturate(&mut eg, &["add_const_assoc".to_string()], 2, 100);
    assert!(fired.contains(&"add_const_assoc".to_string()));

    // Bounded-safe mul_const_assoc fires and propagates comb_interval.
    let mut eg_mul = EGraph::new();
    let xm = eg_mul.add(
        ENode::new("leaf", Vec::new(), vec![Attr::Str("xm".to_string())]),
        Some(ClassMeta {
            shape: Some(vec![Dim::Int(4)]),
            dtype: Some("torch.float32".to_string()),
            interval: Some((1.0, 2.0)),
            ..ClassMeta::default()
        }),
    );
    let cm1 = eg_mul.add(
        ENode::new("scalar", Vec::new(), vec![Attr::float(2.0)]),
        Some(ClassMeta {
            interval: Some((2.0, 2.0)),
            ..scalar_meta(2.0, "torch.float32")
        }),
    );
    let cm2 = eg_mul.add(
        ENode::new("scalar", Vec::new(), vec![Attr::float(3.0)]),
        Some(scalar_meta(3.0, "torch.float32")),
    );
    let mul_in_ok = eg_mul.add(
        ENode::new("mul", vec![xm, cm1], Vec::new()),
        Some(tensor_meta(vec![Dim::Int(4)], "torch.float32", false)),
    );
    eg_mul.add(
        ENode::new("mul", vec![mul_in_ok, cm2], Vec::new()),
        Some(tensor_meta(vec![Dim::Int(4)], "torch.float32", false)),
    );
    assert!(
        saturate(&mut eg_mul, &["mul_const_assoc".to_string()], 2, 100)
            .contains(&"mul_const_assoc".to_string())
    );

    // Additional dtype roundoff arms, negative/zero-cancellation, and rule-level declines.
    for tag in ["float64", "float8_e4m3fn", "float8_e5m2", ""] {
        assert!(interval_reassoc_check(
            "add",
            [
                &iv_meta(Some((-2.0, -1.0))),
                &iv_meta(Some((-3.0, -0.5))),
                &iv_meta(Some((-1.0, -0.5))),
            ],
            tag,
            1,
            1
        )
        .is_ok());
    }
    assert!(interval_reassoc_check(
        "add",
        [
            &iv_meta(Some((1e4, 1e4))),
            &iv_meta(Some((-1e4, -1e4))),
            &iv_meta(Some((0.0, 0.0))),
        ],
        "float16",
        1,
        1
    )
    .is_err());
    assert!(interval_reassoc_check(
        "mul",
        [
            &iv_meta(Some((0.0, 0.0))),
            &iv_meta(Some((1.0, f64::INFINITY))),
            &iv_meta(Some((1.0, 1.0))),
        ],
        "float32",
        1,
        1
    )
    .is_err());
    assert!(interval_reassoc_check(
        "matmul",
        [
            &iv_meta(Some((1.0, 2.0))),
            &iv_meta(Some((1.0, 2.0))),
            &iv_meta(Some((1.0, 2.0))),
        ],
        "float32",
        0,
        0
    )
    .is_ok());

    // Rule-level declines for mul_const_assoc, add_const_assoc, matmul_assoc_*, matmul_transpose_assoc_*.
    let mut eg_dec = EGraph::new();
    let xu = eg_dec.add(
        ENode::new("leaf", Vec::new(), vec![Attr::Str("xu".to_string())]),
        Some(ClassMeta {
            shape: Some(vec![Dim::Int(2), Dim::Int(4)]),
            dtype: Some("torch.float32".to_string()),
            interval: Some((f64::NEG_INFINITY, f64::INFINITY)),
            ..ClassMeta::default()
        }),
    );
    let c_a = eg_dec.add(
        ENode::new("scalar", Vec::new(), vec![Attr::float(2.0)]),
        Some(scalar_meta(2.0, "torch.float32")),
    );
    let c_b = eg_dec.add(
        ENode::new("scalar", Vec::new(), vec![Attr::float(3.0)]),
        Some(scalar_meta(3.0, "torch.float32")),
    );
    let add_in = eg_dec.add(
        ENode::new("add", vec![xu, c_a], Vec::new()),
        Some(tensor_meta(
            vec![Dim::Int(2), Dim::Int(4)],
            "torch.float32",
            false,
        )),
    );
    eg_dec.add(
        ENode::new("add", vec![add_in, c_b], Vec::new()),
        Some(tensor_meta(
            vec![Dim::Int(2), Dim::Int(4)],
            "torch.float32",
            false,
        )),
    );
    let mul_in = eg_dec.add(
        ENode::new("mul", vec![xu, c_a], Vec::new()),
        Some(tensor_meta(
            vec![Dim::Int(2), Dim::Int(4)],
            "torch.float32",
            false,
        )),
    );
    eg_dec.add(
        ENode::new("mul", vec![mul_in, c_b], Vec::new()),
        Some(tensor_meta(
            vec![Dim::Int(2), Dim::Int(4)],
            "torch.float32",
            false,
        )),
    );
    let w1 = eg_dec.add(
        ENode::new("leaf", Vec::new(), vec![Attr::Str("w1".to_string())]),
        Some(tensor_meta(
            vec![Dim::Int(4), Dim::Int(4)],
            "torch.float32",
            true,
        )),
    );
    let w2 = eg_dec.add(
        ENode::new("leaf", Vec::new(), vec![Attr::Str("w2".to_string())]),
        Some(tensor_meta(
            vec![Dim::Int(4), Dim::Int(2)],
            "torch.float32",
            true,
        )),
    );
    let mm_l = eg_dec.add(
        ENode::new("matmul", vec![xu, w1], Vec::new()),
        Some(tensor_meta(
            vec![Dim::Int(2), Dim::Int(4)],
            "torch.float32",
            false,
        )),
    );
    eg_dec.add(
        ENode::new("matmul", vec![mm_l, w2], Vec::new()),
        Some(tensor_meta(
            vec![Dim::Int(2), Dim::Int(2)],
            "torch.float32",
            false,
        )),
    );
    let mm_r = eg_dec.add(
        ENode::new("matmul", vec![w1, w2], Vec::new()),
        Some(tensor_meta(
            vec![Dim::Int(4), Dim::Int(2)],
            "torch.float32",
            true,
        )),
    );
    eg_dec.add(
        ENode::new("matmul", vec![xu, mm_r], Vec::new()),
        Some(tensor_meta(
            vec![Dim::Int(2), Dim::Int(2)],
            "torch.float32",
            false,
        )),
    );
    // Batched matmul_assoc_right / left declines.
    let bx = eg_dec.add(
        ENode::new("leaf", Vec::new(), vec![Attr::Str("bx".to_string())]),
        Some(ClassMeta {
            shape: Some(vec![Dim::Int(2), Dim::Int(2), Dim::Int(4)]),
            dtype: Some("torch.float32".to_string()),
            interval: Some((f64::NEG_INFINITY, f64::INFINITY)),
            ..ClassMeta::default()
        }),
    );
    let bw1 = eg_dec.add(
        ENode::new("leaf", Vec::new(), vec![Attr::Str("bw1".to_string())]),
        Some(tensor_meta(
            vec![Dim::Int(2), Dim::Int(4), Dim::Int(4)],
            "torch.float32",
            true,
        )),
    );
    let bw2 = eg_dec.add(
        ENode::new("leaf", Vec::new(), vec![Attr::Str("bw2".to_string())]),
        Some(tensor_meta(
            vec![Dim::Int(2), Dim::Int(4), Dim::Int(2)],
            "torch.float32",
            true,
        )),
    );
    let bmm_l = eg_dec.add(
        ENode::new("matmul", vec![bx, bw1], Vec::new()),
        Some(tensor_meta(
            vec![Dim::Int(2), Dim::Int(2), Dim::Int(4)],
            "torch.float32",
            false,
        )),
    );
    eg_dec.add(
        ENode::new("matmul", vec![bmm_l, bw2], Vec::new()),
        Some(tensor_meta(
            vec![Dim::Int(2), Dim::Int(2), Dim::Int(2)],
            "torch.float32",
            false,
        )),
    );
    let bmm_r = eg_dec.add(
        ENode::new("matmul", vec![bw1, bw2], Vec::new()),
        Some(tensor_meta(
            vec![Dim::Int(2), Dim::Int(4), Dim::Int(2)],
            "torch.float32",
            true,
        )),
    );
    eg_dec.add(
        ENode::new("matmul", vec![bx, bmm_r], Vec::new()),
        Some(tensor_meta(
            vec![Dim::Int(2), Dim::Int(2), Dim::Int(2)],
            "torch.float32",
            false,
        )),
    );
    // Transpose-matmul assoc declines.
    let xt = eg_dec.add(
        ENode::new("leaf", Vec::new(), vec![Attr::Str("xt".to_string())]),
        Some(ClassMeta {
            shape: Some(vec![Dim::Int(4), Dim::Int(2)]),
            dtype: Some("torch.float32".to_string()),
            interval: Some((f64::NEG_INFINITY, f64::INFINITY)),
            ..ClassMeta::default()
        }),
    );
    let yt = eg_dec.add(
        ENode::new("leaf", Vec::new(), vec![Attr::Str("yt".to_string())]),
        Some(tensor_meta(
            vec![Dim::Int(4), Dim::Int(3)],
            "torch.float32",
            false,
        )),
    );
    let zt = eg_dec.add(
        ENode::new("leaf", Vec::new(), vec![Attr::Str("zt".to_string())]),
        Some(tensor_meta(
            vec![Dim::Int(4), Dim::Int(5)],
            "torch.float32",
            true,
        )),
    );
    let mm_xy = eg_dec.add(
        ENode::new("matmul", vec![xt, yt], Vec::new()),
        Some(tensor_meta(
            vec![Dim::Int(2), Dim::Int(3)],
            "torch.float32",
            false,
        )),
    );
    let tr_xy = eg_dec.add(
        ENode::new("transpose", vec![mm_xy], vec![Attr::Int(0), Attr::Int(1)]),
        Some(tensor_meta(
            vec![Dim::Int(3), Dim::Int(2)],
            "torch.float32",
            false,
        )),
    );
    eg_dec.add(
        ENode::new("matmul", vec![tr_xy, zt], Vec::new()),
        Some(tensor_meta(
            vec![Dim::Int(3), Dim::Int(5)],
            "torch.float32",
            false,
        )),
    );
    // Transpose-matmul assoc left decline: x @ (y @ z)^T
    let xl = eg_dec.add(
        ENode::new("leaf", Vec::new(), vec![Attr::Str("xl".to_string())]),
        Some(ClassMeta {
            shape: Some(vec![Dim::Int(2), Dim::Int(5)]),
            dtype: Some("torch.float32".to_string()),
            interval: Some((f64::NEG_INFINITY, f64::INFINITY)),
            ..ClassMeta::default()
        }),
    );
    let yl = eg_dec.add(
        ENode::new("leaf", Vec::new(), vec![Attr::Str("yl".to_string())]),
        Some(tensor_meta(
            vec![Dim::Int(3), Dim::Int(4)],
            "torch.float32",
            false,
        )),
    );
    let zl = eg_dec.add(
        ENode::new("leaf", Vec::new(), vec![Attr::Str("zl".to_string())]),
        Some(tensor_meta(
            vec![Dim::Int(4), Dim::Int(5)],
            "torch.float32",
            false,
        )),
    );
    let mm_yz = eg_dec.add(
        ENode::new("matmul", vec![yl, zl], Vec::new()),
        Some(tensor_meta(
            vec![Dim::Int(3), Dim::Int(5)],
            "torch.float32",
            false,
        )),
    );
    let tr_yz = eg_dec.add(
        ENode::new("transpose", vec![mm_yz], vec![Attr::Int(0), Attr::Int(1)]),
        Some(tensor_meta(
            vec![Dim::Int(5), Dim::Int(3)],
            "torch.float32",
            false,
        )),
    );
    eg_dec.add(
        ENode::new("matmul", vec![xl, tr_yz], Vec::new()),
        Some(tensor_meta(
            vec![Dim::Int(2), Dim::Int(3)],
            "torch.float32",
            false,
        )),
    );
    let fired_dec = saturate(
        &mut eg_dec,
        &[
            "add_const_assoc".to_string(),
            "mul_const_assoc".to_string(),
            "matmul_assoc_right".to_string(),
            "matmul_assoc_left".to_string(),
            "matmul_transpose_assoc_right".to_string(),
            "matmul_transpose_assoc_left".to_string(),
        ],
        2,
        100,
    );
    assert!(fired_dec.is_empty());
}

#[test]
fn contiguity_and_fanout_semilattice_laws() {
    let mut m_none = tensor_meta(vec![Dim::Int(4)], "torch.float32", false);
    let mut m_contig = m_none.clone();
    m_contig.contiguity = Some("contiguous".to_string());
    m_contig.fanout = 2;
    let mut m_non = m_none.clone();
    m_non.contiguity = Some("non_contiguous".to_string());
    m_non.fanout = 5;

    m_none.merge_from(&m_contig);
    assert_eq!(m_none.contiguity.as_deref(), Some("contiguous"));
    assert_eq!(m_none.fanout, 2);

    m_none.merge_from(&m_non);
    assert_eq!(m_none.contiguity.as_deref(), Some("mixed"));
    assert_eq!(m_none.fanout, 5);

    m_none.merge_from(&m_contig);
    assert_eq!(m_none.contiguity.as_deref(), Some("mixed"));

    // Live fanout + contiguous make hook through add -> merge -> rebuild.
    let mut eg = EGraph::new();
    let a = eg.add(
        ENode::new("leaf", Vec::new(), vec![Attr::Str("a".to_string())]),
        None,
    );
    let b = eg.add(
        ENode::new("leaf", Vec::new(), vec![Attr::Str("b".to_string())]),
        None,
    );
    assert_eq!(eg.meta(a).fanout, 0);

    let c_a = eg.add(ENode::new("contiguous", vec![a], Vec::new()), None);
    assert_eq!(eg.meta(c_a).contiguity.as_deref(), Some("contiguous"));
    assert_eq!(eg.meta(a).fanout, 1);

    let c_b = eg.add(ENode::new("contiguous", vec![b], Vec::new()), None);
    assert_eq!(eg.meta(b).fanout, 1);

    let clone_a = eg.add(ENode::new("clone", vec![a], vec![Attr::Int(1)]), None);
    assert_eq!(eg.meta(clone_a).contiguity.as_deref(), Some("contiguous"));
    assert_eq!(eg.meta(a).fanout, 2);

    // Merging a and b + rebuild deduplicates congruent `contiguous(a)` and `contiguous(b)`.
    eg.merge(a, b);
    eg.rebuild();
    assert_eq!(eg.meta(a).fanout, 2); // contiguous(a) and clone(a, 1)
    let _ = c_b;
}

#[test]
fn eager_scalar_dtype_and_overflow_guards() {
    let mut eg = EGraph::new().with_eager_simplify(true);
    let is_int = |dt: &str| {
        matches!(
            dt.strip_prefix("torch.").unwrap_or(dt),
            "int8" | "uint8" | "int16" | "uint16" | "int32" | "uint32" | "int64" | "uint64"
        )
    };
    let mk_s = |eg: &mut EGraph, v: f64, dt: &str| {
        let attr = if is_int(dt) {
            Attr::Int(v as i64)
        } else {
            Attr::float(v)
        };
        eg.add(
            ENode::new("scalar", Vec::new(), vec![attr]),
            Some(scalar_meta(v, dt)),
        )
    };
    let s_meta = |dt: &str| ClassMeta {
        shape: Some(Vec::new()),
        dtype: Some(dt.to_string()),
        is_const: true,
        ..ClassMeta::default()
    };

    // Integer division must not fold to a fractional scalar literal.
    let i3 = mk_s(&mut eg, 3.0, "torch.int32");
    let i2 = mk_s(&mut eg, 2.0, "torch.int32");
    let idiv = eg.add(
        ENode::new("div", vec![i3, i2], Vec::new()),
        Some(s_meta("torch.int32")),
    );
    assert_eq!(eg.meta(idiv).scalar_val, None);

    // Valid integer arithmetic within dtype bounds folds.
    let i8_10 = mk_s(&mut eg, 10.0, "torch.int8");
    let i8_20 = mk_s(&mut eg, 20.0, "torch.int8");
    let i8_30 = eg.add(
        ENode::new("add", vec![i8_10, i8_20], Vec::new()),
        Some(s_meta("torch.int8")),
    );
    assert_eq!(eg.meta(i8_30).scalar_val, Some(30.0));

    // Narrow integer overflow and neg(-128) in int8 decline.
    let i8_100 = mk_s(&mut eg, 100.0, "torch.int8");
    let i8_ovf = eg.add(
        ENode::new("add", vec![i8_100, i8_100], Vec::new()),
        Some(s_meta("torch.int8")),
    );
    assert_eq!(eg.meta(i8_ovf).scalar_val, None);
    let i8_min = mk_s(&mut eg, -128.0, "torch.int8");
    let i8_neg_ovf = eg.add(
        ENode::new("neg", vec![i8_min], Vec::new()),
        Some(s_meta("torch.int8")),
    );
    assert_eq!(eg.meta(i8_neg_ovf).scalar_val, None);

    // uint8, int16, uint16, uint32, int64, uint64 bounds checks.
    for (dt, a, b, op, expected) in [
        ("torch.uint8", 200.0, 55.0, "add", Some(255.0)),
        ("torch.uint8", 200.0, 56.0, "add", None),
        ("torch.int16", 32000.0, 767.0, "add", Some(32767.0)),
        ("torch.int16", 32000.0, 768.0, "add", None),
        ("torch.uint16", 65000.0, 535.0, "add", Some(65535.0)),
        ("torch.uint16", 65000.0, 536.0, "add", None),
        (
            "torch.uint32",
            4_000_000_000.0,
            294_967_295.0,
            "add",
            Some(4_294_967_295.0),
        ),
        ("torch.uint32", 4_000_000_000.0, 294_967_296.0, "add", None),
        ("torch.int64", 1_000_000.0, 2.0, "mul", Some(2_000_000.0)),
        ("torch.int64", 9_007_199_254_740_992.0, 2.0, "add", None),
        ("torch.uint64", 10.0, 5.0, "sub", Some(5.0)),
        ("torch.uint64", 5.0, 10.0, "sub", None),
        ("torch.float16", 100.0, 200.0, "add", Some(300.0)),
        ("torch.float16", 50000.0, 50000.0, "add", None),
        ("torch.bfloat16", 1e30, 1e30, "add", Some(2e30)),
        ("torch.bfloat16", 3e38, 3e38, "add", None),
        ("torch.float32", 3e38, 3e38, "add", None),
        ("torch.float64", 1e300, 1e300, "add", Some(2e300)),
        ("torch.complex64", 1.0, 2.0, "add", None),
    ] {
        let mut g = EGraph::new().with_eager_simplify(true);
        let la = mk_s(&mut g, a, dt);
        let lb = mk_s(&mut g, b, dt);
        let out = g.add(ENode::new(op, vec![la, lb], Vec::new()), Some(s_meta(dt)));
        assert_eq!(g.meta(out).scalar_val, expected, "case {dt} {a} {op} {b}");
    }

    // Output dtype mismatch (cast) declines eager scalar fold.
    let mut eg_cast = EGraph::new().with_eager_simplify(true);
    let f2 = mk_s(&mut eg_cast, 2.0, "torch.float32");
    let f3 = mk_s(&mut eg_cast, 3.0, "torch.float32");
    let cast_out = eg_cast.add(
        ENode::new("add", vec![f2, f3], Vec::new()),
        Some(s_meta("torch.float16")),
    );
    assert_eq!(eg_cast.meta(cast_out).scalar_val, None);

    // Untyped scalar negation still folds when finite.
    let mut eg_u = EGraph::new().with_eager_simplify(true);
    let untyped = eg_u.add(
        ENode::new("scalar", Vec::new(), vec![Attr::float(2.0)]),
        Some(ClassMeta {
            shape: Some(Vec::new()),
            dtype: None,
            is_const: true,
            scalar_val: Some(2.0),
            ..ClassMeta::default()
        }),
    );
    let untyped_neg = eg_u.add(ENode::new("neg", vec![untyped], Vec::new()), None);
    assert_eq!(eg_u.meta(untyped_neg).scalar_val, Some(-2.0));
}
