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
fn add_sub_cancellation_and_common_scalar_factor_guards() {
    use markat_egraph_rs::saturation::saturate;

    // 1. Happy paths: add(x, sub(y, x)) -> y, add(sub(y, x), x) -> y,
    // sub(add(x, y), y) -> x, sub(add(y, x), y) -> x.
    for rule in [
        "add_sub_cancel_right",
        "add_sub_cancel_left",
        "sub_add_cancel_right",
        "sub_add_cancel_left",
    ] {
        let mut eg = EGraph::new();
        let sh = vec![Dim::Int(2), Dim::Int(4)];
        let m = tensor_meta(sh.clone(), "torch.float32", false);
        let x = eg.add(
            ENode::new("leaf", Vec::new(), vec![Attr::Str("x".to_string())]),
            Some(m.clone()),
        );
        let y = eg.add(
            ENode::new("leaf", Vec::new(), vec![Attr::Str("y".to_string())]),
            Some(m.clone()),
        );
        let (outer, expected) = match rule {
            "add_sub_cancel_right" => {
                let s = eg.add(ENode::new("sub", vec![y, x], Vec::new()), Some(m.clone()));
                (
                    eg.add(ENode::new("add", vec![x, s], Vec::new()), Some(m)),
                    y,
                )
            }
            "add_sub_cancel_left" => {
                let s = eg.add(ENode::new("sub", vec![y, x], Vec::new()), Some(m.clone()));
                (
                    eg.add(ENode::new("add", vec![s, x], Vec::new()), Some(m)),
                    y,
                )
            }
            "sub_add_cancel_right" => {
                let a = eg.add(ENode::new("add", vec![x, y], Vec::new()), Some(m.clone()));
                (
                    eg.add(ENode::new("sub", vec![a, y], Vec::new()), Some(m)),
                    x,
                )
            }
            _ => {
                let a = eg.add(ENode::new("add", vec![y, x], Vec::new()), Some(m.clone()));
                (
                    eg.add(ENode::new("sub", vec![a, y], Vec::new()), Some(m)),
                    x,
                )
            }
        };
        let fired = saturate(&mut eg, &[rule.to_string()], 2, 100);
        assert!(fired.contains(&rule.to_string()));
        assert_eq!(eg.find(outer), eg.find(expected));
    }

    // 2. Cancellation declines: dtype conflict, dtype mismatch, shape mismatch, nonfinite cancelled.
    let mut eg_dec = EGraph::new();
    let m_f32 = tensor_meta(vec![Dim::Int(2), Dim::Int(4)], "torch.float32", false);
    let m_f16 = tensor_meta(vec![Dim::Int(2), Dim::Int(4)], "torch.float16", false);
    let m_bc = tensor_meta(vec![Dim::Int(1), Dim::Int(4)], "torch.float32", false);
    let x_f16 = eg_dec.add(
        ENode::new("leaf", Vec::new(), vec![Attr::Str("xf16".to_string())]),
        Some(m_f16),
    );
    let y_f32 = eg_dec.add(
        ENode::new("leaf", Vec::new(), vec![Attr::Str("yf32".to_string())]),
        Some(m_f32.clone()),
    );
    let s1 = eg_dec.add(
        ENode::new("sub", vec![y_f32, x_f16], Vec::new()),
        Some(m_f32.clone()),
    );
    eg_dec.add(
        ENode::new("add", vec![x_f16, s1], Vec::new()),
        Some(m_f32.clone()),
    );
    let y_bc = eg_dec.add(
        ENode::new("leaf", Vec::new(), vec![Attr::Str("ybc".to_string())]),
        Some(m_bc),
    );
    let x_f32 = eg_dec.add(
        ENode::new("leaf", Vec::new(), vec![Attr::Str("xf32".to_string())]),
        Some(m_f32.clone()),
    );
    let s2 = eg_dec.add(
        ENode::new("sub", vec![y_bc, x_f32], Vec::new()),
        Some(m_f32.clone()),
    );
    eg_dec.add(
        ENode::new("add", vec![x_f32, s2], Vec::new()),
        Some(m_f32.clone()),
    );
    let s_inner_f16 = eg_dec.add(
        ENode::new("sub", vec![y_f32, x_f32], Vec::new()),
        Some(tensor_meta(
            vec![Dim::Int(2), Dim::Int(4)],
            "torch.float16",
            false,
        )),
    );
    eg_dec.add(
        ENode::new("add", vec![x_f32, s_inner_f16], Vec::new()),
        Some(m_f32.clone()),
    );
    let x_inf = eg_dec.add(
        ENode::new("scalar", Vec::new(), vec![Attr::float(f64::INFINITY)]),
        Some(scalar_meta(f64::INFINITY, "torch.float32")),
    );
    let y_sc = eg_dec.add(
        ENode::new("leaf", Vec::new(), vec![Attr::Str("ysc".to_string())]),
        Some(tensor_meta(vec![], "torch.float32", false)),
    );
    let s3 = eg_dec.add(
        ENode::new("sub", vec![y_sc, x_inf], Vec::new()),
        Some(tensor_meta(vec![], "torch.float32", false)),
    );
    eg_dec.add(
        ENode::new("add", vec![x_inf, s3], Vec::new()),
        Some(tensor_meta(vec![], "torch.float32", false)),
    );
    let m_conf = ClassMeta {
        conflict: Some("dtype conflict: torch.float32 vs torch.int64".to_string()),
        ..m_f32.clone()
    };
    let s_conf = eg_dec.add(
        ENode::new("sub", vec![y_f32, x_f32], Vec::new()),
        Some(m_f32.clone()),
    );
    eg_dec.add(
        ENode::new("add", vec![x_f32, s_conf], Vec::new()),
        Some(m_conf),
    );
    let c_float = eg_dec.add(
        ENode::new("scalar", Vec::new(), vec![Attr::float(3.0)]),
        Some(scalar_meta(3.0, "torch.float32")),
    );
    let s_cfloat = eg_dec.add(
        ENode::new("sub", vec![y_sc, c_float], Vec::new()),
        Some(tensor_meta(vec![], "torch.float32", false)),
    );
    eg_dec.add(
        ENode::new("add", vec![c_float, s_cfloat], Vec::new()),
        Some(tensor_meta(vec![], "torch.float32", false)),
    );
    assert!(saturate(&mut eg_dec, &["add_sub_cancel_right".to_string()], 2, 100).is_empty());

    // 3. Common scalar factoring: happy path + decline paths.
    let mut eg_fac = EGraph::new();
    let c1 = eg_fac.add(
        ENode::new("scalar", Vec::new(), vec![Attr::float(0.5)]),
        Some(scalar_meta(0.5, "torch.float32")),
    );
    let c2 = eg_fac.add(
        ENode::new("scalar", Vec::new(), vec![Attr::float(0.5)]),
        Some(scalar_meta(0.5, "torch.float32")),
    );
    let x = eg_fac.add(
        ENode::new("leaf", Vec::new(), vec![Attr::Str("x".to_string())]),
        Some(m_f32.clone()),
    );
    let y = eg_fac.add(
        ENode::new("leaf", Vec::new(), vec![Attr::Str("y".to_string())]),
        Some(m_f32.clone()),
    );
    let m1 = eg_fac.add(
        ENode::new("mul", vec![c1, x], Vec::new()),
        Some(m_f32.clone()),
    );
    let m2 = eg_fac.add(
        ENode::new("mul", vec![y, c2], Vec::new()),
        Some(m_f32.clone()),
    );
    eg_fac.add(
        ENode::new("add", vec![m1, m2], Vec::new()),
        Some(m_f32.clone()),
    );
    assert!(
        saturate(&mut eg_fac, &["common_scalar_factor".to_string()], 2, 100)
            .contains(&"common_scalar_factor".to_string())
    );

    let mut eg_fac_dec = EGraph::new();
    let cx = eg_fac_dec.add(
        ENode::new("leaf", Vec::new(), vec![Attr::Str("cx".to_string())]),
        Some(tensor_meta(vec![Dim::Int(2)], "torch.complex64", false)),
    );
    let cc = eg_fac_dec.add(
        ENode::new("scalar", Vec::new(), vec![Attr::float(0.5)]),
        Some(scalar_meta(0.5, "torch.complex64")),
    );
    let cm = eg_fac_dec.add(
        ENode::new("mul", vec![cc, cx], Vec::new()),
        Some(tensor_meta(vec![Dim::Int(2)], "torch.complex64", false)),
    );
    eg_fac_dec.add(
        ENode::new("add", vec![cm, cm], Vec::new()),
        Some(tensor_meta(vec![Dim::Int(2)], "torch.complex64", false)),
    );
    let c_nan = eg_fac_dec.add(
        ENode::new("scalar", Vec::new(), vec![Attr::float(f64::NAN)]),
        Some(scalar_meta(f64::NAN, "torch.float32")),
    );
    let c_sub = eg_fac_dec.add(
        ENode::new("scalar", Vec::new(), vec![Attr::float(1e-6)]),
        Some(scalar_meta(1e-6, "torch.float16")),
    );
    let xf16 = eg_fac_dec.add(
        ENode::new("leaf", Vec::new(), vec![Attr::Str("xf16".to_string())]),
        Some(tensor_meta(
            vec![Dim::Int(2), Dim::Int(4)],
            "torch.float16",
            false,
        )),
    );
    let mn = eg_fac_dec.add(
        ENode::new("mul", vec![c_nan, xf16], Vec::new()),
        Some(m_f32.clone()),
    );
    eg_fac_dec.add(
        ENode::new("add", vec![mn, mn], Vec::new()),
        Some(m_f32.clone()),
    );
    let ms = eg_fac_dec.add(
        ENode::new("mul", vec![c_sub, xf16], Vec::new()),
        Some(tensor_meta(
            vec![Dim::Int(2), Dim::Int(4)],
            "torch.float16",
            false,
        )),
    );
    eg_fac_dec.add(
        ENode::new("add", vec![ms, ms], Vec::new()),
        Some(tensor_meta(
            vec![Dim::Int(2), Dim::Int(4)],
            "torch.float16",
            false,
        )),
    );
    assert!(saturate(
        &mut eg_fac_dec,
        &["common_scalar_factor".to_string()],
        2,
        100
    )
    .is_empty());

    // Non-constant mul operands and mismatched operand/result dtypes/shapes.
    let mut eg_fac_dec2 = EGraph::new();
    let z_f32 = eg_fac_dec2.add(
        ENode::new("leaf", Vec::new(), vec![Attr::Str("zf32".to_string())]),
        Some(m_f32.clone()),
    );
    let m_nc = eg_fac_dec2.add(
        ENode::new("mul", vec![z_f32, z_f32], Vec::new()),
        Some(m_f32.clone()),
    );
    eg_fac_dec2.add(
        ENode::new("add", vec![m_nc, m_nc], Vec::new()),
        Some(m_f32.clone()),
    );
    let c_ok = eg_fac_dec2.add(
        ENode::new("scalar", Vec::new(), vec![Attr::float(0.5)]),
        Some(scalar_meta(0.5, "torch.float32")),
    );
    let xf16_2 = eg_fac_dec2.add(
        ENode::new("leaf", Vec::new(), vec![Attr::Str("xf16_2".to_string())]),
        Some(tensor_meta(
            vec![Dim::Int(2), Dim::Int(4)],
            "torch.float16",
            false,
        )),
    );
    let m_xf16 = eg_fac_dec2.add(
        ENode::new("mul", vec![c_ok, xf16_2], Vec::new()),
        Some(m_f32.clone()),
    );
    eg_fac_dec2.add(
        ENode::new("add", vec![m_xf16, m_xf16], Vec::new()),
        Some(m_f32.clone()),
    );
    let x_bc = eg_fac_dec2.add(
        ENode::new("leaf", Vec::new(), vec![Attr::Str("xbc".to_string())]),
        Some(tensor_meta(
            vec![Dim::Int(1), Dim::Int(4)],
            "torch.float32",
            false,
        )),
    );
    let m_bc = eg_fac_dec2.add(
        ENode::new("mul", vec![c_ok, x_bc], Vec::new()),
        Some(m_f32.clone()),
    );
    eg_fac_dec2.add(
        ENode::new("add", vec![m_bc, m_bc], Vec::new()),
        Some(m_f32.clone()),
    );
    let m_no_dt = eg_fac_dec2.add(ENode::new("mul", vec![c_ok, z_f32], Vec::new()), None);
    eg_fac_dec2.add(ENode::new("add", vec![m_no_dt, m_no_dt], Vec::new()), None);
    let x_no_sh = eg_fac_dec2.add(
        ENode::new("leaf", Vec::new(), vec![Attr::Str("xnosh".to_string())]),
        Some(ClassMeta {
            dtype: Some("torch.float32".to_string()),
            ..ClassMeta::default()
        }),
    );
    let m_no_sh = eg_fac_dec2.add(
        ENode::new("mul", vec![c_ok, x_no_sh], Vec::new()),
        Some(m_f32.clone()),
    );
    eg_fac_dec2.add(
        ENode::new("add", vec![m_no_sh, m_no_sh], Vec::new()),
        Some(m_f32),
    );
    assert!(saturate(
        &mut eg_fac_dec2,
        &["common_scalar_factor".to_string()],
        2,
        100
    )
    .is_empty());
}
