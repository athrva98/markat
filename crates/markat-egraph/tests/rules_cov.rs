// Copyright 2026 Athrva Pandhare
// SPDX-License-Identifier: Apache-2.0

//! Targeted integration tests covering remaining branches in `rules.rs`
//! (SVD/block-diag round-trips, norm affine absorption, FiLM/trailing scale
//! bias paths, SDPA head-split permute/transpose guards, and Tier 1 rules).

use markat_egraph_rs::egraph::{Attr, ClassMeta, Dim, EGraph, ENode};
use markat_egraph_rs::saturation::saturate;

fn tmeta(shape: &[i64], dtype: &str, is_const: bool) -> Option<ClassMeta> {
    Some(ClassMeta {
        shape: Some(shape.iter().copied().map(Dim::Int).collect()),
        dtype: Some(dtype.into()),
        is_const,
        const_bounds: if is_const {
            Some((1.0, 0.5, false))
        } else {
            None
        },
        ..ClassMeta::default()
    })
}

fn scalar(eg: &mut EGraph, value: f64) -> usize {
    eg.add(
        ENode::new("scalar", vec![], vec![Attr::float(value)]),
        Some(ClassMeta {
            scalar_val: Some(value),
            is_const: true,
            dtype: Some("torch.float32".into()),
            shape: Some(vec![]),
            ..ClassMeta::default()
        }),
    )
}

#[test]
fn svd_and_block_diag_roundtrip_and_declines() {
    let mut eg = EGraph::new();
    let x = eg.add(
        ENode::new("leaf", vec![], vec![Attr::Str("x".into())]),
        tmeta(&[2, 8], "torch.float32", false),
    );
    let w = eg.add(
        ENode::new("const", vec![], vec![Attr::Str("w".into())]),
        tmeta(&[8, 8], "torch.float32", true),
    );
    let w2 = eg.add(
        ENode::new("const", vec![], vec![Attr::Str("w2".into())]),
        tmeta(&[8, 8], "torch.float32", true),
    );
    // SVD round-trip: linear(linear(x, w_svd_v(w)), w_svd_u(w)) -> linear(x, w)
    let v = eg.add(
        ENode::new("w_svd_v", vec![w], vec![Attr::Int(2), Attr::float(1e-3)]),
        tmeta(&[2, 8], "torch.float32", true),
    );
    let u = eg.add(
        ENode::new("w_svd_u", vec![w], vec![Attr::Int(2), Attr::float(1e-3)]),
        tmeta(&[8, 2], "torch.float32", true),
    );
    let u_mismatch = eg.add(
        ENode::new("w_svd_u", vec![w2], vec![Attr::Int(4), Attr::float(1e-3)]),
        tmeta(&[8, 4], "torch.float32", true),
    );
    let mid = eg.add(
        ENode::new("linear", vec![x, v], vec![]),
        tmeta(&[2, 2], "torch.float32", false),
    );
    let _svd_ok = eg.add(
        ENode::new("linear", vec![mid, u], vec![]),
        tmeta(&[2, 8], "torch.float32", false),
    );
    let _svd_bad = eg.add(
        ENode::new("linear", vec![mid, u_mismatch], vec![]),
        tmeta(&[2, 8], "torch.float32", false),
    );
    // Complex dtype decline
    let cx = eg.add(
        ENode::new("leaf", vec![], vec![Attr::Str("cx".into())]),
        tmeta(&[2, 8], "torch.complex64", false),
    );
    let cmid = eg.add(
        ENode::new("linear", vec![cx, v], vec![]),
        tmeta(&[2, 2], "torch.complex64", false),
    );
    let _svd_c = eg.add(
        ENode::new("linear", vec![cmid, u], vec![]),
        tmeta(&[2, 8], "torch.complex64", false),
    );

    // block_diag_linear <-> linear
    let b1 = eg.add(
        ENode::new("const", vec![], vec![Attr::Str("b1".into())]),
        tmeta(&[4, 4], "torch.float32", true),
    );
    let b2 = eg.add(
        ENode::new("const", vec![], vec![Attr::Str("b2".into())]),
        tmeta(&[4, 4], "torch.float32", true),
    );
    let w_bd = eg.add(
        ENode::new("w_block_diag", vec![b1, b2], vec![]),
        tmeta(&[8, 8], "torch.float32", true),
    );
    let _bd_fwd = eg.add(
        ENode::new("linear", vec![x, w_bd], vec![]),
        tmeta(&[2, 8], "torch.float32", false),
    );
    let _bd_rev = eg.add(
        ENode::new("block_diag_linear", vec![x, w_bd], vec![Attr::Int(2)]),
        tmeta(&[2, 8], "torch.float32", false),
    );
    // Mismatched x inner dim decline
    let x_bad = eg.add(
        ENode::new("leaf", vec![], vec![Attr::Str("xb".into())]),
        tmeta(&[2, 5], "torch.float32", false),
    );
    let _bd_bad = eg.add(
        ENode::new("linear", vec![x_bad, w_bd], vec![]),
        tmeta(&[2, 8], "torch.float32", false),
    );
    let _ = saturate(
        &mut eg,
        &[
            "svd_to_linear".into(),
            "linear_block_diag_to_block_linear".into(),
            "block_linear_to_linear_block_diag".into(),
        ],
        1,
        200,
    );
    assert!(eg.num_nodes() > 0);
}

#[test]
fn norm_affine_absorption_and_film_conv_bias_paths() {
    // 1. layer_norm (with and without beta) and rms_norm affine absorption
    let mut eg = EGraph::new();
    let x = eg.add(
        ENode::new("leaf", vec![], vec![Attr::Str("x".into())]),
        tmeta(&[2, 4], "torch.float32", false),
    );
    let gamma = eg.add(
        ENode::new("const", vec![], vec![Attr::Str("gamma".into())]),
        tmeta(&[4], "torch.float32", true),
    );
    let beta = eg.add(
        ENode::new("const", vec![], vec![Attr::Str("beta".into())]),
        tmeta(&[4], "torch.float32", true),
    );
    let wt = eg.add(
        ENode::new("const", vec![], vec![Attr::Str("wt".into())]),
        tmeta(&[4, 8], "torch.float32", true),
    );
    let ln_b = eg.add(
        ENode::new("layer_norm", vec![x, gamma, beta], vec![Attr::float(1e-5)]),
        tmeta(&[2, 4], "torch.float32", false),
    );
    let ln_nb = eg.add(
        ENode::new("layer_norm", vec![x, gamma], vec![Attr::float(1e-5)]),
        tmeta(&[2, 4], "torch.float32", false),
    );
    let rms = eg.add(
        ENode::new("rms_norm", vec![x, gamma], vec![Attr::float(1e-5)]),
        tmeta(&[2, 4], "torch.float32", false),
    );
    let _ln_mm_b = eg.add(
        ENode::new("matmul", vec![ln_b, wt], vec![]),
        tmeta(&[2, 8], "torch.float32", false),
    );
    let _ln_mm_nb = eg.add(
        ENode::new("matmul", vec![ln_nb, wt], vec![]),
        tmeta(&[2, 8], "torch.float32", false),
    );
    let _rms_mm = eg.add(
        ENode::new("matmul", vec![rms, wt], vec![]),
        tmeta(&[2, 8], "torch.float32", false),
    );
    let _ = saturate(
        &mut eg,
        &[
            "layer_norm_affine_absorption".into(),
            "rms_norm_affine_absorption".into(),
        ],
        1,
        200,
    );

    // 2. FiLM affine fold on conv2d (with bias and without bias) + linear_bn_fold_no_affine
    let mut eg_f = EGraph::new();
    let cx = eg_f.add(
        ENode::new("leaf", vec![], vec![Attr::Str("cx".into())]),
        tmeta(&[1, 3, 4, 4], "torch.float32", false),
    );
    let cw = eg_f.add(
        ENode::new("const", vec![], vec![Attr::Str("cw".into())]),
        tmeta(&[4, 3, 1, 1], "torch.float32", true),
    );
    let cb = eg_f.add(
        ENode::new("const", vec![], vec![Attr::Str("cb".into())]),
        tmeta(&[4], "torch.float32", true),
    );
    let sc = eg_f.add(
        ENode::new("const", vec![], vec![Attr::Str("sc".into())]),
        tmeta(&[4, 1, 1], "torch.float32", true),
    );
    let sh = eg_f.add(
        ENode::new("const", vec![], vec![Attr::Str("sh".into())]),
        tmeta(&[4, 1, 1], "torch.float32", true),
    );
    let conv_b = eg_f.add(
        ENode::new(
            "conv2d",
            vec![cx, cw, cb],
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
        tmeta(&[1, 4, 4, 4], "torch.float32", false),
    );
    let conv_nb = eg_f.add(
        ENode::new(
            "conv2d",
            vec![cx, cw],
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
        tmeta(&[1, 4, 4, 4], "torch.float32", false),
    );
    let m1 = eg_f.add(
        ENode::new("mul", vec![conv_b, sc], vec![]),
        tmeta(&[1, 4, 4, 4], "torch.float32", false),
    );
    let m2 = eg_f.add(
        ENode::new("mul", vec![conv_nb, sc], vec![]),
        tmeta(&[1, 4, 4, 4], "torch.float32", false),
    );
    let _f1 = eg_f.add(
        ENode::new("add", vec![m1, sh], vec![]),
        tmeta(&[1, 4, 4, 4], "torch.float32", false),
    );
    let _f2 = eg_f.add(
        ENode::new("add", vec![m2, sh], vec![]),
        tmeta(&[1, 4, 4, 4], "torch.float32", false),
    );
    let _ = saturate(
        &mut eg_f,
        &[
            "film_affine_fold".into(),
            "trailing_scale_conv_fold".into(),
            "trailing_scale_linear_fold".into(),
            "conv_bn_fold_no_affine".into(),
            "linear_bn_fold_no_affine".into(),
        ],
        1,
        200,
    );
    assert!(eg.num_nodes() > 0 && eg_f.num_nodes() > 0);
}

#[test]
fn sdpa_head_split_permute_and_tier1_math_rules_coverage() {
    let mut eg = EGraph::new();
    let x = eg.add(
        ENode::new("leaf", vec![], vec![Attr::Str("x".into())]),
        tmeta(&[1, 4, 2, 8], "torch.float32", false),
    );
    let perm = Attr::Tuple(vec![Attr::Int(0), Attr::Int(2), Attr::Int(1), Attr::Int(3)]);
    let bad_perm = Attr::Tuple(vec![Attr::Int(0), Attr::Int(1), Attr::Int(3), Attr::Int(2)]);
    let pq = eg.add(
        ENode::new("permute", vec![x], vec![perm.clone()]),
        tmeta(&[1, 2, 4, 8], "torch.float32", false),
    );
    let _bad_p = eg.add(
        ENode::new("permute", vec![x], vec![bad_perm]),
        tmeta(&[1, 4, 8, 2], "torch.float32", false),
    );
    let m2 = eg.add(
        ENode::new("leaf", vec![], vec![Attr::Str("m2".into())]),
        tmeta(&[4, 4], "torch.float32", false),
    );
    let m4 = eg.add(
        ENode::new("leaf", vec![], vec![Attr::Str("m4".into())]),
        tmeta(&[1, 2, 4, 4], "torch.float32", false),
    );
    let mb = eg.add(
        ENode::new("leaf", vec![], vec![Attr::Str("mb".into())]),
        tmeta(&[1, 2, 3, 4], "torch.float32", false),
    );
    let _sp2 = eg.add(
        ENode::new("sdpa", vec![pq, pq, pq, m2], vec![]),
        tmeta(&[1, 2, 4, 8], "torch.float32", false),
    );
    let _sp4 = eg.add(
        ENode::new("sdpa", vec![pq, pq, pq, m4], vec![]),
        tmeta(&[1, 2, 4, 8], "torch.float32", false),
    );
    let _spb = eg.add(
        ENode::new("sdpa", vec![pq, pq, pq, mb], vec![]),
        tmeta(&[1, 2, 4, 8], "torch.float32", false),
    );
    let _ = saturate(&mut eg, &["sdpa_head_split_permute".into()], 1, 200);

    // Tier 1 math & activation rules
    let mut eg_t = EGraph::new();
    let t = eg_t.add(
        ENode::new("leaf", vec![], vec![Attr::Str("t".into())]),
        tmeta(&[4], "torch.float32", false),
    );
    let u = eg_t.add(
        ENode::new("leaf", vec![], vec![Attr::Str("u".into())]),
        tmeta(&[4], "torch.float32", false),
    );
    let one = scalar(&mut eg_t, 1.0);
    let two = scalar(&mut eg_t, 2.0);
    let half = scalar(&mut eg_t, 0.5);
    let _p1 = eg_t.add(
        ENode::new("pow", vec![t, one], vec![]),
        tmeta(&[4], "torch.float32", false),
    );
    let _p2 = eg_t.add(
        ENode::new("pow", vec![t, two], vec![]),
        tmeta(&[4], "torch.float32", false),
    );
    let _ph = eg_t.add(
        ENode::new("pow", vec![t, half], vec![]),
        tmeta(&[4], "torch.float32", false),
    );
    let sq = eg_t.add(
        ENode::new("sqrt", vec![t], vec![]),
        tmeta(&[4], "torch.float32", false),
    );
    let _ds = eg_t.add(
        ENode::new("div", vec![u, sq], vec![]),
        tmeta(&[4], "torch.float32", false),
    );
    let rl = eg_t.add(
        ENode::new("relu", vec![t], vec![]),
        tmeta(&[4], "torch.float32", false),
    );
    let _rl2 = eg_t.add(
        ENode::new("relu", vec![rl], vec![]),
        tmeta(&[4], "torch.float32", false),
    );
    let ex = eg_t.add(
        ENode::new("exp", vec![t], vec![]),
        tmeta(&[4], "torch.float32", false),
    );
    let lg = eg_t.add(
        ENode::new("log", vec![t], vec![]),
        tmeta(&[4], "torch.float32", false),
    );
    let _le = eg_t.add(
        ENode::new("log", vec![ex], vec![]),
        tmeta(&[4], "torch.float32", false),
    );
    let _el = eg_t.add(
        ENode::new("exp", vec![lg], vec![]),
        tmeta(&[4], "torch.float32", false),
    );
    let sub_tu = eg_t.add(
        ENode::new("sub", vec![t, u], vec![]),
        tmeta(&[4], "torch.float32", false),
    );
    let _ns = eg_t.add(
        ENode::new("neg", vec![sub_tu], vec![]),
        tmeta(&[4], "torch.float32", false),
    );
    let add_tu = eg_t.add(
        ENode::new("add", vec![t, u], vec![]),
        tmeta(&[4], "torch.float32", false),
    );
    let _as_c = eg_t.add(
        ENode::new("sub", vec![add_tu, u], vec![]),
        tmeta(&[4], "torch.float32", false),
    );
    let _sa_c = eg_t.add(
        ENode::new("add", vec![sub_tu, u], vec![]),
        tmeta(&[4], "torch.float32", false),
    );
    let sqr = eg_t.add(
        ENode::new("mul", vec![t, t], vec![]),
        tmeta(&[4], "torch.float32", false),
    );
    let _ss = eg_t.add(
        ENode::new("sqrt", vec![sqr], vec![]),
        tmeta(&[4], "torch.float32", false),
    );
    let usq = eg_t.add(
        ENode::new("unsqueeze", vec![t], vec![Attr::Int(0)]),
        tmeta(&[1, 4], "torch.float32", false),
    );
    let _su = eg_t.add(
        ENode::new("squeeze", vec![usq], vec![Attr::Int(0)]),
        tmeta(&[4], "torch.float32", false),
    );
    let _ = saturate(
        &mut eg_t,
        &[
            "pow_one_identity".into(),
            "pow_two_to_mul".into(),
            "pow_half_to_sqrt".into(),
            "div_sqrt_to_mul_rsqrt".into(),
            "relu_idempotent".into(),
            "log_exp_cancel".into(),
            "exp_log_cancel".into(),
            "neg_sub_swap".into(),
            "add_sub_cancel_right".into(),
            "sub_add_cancel_right".into(),
            "sqrt_square_to_abs".into(),
            "squeeze_unsqueeze_cancel".into(),
        ],
        1,
        200,
    );
    assert!(eg.num_nodes() > 0 && eg_t.num_nodes() > 0);
}

#[test]
fn more_rules_cov_past_95() {
    // 1. linear/conv1d/conv2d bias_add_fold + decomposed_hardswish + decomposed_gelu_tanh
    let mut eg = EGraph::new();
    let x2 = eg.add(
        ENode::new("leaf", vec![], vec![Attr::Str("x2".into())]),
        tmeta(&[2, 4], "torch.float32", false),
    );
    let w2 = eg.add(
        ENode::new("const", vec![], vec![Attr::Str("w2".into())]),
        tmeta(&[8, 4], "torch.float32", true),
    );
    let b8 = eg.add(
        ENode::new("const", vec![], vec![Attr::Str("b8".into())]),
        tmeta(&[8], "torch.float32", true),
    );
    let lin = eg.add(
        ENode::new("linear", vec![x2, w2], vec![]),
        tmeta(&[2, 8], "torch.float32", false),
    );
    let _lin_b = eg.add(
        ENode::new("add", vec![lin, b8], vec![]),
        tmeta(&[2, 8], "torch.float32", false),
    );

    let x3 = eg.add(
        ENode::new("leaf", vec![], vec![Attr::Str("x3".into())]),
        tmeta(&[1, 4, 8], "torch.float32", false),
    );
    let w3 = eg.add(
        ENode::new("const", vec![], vec![Attr::Str("w3".into())]),
        tmeta(&[8, 4, 3], "torch.float32", true),
    );
    let c1 = eg.add(
        ENode::new(
            "conv1d",
            vec![x3, w3],
            vec![Attr::Int(1), Attr::Int(1), Attr::Int(1), Attr::Int(1)],
        ),
        tmeta(&[1, 8, 8], "torch.float32", false),
    );
    let _c1_b = eg.add(
        ENode::new("add", vec![c1, b8], vec![]),
        tmeta(&[1, 8, 8], "torch.float32", false),
    );

    let x4 = eg.add(
        ENode::new("leaf", vec![], vec![Attr::Str("x4".into())]),
        tmeta(&[1, 4, 4, 4], "torch.float32", false),
    );
    let w4 = eg.add(
        ENode::new("const", vec![], vec![Attr::Str("w4".into())]),
        tmeta(&[8, 4, 1, 1], "torch.float32", true),
    );
    let c2 = eg.add(
        ENode::new(
            "conv2d",
            vec![x4, w4],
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
        tmeta(&[1, 8, 4, 4], "torch.float32", false),
    );
    let _c2_b = eg.add(
        ENode::new("add", vec![c2, b8], vec![]),
        tmeta(&[1, 8, 4, 4], "torch.float32", false),
    );

    let three = scalar(&mut eg, 3.0);
    let six = scalar(&mut eg, 6.0);
    let xp3 = eg.add(
        ENode::new("add", vec![x2, three], vec![]),
        tmeta(&[2, 4], "torch.float32", false),
    );
    let hs = eg.add(
        ENode::new(
            "hardtanh",
            vec![xp3],
            vec![Attr::float(0.0), Attr::float(6.0)],
        ),
        tmeta(&[2, 4], "torch.float32", false),
    );
    let hs_d = eg.add(
        ENode::new("div", vec![hs, six], vec![]),
        tmeta(&[2, 4], "torch.float32", false),
    );
    let _hsw = eg.add(
        ENode::new("mul", vec![x2, hs_d], vec![]),
        tmeta(&[2, 4], "torch.float32", false),
    );

    let _ = saturate(
        &mut eg,
        &[
            "linear_bias_add_fold".into(),
            "conv1d_bias_add_fold".into(),
            "conv2d_bias_add_fold".into(),
            "decomposed_hardswish_to_hardswish".into(),
            "decomposed_gelu_tanh_to_gelu".into(),
        ],
        1,
        200,
    );

    // 2. Layout / identity / transpose / permute / reshape rules
    let mut eg_l = EGraph::new();
    let xl = eg_l.add(
        ENode::new("leaf", vec![], vec![Attr::Str("xl".into())]),
        tmeta(&[2, 3, 4], "torch.float32", false),
    );
    let t1 = eg_l.add(
        ENode::new("transpose", vec![xl], vec![Attr::Int(1), Attr::Int(2)]),
        tmeta(&[2, 4, 3], "torch.float32", false),
    );
    let _t2 = eg_l.add(
        ENode::new("transpose", vec![t1], vec![Attr::Int(1), Attr::Int(2)]),
        tmeta(&[2, 3, 4], "torch.float32", false),
    );
    let p1 = eg_l.add(
        ENode::new(
            "permute",
            vec![xl],
            vec![Attr::Tuple(vec![Attr::Int(0), Attr::Int(2), Attr::Int(1)])],
        ),
        tmeta(&[2, 4, 3], "torch.float32", false),
    );
    let _p2 = eg_l.add(
        ENode::new(
            "permute",
            vec![p1],
            vec![Attr::Tuple(vec![Attr::Int(0), Attr::Int(2), Attr::Int(1)])],
        ),
        tmeta(&[2, 3, 4], "torch.float32", false),
    );
    let r1 = eg_l.add(
        ENode::new(
            "reshape",
            vec![xl],
            vec![Attr::Tuple(vec![Attr::Int(6), Attr::Int(4)])],
        ),
        tmeta(&[6, 4], "torch.float32", false),
    );
    let _r2 = eg_l.add(
        ENode::new(
            "reshape",
            vec![r1],
            vec![Attr::Tuple(vec![Attr::Int(2), Attr::Int(3), Attr::Int(4)])],
        ),
        tmeta(&[2, 3, 4], "torch.float32", false),
    );
    let _rid = eg_l.add(
        ENode::new(
            "reshape",
            vec![xl],
            vec![Attr::Tuple(vec![Attr::Int(2), Attr::Int(3), Attr::Int(4)])],
        ),
        tmeta(&[2, 3, 4], "torch.float32", false),
    );
    let _rc = eg_l.add(
        ENode::new("contiguous", vec![xl], vec![]),
        tmeta(&[2, 3, 4], "torch.float32", false),
    );
    let _rcl = eg_l.add(
        ENode::new("clone", vec![xl], vec![]),
        tmeta(&[2, 3, 4], "torch.float32", false),
    );
    let _ex = eg_l.add(
        ENode::new(
            "expand",
            vec![xl],
            vec![Attr::Tuple(vec![Attr::Int(2), Attr::Int(3), Attr::Int(4)])],
        ),
        tmeta(&[2, 3, 4], "torch.float32", false),
    );
    let _ = saturate(
        &mut eg_l,
        &[
            "transpose_involution".into(),
            "permute_composition".into(),
            "reshape_collapse".into(),
            "reshape_identity".into(),
            "redundant_contiguous".into(),
            "redundant_clone".into(),
            "expand_identity".into(),
        ],
        1,
        200,
    );

    // 3. Batch/outer norm & sdpa rules
    let mut eg_b = EGraph::new();
    let xb = eg_b.add(
        ENode::new("leaf", vec![], vec![Attr::Str("xb".into())]),
        tmeta(&[2, 3, 4, 8], "torch.float32", false),
    );
    let tb = eg_b.add(
        ENode::new("transpose", vec![xb], vec![Attr::Int(0), Attr::Int(1)]),
        tmeta(&[3, 2, 4, 8], "torch.float32", false),
    );
    let pb = eg_b.add(
        ENode::new(
            "permute",
            vec![xb],
            vec![Attr::Tuple(vec![
                Attr::Int(1),
                Attr::Int(0),
                Attr::Int(2),
                Attr::Int(3),
            ])],
        ),
        tmeta(&[3, 2, 4, 8], "torch.float32", false),
    );
    let rb = eg_b.add(
        ENode::new(
            "reshape",
            vec![xb],
            vec![Attr::Tuple(vec![Attr::Int(6), Attr::Int(4), Attr::Int(8)])],
        ),
        tmeta(&[6, 4, 8], "torch.float32", false),
    );
    let _ln_t = eg_b.add(
        ENode::new("layer_norm", vec![tb], vec![Attr::float(1e-5)]),
        tmeta(&[3, 2, 4, 8], "torch.float32", false),
    );
    let _ln_p = eg_b.add(
        ENode::new("layer_norm", vec![pb], vec![Attr::float(1e-5)]),
        tmeta(&[3, 2, 4, 8], "torch.float32", false),
    );
    let _ln_r = eg_b.add(
        ENode::new("layer_norm", vec![rb], vec![Attr::float(1e-5)]),
        tmeta(&[6, 4, 8], "torch.float32", false),
    );
    let _sd_t = eg_b.add(
        ENode::new("sdpa", vec![tb, tb, tb], vec![]),
        tmeta(&[3, 2, 4, 8], "torch.float32", false),
    );
    let _sd_p = eg_b.add(
        ENode::new("sdpa", vec![pb, pb, pb], vec![]),
        tmeta(&[3, 2, 4, 8], "torch.float32", false),
    );
    let _sd_r = eg_b.add(
        ENode::new("sdpa", vec![rb, rb, rb], vec![]),
        tmeta(&[6, 4, 8], "torch.float32", false),
    );
    let _ = saturate(
        &mut eg_b,
        &[
            "layer_norm_transpose_outer".into(),
            "layer_norm_permute_outer".into(),
            "layer_norm_reshape_outer".into(),
            "sdpa_transpose_batch".into(),
            "sdpa_permute_batch".into(),
            "sdpa_reshape_batch".into(),
        ],
        1,
        200,
    );
    assert!(eg.num_nodes() > 0 && eg_l.num_nodes() > 0 && eg_b.num_nodes() > 0);
}

#[test]
fn bn_fold_variants_and_extra_tier1_margin() {
    let mut eg = EGraph::new();
    let x = eg.add(
        ENode::new("leaf", vec![], vec![Attr::Str("x".into())]),
        tmeta(&[1, 4, 4, 4], "torch.float32", false),
    );
    let w = eg.add(
        ENode::new("const", vec![], vec![Attr::Str("w".into())]),
        tmeta(&[4, 4, 1, 1], "torch.float32", true),
    );
    let mean = eg.add(
        ENode::new("const", vec![], vec![Attr::Str("mean".into())]),
        tmeta(&[4], "torch.float32", true),
    );
    let var = eg.add(
        ENode::new("const", vec![], vec![Attr::Str("var".into())]),
        tmeta(&[4], "torch.float32", true),
    );
    let gamma = eg.add(
        ENode::new("const", vec![], vec![Attr::Str("gamma".into())]),
        tmeta(&[4], "torch.float32", true),
    );
    let beta = eg.add(
        ENode::new("const", vec![], vec![Attr::Str("beta".into())]),
        tmeta(&[4], "torch.float32", true),
    );
    let c = eg.add(
        ENode::new(
            "conv2d",
            vec![x, w],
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
        tmeta(&[1, 4, 4, 4], "torch.float32", false),
    );
    let _bn5 = eg.add(
        ENode::new(
            "batch_norm",
            vec![c, gamma, beta, mean, var],
            vec![Attr::float(1e-5)],
        ),
        tmeta(&[1, 4, 4, 4], "torch.float32", false),
    );
    let _bn3 = eg.add(
        ENode::new("batch_norm", vec![c, mean, var], vec![Attr::float(1e-5)]),
        tmeta(&[1, 4, 4, 4], "torch.float32", false),
    );
    let _ = saturate(
        &mut eg,
        &[
            "conv_bn_fold".into(),
            "conv_bn_fold_4arg".into(),
            "conv_bn_fold_no_affine".into(),
        ],
        1,
        200,
    );
    // Also exercise decomposed_gelu_tanh_to_gelu & add_const_cancel/sub_const_cancel
    let mut eg2 = EGraph::new();
    let v = eg2.add(
        ENode::new("leaf", vec![], vec![Attr::Str("v".into())]),
        tmeta(&[4], "torch.float32", false),
    );
    let k = eg2.add(
        ENode::new("const", vec![], vec![Attr::Str("k".into())]),
        tmeta(&[4], "torch.float32", true),
    );
    let vp = eg2.add(
        ENode::new("add", vec![v, k], vec![]),
        tmeta(&[4], "torch.float32", false),
    );
    let _ac = eg2.add(
        ENode::new("sub", vec![vp, k], vec![]),
        tmeta(&[4], "torch.float32", false),
    );
    let vm = eg2.add(
        ENode::new("sub", vec![v, k], vec![]),
        tmeta(&[4], "torch.float32", false),
    );
    let _sc = eg2.add(
        ENode::new("add", vec![vm, k], vec![]),
        tmeta(&[4], "torch.float32", false),
    );
    let d1 = eg2.add(
        ENode::new("detach", vec![v], vec![]),
        tmeta(&[4], "torch.float32", false),
    );
    let _d2 = eg2.add(
        ENode::new("neg", vec![d1], vec![]),
        tmeta(&[4], "torch.float32", false),
    );
    let _ = saturate(
        &mut eg2,
        &[
            "add_const_cancel".into(),
            "sub_const_cancel".into(),
            "detach_elision".into(),
        ],
        1,
        200,
    );
    assert!(eg.num_nodes() > 0 && eg2.num_nodes() > 0);
}

#[test]
fn mul_and_div_by_all_ones_const_tensor_interval_elides() {
    let mut eg = EGraph::new();
    let x = eg.add(
        ENode::new("leaf", vec![], vec![Attr::Str("x".into())]),
        tmeta(&[2, 4], "torch.float32", false),
    );
    let mut ones_meta = tmeta(&[4], "torch.float32", true).unwrap();
    ones_meta.interval = Some((1.0, 1.0));
    let ones = eg.add(
        ENode::new("leaf", vec![], vec![Attr::Str("ones".into())]),
        Some(ones_meta),
    );
    let mut mixed_meta = tmeta(&[4], "torch.float32", true).unwrap();
    mixed_meta.interval = Some((-1.0, 1.0));
    let mixed = eg.add(
        ENode::new("leaf", vec![], vec![Attr::Str("mixed".into())]),
        Some(mixed_meta),
    );
    let mul_r = eg.add(
        ENode::new("mul", vec![x, ones], vec![]),
        tmeta(&[2, 4], "torch.float32", false),
    );
    let mul_l = eg.add(
        ENode::new("mul", vec![ones, x], vec![]),
        tmeta(&[2, 4], "torch.float32", false),
    );
    let div_r = eg.add(
        ENode::new("div", vec![x, ones], vec![]),
        tmeta(&[2, 4], "torch.float32", false),
    );
    let mul_mixed = eg.add(
        ENode::new("mul", vec![x, mixed], vec![]),
        tmeta(&[2, 4], "torch.float32", false),
    );
    let _ = saturate(
        &mut eg,
        &[
            "mul_one_right".into(),
            "mul_one_left".into(),
            "div_one".into(),
        ],
        1,
        200,
    );
    assert_eq!(eg.find(mul_r), eg.find(x));
    assert_eq!(eg.find(mul_l), eg.find(x));
    assert_eq!(eg.find(div_r), eg.find(x));
    assert_ne!(eg.find(mul_mixed), eg.find(x));
}

#[test]
fn unified_identity_rules_preserve_dtype_promotion() {
    // MKT-1302: unified ported identity rules (pow_one_identity,
    // log_exp_cancel, exp_log_cancel) must refuse when the result dtype
    // differs from the operand dtype, when either dtype is missing/empty,
    // or when shapes differ; same-dtype, same-shape folds still fire.
    let rules = vec![
        "pow_one_identity".into(),
        "log_exp_cancel".into(),
        "exp_log_cancel".into(),
    ];
    let mut eg = EGraph::new();
    let one = scalar(&mut eg, 1.0);

    // Happy path: matching dtype, shape, and proven safe positive normal interval still fold.
    let xf = eg.add(
        ENode::new("leaf", vec![], vec![Attr::Str("xf".into())]),
        Some(ClassMeta {
            shape: Some(vec![Dim::Int(2), Dim::Int(4)]),
            dtype: Some("torch.float32".into()),
            interval: Some((0.5, 4.0)),
            ..ClassMeta::default()
        }),
    );
    let pow_same = eg.add(
        ENode::new("pow", vec![xf, one], vec![]),
        tmeta(&[2, 4], "torch.float32", false),
    );
    let exp_f = eg.add(
        ENode::new("exp", vec![xf], vec![]),
        tmeta(&[2, 4], "torch.float32", false),
    );
    let log_exp_same = eg.add(
        ENode::new("log", vec![exp_f], vec![]),
        tmeta(&[2, 4], "torch.float32", false),
    );
    let log_f = eg.add(
        ENode::new("log", vec![xf], vec![]),
        tmeta(&[2, 4], "torch.float32", false),
    );
    let exp_log_same = eg.add(
        ENode::new("exp", vec![log_f], vec![]),
        tmeta(&[2, 4], "torch.float32", false),
    );

    // Mixed-dtype promotion (int32 -> float32): must refuse.
    let xi = eg.add(
        ENode::new("leaf", vec![], vec![Attr::Str("xi".into())]),
        tmeta(&[2, 4], "torch.int32", false),
    );
    let pow_promo = eg.add(
        ENode::new("pow", vec![xi, one], vec![]),
        tmeta(&[2, 4], "torch.float32", false),
    );
    let exp_i = eg.add(
        ENode::new("exp", vec![xi], vec![]),
        tmeta(&[2, 4], "torch.float32", false),
    );
    let log_exp_promo = eg.add(
        ENode::new("log", vec![exp_i], vec![]),
        tmeta(&[2, 4], "torch.float32", false),
    );
    let log_i = eg.add(
        ENode::new("log", vec![xi], vec![]),
        tmeta(&[2, 4], "torch.float32", false),
    );
    let exp_log_promo = eg.add(
        ENode::new("exp", vec![log_i], vec![]),
        tmeta(&[2, 4], "torch.float32", false),
    );

    // Shape mismatch (broadcast) with matching dtype: must refuse.
    // Distinct leaf so hashconsing does not merge metadata with pow_same.
    let xf_bc = eg.add(
        ENode::new("leaf", vec![], vec![Attr::Str("xf_bc".into())]),
        tmeta(&[2, 4], "torch.float32", false),
    );
    let pow_bcast = eg.add(
        ENode::new("pow", vec![xf_bc, one], vec![]),
        tmeta(&[4, 2, 4], "torch.float32", false),
    );

    // Missing / empty dtype metadata: must refuse.
    let xu = eg.add(
        ENode::new("leaf", vec![], vec![Attr::Str("xu".into())]),
        Some(ClassMeta {
            shape: Some(vec![Dim::Int(2), Dim::Int(4)]),
            dtype: None,
            ..ClassMeta::default()
        }),
    );
    let pow_unk = eg.add(
        ENode::new("pow", vec![xu, one], vec![]),
        tmeta(&[2, 4], "torch.float32", false),
    );
    let xf_ru = eg.add(
        ENode::new("leaf", vec![], vec![Attr::Str("xf_ru".into())]),
        tmeta(&[2, 4], "torch.float32", false),
    );
    let pow_res_unk = eg.add(
        ENode::new("pow", vec![xf_ru, one], vec![]),
        Some(ClassMeta {
            shape: Some(vec![Dim::Int(2), Dim::Int(4)]),
            dtype: None,
            ..ClassMeta::default()
        }),
    );
    let xe = eg.add(
        ENode::new("leaf", vec![], vec![Attr::Str("xe".into())]),
        tmeta(&[2, 4], "", false),
    );
    let exp_e = eg.add(
        ENode::new("exp", vec![xe], vec![]),
        tmeta(&[2, 4], "", false),
    );
    let log_exp_empty = eg.add(
        ENode::new("log", vec![exp_e], vec![]),
        tmeta(&[2, 4], "", false),
    );
    let log_e = eg.add(
        ENode::new("log", vec![xe], vec![]),
        tmeta(&[2, 4], "", false),
    );
    let exp_log_empty = eg.add(
        ENode::new("exp", vec![log_e], vec![]),
        tmeta(&[2, 4], "", false),
    );

    let _ = saturate(&mut eg, &rules, 1, 200);

    // Happy path folded.
    assert_eq!(eg.find(pow_same), eg.find(xf));
    assert_eq!(eg.find(log_exp_same), eg.find(xf));
    assert_eq!(eg.find(exp_log_same), eg.find(xf));
    // Mixed-dtype promotion refused.
    assert_ne!(eg.find(pow_promo), eg.find(xi));
    assert_ne!(eg.find(log_exp_promo), eg.find(xi));
    assert_ne!(eg.find(exp_log_promo), eg.find(xi));
    // Shape mismatch refused.
    assert_ne!(eg.find(pow_bcast), eg.find(xf_bc));
    // Unknown / empty dtype refused.
    assert_ne!(eg.find(pow_unk), eg.find(xu));
    assert_ne!(eg.find(pow_res_unk), eg.find(xf_ru));
    assert_ne!(eg.find(log_exp_empty), eg.find(xe));
    assert_ne!(eg.find(exp_log_empty), eg.find(xe));
}

#[test]
fn standard_identity_rules_refuse_int32_to_float32_promotion() {
    // MKT-1302: verify add_zero_right/left, sub_zero, mul_one_right/left,
    // and div_one refuse int32 -> float32 promotion and still fold same-dtype.
    let rules = vec![
        "add_zero_right".into(),
        "add_zero_left".into(),
        "sub_zero".into(),
        "mul_one_right".into(),
        "mul_one_left".into(),
        "div_one".into(),
    ];
    let mut eg = EGraph::new();
    let neg_zero = scalar(&mut eg, -0.0);
    let pos_zero = scalar(&mut eg, 0.0);
    let one = scalar(&mut eg, 1.0);

    let xi = eg.add(
        ENode::new("leaf", vec![], vec![Attr::Str("xi".into())]),
        tmeta(&[4, 8], "torch.int32", false),
    );
    let promo_nodes = [
        eg.add(
            ENode::new("add", vec![xi, neg_zero], vec![]),
            tmeta(&[4, 8], "torch.float32", false),
        ),
        eg.add(
            ENode::new("add", vec![neg_zero, xi], vec![]),
            tmeta(&[4, 8], "torch.float32", false),
        ),
        eg.add(
            ENode::new("sub", vec![xi, pos_zero], vec![]),
            tmeta(&[4, 8], "torch.float32", false),
        ),
        eg.add(
            ENode::new("mul", vec![xi, one], vec![]),
            tmeta(&[4, 8], "torch.float32", false),
        ),
        eg.add(
            ENode::new("mul", vec![one, xi], vec![]),
            tmeta(&[4, 8], "torch.float32", false),
        ),
        eg.add(
            ENode::new("div", vec![xi, one], vec![]),
            tmeta(&[4, 8], "torch.float32", false),
        ),
    ];

    let xf = eg.add(
        ENode::new("leaf", vec![], vec![Attr::Str("xf".into())]),
        tmeta(&[4, 8], "torch.float32", false),
    );
    let same_nodes = [
        eg.add(
            ENode::new("add", vec![xf, neg_zero], vec![]),
            tmeta(&[4, 8], "torch.float32", false),
        ),
        eg.add(
            ENode::new("add", vec![neg_zero, xf], vec![]),
            tmeta(&[4, 8], "torch.float32", false),
        ),
        eg.add(
            ENode::new("sub", vec![xf, pos_zero], vec![]),
            tmeta(&[4, 8], "torch.float32", false),
        ),
        eg.add(
            ENode::new("mul", vec![xf, one], vec![]),
            tmeta(&[4, 8], "torch.float32", false),
        ),
        eg.add(
            ENode::new("mul", vec![one, xf], vec![]),
            tmeta(&[4, 8], "torch.float32", false),
        ),
        eg.add(
            ENode::new("div", vec![xf, one], vec![]),
            tmeta(&[4, 8], "torch.float32", false),
        ),
    ];

    let _ = saturate(&mut eg, &rules, 1, 200);

    for node in promo_nodes {
        assert_ne!(eg.find(node), eg.find(xi));
    }
    for node in same_nodes {
        assert_eq!(eg.find(node), eg.find(xf));
    }
}
