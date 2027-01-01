//! Symbolic lazy weight algebra for unified e-graph passes (MKT-1801).
//!
//! Passes that synthesize new weights (horizontal linear/conv concatenation,
//! affine norm folding, SVD/block-diagonal factorization, reshaping,
//! transposing, matrix multiplication, elementwise arithmetic, negation, dtype
//! casts, and per-channel INT8 quantization) emit symbolic weight e-nodes
//! (all 23 ops in `SYMBOLIC_WEIGHT_OPS`) instead of eagerly allocating tensors
//! during equality saturation.
//!
//! This module validates and propagates exact `shape`, `dtype`, `is_const`,
//! `conflict`, and `error_bound` metadata for every symbolic weight op,
//! mirroring `src/markat/egraph/lazy_weights.py`.

use crate::egraph::{ClassMeta, Dim, ENode};

/// All symbolic weight expression operator names.
pub const SYMBOLIC_WEIGHT_OPS: &[&str] = &[
    "w_ref",
    "w_cat",
    "w_scale",
    "w_bias_shift",
    "w_fold_bn",
    "w_svd_u",
    "w_svd_v",
    "w_block_diag",
    "w_reshape",
    "w_transpose",
    "w_matmul",
    "w_add",
    "w_sub",
    "w_mul",
    "w_div",
    "w_neg",
    "w_cast_fp16",
    "w_cast_bf16",
    "w_quant_int8",
    "w_quant_int8_scale",
    "w_dw_slice",
    "w_conv_pad_sum",
    "w_conv_add_identity",
];

/// Return `true` when `op` is a symbolic lazy weight operator.
pub fn is_symbolic_weight_op(op: &str) -> bool {
    SYMBOLIC_WEIGHT_OPS.contains(&op)
}

fn dtype_join_key(tag: &str) -> &str {
    tag.strip_prefix("torch.").unwrap_or(tag)
}

fn join_dtypes(metas: &[Option<&ClassMeta>]) -> (Option<String>, Option<String>) {
    let mut first_dtype: Option<String> = None;
    for meta in metas.iter().flatten() {
        if let Some(ref dt) = meta.dtype {
            if let Some(ref first) = first_dtype {
                if dtype_join_key(first) != dtype_join_key(dt) {
                    let conflict = format!("dtype conflict: {first} vs {dt}");
                    return (first_dtype, Some(conflict));
                }
            } else {
                first_dtype = Some(dt.clone());
            }
        }
    }
    (first_dtype, None)
}

fn inherit_conflict(metas: &[Option<&ClassMeta>]) -> Option<String> {
    let mut shape_conflict: Option<String> = None;
    for meta in metas.iter().flatten() {
        if let Some(ref reason) = meta.conflict {
            if reason.starts_with("dtype conflict:") {
                return Some(reason.clone());
            }
            if shape_conflict.is_none() {
                shape_conflict = Some(reason.clone());
            }
        }
    }
    shape_conflict
}

fn max_error_bound(metas: &[Option<&ClassMeta>]) -> f64 {
    let mut acc: f64 = 0.0;
    for meta in metas.iter().flatten() {
        if let Some(err) = meta.error_bound {
            if err.is_nan() || acc.is_nan() {
                return f64::NAN;
            }
            acc = acc.max(err);
        }
    }
    acc
}

fn all_const(metas: &[Option<&ClassMeta>]) -> bool {
    !metas.is_empty() && metas.iter().all(|m| m.is_some_and(|meta| meta.is_const))
}

fn is_broadcastable(small: &[Dim], target: &[Dim]) -> bool {
    if small.len() > target.len() {
        return false;
    }
    let offset = target.len() - small.len();
    for (s_dim, t_dim) in small.iter().zip(&target[offset..]) {
        if matches!(s_dim, Dim::Int(1)) {
            continue;
        }
        if s_dim != t_dim {
            return false;
        }
    }
    true
}

fn set_conflict(meta: &mut ClassMeta, reason: String) {
    let is_dtype = reason.starts_with("dtype conflict:");
    match &meta.conflict {
        Some(existing) if existing.starts_with("dtype conflict:") => {}
        Some(_) if is_dtype => meta.conflict = Some(reason),
        Some(_) => {}
        None => meta.conflict = Some(reason),
    }
}

fn propagate_w_cat(node: &ENode, child_metas: &[Option<&ClassMeta>], out: &mut ClassMeta) {
    if child_metas.is_empty() {
        set_conflict(
            out,
            "shape conflict: w_cat requires at least 1 operand".to_string(),
        );
        return;
    }
    let Some(raw_axis) = node.attrs.first().and_then(|a| a.as_int()) else {
        set_conflict(
            out,
            "shape conflict: w_cat missing integer axis".to_string(),
        );
        return;
    };
    let mut shapes: Vec<&Vec<Dim>> = Vec::with_capacity(child_metas.len());
    for cm in child_metas {
        let Some(sh) = cm.and_then(|m| m.shape.as_ref()) else {
            return;
        };
        shapes.push(sh);
    }
    let ndim = shapes[0].len();
    if ndim == 0 {
        set_conflict(
            out,
            "shape conflict: w_cat cannot concatenate 0-D tensors".to_string(),
        );
        return;
    }
    let norm_axis = if raw_axis < 0 {
        raw_axis + ndim as i64
    } else {
        raw_axis
    };
    if norm_axis < 0 || norm_axis >= ndim as i64 {
        set_conflict(
            out,
            format!("shape conflict: w_cat axis {raw_axis} out of range for {ndim}D tensor"),
        );
        return;
    }
    let axis = norm_axis as usize;
    let mut concat_dim: i64 = 0;
    let mut symbolic_concat = false;
    for (idx, sh) in shapes.iter().enumerate() {
        if sh.len() != ndim {
            set_conflict(
                out,
                format!(
                    "shape conflict: w_cat rank mismatch ({} vs {})",
                    ndim,
                    sh.len()
                ),
            );
            return;
        }
        for (d, (a, b)) in shapes[0].iter().zip(sh.iter()).enumerate() {
            if d == axis {
                continue;
            }
            if a != b {
                set_conflict(
                    out,
                    format!("shape conflict: w_cat dim {d} mismatch at arg {idx}"),
                );
                return;
            }
        }
        match &sh[axis] {
            Dim::Int(v) => {
                if let Some(sum) = concat_dim.checked_add(*v) {
                    concat_dim = sum;
                } else {
                    set_conflict(out, "shape conflict: w_cat dim overflow".to_string());
                    return;
                }
            }
            Dim::Other(_) => {
                symbolic_concat = true;
            }
        }
    }
    if symbolic_concat && shapes.len() > 1 {
        set_conflict(
            out,
            "shape conflict: w_cat cannot sum symbolic concat dimensions".to_string(),
        );
        return;
    }
    let mut result_shape = shapes[0].clone();
    if !symbolic_concat {
        result_shape[axis] = Dim::Int(concat_dim);
    }
    out.shape = Some(result_shape);
}

fn propagate_w_scale(child_metas: &[Option<&ClassMeta>], out: &mut ClassMeta) {
    if child_metas.len() != 2 {
        set_conflict(
            out,
            "shape conflict: w_scale requires 2 operands".to_string(),
        );
        return;
    }
    let Some(w_meta) = child_metas[0] else {
        return;
    };
    out.dtype = w_meta.dtype.clone();
    if let Some(ref w_shape) = w_meta.shape {
        out.shape = Some(w_shape.clone());
        if let Some(s_shape) = child_metas[1].and_then(|m| m.shape.as_ref()) {
            if !is_broadcastable(s_shape, w_shape) {
                set_conflict(
                    out,
                    "shape conflict: w_scale scale is not broadcastable to weight".to_string(),
                );
            }
        }
    }
}

fn propagate_w_bias_shift(child_metas: &[Option<&ClassMeta>], out: &mut ClassMeta) {
    if child_metas.len() != 2 {
        set_conflict(
            out,
            "shape conflict: w_bias_shift requires 2 operands".to_string(),
        );
        return;
    }
    let b_err = child_metas[0].and_then(|m| m.error_bound).unwrap_or(0.0);
    let d_err = child_metas[1].and_then(|m| m.error_bound).unwrap_or(0.0);
    out.error_bound = Some(b_err + d_err);
    if let Some(b_shape) = child_metas[0].and_then(|m| m.shape.as_ref()) {
        out.shape = Some(b_shape.clone());
        if let Some(d_shape) = child_metas[1].and_then(|m| m.shape.as_ref()) {
            if !is_broadcastable(d_shape, b_shape) {
                set_conflict(
                    out,
                    "shape conflict: w_bias_shift delta is not broadcastable to bias".to_string(),
                );
            }
        }
    }
}

fn propagate_w_fold_bn(node: &ENode, child_metas: &[Option<&ClassMeta>], out: &mut ClassMeta) {
    if child_metas.len() != 3 {
        set_conflict(
            out,
            "shape conflict: w_fold_bn requires 3 operands (w, gamma, var)".to_string(),
        );
        return;
    }
    if let Some(w_meta) = child_metas[0] {
        out.dtype = w_meta.dtype.clone();
    }
    let raw_axis = match node.attrs.get(1) {
        Some(attr) => match attr.as_int() {
            Some(v) => v,
            None => {
                set_conflict(
                    out,
                    "shape conflict: w_fold_bn channel_axis must be an integer".to_string(),
                );
                return;
            }
        },
        None => 0,
    };
    let Some(w_meta) = child_metas[0] else {
        return;
    };
    let Some(ref w_shape) = w_meta.shape else {
        return;
    };
    if w_shape.is_empty() {
        set_conflict(
            out,
            "shape conflict: w_fold_bn weight must be at least 1D".to_string(),
        );
        return;
    }
    let ndim = w_shape.len() as i64;
    let norm_axis = if raw_axis < 0 {
        raw_axis + ndim
    } else {
        raw_axis
    };
    if norm_axis < 0 || norm_axis >= ndim {
        set_conflict(
            out,
            format!(
                "shape conflict: w_fold_bn channel_axis {raw_axis} out of range for {ndim}D tensor"
            ),
        );
        return;
    }
    let channel_axis = norm_axis as usize;
    out.shape = Some(w_shape.clone());
    let out_c = &w_shape[channel_axis];
    for (name, param_meta) in [("gamma", child_metas[1]), ("var", child_metas[2])] {
        if let Some(p_shape) = param_meta.and_then(|m| m.shape.as_ref()) {
            let ok = p_shape.is_empty()
                || (p_shape.len() == 1 && (p_shape[0] == Dim::Int(1) || &p_shape[0] == out_c));
            if !ok {
                set_conflict(
                    out,
                    format!(
                        "shape conflict: w_fold_bn {name} shape incompatible with out_channels"
                    ),
                );
                return;
            }
        }
    }
}

fn propagate_w_svd(node: &ENode, child_metas: &[Option<&ClassMeta>], out: &mut ClassMeta) {
    if child_metas.len() != 1 {
        set_conflict(
            out,
            format!("shape conflict: {} requires 1 operand", node.op),
        );
        return;
    }
    let Some(rank) = node.attrs.first().and_then(|a| a.as_int()) else {
        set_conflict(
            out,
            format!("shape conflict: {} missing integer rank", node.op),
        );
        return;
    };
    if rank <= 0 {
        set_conflict(
            out,
            format!(
                "shape conflict: {} rank must be positive, got {rank}",
                node.op
            ),
        );
        return;
    }
    let base_err = child_metas[0].and_then(|m| m.error_bound).unwrap_or(0.0);
    let svd_err = node.attrs.get(1).and_then(|a| a.as_float()).unwrap_or(0.0);
    out.error_bound = Some(base_err + svd_err);

    let Some(w_shape) = child_metas[0].and_then(|m| m.shape.as_ref()) else {
        return;
    };
    if w_shape.len() != 2 {
        set_conflict(
            out,
            format!(
                "shape conflict: {} requires 2D weight, got {}D",
                node.op,
                w_shape.len()
            ),
        );
        return;
    }
    if let (Dim::Int(m), Dim::Int(n)) = (&w_shape[0], &w_shape[1]) {
        if rank > (*m).min(*n) {
            set_conflict(
                out,
                format!(
                    "shape conflict: {} rank {rank} exceeds min({m}, {n})",
                    node.op
                ),
            );
            return;
        }
    }
    out.shape = Some(if node.op == "w_svd_u" {
        vec![w_shape[0].clone(), Dim::Int(rank)]
    } else {
        vec![Dim::Int(rank), w_shape[1].clone()]
    });
}

fn propagate_w_block_diag(child_metas: &[Option<&ClassMeta>], out: &mut ClassMeta) {
    if child_metas.is_empty() {
        set_conflict(
            out,
            "shape conflict: w_block_diag requires at least 1 operand".to_string(),
        );
        return;
    }
    let mut total_m: i64 = 0;
    let mut total_n: i64 = 0;
    for (idx, cm) in child_metas.iter().enumerate() {
        let Some(sh) = cm.and_then(|m| m.shape.as_ref()) else {
            return;
        };
        if sh.len() != 2 {
            set_conflict(
                out,
                format!(
                    "shape conflict: w_block_diag arg {idx} must be 2D, got {}D",
                    sh.len()
                ),
            );
            return;
        }
        match (&sh[0], &sh[1]) {
            (Dim::Int(m), Dim::Int(n)) => {
                total_m = match total_m.checked_add(*m) {
                    Some(v) => v,
                    None => {
                        set_conflict(out, "shape conflict: w_block_diag row overflow".to_string());
                        return;
                    }
                };
                total_n = match total_n.checked_add(*n) {
                    Some(v) => v,
                    None => {
                        set_conflict(out, "shape conflict: w_block_diag col overflow".to_string());
                        return;
                    }
                };
            }
            _ => {
                set_conflict(
                    out,
                    "shape conflict: w_block_diag requires concrete 2D shapes".to_string(),
                );
                return;
            }
        }
    }
    out.shape = Some(vec![Dim::Int(total_m), Dim::Int(total_n)]);
}

fn propagate_w_reshape(node: &ENode, child_metas: &[Option<&ClassMeta>], out: &mut ClassMeta) {
    if child_metas.len() != 1 {
        set_conflict(
            out,
            "shape conflict: w_reshape requires 1 operand".to_string(),
        );
        return;
    }
    let Some(crate::egraph::Attr::Tuple(items)) = node.attrs.first() else {
        set_conflict(
            out,
            "shape conflict: w_reshape missing target shape tuple".to_string(),
        );
        return;
    };
    let mut target: Vec<Dim> = Vec::with_capacity(items.len());
    let mut neg_one_idx: Option<usize> = None;
    let mut concrete_target_numel: i64 = 1;
    let mut all_concrete = true;
    for (idx, item) in items.iter().enumerate() {
        match item {
            crate::egraph::Attr::Int(v) => {
                if *v == -1 {
                    if neg_one_idx.is_some() {
                        set_conflict(
                            out,
                            "shape conflict: w_reshape allows at most one -1 dim".to_string(),
                        );
                        return;
                    }
                    neg_one_idx = Some(idx);
                    target.push(Dim::Int(-1));
                } else if *v < 0 {
                    set_conflict(
                        out,
                        format!("shape conflict: w_reshape invalid negative dim {v}"),
                    );
                    return;
                } else {
                    concrete_target_numel = concrete_target_numel.saturating_mul(*v);
                    target.push(Dim::Int(*v));
                }
            }
            crate::egraph::Attr::Str(s) => {
                all_concrete = false;
                target.push(Dim::Other(s.clone()));
            }
            _ => {
                set_conflict(
                    out,
                    "shape conflict: w_reshape invalid shape element".to_string(),
                );
                return;
            }
        }
    }
    if let Some(in_shape) = child_metas[0].and_then(|m| m.shape.as_ref()) {
        let mut in_numel: i64 = 1;
        let mut in_concrete = true;
        for dim in in_shape {
            match dim {
                Dim::Int(v) => in_numel = in_numel.saturating_mul(*v),
                Dim::Other(_) => {
                    in_concrete = false;
                    break;
                }
            }
        }
        if in_concrete && all_concrete {
            if let Some(idx) = neg_one_idx {
                if concrete_target_numel == 0 || in_numel % concrete_target_numel != 0 {
                    set_conflict(
                        out,
                        format!("shape conflict: w_reshape cannot infer -1 for numel {in_numel}"),
                    );
                    return;
                }
                target[idx] = Dim::Int(in_numel / concrete_target_numel);
            } else if in_numel != concrete_target_numel {
                set_conflict(
                    out,
                    format!(
                        "shape conflict: w_reshape numel mismatch ({in_numel} vs {concrete_target_numel})"
                    ),
                );
                return;
            }
        }
    }
    out.shape = Some(target);
}

fn broadcast_shape(a: &[Dim], b: &[Dim]) -> Option<Vec<Dim>> {
    let rank = a.len().max(b.len());
    let mut out = Vec::with_capacity(rank);
    let a_off = rank - a.len();
    let b_off = rank - b.len();
    for i in 0..rank {
        let da = if i >= a_off {
            Some(&a[i - a_off])
        } else {
            None
        };
        let db = if i >= b_off {
            Some(&b[i - b_off])
        } else {
            None
        };
        match (da, db) {
            (Some(x), Some(y)) if x == y => out.push(x.clone()),
            (Some(Dim::Int(1)), Some(y)) => out.push(y.clone()),
            (Some(x), Some(Dim::Int(1))) => out.push(x.clone()),
            (Some(x), None) => out.push(x.clone()),
            (None, Some(y)) => out.push(y.clone()),
            _ => return None,
        }
    }
    Some(out)
}

fn propagate_w_binary(node: &ENode, child_metas: &[Option<&ClassMeta>], out: &mut ClassMeta) {
    if child_metas.len() != 2 {
        set_conflict(
            out,
            format!("shape conflict: {} requires 2 operands", node.op),
        );
        return;
    }
    if let (Some(a), Some(b)) = (
        child_metas[0].and_then(|m| m.shape.as_ref()),
        child_metas[1].and_then(|m| m.shape.as_ref()),
    ) {
        match broadcast_shape(a, b) {
            Some(sh) => out.shape = Some(sh),
            None => set_conflict(
                out,
                format!("shape conflict: {} operands are not broadcastable", node.op),
            ),
        }
    }
}

fn propagate_w_neg(child_metas: &[Option<&ClassMeta>], out: &mut ClassMeta) {
    if child_metas.len() != 1 {
        set_conflict(out, "shape conflict: w_neg requires 1 operand".to_string());
        return;
    }
    if let Some(w_meta) = child_metas[0] {
        out.dtype = w_meta.dtype.clone();
        out.shape = w_meta.shape.clone();
    }
}

fn propagate_w_cast(
    op: &str,
    target_dtype: &str,
    child_metas: &[Option<&ClassMeta>],
    out: &mut ClassMeta,
) {
    if child_metas.len() != 1 {
        set_conflict(out, format!("shape conflict: {op} requires 1 operand"));
        return;
    }
    out.dtype = Some(target_dtype.to_string());
    if let Some(w_meta) = child_metas[0] {
        out.shape = w_meta.shape.clone();
    }
}

fn propagate_w_transpose(node: &ENode, child_metas: &[Option<&ClassMeta>], out: &mut ClassMeta) {
    if child_metas.len() != 1 {
        set_conflict(
            out,
            "shape conflict: w_transpose requires 1 operand".to_string(),
        );
        return;
    }
    let Some(w_meta) = child_metas[0] else {
        return;
    };
    out.dtype = w_meta.dtype.clone();
    let Some(ref w_shape) = w_meta.shape else {
        return;
    };
    let ndim = w_shape.len();
    if let Some(attr) = node.attrs.first() {
        let crate::egraph::Attr::Tuple(items) = attr else {
            set_conflict(
                out,
                "shape conflict: w_transpose perm must be a tuple of ints".to_string(),
            );
            return;
        };
        if items.len() != ndim {
            set_conflict(
                out,
                format!(
                    "shape conflict: w_transpose perm length {} does not match rank {ndim}",
                    items.len()
                ),
            );
            return;
        }
        let mut seen = vec![false; ndim];
        let mut out_shape = Vec::with_capacity(ndim);
        for item in items {
            let crate::egraph::Attr::Int(raw_axis) = item else {
                set_conflict(
                    out,
                    "shape conflict: w_transpose perm elements must be ints".to_string(),
                );
                return;
            };
            let norm = if *raw_axis < 0 {
                *raw_axis + ndim as i64
            } else {
                *raw_axis
            };
            if norm < 0 || norm >= ndim as i64 {
                set_conflict(
                    out,
                    format!(
                        "shape conflict: w_transpose axis {raw_axis} out of range for {ndim}D tensor"
                    ),
                );
                return;
            }
            let idx = norm as usize;
            if seen[idx] {
                set_conflict(
                    out,
                    format!("shape conflict: w_transpose duplicate axis {idx}"),
                );
                return;
            }
            seen[idx] = true;
            out_shape.push(w_shape[idx].clone());
        }
        out.shape = Some(out_shape);
    } else {
        if ndim < 2 {
            set_conflict(
                out,
                format!("shape conflict: w_transpose requires at least 2D tensor, got {ndim}D"),
            );
            return;
        }
        let mut out_shape = w_shape.clone();
        out_shape.swap(ndim - 2, ndim - 1);
        out.shape = Some(out_shape);
    }
}

fn propagate_w_matmul(child_metas: &[Option<&ClassMeta>], out: &mut ClassMeta) {
    if child_metas.len() != 2 {
        set_conflict(
            out,
            "shape conflict: w_matmul requires 2 operands".to_string(),
        );
        return;
    }
    let (Some(a), Some(b)) = (
        child_metas[0].and_then(|m| m.shape.as_ref()),
        child_metas[1].and_then(|m| m.shape.as_ref()),
    ) else {
        return;
    };
    if a.is_empty() || b.is_empty() {
        set_conflict(
            out,
            "shape conflict: w_matmul requires at least 1D operands".to_string(),
        );
        return;
    }
    match (a.len(), b.len()) {
        (1, 1) => {
            if a[0] != b[0] {
                set_conflict(
                    out,
                    "shape conflict: w_matmul inner dimension mismatch".to_string(),
                );
                return;
            }
            out.shape = Some(Vec::new());
        }
        (1, nb) => {
            if a[0] != b[nb - 2] {
                set_conflict(
                    out,
                    "shape conflict: w_matmul inner dimension mismatch".to_string(),
                );
                return;
            }
            let mut sh = b[..nb - 2].to_vec();
            sh.push(b[nb - 1].clone());
            out.shape = Some(sh);
        }
        (na, 1) => {
            if a[na - 1] != b[0] {
                set_conflict(
                    out,
                    "shape conflict: w_matmul inner dimension mismatch".to_string(),
                );
                return;
            }
            let mut sh = a[..na - 2].to_vec();
            sh.push(a[na - 2].clone());
            out.shape = Some(sh);
        }
        (na, nb) => {
            if a[na - 1] != b[nb - 2] {
                set_conflict(
                    out,
                    "shape conflict: w_matmul inner dimension mismatch".to_string(),
                );
                return;
            }
            match broadcast_shape(&a[..na - 2], &b[..nb - 2]) {
                Some(mut batch) => {
                    batch.push(a[na - 2].clone());
                    batch.push(b[nb - 1].clone());
                    out.shape = Some(batch);
                }
                None => set_conflict(
                    out,
                    "shape conflict: w_matmul batch dimensions are not broadcastable".to_string(),
                ),
            }
        }
    }
}

fn propagate_w_quant_int8(node: &ENode, child_metas: &[Option<&ClassMeta>], out: &mut ClassMeta) {
    if child_metas.len() != 1 {
        set_conflict(
            out,
            format!("shape conflict: {} requires 1 operand", node.op),
        );
        return;
    }
    let is_scale = node.op == "w_quant_int8_scale";
    out.dtype = Some(if is_scale {
        "torch.float32".to_string()
    } else {
        "torch.int8".to_string()
    });
    let raw_axis = match node.attrs.first() {
        Some(attr) => match attr.as_int() {
            Some(v) => v,
            None => {
                set_conflict(
                    out,
                    format!("shape conflict: {} axis must be an integer", node.op),
                );
                return;
            }
        },
        None => 0,
    };
    let Some(w_meta) = child_metas[0] else {
        return;
    };
    if let Some(ref w_shape) = w_meta.shape {
        if w_shape.is_empty() {
            set_conflict(
                out,
                format!("shape conflict: {} weight must be at least 1D", node.op),
            );
            return;
        }
        let ndim = w_shape.len() as i64;
        let norm_axis = if raw_axis < 0 {
            raw_axis + ndim
        } else {
            raw_axis
        };
        if norm_axis < 0 || norm_axis >= ndim {
            set_conflict(
                out,
                format!(
                    "shape conflict: {} axis {raw_axis} out of range for {ndim}D tensor",
                    node.op
                ),
            );
            return;
        }
        out.shape = Some(if is_scale {
            vec![w_shape[norm_axis as usize].clone()]
        } else {
            w_shape.clone()
        });
    }
}

/// Propagate `shape`, `dtype`, `is_const`, `conflict`, and `error_bound`
/// metadata for a symbolic weight e-node from its child classes.
pub fn propagate_weight_meta(
    node: &ENode,
    child_metas: &[Option<&ClassMeta>],
    base_meta: Option<&ClassMeta>,
) -> ClassMeta {
    if node.op == "w_ref" {
        let mut out = base_meta.cloned().unwrap_or_default();
        out.is_const = true;
        if out.error_bound.is_none() {
            out.error_bound = Some(0.0);
        }
        return out;
    }

    let (dtype, dtype_conflict) = join_dtypes(child_metas);
    let inherited_conflict = inherit_conflict(child_metas);
    let mut out = ClassMeta {
        shape: None,
        dtype,
        is_const: all_const(child_metas),
        scalar_val: None,
        const_bounds: None,
        conflict: dtype_conflict.or(inherited_conflict),
        interval: None,
        contiguity: None,
        fanout: 0,
        error_bound: Some(max_error_bound(child_metas)),
    };

    fn propagate_w_dw_slice(node: &ENode, child_metas: &[Option<&ClassMeta>], out: &mut ClassMeta) {
        if child_metas.len() != 1 {
            set_conflict(
                out,
                "shape conflict: w_dw_slice requires 1 operand (w)".to_string(),
            );
            return;
        }
        if node.attrs.len() != 2 {
            set_conflict(
                out,
                "shape conflict: w_dw_slice requires (m_idx, mult) attrs".to_string(),
            );
            return;
        }
        let (Some(m_idx), Some(mult)) = (node.attrs[0].as_int(), node.attrs[1].as_int()) else {
            set_conflict(
                out,
                "shape conflict: w_dw_slice attrs must be integers".to_string(),
            );
            return;
        };
        if mult < 2 || m_idx < 0 || m_idx >= mult {
            set_conflict(
                out,
                "shape conflict: w_dw_slice invalid (m_idx, mult)".to_string(),
            );
            return;
        }
        if let Some(w_meta) = child_metas[0] {
            if let Some(ref shape) = w_meta.shape {
                if shape.len() != 1 && shape.len() != 4 {
                    set_conflict(
                        out,
                        "shape conflict: w_dw_slice expects 1D or 4D weight".to_string(),
                    );
                    return;
                }
                let Some(Dim::Int(dim0)) = shape.first() else {
                    set_conflict(
                        out,
                        "shape conflict: w_dw_slice requires concrete dim 0".to_string(),
                    );
                    return;
                };
                if *dim0 <= 0 || *dim0 % mult != 0 {
                    set_conflict(
                        out,
                        "shape conflict: w_dw_slice dim 0 must be positive multiple of mult"
                            .to_string(),
                    );
                    return;
                }
                let mut next = shape.clone();
                next[0] = Dim::Int(*dim0 / mult);
                out.shape = Some(next);
            }
        }
    }

    fn propagate_w_conv_pad_sum(child_metas: &[Option<&ClassMeta>], out: &mut ClassMeta) {
        if child_metas.len() != 2 {
            set_conflict(
                out,
                "shape conflict: w_conv_pad_sum requires 2 operands (w1, w2)".to_string(),
            );
            return;
        }
        let (Some(w1), Some(w2)) = (child_metas[0], child_metas[1]) else {
            return;
        };
        let (Some(s1), Some(s2)) = (&w1.shape, &w2.shape) else {
            return;
        };
        if s1.len() != 4 || s2.len() != 4 {
            set_conflict(
                out,
                "shape conflict: w_conv_pad_sum expects 4D weights".to_string(),
            );
            return;
        }
        if s1[0] != s2[0] || s1[1] != s2[1] {
            set_conflict(
                out,
                "shape conflict: w_conv_pad_sum channel dimensions must match".to_string(),
            );
            return;
        }
        let (Some(Dim::Int(kh1)), Some(Dim::Int(kw1)), Some(Dim::Int(kh2)), Some(Dim::Int(kw2))) =
            (s1.get(2), s1.get(3), s2.get(2), s2.get(3))
        else {
            set_conflict(
                out,
                "shape conflict: w_conv_pad_sum requires concrete kernel sizes".to_string(),
            );
            return;
        };
        if *kh1 <= 0
            || *kw1 <= 0
            || *kh2 <= 0
            || *kw2 <= 0
            || kh1 % 2 == 0
            || kw1 % 2 == 0
            || kh2 % 2 == 0
            || kw2 % 2 == 0
        {
            set_conflict(
                out,
                "shape conflict: w_conv_pad_sum requires positive odd kernel sizes".to_string(),
            );
            return;
        }
        out.shape = Some(vec![
            s1[0].clone(),
            s1[1].clone(),
            Dim::Int((*kh1).max(*kh2)),
            Dim::Int((*kw1).max(*kw2)),
        ]);
    }

    fn propagate_w_conv_add_identity(
        node: &ENode,
        child_metas: &[Option<&ClassMeta>],
        out: &mut ClassMeta,
    ) {
        if child_metas.len() != 1 {
            set_conflict(
                out,
                "shape conflict: w_conv_add_identity requires 1 operand (w)".to_string(),
            );
            return;
        }
        let groups = match node.attrs.first() {
            Some(attr) => match attr.as_int() {
                Some(g) if g >= 1 => g,
                _ => {
                    set_conflict(
                        out,
                        "shape conflict: w_conv_add_identity groups must be integer >= 1"
                            .to_string(),
                    );
                    return;
                }
            },
            None => 1,
        };
        if let Some(w_meta) = child_metas[0] {
            if let Some(ref shape) = w_meta.shape {
                if shape.len() != 4 {
                    set_conflict(
                        out,
                        "shape conflict: w_conv_add_identity expects 4D weight".to_string(),
                    );
                    return;
                }
                let (
                    Some(Dim::Int(out_c)),
                    Some(Dim::Int(in_c_per_g)),
                    Some(Dim::Int(kh)),
                    Some(Dim::Int(kw)),
                ) = (shape.first(), shape.get(1), shape.get(2), shape.get(3))
                else {
                    set_conflict(
                        out,
                        "shape conflict: w_conv_add_identity requires concrete shape".to_string(),
                    );
                    return;
                };
                if *kh <= 0 || *kw <= 0 || kh % 2 == 0 || kw % 2 == 0 {
                    set_conflict(
                        out,
                        "shape conflict: w_conv_add_identity requires positive odd kernel sizes"
                            .to_string(),
                    );
                    return;
                }
                if *out_c != *in_c_per_g * groups {
                    set_conflict(
                        out,
                        "shape conflict: w_conv_add_identity requires out_c == in_c_per_g * groups"
                            .to_string(),
                    );
                    return;
                }
                out.shape = Some(shape.clone());
            }
        }
    }

    match node.op.as_str() {
        "w_cat" => propagate_w_cat(node, child_metas, &mut out),
        "w_scale" => propagate_w_scale(child_metas, &mut out),
        "w_bias_shift" => propagate_w_bias_shift(child_metas, &mut out),
        "w_fold_bn" => propagate_w_fold_bn(node, child_metas, &mut out),
        "w_svd_u" | "w_svd_v" => propagate_w_svd(node, child_metas, &mut out),
        "w_block_diag" => propagate_w_block_diag(child_metas, &mut out),
        "w_reshape" => propagate_w_reshape(node, child_metas, &mut out),
        "w_transpose" => propagate_w_transpose(node, child_metas, &mut out),
        "w_matmul" => propagate_w_matmul(child_metas, &mut out),
        "w_add" | "w_sub" | "w_mul" | "w_div" => propagate_w_binary(node, child_metas, &mut out),
        "w_neg" => propagate_w_neg(child_metas, &mut out),
        "w_cast_fp16" => propagate_w_cast("w_cast_fp16", "torch.float16", child_metas, &mut out),
        "w_cast_bf16" => propagate_w_cast("w_cast_bf16", "torch.bfloat16", child_metas, &mut out),
        "w_quant_int8" | "w_quant_int8_scale" => {
            propagate_w_quant_int8(node, child_metas, &mut out)
        }
        "w_dw_slice" => propagate_w_dw_slice(node, child_metas, &mut out),
        "w_conv_pad_sum" => propagate_w_conv_pad_sum(child_metas, &mut out),
        "w_conv_add_identity" => propagate_w_conv_add_identity(node, child_metas, &mut out),
        _ => {}
    }

    if let Some(bm) = base_meta {
        out.merge_from(bm);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::egraph::{Attr, EGraph};

    fn weight_meta(shape: Vec<i64>, dtype: &str) -> ClassMeta {
        ClassMeta {
            shape: Some(shape.into_iter().map(Dim::Int).collect()),
            dtype: Some(dtype.to_string()),
            is_const: true,
            error_bound: Some(0.0),
            ..ClassMeta::default()
        }
    }

    #[test]
    fn w_ref_and_w_cat_propagate_shape_dtype_and_error() {
        let mut eg = EGraph::default();
        let w1 = eg.add(
            ENode::new("w_ref", vec![], vec![Attr::Str("lin1.weight".into())]),
            Some(weight_meta(vec![64, 128], "torch.float32")),
        );
        let w2 = eg.add(
            ENode::new("w_ref", vec![], vec![Attr::Str("lin2.weight".into())]),
            Some(weight_meta(vec![32, 128], "torch.float32")),
        );
        let cat = eg.add(ENode::new("w_cat", vec![w1, w2], vec![Attr::Int(0)]), None);
        let meta = eg.meta(cat);
        assert_eq!(meta.shape, Some(vec![Dim::Int(96), Dim::Int(128)]));
        assert_eq!(meta.dtype.as_deref(), Some("torch.float32"));
        assert!(meta.is_const);
        assert_eq!(meta.error_bound, Some(0.0));
        assert_eq!(meta.conflict, None);
    }

    #[test]
    fn w_cat_detects_shape_and_dtype_conflicts() {
        let mut eg = EGraph::default();
        let w1 = eg.add(
            ENode::new("w_ref", vec![], vec![Attr::Str("a".into())]),
            Some(weight_meta(vec![64, 128], "torch.float32")),
        );
        let w2 = eg.add(
            ENode::new("w_ref", vec![], vec![Attr::Str("b".into())]),
            Some(weight_meta(vec![32, 64], "torch.float32")),
        );
        let bad_shape = eg.add(ENode::new("w_cat", vec![w1, w2], vec![Attr::Int(0)]), None);
        assert!(eg
            .meta(bad_shape)
            .conflict
            .as_deref()
            .is_some_and(|c| c.starts_with("shape conflict:")));

        let w3 = eg.add(
            ENode::new("w_ref", vec![], vec![Attr::Str("c".into())]),
            Some(weight_meta(vec![32, 128], "torch.float16")),
        );
        let bad_dtype = eg.add(ENode::new("w_cat", vec![w1, w3], vec![Attr::Int(0)]), None);
        assert!(eg
            .meta(bad_dtype)
            .conflict
            .as_deref()
            .is_some_and(|c| c.starts_with("dtype conflict:")));
    }

    #[test]
    fn w_svd_and_w_block_diag_and_w_reshape_propagate() {
        let mut eg = EGraph::default();
        let w = eg.add(
            ENode::new("w_ref", vec![], vec![Attr::Str("proj".into())]),
            Some(weight_meta(vec![64, 128], "torch.float32")),
        );
        let u = eg.add(
            ENode::new("w_svd_u", vec![w], vec![Attr::Int(16), Attr::float(1e-3)]),
            None,
        );
        let v = eg.add(
            ENode::new("w_svd_v", vec![w], vec![Attr::Int(16), Attr::float(1e-3)]),
            None,
        );
        assert_eq!(eg.meta(u).shape, Some(vec![Dim::Int(64), Dim::Int(16)]));
        assert_eq!(eg.meta(v).shape, Some(vec![Dim::Int(16), Dim::Int(128)]));
        assert_eq!(eg.meta(u).error_bound, Some(1e-3));

        let bd = eg.add(ENode::new("w_block_diag", vec![u, v], vec![]), None);
        assert_eq!(eg.meta(bd).shape, Some(vec![Dim::Int(80), Dim::Int(144)]));
        assert_eq!(eg.meta(bd).error_bound, Some(1e-3));

        let rs = eg.add(
            ENode::new(
                "w_reshape",
                vec![w],
                vec![Attr::Tuple(vec![Attr::Int(-1), Attr::Int(256)])],
            ),
            None,
        );
        assert_eq!(eg.meta(rs).shape, Some(vec![Dim::Int(32), Dim::Int(256)]));
    }

    #[test]
    fn w_scale_w_bias_shift_and_w_fold_bn_propagate() {
        let mut eg = EGraph::default();
        let w = eg.add(
            ENode::new("w_ref", vec![], vec![Attr::Str("conv.w".into())]),
            Some(weight_meta(vec![32, 16, 3, 3], "torch.float32")),
        );
        let s = eg.add(
            ENode::new("w_ref", vec![], vec![Attr::Str("s".into())]),
            Some(weight_meta(vec![], "torch.float32")),
        );
        let scaled = eg.add(ENode::new("w_scale", vec![w, s], vec![]), None);
        assert_eq!(
            eg.meta(scaled).shape,
            Some(vec![Dim::Int(32), Dim::Int(16), Dim::Int(3), Dim::Int(3)])
        );

        let gamma = eg.add(
            ENode::new("w_ref", vec![], vec![Attr::Str("bn.g".into())]),
            Some(weight_meta(vec![32], "torch.float32")),
        );
        let var = eg.add(
            ENode::new("w_ref", vec![], vec![Attr::Str("bn.v".into())]),
            Some(weight_meta(vec![32], "torch.float32")),
        );
        let folded = eg.add(
            ENode::new("w_fold_bn", vec![w, gamma, var], vec![Attr::float(1e-5)]),
            None,
        );
        assert_eq!(
            eg.meta(folded).shape,
            Some(vec![Dim::Int(32), Dim::Int(16), Dim::Int(3), Dim::Int(3)])
        );

        let b = eg.add(
            ENode::new("w_ref", vec![], vec![Attr::Str("b".into())]),
            Some(weight_meta(vec![32], "torch.float32")),
        );
        let d = eg.add(
            ENode::new("w_ref", vec![], vec![Attr::Str("d".into())]),
            Some(weight_meta(vec![32], "torch.float32")),
        );
        let shifted = eg.add(ENode::new("w_bias_shift", vec![b, d], vec![]), None);
        assert_eq!(eg.meta(shifted).shape, Some(vec![Dim::Int(32)]));
    }

    #[test]
    fn helpers_and_conflict_inheritance_and_error_bounds() {
        assert!(is_symbolic_weight_op("w_ref"));
        assert!(!is_symbolic_weight_op("add"));

        // dtype_join_key strips torch. prefix; None dtypes are ignored.
        let m_none = ClassMeta::default();
        let m_f32_prefixed = weight_meta(vec![2, 2], "torch.float32");
        let m_f32_plain = weight_meta(vec![2, 2], "float32");
        let (dt, dt_c) = join_dtypes(&[Some(&m_none), Some(&m_f32_prefixed), Some(&m_f32_plain)]);
        assert_eq!(dt.as_deref(), Some("torch.float32"));
        assert_eq!(dt_c, None);

        // inherit_conflict prioritizes dtype conflict over shape conflict.
        let mut m_shape_err = weight_meta(vec![2, 2], "torch.float32");
        m_shape_err.conflict = Some("shape conflict: bad".into());
        let mut m_dtype_err = weight_meta(vec![2, 2], "torch.float32");
        m_dtype_err.conflict = Some("dtype conflict: mismatch".into());
        assert_eq!(
            inherit_conflict(&[Some(&m_shape_err), Some(&m_dtype_err)]).as_deref(),
            Some("dtype conflict: mismatch")
        );
        assert_eq!(
            inherit_conflict(&[Some(&m_shape_err)]).as_deref(),
            Some("shape conflict: bad")
        );

        // max_error_bound propagates max finite and NaN.
        let mut m_err = weight_meta(vec![2], "torch.float32");
        m_err.error_bound = Some(0.25);
        assert_eq!(
            max_error_bound(&[Some(&m_f32_prefixed), Some(&m_err)]),
            0.25
        );
        let mut m_nan = weight_meta(vec![2], "torch.float32");
        m_nan.error_bound = Some(f64::NAN);
        assert!(max_error_bound(&[Some(&m_err), Some(&m_nan)]).is_nan());

        // is_broadcastable covers rank > target, unit dims, and mismatch.
        assert!(!is_broadcastable(
            &[Dim::Int(1), Dim::Int(2), Dim::Int(3)],
            &[Dim::Int(2), Dim::Int(3)]
        ));
        assert!(is_broadcastable(
            &[Dim::Int(1), Dim::Int(3)],
            &[Dim::Int(4), Dim::Int(3)]
        ));
        assert!(!is_broadcastable(
            &[Dim::Int(2), Dim::Int(3)],
            &[Dim::Int(4), Dim::Int(3)]
        ));

        // set_conflict precedence: dtype > shape, first shape wins.
        let mut cm = ClassMeta::default();
        set_conflict(&mut cm, "shape conflict: first".into());
        set_conflict(&mut cm, "shape conflict: second".into());
        assert_eq!(cm.conflict.as_deref(), Some("shape conflict: first"));
        set_conflict(&mut cm, "dtype conflict: override".into());
        set_conflict(&mut cm, "shape conflict: ignored".into());
        assert_eq!(cm.conflict.as_deref(), Some("dtype conflict: override"));
    }

    #[test]
    fn w_cat_edge_and_error_cases() {
        let m2d = weight_meta(vec![4, 8], "torch.float32");
        let m0d = weight_meta(vec![], "torch.float32");
        let m3d = weight_meta(vec![2, 4, 8], "torch.float32");
        let m_no_shape = ClassMeta {
            dtype: Some("torch.float32".into()),
            is_const: true,
            ..ClassMeta::default()
        };

        // Empty operands.
        let res =
            propagate_weight_meta(&ENode::new("w_cat", vec![], vec![Attr::Int(0)]), &[], None);
        assert!(res
            .conflict
            .as_deref()
            .is_some_and(|c| c.contains("at least 1")));

        // Missing integer axis.
        let res = propagate_weight_meta(&ENode::new("w_cat", vec![0], vec![]), &[Some(&m2d)], None);
        assert!(res
            .conflict
            .as_deref()
            .is_some_and(|c| c.contains("missing integer axis")));

        // Missing operand shape returns without setting shape.
        let res = propagate_weight_meta(
            &ENode::new("w_cat", vec![0], vec![Attr::Int(0)]),
            &[Some(&m_no_shape)],
            None,
        );
        assert_eq!(res.shape, None);

        // 0-D tensor.
        let res = propagate_weight_meta(
            &ENode::new("w_cat", vec![0], vec![Attr::Int(0)]),
            &[Some(&m0d)],
            None,
        );
        assert!(res.conflict.as_deref().is_some_and(|c| c.contains("0-D")));

        // Negative axis valid (-1) and out-of-range axis (-3, 2).
        let res = propagate_weight_meta(
            &ENode::new("w_cat", vec![0, 1], vec![Attr::Int(-1)]),
            &[Some(&m2d), Some(&m2d)],
            None,
        );
        assert_eq!(res.shape, Some(vec![Dim::Int(4), Dim::Int(16)]));
        assert_eq!(res.conflict, None);

        for bad_ax in [-3, 2] {
            let res = propagate_weight_meta(
                &ENode::new("w_cat", vec![0], vec![Attr::Int(bad_ax)]),
                &[Some(&m2d)],
                None,
            );
            assert!(res
                .conflict
                .as_deref()
                .is_some_and(|c| c.contains("out of range")));
        }

        // Rank mismatch.
        let res = propagate_weight_meta(
            &ENode::new("w_cat", vec![0, 1], vec![Attr::Int(0)]),
            &[Some(&m2d), Some(&m3d)],
            None,
        );
        assert!(res
            .conflict
            .as_deref()
            .is_some_and(|c| c.contains("rank mismatch")));

        // Dim overflow.
        let m_max = weight_meta(vec![i64::MAX, 8], "torch.float32");
        let m_one = weight_meta(vec![1, 8], "torch.float32");
        let res = propagate_weight_meta(
            &ENode::new("w_cat", vec![0, 1], vec![Attr::Int(0)]),
            &[Some(&m_max), Some(&m_one)],
            None,
        );
        assert!(res
            .conflict
            .as_deref()
            .is_some_and(|c| c.contains("overflow")));

        // Symbolic concat dim: 1 operand succeeds, >1 operands conflicts.
        let m_sym = ClassMeta {
            shape: Some(vec![Dim::Other("N".into()), Dim::Int(8)]),
            dtype: Some("torch.float32".into()),
            is_const: true,
            ..ClassMeta::default()
        };
        let res = propagate_weight_meta(
            &ENode::new("w_cat", vec![0], vec![Attr::Int(0)]),
            &[Some(&m_sym)],
            None,
        );
        assert_eq!(res.shape, Some(vec![Dim::Other("N".into()), Dim::Int(8)]));
        assert_eq!(res.conflict, None);

        let res = propagate_weight_meta(
            &ENode::new("w_cat", vec![0, 1], vec![Attr::Int(0)]),
            &[Some(&m_sym), Some(&m2d)],
            None,
        );
        assert!(res
            .conflict
            .as_deref()
            .is_some_and(|c| c.contains("symbolic concat")));
    }

    #[test]
    fn w_scale_w_bias_shift_w_fold_bn_edge_cases() {
        let w = weight_meta(vec![32, 16], "torch.float32");
        let bad_scale = weight_meta(vec![7], "torch.float32");
        let m_no_shape = ClassMeta::default();

        // w_scale arity, None child, non-broadcastable.
        let res = propagate_weight_meta(&ENode::new("w_scale", vec![0], vec![]), &[Some(&w)], None);
        assert!(res
            .conflict
            .as_deref()
            .is_some_and(|c| c.contains("requires 2")));
        let res = propagate_weight_meta(
            &ENode::new("w_scale", vec![0, 1], vec![]),
            &[None, Some(&w)],
            None,
        );
        assert_eq!(res.shape, None);
        let res = propagate_weight_meta(
            &ENode::new("w_scale", vec![0, 1], vec![]),
            &[Some(&w), Some(&bad_scale)],
            None,
        );
        assert!(res
            .conflict
            .as_deref()
            .is_some_and(|c| c.contains("not broadcastable")));

        // w_bias_shift arity and non-broadcastable delta.
        let b = weight_meta(vec![32], "torch.float32");
        let res = propagate_weight_meta(
            &ENode::new("w_bias_shift", vec![0], vec![]),
            &[Some(&b)],
            None,
        );
        assert!(res
            .conflict
            .as_deref()
            .is_some_and(|c| c.contains("requires 2")));
        let res = propagate_weight_meta(
            &ENode::new("w_bias_shift", vec![0, 1], vec![]),
            &[Some(&b), Some(&bad_scale)],
            None,
        );
        assert!(res
            .conflict
            .as_deref()
            .is_some_and(|c| c.contains("not broadcastable")));

        // w_fold_bn arity, None weight, missing shape, 0-D weight, scalar/unit/bad gamma.
        let res =
            propagate_weight_meta(&ENode::new("w_fold_bn", vec![0], vec![]), &[Some(&w)], None);
        assert!(res
            .conflict
            .as_deref()
            .is_some_and(|c| c.contains("requires 3")));
        let res = propagate_weight_meta(
            &ENode::new("w_fold_bn", vec![0, 1, 2], vec![]),
            &[None, Some(&b), Some(&b)],
            None,
        );
        assert_eq!(res.shape, None);
        let res = propagate_weight_meta(
            &ENode::new("w_fold_bn", vec![0, 1, 2], vec![]),
            &[Some(&m_no_shape), Some(&b), Some(&b)],
            None,
        );
        assert_eq!(res.shape, None);
        let m0d = weight_meta(vec![], "torch.float32");
        let res = propagate_weight_meta(
            &ENode::new("w_fold_bn", vec![0, 1, 2], vec![]),
            &[Some(&m0d), Some(&b), Some(&b)],
            None,
        );
        assert!(res
            .conflict
            .as_deref()
            .is_some_and(|c| c.contains("at least 1D")));
        let unit = weight_meta(vec![1], "torch.float32");
        let res = propagate_weight_meta(
            &ENode::new("w_fold_bn", vec![0, 1, 2], vec![]),
            &[Some(&w), Some(&m0d), Some(&unit)],
            None,
        );
        assert_eq!(res.conflict, None);
        let res = propagate_weight_meta(
            &ENode::new("w_fold_bn", vec![0, 1, 2], vec![]),
            &[Some(&w), Some(&bad_scale), Some(&b)],
            None,
        );
        assert!(res
            .conflict
            .as_deref()
            .is_some_and(|c| c.contains("gamma shape incompatible")));
        let res = propagate_weight_meta(
            &ENode::new(
                "w_fold_bn",
                vec![0, 1, 2],
                vec![Attr::float(1e-5), Attr::Int(9)],
            ),
            &[Some(&w), Some(&unit), Some(&unit)],
            None,
        );
        assert!(res
            .conflict
            .as_deref()
            .is_some_and(|c| c.contains("channel_axis") && c.contains("out of range")));
        // Negative channel_axis normalizes against rank and validates bounds.
        let w_nhwc = weight_meta(vec![4, 3, 2, 16], "torch.float32");
        let g16 = weight_meta(vec![16], "torch.float32");
        let res_neg_ok = propagate_weight_meta(
            &ENode::new(
                "w_fold_bn",
                vec![0, 1, 2],
                vec![Attr::float(1e-5), Attr::Int(-1)],
            ),
            &[Some(&w_nhwc), Some(&g16), Some(&g16)],
            None,
        );
        assert_eq!(res_neg_ok.conflict, None);
        assert_eq!(
            res_neg_ok.shape,
            Some(vec![Dim::Int(4), Dim::Int(3), Dim::Int(2), Dim::Int(16)])
        );
        let res_neg_oob = propagate_weight_meta(
            &ENode::new(
                "w_fold_bn",
                vec![0, 1, 2],
                vec![Attr::float(1e-5), Attr::Int(-5)],
            ),
            &[Some(&w_nhwc), Some(&g16), Some(&g16)],
            None,
        );
        assert!(res_neg_oob
            .conflict
            .as_deref()
            .is_some_and(|c| c.contains("channel_axis -5 out of range")));
        // Explicit non-int axis attrs rejected for w_fold_bn.
        for bad_attr in [
            Attr::Str("bad".into()),
            Attr::float(1.5),
            Attr::Bool(true),
            Attr::Bool(false),
            Attr::Other("True".into()),
        ] {
            let res_bad = propagate_weight_meta(
                &ENode::new(
                    "w_fold_bn",
                    vec![0, 1, 2],
                    vec![Attr::float(1e-5), bad_attr],
                ),
                &[Some(&w), Some(&unit), Some(&unit)],
                None,
            );
            assert!(res_bad
                .conflict
                .as_deref()
                .is_some_and(|c| c.starts_with("shape conflict:") && c.contains("integer")));
        }
    }

    #[test]
    fn w_svd_w_block_diag_w_reshape_and_base_meta_edge_cases() {
        let w2d = weight_meta(vec![16, 32], "torch.float32");
        let w1d = weight_meta(vec![16], "torch.float32");
        let m_no_shape = ClassMeta::default();

        // w_svd arity, missing rank, non-positive rank, missing shape, non-2D, rank > min.
        let res = propagate_weight_meta(&ENode::new("w_svd_u", vec![], vec![]), &[], None);
        assert!(res
            .conflict
            .as_deref()
            .is_some_and(|c| c.contains("requires 1")));
        let res =
            propagate_weight_meta(&ENode::new("w_svd_u", vec![0], vec![]), &[Some(&w2d)], None);
        assert!(res
            .conflict
            .as_deref()
            .is_some_and(|c| c.contains("missing integer rank")));
        let res = propagate_weight_meta(
            &ENode::new("w_svd_u", vec![0], vec![Attr::Int(0)]),
            &[Some(&w2d)],
            None,
        );
        assert!(res
            .conflict
            .as_deref()
            .is_some_and(|c| c.contains("must be positive")));
        let res = propagate_weight_meta(
            &ENode::new("w_svd_u", vec![0], vec![Attr::Int(4)]),
            &[Some(&m_no_shape)],
            None,
        );
        assert_eq!(res.shape, None);
        let res = propagate_weight_meta(
            &ENode::new("w_svd_u", vec![0], vec![Attr::Int(4)]),
            &[Some(&w1d)],
            None,
        );
        assert!(res
            .conflict
            .as_deref()
            .is_some_and(|c| c.contains("requires 2D")));
        let res = propagate_weight_meta(
            &ENode::new("w_svd_v", vec![0], vec![Attr::Int(32)]),
            &[Some(&w2d)],
            None,
        );
        assert!(res
            .conflict
            .as_deref()
            .is_some_and(|c| c.contains("exceeds min")));

        // w_block_diag empty, missing shape, non-2D, row overflow, col overflow, symbolic.
        let res = propagate_weight_meta(&ENode::new("w_block_diag", vec![], vec![]), &[], None);
        assert!(res
            .conflict
            .as_deref()
            .is_some_and(|c| c.contains("at least 1")));
        let res = propagate_weight_meta(
            &ENode::new("w_block_diag", vec![0], vec![]),
            &[Some(&m_no_shape)],
            None,
        );
        assert_eq!(res.shape, None);
        let res = propagate_weight_meta(
            &ENode::new("w_block_diag", vec![0], vec![]),
            &[Some(&w1d)],
            None,
        );
        assert!(res
            .conflict
            .as_deref()
            .is_some_and(|c| c.contains("must be 2D")));
        let m_row_max = weight_meta(vec![i64::MAX, 1], "torch.float32");
        let m_col_max = weight_meta(vec![1, i64::MAX], "torch.float32");
        let m_1x1 = weight_meta(vec![1, 1], "torch.float32");
        let res = propagate_weight_meta(
            &ENode::new("w_block_diag", vec![0, 1], vec![]),
            &[Some(&m_row_max), Some(&m_1x1)],
            None,
        );
        assert!(res
            .conflict
            .as_deref()
            .is_some_and(|c| c.contains("row overflow")));
        let res = propagate_weight_meta(
            &ENode::new("w_block_diag", vec![0, 1], vec![]),
            &[Some(&m_col_max), Some(&m_1x1)],
            None,
        );
        assert!(res
            .conflict
            .as_deref()
            .is_some_and(|c| c.contains("col overflow")));
        let m_sym2d = ClassMeta {
            shape: Some(vec![Dim::Other("M".into()), Dim::Int(4)]),
            ..ClassMeta::default()
        };
        let res = propagate_weight_meta(
            &ENode::new("w_block_diag", vec![0], vec![]),
            &[Some(&m_sym2d)],
            None,
        );
        assert!(res
            .conflict
            .as_deref()
            .is_some_and(|c| c.contains("concrete 2D")));

        // w_reshape arity, missing tuple, double -1, negative < -1, symbolic, bad elem, infer fail, numel mismatch.
        let res = propagate_weight_meta(&ENode::new("w_reshape", vec![], vec![]), &[], None);
        assert!(res
            .conflict
            .as_deref()
            .is_some_and(|c| c.contains("requires 1")));
        let res = propagate_weight_meta(
            &ENode::new("w_reshape", vec![0], vec![]),
            &[Some(&w2d)],
            None,
        );
        assert!(res
            .conflict
            .as_deref()
            .is_some_and(|c| c.contains("missing target")));
        let res = propagate_weight_meta(
            &ENode::new(
                "w_reshape",
                vec![0],
                vec![Attr::Tuple(vec![Attr::Int(-1), Attr::Int(-1)])],
            ),
            &[Some(&w2d)],
            None,
        );
        assert!(res
            .conflict
            .as_deref()
            .is_some_and(|c| c.contains("at most one -1")));
        let res = propagate_weight_meta(
            &ENode::new("w_reshape", vec![0], vec![Attr::Tuple(vec![Attr::Int(-2)])]),
            &[Some(&w2d)],
            None,
        );
        assert!(res
            .conflict
            .as_deref()
            .is_some_and(|c| c.contains("invalid negative")));
        let res = propagate_weight_meta(
            &ENode::new(
                "w_reshape",
                vec![0],
                vec![Attr::Tuple(vec![Attr::Str("N".into()), Attr::Int(4)])],
            ),
            &[Some(&w2d)],
            None,
        );
        assert_eq!(res.shape, Some(vec![Dim::Other("N".into()), Dim::Int(4)]));
        let res = propagate_weight_meta(
            &ENode::new(
                "w_reshape",
                vec![0],
                vec![Attr::Tuple(vec![Attr::float(1.5)])],
            ),
            &[Some(&w2d)],
            None,
        );
        assert!(res
            .conflict
            .as_deref()
            .is_some_and(|c| c.contains("invalid shape element")));
        let res = propagate_weight_meta(
            &ENode::new(
                "w_reshape",
                vec![0],
                vec![Attr::Tuple(vec![Attr::Int(-1), Attr::Int(3)])],
            ),
            &[Some(&w2d)],
            None,
        );
        assert!(res
            .conflict
            .as_deref()
            .is_some_and(|c| c.contains("cannot infer -1")));
        let res = propagate_weight_meta(
            &ENode::new(
                "w_reshape",
                vec![0],
                vec![Attr::Tuple(vec![Attr::Int(3), Attr::Int(3)])],
            ),
            &[Some(&w2d)],
            None,
        );
        assert!(res
            .conflict
            .as_deref()
            .is_some_and(|c| c.contains("numel mismatch")));
        let res = propagate_weight_meta(
            &ENode::new(
                "w_reshape",
                vec![0],
                vec![Attr::Tuple(vec![Attr::Int(4), Attr::Int(4)])],
            ),
            &[Some(&m_sym2d)],
            None,
        );
        assert_eq!(res.shape, Some(vec![Dim::Int(4), Dim::Int(4)]));

        // w_ref with base_meta having error_bound None; unknown op; base_meta merge_from with error_bound.
        let res =
            propagate_weight_meta(&ENode::new("w_ref", vec![], vec![]), &[], Some(&m_no_shape));
        assert_eq!(res.error_bound, Some(0.0));
        let mut bm = weight_meta(vec![4, 4], "torch.float32");
        bm.error_bound = Some(0.5);
        let res = propagate_weight_meta(
            &ENode::new("w_unknown", vec![0], vec![]),
            &[Some(&w2d)],
            Some(&bm),
        );
        assert_eq!(res.error_bound, Some(0.5));
        let mut bm_nan = weight_meta(vec![4, 4], "torch.float32");
        bm_nan.error_bound = Some(f64::NAN);
        let res = propagate_weight_meta(
            &ENode::new("w_unknown", vec![0], vec![]),
            &[Some(&w2d)],
            Some(&bm_nan),
        );
        assert!(res.error_bound.unwrap().is_nan());
    }

    #[test]
    fn symbolic_weight_ops_parity_and_new_propagators() {
        let expected = [
            "w_ref",
            "w_cat",
            "w_scale",
            "w_bias_shift",
            "w_fold_bn",
            "w_svd_u",
            "w_svd_v",
            "w_block_diag",
            "w_reshape",
            "w_transpose",
            "w_matmul",
            "w_add",
            "w_sub",
            "w_mul",
            "w_div",
            "w_neg",
            "w_cast_fp16",
            "w_cast_bf16",
            "w_quant_int8",
            "w_quant_int8_scale",
            "w_dw_slice",
            "w_conv_pad_sum",
            "w_conv_add_identity",
        ];
        assert_eq!(SYMBOLIC_WEIGHT_OPS.len(), expected.len());
        for op in expected {
            assert!(is_symbolic_weight_op(op), "missing symbolic op {op}");
        }

        let w = weight_meta(vec![8, 4], "torch.float32");
        let b = weight_meta(vec![1, 4], "torch.float32");
        let bad = weight_meta(vec![3, 5], "torch.float32");

        for op in ["w_add", "w_sub", "w_mul", "w_div"] {
            let res = propagate_weight_meta(
                &ENode::new(op, vec![0, 1], vec![]),
                &[Some(&w), Some(&b)],
                None,
            );
            assert_eq!(res.shape, Some(vec![Dim::Int(8), Dim::Int(4)]));
            assert_eq!(res.dtype.as_deref(), Some("torch.float32"));
            assert_eq!(res.conflict, None);

            let arity_err =
                propagate_weight_meta(&ENode::new(op, vec![0], vec![]), &[Some(&w)], None);
            assert!(arity_err
                .conflict
                .as_deref()
                .is_some_and(|c| c.contains("requires 2")));

            let shape_err = propagate_weight_meta(
                &ENode::new(op, vec![0, 1], vec![]),
                &[Some(&w), Some(&bad)],
                None,
            );
            assert!(shape_err
                .conflict
                .as_deref()
                .is_some_and(|c| c.contains("not broadcastable")));
        }

        let neg = propagate_weight_meta(&ENode::new("w_neg", vec![0], vec![]), &[Some(&w)], None);
        assert_eq!(neg.shape, Some(vec![Dim::Int(8), Dim::Int(4)]));
        assert_eq!(neg.dtype.as_deref(), Some("torch.float32"));
        assert!(
            propagate_weight_meta(&ENode::new("w_neg", vec![], vec![]), &[], None)
                .conflict
                .as_deref()
                .is_some_and(|c| c.contains("requires 1"))
        );

        let fp16 = propagate_weight_meta(
            &ENode::new("w_cast_fp16", vec![0], vec![]),
            &[Some(&w)],
            None,
        );
        assert_eq!(fp16.dtype.as_deref(), Some("torch.float16"));
        assert_eq!(fp16.shape, Some(vec![Dim::Int(8), Dim::Int(4)]));

        let bf16 = propagate_weight_meta(
            &ENode::new("w_cast_bf16", vec![0], vec![]),
            &[Some(&w)],
            None,
        );
        assert_eq!(bf16.dtype.as_deref(), Some("torch.bfloat16"));
        assert_eq!(bf16.shape, Some(vec![Dim::Int(8), Dim::Int(4)]));

        let qi8 = propagate_weight_meta(
            &ENode::new("w_quant_int8", vec![0], vec![Attr::Int(0)]),
            &[Some(&w)],
            None,
        );
        assert_eq!(qi8.dtype.as_deref(), Some("torch.int8"));
        assert_eq!(qi8.shape, Some(vec![Dim::Int(8), Dim::Int(4)]));

        let qs = propagate_weight_meta(
            &ENode::new("w_quant_int8_scale", vec![0], vec![Attr::Int(-1)]),
            &[Some(&w)],
            None,
        );
        assert_eq!(qs.dtype.as_deref(), Some("torch.float32"));
        assert_eq!(qs.shape, Some(vec![Dim::Int(4)]));

        let qs_bad_ax = propagate_weight_meta(
            &ENode::new("w_quant_int8_scale", vec![0], vec![Attr::Int(5)]),
            &[Some(&w)],
            None,
        );
        assert!(qs_bad_ax
            .conflict
            .as_deref()
            .is_some_and(|c| c.contains("out of range")));

        let qi8_bad_ax = propagate_weight_meta(
            &ENode::new("w_quant_int8", vec![0], vec![Attr::Int(5)]),
            &[Some(&w)],
            None,
        );
        assert!(qi8_bad_ax
            .conflict
            .as_deref()
            .is_some_and(|c| c.contains("out of range")));

        let w0d = weight_meta(vec![], "torch.float32");
        let qi8_0d = propagate_weight_meta(
            &ENode::new("w_quant_int8", vec![0], vec![Attr::Int(0)]),
            &[Some(&w0d)],
            None,
        );
        assert!(qi8_0d
            .conflict
            .as_deref()
            .is_some_and(|c| c.contains("at least 1D")));

        for op in ["w_quant_int8", "w_quant_int8_scale"] {
            for bad_attr in [
                Attr::Str("bad".into()),
                Attr::float(1.5),
                Attr::Bool(true),
                Attr::Bool(false),
                Attr::Other("True".into()),
            ] {
                let res_bad = propagate_weight_meta(
                    &ENode::new(op, vec![0], vec![bad_attr]),
                    &[Some(&w)],
                    None,
                );
                assert!(res_bad
                    .conflict
                    .as_deref()
                    .is_some_and(|c| c.starts_with("shape conflict:") && c.contains("integer")));
            }
        }

        let tr_def = propagate_weight_meta(
            &ENode::new("w_transpose", vec![0], vec![]),
            &[Some(&w)],
            None,
        );
        assert_eq!(tr_def.shape, Some(vec![Dim::Int(4), Dim::Int(8)]));
        let w3 = weight_meta(vec![2, 3, 4], "torch.float32");
        let tr_perm = propagate_weight_meta(
            &ENode::new(
                "w_transpose",
                vec![0],
                vec![Attr::Tuple(vec![Attr::Int(2), Attr::Int(0), Attr::Int(1)])],
            ),
            &[Some(&w3)],
            None,
        );
        assert_eq!(
            tr_perm.shape,
            Some(vec![Dim::Int(4), Dim::Int(2), Dim::Int(3)])
        );
        assert!(propagate_weight_meta(
            &ENode::new(
                "w_transpose",
                vec![0],
                vec![Attr::Tuple(vec![Attr::Int(0), Attr::Int(0)])],
            ),
            &[Some(&w)],
            None,
        )
        .conflict
        .as_deref()
        .is_some_and(|c| c.contains("duplicate axis")));

        let rhs = weight_meta(vec![4, 16], "torch.float32");
        let mm = propagate_weight_meta(
            &ENode::new("w_matmul", vec![0, 1], vec![]),
            &[Some(&w), Some(&rhs)],
            None,
        );
        assert_eq!(mm.shape, Some(vec![Dim::Int(8), Dim::Int(16)]));
        assert!(propagate_weight_meta(
            &ENode::new("w_matmul", vec![0, 1], vec![]),
            &[Some(&w), Some(&w)],
            None,
        )
        .conflict
        .as_deref()
        .is_some_and(|c| c.contains("inner dimension mismatch")));
        let vec4 = weight_meta(vec![4], "torch.float32");
        assert_eq!(
            propagate_weight_meta(
                &ENode::new("w_matmul", vec![0, 1], vec![]),
                &[Some(&vec4), Some(&vec4)],
                None,
            )
            .shape,
            Some(vec![])
        );
        assert_eq!(
            propagate_weight_meta(
                &ENode::new("w_matmul", vec![0, 1], vec![]),
                &[Some(&vec4), Some(&rhs)],
                None,
            )
            .shape,
            Some(vec![Dim::Int(16)])
        );
        assert_eq!(
            propagate_weight_meta(
                &ENode::new("w_matmul", vec![0, 1], vec![]),
                &[Some(&w), Some(&vec4)],
                None,
            )
            .shape,
            Some(vec![Dim::Int(8)])
        );
    }

    #[test]
    fn symbolic_weight_propagator_error_and_broadcast_branches() {
        // broadcast_shape & propagate_w_binary
        assert_eq!(
            broadcast_shape(
                &[Dim::Int(1), Dim::Int(3)],
                &[Dim::Int(2), Dim::Int(1), Dim::Int(3)]
            ),
            Some(vec![Dim::Int(2), Dim::Int(1), Dim::Int(3)])
        );
        assert_eq!(
            broadcast_shape(
                &[Dim::Int(2), Dim::Int(1), Dim::Int(3)],
                &[Dim::Int(4), Dim::Int(3)]
            ),
            Some(vec![Dim::Int(2), Dim::Int(4), Dim::Int(3)])
        );
        assert_eq!(
            broadcast_shape(&[Dim::Int(2), Dim::Int(3)], &[Dim::Int(4), Dim::Int(5)]),
            None
        );

        let a = weight_meta(vec![1, 3], "torch.float32");
        let b = weight_meta(vec![2, 1, 3], "torch.float32");
        let c = weight_meta(vec![4, 5], "torch.float32");
        for op in ["w_add", "w_sub", "w_mul", "w_div"] {
            assert!(
                propagate_weight_meta(&ENode::new(op, vec![0], vec![]), &[Some(&a)], None)
                    .conflict
                    .as_deref()
                    .is_some_and(|m| m.contains("requires 2 operands"))
            );
            assert_eq!(
                propagate_weight_meta(
                    &ENode::new(op, vec![0, 1], vec![]),
                    &[Some(&a), Some(&b)],
                    None,
                )
                .shape,
                Some(vec![Dim::Int(2), Dim::Int(1), Dim::Int(3)])
            );
            assert!(propagate_weight_meta(
                &ENode::new(op, vec![0, 1], vec![]),
                &[Some(&a), Some(&c)],
                None,
            )
            .conflict
            .as_deref()
            .is_some_and(|m| m.contains("not broadcastable")));
        }

        // w_neg and w_cast arity guards
        assert!(
            propagate_weight_meta(&ENode::new("w_neg", vec![], vec![]), &[], None)
                .conflict
                .as_deref()
                .is_some_and(|m| m.contains("requires 1 operand"))
        );
        assert_eq!(
            propagate_weight_meta(&ENode::new("w_neg", vec![0], vec![]), &[Some(&a)], None).shape,
            Some(vec![Dim::Int(1), Dim::Int(3)])
        );
        for op in ["w_cast_fp16", "w_cast_bf16"] {
            assert!(propagate_weight_meta(
                &ENode::new(op, vec![0, 1], vec![]),
                &[Some(&a), Some(&b)],
                None
            )
            .conflict
            .as_deref()
            .is_some_and(|m| m.contains("requires 1 operand")));
        }

        // w_transpose guards and negative axes
        let w2d = weight_meta(vec![2, 5], "torch.float32");
        let w1d = weight_meta(vec![5], "torch.float32");
        let w_noshape = ClassMeta {
            dtype: Some("torch.float32".to_string()),
            ..ClassMeta::default()
        };
        assert!(
            propagate_weight_meta(&ENode::new("w_transpose", vec![], vec![]), &[], None)
                .conflict
                .as_deref()
                .is_some_and(|m| m.contains("requires 1 operand"))
        );
        assert_eq!(
            propagate_weight_meta(&ENode::new("w_transpose", vec![0], vec![]), &[None], None).shape,
            None
        );
        assert_eq!(
            propagate_weight_meta(
                &ENode::new("w_transpose", vec![0], vec![]),
                &[Some(&w_noshape)],
                None,
            )
            .dtype
            .as_deref(),
            Some("torch.float32")
        );
        assert!(propagate_weight_meta(
            &ENode::new("w_transpose", vec![0], vec![Attr::Int(0)]),
            &[Some(&w2d)],
            None,
        )
        .conflict
        .as_deref()
        .is_some_and(|m| m.contains("must be a tuple")));
        assert!(propagate_weight_meta(
            &ENode::new(
                "w_transpose",
                vec![0],
                vec![Attr::Tuple(vec![Attr::Int(0)])],
            ),
            &[Some(&w2d)],
            None,
        )
        .conflict
        .as_deref()
        .is_some_and(|m| m.contains("does not match rank")));
        assert!(propagate_weight_meta(
            &ENode::new(
                "w_transpose",
                vec![0],
                vec![Attr::Tuple(vec![Attr::Bool(true), Attr::Int(0)])],
            ),
            &[Some(&w2d)],
            None,
        )
        .conflict
        .as_deref()
        .is_some_and(|m| m.contains("must be ints")));
        assert!(propagate_weight_meta(
            &ENode::new(
                "w_transpose",
                vec![0],
                vec![Attr::Tuple(vec![Attr::Int(-3), Attr::Int(0)])],
            ),
            &[Some(&w2d)],
            None,
        )
        .conflict
        .as_deref()
        .is_some_and(|m| m.contains("out of range")));
        assert_eq!(
            propagate_weight_meta(
                &ENode::new(
                    "w_transpose",
                    vec![0],
                    vec![Attr::Tuple(vec![Attr::Int(-1), Attr::Int(-2)])],
                ),
                &[Some(&w2d)],
                None,
            )
            .shape,
            Some(vec![Dim::Int(5), Dim::Int(2)])
        );
        assert!(propagate_weight_meta(
            &ENode::new("w_transpose", vec![0], vec![]),
            &[Some(&w1d)],
            None,
        )
        .conflict
        .as_deref()
        .is_some_and(|m| m.contains("at least 2D")));
        assert_eq!(
            propagate_weight_meta(
                &ENode::new("w_transpose", vec![0], vec![]),
                &[Some(&w2d)],
                None
            )
            .shape,
            Some(vec![Dim::Int(5), Dim::Int(2)])
        );

        // w_matmul guards
        let w0d = weight_meta(vec![], "torch.float32");
        let w3a = weight_meta(vec![2, 4, 8], "torch.float32");
        let w3b = weight_meta(vec![3, 8, 6], "torch.float32");
        assert!(propagate_weight_meta(
            &ENode::new("w_matmul", vec![0], vec![]),
            &[Some(&w2d)],
            None
        )
        .conflict
        .as_deref()
        .is_some_and(|m| m.contains("requires 2 operands")));
        assert_eq!(
            propagate_weight_meta(
                &ENode::new("w_matmul", vec![0, 1], vec![]),
                &[None, Some(&w2d)],
                None
            )
            .shape,
            None
        );
        assert!(propagate_weight_meta(
            &ENode::new("w_matmul", vec![0, 1], vec![]),
            &[Some(&w0d), Some(&w2d)],
            None,
        )
        .conflict
        .as_deref()
        .is_some_and(|m| m.contains("at least 1D")));
        let v3 = weight_meta(vec![3], "torch.float32");
        let v5 = weight_meta(vec![5], "torch.float32");
        assert!(propagate_weight_meta(
            &ENode::new("w_matmul", vec![0, 1], vec![]),
            &[Some(&v3), Some(&v5)],
            None,
        )
        .conflict
        .as_deref()
        .is_some_and(|m| m.contains("inner dimension mismatch")));
        assert!(propagate_weight_meta(
            &ENode::new("w_matmul", vec![0, 1], vec![]),
            &[Some(&v3), Some(&w2d)],
            None,
        )
        .conflict
        .as_deref()
        .is_some_and(|m| m.contains("inner dimension mismatch")));
        assert!(propagate_weight_meta(
            &ENode::new("w_matmul", vec![0, 1], vec![]),
            &[Some(&w2d), Some(&v3)],
            None,
        )
        .conflict
        .as_deref()
        .is_some_and(|m| m.contains("inner dimension mismatch")));
        assert!(propagate_weight_meta(
            &ENode::new("w_matmul", vec![0, 1], vec![]),
            &[Some(&w3a), Some(&w3b)],
            None,
        )
        .conflict
        .as_deref()
        .is_some_and(|m| m.contains("batch dimensions are not broadcastable")));

        // w_quant_int8 / w_quant_int8_scale guards
        for op in ["w_quant_int8", "w_quant_int8_scale"] {
            assert!(
                propagate_weight_meta(&ENode::new(op, vec![], vec![]), &[], None)
                    .conflict
                    .as_deref()
                    .is_some_and(|m| m.contains("requires 1 operand"))
            );
            assert!(propagate_weight_meta(
                &ENode::new(op, vec![0], vec![Attr::Bool(true)]),
                &[Some(&w2d)],
                None,
            )
            .conflict
            .as_deref()
            .is_some_and(|m| m.contains("must be an integer")));
            assert_eq!(
                propagate_weight_meta(&ENode::new(op, vec![0], vec![]), &[None], None).shape,
                None
            );
            assert!(
                propagate_weight_meta(&ENode::new(op, vec![0], vec![]), &[Some(&w0d)], None,)
                    .conflict
                    .as_deref()
                    .is_some_and(|m| m.contains("at least 1D"))
            );
            assert!(propagate_weight_meta(
                &ENode::new(op, vec![0], vec![Attr::Int(-3)]),
                &[Some(&w2d)],
                None,
            )
            .conflict
            .as_deref()
            .is_some_and(|m| m.contains("out of range")));
            let ok_q = propagate_weight_meta(
                &ENode::new(op, vec![0], vec![Attr::Int(-1)]),
                &[Some(&w2d)],
                None,
            );
            assert_eq!(
                ok_q.shape,
                Some(if op == "w_quant_int8_scale" {
                    vec![Dim::Int(5)]
                } else {
                    vec![Dim::Int(2), Dim::Int(5)]
                })
            );
        }
    }

    #[test]
    fn propagate_trt_structural_weight_ops_exhaustive_guards() {
        let m = |dims: &[i64]| ClassMeta {
            shape: Some(dims.iter().copied().map(Dim::Int).collect()),
            dtype: Some("torch.float32".into()),
            is_const: true,
            ..Default::default()
        };
        let w4 = m(&[8, 1, 3, 3]);
        let w1d = m(&[8]);
        let w2d = m(&[8, 8]);
        let w_sym0 = ClassMeta {
            shape: Some(vec![
                Dim::Other("C".into()),
                Dim::Int(1),
                Dim::Int(3),
                Dim::Int(3),
            ]),
            dtype: Some("torch.float32".into()),
            is_const: true,
            ..Default::default()
        };
        let w_zero0 = m(&[0, 1, 3, 3]);
        let w_odd0 = m(&[7, 1, 3, 3]);
        let w_no_shape = ClassMeta {
            shape: None,
            dtype: Some("torch.float32".into()),
            is_const: true,
            ..Default::default()
        };

        // --- w_dw_slice ---
        assert!(
            propagate_weight_meta(&ENode::new("w_dw_slice", vec![], vec![]), &[], None)
                .conflict
                .as_deref()
                .is_some_and(|s| s.contains("requires 1 operand"))
        );
        assert!(propagate_weight_meta(
            &ENode::new("w_dw_slice", vec![0], vec![Attr::Int(0)]),
            &[Some(&w4)],
            None
        )
        .conflict
        .as_deref()
        .is_some_and(|s| s.contains("(m_idx, mult) attrs")));
        assert!(propagate_weight_meta(
            &ENode::new("w_dw_slice", vec![0], vec![Attr::Bool(true), Attr::Int(2)]),
            &[Some(&w4)],
            None
        )
        .conflict
        .as_deref()
        .is_some_and(|s| s.contains("must be integers")));
        for (mi, mult) in [(0, 1), (-1, 2), (2, 2)] {
            assert!(propagate_weight_meta(
                &ENode::new("w_dw_slice", vec![0], vec![Attr::Int(mi), Attr::Int(mult)]),
                &[Some(&w4)],
                None
            )
            .conflict
            .as_deref()
            .is_some_and(|s| s.contains("invalid (m_idx, mult)")));
        }
        assert!(propagate_weight_meta(
            &ENode::new("w_dw_slice", vec![0], vec![Attr::Int(0), Attr::Int(2)]),
            &[Some(&w2d)],
            None
        )
        .conflict
        .as_deref()
        .is_some_and(|s| s.contains("1D or 4D")));
        assert!(propagate_weight_meta(
            &ENode::new("w_dw_slice", vec![0], vec![Attr::Int(0), Attr::Int(2)]),
            &[Some(&w_sym0)],
            None
        )
        .conflict
        .as_deref()
        .is_some_and(|s| s.contains("concrete dim 0")));
        for bad in [&w_zero0, &w_odd0] {
            assert!(propagate_weight_meta(
                &ENode::new("w_dw_slice", vec![0], vec![Attr::Int(0), Attr::Int(2)]),
                &[Some(bad)],
                None
            )
            .conflict
            .as_deref()
            .is_some_and(|s| s.contains("positive multiple")));
        }
        assert_eq!(
            propagate_weight_meta(
                &ENode::new("w_dw_slice", vec![0], vec![Attr::Int(0), Attr::Int(2)]),
                &[Some(&w1d)],
                None
            )
            .shape,
            Some(vec![Dim::Int(4)])
        );
        assert_eq!(
            propagate_weight_meta(
                &ENode::new("w_dw_slice", vec![0], vec![Attr::Int(1), Attr::Int(2)]),
                &[Some(&w4)],
                None
            )
            .shape,
            Some(vec![Dim::Int(4), Dim::Int(1), Dim::Int(3), Dim::Int(3)])
        );

        // --- w_conv_pad_sum ---
        let p3 = m(&[8, 4, 3, 3]);
        let p1 = m(&[8, 4, 1, 1]);
        let p_oc_bad = m(&[16, 4, 1, 1]);
        let p_ic_bad = m(&[8, 2, 1, 1]);
        let p_even = m(&[8, 4, 2, 3]);
        let p_zero = m(&[8, 4, 0, 3]);
        let p_symk = ClassMeta {
            shape: Some(vec![
                Dim::Int(8),
                Dim::Int(4),
                Dim::Other("K".into()),
                Dim::Int(3),
            ]),
            dtype: Some("torch.float32".into()),
            is_const: true,
            ..Default::default()
        };
        assert!(propagate_weight_meta(
            &ENode::new("w_conv_pad_sum", vec![0], vec![]),
            &[Some(&p3)],
            None
        )
        .conflict
        .as_deref()
        .is_some_and(|s| s.contains("requires 2 operands")));
        assert_eq!(
            propagate_weight_meta(
                &ENode::new("w_conv_pad_sum", vec![0, 1], vec![]),
                &[None, Some(&p3)],
                None
            )
            .shape,
            None
        );
        assert_eq!(
            propagate_weight_meta(
                &ENode::new("w_conv_pad_sum", vec![0, 1], vec![]),
                &[Some(&w_no_shape), Some(&p3)],
                None
            )
            .shape,
            None
        );
        assert!(propagate_weight_meta(
            &ENode::new("w_conv_pad_sum", vec![0, 1], vec![]),
            &[Some(&w2d), Some(&p3)],
            None
        )
        .conflict
        .as_deref()
        .is_some_and(|s| s.contains("4D weights")));
        for bad in [&p_oc_bad, &p_ic_bad] {
            assert!(propagate_weight_meta(
                &ENode::new("w_conv_pad_sum", vec![0, 1], vec![]),
                &[Some(&p3), Some(bad)],
                None
            )
            .conflict
            .as_deref()
            .is_some_and(|s| s.contains("channel dimensions")));
        }
        assert!(propagate_weight_meta(
            &ENode::new("w_conv_pad_sum", vec![0, 1], vec![]),
            &[Some(&p3), Some(&p_symk)],
            None
        )
        .conflict
        .as_deref()
        .is_some_and(|s| s.contains("concrete kernel sizes")));
        for bad in [&p_even, &p_zero] {
            assert!(propagate_weight_meta(
                &ENode::new("w_conv_pad_sum", vec![0, 1], vec![]),
                &[Some(&p3), Some(bad)],
                None
            )
            .conflict
            .as_deref()
            .is_some_and(|s| s.contains("positive odd kernel")));
        }
        assert_eq!(
            propagate_weight_meta(
                &ENode::new("w_conv_pad_sum", vec![0, 1], vec![]),
                &[Some(&p3), Some(&p1)],
                None
            )
            .shape,
            Some(vec![Dim::Int(8), Dim::Int(4), Dim::Int(3), Dim::Int(3)])
        );

        // --- w_conv_add_identity ---
        let id_ok = m(&[8, 4, 3, 3]);
        let id_sym = ClassMeta {
            shape: Some(vec![
                Dim::Other("C".into()),
                Dim::Int(4),
                Dim::Int(3),
                Dim::Int(3),
            ]),
            dtype: Some("torch.float32".into()),
            is_const: true,
            ..Default::default()
        };
        let id_even = m(&[4, 4, 2, 2]);
        let id_zero = m(&[4, 4, 0, 3]);
        assert!(propagate_weight_meta(
            &ENode::new("w_conv_add_identity", vec![], vec![]),
            &[],
            None
        )
        .conflict
        .as_deref()
        .is_some_and(|s| s.contains("requires 1 operand")));
        for bad_attr in [Attr::Int(0), Attr::Bool(true)] {
            assert!(propagate_weight_meta(
                &ENode::new("w_conv_add_identity", vec![0], vec![bad_attr]),
                &[Some(&id_ok)],
                None
            )
            .conflict
            .as_deref()
            .is_some_and(|s| s.contains("groups must be integer >= 1")));
        }
        assert!(propagate_weight_meta(
            &ENode::new("w_conv_add_identity", vec![0], vec![]),
            &[Some(&id_ok)],
            None
        )
        .conflict
        .as_deref()
        .is_some_and(|s| s.contains("out_c == in_c_per_g * groups")));
        assert!(propagate_weight_meta(
            &ENode::new("w_conv_add_identity", vec![0], vec![Attr::Int(1)]),
            &[Some(&w2d)],
            None
        )
        .conflict
        .as_deref()
        .is_some_and(|s| s.contains("4D weight")));
        assert!(propagate_weight_meta(
            &ENode::new("w_conv_add_identity", vec![0], vec![Attr::Int(1)]),
            &[Some(&id_sym)],
            None
        )
        .conflict
        .as_deref()
        .is_some_and(|s| s.contains("concrete shape")));
        for bad in [&id_even, &id_zero] {
            assert!(propagate_weight_meta(
                &ENode::new("w_conv_add_identity", vec![0], vec![Attr::Int(1)]),
                &[Some(bad)],
                None
            )
            .conflict
            .as_deref()
            .is_some_and(|s| s.contains("positive odd kernel")));
        }
        assert_eq!(
            propagate_weight_meta(
                &ENode::new("w_conv_add_identity", vec![0], vec![Attr::Int(2)]),
                &[Some(&id_ok)],
                None
            )
            .shape,
            Some(vec![Dim::Int(8), Dim::Int(4), Dim::Int(3), Dim::Int(3)])
        );
    }
}
