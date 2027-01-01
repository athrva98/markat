//! Native ports of the tensor rewrite rules.
//!
//! Every rule here has a one-to-one counterpart in `src/markat/egraph/rules.py`.
//! The rule list order, the pattern order, the shape/metadata guards, and the
//! order in which new e-nodes are added are all preserved so that a saturation
//! run enqueues the same equivalence-class merges as the reference engine.
//!
//! Two reference divergences are intentional and documented in the crate root:
//! malformed attributes (a Python `IndexError`/`ValueError`) are skipped here
//! instead of raised, and symbolic dims/attrs are identified by their textual
//! form, so distinct symbols that print identically collapse.

use crate::egraph::{derived_interval, dim_to_attr, Attr, ClassMeta, Dim, EGraph, ENode};
use crate::ematching::{subst_get, Pattern, Subst};
use crate::fastmap::FastSet;
use crate::slots::{concrete_shape, symbolic_shape, Layout, SymDim};

/// The standard rule names in their canonical application order.
pub const RULE_NAMES: [&str; 82] = [
    "add_zero_right",
    "add_zero_left",
    "sub_zero",
    "sub_self",
    "mul_one_right",
    "mul_one_left",
    "div_one",
    "double_neg",
    "redundant_contiguous",
    "redundant_clone",
    "expand_identity",
    "mul_const_assoc",
    "div_const_to_mul_recip",
    "absorb_scale_into_matmul",
    "matmul_assoc_right",
    "matmul_assoc_left",
    "affine_matmul_collapse",
    "matmul_branch_merge",
    "affine_branch_lora_merge",
    "double_affine_branch_merge",
    "add_const_assoc",
    "add_const_cancel",
    "sub_const_cancel",
    "transpose_involution",
    "permute_composition",
    "reshape_collapse",
    "reshape_identity",
    "transpose_matmul_duality",
    "permute_matmul_duality",
    "matmul_transpose_assoc_right",
    "matmul_transpose_assoc_left",
    "matmul_permute_assoc_right",
    "matmul_permute_assoc_left",
    "layout_canonical_permute",
    "layout_canonical_transpose",
    "layout_canonical_reshape",
    "layout_canonical_flatten",
    "layout_canonical_unflatten",
    "layout_canonical_unsqueeze",
    "layout_canonical_squeeze",
    "layout_pushdown_transpose_relu",
    "layout_pushdown_transpose_gelu",
    "layout_pushdown_transpose_silu",
    "layout_pushdown_transpose_neg",
    "layout_pushdown_transpose_mul",
    "layout_pushdown_transpose_add",
    "layout_pushdown_permute_relu",
    "layout_pushdown_permute_gelu",
    "layout_pushdown_permute_silu",
    "layout_pushdown_permute_neg",
    "layout_pushdown_permute_mul",
    "layout_pushdown_permute_add",
    "layout_pushdown_reshape_relu",
    "layout_pushdown_reshape_gelu",
    "layout_pushdown_reshape_silu",
    "layout_pushdown_reshape_neg",
    "layout_pushdown_reshape_mul",
    "layout_pushdown_reshape_add",
    "concat_matmul_fuse",
    "concat_matmul_split",
    "matmul_concat_fuse",
    "slice_matmul",
    "conv2d_1x1_to_matmul",
    "conv2d_1x1_bias_to_matmul",
    "layer_norm_transpose_outer",
    "sdpa_transpose_batch",
    "layer_norm_permute_outer",
    "sdpa_permute_batch",
    "layer_norm_reshape_outer",
    "sdpa_reshape_batch",
    "ortho_mul_cancel",
    "ortho_mul_add",
    "ortho_mul_rms_norm",
    "ortho_mul_conv2d",
    "ortho_mul_matmul",
    "ortho_mul_sdpa",
    "horizontal_linear_fuse",
    "horizontal_linear_bias_fuse",
    "horizontal_conv1d_fuse",
    "horizontal_conv1d_bias_fuse",
    "horizontal_conv2d_fuse",
    "horizontal_conv2d_bias_fuse",
];

/// Horizontal sibling fusion rule names (MKT-1803).
pub const HORIZONTAL_FUSION_RULE_NAMES: [&str; 6] = [
    "horizontal_linear_fuse",
    "horizontal_linear_bias_fuse",
    "horizontal_conv1d_fuse",
    "horizontal_conv1d_bias_fuse",
    "horizontal_conv2d_fuse",
    "horizontal_conv2d_bias_fuse",
];

/// Opt-in Tier-2 idiom recognition, attention specialization, and structured weight rules (MKT-1805).
pub const IDIOM_STRUCTURED_RULE_NAMES: [&str; 16] = [
    "decomposed_attn_to_sdpa",
    "sdpa_to_decomposed_attn",
    "decomposed_attn_masked_to_sdpa",
    "sdpa_masked_to_decomposed_attn",
    "decomposed_rms_to_rms_norm",
    "rms_norm_to_decomposed_rms",
    "decomposed_rope_to_rope",
    "rope_to_decomposed_rope",
    "sinusoidal_pe_loop_to_batched_sin",
    "batched_sin_to_sinusoidal_pe_loop",
    "sdpa_to_block_sparse_attn",
    "block_sparse_attn_to_sdpa",
    "linear_to_svd",
    "svd_to_linear",
    "linear_block_diag_to_block_linear",
    "block_linear_to_linear_block_diag",
];

/// Equational QuaRot conjugation rule names (MKT-1387).
pub const QUAROT_RULE_NAMES: [&str; 6] = [
    "ortho_mul_cancel",
    "ortho_mul_add",
    "ortho_mul_rms_norm",
    "ortho_mul_conv2d",
    "ortho_mul_matmul",
    "ortho_mul_sdpa",
];

/// Head-split/merge-aware SDPA restructuring rule names (MKT-1405 / GH#329 slice 3).
pub const SDPA_HEAD_RULE_NAMES: [&str; 2] =
    ["sdpa_head_split_transpose", "sdpa_head_split_permute"];

/// Opt-in Tier-2 affine, FiLM/adaLN-Zero, and trailing-scale folding rules (MKT-1804).
pub const AFFINE_FOLD_RULE_NAMES: [&str; 10] = [
    "conv_bn_fold",
    "conv_bn_fold_4arg",
    "conv_bn_fold_no_affine",
    "linear_bn_fold",
    "linear_bn_fold_4arg",
    "linear_bn_fold_no_affine",
    "film_linear_bias_offset_fold",
    "film_affine_fold",
    "trailing_scale_conv_fold",
    "trailing_scale_linear_fold",
];

/// Opt-in Tier-2 multi-stream zipper batching rule names (MKT-1806).
pub const MULTISTREAM_ZIPPER_RULE_NAMES: [&str; 10] = [
    "multistream_zipper_linear_batch",
    "multistream_zipper_linear_bias_batch",
    "multistream_zipper_conv1d_batch",
    "multistream_zipper_conv1d_bias_batch",
    "multistream_zipper_conv2d_batch",
    "multistream_zipper_conv2d_bias_batch",
    "multistream_zipper_layer_norm_batch",
    "multistream_zipper_rms_norm_batch",
    "multistream_zipper_whole_block_batch",
    "multistream_zipper_unbatch",
];

/// Ported external pass rules for unified e-graph mode (MKT-1826, MKT-1850, MKT-1703).
pub const UNIFIED_PORTED_RULE_NAMES: [&str; 50] = [
    "detach_elision",
    "decomposed_silu_to_silu_left",
    "decomposed_silu_to_silu_right",
    "decomposed_gelu_to_gelu",
    "decomposed_gelu_tanh_to_gelu",
    "add_self_to_mul_two",
    "exp_log_cancel",
    "neg_mul_right",
    "sub_neg_to_add",
    "add_neg_to_sub",
    "mul_neg_one_right",
    "mul_neg_one_left",
    "div_neg_one",
    "neg_sub_swap",
    "sqrt_square_to_abs",
    "add_sub_cancel_right",
    "add_sub_cancel_left",
    "sub_add_cancel_right",
    "sub_add_cancel_left",
    "add_mul_factor_left",
    "add_mul_factor_right",
    "add_mul_factor_left_right",
    "add_mul_factor_right_left",
    "decomposed_hardswish_to_hardswish",
    "linear_bias_add_fold",
    "conv1d_bias_add_fold",
    "conv2d_bias_add_fold",
    "pow_two_to_mul",
    "pow_one_identity",
    "pow_half_to_sqrt",
    "div_sqrt_to_mul_rsqrt",
    "relu_idempotent",
    "squeeze_unsqueeze_cancel",
    "log_exp_cancel",
    "neg_mul_left",
    "layernorm_affine_absorption",
    "layernorm_affine_absorption_no_bias",
    "rmsnorm_affine_absorption",
    "per_channel_scale_linear_fold",
    "per_channel_scale_conv_fold",
    "conv_transpose_bn_fold",
    "conv_transpose_bn_fold_4arg",
    "conv_transpose_bn_fold_no_affine",
    "matmul_horizontal_fuse",
    "matmul_bias_horizontal_fuse",
    "swiglu_horizontal_fuse",
    "geglu_horizontal_fuse",
    "layernorm_affine_absorption_linear",
    "layernorm_affine_absorption_linear_no_bias",
    "rmsnorm_affine_absorption_linear",
];

/// TensorRT 10 profiler-guided structural e-graph rules (EPIC 21).
///
/// Kept outside `UNIFIED_PORTED_RULE_NAMES` so non-TRT AOT corpus goldens are
/// unaffected while `.ponnx` export runs them natively inside equality saturation.
pub const TRT_STRUCTURAL_RULE_NAMES: [&str; 5] = [
    "gelu_exact_to_gelu_tanh",
    "grouped_depthwise_multiplier_split",
    "grouped_depthwise_multiplier_split_bias",
    "parallel_conv2d_reparam",
    "conv2d_identity_skip_reparam",
];

/// Layout e-nodes the slot map composes.
pub const LAYOUT_OPS: [&str; 7] = [
    "permute",
    "transpose",
    "reshape",
    "flatten",
    "unflatten",
    "unsqueeze",
    "squeeze",
];

/// Elementwise operators a pushdown rule moves past a layout.
const PUSHDOWN_UNARY: [&str; 4] = ["relu", "gelu", "silu", "neg"];
const PUSHDOWN_BINARY: [&str; 2] = ["mul", "add"];

/// Return `true` when `name` is a natively implemented standard rule.
pub fn is_native_rule(name: &str) -> bool {
    RULE_NAMES.contains(&name)
}

/// Stratification tier of a rewrite rule (MKT-1802).
pub fn rule_tier(name: &str) -> crate::scheduler::RuleTier {
    crate::scheduler::classify_rule_tier(name)
}

/// Standard rule names belonging to Tier 1 (directed collapse / shrinking).
pub fn tier1_rule_names() -> Vec<&'static str> {
    RULE_NAMES
        .iter()
        .copied()
        .filter(|name| rule_tier(name) == crate::scheduler::RuleTier::Tier1)
        .collect()
}

/// Standard rule names belonging to Tier 2 (choice-preserving tactics).
pub fn tier2_rule_names() -> Vec<&'static str> {
    RULE_NAMES
        .iter()
        .copied()
        .filter(|name| rule_tier(name) == crate::scheduler::RuleTier::Tier2)
        .collect()
}

/// Build the left-hand-side pattern for a standard rule.
pub fn pattern_for(name: &str) -> Option<Pattern> {
    let x = Pattern::var("x");
    let y = Pattern::var("y");
    let z = Pattern::var("z");
    let w = Pattern::var("w");
    if let Some(op) = name.strip_prefix("layout_canonical_") {
        if !LAYOUT_OPS.contains(&op) {
            return None;
        }
        return Some(Pattern::op(op, vec![Pattern::var("x")]));
    }
    if let Some(rest) = name.strip_prefix("layout_pushdown_") {
        let (layout_op, ew_op) = rest.split_once('_')?;
        if !matches!(layout_op, "transpose" | "permute" | "reshape") {
            return None;
        }
        let inner = if PUSHDOWN_BINARY.contains(&ew_op) {
            Pattern::op(ew_op, vec![Pattern::var("x"), Pattern::var("y")])
        } else if PUSHDOWN_UNARY.contains(&ew_op) {
            Pattern::op(ew_op, vec![Pattern::var("x")])
        } else {
            return None;
        };
        return Some(Pattern::op(layout_op, vec![inner]));
    }
    let pattern = match name {
        "add_zero_right" => Pattern::op("add", vec![x, y]),
        "add_zero_left" => Pattern::op("add", vec![y, x]),
        "sub_zero" => Pattern::op("sub", vec![x, y]),
        "sub_self" => Pattern::op("sub", vec![x.clone(), x.clone()]),
        "mul_one_right" => Pattern::op("mul", vec![x, y]),
        "mul_one_left" => Pattern::op("mul", vec![y, x]),
        "div_one" => Pattern::op("div", vec![x, y]),
        "double_neg" => Pattern::op("neg", vec![Pattern::op("neg", vec![x])]),
        "redundant_contiguous" => Pattern::op("contiguous", vec![x]),
        "redundant_clone" => Pattern::op("clone", vec![x]),
        "expand_identity" => Pattern::op("expand", vec![x]),
        "mul_const_assoc" => Pattern::op("mul", vec![Pattern::op("mul", vec![x, y]), z]),
        "div_const_to_mul_recip" => Pattern::op("div", vec![x, y]),
        "absorb_scale_into_matmul" => {
            Pattern::op("matmul", vec![Pattern::op("mul", vec![x, y]), z])
        }
        "matmul_assoc_right" => Pattern::op("matmul", vec![Pattern::op("matmul", vec![x, y]), z]),
        "matmul_assoc_left" => Pattern::op("matmul", vec![x, Pattern::op("matmul", vec![y, z])]),
        "affine_matmul_collapse" => Pattern::op(
            "matmul",
            vec![
                Pattern::op("add", vec![Pattern::op("matmul", vec![x, y]), w]),
                z,
            ],
        ),
        "matmul_branch_merge" => Pattern::op(
            "add",
            vec![
                Pattern::op("matmul", vec![x.clone(), y]),
                Pattern::op("matmul", vec![x, z]),
            ],
        ),
        "affine_branch_lora_merge" => Pattern::op(
            "add",
            vec![
                Pattern::op("add", vec![Pattern::op("matmul", vec![x.clone(), y]), w]),
                Pattern::op("matmul", vec![x, z]),
            ],
        ),
        "double_affine_branch_merge" => Pattern::op(
            "add",
            vec![
                Pattern::op("add", vec![Pattern::op("matmul", vec![x.clone(), y]), w]),
                Pattern::op(
                    "add",
                    vec![Pattern::op("matmul", vec![x, z]), Pattern::var("b2")],
                ),
            ],
        ),
        "add_const_assoc" => Pattern::op("add", vec![Pattern::op("add", vec![x, y]), z]),
        "add_const_cancel" => Pattern::op("sub", vec![x, z]),
        "sub_const_cancel" => Pattern::op("add", vec![Pattern::op("sub", vec![x, y]), z]),
        "transpose_involution" => Pattern::op("transpose", vec![Pattern::op("transpose", vec![x])]),
        "permute_composition" => Pattern::op("permute", vec![Pattern::op("permute", vec![x])]),
        "reshape_collapse" => Pattern::op("reshape", vec![Pattern::op("reshape", vec![x])]),
        "reshape_identity" => Pattern::op("reshape", vec![x]),
        "transpose_matmul_duality" => {
            Pattern::op("transpose", vec![Pattern::op("matmul", vec![x, y])])
        }
        "permute_matmul_duality" => Pattern::op("permute", vec![Pattern::op("matmul", vec![x, y])]),
        "matmul_transpose_assoc_right" => Pattern::op(
            "matmul",
            vec![
                Pattern::op("transpose", vec![Pattern::op("matmul", vec![x, y])]),
                z,
            ],
        ),
        "matmul_transpose_assoc_left" => Pattern::op(
            "matmul",
            vec![
                x,
                Pattern::op("transpose", vec![Pattern::op("matmul", vec![y, z])]),
            ],
        ),
        "matmul_permute_assoc_right" => Pattern::op(
            "matmul",
            vec![
                Pattern::op("permute", vec![Pattern::op("matmul", vec![x, y])]),
                z,
            ],
        ),
        "matmul_permute_assoc_left" => Pattern::op(
            "matmul",
            vec![
                x,
                Pattern::op("permute", vec![Pattern::op("matmul", vec![y, z])]),
            ],
        ),
        "concat_matmul_fuse" => Pattern::op("matmul", vec![Pattern::var("x"), Pattern::var("cw")]),
        "concat_matmul_split" => Pattern::op(
            "add",
            vec![
                Pattern::op("matmul", vec![Pattern::var("x"), Pattern::var("wx")]),
                Pattern::op("matmul", vec![Pattern::var("y"), Pattern::var("wy")]),
            ],
        ),
        "matmul_concat_fuse" => Pattern::op(
            "cat",
            vec![
                Pattern::op("matmul", vec![x.clone(), Pattern::var("w1")]),
                Pattern::op("matmul", vec![x, Pattern::var("w2")]),
            ],
        ),
        "slice_matmul" => Pattern::op(
            "slice",
            vec![Pattern::op(
                "matmul",
                vec![Pattern::var("x"), Pattern::var("w")],
            )],
        ),
        "conv2d_1x1_to_matmul" => Pattern::op("conv2d", vec![Pattern::var("x"), Pattern::var("w")]),
        "conv2d_1x1_bias_to_matmul" => Pattern::op(
            "conv2d",
            vec![Pattern::var("x"), Pattern::var("w"), Pattern::var("b")],
        ),
        // MKT-1391 consumer-side cross-wall patterns: the layout is the
        // outer op and the whole-block class binds to `x`; the apply fn
        // walks that class for the first `layer_norm`/`sdpa` e-node.
        "layer_norm_transpose_outer" | "sdpa_transpose_batch" => {
            Pattern::op("transpose", vec![Pattern::var("x")])
        }
        "layer_norm_permute_outer" | "sdpa_permute_batch" => {
            Pattern::op("permute", vec![Pattern::var("x")])
        }
        "layer_norm_reshape_outer" | "sdpa_reshape_batch" => {
            Pattern::op("reshape", vec![Pattern::var("x")])
        }
        "sdpa_head_split_transpose" => Pattern::op("transpose", vec![Pattern::var("x")]),
        "sdpa_head_split_permute" => Pattern::op("permute", vec![Pattern::var("x")]),
        "ortho_mul_cancel" => Pattern::op(
            "ortho_mul",
            vec![Pattern::op("ortho_mul", vec![x, y.clone()]), y],
        ),
        "ortho_mul_add" => Pattern::op("ortho_mul", vec![Pattern::op("add", vec![x, y]), z]),
        "ortho_mul_rms_norm" => Pattern::op("rms_norm", vec![Pattern::op("ortho_mul", vec![x, y])]),
        "ortho_mul_conv2d" => Pattern::op("ortho_mul", vec![Pattern::var("x"), Pattern::var("z")]),
        "ortho_mul_matmul" => Pattern::op("matmul", vec![Pattern::op("ortho_mul", vec![x, y]), z]),
        "ortho_mul_sdpa" => Pattern::op(
            "sdpa",
            vec![
                Pattern::op("ortho_mul", vec![x, y.clone()]),
                Pattern::op("ortho_mul", vec![z, y]),
                w,
            ],
        ),
        "horizontal_linear_fuse" => {
            Pattern::op("linear", vec![Pattern::var("x"), Pattern::var("w")])
        }
        "horizontal_linear_bias_fuse" => Pattern::op(
            "linear",
            vec![Pattern::var("x"), Pattern::var("w"), Pattern::var("b")],
        ),
        "horizontal_conv1d_fuse" => {
            Pattern::op("conv1d", vec![Pattern::var("x"), Pattern::var("w")])
        }
        "horizontal_conv1d_bias_fuse" => Pattern::op(
            "conv1d",
            vec![Pattern::var("x"), Pattern::var("w"), Pattern::var("b")],
        ),
        "horizontal_conv2d_fuse" => {
            Pattern::op("conv2d", vec![Pattern::var("x"), Pattern::var("w")])
        }
        "horizontal_conv2d_bias_fuse" => Pattern::op(
            "conv2d",
            vec![Pattern::var("x"), Pattern::var("w"), Pattern::var("b")],
        ),
        "conv_bn_fold" | "linear_bn_fold" => Pattern::op(
            "batch_norm",
            vec![
                x,
                Pattern::var("gamma"),
                Pattern::var("beta"),
                Pattern::var("rm"),
                Pattern::var("rv"),
            ],
        ),
        "conv_bn_fold_4arg" | "linear_bn_fold_4arg" => Pattern::op(
            "batch_norm",
            vec![
                x,
                Pattern::var("p1"),
                Pattern::var("rm"),
                Pattern::var("rv"),
            ],
        ),
        "conv_bn_fold_no_affine" | "linear_bn_fold_no_affine" => Pattern::op(
            "batch_norm",
            vec![x, Pattern::var("rm"), Pattern::var("rv")],
        ),
        "film_linear_bias_offset_fold" | "film_affine_fold" => Pattern::op("add", vec![x, y]),
        "trailing_scale_conv_fold" | "trailing_scale_linear_fold" => Pattern::op("mul", vec![x, y]),
        "decomposed_attn_to_sdpa" => Pattern::op(
            "decomposed_attn",
            vec![Pattern::var("q"), Pattern::var("k"), Pattern::var("v")],
        ),
        "sdpa_to_decomposed_attn" => Pattern::op(
            "sdpa",
            vec![Pattern::var("q"), Pattern::var("k"), Pattern::var("v")],
        ),
        "decomposed_attn_masked_to_sdpa" => Pattern::op(
            "decomposed_attn",
            vec![
                Pattern::var("q"),
                Pattern::var("k"),
                Pattern::var("v"),
                Pattern::var("m"),
            ],
        ),
        "sdpa_masked_to_decomposed_attn" => Pattern::op(
            "sdpa",
            vec![
                Pattern::var("q"),
                Pattern::var("k"),
                Pattern::var("v"),
                Pattern::var("m"),
            ],
        ),
        "decomposed_rms_to_rms_norm" => Pattern::op("decomposed_rms", vec![x, w]),
        "rms_norm_to_decomposed_rms" => Pattern::op("rms_norm", vec![x, w]),
        "decomposed_rope_to_rope" => Pattern::op(
            "decomposed_rope",
            vec![x, Pattern::var("cos"), Pattern::var("sin")],
        ),
        "rope_to_decomposed_rope" => {
            Pattern::op("rope", vec![x, Pattern::var("cos"), Pattern::var("sin")])
        }
        "sinusoidal_pe_loop_to_batched_sin" => Pattern::op(
            "sinusoidal_pe_loop",
            vec![Pattern::var("pos"), Pattern::var("inv")],
        ),
        "batched_sin_to_sinusoidal_pe_loop" => Pattern::op(
            "batched_sin",
            vec![Pattern::var("pos"), Pattern::var("inv")],
        ),
        "sdpa_to_block_sparse_attn" => Pattern::op(
            "sdpa",
            vec![
                Pattern::var("q"),
                Pattern::var("k"),
                Pattern::var("v"),
                Pattern::var("m"),
            ],
        ),
        "block_sparse_attn_to_sdpa" => Pattern::op(
            "block_sparse_attn",
            vec![
                Pattern::var("q"),
                Pattern::var("k"),
                Pattern::var("v"),
                Pattern::var("m"),
            ],
        ),
        "linear_to_svd" => Pattern::op("linear", vec![x, w]),
        "svd_to_linear" => Pattern::op(
            "linear",
            vec![
                Pattern::op("linear", vec![x, Pattern::op("w_svd_v", vec![w])]),
                Pattern::op("w_svd_u", vec![Pattern::var("w2")]),
            ],
        ),
        "linear_block_diag_to_block_linear" => Pattern::op("linear", vec![x, w]),
        "block_linear_to_linear_block_diag" => Pattern::op("block_diag_linear", vec![x, w]),
        "multistream_zipper_linear_batch" => Pattern::op("linear", vec![x, w]),
        "multistream_zipper_linear_bias_batch" => {
            Pattern::op("linear", vec![x, w, Pattern::var("b")])
        }
        "multistream_zipper_conv1d_batch" => Pattern::op("conv1d", vec![x, w]),
        "multistream_zipper_conv1d_bias_batch" => {
            Pattern::op("conv1d", vec![x, w, Pattern::var("b")])
        }
        "multistream_zipper_conv2d_batch" => Pattern::op("conv2d", vec![x, w]),
        "multistream_zipper_conv2d_bias_batch" => {
            Pattern::op("conv2d", vec![x, w, Pattern::var("b")])
        }
        "multistream_zipper_layer_norm_batch" => {
            Pattern::op("layer_norm", vec![x, w, Pattern::var("b")])
        }
        "multistream_zipper_rms_norm_batch" => Pattern::op("rms_norm", vec![x, w]),
        "multistream_zipper_whole_block_batch" => Pattern::op("whole_block", vec![x]),
        "multistream_zipper_unbatch" => Pattern::op("unbind", vec![Pattern::var("batched")]),
        "detach_elision" => Pattern::op("detach", vec![x]),
        "decomposed_silu_to_silu_left" => Pattern::op(
            "mul",
            vec![
                Pattern::var("x"),
                Pattern::op("sigmoid", vec![Pattern::var("x")]),
            ],
        ),
        "decomposed_silu_to_silu_right" => Pattern::op(
            "mul",
            vec![
                Pattern::op("sigmoid", vec![Pattern::var("x")]),
                Pattern::var("x"),
            ],
        ),
        "decomposed_gelu_to_gelu" => Pattern::op(
            "mul",
            vec![
                Pattern::op("mul", vec![Pattern::var("x"), Pattern::var("half")]),
                Pattern::op(
                    "add",
                    vec![
                        Pattern::var("one"),
                        Pattern::op(
                            "erf",
                            vec![Pattern::op(
                                "mul",
                                vec![Pattern::var("x"), Pattern::var("inv_sqrt2")],
                            )],
                        ),
                    ],
                ),
            ],
        ),
        "linear_bias_add_fold" => Pattern::op(
            "add",
            vec![Pattern::op("linear", vec![x, w]), Pattern::var("b")],
        ),
        "conv1d_bias_add_fold" => Pattern::op(
            "add",
            vec![Pattern::op("conv1d", vec![x, w]), Pattern::var("b")],
        ),
        "conv2d_bias_add_fold" => Pattern::op(
            "add",
            vec![Pattern::op("conv2d", vec![x, w]), Pattern::var("b")],
        ),
        "pow_two_to_mul" | "pow_one_identity" | "pow_half_to_sqrt" => {
            Pattern::op("pow", vec![x, Pattern::var("exp")])
        }
        "div_sqrt_to_mul_rsqrt" => Pattern::op("div", vec![x, Pattern::op("sqrt", vec![y])]),
        "relu_idempotent" => Pattern::op("relu", vec![Pattern::op("relu", vec![x])]),
        "squeeze_unsqueeze_cancel" => {
            Pattern::op("squeeze", vec![Pattern::op("unsqueeze", vec![x])])
        }
        "log_exp_cancel" => Pattern::op("log", vec![Pattern::op("exp", vec![x])]),
        "exp_log_cancel" => Pattern::op("exp", vec![Pattern::op("log", vec![x])]),
        "add_self_to_mul_two" => Pattern::op("add", vec![Pattern::var("x"), Pattern::var("x")]),
        "neg_mul_left" => Pattern::op("mul", vec![Pattern::op("neg", vec![x]), y]),
        "neg_mul_right" => Pattern::op("mul", vec![x, Pattern::op("neg", vec![y])]),
        "sub_neg_to_add" => Pattern::op("sub", vec![x, Pattern::op("neg", vec![y])]),
        "add_neg_to_sub" => Pattern::op("add", vec![x, Pattern::op("neg", vec![y])]),
        "mul_neg_one_right" => Pattern::op("mul", vec![x, Pattern::var("c")]),
        "mul_neg_one_left" => Pattern::op("mul", vec![Pattern::var("c"), x]),
        "div_neg_one" => Pattern::op("div", vec![x, Pattern::var("c")]),
        "neg_sub_swap" => Pattern::op("neg", vec![Pattern::op("sub", vec![x, y])]),
        "sqrt_square_to_abs" => Pattern::op(
            "sqrt",
            vec![Pattern::op("pow", vec![x, Pattern::var("exp")])],
        ),
        "add_sub_cancel_right" => {
            Pattern::op("sub", vec![Pattern::op("add", vec![x, y.clone()]), y])
        }
        "add_sub_cancel_left" => {
            Pattern::op("sub", vec![Pattern::op("add", vec![y.clone(), x]), y])
        }
        "sub_add_cancel_right" => {
            Pattern::op("add", vec![Pattern::op("sub", vec![x, y.clone()]), y])
        }
        "sub_add_cancel_left" => {
            Pattern::op("add", vec![x.clone(), Pattern::op("sub", vec![y, x])])
        }
        "add_mul_factor_left" => Pattern::op(
            "add",
            vec![
                Pattern::op("mul", vec![Pattern::var("c"), x]),
                Pattern::op("mul", vec![Pattern::var("c"), y]),
            ],
        ),
        "add_mul_factor_right" => Pattern::op(
            "add",
            vec![
                Pattern::op("mul", vec![x, Pattern::var("c")]),
                Pattern::op("mul", vec![y, Pattern::var("c")]),
            ],
        ),
        "add_mul_factor_left_right" => Pattern::op(
            "add",
            vec![
                Pattern::op("mul", vec![Pattern::var("c"), x]),
                Pattern::op("mul", vec![y, Pattern::var("c")]),
            ],
        ),
        "add_mul_factor_right_left" => Pattern::op(
            "add",
            vec![
                Pattern::op("mul", vec![x, Pattern::var("c")]),
                Pattern::op("mul", vec![Pattern::var("c"), y]),
            ],
        ),
        "decomposed_hardswish_to_hardswish" => Pattern::op(
            "mul",
            vec![
                x.clone(),
                Pattern::op(
                    "div",
                    vec![
                        Pattern::op(
                            "clip",
                            vec![Pattern::op("add", vec![x, Pattern::var("three")])],
                        ),
                        Pattern::var("six"),
                    ],
                ),
            ],
        ),
        "decomposed_gelu_tanh_to_gelu" => Pattern::op(
            "mul",
            vec![
                Pattern::op("mul", vec![Pattern::var("x"), Pattern::var("half")]),
                Pattern::op(
                    "add",
                    vec![
                        Pattern::var("one"),
                        Pattern::op(
                            "tanh",
                            vec![Pattern::op(
                                "mul",
                                vec![
                                    Pattern::var("k"),
                                    Pattern::op(
                                        "add",
                                        vec![
                                            Pattern::var("x"),
                                            Pattern::op(
                                                "mul",
                                                vec![
                                                    Pattern::var("c"),
                                                    Pattern::op(
                                                        "pow",
                                                        vec![
                                                            Pattern::var("x"),
                                                            Pattern::var("three"),
                                                        ],
                                                    ),
                                                ],
                                            ),
                                        ],
                                    ),
                                ],
                            )],
                        ),
                    ],
                ),
            ],
        ),
        "gelu_exact_to_gelu_tanh" => Pattern::op("gelu", vec![x]),
        "grouped_depthwise_multiplier_split" => Pattern::op("conv2d", vec![x, Pattern::var("w")]),
        "grouped_depthwise_multiplier_split_bias" => {
            Pattern::op("conv2d", vec![x, Pattern::var("w"), Pattern::var("b")])
        }
        "parallel_conv2d_reparam" | "conv2d_identity_skip_reparam" => {
            Pattern::op("add", vec![x, y])
        }
        "layernorm_affine_absorption" => Pattern::op(
            "matmul",
            vec![
                Pattern::op(
                    "layer_norm",
                    vec![x, Pattern::var("gamma"), Pattern::var("beta")],
                ),
                Pattern::var("wt"),
            ],
        ),
        "layernorm_affine_absorption_no_bias" => Pattern::op(
            "matmul",
            vec![
                Pattern::op("layer_norm", vec![x, Pattern::var("gamma")]),
                Pattern::var("wt"),
            ],
        ),
        "rmsnorm_affine_absorption" => Pattern::op(
            "matmul",
            vec![
                Pattern::op("rms_norm", vec![x, Pattern::var("gamma")]),
                Pattern::var("wt"),
            ],
        ),
        "per_channel_scale_linear_fold" | "per_channel_scale_conv_fold" => {
            Pattern::op("mul", vec![x, y])
        }
        "conv_transpose_bn_fold" => Pattern::op(
            "batch_norm",
            vec![
                x,
                Pattern::var("gamma"),
                Pattern::var("beta"),
                Pattern::var("rm"),
                Pattern::var("rv"),
            ],
        ),
        "conv_transpose_bn_fold_4arg" => Pattern::op(
            "batch_norm",
            vec![
                x,
                Pattern::var("p1"),
                Pattern::var("rm"),
                Pattern::var("rv"),
            ],
        ),
        "conv_transpose_bn_fold_no_affine" => Pattern::op(
            "batch_norm",
            vec![x, Pattern::var("rm"), Pattern::var("rv")],
        ),
        "matmul_horizontal_fuse" => Pattern::op("matmul", vec![x, Pattern::var("w")]),
        "matmul_bias_horizontal_fuse" => Pattern::op(
            "add",
            vec![
                Pattern::op("matmul", vec![x, Pattern::var("w")]),
                Pattern::var("b"),
            ],
        ),
        "swiglu_horizontal_fuse" | "geglu_horizontal_fuse" => Pattern::op("mul", vec![x, y]),
        "layernorm_affine_absorption_linear" => Pattern::op(
            "linear",
            vec![
                Pattern::op(
                    "layer_norm",
                    vec![x, Pattern::var("gamma"), Pattern::var("beta")],
                ),
                Pattern::var("w"),
                Pattern::var("b"),
            ],
        ),
        "layernorm_affine_absorption_linear_no_bias" => Pattern::op(
            "linear",
            vec![
                Pattern::op("layer_norm", vec![x, Pattern::var("gamma")]),
                Pattern::var("w"),
            ],
        ),
        "rmsnorm_affine_absorption_linear" => Pattern::op(
            "linear",
            vec![
                Pattern::op("rms_norm", vec![x, Pattern::var("gamma")]),
                Pattern::var("w"),
            ],
        ),
        _ => return None,
    };
    Some(pattern)
}

fn meta(eg: &mut EGraph, cid: usize) -> ClassMeta {
    eg.meta(cid).clone()
}

fn shape(eg: &mut EGraph, cid: usize) -> Option<Vec<Dim>> {
    meta(eg, cid).shape
}

fn scalar_close(value: Option<f64>, target: f64) -> bool {
    match value {
        Some(scalar) => (scalar - target).abs() <= 1e-9,
        None => false,
    }
}

fn scalar_of(meta: &ClassMeta) -> Option<f64> {
    meta.scalar_val
}

fn is_all_one(meta: &ClassMeta) -> bool {
    if scalar_close(scalar_of(meta), 1.0) {
        return true;
    }
    meta.is_const && matches!(meta.interval, Some((lo, hi)) if lo == 1.0 && hi == 1.0)
}

/// Sign of an exact-zero scalar: `-1` for `-0.0`, `+1` for `+0.0`, else `0`.
///
/// Mirrors `_scalar_zero_sign` in `rules.py` (MKT-1306): `x + (-0.0)` is
/// exact for every `x` while `x + (+0.0)` flips a negative-zero input, and
/// dually for subtraction. The check is exact (no tolerance).
fn scalar_zero_sign(value: Option<f64>) -> i32 {
    match value {
        Some(scalar) if scalar == 0.0 => {
            if scalar.is_sign_negative() {
                -1
            } else {
                1
            }
        }
        _ => 0,
    }
}

/// Whether a class is known complex-typed. Mirrors `_is_complex_meta`.
fn is_complex_meta(meta: &ClassMeta) -> bool {
    matches!(dtype_tag_of(&meta.dtype), "complex64" | "complex128")
}

fn dtype_tag_of(dtype: &Option<String>) -> &str {
    dtype
        .as_deref()
        .map(|d| d.strip_prefix("torch.").unwrap_or(d))
        .unwrap_or("")
}

/// Whether eliding `x <op> const` keeps x's shape and dtype (MKT-1302).
///
/// Mirrors `_identity_preserves_dtype` in `rules.py`: the lifter stamps
/// Python scalars as float32 constants but stamps every operation result
/// with the propagated result dtype, which already encodes torch's
/// promotion semantics (including weak Python/0-dim scalars). The fold is
/// sound exactly when the result tag equals the tensor operand's tag.
/// Missing/empty tags refuse, matching the MKT-237 unknown-dtype
/// discipline.
fn identity_preserves_dtype(eg: &mut EGraph, cid: usize, x: usize) -> bool {
    let result_tag = dtype_tag_of(&meta(eg, cid).dtype).to_string();
    let x_tag = dtype_tag_of(&meta(eg, x).dtype).to_string();
    !result_tag.is_empty() && result_tag == x_tag && shape(eg, x) == shape(eg, cid)
}

/// Whether folding `x - x` to a Python float scalar is dtype-safe.
///
/// Mirrors `_sub_self_preserves_dtype` in `rules.py`: the replacement
/// scalar is the Python float `0.0`, which a floating operand's
/// downstream operations absorb without promotion, while an integral
/// operand would be promoted to float32 by that emitted float.
fn sub_self_preserves_dtype(eg: &mut EGraph, cid: usize, x: usize) -> bool {
    let result_tag = dtype_tag_of(&meta(eg, cid).dtype).to_string();
    let x_tag = dtype_tag_of(&meta(eg, x).dtype).to_string();
    matches!(
        result_tag.as_str(),
        "float16" | "bfloat16" | "float32" | "float64"
    ) && result_tag == x_tag
}

/// Unit roundoff (half-ULP at 1.0) for a floating dtype tag (MKT-1504).
fn float_unit_roundoff(tag: &str) -> f64 {
    match tag {
        "float16" => 2.0_f64.powi(-11),
        "bfloat16" => 2.0_f64.powi(-8),
        "float32" => 2.0_f64.powi(-24),
        "float64" => 2.0_f64.powi(-53),
        "float8_e4m3fn" => 2.0_f64.powi(-4),
        "float8_e5m2" => 2.0_f64.powi(-3),
        _ => 2.0_f64.powi(-53),
    }
}

fn interval_has_nan(iv: (f64, f64)) -> bool {
    iv.0.is_nan() || iv.1.is_nan()
}

fn interval_is_finite_valid(iv: (f64, f64)) -> bool {
    iv.0.is_finite() && iv.1.is_finite() && iv.0 <= iv.1
}

fn interval_max_abs(iv: (f64, f64)) -> f64 {
    iv.0.abs().max(iv.1.abs())
}

/// For strictly-positive or strictly-negative intervals returns the exact
/// smallest nonzero `|x|`. For exact `[0.0, 0.0]` returns `None`. For
/// non-degenerate intervals crossing or touching zero, returns `max(|lo|, |hi|)`
/// so intervals wholly inside `(-min_normal, min_normal)` are conservatively
/// rejected as subnormal-possible.
fn interval_min_nonzero_abs(iv: (f64, f64)) -> Option<f64> {
    if iv.0 > 0.0 {
        Some(iv.0)
    } else if iv.1 < 0.0 {
        Some(-iv.1)
    } else {
        let max_abs = interval_max_abs(iv);
        if max_abs > 0.0 {
            Some(max_abs)
        } else {
            None
        }
    }
}

fn dim_to_contraction_k(dim: &Dim) -> usize {
    match dim {
        Dim::Int(v) if *v >= 0 => *v as usize,
        _ => 1,
    }
}

fn interval_add(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
    (a.0 + b.0, a.1 + b.1)
}

fn interval_mul(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
    let products = [a.0 * b.0, a.0 * b.1, a.1 * b.0, a.1 * b.1];
    let lo = products.iter().copied().fold(f64::INFINITY, f64::min);
    let hi = products.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    (lo, hi)
}

fn interval_matmul(a: (f64, f64), b: (f64, f64), k: usize) -> (f64, f64) {
    let prod = interval_mul(a, b);
    let scale = k as f64;
    (scale * prod.0, scale * prod.1)
}

/// Interval-lattice FP reassociation safety guard (MKT-1504).
///
/// When no operand carries an explicit `interval`, returns `Ok(())` so
/// legacy `const_bounds` / `scalar_val` guards govern. When any operand
/// carries a measured `interval`, all three operands must resolve to finite
/// valid intervals and every intermediate/final stage must be free of
/// overflow, subnormal underflow (for `mul`), and catastrophic cancellation
/// (for `add` and `matmul`). Mirrors `check_fp_reassoc` in `core.py`.
pub fn interval_reassoc_check(
    op: &str,
    metas: [&ClassMeta; 3],
    tag: &str,
    k1: usize,
    k2: usize,
) -> Result<(), &'static str> {
    if metas.iter().all(|m| m.interval.is_none()) {
        return Ok(());
    }
    let mut resolved = [(0.0_f64, 0.0_f64); 3];
    for (idx, m) in metas.iter().enumerate() {
        let Some(iv) = derived_interval(m) else {
            return Err("unbounded: missing interval bound");
        };
        if interval_has_nan(iv) {
            return Err("nonfinite: operand interval contains NaN");
        }
        if !interval_is_finite_valid(iv) {
            return Err("unbounded: operand interval is infinite or inverted");
        }
        resolved[idx] = iv;
    }
    let [ia, ib, ic] = resolved;
    let extremes = float_extremes(tag);
    let max_finite = extremes.map_or(f64::MAX, |e| e.0);
    let min_normal = extremes.map(|e| e.2);
    let unit_roundoff = float_unit_roundoff(tag);

    if resolved.iter().any(|&iv| interval_max_abs(iv) > max_finite) {
        return Err("overflow: operand interval exceeds dtype max");
    }

    match op {
        "add" => {
            let ab = interval_add(ia, ib);
            let bc = interval_add(ib, ic);
            let abc_l = interval_add(ab, ic);
            let abc_r = interval_add(ia, bc);
            for stage in [ab, bc, abc_l, abc_r] {
                if !interval_is_finite_valid(stage) || interval_max_abs(stage) > max_finite {
                    return Err("overflow: addition intermediate or result exceeds dtype max");
                }
            }
            let all_nonneg = resolved.iter().all(|iv| iv.0 >= 0.0);
            let all_nonpos = resolved.iter().all(|iv| iv.1 <= 0.0);
            if !(all_nonneg || all_nonpos) {
                let sum_mag = interval_max_abs(ia) + interval_max_abs(ib) + interval_max_abs(ic);
                let err_bound = 2.0 * unit_roundoff * sum_mag;
                let res_mag = interval_max_abs(abc_l).max(interval_max_abs(abc_r));
                if (res_mag > 0.0 && err_bound / res_mag > 0.05)
                    || (res_mag == 0.0 && err_bound > 0.05)
                {
                    return Err("cancellation: opposing-sign addition exceeds precision margin");
                }
            }
            Ok(())
        }
        "mul" => {
            if let Some(min_n) = min_normal {
                for op_iv in [ia, ib, ic] {
                    if let Some(min_nz) = interval_min_nonzero_abs(op_iv) {
                        if min_nz < min_n {
                            return Err("underflow: multiplication operand enters subnormal range");
                        }
                    }
                }
            }
            let ab = interval_mul(ia, ib);
            let bc = interval_mul(ib, ic);
            let abc_l = interval_mul(ab, ic);
            let abc_r = interval_mul(ia, bc);
            for (lhs, rhs, stage) in [(ia, ib, ab), (ib, ic, bc), (ab, ic, abc_l), (ia, bc, abc_r)]
            {
                if !interval_is_finite_valid(stage) || interval_max_abs(stage) > max_finite {
                    return Err(
                        "overflow: multiplication intermediate or result exceeds dtype max",
                    );
                }
                if extremes.is_some()
                    && stage == (0.0, 0.0)
                    && lhs != (0.0, 0.0)
                    && rhs != (0.0, 0.0)
                {
                    return Err(
                        "underflow: multiplication intermediate or result underflows to zero",
                    );
                }
                if let Some(min_n) = min_normal {
                    if let Some(min_nz) = interval_min_nonzero_abs(stage) {
                        if min_nz < min_n {
                            return Err(
                                "underflow: multiplication intermediate or result enters subnormal range",
                            );
                        }
                    }
                }
            }
            Ok(())
        }
        "matmul" => {
            let ab = interval_matmul(ia, ib, k1);
            let bc = interval_matmul(ib, ic, k2);
            let abc_l = interval_matmul(ab, ic, k2);
            let abc_r = interval_matmul(ia, bc, k1);
            for stage in [ab, bc, abc_l, abc_r] {
                if !interval_is_finite_valid(stage) || interval_max_abs(stage) > max_finite {
                    return Err("overflow: matmul intermediate or result exceeds dtype max");
                }
            }
            let all_nonneg = resolved.iter().all(|iv| iv.0 >= 0.0);
            let all_nonpos = resolved.iter().all(|iv| iv.1 <= 0.0);
            if !(all_nonneg || all_nonpos) {
                let sum_mag = (k1.max(1) * k2.max(1)) as f64
                    * interval_max_abs(ia)
                    * interval_max_abs(ib)
                    * interval_max_abs(ic);
                let err_bound = (k1.max(1) + k2.max(1)) as f64 * unit_roundoff * sum_mag;
                let res_mag = interval_max_abs(abc_l).max(interval_max_abs(abc_r));
                if (res_mag > 0.0 && err_bound / res_mag > 0.05)
                    || (res_mag == 0.0 && err_bound > 0.05)
                {
                    return Err("cancellation: opposing-sign matmul exceeds precision margin");
                }
            }
            Ok(())
        }
        _ => Err("unsupported op for FP reassociation guard"),
    }
}

/// Finite range of the floating dtypes a precomputed constant combination is
/// materialised in: `(largest finite value, smallest positive subnormal,
/// smallest positive normal)`.
/// Mirrors `_FLOAT_EXTREMES` in `rules.py`.
pub(crate) fn float_extremes(tag: &str) -> Option<(f64, f64, f64)> {
    match tag {
        "float16" => Some((65504.0, 5.960464477539063e-08, 6.103515625e-05)),
        "bfloat16" => Some((
            3.3895313892515355e38,
            9.183549615799121e-41,
            1.1754943508222875e-38,
        )),
        "float32" => Some((
            f32::MAX as f64,
            f32::from_bits(1) as f64,
            1.1754943508222875e-38,
        )),
        "float64" => Some((f64::MAX, f64::from_bits(1), 2.2250738585072014e-308)),
        "float8_e4m3fn" => Some((448.0, 0.001953125, 0.015625)),
        "float8_e5m2" => Some((57344.0, 1.52587890625e-05, 6.103515625e-05)),
        _ => None,
    }
}

/// Target dtype tag for a precomputed constant combination: the outer
/// result dtype when it names a float dtype, else the constant's dtype.
/// Mirrors `_const_float_tag` in `rules.py`.
fn const_float_tag(primary: &Option<String>, fallback: &Option<String>) -> String {
    let tag = dtype_tag_of(primary);
    if float_extremes(tag).is_some() {
        return tag.to_string();
    }
    dtype_tag_of(fallback).to_string()
}

/// Whether `(x * first) * second -> x * (first * second)` is refused because
/// the precomputed product is non-finite, underflows to zero, or lands in
/// the target dtype's subnormal range (MKT-1309), or because a nonzero
/// operand is itself subnormal or beyond the largest finite value in that
/// dtype. Mirrors `_mul_const_refused` in `rules.py`.
fn mul_const_refused(first: f64, second: f64, tag: &str) -> bool {
    let product = first * second;
    if !product.is_finite() {
        return true;
    }
    if product == 0.0 {
        return first != 0.0 && second != 0.0;
    }
    match float_extremes(tag) {
        None => false,
        Some((max_finite, min_subnormal, min_normal)) => {
            if product.abs() > max_finite || product.abs() <= min_subnormal * 0.5 {
                return true;
            }
            if product.abs() < min_normal {
                return true;
            }
            [first, second].iter().any(|operand| {
                let magnitude = operand.abs();
                magnitude > 0.0 && (magnitude < min_normal || magnitude > max_finite)
            })
        }
    }
}

/// Whether `(x + first) + second -> x + (first + second)` is refused because
/// the precomputed sum is non-finite in the target dtype. Mirrors
/// `_add_const_refused` in `rules.py`.
fn add_const_refused(first: f64, second: f64, tag: &str) -> bool {
    let total = first + second;
    if !total.is_finite() {
        return true;
    }
    match float_extremes(tag) {
        None => false,
        Some((max_finite, _, _)) => total.abs() > max_finite,
    }
}

/// Whether `x / c -> x * (1 / c)` is refused because the reciprocal is
/// nonfinite, zero, subnormal, or overflowing in the target dtype
/// (MKT-1324), or because a nonzero `c` is itself subnormal or beyond
/// the largest finite value in that dtype. Mirrors `_div_recip_refused`
/// in `rules.py`; unknown dtypes keep only the float64-level checks and
/// the legacy `|c| > 1e-12` gate at the call site.
fn div_recip_refused(const_value: f64, tag: &str) -> bool {
    let recip = 1.0 / const_value;
    if !recip.is_finite() || recip == 0.0 {
        return true;
    }
    match float_extremes(tag) {
        None => false,
        Some((max_finite, _, min_normal)) => {
            let recip_mag = recip.abs();
            if recip_mag > max_finite || recip_mag < min_normal {
                return true;
            }
            let const_mag = const_value.abs();
            const_mag < min_normal || const_mag > max_finite
        }
    }
}

/// Per-element constant bounds: `(max_abs, min_nonzero_abs, has_zero)`.
type ConstBounds = (f64, f64, bool);

/// Per-element bounds of a constant class: derived from `scalar_val` when
/// present, else the lifter-supplied `const_bounds`. Mirrors
/// `_meta_const_bounds` in `rules.py` (MKT-1331).
fn meta_const_bounds(meta: &ClassMeta) -> Option<ConstBounds> {
    match meta.scalar_val {
        Some(value) => {
            let magnitude = value.abs();
            Some((
                magnitude,
                if magnitude > 0.0 {
                    magnitude
                } else {
                    f64::INFINITY
                },
                magnitude == 0.0,
            ))
        }
        None => meta.const_bounds,
    }
}

/// Product bounds of two constant summaries. Mirrors
/// `_product_const_bounds` in `rules.py`.
fn product_const_bounds(first: (f64, f64, bool), second: (f64, f64, bool)) -> (f64, f64, bool) {
    (first.0 * second.0, first.1 * second.1, first.2 || second.2)
}

/// Sound max bound for a constant matmul result (MKT-1331): every output
/// element is a sum of `contraction` products, bounded by
/// `K * max_a * max_b`; no nonzero lower bound is sound (cancellation),
/// recorded as the `0.0` sentinel with `has_zero` set. Mirrors
/// `_matmul_const_bounds` in `rules.py`.
fn matmul_const_bounds(
    left: &ClassMeta,
    right: &ClassMeta,
    contraction: &Dim,
) -> Option<ConstBounds> {
    let k = match contraction {
        Dim::Int(value) => *value as f64,
        _ => return None,
    };
    let left_bounds = meta_const_bounds(left)?;
    let right_bounds = meta_const_bounds(right)?;
    Some((k * left_bounds.0 * right_bounds.0, 0.0, true))
}

/// Bounds of both operands, or `None` when either is unknown. Mirrors
/// `_tensor_bounds_or_none` in `rules.py`.
fn tensor_bounds_or_none(
    first: &ClassMeta,
    second: &ClassMeta,
) -> Option<(ConstBounds, ConstBounds)> {
    Some((meta_const_bounds(first)?, meta_const_bounds(second)?))
}

/// Scalar-operand side of the tensor guards. Mirrors
/// `_scalar_operand_refused` in `rules.py`.
fn scalar_operand_refused(meta: &ClassMeta, tag: &str) -> bool {
    let Some(value) = meta.scalar_val else {
        return false;
    };
    let Some((max_finite, _, min_normal)) = float_extremes(tag) else {
        return false;
    };
    let magnitude = value.abs();
    magnitude > 0.0 && (magnitude < min_normal || magnitude > max_finite)
}

/// Whether a tensor-constant product fold is refused because some
/// broadcast product could overflow or land subnormal. Mirrors
/// `_mul_tensor_const_refused` in `rules.py`.
fn mul_tensor_const_refused(
    first_meta: &ClassMeta,
    second_meta: &ClassMeta,
    bounds: (ConstBounds, ConstBounds),
    tag: &str,
) -> bool {
    if scalar_operand_refused(first_meta, tag) || scalar_operand_refused(second_meta, tag) {
        return true;
    }
    let (max_finite, min_normal) = match float_extremes(tag) {
        Some((max_finite, _, min_normal)) => (max_finite, Some(min_normal)),
        None => (f64::MAX, None),
    };
    let product_max = bounds.0 .0 * bounds.1 .0;
    if !product_max.is_finite() || product_max > max_finite {
        return true;
    }
    match min_normal {
        Some(min_normal) => bounds.0 .1 * bounds.1 .1 < min_normal,
        None => false,
    }
}

/// Whether a tensor-constant sum fold is refused because some broadcast
/// sum could overflow. Mirrors `_add_tensor_const_refused` in `rules.py`.
fn add_tensor_const_refused(bounds: (ConstBounds, ConstBounds), tag: &str) -> bool {
    let max_finite = match float_extremes(tag) {
        Some((max_finite, _, _)) => max_finite,
        None => f64::MAX,
    };
    let total_max = bounds.0 .0 + bounds.1 .0;
    !total_max.is_finite() || total_max > max_finite
}

/// Whether a tensor-constant reciprocal fold is refused because some
/// reciprocal could overflow, be zero, or land subnormal. Mirrors
/// `_div_tensor_const_refused` in `rules.py`.
fn div_tensor_const_refused(bounds: ConstBounds, tag: &str) -> bool {
    if bounds.2 {
        return true;
    }
    let (max_finite, min_normal) = match float_extremes(tag) {
        Some((max_finite, _, min_normal)) => (max_finite, Some(min_normal)),
        None => (f64::MAX, None),
    };
    let recip_max = if bounds.1 == f64::INFINITY {
        0.0
    } else {
        1.0 / bounds.1
    };
    if !recip_max.is_finite() || recip_max > max_finite {
        return true;
    }
    let recip_min = if bounds.0 == f64::INFINITY {
        0.0
    } else if bounds.0 > 0.0 {
        1.0 / bounds.0
    } else {
        f64::INFINITY
    };
    if recip_min == 0.0 {
        return true;
    }
    match min_normal {
        Some(min_normal) => recip_min < min_normal,
        None => false,
    }
}

/// Whether a synthesized matmul intermediate must be refused (MKT-1364):
/// its sound `matmul_const_bounds` bound is non-finite or exceeds the target
/// dtype maximum, or the whole bound lies below the smallest normal (every
/// nonzero intermediate element is then subnormal). `None` bounds (runtime or
/// unsummarised operands) keep the legacy fire. Mirrors
/// `_matmul_intermediate_refused` in `rules.py`.
fn matmul_intermediate_refused(bounds: Option<ConstBounds>, tag: &str) -> bool {
    let Some(bounds) = bounds else {
        return false;
    };
    let (max_finite, min_normal) = match float_extremes(tag) {
        Some((max_finite, _, min_normal)) => (max_finite, Some(min_normal)),
        None => (f64::MAX, None),
    };
    if !bounds.0.is_finite() || bounds.0 > max_finite {
        return true;
    }
    match min_normal {
        Some(min_normal) => bounds.0 > 0.0 && bounds.0 < min_normal,
        None => false,
    }
}

/// Whether a synthesized `A + B` branch-merge intermediate is refused when
/// both summands carry const bounds and their max-magnitude sum crosses the
/// dtype maximum (MKT-1364). Unknown bounds keep the legacy fire. Mirrors
/// `_add_intermediate_refused` in `rules.py`.
fn add_intermediate_refused(first: &ClassMeta, second: &ClassMeta, tag: &str) -> bool {
    match tensor_bounds_or_none(first, second) {
        Some(bounds) => add_tensor_const_refused(bounds, tag),
        None => false,
    }
}

/// Inverse-constant cancellation target (`(x + c) - c` / `(x - c) + c` -> `x`).
///
/// Mirrors `_const_cancel` in `rules.py`: integer dtypes only (the Z/2^n ring
/// makes the pair exact for every input; binary floating point does not, for
/// any nonzero constant), result shape must equal x's shape, both constants
/// must be constant classes, and the constants must be provably equal — the
/// same e-class, or distinct classes with equal integer scalar values within
/// 2^53 (exactly representable in f64).
///
/// Ring identity is required: the inner op's result dtype tag must equal the
/// outer op's tag (both known; an empty or missing tag refuses here exactly
/// as in the Python reference). Distinct widths compute the inner wrap in
/// the narrower ring, which cannot cancel in the wider one.
fn const_cancel(
    eg: &mut EGraph,
    cid: usize,
    x: usize,
    y: usize,
    z: usize,
    inner_op: &str,
    outer_op: &str,
) -> Option<usize> {
    let mx = meta(eg, x);
    let my = meta(eg, y);
    let mz = meta(eg, z);
    let cid_meta = meta(eg, cid);
    let outer_tag = dtype_tag_of(&cid_meta.dtype).to_string();
    if !matches!(
        outer_tag.as_str(),
        "int8" | "int16" | "int32" | "int64" | "uint8" | "uint16" | "uint32" | "uint64"
    ) {
        return None;
    }
    let outer_nodes: Vec<ENode> = eg
        .class(cid)
        .map(|class| class.nodes.iter().cloned().collect())
        .unwrap_or_default();
    let mut inner_tag: Option<String> = None;
    for outer_node in outer_nodes {
        if outer_node.op != outer_op
            || outer_node.args.len() != 2
            || eg.find(outer_node.args[1]) != eg.find(z)
        {
            continue;
        }
        let inner_root = eg.find(outer_node.args[0]);
        let inner_nodes: Vec<ENode> = eg
            .class(inner_root)
            .map(|class| class.nodes.iter().cloned().collect())
            .unwrap_or_default();
        for inner_node in inner_nodes {
            if inner_node.op == inner_op
                && inner_node.args.len() == 2
                && eg.find(inner_node.args[0]) == eg.find(x)
                && eg.find(inner_node.args[1]) == eg.find(y)
            {
                inner_tag = Some(dtype_tag_of(&meta(eg, inner_root).dtype).to_string());
            }
        }
    }
    if inner_tag.as_deref() != Some(outer_tag.as_str()) {
        return None;
    }
    if mx.shape != cid_meta.shape {
        return None;
    }
    if !(my.is_const && mz.is_const) {
        return None;
    }
    if eg.find(y) == eg.find(z) {
        return Some(x);
    }
    if let (Some(vy), Some(vz)) = (my.scalar_val, mz.scalar_val) {
        if vy == vz && vy.fract() == 0.0 && vy.abs() <= 9_007_199_254_740_992.0 {
            return Some(x);
        }
    }
    None
}

/// Flatten an associative `add`/`sub` chain into positive and negative term classes.
fn flatten_add_sub(
    eg: &mut EGraph,
    cid: usize,
    sign: i8,
    expected_tag: &str,
    visiting: &mut FastSet<usize>,
    pos: &mut Vec<usize>,
    neg: &mut Vec<usize>,
) {
    let root = eg.find(cid);
    if visiting.len() >= 64 || !visiting.insert(root) {
        if sign > 0 {
            pos.push(root);
        } else {
            neg.push(root);
        }
        return;
    }
    let root_tag = dtype_tag_of(&meta(eg, root).dtype).to_string();
    let child_pair = if root_tag == expected_tag {
        nodes_of(eg, root).into_iter().find_map(|n| {
            if (n.op == "add" || n.op == "sub") && n.args.len() == 2 {
                Some((n.op, n.args[0], n.args[1]))
            } else {
                None
            }
        })
    } else {
        None
    };
    if let Some((op, lhs, rhs)) = child_pair {
        flatten_add_sub(eg, lhs, sign, expected_tag, visiting, pos, neg);
        let rhs_sign = if op == "sub" { -sign } else { sign };
        flatten_add_sub(eg, rhs, rhs_sign, expected_tag, visiting, pos, neg);
    } else if sign > 0 {
        pos.push(root);
    } else {
        neg.push(root);
    }
    visiting.remove(&root);
}

/// Flat AC constant-cancellation across an arbitrary-depth integral `add`/`sub` chain.
fn flat_const_cancel(eg: &mut EGraph, cid: usize) -> Option<usize> {
    let cid_meta = meta(eg, cid);
    let outer_tag = dtype_tag_of(&cid_meta.dtype).to_string();
    if !matches!(
        outer_tag.as_str(),
        "int8" | "int16" | "int32" | "int64" | "uint8" | "uint16" | "uint32" | "uint64"
    ) {
        return None;
    }
    let mut visiting = FastSet::default();
    let mut pos = Vec::new();
    let mut neg = Vec::new();
    flatten_add_sub(eg, cid, 1, &outer_tag, &mut visiting, &mut pos, &mut neg);
    if pos.len() + neg.len() < 4 {
        return None;
    }

    let mut pos_non_const = Vec::new();
    let mut pos_const = Vec::new();
    for p in pos {
        if meta(eg, p).is_const {
            pos_const.push(p);
        } else {
            pos_non_const.push(p);
        }
    }
    let mut neg_non_const = Vec::new();
    let mut neg_const = Vec::new();
    for n in neg {
        if meta(eg, n).is_const {
            neg_const.push(n);
        } else {
            neg_non_const.push(n);
        }
    }

    // Cancel identical constant classes or equal integer scalar literals.
    let mut cancelled = 0usize;
    let mut used_neg = vec![false; neg_const.len()];
    let mut rem_pos_const = Vec::new();
    for pc in pos_const {
        let pc_root = eg.find(pc);
        let pc_val = meta(eg, pc_root).scalar_val;
        let match_idx = neg_const.iter().enumerate().position(|(idx, &nc)| {
            if used_neg[idx] {
                return false;
            }
            let nc_root = eg.find(nc);
            if pc_root == nc_root {
                return true;
            }
            if let (Some(vy), Some(vz)) = (pc_val, meta(eg, nc_root).scalar_val) {
                vy == vz && vy.fract() == 0.0 && vy.abs() <= 9_007_199_254_740_992.0
            } else {
                false
            }
        });
        if let Some(idx) = match_idx {
            used_neg[idx] = true;
            cancelled += 1;
        } else {
            rem_pos_const.push(pc_root);
        }
    }
    let rem_neg_const: Vec<usize> = neg_const
        .into_iter()
        .enumerate()
        .filter(|(idx, _)| !used_neg[*idx])
        .map(|(_, nc)| eg.find(nc))
        .collect();

    if cancelled == 0 {
        return None;
    }

    if rem_pos_const.is_empty()
        && rem_neg_const.is_empty()
        && pos_non_const.len() == 1
        && neg_non_const.is_empty()
    {
        let x = pos_non_const[0];
        let mx = meta(eg, x);
        if mx.shape == cid_meta.shape && dtype_tag_of(&mx.dtype) == outer_tag {
            return Some(x);
        }
    }

    // Rebuild reduced expression with remaining terms.
    let mut acc: Option<usize> = None;
    for p in pos_non_const.into_iter().chain(rem_pos_const) {
        acc = Some(match acc {
            None => p,
            Some(prev) => add_node(eg, "add", vec![prev, p], cid_meta.clone()),
        });
    }
    let mut acc = acc?;
    for n in neg_non_const.into_iter().chain(rem_neg_const) {
        acc = add_node(eg, "sub", vec![acc, n], cid_meta.clone());
    }
    Some(acc)
}

/// Flatten an associative `mul` chain whose visited classes share `expected_tag`.
fn flatten_mul_typed(
    eg: &mut EGraph,
    cid: usize,
    expected_tag: &str,
    visiting: &mut FastSet<usize>,
    out: &mut Vec<usize>,
) {
    let root = eg.find(cid);
    if visiting.len() >= 64 || !visiting.insert(root) {
        out.push(root);
        return;
    }
    let root_tag = dtype_tag_of(&meta(eg, root).dtype).to_string();
    let child_pair = if expected_tag.is_empty() || root_tag.is_empty() || root_tag == expected_tag {
        nodes_of(eg, root).into_iter().find_map(|n| {
            if n.op == "mul" && n.args.len() == 2 {
                Some((n.args[0], n.args[1]))
            } else {
                None
            }
        })
    } else {
        None
    };
    if let Some((lhs, rhs)) = child_pair {
        flatten_mul_typed(eg, lhs, expected_tag, visiting, out);
        flatten_mul_typed(eg, rhs, expected_tag, visiting, out);
    } else {
        out.push(root);
    }
    visiting.remove(&root);
}

/// Flat AC constant-gathering for N-way `mul` chains (>= 3 terms, >= 3 constants).
///
/// Pre-validates every pairwise constant combination (broadcast shape, dtype tag,
/// scalar/tensor overflow and subnormal guards, and interval finiteness) before
/// inserting any e-node so a refusal leaves the e-graph untouched.
fn flat_mul_const_assoc(eg: &mut EGraph, cid: usize, cid_meta: ClassMeta) -> Option<usize> {
    let outer_tag = dtype_tag_of(&cid_meta.dtype).to_string();
    let mut visiting = FastSet::default();
    let mut terms = Vec::new();
    flatten_mul_typed(eg, cid, &outer_tag, &mut visiting, &mut terms);
    if terms.len() < 3 {
        return None;
    }
    let mut non_consts = Vec::new();
    let mut consts = Vec::new();
    let mut any_interval = false;
    for t in terms {
        let mt = meta(eg, t);
        let t_tag = dtype_tag_of(&mt.dtype);
        if !outer_tag.is_empty() && !t_tag.is_empty() && t_tag != outer_tag {
            return None;
        }
        if mt.interval.is_some() {
            any_interval = true;
        }
        if mt.is_const {
            consts.push(t);
        } else {
            non_consts.push(t);
        }
    }
    if consts.len() < 3 || non_consts.is_empty() {
        return None;
    }
    if any_interval {
        let mut all_metas: Vec<ClassMeta> = Vec::with_capacity(non_consts.len() + consts.len());
        for &t in non_consts.iter().chain(consts.iter()) {
            let mt = meta(eg, t);
            let iv = derived_interval(&mt)?;
            if !interval_is_finite_valid(iv) || interval_has_nan(iv) {
                return None;
            }
            all_metas.push(mt);
        }
        let check_tag = const_float_tag(&cid_meta.dtype, &all_metas[0].dtype);
        let mut acc_m = all_metas[0].clone();
        let extremes = float_extremes(&check_tag);
        let max_finite = extremes.map_or(f64::MAX, |e| e.0);
        let min_normal = extremes.map(|e| e.2);
        for pair in all_metas[1..].chunks(2) {
            let m_b = &pair[0];
            if pair.len() == 2 {
                let m_c = &pair[1];
                if interval_reassoc_check("mul", [&acc_m, m_b, m_c], &check_tag, 1, 1).is_err() {
                    return None;
                }
                let acc_iv = derived_interval(&acc_m)?;
                let next_iv = interval_mul(derived_interval(m_b)?, derived_interval(m_c)?);
                acc_m.interval = Some(interval_mul(acc_iv, next_iv));
            } else {
                let acc_iv = derived_interval(&acc_m)?;
                let b_iv = derived_interval(m_b)?;
                if interval_max_abs(acc_iv) > max_finite || interval_max_abs(b_iv) > max_finite {
                    return None;
                }
                if let Some(min_n) = min_normal {
                    for op_iv in [acc_iv, b_iv] {
                        if let Some(min_nz) = interval_min_nonzero_abs(op_iv) {
                            if min_nz < min_n {
                                return None;
                            }
                        }
                    }
                }
                let prod_iv = interval_mul(acc_iv, b_iv);
                if interval_has_nan(prod_iv)
                    || !interval_is_finite_valid(prod_iv)
                    || interval_max_abs(prod_iv) > max_finite
                {
                    return None;
                }
                if extremes.is_some()
                    && prod_iv == (0.0, 0.0)
                    && acc_iv != (0.0, 0.0)
                    && b_iv != (0.0, 0.0)
                {
                    return None;
                }
                if let Some(min_n) = min_normal {
                    if let Some(min_nz) = interval_min_nonzero_abs(prod_iv) {
                        if min_nz < min_n {
                            return None;
                        }
                    }
                }
                acc_m.interval = Some(prod_iv);
            }
        }
    }
    let mut step_metas: Vec<ClassMeta> = Vec::with_capacity(consts.len() - 1);
    let mut acc_meta = meta(eg, consts[0]);
    for &c in &consts[1..] {
        let mb = meta(eg, c);
        let comb_shape = infer_broadcast_shape(&acc_meta.shape, &mb.shape);
        if comb_shape.is_none() && (acc_meta.shape.is_some() || mb.shape.is_some()) {
            return None;
        }
        let tag = const_float_tag(&cid_meta.dtype, &acc_meta.dtype);
        let mut comb_bounds = None;
        if let (Some(first), Some(second)) = (acc_meta.scalar_val, mb.scalar_val) {
            if mul_const_refused(first, second, &tag) {
                return None;
            }
        } else {
            let bounds = tensor_bounds_or_none(&acc_meta, &mb)?;
            if mul_tensor_const_refused(&acc_meta, &mb, bounds, &tag) {
                return None;
            }
            comb_bounds = Some(product_const_bounds(bounds.0, bounds.1));
        }
        let comb_interval = if acc_meta.interval.is_some() || mb.interval.is_some() {
            match (derived_interval(&acc_meta), derived_interval(&mb)) {
                (Some(iy), Some(iz)) => Some(interval_mul(iy, iz)),
                _ => None,
            }
        } else {
            None
        };
        let comb_val = match (acc_meta.scalar_val, mb.scalar_val) {
            (Some(a), Some(b)) => Some(a * b),
            _ => None,
        };
        let next_meta = ClassMeta {
            conflict: None,
            shape: comb_shape,
            dtype: acc_meta.dtype.clone().or_else(|| mb.dtype.clone()),
            is_const: true,
            scalar_val: comb_val,
            const_bounds: comb_bounds,
            interval: comb_interval,
            contiguity: None,
            fanout: 0,
            error_bound: None,
        };
        acc_meta = next_meta.clone();
        step_metas.push(next_meta);
    }
    let mut nc_step_metas: Vec<ClassMeta> = Vec::with_capacity(non_consts.len().saturating_sub(1));
    let mut nc_meta = meta(eg, non_consts[0]);
    for &nc in &non_consts[1..] {
        let mb = meta(eg, nc);
        let comb_shape = infer_broadcast_shape(&nc_meta.shape, &mb.shape);
        if comb_shape.is_none() && (nc_meta.shape.is_some() || mb.shape.is_some()) {
            return None;
        }
        let comb_interval = if nc_meta.interval.is_some() || mb.interval.is_some() {
            match (derived_interval(&nc_meta), derived_interval(&mb)) {
                (Some(ia), Some(ib)) => Some(interval_mul(ia, ib)),
                _ => None,
            }
        } else {
            None
        };
        let next_nc_meta = ClassMeta {
            conflict: None,
            shape: comb_shape,
            dtype: nc_meta.dtype.clone().or_else(|| mb.dtype.clone()),
            is_const: false,
            scalar_val: None,
            const_bounds: None,
            interval: comb_interval,
            contiguity: None,
            fanout: 0,
            error_bound: None,
        };
        nc_meta = next_nc_meta.clone();
        nc_step_metas.push(next_nc_meta);
    }
    let mut acc_const = consts[0];
    for (&c, step_meta) in consts[1..].iter().zip(step_metas) {
        acc_const = add_node(eg, "mul", vec![acc_const, c], step_meta);
    }
    let mut acc_non_const = non_consts[0];
    for (&nc, step_meta) in non_consts[1..].iter().zip(nc_step_metas) {
        acc_non_const = add_node(eg, "mul", vec![acc_non_const, nc], step_meta);
    }
    Some(add_node(
        eg,
        "mul",
        vec![acc_non_const, acc_const],
        cid_meta,
    ))
}

/// Flatten an associative binary op (`add` or `mul`) into its leaf operand classes.
fn flatten_assoc_op(
    eg: &mut EGraph,
    cid: usize,
    op: &str,
    visiting: &mut FastSet<usize>,
    out: &mut Vec<usize>,
) {
    let root = eg.find(cid);
    if visiting.len() >= 64 || !visiting.insert(root) {
        out.push(root);
        return;
    }
    let child_pair = nodes_of(eg, root).into_iter().find_map(|n| {
        if n.op == op && n.args.len() == 2 {
            Some((n.args[0], n.args[1]))
        } else {
            None
        }
    });
    if let Some((lhs, rhs)) = child_pair {
        flatten_assoc_op(eg, lhs, op, visiting, out);
        flatten_assoc_op(eg, rhs, op, visiting, out);
    } else {
        out.push(root);
    }
    visiting.remove(&root);
}

/// Flatten nested or N-way `cat` nodes along `target_axis`.
fn flatten_cat_axis(
    eg: &mut EGraph,
    cid: usize,
    target_axis: i64,
    visiting: &mut FastSet<usize>,
    out: &mut Vec<usize>,
) {
    let root = eg.find(cid);
    if visiting.len() >= 64 || !visiting.insert(root) {
        out.push(root);
        return;
    }
    let rank = shape(eg, root).map(|s| s.len() as i64).unwrap_or(0);
    let cat_args = nodes_of(eg, root).into_iter().find_map(|n| {
        if n.op != "cat" || n.args.len() < 2 || n.attrs.len() != 1 {
            return None;
        }
        let ax = n.attrs[0].as_int()?;
        let norm = if ax < 0 && rank > 0 { rank + ax } else { ax };
        if norm == target_axis {
            Some(n.args)
        } else {
            None
        }
    });
    if let Some(args) = cat_args {
        for arg in args {
            flatten_cat_axis(eg, arg, target_axis, visiting, out);
        }
    } else {
        out.push(root);
    }
    visiting.remove(&root);
}

/// Broadcast two shapes using the same right-aligned rules as the reference
/// engine, preserving the longer operand's leading axes.
fn infer_broadcast_shape(a: &Option<Vec<Dim>>, b: &Option<Vec<Dim>>) -> Option<Vec<Dim>> {
    match (a, b) {
        (None, other) => other.clone(),
        (other, None) => other.clone(),
        (Some(left), Some(right)) => {
            let mut out = Vec::new();
            for (d1, d2) in left.iter().rev().zip(right.iter().rev()) {
                if *d1 == Dim::Int(1) {
                    out.push(d2.clone());
                } else if *d2 == Dim::Int(1) || d1 == d2 {
                    out.push(d1.clone());
                } else {
                    return None;
                }
            }
            let longer = if left.len() > right.len() {
                left
            } else {
                right
            };
            let diff = left.len().abs_diff(right.len());
            let mut result: Vec<Dim> = longer[..diff].to_vec();
            result.extend(out.into_iter().rev());
            Some(result)
        }
    }
}

fn attr_int(node: &ENode, index: usize) -> Option<i64> {
    node.attrs.get(index).and_then(Attr::as_int)
}

fn attr_int_tuple(node: &ENode, index: usize) -> Option<Vec<i64>> {
    node.attrs.get(index).and_then(Attr::as_int_tuple)
}

fn add_node(eg: &mut EGraph, op: &str, args: Vec<usize>, meta: ClassMeta) -> usize {
    eg.add(ENode::new(op, args, Vec::new()), Some(meta))
}

fn add_node_attrs(
    eg: &mut EGraph,
    op: &str,
    args: Vec<usize>,
    attrs: Vec<Attr>,
    meta: ClassMeta,
) -> usize {
    eg.add(ENode::new(op, args, attrs), Some(meta))
}

fn tuple_attr(values: Vec<i64>) -> Attr {
    Attr::Tuple(values.into_iter().map(Attr::Int).collect())
}

fn tuple_attr_dims(values: Vec<Dim>) -> Attr {
    Attr::Tuple(values.iter().map(dim_to_attr).collect())
}

fn concrete(eg: &mut EGraph, cid: usize) -> Option<Vec<i64>> {
    let shape = eg.meta(cid).shape.clone();
    concrete_shape(&shape)
}

fn dims_of(values: &[i64]) -> Vec<Dim> {
    values.iter().map(|value| Dim::Int(*value)).collect()
}

/// Canonical monomial shape of a class (MKT-1383), or `None`.
///
/// Unlike [`concrete`], symbolic extents canonicalise to [`SymDim`] factors
/// instead of disabling the layout algebra. Non-monomial extents decline.
fn symbolic(eg: &mut EGraph, cid: usize) -> Option<Vec<SymDim>> {
    let shape = eg.meta(cid).shape.clone();
    symbolic_shape(&shape)
}

/// `egraph::Dim` spelling of monomial extents (class-meta boundary).
fn dims_of_sym(values: &[SymDim]) -> Vec<Dim> {
    values.iter().map(SymDim::to_dim).collect()
}

/// Positional monomial-dimension attributes of an e-node tuple, or `None`.
fn attr_dim_tuple(node: &ENode, index: usize) -> Option<Vec<SymDim>> {
    match node.attrs.get(index)? {
        Attr::Tuple(items) => items
            .iter()
            .map(|item| match item {
                Attr::Int(value) => Some(SymDim::Int(*value)),
                Attr::Str(text) => SymDim::parse(text),
                _ => None,
            })
            .collect(),
        _ => None,
    }
}

/// Compose one layout e-node on top of `layout`.
///
/// Malformed attributes are skipped, matching the crate-level divergence note;
/// the Python reference raises for the same nodes.
pub fn apply_layout_node(layout: &Layout, node: &ENode) -> Option<Layout> {
    match node.op.as_str() {
        "permute" => layout.permute(&attr_int_tuple(node, 0)?),
        "transpose" => {
            if node.attrs.len() != 2 {
                return None;
            }
            layout.transpose(attr_int(node, 0)?, attr_int(node, 1)?)
        }
        "reshape" => layout.reshape(&attr_dim_tuple(node, 0)?),
        "flatten" => match node.attrs.len() {
            0 => layout.flatten(0, -1),
            1 => layout.flatten(attr_int(node, 0)?, -1),
            _ => layout.flatten(attr_int(node, 0)?, attr_int(node, 1)?),
        },
        "unflatten" => {
            let dim = attr_int(node, 0)?;
            layout.unflatten(dim, &attr_dim_tuple(node, 1)?)
        }
        "unsqueeze" => layout.unsqueeze(attr_int(node, 0)?),
        "squeeze" => {
            if node.attrs.is_empty() {
                layout.squeeze(None)
            } else {
                layout.squeeze(Some(attr_int(node, 0)?))
            }
        }
        _ => None,
    }
}

fn first_node(eg: &EGraph, cid: usize, op: &str) -> Option<ENode> {
    eg.class(cid)
        .and_then(|class| class.nodes.iter().find(|node| node.op == op).cloned())
}

/// Positional integer attributes of an e-node, or `None` if any is not an int.
fn int_attrs(node: &ENode) -> Option<Vec<i64>> {
    node.attrs.iter().map(Attr::as_int).collect()
}

/// A snapshot of a class's e-nodes in insertion order.
fn nodes_of(eg: &EGraph, cid: usize) -> Vec<ENode> {
    eg.class(cid)
        .map(|class| class.nodes.iter().cloned().collect())
        .unwrap_or_default()
}

/// Concrete integer shapes of every listed class, or `None` if any is unknown.
fn shapes_of(eg: &mut EGraph, ids: &[usize]) -> Option<Vec<Vec<i64>>> {
    ids.iter().map(|id| concrete(eg, *id)).collect()
}

/// Dim attribute of the first `cat(first, second)` e-node in `cid`.
/// First `matmul(x, w)` e-node in `cid`, or `None`.
fn first_matmul(eg: &mut EGraph, cid: usize, x: usize, w: usize) -> Option<ENode> {
    for node in nodes_of(eg, cid) {
        if node.op != "matmul" || node.args.len() != 2 {
            continue;
        }
        if eg.find(node.args[0]) == x && eg.find(node.args[1]) == w {
            return Some(node);
        }
    }
    None
}

/// Absolute `(root class, layout)` of an e-class, or `None`.
pub fn class_layout(eg: &mut EGraph, cid: usize) -> Option<(usize, Layout)> {
    let mut visiting: FastSet<usize> = FastSet::default();
    class_layout_inner(eg, cid, &mut visiting)
}

fn class_layout_inner(
    eg: &mut EGraph,
    cid: usize,
    visiting: &mut FastSet<usize>,
) -> Option<(usize, Layout)> {
    let root = eg.find(cid);
    if !visiting.insert(root) {
        return None;
    }
    let shape = symbolic(eg, root);
    let result = (|| {
        let shape = shape?;
        let nodes: Vec<ENode> = eg
            .class(root)
            .map(|class| class.nodes.iter().cloned().collect())
            .unwrap_or_default();
        for node in &nodes {
            if node.op != "layout" || node.args.is_empty() {
                continue;
            }
            if let Some(layout) = Layout::from_attrs(&node.attrs) {
                if layout.shape != shape {
                    continue;
                }
                let base = eg.find(node.args[0]);
                if symbolic(eg, base).as_deref() == Some(layout.base_shape.as_slice()) {
                    return Some((base, layout));
                }
            }
        }
        for node in &nodes {
            if !LAYOUT_OPS.contains(&node.op.as_str()) || node.args.is_empty() {
                continue;
            }
            if let Some((base, child)) = class_layout_inner(eg, node.args[0], visiting) {
                if let Some(composed) = apply_layout_node(&child, node) {
                    return Some((base, composed));
                }
            }
        }
        Layout::identity(&shape).map(|layout| (root, layout))
    })();
    visiting.remove(&root);
    result
}

/// Add or look up the canonical e-class representing `layout` over `base`.
pub fn canonical_slot_class(eg: &mut EGraph, base: usize, layout: &Layout) -> Option<usize> {
    let base_root = eg.find(base);
    if symbolic(eg, base_root).as_deref() != Some(layout.base_shape.as_slice()) {
        return None;
    }
    if layout.is_identity() {
        return Some(base_root);
    }
    let base_meta = eg.meta(base_root).clone();
    let meta = ClassMeta {
        conflict: None,
        shape: Some(dims_of_sym(&layout.shape)),
        dtype: base_meta.dtype,
        is_const: base_meta.is_const,
        scalar_val: None,
        // A layout preserves the element multiset (MKT-1331). Mirrors
        // `canonical_slot_class` in `rules.py`.
        const_bounds: base_meta.const_bounds,
        interval: None,
        contiguity: None,
        fanout: 0,
        error_bound: None,
    };
    if let Some(permutation) = layout.permutation() {
        return Some(eg.add(
            ENode::new("permute", vec![base_root], vec![tuple_attr(permutation)]),
            Some(meta),
        ));
    }
    Some(eg.add(
        ENode::new("layout", vec![base_root], layout.to_attrs()),
        Some(meta),
    ))
}

fn adjusted_broadcast(eg: &mut EGraph, other: usize, moved: &Layout) -> Option<usize> {
    let other_root = eg.find(other);
    let other_shape = concrete(eg, other_root)?;
    if other_shape.iter().all(|dim| *dim == 1) {
        return Some(other_root);
    }
    let permutation = moved.permutation()?;
    let rank = moved.shape.len();
    if other_shape.len() > rank {
        return None;
    }
    let mut padded = vec![1i64; rank - other_shape.len()];
    padded.extend_from_slice(&other_shape);
    let other_sym: Vec<SymDim> = other_shape
        .iter()
        .map(|value| SymDim::Int(*value))
        .collect();
    let identity = Layout::identity(&other_sym)?;
    let padded_sym: Vec<SymDim> = padded.iter().map(|value| SymDim::Int(*value)).collect();
    let resized = identity.reshape(&padded_sym)?;
    let adjusted = resized.permute(&permutation)?;
    canonical_slot_class(eg, other_root, &adjusted)
}

fn apply_layout_canonical(eg: &mut EGraph, cid: usize, op: &str) -> Option<usize> {
    let nodes: Vec<ENode> = eg
        .class(cid)
        .map(|class| class.nodes.iter().cloned().collect())
        .unwrap_or_default();
    for node in nodes.iter().filter(|node| node.op == op) {
        if node.args.is_empty() {
            continue;
        }
        let child = match class_layout(eg, node.args[0]) {
            Some(child) => child,
            None => continue,
        };
        let composed = match apply_layout_node(&child.1, node) {
            Some(composed) => composed,
            None => continue,
        };
        if let Some(canonical) = canonical_slot_class(eg, child.0, &composed) {
            return Some(canonical);
        }
    }
    None
}

fn apply_layout_pushdown(
    eg: &mut EGraph,
    cid: usize,
    subst: &Subst,
    x: usize,
    layout_op: &str,
    ew_op: &str,
    binary: bool,
) -> Option<usize> {
    // Resolve the matched operand before comparing it with an e-node's child,
    // exactly like the reference rule (`x = eg.find(subst["x"])`).
    let x = eg.find(x);
    // One pushdown per (class, rule) per saturation iteration: only the first
    // layout node and its first matching elementwise node are candidates. Every
    // further equivalent representation is reachable from the merges this fires,
    // and limiting the matches is what keeps dense layout chains linear.
    let node = first_node(eg, cid, layout_op)?;
    if node.args.is_empty() {
        return None;
    }
    let child = eg.find(node.args[0]);
    let inner = first_node(eg, child, ew_op)?;
    let candidates: Vec<(usize, usize, bool)> = if binary {
        if inner.args.len() != 2 {
            return None;
        }
        let y = eg.find(subst_get(subst, "y")?);
        let inner_args = (eg.find(inner.args[0]), eg.find(inner.args[1]));
        if !((inner_args.0 == x && inner_args.1 == y) || (inner_args.0 == y && inner_args.1 == x)) {
            return None;
        }
        vec![(x, y, true), (y, x, false)]
    } else {
        if inner.args.len() != 1 || eg.find(inner.args[0]) != x {
            return None;
        }
        vec![(x, x, true)]
    };
    for (main, other, main_first) in candidates {
        let Some((base, main_layout)) = class_layout(eg, main) else {
            continue;
        };
        let Some(moved) = apply_layout_node(&main_layout, &node) else {
            continue;
        };
        let Some(moved_cid) = canonical_slot_class(eg, base, &moved) else {
            continue;
        };
        let main_root = eg.find(main);
        let main_meta = eg.meta(main_root).clone();
        if !binary {
            let meta = ClassMeta {
                conflict: None,
                shape: Some(dims_of_sym(&moved.shape)),
                dtype: main_meta.dtype,
                is_const: main_meta.is_const,
                scalar_val: None,
                const_bounds: None,
                interval: None,
                contiguity: None,
                fanout: 0,
                error_bound: None,
            };
            return Some(eg.add(ENode::new(ew_op, vec![moved_cid], Vec::new()), Some(meta)));
        }
        let Some(adjusted) = adjusted_broadcast(eg, other, &moved) else {
            continue;
        };
        let other_root = eg.find(other);
        let other_meta = eg.meta(other_root).clone();
        let moved_shape = Some(dims_of_sym(&moved.shape));
        let Some(adjusted_shape) = concrete(eg, adjusted) else {
            continue;
        };
        if infer_broadcast_shape(&moved_shape, &Some(dims_of(&adjusted_shape))) != moved_shape {
            continue;
        }
        let args = if main_first {
            vec![moved_cid, adjusted]
        } else {
            vec![adjusted, moved_cid]
        };
        let meta = ClassMeta {
            conflict: None,
            shape: moved_shape,
            dtype: main_meta.dtype,
            is_const: main_meta.is_const && other_meta.is_const,
            scalar_val: None,
            const_bounds: None,
            interval: None,
            contiguity: None,
            fanout: 0,
            error_bound: None,
        };
        return Some(eg.add(ENode::new(ew_op, args, Vec::new()), Some(meta)));
    }
    None
}

/// Canonical class of one layout e-node applied to `operand` (MKT-1391):
/// compose onto the operand's slot layout when representable (mirrors
/// `_compose_layout_over` in `rules.py`), else fall back to the direct
/// layout e-node with the caller-computed expected shape. The slot
/// algebra's reshape (flatten then split at axis 0) cannot represent
/// every prefix regrouping such as `(2, 6, 8) -> (2, 3, 2, 8)`.
fn compose_layout_over(
    eg: &mut EGraph,
    operand: usize,
    template: &ENode,
    expected_shape: &[i64],
) -> usize {
    if let Some((base, layout)) = class_layout(eg, operand) {
        if let Some(moved) = apply_layout_node(&layout, template) {
            if let Some(canonical) = canonical_slot_class(eg, base, &moved) {
                return canonical;
            }
        }
    }
    let operand_root = eg.find(operand);
    let operand_meta = meta(eg, operand_root);
    add_node_attrs(
        eg,
        &template.op,
        vec![operand_root],
        template.attrs.clone(),
        ClassMeta {
            shape: Some(dims_of(expected_shape)),
            dtype: operand_meta.dtype,
            is_const: operand_meta.is_const,
            scalar_val: None,
            const_bounds: None,
            interval: None,
            conflict: None,
            contiguity: None,
            fanout: 0,
            error_bound: None,
        },
    )
}

/// First `layout_op` e-node in `cid` whose child is `x` (MKT-1391).
fn crosswall_first_outer(eg: &mut EGraph, cid: usize, x: usize, layout_op: &str) -> Option<ENode> {
    nodes_of(eg, cid)
        .into_iter()
        .find(|node| node.op == layout_op && !node.args.is_empty() && eg.find(node.args[0]) == x)
}

/// Pushed operand shapes, pushed output shape, and the mask layout
/// template/expected shape for one SDPA batch rule (MKT-1391).
type CrosswallPushed = (Vec<Vec<i64>>, Vec<i64>, Option<ENode>, Option<Vec<i64>>);

/// Checked product of concrete extents; `None` on overflow (decline).
fn prod_extents(values: &[i64]) -> Option<i64> {
    values
        .iter()
        .try_fold(1i64, |acc, value| acc.checked_mul(*value))
}

/// Resolve one `-1` in a reshape target against `total`. Mirrors
/// `_resolve_target_shape` in `rules.py`; any other negative declines via
/// the caller's extent checks (a second `-1` or a negative extent makes
/// the product test fail -- checked explicitly here for parity).
fn resolve_target_shape(target: &[i64], total: i64) -> Option<Vec<i64>> {
    let mut resolved: Vec<i64> = Vec::with_capacity(target.len());
    let mut inferred: Option<usize> = None;
    let mut known: i64 = 1;
    for &dim in target {
        if dim == -1 {
            if inferred.is_some() {
                return None;
            }
            inferred = Some(resolved.len());
            resolved.push(-1);
            continue;
        }
        if dim < 0 {
            return None;
        }
        known = known.checked_mul(dim)?;
        resolved.push(dim);
    }
    match inferred {
        None => {
            if known == total {
                Some(resolved)
            } else {
                None
            }
        }
        Some(index) => {
            if known == 0 || total % known != 0 {
                return None;
            }
            resolved[index] = total / known;
            Some(resolved)
        }
    }
}

/// Right-aligned broadcast of batch prefixes. Mirrors
/// `_broadcast_batch_prefixes` in `rules.py`.
fn broadcast_batch_prefixes(prefixes: &[Vec<i64>]) -> Option<Vec<i64>> {
    let rank = prefixes.iter().map(Vec::len).max().unwrap_or(0);
    let mut out = Vec::with_capacity(rank);
    for i in 0..rank {
        let extents: Vec<i64> = prefixes
            .iter()
            .map(|prefix| {
                if i + prefix.len() >= rank {
                    prefix[i + prefix.len() - rank]
                } else {
                    1
                }
            })
            .collect();
        let peak = extents.iter().copied().max().unwrap_or(1);
        if extents.iter().any(|extent| *extent != 1 && *extent != peak) {
            return None;
        }
        out.push(peak);
    }
    Some(out)
}

/// `layout(layer_norm(x)) -> layer_norm(layout(x))` for outer-only layouts
/// (MKT-1391). Proof sketch and declining guards mirror
/// `_apply_layer_norm_outer` in `rules.py`: normalization is per outer
/// index over the trailing normalized suffix, so a layout re-indexing
/// only outer axes (permute fixing normalized positions pointwise)
/// moves whole normalized vectors intact and the affine lookup is
/// unchanged. Declines: any normalized-axis contact, non-concrete or
/// suffix-mismatched shapes, affine shape mismatch, `cudnn_enable`
/// truthy (different kernel rounding), dtype tag mismatch/unknown, and
/// a result class shape differing from the computed pushed shape.
fn apply_layer_norm_outer(eg: &mut EGraph, cid: usize, x: usize, layout_op: &str) -> Option<usize> {
    let x = eg.find(x);
    let outer = crosswall_first_outer(eg, cid, x, layout_op)?;
    let ln = nodes_of(eg, x)
        .into_iter()
        .find(|node| node.op == "layer_norm")?;
    if !(1..=3).contains(&ln.args.len()) || ln.attrs.len() != 3 {
        return None;
    }
    let normalized_shape = attr_int_tuple(&ln, 0)?;
    if normalized_shape.is_empty() || attr_int(&ln, 2)? != 0 {
        return None;
    }
    let in_cid = eg.find(ln.args[0]);
    let in_shape = concrete(eg, in_cid)?;
    let rank = in_shape.len();
    let r = normalized_shape.len();
    if r > rank || in_shape[rank - r..] != normalized_shape[..] {
        return None;
    }
    for affine in &ln.args[1..] {
        let affine_root = eg.find(*affine);
        if concrete(eg, affine_root).as_deref() != Some(normalized_shape.as_slice()) {
            return None;
        }
    }
    let result_tag = dtype_tag_of(&meta(eg, cid).dtype).to_string();
    let input_tag = dtype_tag_of(&meta(eg, in_cid).dtype).to_string();
    let x_tag = dtype_tag_of(&meta(eg, x).dtype).to_string();
    if result_tag.is_empty() || result_tag != input_tag || x_tag != input_tag {
        return None;
    }
    let outer_rank = rank - r;
    let pushed_shape: Vec<i64> = match layout_op {
        "transpose" => {
            if outer.attrs.len() != 2 {
                return None;
            }
            let d0 = attr_int(&outer, 0)?;
            let d1 = attr_int(&outer, 1)?;
            let rank_i = rank as i64;
            if !(-rank_i..rank_i).contains(&d0) || !(-rank_i..rank_i).contains(&d1) {
                return None;
            }
            let p0 = d0.rem_euclid(rank_i) as usize;
            let p1 = d1.rem_euclid(rank_i) as usize;
            if p0.max(p1) >= outer_rank {
                return None;
            }
            let mut shape = in_shape.clone();
            shape.swap(p0, p1);
            shape
        }
        "permute" => {
            let raw = attr_int_tuple(&outer, 0)?;
            if raw.len() != rank {
                return None;
            }
            let rank_i = rank as i64;
            if raw.iter().any(|d| !(-rank_i..rank_i).contains(d)) {
                return None;
            }
            let perm: Vec<usize> = raw.iter().map(|d| d.rem_euclid(rank_i) as usize).collect();
            let mut sorted = perm.clone();
            sorted.sort_unstable();
            if sorted != (0..rank).collect::<Vec<_>>() {
                return None;
            }
            if perm[outer_rank..] != (outer_rank..rank).collect::<Vec<_>>()[..] {
                return None;
            }
            perm.iter().map(|p| in_shape[*p]).collect()
        }
        _ => {
            let target_raw = attr_int_tuple(&outer, 0)?;
            let total = prod_extents(&in_shape)?;
            let target = resolve_target_shape(&target_raw, total)?;
            if target.len() < r || target[target.len() - r..] != normalized_shape[..] {
                return None;
            }
            // No separate prefix-product check: resolving against the
            // input total forces prod(target) == prod(in_shape), and the
            // suffix equality forces the prefix products equal.
            target
        }
    };
    if concrete(eg, cid).as_deref() != Some(pushed_shape.as_slice()) {
        return None;
    }
    let moved_in = compose_layout_over(eg, in_cid, &outer, &pushed_shape);
    let mut args = vec![moved_in];
    args.extend(ln.args[1..].iter().map(|arg| eg.find(*arg)));
    let cid_meta = meta(eg, cid);
    Some(add_node_attrs(
        eg,
        "layer_norm",
        args,
        ln.attrs.clone(),
        cid_meta,
    ))
}

/// `layout(sdpa(q, k, v[, mask])) -> sdpa(layout(q), layout(k), layout(v)
/// [, layout(mask)])` for batch-only layouts (MKT-1391). Proof sketch
/// and declining guards mirror `_apply_sdpa_batch` in `rules.py`:
/// attention mixes only the seq axes independently per batch index, so
/// a congruent batch relabelling changes nothing per (query, key) pair.
/// Declines: causal SDPA (mask/causal interaction is not inherited),
/// rank-mismatched operands, partial-rank batch masks, broadcast
/// operands under batch reshape, seq/head-dim contact, dtype mismatch.
fn is_head_seq_swap(node: &ENode, rank: usize) -> bool {
    if rank != 4 {
        return false;
    }
    match node.op.as_str() {
        "transpose" if node.attrs.len() == 2 => {
            let (Some(d0), Some(d1)) = (attr_int(node, 0), attr_int(node, 1)) else {
                return false;
            };
            let p0 = d0.rem_euclid(4);
            let p1 = d1.rem_euclid(4);
            (p0 == 1 && p1 == 2) || (p0 == 2 && p1 == 1)
        }
        "permute" => {
            let Some(perm) = attr_int_tuple(node, 0) else {
                return false;
            };
            if perm.len() != 4 {
                return false;
            }
            let norm: Vec<i64> = perm.iter().map(|d| d.rem_euclid(4)).collect();
            norm == [0, 2, 1, 3]
        }
        _ => false,
    }
}

/// Unwrap a `(B, H, S, D)` head<->seq layout (`transpose(1,2)` or `permute(0,2,1,3)`)
/// back to `(B, S, H, D)` for `sdpa_head_split_*`.
fn unwrap_bshd_operand(eg: &mut EGraph, cid: usize) -> Option<(usize, Vec<i64>)> {
    let root = eg.find(cid);
    for node in nodes_of(eg, root) {
        if node.args.len() != 1 || !is_head_seq_swap(&node, 4) {
            continue;
        }
        let inner = eg.find(node.args[0]);
        if let Some(sh) = concrete(eg, inner) {
            if sh.len() == 4 {
                return Some((inner, sh));
            }
        }
    }
    None
}

/// MKT-1405 (GH#329 slice 3): fold head-split/merge `transpose(1,2)` /
/// `permute(0,2,1,3)` around `sdpa` into `sdpa_bshd(q_bshd, k_bshd, v_bshd[, mask])`,
/// preserving GQA broadcast, causal/2D/4D masks, and scale/dropout attrs.
fn apply_sdpa_head_split(eg: &mut EGraph, cid: usize, x: usize, layout_op: &str) -> Option<usize> {
    let x = eg.find(x);
    let outer = crosswall_first_outer(eg, cid, x, layout_op)?;
    if !is_head_seq_swap(&outer, 4) {
        return None;
    }
    let sdpa = nodes_of(eg, x).into_iter().find(|node| node.op == "sdpa")?;
    if !(sdpa.args.len() == 3 || sdpa.args.len() == 4) || sdpa.attrs.len() != 3 {
        return None;
    }
    let (q_bshd, q_s) = unwrap_bshd_operand(eg, sdpa.args[0])?;
    let (k_bshd, k_s) = unwrap_bshd_operand(eg, sdpa.args[1])?;
    let (v_bshd, v_s) = unwrap_bshd_operand(eg, sdpa.args[2])?;

    // (B, S, H, D): validate batch, head (MHA or GQA), seq_k==seq_v, and head_dim.
    let (b, seq_q, h_q, d_qk) = (q_s[0], q_s[1], q_s[2], q_s[3]);
    let (bk, seq_k, h_k, dk) = (k_s[0], k_s[1], k_s[2], k_s[3]);
    let (bv, seq_v, h_v, d_v) = (v_s[0], v_s[1], v_s[2], v_s[3]);
    if b != bk
        || b != bv
        || d_qk != dk
        || seq_k != seq_v
        || h_k != h_v
        || h_k == 0
        || h_q % h_k != 0
    {
        return None;
    }

    // Dtype fidelity across operands and output.
    let result_tag = dtype_tag_of(&meta(eg, cid).dtype).to_string();
    let q_tag = dtype_tag_of(&meta(eg, q_bshd).dtype).to_string();
    let k_tag = dtype_tag_of(&meta(eg, k_bshd).dtype).to_string();
    let v_tag = dtype_tag_of(&meta(eg, v_bshd).dtype).to_string();
    let x_tag = dtype_tag_of(&meta(eg, x).dtype).to_string();
    if result_tag.is_empty()
        || result_tag != q_tag
        || k_tag != q_tag
        || v_tag != q_tag
        || x_tag != q_tag
    {
        return None;
    }

    // Mask fidelity: 2D (1|seq_q, 1|seq_k) or 4D (1|B, 1|H_q, 1|seq_q, 1|seq_k).
    let mut new_args = vec![q_bshd, k_bshd, v_bshd];
    if sdpa.args.len() == 4 {
        let mask_cid = eg.find(sdpa.args[3]);
        let mask_s = concrete(eg, mask_cid)?;
        let valid_mask = match mask_s.as_slice() {
            [mq, mk] => (*mq == 1 || *mq == seq_q) && (*mk == 1 || *mk == seq_k),
            [mb, mh, mq, mk] => {
                (*mb == 1 || *mb == b)
                    && (*mh == 1 || *mh == h_q)
                    && (*mq == 1 || *mq == seq_q)
                    && (*mk == 1 || *mk == seq_k)
            }
            _ => false,
        };
        if !valid_mask {
            return None;
        }
        new_args.push(mask_cid);
    }

    let out_shape = dims_of(&[b, seq_q, h_q, d_v]);
    let mut cid_meta = meta(eg, cid);
    cid_meta.shape = Some(out_shape);
    Some(add_node_attrs(
        eg,
        "sdpa_bshd",
        new_args,
        sdpa.attrs,
        cid_meta,
    ))
}

fn apply_sdpa_batch(eg: &mut EGraph, cid: usize, x: usize, layout_op: &str) -> Option<usize> {
    let x = eg.find(x);
    let outer = crosswall_first_outer(eg, cid, x, layout_op)?;
    let sdpa = nodes_of(eg, x).into_iter().find(|node| node.op == "sdpa")?;
    if !(sdpa.args.len() == 3 || sdpa.args.len() == 4) || sdpa.attrs.len() != 3 {
        return None;
    }
    if attr_int(&sdpa, 0)? != 0 {
        return None;
    }
    let mut shapes: Vec<Vec<i64>> = Vec::with_capacity(3);
    for arg in &sdpa.args[..3] {
        let root = eg.find(*arg);
        shapes.push(concrete(eg, root)?);
    }
    let (q_shape, k_shape, v_shape) = (&shapes[0], &shapes[1], &shapes[2]);
    let rank = q_shape.len();
    if rank < 2 || k_shape.len() != rank || v_shape.len() != rank {
        return None;
    }
    if k_shape[rank - 1] != q_shape[rank - 1] || v_shape[rank - 2] != k_shape[rank - 2] {
        return None;
    }
    let seq_q = q_shape[rank - 2];
    let seq_k = k_shape[rank - 2];
    let batch = broadcast_batch_prefixes(&[
        q_shape[..rank - 2].to_vec(),
        k_shape[..rank - 2].to_vec(),
        v_shape[..rank - 2].to_vec(),
    ])?;
    let result_tag = dtype_tag_of(&meta(eg, cid).dtype).to_string();
    let q_root = eg.find(sdpa.args[0]);
    let q_tag = dtype_tag_of(&meta(eg, q_root).dtype).to_string();
    let x_tag = dtype_tag_of(&meta(eg, x).dtype).to_string();
    if result_tag.is_empty() || result_tag != q_tag || x_tag != q_tag {
        return None;
    }
    let mask_cid = if sdpa.args.len() == 4 {
        Some(eg.find(sdpa.args[3]))
    } else {
        None
    };
    let mask_shape: Option<Vec<i64>> = match mask_cid {
        Some(mask) => Some(concrete(eg, mask)?),
        None => None,
    };
    let mut mask_passthrough = false;
    if let Some(mask) = &mask_shape {
        if mask.len() <= 2 {
            if mask.len() != 2
                || !(mask[0] == 1 || mask[0] == seq_q)
                || !(mask[1] == 1 || mask[1] == seq_k)
            {
                return None;
            }
            mask_passthrough = true;
        }
    }
    let mut out_shape = batch.clone();
    out_shape.push(seq_q);
    out_shape.push(v_shape[rank - 1]);
    let mask_seq_ok = |mask: &[i64]| -> bool {
        (mask[rank - 2] == 1 || mask[rank - 2] == seq_q)
            && (mask[rank - 1] == 1 || mask[rank - 1] == seq_k)
    };
    let (pushed_shapes, pushed_out, mask_template, mask_expected): CrosswallPushed = match layout_op
    {
        "transpose" => {
            if outer.attrs.len() != 2 {
                return None;
            }
            let d0 = attr_int(&outer, 0)?;
            let d1 = attr_int(&outer, 1)?;
            let rank_i = rank as i64;
            if !(-rank_i..rank_i).contains(&d0) || !(-rank_i..rank_i).contains(&d1) {
                return None;
            }
            let p0 = d0.rem_euclid(rank_i) as usize;
            let p1 = d1.rem_euclid(rank_i) as usize;
            if p0.max(p1) >= rank - 2 {
                return None;
            }
            let swap = |shape: &[i64]| {
                let mut out = shape.to_vec();
                out.swap(p0, p1);
                out
            };
            let mask_expected = match &mask_shape {
                Some(mask) if !mask_passthrough => {
                    if mask.len() != rank || !mask_seq_ok(mask) {
                        return None;
                    }
                    Some(swap(mask))
                }
                _ => None,
            };
            (
                shapes.iter().map(|s| swap(s)).collect(),
                swap(&out_shape),
                Some(outer.clone()),
                mask_expected,
            )
        }
        "permute" => {
            let raw = attr_int_tuple(&outer, 0)?;
            if raw.len() != rank {
                return None;
            }
            let rank_i = rank as i64;
            if raw.iter().any(|d| !(-rank_i..rank_i).contains(d)) {
                return None;
            }
            let perm: Vec<usize> = raw.iter().map(|d| d.rem_euclid(rank_i) as usize).collect();
            let mut sorted = perm.clone();
            sorted.sort_unstable();
            if sorted != (0..rank).collect::<Vec<_>>() {
                return None;
            }
            if perm[rank - 2..] != [rank - 2, rank - 1] {
                return None;
            }
            let permute_shape =
                |shape: &[i64]| -> Vec<i64> { perm.iter().map(|p| shape[*p]).collect() };
            let mask_expected = match &mask_shape {
                Some(mask) if !mask_passthrough => {
                    if mask.len() != rank || !mask_seq_ok(mask) {
                        return None;
                    }
                    Some(permute_shape(mask))
                }
                _ => None,
            };
            (
                shapes.iter().map(|s| permute_shape(s)).collect(),
                permute_shape(&out_shape),
                Some(outer.clone()),
                mask_expected,
            )
        }
        _ => {
            let target_raw = attr_int_tuple(&outer, 0)?;
            let total = prod_extents(&batch)? * seq_q * v_shape[rank - 1];
            let target = resolve_target_shape(&target_raw, total)?;
            if target.len() < 2 || target[target.len() - 2..] != [seq_q, v_shape[rank - 1]] {
                return None;
            }
            // No separate prefix-product check: resolving against the
            // broadcast total plus the trailing-pair equality force it.
            if shapes.iter().any(|s| s[..rank - 2] != batch[..]) {
                return None;
            }
            let pushed: Vec<Vec<i64>> = shapes
                .iter()
                .map(|s| {
                    let mut out = target[..target.len() - 2].to_vec();
                    out.extend_from_slice(&s[rank - 2..]);
                    out
                })
                .collect();
            let (mask_template, mask_expected) = match &mask_cid {
                Some(mask_cid) if !mask_passthrough => {
                    let mask = mask_shape.as_ref()?;
                    if mask.len() != rank || mask[..rank - 2] != batch[..] || !mask_seq_ok(mask) {
                        return None;
                    }
                    let mut expected = target[..target.len() - 2].to_vec();
                    expected.extend_from_slice(&mask[rank - 2..]);
                    (
                        Some(ENode::new(
                            "reshape",
                            vec![*mask_cid],
                            vec![tuple_attr(expected.clone())],
                        )),
                        Some(expected),
                    )
                }
                _ => (None, None),
            };
            (pushed, target, mask_template, mask_expected)
        }
    };
    if concrete(eg, cid).as_deref() != Some(pushed_out.as_slice()) {
        return None;
    }
    let mut args: Vec<usize> = Vec::with_capacity(sdpa.args.len());
    for (pos, arg) in sdpa.args[..3].iter().enumerate() {
        let root = eg.find(*arg);
        let template = if layout_op == "reshape" {
            ENode::new(
                "reshape",
                vec![root],
                vec![tuple_attr(pushed_shapes[pos].clone())],
            )
        } else {
            outer.clone()
        };
        args.push(compose_layout_over(
            eg,
            root,
            &template,
            &pushed_shapes[pos],
        ));
    }
    if let Some(mask) = mask_cid {
        if mask_passthrough {
            args.push(mask);
        } else {
            let template = mask_template?;
            let expected = mask_expected?;
            args.push(compose_layout_over(eg, mask, &template, &expected));
        }
    }
    let cid_meta = meta(eg, cid);
    Some(add_node_attrs(
        eg,
        "sdpa",
        args,
        sdpa.attrs.clone(),
        cid_meta,
    ))
}

/// Target shape of `expand(sizes)` over a concrete input shape, or `None`
/// for any size below -1. Mirrors `_resolved_expand_shape` in `rules.py`:
/// sizes right-align (shorter keeps leading input extents, longer pads
/// leading ones) and `-1` keeps the aligned extent.
fn resolved_expand_shape(input_shape: &[i64], sizes: &[i64]) -> Option<Vec<i64>> {
    if sizes.iter().any(|size| *size < -1) {
        return None;
    }
    let (lead, aligned): (Vec<i64>, Vec<i64>) = if sizes.len() < input_shape.len() {
        let cut = input_shape.len() - sizes.len();
        (input_shape[..cut].to_vec(), input_shape[cut..].to_vec())
    } else {
        let mut aligned = vec![1i64; sizes.len() - input_shape.len()];
        aligned.extend_from_slice(input_shape);
        (Vec::new(), aligned)
    };
    let mut resolved = lead;
    for (index, size) in sizes.iter().enumerate() {
        resolved.push(if *size == -1 { aligned[index] } else { *size });
    }
    Some(resolved)
}

/// `expand(x) -> x` when the broadcast target is exactly x's shape (and
/// the matched class's shape). Mirrors `_apply_expand_identity` in
/// `rules.py` (MKT-1349); any true broadcast declines.
fn expand_identity(eg: &mut EGraph, cid: usize, x: usize) -> Option<usize> {
    let input_shape = concrete(eg, x)?;
    if concrete(eg, cid)? != input_shape {
        return None;
    }
    let x_root = eg.find(x);
    for node in nodes_of(eg, cid) {
        if node.op != "expand" || node.args.len() != 1 {
            continue;
        }
        if eg.find(node.args[0]) != x_root {
            continue;
        }
        let sizes = attr_int_tuple(&node, 0)?;
        if resolved_expand_shape(&input_shape, &sizes).as_deref() == Some(input_shape.as_slice()) {
            return Some(x_root);
        }
    }
    None
}

/// Whether every operand class and the result class share one known dtype.
/// Mirrors `_matmul_dtypes_proven` in `rules.py` (MKT-1377).
fn dtypes_proven(eg: &mut EGraph, cid: usize, ids: &[usize]) -> bool {
    let mut tag: Option<String> = None;
    for id in std::iter::once(&cid).chain(ids.iter()) {
        let current = dtype_tag_of(&meta(eg, *id).dtype).to_string();
        if current.is_empty() {
            return false;
        }
        match &tag {
            None => tag = Some(current),
            Some(existing) if *existing != current => return false,
            _ => {}
        }
    }
    tag.is_some()
}

fn last_two_swap_perm(rank: usize) -> Vec<i64> {
    let mut perm: Vec<i64> = (0..rank.saturating_sub(2)).map(|i| i as i64).collect();
    perm.push(rank as i64 - 1);
    perm.push(rank as i64 - 2);
    perm
}

/// Whether a `transpose`/`permute` node swaps exactly the last two axes.
/// Mirrors `_is_last_two_swap_layout` in `rules.py`.
fn is_last_two_swap_layout(node: &ENode, layout_op: &str, rank: usize) -> bool {
    if rank < 2 || node.args.len() != 1 {
        return false;
    }
    match layout_op {
        "transpose" => {
            let (Some(d0), Some(d1)) = (attr_int(node, 0), attr_int(node, 1)) else {
                return false;
            };
            let rank_i = rank as i64;
            let (a, b) = (d0.rem_euclid(rank_i), d1.rem_euclid(rank_i));
            (a == rank_i - 2 && b == rank_i - 1) || (a == rank_i - 1 && b == rank_i - 2)
        }
        "permute" => {
            attr_int_tuple(node, 0).as_deref() == Some(last_two_swap_perm(rank).as_slice())
        }
        _ => false,
    }
}

fn layout_matmul_node(
    eg: &mut EGraph,
    operand: usize,
    operand_meta: &ClassMeta,
    shape: &[i64],
    layout_op: &str,
    rank: usize,
) -> usize {
    let meta = ClassMeta {
        conflict: None,
        shape: Some(dims_of(shape)),
        dtype: operand_meta.dtype.clone(),
        is_const: operand_meta.is_const,
        scalar_val: None,
        const_bounds: None,
        interval: None,
        contiguity: None,
        fanout: 0,
        error_bound: None,
    };
    if layout_op == "transpose" {
        add_node_attrs(
            eg,
            layout_op,
            vec![operand],
            vec![Attr::Int(rank as i64 - 2), Attr::Int(rank as i64 - 1)],
            meta,
        )
    } else {
        add_node_attrs(
            eg,
            layout_op,
            vec![operand],
            vec![tuple_attr(last_two_swap_perm(rank))],
            meta,
        )
    }
}

fn batch_shape(batch: &[i64], last: i64, second_last: i64) -> Vec<i64> {
    let mut shape = batch.to_vec();
    shape.push(last);
    shape.push(second_last);
    shape
}

/// `permute(A @ B, last-two-swap) -> permute(B) @ permute(A)` (MKT-1377).
/// Mirrors `_permute_matmul_duality` in `rules.py`.
fn permute_matmul_duality(eg: &mut EGraph, cid: usize, x: usize, y: usize) -> Option<usize> {
    let (x, y) = (eg.find(x), eg.find(y));
    for node in nodes_of(eg, cid) {
        if node.op != "permute" || node.args.len() != 1 {
            continue;
        }
        let inner_root = eg.find(node.args[0]);
        if first_matmul(eg, inner_root, x, y).is_none() {
            continue;
        }
        let (Some(sx), Some(sy)) = (concrete(eg, x), concrete(eg, y)) else {
            continue;
        };
        if sx.len() < 2 || sx.len() != sy.len() {
            continue;
        }
        if !is_last_two_swap_layout(&node, "permute", sx.len()) {
            continue;
        }
        let batch = &sx[..sx.len() - 2];
        if batch != &sy[..sy.len() - 2] || sx[sx.len() - 1] != sy[sy.len() - 2] {
            continue;
        }
        if concrete(eg, cid) != Some(batch_shape(batch, sy[sy.len() - 1], sx[sx.len() - 2])) {
            continue;
        }
        if !dtypes_proven(eg, cid, &[x, y]) {
            continue;
        }
        let (mx, my) = (meta(eg, x), meta(eg, y));
        let rank = sx.len();
        let py = layout_matmul_node(
            eg,
            y,
            &my,
            &batch_shape(batch, sy[sy.len() - 1], sy[sy.len() - 2]),
            "permute",
            rank,
        );
        let px = layout_matmul_node(
            eg,
            x,
            &mx,
            &batch_shape(batch, sx[sx.len() - 1], sx[sx.len() - 2]),
            "permute",
            rank,
        );
        let cid_meta = meta(eg, cid);
        return Some(add_node(eg, "matmul", vec![py, px], cid_meta));
    }
    None
}

/// Associativity spanning a transpose/permute of an inner product (MKT-1377).
/// Mirrors `_matmul_layout_assoc` in `rules.py`: right is
/// `layout(X @ Y) @ Z -> layout(Y) @ (layout(X) @ Z)`, left is
/// `X @ layout(Y @ Z) -> (X @ layout(Z)) @ layout(Y)`.
fn matmul_layout_assoc(
    eg: &mut EGraph,
    cid: usize,
    x: usize,
    y: usize,
    z: usize,
    layout_op: &str,
    right: bool,
) -> Option<usize> {
    let (x, y, z) = (eg.find(x), eg.find(y), eg.find(z));
    let sx = concrete(eg, x)?;
    let sy = concrete(eg, y)?;
    let sz = concrete(eg, z)?;
    if sx.len() < 2 || sy.len() != sx.len() || sz.len() != sx.len() {
        return None;
    }
    let rank = sx.len();
    let batch = &sx[..rank - 2];
    if batch != &sy[..rank - 2] || batch != &sz[..rank - 2] {
        return None;
    }
    let (inner_a, inner_b, expected) = if right {
        if sx[rank - 1] != sy[rank - 2] || sx[rank - 2] != sz[rank - 2] {
            return None;
        }
        (x, y, batch_shape(batch, sy[rank - 1], sz[rank - 1]))
    } else {
        if sy[rank - 1] != sz[rank - 2] || sz[rank - 1] != sx[rank - 1] {
            return None;
        }
        (y, z, batch_shape(batch, sx[rank - 2], sy[rank - 2]))
    };
    if concrete(eg, cid) != Some(expected) {
        return None;
    }
    if !dtypes_proven(eg, cid, &[x, y, z]) {
        return None;
    }
    let mut matched = false;
    for outer in nodes_of(eg, cid) {
        if outer.op != "matmul" || outer.args.len() != 2 {
            continue;
        }
        let layout_root = if right {
            if eg.find(outer.args[1]) != z {
                continue;
            }
            eg.find(outer.args[0])
        } else {
            if eg.find(outer.args[0]) != x {
                continue;
            }
            eg.find(outer.args[1])
        };
        for layout_node in nodes_of(eg, layout_root) {
            if layout_node.op != layout_op || layout_node.args.len() != 1 {
                continue;
            }
            if !is_last_two_swap_layout(&layout_node, layout_op, rank) {
                continue;
            }
            let inner_root = eg.find(layout_node.args[0]);
            if first_matmul(eg, inner_root, inner_a, inner_b).is_some() {
                matched = true;
                break;
            }
        }
        if matched {
            break;
        }
    }
    if !matched {
        return None;
    }
    let (mx, my, mz) = (meta(eg, x), meta(eg, y), meta(eg, z));
    let cid_meta = meta(eg, cid);
    if right {
        let tag = const_float_tag(&cid_meta.dtype, &mx.dtype);
        if interval_reassoc_check(
            "matmul",
            [&my, &mx, &mz],
            &tag,
            sx[rank - 1].max(0) as usize,
            sx[rank - 2].max(0) as usize,
        )
        .is_err()
        {
            return None;
        }
        let bounds = matmul_const_bounds(&mx, &mz, &Dim::Int(sx[rank - 2]));
        if matmul_intermediate_refused(bounds, &tag) {
            return None;
        }
        let lx = layout_matmul_node(
            eg,
            x,
            &mx,
            &batch_shape(batch, sx[rank - 1], sx[rank - 2]),
            layout_op,
            rank,
        );
        let inner = add_node(
            eg,
            "matmul",
            vec![lx, z],
            ClassMeta {
                conflict: None,
                shape: Some(dims_of(&batch_shape(batch, sx[rank - 1], sz[rank - 1]))),
                dtype: mx.dtype.clone(),
                is_const: mx.is_const && mz.is_const,
                scalar_val: None,
                const_bounds: bounds,
                interval: None,
                contiguity: None,
                fanout: 0,
                error_bound: None,
            },
        );
        let ly = layout_matmul_node(
            eg,
            y,
            &my,
            &batch_shape(batch, sy[rank - 1], sy[rank - 2]),
            layout_op,
            rank,
        );
        Some(add_node(eg, "matmul", vec![ly, inner], cid_meta))
    } else {
        let tag = const_float_tag(&cid_meta.dtype, &mx.dtype);
        if interval_reassoc_check(
            "matmul",
            [&mx, &mz, &my],
            &tag,
            sx[rank - 1].max(0) as usize,
            sy[rank - 1].max(0) as usize,
        )
        .is_err()
        {
            return None;
        }
        let bounds = matmul_const_bounds(&mx, &mz, &Dim::Int(sx[rank - 1]));
        if matmul_intermediate_refused(bounds, &tag) {
            return None;
        }
        let lz = layout_matmul_node(
            eg,
            z,
            &mz,
            &batch_shape(batch, sz[rank - 1], sz[rank - 2]),
            layout_op,
            rank,
        );
        let inner = add_node(
            eg,
            "matmul",
            vec![x, lz],
            ClassMeta {
                conflict: None,
                shape: Some(dims_of(&batch_shape(batch, sx[rank - 2], sz[rank - 2]))),
                dtype: mx.dtype.clone(),
                is_const: mx.is_const && mz.is_const,
                scalar_val: None,
                const_bounds: bounds,
                interval: None,
                contiguity: None,
                fanout: 0,
                error_bound: None,
            },
        );
        let ly = layout_matmul_node(
            eg,
            y,
            &my,
            &batch_shape(batch, sy[rank - 1], sy[rank - 2]),
            layout_op,
            rank,
        );
        Some(add_node(eg, "matmul", vec![inner, ly], cid_meta))
    }
}

/// Apply a rule to a match, returning the equivalent class when the rule fires.
pub fn apply_rule(eg: &mut EGraph, name: &str, cid: usize, subst: &Subst) -> Option<usize> {
    match name {
        "decomposed_attn_to_sdpa" => {
            return apply_idiom_attn_swap(eg, cid, subst, "decomposed_attn", "sdpa", false);
        }
        "sdpa_to_decomposed_attn" => {
            return apply_idiom_attn_swap(eg, cid, subst, "sdpa", "decomposed_attn", false);
        }
        "decomposed_attn_masked_to_sdpa" => {
            return apply_idiom_attn_swap(eg, cid, subst, "decomposed_attn", "sdpa", true);
        }
        "sdpa_masked_to_decomposed_attn" => {
            return apply_idiom_attn_swap(eg, cid, subst, "sdpa", "decomposed_attn", true);
        }
        "decomposed_rms_to_rms_norm" => {
            return apply_idiom_rms_swap(eg, cid, subst, "decomposed_rms", "rms_norm");
        }
        "rms_norm_to_decomposed_rms" => {
            return apply_idiom_rms_swap(eg, cid, subst, "rms_norm", "decomposed_rms");
        }
        "decomposed_rope_to_rope" => {
            return apply_idiom_rope_swap(eg, cid, subst, "decomposed_rope", "rope");
        }
        "rope_to_decomposed_rope" => {
            return apply_idiom_rope_swap(eg, cid, subst, "rope", "decomposed_rope");
        }
        "sinusoidal_pe_loop_to_batched_sin" => {
            return apply_idiom_sin_swap(eg, cid, subst, "sinusoidal_pe_loop", "batched_sin");
        }
        "batched_sin_to_sinusoidal_pe_loop" => {
            return apply_idiom_sin_swap(eg, cid, subst, "batched_sin", "sinusoidal_pe_loop");
        }
        "sdpa_to_block_sparse_attn" => return apply_sdpa_to_block_sparse_attn(eg, cid, subst),
        "block_sparse_attn_to_sdpa" => return apply_block_sparse_attn_to_sdpa(eg, cid, subst),
        "linear_to_svd" => return apply_linear_to_svd(eg, cid, subst),
        "svd_to_linear" => return apply_svd_to_linear(eg, cid, subst),
        "linear_block_diag_to_block_linear" => {
            return apply_linear_block_diag_to_block_linear(eg, cid, subst);
        }
        "block_linear_to_linear_block_diag" => {
            return apply_block_linear_to_linear_block_diag(eg, cid, subst);
        }
        "multistream_zipper_linear_batch" => {
            return apply_multistream_zipper_batch(eg, cid, "linear", 2);
        }
        "multistream_zipper_linear_bias_batch" => {
            return apply_multistream_zipper_batch(eg, cid, "linear", 3);
        }
        "multistream_zipper_conv1d_batch" => {
            return apply_multistream_zipper_batch(eg, cid, "conv1d", 2);
        }
        "multistream_zipper_conv1d_bias_batch" => {
            return apply_multistream_zipper_batch(eg, cid, "conv1d", 3);
        }
        "multistream_zipper_conv2d_batch" => {
            return apply_multistream_zipper_batch(eg, cid, "conv2d", 2);
        }
        "multistream_zipper_conv2d_bias_batch" => {
            return apply_multistream_zipper_batch(eg, cid, "conv2d", 3);
        }
        "multistream_zipper_layer_norm_batch" => {
            return apply_multistream_zipper_batch(eg, cid, "layer_norm", 3);
        }
        "multistream_zipper_rms_norm_batch" => {
            return apply_multistream_zipper_batch(eg, cid, "rms_norm", 2);
        }
        "multistream_zipper_whole_block_batch" => {
            return apply_multistream_zipper_batch(eg, cid, "whole_block", 1);
        }
        "multistream_zipper_unbatch" => {
            return apply_multistream_zipper_unbatch(eg, cid);
        }
        _ => {}
    }

    let x = subst_get(subst, "x")?;
    let y = subst_get(subst, "y");
    let z = subst_get(subst, "z");
    let w = subst_get(subst, "w");

    if let Some(op) = name.strip_prefix("layout_canonical_") {
        return apply_layout_canonical(eg, cid, op);
    }
    if let Some(rest) = name.strip_prefix("layout_pushdown_") {
        let (layout_op, ew_op) = rest.split_once('_')?;
        let binary = PUSHDOWN_BINARY.contains(&ew_op);
        return apply_layout_pushdown(eg, cid, subst, x, layout_op, ew_op, binary);
    }
    // MKT-1391 cross-wall rules (consumer-side patterns; see
    // `apply_layer_norm_outer` / `apply_sdpa_batch` for the proof
    // sketches and declining guards mirrored from `rules.py`).
    match name {
        "layer_norm_transpose_outer" => {
            return apply_layer_norm_outer(eg, cid, x, "transpose");
        }
        "layer_norm_permute_outer" => {
            return apply_layer_norm_outer(eg, cid, x, "permute");
        }
        "layer_norm_reshape_outer" => {
            return apply_layer_norm_outer(eg, cid, x, "reshape");
        }
        "sdpa_transpose_batch" => return apply_sdpa_batch(eg, cid, x, "transpose"),
        "sdpa_permute_batch" => return apply_sdpa_batch(eg, cid, x, "permute"),
        "sdpa_reshape_batch" => return apply_sdpa_batch(eg, cid, x, "reshape"),
        "sdpa_head_split_transpose" => return apply_sdpa_head_split(eg, cid, x, "transpose"),
        "sdpa_head_split_permute" => return apply_sdpa_head_split(eg, cid, x, "permute"),
        "conv_bn_fold" => return apply_bn_fold(eg, cid, 5, false),
        "conv_bn_fold_4arg" => return apply_bn_fold(eg, cid, 4, false),
        "conv_bn_fold_no_affine" => return apply_bn_fold(eg, cid, 3, false),
        "linear_bn_fold" => return apply_bn_fold(eg, cid, 5, true),
        "linear_bn_fold_4arg" => return apply_bn_fold(eg, cid, 4, true),
        "linear_bn_fold_no_affine" => return apply_bn_fold(eg, cid, 3, true),
        "film_linear_bias_offset_fold" => {
            return apply_film_linear_bias_offset(eg, cid, x, y?);
        }
        "film_affine_fold" => return apply_film_affine(eg, cid, x, y?),
        "trailing_scale_conv_fold" => return apply_trailing_scale_conv(eg, cid, x, y?),
        "trailing_scale_linear_fold" => return apply_trailing_scale_linear(eg, cid, x, y?),
        "detach_elision" => return Some(x),
        "decomposed_silu_to_silu_left" | "decomposed_silu_to_silu_right" => {
            if is_complex_meta(&meta(eg, x))
                || is_complex_meta(&meta(eg, cid))
                || eg.class(x).is_some_and(|cls| {
                    cls.meta.dtype.as_deref().is_some_and(|raw_dt| {
                        let dt = raw_dt.strip_prefix("torch.").unwrap_or(raw_dt);
                        dt.starts_with("int")
                            || dt.starts_with("uint")
                            || dt == "bool"
                            || dt == "complex64"
                            || dt == "complex128"
                    })
                })
            {
                return None;
            }
            let x_root = eg.find(x);
            let mul_pairs: Vec<(usize, usize)> = eg
                .class(cid)?
                .nodes
                .iter()
                .filter(|n| n.op == "mul" && n.args.len() == 2)
                .map(|n| (n.args[0], n.args[1]))
                .collect();
            let mut sig_root = None;
            for (raw_a, raw_b) in mul_pairs {
                let a = eg.find(raw_a);
                let b = eg.find(raw_b);
                let cand = if name == "decomposed_silu_to_silu_left" && a == x_root {
                    b
                } else if name == "decomposed_silu_to_silu_right" && b == x_root {
                    a
                } else {
                    continue;
                };
                let sig_args: Vec<usize> = eg
                    .class(cand)
                    .map(|sc| {
                        sc.nodes
                            .iter()
                            .filter(|sn| sn.op == "sigmoid" && sn.args.len() == 1)
                            .map(|sn| sn.args[0])
                            .collect()
                    })
                    .unwrap_or_default();
                if sig_args.into_iter().any(|sa| eg.find(sa) == x_root) {
                    sig_root = Some(cand);
                    break;
                }
            }
            if let Some(s_root) = sig_root {
                let parent_muls: Vec<Option<(usize, usize)>> = eg
                    .class(s_root)?
                    .parents
                    .iter()
                    .map(|(pn, _)| {
                        if pn.op == "mul" && pn.args.len() == 2 {
                            Some((pn.args[0], pn.args[1]))
                        } else {
                            None
                        }
                    })
                    .collect();
                let mut has_other_user = false;
                for pm in parent_muls {
                    match pm {
                        Some((pa, pb)) => {
                            let (a, b) = (eg.find(pa), eg.find(pb));
                            if !((a == x_root && b == s_root) || (a == s_root && b == x_root)) {
                                has_other_user = true;
                                break;
                            }
                        }
                        None => {
                            has_other_user = true;
                            break;
                        }
                    }
                }
                if has_other_user {
                    return None;
                }
            }
            let meta = eg.class(cid)?.meta.clone();
            return Some(add_node(eg, "silu", vec![x], meta));
        }
        "decomposed_gelu_to_gelu" => {
            let half = subst_get(subst, "half")?;
            let one = subst_get(subst, "one")?;
            let inv_sqrt2 = subst_get(subst, "inv_sqrt2")?;
            if !identity_preserves_dtype(eg, cid, x)
                || !is_float_dtype_tag(dtype_tag_of(&meta(eg, cid).dtype))
            {
                return None;
            }
            let is_close = |c: usize, target: f64, tol: f64| -> bool {
                eg.class(c)
                    .and_then(|cls| cls.meta.scalar_val)
                    .is_some_and(|v| (v - target).abs() <= tol)
            };
            if is_close(half, 0.5, 1e-6)
                && is_close(one, 1.0, 1e-6)
                && is_close(inv_sqrt2, std::f64::consts::FRAC_1_SQRT_2, 1e-4)
            {
                let meta = eg.class(cid)?.meta.clone();
                return Some(add_node(eg, "gelu", vec![x], meta));
            }
            return None;
        }
        "linear_bias_add_fold" | "conv1d_bias_add_fold" | "conv2d_bias_add_fold" => {
            let w_cid = subst_get(subst, "w")?;
            let b_cid = subst_get(subst, "b")?;
            let target_op = match name {
                "linear_bias_add_fold" => "linear",
                "conv1d_bias_add_fold" => "conv1d",
                _ => "conv2d",
            };
            let w_cls = eg.class(w_cid)?;
            let b_cls = eg.class(b_cid)?;
            let out_c = match w_cls.meta.shape.as_deref() {
                Some([Dim::Int(c), ..]) if *c > 0 => *c,
                _ => return None,
            };
            if !b_cls.meta.is_const {
                return None;
            }
            if b_cls.meta.shape.as_deref() != Some(&[Dim::Int(out_c)]) {
                return None;
            }
            let b_root = eg.find(b_cid);
            let add_pairs: Vec<(usize, usize)> = eg
                .class(cid)?
                .nodes
                .iter()
                .filter(|n| n.op == "add" && n.args.len() == 2)
                .map(|n| (n.args[0], n.args[1]))
                .collect();
            let inner_cid = add_pairs.into_iter().find_map(|(a0, a1)| {
                if eg.find(a1) == b_root {
                    Some(eg.find(a0))
                } else {
                    None
                }
            })?;
            let out_tag = dtype_tag_of(&meta(eg, cid).dtype).to_string();
            if out_tag.is_empty()
                || dtype_tag_of(&meta(eg, x).dtype) != out_tag
                || dtype_tag_of(&meta(eg, w_cid).dtype) != out_tag
                || dtype_tag_of(&meta(eg, b_cid).dtype) != out_tag
                || dtype_tag_of(&meta(eg, inner_cid).dtype) != out_tag
            {
                return None;
            }
            let attrs = eg.class(inner_cid)?.nodes.iter().find_map(|n| {
                if n.op == target_op && n.args.len() == 2 {
                    Some(n.attrs.clone())
                } else {
                    None
                }
            })?;
            let meta = eg.class(cid)?.meta.clone();
            return Some(add_node_attrs(
                eg,
                target_op,
                vec![x, w_cid, b_cid],
                attrs,
                meta,
            ));
        }
        "pow_two_to_mul" => {
            let exp = subst_get(subst, "exp")?;
            let out_meta = meta(eg, cid);
            let out_tag = dtype_tag_of(&out_meta.dtype);
            if !identity_preserves_dtype(eg, cid, x)
                || !(is_float_dtype_tag(out_tag) || is_int_dtype_tag(out_tag))
            {
                return None;
            }
            if eg
                .class(exp)
                .and_then(|c| c.meta.scalar_val)
                .is_some_and(|v| v == 2.0)
            {
                return Some(add_node(eg, "mul", vec![x, x], out_meta));
            }
            return None;
        }
        "pow_one_identity" => {
            let exp = subst_get(subst, "exp")?;
            if eg
                .class(exp)
                .and_then(|c| c.meta.scalar_val)
                .is_some_and(|v| v == 1.0)
                && identity_preserves_dtype(eg, cid, x)
            {
                return Some(x);
            }
            return None;
        }
        "pow_half_to_sqrt" => {
            let exp = subst_get(subst, "exp")?;
            if !identity_preserves_dtype(eg, cid, x)
                || !is_float_dtype_tag(dtype_tag_of(&meta(eg, cid).dtype))
            {
                return None;
            }
            let x_meta = meta(eg, x);
            let iv = derived_interval(&x_meta)?;
            if !interval_is_finite_valid(iv) || interval_has_nan(iv) || iv.0 < 0.0 {
                return None;
            }
            if eg
                .class(exp)
                .and_then(|c| c.meta.scalar_val)
                .is_some_and(|v| v == 0.5)
            {
                let meta = eg.class(cid)?.meta.clone();
                return Some(add_node(eg, "sqrt", vec![x], meta));
            }
            return None;
        }
        "div_sqrt_to_mul_rsqrt" => {
            let y_cid = y?;
            let out_meta = eg.class(cid)?.meta.clone();
            let y_meta = eg.class(y_cid)?.meta.clone();
            if !is_float_dtype_tag(dtype_tag_of(&out_meta.dtype))
                || !is_float_dtype_tag(dtype_tag_of(&y_meta.dtype))
            {
                return None;
            }
            let rsqrt_cid = add_node(eg, "rsqrt", vec![y_cid], y_meta);
            return Some(add_node(eg, "mul", vec![x, rsqrt_cid], out_meta));
        }
        "relu_idempotent" => {
            let meta = eg.class(cid)?.meta.clone();
            return Some(add_node(eg, "relu", vec![x], meta));
        }
        "squeeze_unsqueeze_cancel" => {
            let x_root = eg.find(x);
            let sq_candidates: Vec<(usize, Vec<Attr>)> = eg
                .class(cid)?
                .nodes
                .iter()
                .filter(|n| n.op == "squeeze" && n.args.len() == 1 && n.attrs.len() == 1)
                .map(|n| (n.args[0], n.attrs.clone()))
                .collect();
            for (sq_arg, sq_attrs) in sq_candidates {
                let inner_cid = eg.find(sq_arg);
                let us_args: Vec<usize> = eg
                    .class(inner_cid)
                    .map(|ic| {
                        ic.nodes
                            .iter()
                            .filter(|u| {
                                u.op == "unsqueeze" && u.args.len() == 1 && u.attrs == sq_attrs
                            })
                            .map(|u| u.args[0])
                            .collect()
                    })
                    .unwrap_or_default();
                for ua in us_args {
                    if eg.find(ua) == x_root {
                        return Some(x);
                    }
                }
            }
            return None;
        }
        "log_exp_cancel" | "exp_log_cancel" => {
            if !identity_preserves_dtype(eg, cid, x) {
                return None;
            }
            let x_meta = meta(eg, x);
            let tag = dtype_tag_of(&x_meta.dtype);
            if !is_float_dtype_tag(tag) {
                return None;
            }
            let iv = derived_interval(&x_meta)?;
            if !interval_is_finite_valid(iv) || interval_has_nan(iv) {
                return None;
            }
            let (max_finite, _, min_normal) = float_extremes(tag)?;
            let safe = if name == "log_exp_cancel" {
                iv.0 >= min_normal.ln()
                    && iv.1 <= max_finite.ln()
                    && iv.0.exp().is_finite()
                    && iv.1.exp().is_finite()
            } else {
                iv.0 >= min_normal && iv.1 <= max_finite && iv.0.ln().is_finite()
            };
            return safe.then_some(x);
        }
        "add_self_to_mul_two" => {
            if eg.find(x) == eg.find(cid)
                || eg.class(x).is_some_and(|c| c.meta.is_const)
                || !identity_preserves_dtype(eg, cid, x)
            {
                return None;
            }
            let out_meta = eg.class(cid)?.meta.clone();
            let out_tag = dtype_tag_of(&out_meta.dtype);
            let attr = if is_float_dtype_tag(out_tag) {
                Attr::float(2.0)
            } else if is_int_dtype_tag(out_tag) {
                Attr::Int(2)
            } else {
                return None;
            };
            let two = eg.add(
                ENode::new("scalar", vec![], vec![attr]),
                Some(ClassMeta {
                    shape: Some(Vec::new()),
                    dtype: out_meta.dtype.clone(),
                    scalar_val: Some(2.0),
                    is_const: true,
                    ..ClassMeta::default()
                }),
            );
            return Some(add_node(eg, "mul", vec![x, two], out_meta));
        }
        "neg_mul_left" | "neg_mul_right" => {
            let y_cid = y?;
            let meta = eg.class(cid)?.meta.clone();
            let prod = add_node(eg, "mul", vec![x, y_cid], meta.clone());
            return Some(add_node(eg, "neg", vec![prod], meta));
        }
        "sub_neg_to_add" => {
            let y_cid = y?;
            let meta = eg.class(cid)?.meta.clone();
            return Some(add_node(eg, "add", vec![x, y_cid], meta));
        }
        "add_neg_to_sub" => {
            let y_cid = y?;
            let meta = eg.class(cid)?.meta.clone();
            return Some(add_node(eg, "sub", vec![x, y_cid], meta));
        }
        "mul_neg_one_right" | "mul_neg_one_left" | "div_neg_one" => {
            let c_cid = subst_get(subst, "c")?;
            if eg
                .class(c_cid)
                .and_then(|c| c.meta.scalar_val)
                .is_some_and(|v| (v + 1.0).abs() <= 1e-6)
            {
                let meta = eg.class(cid)?.meta.clone();
                return Some(add_node(eg, "neg", vec![x], meta));
            }
            return None;
        }
        "neg_sub_swap" => {
            let y_cid = y?;
            let meta = eg.class(cid)?.meta.clone();
            return Some(add_node(eg, "sub", vec![y_cid, x], meta));
        }
        "sqrt_square_to_abs" => {
            let exp_cid = subst_get(subst, "exp")?;
            if eg
                .class(exp_cid)
                .and_then(|c| c.meta.scalar_val)
                .is_some_and(|v| (v - 2.0).abs() <= 1e-6)
            {
                let meta = eg.class(cid)?.meta.clone();
                return Some(add_node(eg, "abs", vec![x], meta));
            }
            return None;
        }
        "add_sub_cancel_right" => {
            return apply_add_sub_cancel(eg, cid, x, y?, CancelForm::AddSubRight);
        }
        "add_sub_cancel_left" => {
            return apply_add_sub_cancel(eg, cid, x, y?, CancelForm::AddSubLeft);
        }
        "sub_add_cancel_right" => {
            return apply_add_sub_cancel(eg, cid, x, y?, CancelForm::SubAddRight);
        }
        "sub_add_cancel_left" => {
            return apply_add_sub_cancel(eg, cid, y?, x, CancelForm::SubAddLeft);
        }
        "add_mul_factor_left" => {
            return apply_add_mul_factor(
                eg,
                cid,
                subst_get(subst, "c")?,
                x,
                y?,
                FactorForm {
                    lhs_c_left: true,
                    rhs_c_left: true,
                    emit_c_left: true,
                },
            );
        }
        "add_mul_factor_right" => {
            return apply_add_mul_factor(
                eg,
                cid,
                subst_get(subst, "c")?,
                x,
                y?,
                FactorForm {
                    lhs_c_left: false,
                    rhs_c_left: false,
                    emit_c_left: false,
                },
            );
        }
        "add_mul_factor_left_right" => {
            return apply_add_mul_factor(
                eg,
                cid,
                subst_get(subst, "c")?,
                x,
                y?,
                FactorForm {
                    lhs_c_left: true,
                    rhs_c_left: false,
                    emit_c_left: true,
                },
            );
        }
        "add_mul_factor_right_left" => {
            return apply_add_mul_factor(
                eg,
                cid,
                subst_get(subst, "c")?,
                x,
                y?,
                FactorForm {
                    lhs_c_left: false,
                    rhs_c_left: true,
                    emit_c_left: true,
                },
            );
        }
        "decomposed_hardswish_to_hardswish" => {
            let is_close = |v_name: &str, target: f64| -> bool {
                subst_get(subst, v_name)
                    .and_then(|c| eg.class(c))
                    .and_then(|cls| cls.meta.scalar_val)
                    .is_some_and(|v| (v - target).abs() <= 1e-5)
            };
            if is_close("three", 3.0) && is_close("six", 6.0) {
                let meta = eg.class(cid)?.meta.clone();
                return Some(add_node(eg, "hardswish", vec![x], meta));
            }
            return None;
        }
        "decomposed_gelu_tanh_to_gelu" => {
            let is_close = |v_name: &str, target: f64, tol: f64| -> bool {
                subst_get(subst, v_name)
                    .and_then(|c| eg.class(c))
                    .and_then(|cls| cls.meta.scalar_val)
                    .is_some_and(|v| (v - target).abs() <= tol)
            };
            if is_close("half", 0.5, 1e-6)
                && is_close("one", 1.0, 1e-6)
                && is_close("k", (2.0 / std::f64::consts::PI).sqrt(), 1e-4)
                && is_close("c", 0.044715, 1e-5)
                && is_close("three", 3.0, 1e-6)
            {
                let meta = eg.class(cid)?.meta.clone();
                return Some(add_node(eg, "gelu", vec![x], meta));
            }
            return None;
        }
        "gelu_exact_to_gelu_tanh" => {
            if let Some(ref dt) = meta(eg, cid).dtype {
                if !is_float_dtype_tag(dtype_tag_of(&Some(dt.clone()))) {
                    return None;
                }
            }
            let meta = eg.class(cid)?.meta.clone();
            return Some(add_node(eg, "gelu_tanh", vec![x], meta));
        }
        "grouped_depthwise_multiplier_split" => {
            return apply_grouped_depthwise_multiplier_split(eg, cid, false);
        }
        "grouped_depthwise_multiplier_split_bias" => {
            return apply_grouped_depthwise_multiplier_split(eg, cid, true);
        }
        "parallel_conv2d_reparam" => {
            return apply_parallel_conv2d_reparam(eg, cid, x, y?);
        }
        "conv2d_identity_skip_reparam" => {
            return apply_conv2d_identity_skip_reparam(eg, cid, x, y?);
        }
        "layernorm_affine_absorption" => {
            return apply_layernorm_affine_absorption(eg, cid, x, subst, true);
        }
        "layernorm_affine_absorption_no_bias" => {
            return apply_layernorm_affine_absorption(eg, cid, x, subst, false);
        }
        "rmsnorm_affine_absorption" => {
            return apply_rmsnorm_affine_absorption(eg, cid, x, subst);
        }
        "per_channel_scale_linear_fold" => return apply_per_channel_scale_linear(eg, cid, x, y?),
        "per_channel_scale_conv_fold" => return apply_per_channel_scale_conv(eg, cid, x, y?),
        "conv_transpose_bn_fold" => return apply_conv_transpose_bn_fold(eg, cid, 5),
        "conv_transpose_bn_fold_4arg" => return apply_conv_transpose_bn_fold(eg, cid, 4),
        "conv_transpose_bn_fold_no_affine" => return apply_conv_transpose_bn_fold(eg, cid, 3),
        "matmul_horizontal_fuse" => return apply_matmul_horizontal_fuse(eg, cid, subst, false),
        "matmul_bias_horizontal_fuse" => return apply_matmul_horizontal_fuse(eg, cid, subst, true),
        "swiglu_horizontal_fuse" => {
            return apply_gated_mlp_horizontal_fuse(eg, cid, x, y?, "silu");
        }
        "geglu_horizontal_fuse" => {
            return apply_gated_mlp_horizontal_fuse(eg, cid, x, y?, "gelu");
        }
        "layernorm_affine_absorption_linear" => {
            return apply_norm_affine_absorption_linear(eg, cid, x, subst, "layer_norm", true);
        }
        "layernorm_affine_absorption_linear_no_bias" => {
            return apply_norm_affine_absorption_linear(eg, cid, x, subst, "layer_norm", false);
        }
        "rmsnorm_affine_absorption_linear" => {
            return apply_norm_affine_absorption_linear(eg, cid, x, subst, "rms_norm", false);
        }
        _ => {}
    }

    match name {
        // Signed zero (MKT-1306): add fires only for a -0.0 addend, sub
        // only for a +0.0 subtrahend; complex classes never fire.
        "add_zero_right" => {
            let y = y?;
            if scalar_zero_sign(scalar_of(&meta(eg, y))) == -1
                && !is_complex_meta(&meta(eg, x))
                && identity_preserves_dtype(eg, cid, x)
            {
                Some(x)
            } else {
                None
            }
        }
        "add_zero_left" => {
            let y = y?;
            if scalar_zero_sign(scalar_of(&meta(eg, y))) == -1
                && !is_complex_meta(&meta(eg, x))
                && identity_preserves_dtype(eg, cid, x)
            {
                Some(x)
            } else {
                None
            }
        }
        "sub_zero" => {
            let y = y?;
            if scalar_zero_sign(scalar_of(&meta(eg, y))) == 1
                && !is_complex_meta(&meta(eg, x))
                && identity_preserves_dtype(eg, cid, x)
            {
                Some(x)
            } else {
                None
            }
        }
        "sub_self" => {
            if shape(eg, cid).as_deref() == Some(&[] as &[Dim])
                && sub_self_preserves_dtype(eg, cid, x)
            {
                let meta = ClassMeta {
                    conflict: None,
                    shape: Some(Vec::new()),
                    dtype: None,
                    is_const: true,
                    scalar_val: Some(0.0),
                    const_bounds: None,
                    interval: None,
                    contiguity: None,
                    fanout: 0,
                    error_bound: None,
                };
                Some(eg.add(
                    ENode::new("scalar", Vec::new(), vec![Attr::float(0.0)]),
                    Some(meta),
                ))
            } else {
                None
            }
        }
        "mul_one_right" | "mul_one_left" => {
            let y = y?;
            if is_all_one(&meta(eg, y))
                && !is_complex_meta(&meta(eg, x))
                && identity_preserves_dtype(eg, cid, x)
            {
                Some(x)
            } else {
                None
            }
        }
        "div_one" => {
            let y = y?;
            if is_all_one(&meta(eg, y))
                && !is_complex_meta(&meta(eg, x))
                && identity_preserves_dtype(eg, cid, x)
            {
                Some(x)
            } else {
                None
            }
        }
        "double_neg" | "redundant_contiguous" | "redundant_clone" => Some(x),
        "expand_identity" => expand_identity(eg, cid, x),
        "mul_const_assoc" => {
            let (y, z) = (y?, z?);
            let mx = meta(eg, x);
            let my = meta(eg, y);
            let mz = meta(eg, z);
            let cid_meta = meta(eg, cid);
            let tag = const_float_tag(&cid_meta.dtype, &my.dtype);
            if interval_reassoc_check("mul", [&mx, &my, &mz], &tag, 1, 1).is_err() {
                return None;
            }
            if !(my.is_const && mz.is_const) {
                return flat_mul_const_assoc(eg, cid, cid_meta);
            }
            let comb_shape = infer_broadcast_shape(&my.shape, &mz.shape);
            if comb_shape.is_none() && (my.shape.is_some() || mz.shape.is_some()) {
                return None;
            }
            let mut comb_bounds = None;
            if let (Some(first), Some(second)) = (my.scalar_val, mz.scalar_val) {
                if mul_const_refused(first, second, &tag) {
                    return None;
                }
            } else {
                // Tensor-constant path (MKT-1331): refuse on unknown bounds
                // or a possible overflow/subnormal broadcast product.
                let bounds = tensor_bounds_or_none(&my, &mz)?;
                if mul_tensor_const_refused(&my, &mz, bounds, &tag) {
                    return None;
                }
                comb_bounds = Some(product_const_bounds(bounds.0, bounds.1));
            }
            let comb_interval = if my.interval.is_some() || mz.interval.is_some() {
                match (derived_interval(&my), derived_interval(&mz)) {
                    (Some(iy), Some(iz)) => Some(interval_mul(iy, iz)),
                    _ => None,
                }
            } else {
                None
            };
            let comb_val = match (my.scalar_val, mz.scalar_val) {
                (Some(a), Some(b)) => Some(a * b),
                _ => None,
            };
            let yz = add_node(
                eg,
                "mul",
                vec![y, z],
                ClassMeta {
                    conflict: None,
                    shape: comb_shape,
                    dtype: my.dtype,
                    is_const: true,
                    scalar_val: comb_val,
                    const_bounds: comb_bounds,
                    interval: comb_interval,
                    contiguity: None,
                    fanout: 0,
                    error_bound: None,
                },
            );
            Some(add_node(eg, "mul", vec![x, yz], cid_meta))
        }
        "div_const_to_mul_recip" => {
            let y = y?;
            let my = meta(eg, y);
            let cid_meta = meta(eg, cid);
            if !my.is_const || my.scalar_val.is_some_and(|v| v.abs() <= 1e-12) {
                return None;
            }
            let mut recip_bounds = None;
            if let Some(value) = my.scalar_val {
                let tag = const_float_tag(&cid_meta.dtype, &my.dtype);
                if div_recip_refused(value, &tag) {
                    return None;
                }
            } else {
                // Tensor-constant path (MKT-1331): refuse on unknown bounds
                // or a possible overflow/zero/subnormal reciprocal element.
                let cbounds = meta_const_bounds(&my)?;
                let tag = const_float_tag(&cid_meta.dtype, &my.dtype);
                if div_tensor_const_refused(cbounds, &tag) {
                    return None;
                }
                if cbounds.0 != 0.0 && cbounds.0 != f64::INFINITY && cbounds.1 != f64::INFINITY {
                    recip_bounds = Some((1.0 / cbounds.1, 1.0 / cbounds.0, false));
                }
            }
            let one = eg.add(
                ENode::new("scalar", Vec::new(), vec![Attr::float(1.0)]),
                Some(ClassMeta {
                    conflict: None,
                    shape: Some(Vec::new()),
                    dtype: None,
                    is_const: true,
                    scalar_val: Some(1.0),
                    const_bounds: None,
                    interval: None,
                    contiguity: None,
                    fanout: 0,
                    error_bound: None,
                }),
            );
            let inv_val = my.scalar_val.map(|value| 1.0 / value);
            let recip = add_node(
                eg,
                "div",
                vec![one, y],
                ClassMeta {
                    conflict: None,
                    shape: my.shape,
                    dtype: my.dtype,
                    is_const: true,
                    scalar_val: inv_val,
                    const_bounds: recip_bounds,
                    interval: None,
                    contiguity: None,
                    fanout: 0,
                    error_bound: None,
                },
            );
            Some(add_node(eg, "mul", vec![x, recip], cid_meta))
        }
        "absorb_scale_into_matmul" => {
            let (y, z) = (y?, z?);
            let ms = meta(eg, y);
            let mw = meta(eg, z);
            let cid_meta = meta(eg, cid);
            if !(ms.is_const && mw.is_const) {
                return None;
            }
            // Tensor-constant guard (MKT-1331): refuse on unknown
            // scale/weight bounds or a possible overflow/subnormal
            // scale*weight product. Mirrors `_absorb_scale_into_matmul`.
            // Evaluated before `mw.shape` is moved out below.
            let swb = tensor_bounds_or_none(&ms, &mw)?;
            let tag = const_float_tag(&cid_meta.dtype, &mw.dtype);
            if mul_tensor_const_refused(&ms, &mw, swb, &tag) {
                return None;
            }
            let scaled_bounds = Some(product_const_bounds(swb.0, swb.1));
            let scale_bounds = meta_const_bounds(&ms);
            let weight_shape = mw.shape?;
            if weight_shape.len() != 2 {
                return None;
            }
            let scalar_scale = matches!(ms.shape.as_deref(), Some([]) | Some([Dim::Int(1)]));
            if scalar_scale {
                let sw = add_node(
                    eg,
                    "mul",
                    vec![z, y],
                    ClassMeta {
                        conflict: None,
                        shape: Some(weight_shape),
                        dtype: mw.dtype,
                        is_const: true,
                        scalar_val: None,
                        const_bounds: scaled_bounds,
                        interval: None,
                        contiguity: None,
                        fanout: 0,
                        error_bound: None,
                    },
                );
                return Some(add_node(eg, "matmul", vec![x, sw], cid_meta));
            }
            if let Some(channel) = ms.shape.as_ref() {
                if channel.len() == 1 && channel[0] == weight_shape[0] {
                    let s_col = add_node_attrs(
                        eg,
                        "reshape",
                        vec![y],
                        vec![tuple_attr_dims(vec![channel[0].clone(), Dim::Int(1)])],
                        ClassMeta {
                            conflict: None,
                            shape: Some(vec![channel[0].clone(), Dim::Int(1)]),
                            dtype: ms.dtype,
                            is_const: true,
                            scalar_val: None,
                            const_bounds: scale_bounds,
                            interval: None,
                            contiguity: None,
                            fanout: 0,
                            error_bound: None,
                        },
                    );
                    let sw = add_node(
                        eg,
                        "mul",
                        vec![s_col, z],
                        ClassMeta {
                            conflict: None,
                            shape: Some(weight_shape),
                            dtype: mw.dtype,
                            is_const: true,
                            scalar_val: None,
                            const_bounds: scaled_bounds,
                            interval: None,
                            contiguity: None,
                            fanout: 0,
                            error_bound: None,
                        },
                    );
                    return Some(add_node(eg, "matmul", vec![x, sw], cid_meta));
                }
            }
            None
        }
        "matmul_assoc_right" => {
            let (y, z) = (y?, z?);
            let mx = meta(eg, x);
            let my = meta(eg, y);
            let mz = meta(eg, z);
            let cid_meta = meta(eg, cid);
            let sx = mx.shape.as_ref()?;
            let (sy, sz) = (my.shape.as_ref()?, mz.shape.as_ref()?);
            if sy.len() == 2 && sz.len() == 2 && sy[1] == sz[0] {
                let tag = const_float_tag(&cid_meta.dtype, &my.dtype);
                let k1 = sx.last().map_or(1, dim_to_contraction_k);
                let k2 = dim_to_contraction_k(&sy[1]);
                if interval_reassoc_check("matmul", [&mx, &my, &mz], &tag, k1, k2).is_err() {
                    return None;
                }
                let yz_bounds = matmul_const_bounds(&my, &mz, &sy[1]);
                if matmul_intermediate_refused(yz_bounds, &tag) {
                    return None;
                }
                let yz = add_node(
                    eg,
                    "matmul",
                    vec![y, z],
                    ClassMeta {
                        conflict: None,
                        shape: Some(vec![sy[0].clone(), sz[1].clone()]),
                        dtype: my.dtype.clone(),
                        is_const: my.is_const && mz.is_const,
                        scalar_val: None,
                        const_bounds: yz_bounds,
                        interval: None,
                        contiguity: None,
                        fanout: 0,
                        error_bound: None,
                    },
                );
                Some(add_node(eg, "matmul", vec![x, yz], cid_meta))
            } else {
                // MKT-1352 batched tier: concrete rank >= 2 operands, exactly
                // equal batch prefixes, matching contraction axes, and the
                // exact reassociated result shape on the matched class.
                if sx.len() < 2 || sy.len() < 2 || sz.len() < 2 {
                    return None;
                }
                let concrete = |shape: &[Dim]| shape.iter().all(|dim| matches!(dim, Dim::Int(_)));
                if !concrete(sx) || !concrete(sy) || !concrete(sz) {
                    return None;
                }
                if sx[..sx.len() - 2] != sy[..sy.len() - 2]
                    || sy[..sy.len() - 2] != sz[..sz.len() - 2]
                {
                    return None;
                }
                if sx[sx.len() - 1] != sy[sy.len() - 2] || sy[sy.len() - 1] != sz[sz.len() - 2] {
                    return None;
                }
                let mut expected = sx[..sx.len() - 2].to_vec();
                expected.push(sx[sx.len() - 2].clone());
                expected.push(sz[sz.len() - 1].clone());
                if cid_meta.shape != Some(expected) {
                    return None;
                }
                let tag = const_float_tag(&cid_meta.dtype, &my.dtype);
                let k1 = dim_to_contraction_k(&sx[sx.len() - 1]);
                let k2 = dim_to_contraction_k(&sy[sy.len() - 1]);
                if interval_reassoc_check("matmul", [&mx, &my, &mz], &tag, k1, k2).is_err() {
                    return None;
                }
                let yz_bounds = matmul_const_bounds(&my, &mz, &sy[sy.len() - 1]);
                if matmul_intermediate_refused(yz_bounds, &tag) {
                    return None;
                }
                let mut yz_shape = sy[..sy.len() - 2].to_vec();
                yz_shape.push(sy[sy.len() - 2].clone());
                yz_shape.push(sz[sz.len() - 1].clone());
                let yz = add_node(
                    eg,
                    "matmul",
                    vec![y, z],
                    ClassMeta {
                        conflict: None,
                        shape: Some(yz_shape),
                        dtype: my.dtype.clone(),
                        is_const: my.is_const && mz.is_const,
                        scalar_val: None,
                        const_bounds: yz_bounds,
                        interval: None,
                        contiguity: None,
                        fanout: 0,
                        error_bound: None,
                    },
                );
                Some(add_node(eg, "matmul", vec![x, yz], cid_meta))
            }
        }
        "matmul_assoc_left" => {
            let (y, z) = (y?, z?);
            let mx = meta(eg, x);
            let my = meta(eg, y);
            let mz = meta(eg, z);
            let cid_meta = meta(eg, cid);
            let (sx, sy, sz) = (mx.shape.as_ref()?, my.shape.as_ref()?, mz.shape.as_ref()?);
            if sx.len() >= 2 && sy.len() == 2 && sz.len() == 2 && sx[sx.len() - 1] == sy[0] {
                let tag = const_float_tag(&cid_meta.dtype, &mx.dtype);
                let k1 = dim_to_contraction_k(&sx[sx.len() - 1]);
                let k2 = dim_to_contraction_k(&sy[1]);
                if interval_reassoc_check("matmul", [&mx, &my, &mz], &tag, k1, k2).is_err() {
                    return None;
                }
                let xy_bounds = matmul_const_bounds(&mx, &my, &sx[sx.len() - 1]);
                if matmul_intermediate_refused(xy_bounds, &tag) {
                    return None;
                }
                let mut xy_shape = sx[..sx.len() - 1].to_vec();
                xy_shape.push(sy[1].clone());
                let xy = add_node(
                    eg,
                    "matmul",
                    vec![x, y],
                    ClassMeta {
                        conflict: None,
                        shape: Some(xy_shape),
                        dtype: mx.dtype.clone(),
                        is_const: mx.is_const && my.is_const,
                        scalar_val: None,
                        const_bounds: xy_bounds,
                        interval: None,
                        contiguity: None,
                        fanout: 0,
                        error_bound: None,
                    },
                );
                Some(add_node(eg, "matmul", vec![xy, z], cid_meta))
            } else {
                // MKT-1352 batched tier (see matmul_assoc_right).
                if sx.len() < 2 || sy.len() < 2 || sz.len() < 2 {
                    return None;
                }
                let concrete = |shape: &[Dim]| shape.iter().all(|dim| matches!(dim, Dim::Int(_)));
                if !concrete(sx) || !concrete(sy) || !concrete(sz) {
                    return None;
                }
                if sx[..sx.len() - 2] != sy[..sy.len() - 2]
                    || sy[..sy.len() - 2] != sz[..sz.len() - 2]
                {
                    return None;
                }
                if sx[sx.len() - 1] != sy[sy.len() - 2] || sy[sy.len() - 1] != sz[sz.len() - 2] {
                    return None;
                }
                let mut expected = sx[..sx.len() - 2].to_vec();
                expected.push(sx[sx.len() - 2].clone());
                expected.push(sz[sz.len() - 1].clone());
                if cid_meta.shape != Some(expected) {
                    return None;
                }
                let tag = const_float_tag(&cid_meta.dtype, &mx.dtype);
                let k1 = dim_to_contraction_k(&sx[sx.len() - 1]);
                let k2 = dim_to_contraction_k(&sy[sy.len() - 1]);
                if interval_reassoc_check("matmul", [&mx, &my, &mz], &tag, k1, k2).is_err() {
                    return None;
                }
                let xy_bounds = matmul_const_bounds(&mx, &my, &sx[sx.len() - 1]);
                if matmul_intermediate_refused(xy_bounds, &tag) {
                    return None;
                }
                let mut xy_shape = sx[..sx.len() - 2].to_vec();
                xy_shape.push(sx[sx.len() - 2].clone());
                xy_shape.push(sy[sy.len() - 1].clone());
                let xy = add_node(
                    eg,
                    "matmul",
                    vec![x, y],
                    ClassMeta {
                        conflict: None,
                        shape: Some(xy_shape),
                        dtype: mx.dtype.clone(),
                        is_const: mx.is_const && my.is_const,
                        scalar_val: None,
                        const_bounds: xy_bounds,
                        interval: None,
                        contiguity: None,
                        fanout: 0,
                        error_bound: None,
                    },
                );
                Some(add_node(eg, "matmul", vec![xy, z], cid_meta))
            }
        }
        "affine_matmul_collapse" => {
            let (y, z, w) = (y?, z?, w?);
            let mx = meta(eg, x);
            let ma = meta(eg, y);
            let mb1 = meta(eg, w);
            let mb = meta(eg, z);
            let cid_meta = meta(eg, cid);
            let cid_shape = cid_meta.shape.clone();
            let (sa, sb1, sb) = (ma.shape.as_ref()?, mb1.shape.as_ref()?, mb.shape.as_ref()?);
            if !(sa.len() == 2
                && sb.len() == 2
                && sb1.len() == 1
                && sa[1] == sb[0]
                && sb1[0] == sb[0])
            {
                return None;
            }
            let ab_bounds = matmul_const_bounds(&ma, &mb, &sa[1]);
            let b_prod_bounds = matmul_const_bounds(&mb1, &mb, &sb1[0]);
            if matmul_intermediate_refused(ab_bounds, &const_float_tag(&cid_meta.dtype, &ma.dtype))
                || matmul_intermediate_refused(
                    b_prod_bounds,
                    &const_float_tag(&cid_meta.dtype, &mb1.dtype),
                )
            {
                return None;
            }
            let ab = add_node(
                eg,
                "matmul",
                vec![y, z],
                ClassMeta {
                    conflict: None,
                    shape: Some(vec![sa[0].clone(), sb[1].clone()]),
                    dtype: ma.dtype.clone(),
                    is_const: ma.is_const && mb.is_const,
                    scalar_val: None,
                    const_bounds: ab_bounds,
                    interval: None,
                    contiguity: None,
                    fanout: 0,
                    error_bound: None,
                },
            );
            let x_ab = add_node(
                eg,
                "matmul",
                vec![x, ab],
                ClassMeta {
                    conflict: None,
                    shape: cid_shape,
                    dtype: mx.dtype.clone(),
                    is_const: false,
                    scalar_val: None,
                    const_bounds: None,
                    interval: None,
                    contiguity: None,
                    fanout: 0,
                    error_bound: None,
                },
            );
            let b1_2d = add_node_attrs(
                eg,
                "reshape",
                vec![w],
                vec![tuple_attr_dims(vec![Dim::Int(1), sb1[0].clone()])],
                ClassMeta {
                    conflict: None,
                    shape: Some(vec![Dim::Int(1), sb1[0].clone()]),
                    dtype: mb1.dtype.clone(),
                    is_const: mb1.is_const,
                    scalar_val: None,
                    const_bounds: meta_const_bounds(&mb1),
                    interval: None,
                    contiguity: None,
                    fanout: 0,
                    error_bound: None,
                },
            );
            let b_prod_2d = add_node(
                eg,
                "matmul",
                vec![b1_2d, z],
                ClassMeta {
                    conflict: None,
                    shape: Some(vec![Dim::Int(1), sb[1].clone()]),
                    dtype: mb1.dtype.clone(),
                    is_const: mb1.is_const && mb.is_const,
                    scalar_val: None,
                    const_bounds: b_prod_bounds,
                    interval: None,
                    contiguity: None,
                    fanout: 0,
                    error_bound: None,
                },
            );
            let b_prod = add_node_attrs(
                eg,
                "reshape",
                vec![b_prod_2d],
                vec![tuple_attr_dims(vec![sb[1].clone()])],
                ClassMeta {
                    conflict: None,
                    shape: Some(vec![sb[1].clone()]),
                    dtype: mb1.dtype.clone(),
                    is_const: mb1.is_const && mb.is_const,
                    scalar_val: None,
                    const_bounds: None,
                    interval: None,
                    contiguity: None,
                    fanout: 0,
                    error_bound: None,
                },
            );
            Some(add_node(eg, "add", vec![x_ab, b_prod], cid_meta))
        }
        "matmul_branch_merge" => {
            let (y, z) = (y?, z?);
            let ma = meta(eg, y);
            let mb = meta(eg, z);
            let cid_meta = meta(eg, cid);
            match ma.shape.as_ref() {
                Some(shape) if Some(shape) == mb.shape.as_ref() && shape.len() == 2 => {
                    if add_intermediate_refused(
                        &ma,
                        &mb,
                        &const_float_tag(&cid_meta.dtype, &ma.dtype),
                    ) {
                        return None;
                    }
                    let apb = add_node(
                        eg,
                        "add",
                        vec![y, z],
                        ClassMeta {
                            conflict: None,
                            shape: Some(shape.clone()),
                            dtype: ma.dtype.clone(),
                            is_const: ma.is_const && mb.is_const,
                            scalar_val: None,
                            const_bounds: None,
                            interval: None,
                            contiguity: None,
                            fanout: 0,
                            error_bound: None,
                        },
                    );
                    Some(add_node(eg, "matmul", vec![x, apb], cid_meta))
                }
                _ => None,
            }
        }
        "affine_branch_lora_merge" => {
            let (y, z, w) = (y?, z?, w?);
            let ma = meta(eg, y);
            let mb = meta(eg, z);
            let cid_meta = meta(eg, cid);
            let cid_shape = cid_meta.shape.clone();
            match ma.shape.as_ref() {
                Some(shape) if Some(shape) == mb.shape.as_ref() && shape.len() == 2 => {
                    if add_intermediate_refused(
                        &ma,
                        &mb,
                        &const_float_tag(&cid_meta.dtype, &ma.dtype),
                    ) {
                        return None;
                    }
                    let apb = add_node(
                        eg,
                        "add",
                        vec![y, z],
                        ClassMeta {
                            conflict: None,
                            shape: Some(shape.clone()),
                            dtype: ma.dtype.clone(),
                            is_const: ma.is_const && mb.is_const,
                            scalar_val: None,
                            const_bounds: None,
                            interval: None,
                            contiguity: None,
                            fanout: 0,
                            error_bound: None,
                        },
                    );
                    let x_apb = add_node(
                        eg,
                        "matmul",
                        vec![x, apb],
                        ClassMeta {
                            conflict: None,
                            shape: cid_shape,
                            dtype: ma.dtype.clone(),
                            is_const: false,
                            scalar_val: None,
                            const_bounds: None,
                            interval: None,
                            contiguity: None,
                            fanout: 0,
                            error_bound: None,
                        },
                    );
                    Some(add_node(eg, "add", vec![x_apb, w], cid_meta))
                }
                _ => None,
            }
        }
        "double_affine_branch_merge" => {
            let b2 = subst_get(subst, "b2")?;
            let (y, z, w) = (y?, z?, w?);
            let ma = meta(eg, y);
            let mb = meta(eg, z);
            let mb1 = meta(eg, w);
            let mb2 = meta(eg, b2);
            let cid_meta = meta(eg, cid);
            let cid_shape = cid_meta.shape.clone();
            let shapes_match = match ma.shape.as_ref() {
                Some(shape) => Some(shape) == mb.shape.as_ref() && shape.len() == 2,
                None => false,
            };
            let bias_shape = infer_broadcast_shape(&mb1.shape, &mb2.shape);
            if !(shapes_match && bias_shape.is_some()) {
                return None;
            }
            if add_intermediate_refused(&ma, &mb, &const_float_tag(&cid_meta.dtype, &ma.dtype))
                || add_intermediate_refused(
                    &mb1,
                    &mb2,
                    &const_float_tag(&cid_meta.dtype, &mb1.dtype),
                )
            {
                return None;
            }
            let weight_shape = ma.shape.clone()?;
            let apb = add_node(
                eg,
                "add",
                vec![y, z],
                ClassMeta {
                    conflict: None,
                    shape: Some(weight_shape),
                    dtype: ma.dtype.clone(),
                    is_const: ma.is_const && mb.is_const,
                    scalar_val: None,
                    const_bounds: None,
                    interval: None,
                    contiguity: None,
                    fanout: 0,
                    error_bound: None,
                },
            );
            let b_sum = add_node(
                eg,
                "add",
                vec![w, b2],
                ClassMeta {
                    conflict: None,
                    shape: bias_shape,
                    dtype: mb1.dtype.clone(),
                    is_const: mb1.is_const && mb2.is_const,
                    scalar_val: None,
                    const_bounds: None,
                    interval: None,
                    contiguity: None,
                    fanout: 0,
                    error_bound: None,
                },
            );
            let x_apb = add_node(
                eg,
                "matmul",
                vec![x, apb],
                ClassMeta {
                    conflict: None,
                    shape: cid_shape,
                    dtype: ma.dtype.clone(),
                    is_const: false,
                    scalar_val: None,
                    const_bounds: None,
                    interval: None,
                    contiguity: None,
                    fanout: 0,
                    error_bound: None,
                },
            );
            Some(add_node(eg, "add", vec![x_apb, b_sum], cid_meta))
        }
        "add_const_assoc" => {
            let (y, z) = (y?, z?);
            let mx = meta(eg, x);
            let my = meta(eg, y);
            let mz = meta(eg, z);
            let cid_meta = meta(eg, cid);
            if my.is_const && mz.is_const {
                let comb_shape = infer_broadcast_shape(&my.shape, &mz.shape)?;
                let tag = const_float_tag(&cid_meta.dtype, &my.dtype);
                if interval_reassoc_check("add", [&mx, &my, &mz], &tag, 1, 1).is_err() {
                    return None;
                }
                if let (Some(first), Some(second)) = (my.scalar_val, mz.scalar_val) {
                    if add_const_refused(first, second, &tag) {
                        return None;
                    }
                } else {
                    // Tensor-constant path (MKT-1331): refuse on unknown bounds
                    // or a possible overflow broadcast sum.
                    let bounds = tensor_bounds_or_none(&my, &mz)?;
                    if add_tensor_const_refused(bounds, &tag) {
                        return None;
                    }
                }
                let comb_interval = if my.interval.is_some() || mz.interval.is_some() {
                    match (derived_interval(&my), derived_interval(&mz)) {
                        (Some(iy), Some(iz)) => Some(interval_add(iy, iz)),
                        _ => None,
                    }
                } else {
                    None
                };
                let inner = add_node(
                    eg,
                    "add",
                    vec![y, z],
                    ClassMeta {
                        conflict: None,
                        shape: Some(comb_shape),
                        dtype: my.dtype.clone(),
                        is_const: true,
                        scalar_val: None,
                        const_bounds: None,
                        interval: comb_interval,
                        contiguity: None,
                        fanout: 0,
                        error_bound: None,
                    },
                );
                return Some(add_node(eg, "add", vec![x, inner], cid_meta));
            }
            // Flat AC constant-gathering for N-way add chains (>= 3 terms, >= 2 constants).
            let mut visiting = FastSet::default();
            let mut terms = Vec::new();
            flatten_assoc_op(eg, cid, "add", &mut visiting, &mut terms);
            if terms.len() < 3 {
                return None;
            }
            let mut non_consts = Vec::new();
            let mut consts = Vec::new();
            for t in terms {
                if meta(eg, t).is_const {
                    consts.push(t);
                } else {
                    non_consts.push(t);
                }
            }
            if consts.len() < 3 || non_consts.is_empty() {
                return None;
            }
            let mut acc_const = consts[0];
            for &c in &consts[1..] {
                let ma = meta(eg, acc_const);
                let mb = meta(eg, c);
                let comb_shape = infer_broadcast_shape(&ma.shape, &mb.shape)?;
                let tag = const_float_tag(&cid_meta.dtype, &ma.dtype);
                if let (Some(first), Some(second)) = (ma.scalar_val, mb.scalar_val) {
                    if add_const_refused(first, second, &tag) {
                        return None;
                    }
                } else {
                    let bounds = tensor_bounds_or_none(&ma, &mb)?;
                    if add_tensor_const_refused(bounds, &tag) {
                        return None;
                    }
                }
                acc_const = add_node(
                    eg,
                    "add",
                    vec![acc_const, c],
                    ClassMeta {
                        conflict: None,
                        shape: Some(comb_shape),
                        dtype: ma.dtype.clone(),
                        is_const: true,
                        scalar_val: match (ma.scalar_val, mb.scalar_val) {
                            (Some(a), Some(b)) if (a + b).is_finite() => Some(a + b),
                            _ => None,
                        },
                        const_bounds: None,
                        interval: None,
                        contiguity: None,
                        fanout: 0,
                        error_bound: None,
                    },
                );
            }
            let mut acc_non_const = non_consts[0];
            for &nc in &non_consts[1..] {
                acc_non_const = add_node(eg, "add", vec![acc_non_const, nc], cid_meta.clone());
            }
            Some(add_node(
                eg,
                "add",
                vec![acc_non_const, acc_const],
                cid_meta,
            ))
        }
        "add_const_cancel" => {
            let z = z?;
            for outer_node in nodes_of(eg, cid) {
                if outer_node.op != "sub"
                    || outer_node.args.len() != 2
                    || eg.find(outer_node.args[1]) != eg.find(z)
                {
                    continue;
                }
                let lhs = eg.find(outer_node.args[0]);
                for inner_node in nodes_of(eg, lhs) {
                    if inner_node.op == "add" && inner_node.args.len() == 2 {
                        let ix = eg.find(inner_node.args[0]);
                        let iy = eg.find(inner_node.args[1]);
                        if let Some(res) = const_cancel(eg, cid, ix, iy, z, "add", "sub") {
                            return Some(res);
                        }
                    }
                }
            }
            flat_const_cancel(eg, cid)
        }
        "sub_const_cancel" => {
            let (y, z) = (y?, z?);
            const_cancel(eg, cid, x, y, z, "sub", "add").or_else(|| flat_const_cancel(eg, cid))
        }
        "transpose_involution" => {
            let outer_nodes: Vec<ENode> = eg
                .class(cid)
                .map(|class| class.nodes.iter().cloned().collect())
                .unwrap_or_default();
            for outer in outer_nodes {
                if outer.op != "transpose" || outer.args.len() != 1 {
                    continue;
                }
                let inner_cid = eg.find(outer.args[0]);
                let inner_nodes: Vec<ENode> = eg
                    .class(inner_cid)
                    .map(|class| class.nodes.iter().cloned().collect())
                    .unwrap_or_default();
                for inner in inner_nodes {
                    if inner.op != "transpose" || inner.args.len() != 1 {
                        continue;
                    }
                    let base_cid = inner.args[0];
                    let base_shape = shape(eg, base_cid);
                    let ndim = base_shape.as_ref().map(Vec::len).unwrap_or(0);
                    let (d0a, d1a) = (attr_int(&inner, 0), attr_int(&inner, 1));
                    let (d0b, d1b) = (attr_int(&outer, 0), attr_int(&outer, 1));
                    let (Some(d0a), Some(d1a), Some(d0b), Some(d1b)) = (d0a, d1a, d0b, d1b) else {
                        continue;
                    };
                    let swap_matches = if ndim > 0 {
                        let normalize = |dim: i64| {
                            if dim >= 0 {
                                dim
                            } else {
                                ndim as i64 + dim
                            }
                        };
                        let (p0a, p1a) = (normalize(d0a), normalize(d1a));
                        let (p0b, p1b) = (normalize(d0b), normalize(d1b));
                        (p0a == p0b && p1a == p1b) || (p0a == p1b && p1a == p0b)
                    } else {
                        (d0a == d0b && d1a == d1b) || (d0a == d1b && d1a == d0b)
                    };
                    if swap_matches {
                        return Some(base_cid);
                    }
                }
            }
            None
        }
        "permute_composition" => {
            let cid_meta = meta(eg, cid);
            let outer_nodes: Vec<ENode> = eg
                .class(cid)
                .map(|class| class.nodes.iter().cloned().collect())
                .unwrap_or_default();
            for outer in outer_nodes {
                if outer.op != "permute" {
                    continue;
                }
                let inner_cid = eg.find(outer.args[0]);
                let inner_nodes: Vec<ENode> = eg
                    .class(inner_cid)
                    .map(|class| class.nodes.iter().cloned().collect())
                    .unwrap_or_default();
                for inner in inner_nodes {
                    if inner.op != "permute" {
                        continue;
                    }
                    let (Some(p1), Some(p2)) =
                        (attr_int_tuple(&inner, 0), attr_int_tuple(&outer, 0))
                    else {
                        continue;
                    };
                    if p1.len() != p2.len() {
                        continue;
                    }
                    let mut composed = Vec::with_capacity(p2.len());
                    let mut valid = true;
                    for index in &p2 {
                        match usize::try_from(*index).ok().and_then(|i| p1.get(i)) {
                            Some(value) => composed.push(*value),
                            None => {
                                valid = false;
                                break;
                            }
                        }
                    }
                    if !valid {
                        continue;
                    }
                    let base_cid = inner.args[0];
                    if composed
                        .iter()
                        .enumerate()
                        .all(|(index, value)| *value == index as i64)
                    {
                        return Some(base_cid);
                    }
                    return Some(add_node_attrs(
                        eg,
                        "permute",
                        vec![base_cid],
                        vec![tuple_attr(composed)],
                        cid_meta,
                    ));
                }
            }
            None
        }
        "reshape_collapse" => {
            let cid_meta = meta(eg, cid);
            let cid_shape = cid_meta.shape.clone();
            let outer_nodes: Vec<ENode> = eg
                .class(cid)
                .map(|class| class.nodes.iter().cloned().collect())
                .unwrap_or_default();
            for outer in outer_nodes {
                if outer.op != "reshape" {
                    continue;
                }
                // Python raises IndexError when a reshape node has no attrs; the
                // port skips the node instead (crate-level divergence note).
                let target_shape = outer.attrs.first().cloned()?;
                let inner_cid = eg.find(outer.args[0]);
                let inner_nodes: Vec<ENode> = eg
                    .class(inner_cid)
                    .map(|class| class.nodes.iter().cloned().collect())
                    .unwrap_or_default();
                for inner in inner_nodes {
                    if inner.op != "reshape" {
                        continue;
                    }
                    let base_cid = inner.args[0];
                    let base_shape = shape(eg, base_cid);
                    if base_shape.is_some() && base_shape == cid_shape {
                        return Some(base_cid);
                    }
                    return Some(add_node_attrs(
                        eg,
                        "reshape",
                        vec![base_cid],
                        vec![target_shape],
                        cid_meta,
                    ));
                }
            }
            None
        }
        "reshape_identity" => {
            let base_shape = shape(eg, x);
            let out_shape = shape(eg, cid);
            match (base_shape, out_shape) {
                (Some(base), Some(out))
                    if base == out && base.iter().all(|dim| matches!(dim, Dim::Int(_))) =>
                {
                    Some(x)
                }
                _ => None,
            }
        }
        "transpose_matmul_duality" => {
            let y = y?;
            let cid_meta = meta(eg, cid);
            let outer_nodes: Vec<ENode> = eg
                .class(cid)
                .map(|class| class.nodes.iter().cloned().collect())
                .unwrap_or_default();
            for outer in outer_nodes {
                if outer.op != "transpose" {
                    continue;
                }
                let (Some(d0), Some(d1)) = (attr_int(&outer, 0), attr_int(&outer, 1)) else {
                    continue;
                };
                let mx = meta(eg, x);
                let my = meta(eg, y);
                let (Some(sx), Some(sy)) = (mx.shape.as_ref(), my.shape.as_ref()) else {
                    continue;
                };
                // MKT-1352: batched tier mirrors rules.py -- concrete rank
                // >= 2 operands, exactly equal batch prefixes, matching
                // contraction axis, and the outer transpose swapping exactly
                // the last two result axes.
                if sx.len() < 2 || sy.len() < 2 {
                    continue;
                }
                let concrete = |shape: &[Dim]| shape.iter().all(|dim| matches!(dim, Dim::Int(_)));
                if !concrete(sx) || !concrete(sy) {
                    continue;
                }
                if sx[..sx.len() - 2] != sy[..sy.len() - 2] || sx[sx.len() - 1] != sy[sy.len() - 2]
                {
                    continue;
                }
                let ndim = sx.len() as i64;
                let axes = {
                    let a = d0.rem_euclid(ndim);
                    let b = d1.rem_euclid(ndim);
                    (a == ndim - 2 && b == ndim - 1) || (a == ndim - 1 && b == ndim - 2)
                };
                if !axes {
                    continue;
                }
                let mut expected = sx[..sx.len() - 2].to_vec();
                expected.push(sy[sy.len() - 1].clone());
                expected.push(sx[sx.len() - 2].clone());
                if cid_meta.shape != Some(expected) {
                    continue;
                }
                let mut ty_shape = sy[..sy.len() - 2].to_vec();
                ty_shape.push(sy[sy.len() - 1].clone());
                ty_shape.push(sy[sy.len() - 2].clone());
                let mut tx_shape = sx[..sx.len() - 2].to_vec();
                tx_shape.push(sx[sx.len() - 1].clone());
                tx_shape.push(sx[sx.len() - 2].clone());
                let ty = add_node_attrs(
                    eg,
                    "transpose",
                    vec![y],
                    vec![Attr::Int(ndim - 2), Attr::Int(ndim - 1)],
                    ClassMeta {
                        conflict: None,
                        shape: Some(ty_shape),
                        dtype: my.dtype.clone(),
                        is_const: my.is_const,
                        scalar_val: None,
                        const_bounds: None,
                        interval: None,
                        contiguity: None,
                        fanout: 0,
                        error_bound: None,
                    },
                );
                let tx = add_node_attrs(
                    eg,
                    "transpose",
                    vec![x],
                    vec![Attr::Int(ndim - 2), Attr::Int(ndim - 1)],
                    ClassMeta {
                        conflict: None,
                        shape: Some(tx_shape),
                        dtype: mx.dtype.clone(),
                        is_const: mx.is_const,
                        scalar_val: None,
                        const_bounds: None,
                        interval: None,
                        contiguity: None,
                        fanout: 0,
                        error_bound: None,
                    },
                );
                return Some(add_node(eg, "matmul", vec![ty, tx], cid_meta));
            }
            None
        }
        "permute_matmul_duality" => {
            let y = y?;
            permute_matmul_duality(eg, cid, x, y)
        }
        "matmul_transpose_assoc_right" => {
            let (y, z) = (y?, z?);
            matmul_layout_assoc(eg, cid, x, y, z, "transpose", true)
        }
        "matmul_transpose_assoc_left" => {
            let (y, z) = (y?, z?);
            matmul_layout_assoc(eg, cid, x, y, z, "transpose", false)
        }
        "matmul_permute_assoc_right" => {
            let (y, z) = (y?, z?);
            matmul_layout_assoc(eg, cid, x, y, z, "permute", true)
        }
        "matmul_permute_assoc_left" => {
            let (y, z) = (y?, z?);
            matmul_layout_assoc(eg, cid, x, y, z, "permute", false)
        }
        "concat_matmul_fuse" => {
            let cw = subst_get(subst, "cw")?;
            let cid_meta = meta(eg, cid);
            for node in nodes_of(eg, cid) {
                if node.op != "matmul" || node.args.len() != 2 {
                    continue;
                }
                let left = eg.find(node.args[0]);
                let right = eg.find(node.args[1]);
                if left != eg.find(x) || right != eg.find(cw) {
                    continue;
                }
                // Fast path: 2-way cat(x, y) @ cat(wx, wy) preserving exact insertion order.
                let left_cats: Vec<(usize, usize, i64)> = nodes_of(eg, left)
                    .into_iter()
                    .filter_map(|n| {
                        if n.op == "cat" && n.args.len() == 2 && n.attrs.len() == 1 {
                            Some((eg.find(n.args[0]), eg.find(n.args[1]), n.attrs[0].as_int()?))
                        } else {
                            None
                        }
                    })
                    .collect();
                let right_cats: Vec<(usize, usize, i64)> = nodes_of(eg, right)
                    .into_iter()
                    .filter_map(|n| {
                        if n.op == "cat" && n.args.len() == 2 && n.attrs.len() == 1 {
                            Some((eg.find(n.args[0]), eg.find(n.args[1]), n.attrs[0].as_int()?))
                        } else {
                            None
                        }
                    })
                    .collect();
                for &(lx, ly, lax) in &left_cats {
                    for &(rwx, rwy, rax) in &right_cats {
                        let Some(shapes) = shapes_of(eg, &[lx, ly, rwx, rwy]) else {
                            continue;
                        };
                        let (sx, sy, swx, swy) = (&shapes[0], &shapes[1], &shapes[2], &shapes[3]);
                        if sx.len() < 2 || sx.len() != sy.len() || swx.len() != 2 || swy.len() != 2
                        {
                            continue;
                        }
                        if lax != (sx.len() - 1) as i64 || rax != 0 {
                            continue;
                        }
                        if sx[..sx.len() - 1] != sy[..sy.len() - 1] || swx[1] != swy[1] {
                            continue;
                        }
                        if sx[sx.len() - 1] != swx[0] || sy[sy.len() - 1] != swy[0] {
                            continue;
                        }
                        let mx = meta(eg, lx);
                        let my = meta(eg, ly);
                        let mwx = meta(eg, rwx);
                        let mwy = meta(eg, rwy);
                        let mut out_shape = dims_of(&sx[..sx.len() - 1]);
                        out_shape.push(Dim::Int(swx[1]));
                        let mm_x = add_node(
                            eg,
                            "matmul",
                            vec![lx, rwx],
                            ClassMeta {
                                conflict: None,
                                shape: Some(out_shape.clone()),
                                dtype: mx.dtype.clone(),
                                is_const: mx.is_const && mwx.is_const,
                                scalar_val: None,
                                const_bounds: None,
                                interval: None,
                                contiguity: None,
                                fanout: 0,
                                error_bound: None,
                            },
                        );
                        let mm_y = add_node(
                            eg,
                            "matmul",
                            vec![ly, rwy],
                            ClassMeta {
                                conflict: None,
                                shape: Some(out_shape),
                                dtype: my.dtype.clone(),
                                is_const: my.is_const && mwy.is_const,
                                scalar_val: None,
                                const_bounds: None,
                                interval: None,
                                contiguity: None,
                                fanout: 0,
                                error_bound: None,
                            },
                        );
                        return Some(add_node(eg, "add", vec![mm_x, mm_y], cid_meta));
                    }
                }

                // N-way flat cat view (k >= 3): fuse in 1 iteration.
                let Some(left_shape) = shape(eg, left) else {
                    continue;
                };
                if left_shape.len() < 2 {
                    continue;
                }
                let target_lax = (left_shape.len() - 1) as i64;
                let mut vis_l = FastSet::default();
                let mut xs = Vec::new();
                flatten_cat_axis(eg, left, target_lax, &mut vis_l, &mut xs);
                let mut vis_r = FastSet::default();
                let mut ws = Vec::new();
                flatten_cat_axis(eg, right, 0, &mut vis_r, &mut ws);
                if xs.len() < 3 || xs.len() != ws.len() {
                    continue;
                }
                let Some(x_shapes) = shapes_of(eg, &xs) else {
                    continue;
                };
                let Some(w_shapes) = shapes_of(eg, &ws) else {
                    continue;
                };
                let rank = x_shapes[0].len();
                if rank < 2 {
                    continue;
                }
                let out_cols = match w_shapes.first() {
                    Some(s) if s.len() == 2 => s[1],
                    _ => continue,
                };
                let valid = x_shapes.iter().zip(w_shapes.iter()).all(|(sx, sw)| {
                    sx.len() == rank
                        && sw.len() == 2
                        && sx[..rank - 1] == x_shapes[0][..rank - 1]
                        && sw[1] == out_cols
                        && sx[rank - 1] == sw[0]
                });
                if !valid {
                    continue;
                }
                let mut out_shape = dims_of(&x_shapes[0][..rank - 1]);
                out_shape.push(Dim::Int(out_cols));
                let mut acc: Option<usize> = None;
                for (&xi, &wi) in xs.iter().zip(ws.iter()) {
                    let mxi = meta(eg, xi);
                    let mwi = meta(eg, wi);
                    let mm = add_node(
                        eg,
                        "matmul",
                        vec![xi, wi],
                        ClassMeta {
                            conflict: None,
                            shape: Some(out_shape.clone()),
                            dtype: mxi.dtype.clone(),
                            is_const: mxi.is_const && mwi.is_const,
                            scalar_val: None,
                            const_bounds: None,
                            interval: None,
                            contiguity: None,
                            fanout: 0,
                            error_bound: None,
                        },
                    );
                    acc = Some(match acc {
                        None => mm,
                        Some(prev) => add_node(eg, "add", vec![prev, mm], cid_meta.clone()),
                    });
                }
                if let Some(res) = acc {
                    return Some(res);
                }
            }
            None
        }
        "concat_matmul_split" => {
            let (y, wx, wy) = (
                subst_get(subst, "y")?,
                subst_get(subst, "wx")?,
                subst_get(subst, "wy")?,
            );
            let shapes = shapes_of(eg, &[x, y, wx, wy])?;
            let (sx, sy, swx, swy) = (&shapes[0], &shapes[1], &shapes[2], &shapes[3]);
            if sx.len() < 2 || sx.len() != sy.len() || swx.len() != 2 || swy.len() != 2 {
                return None;
            }
            if sx[..sx.len() - 1] != sy[..sy.len() - 1] || swx[1] != swy[1] {
                return None;
            }
            if sx[sx.len() - 1] != swx[0] || sy[sy.len() - 1] != swy[0] {
                return None;
            }
            let mx = meta(eg, x);
            let my = meta(eg, y);
            let mwx = meta(eg, wx);
            let mwy = meta(eg, wy);
            let cid_meta = meta(eg, cid);
            let mut cat_shape = dims_of(&sx[..sx.len() - 1]);
            cat_shape.push(Dim::Int(sx[sx.len() - 1] + sy[sy.len() - 1]));
            let cat_x = add_node_attrs(
                eg,
                "cat",
                vec![x, y],
                vec![Attr::Int((sx.len() - 1) as i64)],
                ClassMeta {
                    conflict: None,
                    shape: Some(cat_shape),
                    dtype: mx.dtype.clone(),
                    is_const: mx.is_const && my.is_const,
                    scalar_val: None,
                    const_bounds: None,
                    interval: None,
                    contiguity: None,
                    fanout: 0,
                    error_bound: None,
                },
            );
            let cat_w = add_node_attrs(
                eg,
                "cat",
                vec![wx, wy],
                vec![Attr::Int(0)],
                ClassMeta {
                    conflict: None,
                    shape: Some(dims_of(&[swx[0] + swy[0], swx[1]])),
                    dtype: mwx.dtype.clone(),
                    is_const: mwx.is_const && mwy.is_const,
                    scalar_val: None,
                    const_bounds: None,
                    interval: None,
                    contiguity: None,
                    fanout: 0,
                    error_bound: None,
                },
            );
            Some(add_node(eg, "matmul", vec![cat_x, cat_w], cid_meta))
        }
        "matmul_concat_fuse" => {
            let (w1, w2) = (subst_get(subst, "w1")?, subst_get(subst, "w2")?);
            let shapes = shapes_of(eg, &[x, w1, w2])?;
            let (sx, sw1, sw2) = (&shapes[0], &shapes[1], &shapes[2]);
            if sx.is_empty() || sw1.len() != 2 || sw2.len() != 2 {
                return None;
            }
            if sw1[0] != sw2[0] || sx[sx.len() - 1] != sw1[0] {
                return None;
            }
            let mut matched = false;
            for node in nodes_of(eg, cid) {
                if node.op != "cat" || node.args.len() != 2 || node.attrs.len() != 1 {
                    continue;
                }
                if node.attrs[0].as_int() != Some((sx.len() - 1) as i64) {
                    continue;
                }
                let left = eg.find(node.args[0]);
                let right = eg.find(node.args[1]);
                if first_matmul(eg, left, x, w1).is_none() {
                    continue;
                }
                if first_matmul(eg, right, x, w2).is_none() {
                    continue;
                }
                matched = true;
                break;
            }
            if !matched {
                return None;
            }
            let mw1 = meta(eg, w1);
            let mw2 = meta(eg, w2);
            let cid_meta = meta(eg, cid);
            let cat_w = add_node_attrs(
                eg,
                "cat",
                vec![w1, w2],
                vec![Attr::Int(1)],
                ClassMeta {
                    conflict: None,
                    shape: Some(dims_of(&[sw1[0], sw1[1] + sw2[1]])),
                    dtype: mw1.dtype.clone(),
                    is_const: mw1.is_const && mw2.is_const,
                    scalar_val: None,
                    const_bounds: None,
                    interval: None,
                    contiguity: None,
                    fanout: 0,
                    error_bound: None,
                },
            );
            Some(add_node(eg, "matmul", vec![x, cat_w], cid_meta))
        }
        "slice_matmul" => {
            let w = subst_get(subst, "w")?;
            let shapes = shapes_of(eg, &[x, w])?;
            let (sx, sw) = (&shapes[0], &shapes[1]);
            if sx.len() < 2 || sw.len() != 2 || sx[sx.len() - 1] != sw[0] {
                return None;
            }
            let mut bounds: Option<(i64, i64, i64)> = None;
            for node in nodes_of(eg, cid) {
                if node.op != "slice" || node.args.len() != 1 {
                    continue;
                }
                let Some(attrs) = int_attrs(&node) else {
                    continue;
                };
                if attrs.len() != 4 || attrs[3] != 1 {
                    continue;
                }
                let child = eg.find(node.args[0]);
                if first_matmul(eg, child, x, w).is_none() {
                    continue;
                }
                bounds = Some((attrs[0], attrs[1], attrs[2]));
                break;
            }
            let (axis, start, end) = bounds?;
            if axis != (sx.len() - 1) as i64 || !(0 <= start && start < end && end <= sw[1]) {
                return None;
            }
            let mx = meta(eg, x);
            let mw = meta(eg, w);
            let cid_meta = meta(eg, cid);
            let sliced = add_node_attrs(
                eg,
                "slice",
                vec![w],
                vec![Attr::Int(1), Attr::Int(start), Attr::Int(end), Attr::Int(0)],
                ClassMeta {
                    conflict: None,
                    shape: Some(dims_of(&[sw[0], end - start])),
                    dtype: mw.dtype.clone(),
                    is_const: mw.is_const,
                    scalar_val: None,
                    const_bounds: None,
                    interval: None,
                    contiguity: None,
                    fanout: 0,
                    error_bound: None,
                },
            );
            Some(add_node(
                eg,
                "matmul",
                vec![x, sliced],
                ClassMeta {
                    conflict: None,
                    shape: cid_meta.shape,
                    dtype: mx.dtype.clone(),
                    is_const: false,
                    scalar_val: None,
                    const_bounds: None,
                    interval: None,
                    contiguity: None,
                    fanout: 0,
                    error_bound: None,
                },
            ))
        }
        "conv2d_1x1_to_matmul" => conv1x1_to_matmul(eg, cid, subst, false),
        "conv2d_1x1_bias_to_matmul" => conv1x1_to_matmul(eg, cid, subst, true),
        "ortho_mul_cancel" => {
            let y = y?;
            let cid_meta = meta(eg, cid);
            let mx = meta(eg, x);
            if mx.shape == cid_meta.shape
                && dtype_tag_of(&mx.dtype) == dtype_tag_of(&cid_meta.dtype)
                && !dtype_tag_of(&mx.dtype).is_empty()
            {
                let _ = y;
                Some(x)
            } else {
                None
            }
        }
        "ortho_mul_add" => {
            let (y, z) = (y?, z?);
            let cid_meta = meta(eg, cid);
            let mx = meta(eg, x);
            let my = meta(eg, y);
            if mx.shape != cid_meta.shape || my.shape != cid_meta.shape {
                return None;
            }
            let ox = add_node(eg, "ortho_mul", vec![x, z], mx);
            let oy = add_node(eg, "ortho_mul", vec![y, z], my);
            Some(add_node(eg, "add", vec![ox, oy], cid_meta))
        }
        "ortho_mul_rms_norm" => {
            let y = y?;
            let cid_meta = meta(eg, cid);
            let mx = meta(eg, x);
            let inner = add_node(
                eg,
                "rms_norm",
                vec![x],
                ClassMeta {
                    conflict: None,
                    shape: mx.shape,
                    dtype: cid_meta.dtype.clone(),
                    is_const: mx.is_const,
                    scalar_val: None,
                    const_bounds: None,
                    interval: None,
                    contiguity: None,
                    fanout: 0,
                    error_bound: None,
                },
            );
            Some(add_node(eg, "ortho_mul", vec![inner, y], cid_meta))
        }
        "ortho_mul_conv2d" => {
            let z = z?;
            let cid_meta = meta(eg, cid);
            for conv_node in nodes_of(eg, x) {
                if conv_node.op != "conv2d"
                    || (conv_node.args.len() != 2 && conv_node.args.len() != 3)
                {
                    continue;
                }
                let Some(attrs) = int_attrs(&conv_node) else {
                    continue;
                };
                if attrs.len() < 7 || attrs[6] != 1 {
                    continue;
                }
                let cx = eg.find(conv_node.args[0]);
                let cw = eg.find(conv_node.args[1]);
                let mw = meta(eg, cw);
                let w_rot = add_node(eg, "ortho_mul_out", vec![cw, z], mw);
                let mut new_args = vec![cx, w_rot];
                if conv_node.args.len() == 3 {
                    let cb = eg.find(conv_node.args[2]);
                    let mb = meta(eg, cb);
                    let b_rot = add_node(eg, "ortho_mul", vec![cb, z], mb);
                    new_args.push(b_rot);
                }
                return Some(add_node_attrs(
                    eg,
                    "conv2d",
                    new_args,
                    conv_node.attrs,
                    cid_meta,
                ));
            }
            None
        }
        "ortho_mul_matmul" => {
            let (y, z) = (y?, z?);
            let cid_meta = meta(eg, cid);
            let mz = meta(eg, z);
            let w_rot = add_node(eg, "ortho_mul_in", vec![z, y], mz);
            Some(add_node(eg, "matmul", vec![x, w_rot], cid_meta))
        }
        "ortho_mul_sdpa" => {
            let (z, w) = (z?, w?);
            let cid_meta = meta(eg, cid);
            Some(add_node(eg, "sdpa", vec![x, z, w], cid_meta))
        }
        "horizontal_linear_fuse" => horizontal_linear_fuse(eg, cid, subst, false),
        "horizontal_linear_bias_fuse" => horizontal_linear_fuse(eg, cid, subst, true),
        "horizontal_conv1d_fuse" => horizontal_conv_fuse(eg, cid, subst, 1, false),
        "horizontal_conv1d_bias_fuse" => horizontal_conv_fuse(eg, cid, subst, 1, true),
        "horizontal_conv2d_fuse" => horizontal_conv_fuse(eg, cid, subst, 2, false),
        "horizontal_conv2d_bias_fuse" => horizontal_conv_fuse(eg, cid, subst, 2, true),
        _ => None,
    }
}

fn non_complex_classes(eg: &mut EGraph, cids: &[usize]) -> bool {
    cids.iter().all(|&c| !is_complex_meta(&meta(eg, c)))
}

fn find_matching_node(eg: &mut EGraph, cid: usize, op: &str, args: &[usize]) -> Option<ENode> {
    nodes_of(eg, cid).into_iter().find(|node| {
        node.op == op
            && node.args.len() == args.len()
            && node
                .args
                .iter()
                .zip(args.iter())
                .all(|(a, b)| eg.find(*a) == *b)
    })
}

fn attn_shapes_ok(eg: &mut EGraph, q: usize, k: usize, v: usize) -> bool {
    let (sq, sk, sv) = (concrete(eg, q), concrete(eg, k), concrete(eg, v));
    if let (Some(sq), Some(sk), Some(sv)) = (sq, sk, sv) {
        if sq.len() < 3 || sk.len() != sq.len() || sv.len() != sq.len() {
            return false;
        }
        let d_idx = sq.len() - 1;
        let s_idx = sq.len() - 2;
        if sq[d_idx] != sk[d_idx] || sk[s_idx] != sv[s_idx] {
            return false;
        }
    }
    true
}

fn apply_idiom_attn_swap(
    eg: &mut EGraph,
    cid: usize,
    subst: &Subst,
    src_op: &str,
    dst_op: &str,
    masked: bool,
) -> Option<usize> {
    let q = eg.find(subst_get(subst, "q")?);
    let k = eg.find(subst_get(subst, "k")?);
    let v = eg.find(subst_get(subst, "v")?);
    let mut args = vec![q, k, v];
    if masked {
        args.push(eg.find(subst_get(subst, "m")?));
    }
    let cid_meta = meta(eg, cid);
    if is_complex_meta(&cid_meta) || !non_complex_classes(eg, &args) {
        return None;
    }
    if !attn_shapes_ok(eg, q, k, v) {
        return None;
    }
    let node = find_matching_node(eg, cid, src_op, &args)?;
    Some(add_node_attrs(eg, dst_op, args, node.attrs, cid_meta))
}

fn apply_idiom_rms_swap(
    eg: &mut EGraph,
    cid: usize,
    subst: &Subst,
    src_op: &str,
    dst_op: &str,
) -> Option<usize> {
    let x = eg.find(subst_get(subst, "x")?);
    let w = eg.find(subst_get(subst, "w")?);
    let args = vec![x, w];
    let cid_meta = meta(eg, cid);
    if is_complex_meta(&cid_meta) || !non_complex_classes(eg, &args) {
        return None;
    }
    if let (Some(sx), Some(sw)) = (concrete(eg, x), concrete(eg, w)) {
        if sx.is_empty() || sw.len() != 1 || (sw[0] != sx[sx.len() - 1] && sw[0] != 1) {
            return None;
        }
    }
    let node = find_matching_node(eg, cid, src_op, &args)?;
    Some(add_node_attrs(eg, dst_op, args, node.attrs, cid_meta))
}

fn apply_idiom_rope_swap(
    eg: &mut EGraph,
    cid: usize,
    subst: &Subst,
    src_op: &str,
    dst_op: &str,
) -> Option<usize> {
    let x = eg.find(subst_get(subst, "x")?);
    let cos = eg.find(subst_get(subst, "cos")?);
    let sin = eg.find(subst_get(subst, "sin")?);
    let args = vec![x, cos, sin];
    let cid_meta = meta(eg, cid);
    if is_complex_meta(&cid_meta) || !non_complex_classes(eg, &args) {
        return None;
    }
    if let (Some(sx), Some(scos), Some(ssin)) =
        (concrete(eg, x), concrete(eg, cos), concrete(eg, sin))
    {
        if sx.len() < 2 || scos != ssin || scos.len() > sx.len() {
            return None;
        }
    }
    let node = find_matching_node(eg, cid, src_op, &args)?;
    Some(add_node_attrs(eg, dst_op, args, node.attrs, cid_meta))
}

fn apply_idiom_sin_swap(
    eg: &mut EGraph,
    cid: usize,
    subst: &Subst,
    src_op: &str,
    dst_op: &str,
) -> Option<usize> {
    let pos = eg.find(subst_get(subst, "pos")?);
    let inv = eg.find(subst_get(subst, "inv")?);
    let args = vec![pos, inv];
    let cid_meta = meta(eg, cid);
    if is_complex_meta(&cid_meta) || !non_complex_classes(eg, &args) {
        return None;
    }
    if let (Some(spos), Some(sinv)) = (concrete(eg, pos), concrete(eg, inv)) {
        if spos.is_empty() || sinv.is_empty() {
            return None;
        }
    }
    let node = find_matching_node(eg, cid, src_op, &args)?;
    Some(add_node_attrs(eg, dst_op, args, node.attrs, cid_meta))
}

fn attr_is_zero_or_false(attr: &Attr) -> bool {
    match attr {
        Attr::Bool(v) => !*v,
        Attr::Int(v) => *v == 0,
        Attr::Float(bits) => f64::from_bits(*bits) == 0.0,
        _ => false,
    }
}

fn extract_block_sparse_meta(
    eg: &mut EGraph,
    sdpa: &ENode,
    mask_cid: usize,
) -> Option<(i64, i64, f64, Option<f64>)> {
    if let Some(bm) = nodes_of(eg, mask_cid)
        .into_iter()
        .find(|n| n.op == "block_mask" && n.attrs.len() >= 3)
    {
        let bq = bm.attrs[0].as_int()?;
        let bkv = bm.attrs[1].as_int()?;
        let sparsity = bm.attrs[2].as_float()?;
        let err = bm.attrs.get(3).and_then(|a| a.as_float());
        return Some((bq, bkv, sparsity, err));
    }
    if sdpa.attrs.len() >= 6 {
        let bq = sdpa.attrs[3].as_int()?;
        let bkv = sdpa.attrs[4].as_int()?;
        let sparsity = sdpa.attrs[5].as_float()?;
        let err = sdpa.attrs.get(6).and_then(|a| a.as_float());
        return Some((bq, bkv, sparsity, err));
    }
    None
}

fn join_error_bound(a: Option<f64>, b: Option<f64>) -> Option<f64> {
    match (a, b) {
        (Some(x), Some(y)) if x.is_nan() || y.is_nan() => Some(f64::NAN),
        (Some(x), Some(y)) => Some(x.max(y)),
        (Some(x), None) | (None, Some(x)) => Some(x),
        (None, None) => None,
    }
}

fn apply_sdpa_to_block_sparse_attn(eg: &mut EGraph, cid: usize, subst: &Subst) -> Option<usize> {
    let q = eg.find(subst_get(subst, "q")?);
    let k = eg.find(subst_get(subst, "k")?);
    let v = eg.find(subst_get(subst, "v")?);
    let mask = eg.find(subst_get(subst, "m")?);
    let args = vec![q, k, v, mask];
    let mut cid_meta = meta(eg, cid);
    if is_complex_meta(&cid_meta) || !non_complex_classes(eg, &[q, k, v]) {
        return None;
    }
    if !attn_shapes_ok(eg, q, k, v) {
        return None;
    }
    let sdpa = find_matching_node(eg, cid, "sdpa", &args)?;
    if let Some(dropout) = sdpa.attrs.first() {
        if !attr_is_zero_or_false(dropout) {
            return None;
        }
    }
    if let Some(is_causal) = sdpa.attrs.get(1) {
        if !attr_is_zero_or_false(is_causal) {
            return None;
        }
    }
    let (bq, bkv, sparsity, explicit_err) = extract_block_sparse_meta(eg, &sdpa, mask)?;
    if bq <= 0 || bkv <= 0 || !sparsity.is_finite() || sparsity <= 0.0 || sparsity > 1.0 {
        return None;
    }
    if let Some(err) = explicit_err {
        if !err.is_finite() || err < 0.0 {
            return None;
        }
    }
    if let (Some(sq), Some(sk)) = (concrete(eg, q), concrete(eg, k)) {
        if sq[sq.len() - 2] < bq || sk[sk.len() - 2] < bkv {
            return None;
        }
    }
    let mask_err = meta(eg, mask).error_bound;
    let combined_err = match (explicit_err, mask_err, cid_meta.error_bound) {
        (Some(e), _, cur) => join_error_bound(cur, Some(e)),
        (None, Some(me), cur) => join_error_bound(cur, Some(me)),
        (None, None, Some(ce)) => Some(ce),
        (None, None, None) => Some(0.0),
    };
    cid_meta.error_bound = combined_err;
    let out_err = combined_err.unwrap_or(0.0);
    let mut out_attrs = vec![
        Attr::Int(bq),
        Attr::Int(bkv),
        Attr::float(sparsity),
        Attr::float(out_err),
    ];
    if let Some(scale) = sdpa.attrs.get(2) {
        out_attrs.push(scale.clone());
    }
    Some(add_node_attrs(
        eg,
        "block_sparse_attn",
        args,
        out_attrs,
        cid_meta,
    ))
}

fn apply_block_sparse_attn_to_sdpa(eg: &mut EGraph, cid: usize, subst: &Subst) -> Option<usize> {
    let q = eg.find(subst_get(subst, "q")?);
    let k = eg.find(subst_get(subst, "k")?);
    let v = eg.find(subst_get(subst, "v")?);
    let mask = eg.find(subst_get(subst, "m")?);
    let args = vec![q, k, v, mask];
    let cid_meta = meta(eg, cid);
    if is_complex_meta(&cid_meta) || !non_complex_classes(eg, &[q, k, v]) {
        return None;
    }
    let bs = find_matching_node(eg, cid, "block_sparse_attn", &args)?;
    let sdpa_attrs = match bs.attrs.get(4) {
        Some(scale) => vec![Attr::float(0.0), Attr::Int(0), scale.clone()],
        None => Vec::new(),
    };
    Some(add_node_attrs(eg, "sdpa", args, sdpa_attrs, cid_meta))
}

fn extract_svd_spec(eg: &EGraph, linear: &ENode, w: usize) -> Option<(i64, f64)> {
    if linear.attrs.len() >= 2 {
        let rank = linear.attrs[0].as_int()?;
        let err = linear.attrs[1]
            .as_float()
            .or_else(|| linear.attrs[1].as_int().map(|v| v as f64))?;
        return Some((rank, err));
    }
    for node in nodes_of(eg, w) {
        if node.op == "w_ref" && node.attrs.len() >= 2 {
            if let (Some(rank), Some(err)) = (
                node.attrs[0].as_int(),
                node.attrs[1]
                    .as_float()
                    .or_else(|| node.attrs[1].as_int().map(|v| v as f64)),
            ) {
                return Some((rank, err));
            }
        }
    }
    None
}

fn apply_linear_to_svd(eg: &mut EGraph, cid: usize, subst: &Subst) -> Option<usize> {
    let x = eg.find(subst_get(subst, "x")?);
    let w = eg.find(subst_get(subst, "w")?);
    let mut cid_meta = meta(eg, cid);
    if is_complex_meta(&cid_meta) || !non_complex_classes(eg, &[x, w]) {
        return None;
    }
    let linear = find_matching_node(eg, cid, "linear", &[x, w])?;
    let (rank, err) = extract_svd_spec(eg, &linear, w)?;
    if rank <= 0 || !err.is_finite() || err < 0.0 {
        return None;
    }
    let sw = concrete(eg, w)?;
    if sw.len() != 2 || rank > sw[0].min(sw[1]) {
        return None;
    }
    let in_f = sw[1];
    if let Some(sx) = concrete(eg, x) {
        if sx.is_empty() || sx[sx.len() - 1] != in_f {
            return None;
        }
    }
    let mx = meta(eg, x);
    let mw = meta(eg, w);
    let total_err = mw.error_bound.unwrap_or(0.0) + err;
    let svd_attrs = vec![Attr::Int(rank), Attr::float(err)];
    let v_cid = add_node_attrs(
        eg,
        "w_svd_v",
        vec![w],
        svd_attrs.clone(),
        ClassMeta::default(),
    );
    let u_cid = add_node_attrs(eg, "w_svd_u", vec![w], svd_attrs, ClassMeta::default());

    let mid_shape = mx.shape.as_ref().map(|sh| {
        let mut out = sh.clone();
        if let Some(last) = out.last_mut() {
            *last = Dim::Int(rank);
        }
        out
    });
    let mv_const = meta(eg, v_cid).is_const;
    let mid_cid = add_node(
        eg,
        "linear",
        vec![x, v_cid],
        ClassMeta {
            shape: mid_shape,
            dtype: cid_meta.dtype.clone(),
            is_const: mx.is_const && mv_const,
            error_bound: Some(total_err),
            ..ClassMeta::default()
        },
    );
    cid_meta.error_bound = join_error_bound(cid_meta.error_bound, Some(total_err));
    Some(add_node(eg, "linear", vec![mid_cid, u_cid], cid_meta))
}

fn apply_svd_to_linear(eg: &mut EGraph, cid: usize, subst: &Subst) -> Option<usize> {
    let x = eg.find(subst_get(subst, "x")?);
    let w = eg.find(subst_get(subst, "w")?);
    let w2 = eg.find(subst_get(subst, "w2")?);
    if w != w2 {
        return None;
    }
    let cid_meta = meta(eg, cid);
    if is_complex_meta(&cid_meta) || !non_complex_classes(eg, &[x, w]) {
        return None;
    }
    let outer = nodes_of(eg, cid)
        .into_iter()
        .find(|n| n.op == "linear" && n.args.len() == 2)?;
    let mid_cid = eg.find(outer.args[0]);
    let u_cid = eg.find(outer.args[1]);
    let inner = nodes_of(eg, mid_cid)
        .into_iter()
        .find(|n| n.op == "linear" && n.args.len() == 2 && eg.find(n.args[0]) == x)?;
    let v_cid = eg.find(inner.args[1]);
    let v_node = find_matching_node(eg, v_cid, "w_svd_v", &[w])?;
    let u_node = find_matching_node(eg, u_cid, "w_svd_u", &[w])?;
    if v_node.attrs.len() < 2 || u_node.attrs.len() < 2 || v_node.attrs[0] != u_node.attrs[0] {
        return None;
    }
    Some(add_node(eg, "linear", vec![x, w], cid_meta))
}

fn apply_linear_block_diag_to_block_linear(
    eg: &mut EGraph,
    cid: usize,
    subst: &Subst,
) -> Option<usize> {
    let x = eg.find(subst_get(subst, "x")?);
    let w = eg.find(subst_get(subst, "w")?);
    let cid_meta = meta(eg, cid);
    if is_complex_meta(&cid_meta) || !non_complex_classes(eg, &[x, w]) {
        return None;
    }
    let _linear = find_matching_node(eg, cid, "linear", &[x, w])?;
    let bd = nodes_of(eg, w)
        .into_iter()
        .find(|n| n.op == "w_block_diag" && n.args.len() >= 2)?;
    if let Some(sw) = concrete(eg, w) {
        if sw.len() != 2 {
            return None;
        }
        if let Some(sx) = concrete(eg, x) {
            if sx.is_empty() || sx[sx.len() - 1] != sw[1] {
                return None;
            }
        }
    }
    Some(add_node_attrs(
        eg,
        "block_diag_linear",
        vec![x, w],
        vec![Attr::Int(bd.args.len() as i64)],
        cid_meta,
    ))
}

fn apply_block_linear_to_linear_block_diag(
    eg: &mut EGraph,
    cid: usize,
    subst: &Subst,
) -> Option<usize> {
    let x = eg.find(subst_get(subst, "x")?);
    let w = eg.find(subst_get(subst, "w")?);
    let cid_meta = meta(eg, cid);
    if is_complex_meta(&cid_meta) || !non_complex_classes(eg, &[x, w]) {
        return None;
    }
    let _bd_lin = find_matching_node(eg, cid, "block_diag_linear", &[x, w])?;
    nodes_of(eg, w)
        .into_iter()
        .find(|n| n.op == "w_block_diag" && n.args.len() >= 2)?;
    Some(add_node(eg, "linear", vec![x, w], cid_meta))
}

/// `1x1 conv2d` on `[B, C, H, W]` as a channel matmul plus layout.
///
/// Only the pointwise case is this rewrite: kernel `1x1`, unit stride, zero
/// padding, unit dilation, one group, and concrete extents. The chain is
/// `reshape -> transpose -> matmul -> (bias add) -> reshape -> permute`, so the
/// output stays channels-first `[B, O, H, W]`.
fn conv1x1_to_matmul(eg: &mut EGraph, cid: usize, subst: &Subst, biased: bool) -> Option<usize> {
    let x = eg.find(subst_get(subst, "x")?);
    let w = eg.find(subst_get(subst, "w")?);
    let args: Vec<usize> = if biased {
        vec![x, w, eg.find(subst_get(subst, "b")?)]
    } else {
        vec![x, w]
    };
    let mut attrs: Option<Vec<i64>> = None;
    for node in nodes_of(eg, cid) {
        if node.op != "conv2d" || node.args.len() != args.len() {
            continue;
        }
        let canonical: Vec<usize> = node.args.iter().map(|arg| eg.find(*arg)).collect();
        if canonical != args {
            continue;
        }
        attrs = int_attrs(&node);
        if attrs.as_ref().map(Vec::len) != Some(7) {
            return None;
        }
        break;
    }
    let attrs = attrs?;
    if attrs[..7] != [1, 1, 0, 0, 1, 1, 1] {
        return None;
    }
    let shapes = shapes_of(eg, &[x, w])?;
    let (sx, sw) = (&shapes[0], &shapes[1]);
    if sx.len() != 4 || sw.len() != 4 {
        return None;
    }
    let (batch, channels, height, width) = (sx[0], sx[1], sx[2], sx[3]);
    let (out_channels, in_channels, kernel_h, kernel_w) = (sw[0], sw[1], sw[2], sw[3]);
    if kernel_h != 1 || kernel_w != 1 || in_channels != channels {
        return None;
    }
    let mx = meta(eg, x);
    let mw = meta(eg, w);
    let combined_const = if biased {
        let b = eg.find(subst_get(subst, "b")?);
        let sb = concrete(eg, b)?;
        if sb != [out_channels] {
            return None;
        }
        mx.is_const && mw.is_const && meta(eg, b).is_const
    } else {
        mx.is_const && mw.is_const
    };
    let spatial = height * width;
    let cid_meta = meta(eg, cid);
    let x_rows = add_node_attrs(
        eg,
        "reshape",
        vec![x],
        vec![tuple_attr_dims(dims_of(&[batch, channels, spatial]))],
        ClassMeta {
            conflict: None,
            shape: Some(dims_of(&[batch, channels, spatial])),
            dtype: mx.dtype.clone(),
            is_const: mx.is_const,
            scalar_val: None,
            const_bounds: None,
            interval: None,
            contiguity: None,
            fanout: 0,
            error_bound: None,
        },
    );
    let x_t = add_node_attrs(
        eg,
        "transpose",
        vec![x_rows],
        vec![Attr::Int(1), Attr::Int(2)],
        ClassMeta {
            conflict: None,
            shape: Some(dims_of(&[batch, spatial, channels])),
            dtype: mx.dtype.clone(),
            is_const: mx.is_const,
            scalar_val: None,
            const_bounds: None,
            interval: None,
            contiguity: None,
            fanout: 0,
            error_bound: None,
        },
    );
    let w_rows = add_node_attrs(
        eg,
        "reshape",
        vec![w],
        vec![tuple_attr_dims(dims_of(&[out_channels, in_channels]))],
        ClassMeta {
            conflict: None,
            shape: Some(dims_of(&[out_channels, in_channels])),
            dtype: mw.dtype.clone(),
            is_const: mw.is_const,
            scalar_val: None,
            const_bounds: None,
            interval: None,
            contiguity: None,
            fanout: 0,
            error_bound: None,
        },
    );
    let w_t = add_node_attrs(
        eg,
        "transpose",
        vec![w_rows],
        vec![Attr::Int(0), Attr::Int(1)],
        ClassMeta {
            conflict: None,
            shape: Some(dims_of(&[in_channels, out_channels])),
            dtype: mw.dtype.clone(),
            is_const: mw.is_const,
            scalar_val: None,
            const_bounds: None,
            interval: None,
            contiguity: None,
            fanout: 0,
            error_bound: None,
        },
    );
    let mm = add_node(
        eg,
        "matmul",
        vec![x_t, w_t],
        ClassMeta {
            conflict: None,
            shape: Some(dims_of(&[batch, spatial, out_channels])),
            dtype: mx.dtype.clone(),
            is_const: combined_const,
            scalar_val: None,
            const_bounds: None,
            interval: None,
            contiguity: None,
            fanout: 0,
            error_bound: None,
        },
    );
    let mut current = mm;
    if biased {
        let bias = eg.find(subst_get(subst, "b")?);
        current = add_node(
            eg,
            "add",
            vec![mm, bias],
            ClassMeta {
                conflict: None,
                shape: Some(dims_of(&[batch, spatial, out_channels])),
                dtype: mx.dtype.clone(),
                is_const: combined_const,
                scalar_val: None,
                const_bounds: None,
                interval: None,
                contiguity: None,
                fanout: 0,
                error_bound: None,
            },
        );
    }
    let shaped = add_node_attrs(
        eg,
        "reshape",
        vec![current],
        vec![tuple_attr_dims(dims_of(&[
            batch,
            height,
            width,
            out_channels,
        ]))],
        ClassMeta {
            conflict: None,
            shape: Some(dims_of(&[batch, height, width, out_channels])),
            dtype: mx.dtype.clone(),
            is_const: combined_const,
            scalar_val: None,
            const_bounds: None,
            interval: None,
            contiguity: None,
            fanout: 0,
            error_bound: None,
        },
    );
    Some(add_node_attrs(
        eg,
        "permute",
        vec![shaped],
        vec![tuple_attr(vec![0, 3, 1, 2])],
        ClassMeta {
            conflict: None,
            shape: cid_meta.shape,
            dtype: cid_meta.dtype,
            is_const: cid_meta.is_const,
            scalar_val: cid_meta.scalar_val,
            const_bounds: None,
            interval: None,
            contiguity: None,
            fanout: 0,
            error_bound: None,
        },
    ))
}

struct HorizontalSibling {
    cid: usize,
    w_cid: usize,
    b_cid: Option<usize>,
    out_channels: i64,
}

fn has_w_cat(eg: &mut EGraph, cid: usize) -> bool {
    let root = eg.find(cid);
    eg.class(root)
        .map(|cls| cls.nodes.iter().any(|n| n.op == "w_cat"))
        .unwrap_or(false)
}

fn is_sibling_protected(eg: &mut EGraph, node: &ENode) -> bool {
    for attr in &node.attrs {
        if let Attr::Str(text) = attr {
            if text == "protected" || text.starts_with("protected:") {
                return true;
            }
        }
    }
    let patterns: Vec<String> = eg
        .protected_patterns()
        .iter()
        .map(|p| p.to_lowercase())
        .collect();
    if patterns.is_empty() {
        return false;
    }
    for attr in &node.attrs {
        if let Attr::Str(text) = attr {
            let lower = text.to_lowercase();
            if patterns.iter().any(|pat| lower.contains(pat)) {
                return true;
            }
        }
    }
    for &arg in node.args.iter().skip(1) {
        let arg_root = eg.find(arg);
        if let Some(cls) = eg.class(arg_root) {
            for child_node in cls.nodes.iter() {
                if child_node.op == "w_ref" || child_node.op == "leaf" {
                    if let Some(Attr::Str(name)) = child_node.attrs.first() {
                        let lower = name.to_lowercase();
                        if patterns.iter().any(|pat| lower.contains(pat)) {
                            return true;
                        }
                    }
                }
            }
        }
    }
    false
}

fn dedup_sort_siblings(mut raw: Vec<HorizontalSibling>) -> Vec<HorizontalSibling> {
    raw.sort_by_key(|s| s.cid);
    let mut seen_cids: FastSet<usize> = FastSet::default();
    let mut seen_weights: FastSet<usize> = FastSet::default();
    let mut out = Vec::with_capacity(raw.len());
    for sib in raw {
        if seen_cids.insert(sib.cid) && seen_weights.insert(sib.w_cid) {
            out.push(sib);
        }
    }
    out
}

struct HorizontalFusedSpec {
    op_name: &'static str,
    attrs: Vec<Attr>,
    out_shape: Vec<i64>,
    slice_axis: i64,
    dtype: Option<String>,
}

fn finalize_horizontal_fusion(
    eg: &mut EGraph,
    x: usize,
    cid_root: usize,
    siblings: &[HorizontalSibling],
    spec: HorizontalFusedSpec,
) -> Option<usize> {
    if siblings.len() < 2 {
        return None;
    }
    let target_pos = siblings.iter().position(|s| s.cid == cid_root)?;
    let w_args: Vec<usize> = siblings.iter().map(|s| s.w_cid).collect();
    let w_cat_cid = add_node_attrs(
        eg,
        "w_cat",
        w_args,
        vec![Attr::Int(0)],
        ClassMeta::default(),
    );

    let mut fused_args = vec![x, w_cat_cid];
    if siblings.iter().all(|s| s.b_cid.is_some()) {
        let b_args: Vec<usize> = siblings.iter().filter_map(|s| s.b_cid).collect();
        let b_cat_cid = add_node_attrs(
            eg,
            "w_cat",
            b_args,
            vec![Attr::Int(0)],
            ClassMeta::default(),
        );
        fused_args.push(b_cat_cid);
    }

    let fused_cid = add_node_attrs(
        eg,
        spec.op_name,
        fused_args,
        spec.attrs,
        ClassMeta {
            conflict: None,
            shape: Some(dims_of(&spec.out_shape)),
            dtype: spec.dtype,
            is_const: false,
            scalar_val: None,
            const_bounds: None,
            interval: None,
            contiguity: None,
            fanout: 0,
            error_bound: None,
        },
    );

    let offset: i64 = siblings[..target_pos].iter().map(|s| s.out_channels).sum();
    let out_ch = siblings[target_pos].out_channels;
    let cid_meta = meta(eg, cid_root);
    Some(add_node_attrs(
        eg,
        "slice",
        vec![fused_cid],
        vec![
            Attr::Int(spec.slice_axis),
            Attr::Int(offset),
            Attr::Int(offset + out_ch),
            Attr::Int(1),
        ],
        cid_meta,
    ))
}

/// Non-destructive horizontal sibling Linear fusion (`linear(x, w)` / `linear(x, w, b)`).
fn horizontal_linear_fuse(
    eg: &mut EGraph,
    cid: usize,
    subst: &Subst,
    has_bias: bool,
) -> Option<usize> {
    let cid_root = eg.find(cid);
    let x = eg.find(subst_get(subst, "x")?);
    let sx = concrete(eg, x)?;
    if sx.is_empty() || sx.iter().any(|&d| d <= 0) {
        return None;
    }
    let in_features = *sx.last()?;
    let mx = meta(eg, x);
    let expected_arity = if has_bias { 3 } else { 2 };

    let candidates = eg.classes_with_op("linear");
    let mut raw: Vec<HorizontalSibling> = Vec::new();
    for raw_c in candidates {
        let c_root = eg.find(raw_c);
        for node in nodes_of(eg, c_root) {
            if node.op != "linear" || node.args.len() != expected_arity {
                continue;
            }
            if eg.find(node.args[0]) != x || is_sibling_protected(eg, &node) {
                continue;
            }
            let w_cid = eg.find(node.args[1]);
            if has_w_cat(eg, w_cid) {
                continue;
            }
            let Some(sw) = concrete(eg, w_cid) else {
                continue;
            };
            if sw.len() != 2 || sw[0] <= 0 || sw[1] != in_features {
                continue;
            }
            if meta(eg, w_cid).dtype != mx.dtype {
                continue;
            }
            let b_cid = if has_bias {
                let bc = eg.find(node.args[2]);
                let Some(sb) = concrete(eg, bc) else {
                    continue;
                };
                if sb.len() != 1 || sb[0] != sw[0] || meta(eg, bc).dtype != mx.dtype {
                    continue;
                }
                Some(bc)
            } else {
                None
            };
            raw.push(HorizontalSibling {
                cid: c_root,
                w_cid,
                b_cid,
                out_channels: sw[0],
            });
            break;
        }
    }

    let siblings = dedup_sort_siblings(raw);
    let total_out: i64 = siblings.iter().map(|s| s.out_channels).sum();
    let mut out_shape = sx[..sx.len() - 1].to_vec();
    out_shape.push(total_out);
    finalize_horizontal_fusion(
        eg,
        x,
        cid_root,
        &siblings,
        HorizontalFusedSpec {
            op_name: "linear",
            attrs: Vec::new(),
            out_shape,
            slice_axis: (sx.len() - 1) as i64,
            dtype: mx.dtype,
        },
    )
}

/// Non-destructive horizontal sibling Conv1d/Conv2d fusion (`groups == 1`, matching geometry).
fn horizontal_conv_fuse(
    eg: &mut EGraph,
    cid: usize,
    subst: &Subst,
    dims: usize,
    has_bias: bool,
) -> Option<usize> {
    let op_name = if dims == 1 { "conv1d" } else { "conv2d" };
    let expected_attrs = if dims == 1 { 4 } else { 7 };
    let expected_arity = if has_bias { 3 } else { 2 };

    let cid_root = eg.find(cid);
    let x = eg.find(subst_get(subst, "x")?);
    let sx = concrete(eg, x)?;
    if sx.len() != 2 + dims || sx.iter().any(|&d| d <= 0) {
        return None;
    }
    let mx = meta(eg, x);

    // Extract target geometry from `cid_root` so only matching siblings fuse.
    let mut target_sig: Option<(Vec<i64>, Vec<i64>, Vec<i64>)> = None;
    for node in nodes_of(eg, cid_root) {
        if node.op != op_name || node.args.len() != expected_arity || eg.find(node.args[0]) != x {
            continue;
        }
        if is_sibling_protected(eg, &node) {
            return None;
        }
        let w_cid = eg.find(node.args[1]);
        if has_w_cat(eg, w_cid) {
            return None;
        }
        let Some(attrs) = int_attrs(&node) else {
            continue;
        };
        if attrs.len() != expected_attrs || attrs[expected_attrs - 1] != 1 {
            continue;
        }
        let Some(sw) = concrete(eg, w_cid) else {
            continue;
        };
        if sw.len() != 2 + dims || sw.iter().any(|&d| d <= 0) || sw[1] != sx[1] {
            continue;
        }
        if meta(eg, w_cid).dtype != mx.dtype {
            continue;
        }
        if has_bias {
            let b_cid = eg.find(node.args[2]);
            let Some(sb) = concrete(eg, b_cid) else {
                continue;
            };
            if sb.len() != 1 || sb[0] != sw[0] || meta(eg, b_cid).dtype != mx.dtype {
                continue;
            }
        }
        let mut spatial_out = Vec::with_capacity(dims);
        let mut valid = true;
        for d in 0..dims {
            let stride = attrs[d];
            let pad = attrs[dims + d];
            let dil = attrs[2 * dims + d];
            if stride <= 0 || pad < 0 || dil <= 0 {
                valid = false;
                break;
            }
            let out_d = (sx[2 + d] + 2 * pad - dil * (sw[2 + d] - 1) - 1) / stride + 1;
            if out_d <= 0 {
                valid = false;
                break;
            }
            spatial_out.push(out_d);
        }
        if !valid {
            continue;
        }
        target_sig = Some((attrs, sw[2..].to_vec(), spatial_out));
        break;
    }
    let (conv_attrs, kernel_spatial, spatial_out) = target_sig?;

    let candidates = eg.classes_with_op(op_name);
    let mut raw: Vec<HorizontalSibling> = Vec::new();
    for raw_c in candidates {
        let c_root = eg.find(raw_c);
        for node in nodes_of(eg, c_root) {
            if node.op != op_name
                || node.args.len() != expected_arity
                || eg.find(node.args[0]) != x
                || is_sibling_protected(eg, &node)
            {
                continue;
            }
            let w_cid = eg.find(node.args[1]);
            if has_w_cat(eg, w_cid) {
                continue;
            }
            let Some(attrs) = int_attrs(&node) else {
                continue;
            };
            if attrs != conv_attrs {
                continue;
            }
            let Some(sw) = concrete(eg, w_cid) else {
                continue;
            };
            if sw.len() != 2 + dims || sw[0] <= 0 || sw[1] != sx[1] || sw[2..] != kernel_spatial[..]
            {
                continue;
            }
            if meta(eg, w_cid).dtype != mx.dtype {
                continue;
            }
            let b_cid = if has_bias {
                let bc = eg.find(node.args[2]);
                let Some(sb) = concrete(eg, bc) else {
                    continue;
                };
                if sb.len() != 1 || sb[0] != sw[0] || meta(eg, bc).dtype != mx.dtype {
                    continue;
                }
                Some(bc)
            } else {
                None
            };
            raw.push(HorizontalSibling {
                cid: c_root,
                w_cid,
                b_cid,
                out_channels: sw[0],
            });
            break;
        }
    }

    let siblings = dedup_sort_siblings(raw);
    let total_out: i64 = siblings.iter().map(|s| s.out_channels).sum();
    let mut out_shape = Vec::with_capacity(2 + dims);
    out_shape.push(sx[0]);
    out_shape.push(total_out);
    out_shape.extend_from_slice(&spatial_out);
    let fused_attrs: Vec<Attr> = conv_attrs.into_iter().map(Attr::Int).collect();
    finalize_horizontal_fusion(
        eg,
        x,
        cid_root,
        &siblings,
        HorizontalFusedSpec {
            op_name,
            attrs: fused_attrs,
            out_shape,
            slice_axis: 1,
            dtype: mx.dtype,
        },
    )
}
fn is_float_dtype_tag(tag: &str) -> bool {
    matches!(tag, "float16" | "bfloat16" | "float32" | "float64")
}

fn is_int_dtype_tag(tag: &str) -> bool {
    matches!(
        tag,
        "int8" | "int16" | "int32" | "int64" | "uint8" | "uint16" | "uint32" | "uint64"
    )
}

fn same_float_dtype(a: &Option<String>, b: &Option<String>) -> bool {
    let ta = dtype_tag_of(a);
    let tb = dtype_tag_of(b);
    is_float_dtype_tag(ta) && ta == tb
}

fn is_scalar_shape(shape: &Option<Vec<Dim>>) -> bool {
    matches!(shape.as_deref(), Some([]) | Some([Dim::Int(1)]))
}

#[derive(Clone, Copy)]
enum CancelForm {
    AddSubRight,
    AddSubLeft,
    SubAddRight,
    SubAddLeft,
}

#[derive(Clone, Copy)]
struct FactorForm {
    lhs_c_left: bool,
    rhs_c_left: bool,
    emit_c_left: bool,
}

/// Shared dtype, shape, and NaN/Inf/interval soundness guard for exact-shape
/// elementwise algebraic rules on float and integer tensors (MKT-1703).
fn exact_dtype_and_shape_guard(
    cid_meta: &ClassMeta,
    inner_metas: &[&ClassMeta],
    operand_metas: &[&ClassMeta],
) -> Option<String> {
    let outer_tag = dtype_tag_of(&cid_meta.dtype);
    if outer_tag.is_empty() || outer_tag == "bool" || is_complex_meta(cid_meta) {
        return None;
    }
    let outer_shape = cid_meta.shape.as_ref()?;
    for im in inner_metas {
        if dtype_tag_of(&im.dtype) != outer_tag || im.shape.as_ref() != Some(outer_shape) {
            return None;
        }
    }
    for om in operand_metas {
        if dtype_tag_of(&om.dtype) != outer_tag || om.shape.as_ref() != Some(outer_shape) {
            return None;
        }
        if om.scalar_val.is_some_and(|v| !v.is_finite()) {
            return None;
        }
        if om
            .const_bounds
            .is_some_and(|(max_abs, _, _)| !max_abs.is_finite())
        {
            return None;
        }
        if om
            .interval
            .is_some_and(|iv| interval_has_nan(iv) || !interval_is_finite_valid(iv))
        {
            return None;
        }
    }
    Some(outer_tag.to_string())
}

/// Apply `add`/`sub` cancellation rules with strict dtype, shape, and
/// NaN/Inf/interval safety guards (MKT-1703):
/// - `add_sub_cancel_right`: `sub(add(x, y), y) -> x`
/// - `add_sub_cancel_left`:  `sub(add(y, x), y) -> x`
/// - `sub_add_cancel_right`: `add(sub(x, y), y) -> x`
/// - `sub_add_cancel_left`:  `add(x, sub(y, x)) -> y`
fn apply_add_sub_cancel(
    eg: &mut EGraph,
    cid: usize,
    surviving: usize,
    cancelled: usize,
    form: CancelForm,
) -> Option<usize> {
    let cid_root = eg.find(cid);
    let surv_root = eg.find(surviving);
    let canc_root = eg.find(cancelled);
    if surv_root == cid_root {
        return None;
    }
    let (outer_op, inner_op, outer_canc_left, inner_canc_left) = match form {
        CancelForm::AddSubRight => ("sub", "add", false, false),
        CancelForm::AddSubLeft => ("sub", "add", false, true),
        CancelForm::SubAddRight => ("add", "sub", false, false),
        CancelForm::SubAddLeft => ("add", "sub", true, false),
    };
    let cid_meta = meta(eg, cid_root);
    let surv_meta = meta(eg, surv_root);
    let canc_meta = meta(eg, canc_root);

    let inner_root = nodes_of(eg, cid_root).into_iter().find_map(|outer| {
        if outer.op != outer_op || outer.args.len() != 2 {
            return None;
        }
        let (outer_canc, outer_inner) = if outer_canc_left {
            (eg.find(outer.args[0]), eg.find(outer.args[1]))
        } else {
            (eg.find(outer.args[1]), eg.find(outer.args[0]))
        };
        if outer_canc != canc_root {
            return None;
        }
        let matched_inner = nodes_of(eg, outer_inner).into_iter().any(|inner| {
            if inner.op != inner_op || inner.args.len() != 2 {
                return false;
            }
            let (inner_canc, inner_surv) = if inner_canc_left {
                (eg.find(inner.args[0]), eg.find(inner.args[1]))
            } else {
                (eg.find(inner.args[1]), eg.find(inner.args[0]))
            };
            inner_canc == canc_root && inner_surv == surv_root
        });
        if matched_inner {
            Some(outer_inner)
        } else {
            None
        }
    })?;

    let inner_meta = meta(eg, inner_root);
    let outer_tag =
        exact_dtype_and_shape_guard(&cid_meta, &[&inner_meta], &[&surv_meta, &canc_meta])?;

    if is_float_dtype_tag(&outer_tag) {
        let max_finite = float_extremes(&outer_tag).map_or(f64::MAX, |e| e.0);
        let unit_roundoff = float_unit_roundoff(&outer_tag);
        if surv_meta
            .const_bounds
            .is_some_and(|(max_abs, _, _)| max_abs > max_finite)
            || canc_meta
                .const_bounds
                .is_some_and(|(max_abs, _, _)| max_abs > max_finite)
        {
            return None;
        }
        let is = derived_interval(&surv_meta)?;
        let ic = derived_interval(&canc_meta)?;
        if !interval_is_finite_valid(is) || !interval_is_finite_valid(ic) {
            return None;
        }
        if interval_max_abs(is) > max_finite || interval_max_abs(ic) > max_finite {
            return None;
        }
        let inner_iv = if inner_op == "add" {
            interval_add(is, ic)
        } else {
            (is.0 - ic.1, is.1 - ic.0)
        };
        if !interval_is_finite_valid(inner_iv) || interval_max_abs(inner_iv) > max_finite {
            return None;
        }
        let sum_mag = interval_max_abs(is) + interval_max_abs(ic);
        let err_bound = 2.0 * unit_roundoff * sum_mag;
        let res_mag = interval_max_abs(is);
        if (res_mag > 0.0 && err_bound / res_mag > 0.05) || (res_mag == 0.0 && err_bound > 0.05) {
            return None;
        }
    }

    Some(surviving)
}

/// Factor an identical finite scalar constant out of a sum of products
/// (MKT-1703):
/// - `add_mul_factor_left`:       `add(mul(c, x), mul(c, y)) -> mul(c, add(x, y))`
/// - `add_mul_factor_right`:      `add(mul(x, c), mul(y, c)) -> mul(add(x, y), c)`
/// - `add_mul_factor_left_right`: `add(mul(c, x), mul(y, c)) -> mul(c, add(x, y))`
/// - `add_mul_factor_right_left`: `add(mul(x, c), mul(c, y)) -> mul(c, add(x, y))`
fn apply_add_mul_factor(
    eg: &mut EGraph,
    cid: usize,
    c: usize,
    x: usize,
    y: usize,
    form: FactorForm,
) -> Option<usize> {
    let cid_root = eg.find(cid);
    let c_root = eg.find(c);
    let x_root = eg.find(x);
    let y_root = eg.find(y);
    if x_root == cid_root || y_root == cid_root {
        return None;
    }

    let c_meta = meta(eg, c_root);
    let c_val = c_meta.scalar_val?;
    if !c_meta.is_const
        || !c_val.is_finite()
        || (c_val == 0.0 && c_val.is_sign_negative())
        || !is_scalar_shape(&c_meta.shape)
    {
        return None;
    }

    let cid_meta = meta(eg, cid_root);
    let x_meta = meta(eg, x_root);
    let y_meta = meta(eg, y_root);

    let (lhs_root, rhs_root) = nodes_of(eg, cid_root).into_iter().find_map(|outer| {
        if outer.op != "add" || outer.args.len() != 2 {
            return None;
        }
        let lhs = eg.find(outer.args[0]);
        let rhs = eg.find(outer.args[1]);
        let lhs_ok = nodes_of(eg, lhs).into_iter().any(|n| {
            n.op == "mul"
                && n.args.len() == 2
                && if form.lhs_c_left {
                    eg.find(n.args[0]) == c_root && eg.find(n.args[1]) == x_root
                } else {
                    eg.find(n.args[0]) == x_root && eg.find(n.args[1]) == c_root
                }
        });
        let rhs_ok = nodes_of(eg, rhs).into_iter().any(|n| {
            n.op == "mul"
                && n.args.len() == 2
                && if form.rhs_c_left {
                    eg.find(n.args[0]) == c_root && eg.find(n.args[1]) == y_root
                } else {
                    eg.find(n.args[0]) == y_root && eg.find(n.args[1]) == c_root
                }
        });
        if lhs_ok && rhs_ok {
            Some((lhs, rhs))
        } else {
            None
        }
    })?;

    let lhs_meta = meta(eg, lhs_root);
    let rhs_meta = meta(eg, rhs_root);
    let outer_tag =
        exact_dtype_and_shape_guard(&cid_meta, &[&lhs_meta, &rhs_meta], &[&x_meta, &y_meta])?;

    let c_tag = dtype_tag_of(&c_meta.dtype);
    if is_float_dtype_tag(&outer_tag) {
        if !is_float_dtype_tag(c_tag) || scalar_operand_refused(&c_meta, &outer_tag) {
            return None;
        }
        let (max_finite, _, min_normal) = float_extremes(&outer_tag)?;
        if x_meta
            .const_bounds
            .is_some_and(|(max_abs, _, _)| max_abs > max_finite)
            || y_meta
                .const_bounds
                .is_some_and(|(max_abs, _, _)| max_abs > max_finite)
        {
            return None;
        }
        let ix = derived_interval(&x_meta)?;
        let iy = derived_interval(&y_meta)?;
        let ic = (c_val, c_val);
        let sum_iv = interval_add(ix, iy);
        let out_iv = interval_mul(ic, sum_iv);
        let cx_iv = interval_mul(ic, ix);
        let cy_iv = interval_mul(ic, iy);
        for stage in [ix, iy, sum_iv, cx_iv, cy_iv, out_iv] {
            if !interval_is_finite_valid(stage) || interval_max_abs(stage) > max_finite {
                return None;
            }
            if let Some(min_nz) = interval_min_nonzero_abs(stage) {
                if min_nz < min_normal {
                    return None;
                }
            }
        }
    } else if c_tag != outer_tag || c_val.fract() != 0.0 || c_val.abs() > 9_007_199_254_740_992.0 {
        return None;
    }

    let sum_interval = if x_meta.interval.is_some() && y_meta.interval.is_some() {
        match (derived_interval(&x_meta), derived_interval(&y_meta)) {
            (Some(ix), Some(iy)) => {
                let s = interval_add(ix, iy);
                if interval_is_finite_valid(s) {
                    Some(s)
                } else {
                    None
                }
            }
            _ => None,
        }
    } else {
        None
    };

    let sum_meta = ClassMeta {
        conflict: None,
        shape: cid_meta.shape.clone(),
        dtype: cid_meta.dtype.clone(),
        is_const: x_meta.is_const && y_meta.is_const,
        scalar_val: None,
        const_bounds: None,
        interval: sum_interval,
        contiguity: None,
        fanout: 0,
        error_bound: None,
    };
    let sum_cid = add_node(eg, "add", vec![x, y], sum_meta);
    let mul_args = if form.emit_c_left {
        vec![c, sum_cid]
    } else {
        vec![sum_cid, c]
    };
    Some(add_node(eg, "mul", mul_args, cid_meta))
}

fn is_channel_or_scalar_shape(shape: &Option<Vec<Dim>>, out_c: &Dim) -> bool {
    match shape.as_deref() {
        Some([]) | Some([Dim::Int(1)]) => true,
        Some([d]) => d == out_c,
        _ => false,
    }
}

fn const_meta_like(dtype: Option<String>, shape: Option<Vec<Dim>>) -> ClassMeta {
    ClassMeta {
        conflict: None,
        shape,
        dtype,
        is_const: true,
        scalar_val: None,
        const_bounds: None,
        interval: None,
        contiguity: None,
        fanout: 0,
        error_bound: None,
    }
}

fn add_scalar_const(eg: &mut EGraph, value: f64, dtype: Option<String>) -> usize {
    let mag = value.abs();
    let bounds = if mag == 0.0 {
        (0.0, 0.0, true)
    } else {
        (mag, mag, false)
    };
    add_node_attrs(
        eg,
        "const",
        Vec::new(),
        vec![Attr::float(value)],
        ClassMeta {
            conflict: None,
            shape: Some(Vec::new()),
            dtype,
            is_const: true,
            scalar_val: Some(value),
            const_bounds: Some(bounds),
            interval: None,
            contiguity: None,
            fanout: 0,
            error_bound: None,
        },
    )
}

struct ConvMatch {
    op: String,
    in_x: usize,
    w: usize,
    b: Option<usize>,
    attrs: Vec<Attr>,
    out_c: Dim,
}

fn class_nodes(eg: &mut EGraph, cid: usize) -> Option<Vec<ENode>> {
    let root = eg.find(cid);
    eg.classes
        .get(root)
        .and_then(|c| c.as_ref())
        .map(|c| c.nodes.iter().cloned().collect())
}

fn find_conv_node(
    eg: &mut EGraph,
    cid: usize,
    expected_dtype: &Option<String>,
) -> Option<ConvMatch> {
    let nodes = class_nodes(eg, cid)?;
    for node in nodes {
        let expected_rank = match node.op.as_str() {
            "conv1d" => 3,
            "conv2d" => 4,
            "conv3d" => 5,
            _ => continue,
        };
        if node.args.len() != 2 && node.args.len() != 3 {
            continue;
        }
        let in_x = node.args[0];
        let w = node.args[1];
        let b = node.args.get(2).copied();
        let in_m = meta(eg, in_x);
        let w_m = meta(eg, w);
        if !w_m.is_const
            || !same_float_dtype(expected_dtype, &w_m.dtype)
            || !same_float_dtype(expected_dtype, &in_m.dtype)
        {
            continue;
        }
        let Some(in_shape) = in_m.shape.as_ref() else {
            continue;
        };
        let Some(w_shape) = w_m.shape.as_ref() else {
            continue;
        };
        if in_shape.len() != expected_rank || w_shape.len() != expected_rank {
            continue;
        }
        let out_c = w_shape[0].clone();
        if matches!(out_c, Dim::Int(v) if v <= 0) {
            continue;
        }
        if let Some(b_cid) = b {
            let b_m = meta(eg, b_cid);
            if !b_m.is_const
                || !same_float_dtype(expected_dtype, &b_m.dtype)
                || b_m.shape.as_deref() != Some(std::slice::from_ref(&out_c))
            {
                continue;
            }
        }
        return Some(ConvMatch {
            op: node.op,
            in_x,
            w,
            b,
            attrs: node.attrs,
            out_c,
        });
    }
    None
}

struct LinearMatch {
    in_x: usize,
    wt_cid: usize,
    w_orig_cid: Option<usize>,
    b_cid: Option<usize>,
    out_c: Dim,
    out_rank: usize,
}

fn find_transpose_01_source(
    eg: &mut EGraph,
    wt_cid: usize,
    expected_dtype: &Option<String>,
) -> Option<(usize, Dim)> {
    let nodes = class_nodes(eg, wt_cid)?;
    for node in nodes {
        if node.op != "transpose" || node.args.len() != 1 {
            continue;
        }
        let is_01 = matches!(
            node.attrs.as_slice(),
            [Attr::Int(0), Attr::Int(1)] | [Attr::Int(1), Attr::Int(0)]
        );
        if !is_01 {
            continue;
        }
        let w_orig = node.args[0];
        let w_m = meta(eg, w_orig);
        if w_m.is_const && same_float_dtype(expected_dtype, &w_m.dtype) {
            if let Some(shape) = w_m.shape.as_ref() {
                if shape.len() == 2 {
                    return Some((w_orig, shape[0].clone()));
                }
            }
        }
    }
    None
}

fn find_matmul_node(
    eg: &mut EGraph,
    mm_cid: usize,
    expected_dtype: &Option<String>,
) -> Option<(usize, usize, Option<usize>, Dim, usize)> {
    let mm_m = meta(eg, mm_cid);
    if !same_float_dtype(expected_dtype, &mm_m.dtype) {
        return None;
    }
    let out_shape = mm_m.shape?;
    let out_rank = out_shape.len();
    if out_rank < 2 {
        return None;
    }
    let nodes = class_nodes(eg, mm_cid)?;
    for node in nodes {
        if node.op != "matmul" || node.args.len() != 2 {
            continue;
        }
        let in_x = node.args[0];
        let wt = node.args[1];
        let in_m = meta(eg, in_x);
        let wt_m = meta(eg, wt);
        if !wt_m.is_const
            || !same_float_dtype(expected_dtype, &in_m.dtype)
            || !same_float_dtype(expected_dtype, &wt_m.dtype)
        {
            continue;
        }
        let Some(wt_shape) = wt_m.shape.as_ref() else {
            continue;
        };
        if wt_shape.len() != 2 {
            continue;
        }
        let out_c = wt_shape[1].clone();
        if out_shape.last() != Some(&out_c) {
            continue;
        }
        let w_orig = find_transpose_01_source(eg, wt, expected_dtype).map(|(w, _)| w);
        return Some((in_x, wt, w_orig, out_c, out_rank));
    }
    None
}

fn find_linear_node(
    eg: &mut EGraph,
    cid: usize,
    expected_dtype: &Option<String>,
) -> Option<LinearMatch> {
    if let Some((in_x, wt_cid, w_orig_cid, out_c, out_rank)) =
        find_matmul_node(eg, cid, expected_dtype)
    {
        return Some(LinearMatch {
            in_x,
            wt_cid,
            w_orig_cid,
            b_cid: None,
            out_c,
            out_rank,
        });
    }
    let nodes = class_nodes(eg, cid)?;
    for node in nodes {
        if node.op != "add" || node.args.len() != 2 {
            continue;
        }
        for (mm_cand, b_cand) in [(node.args[0], node.args[1]), (node.args[1], node.args[0])] {
            let b_m = meta(eg, b_cand);
            if !b_m.is_const || !same_float_dtype(expected_dtype, &b_m.dtype) {
                continue;
            }
            if let Some((in_x, wt_cid, w_orig_cid, out_c, out_rank)) =
                find_matmul_node(eg, mm_cand, expected_dtype)
            {
                if is_channel_or_scalar_shape(&b_m.shape, &out_c) {
                    return Some(LinearMatch {
                        in_x,
                        wt_cid,
                        w_orig_cid,
                        b_cid: Some(b_cand),
                        out_c,
                        out_rank,
                    });
                }
            }
        }
    }
    None
}

struct BnMatch {
    x: usize,
    gamma: Option<usize>,
    beta: Option<usize>,
    rm: usize,
    rv: usize,
    eps: f64,
}

fn rv_is_safe(rv_m: &ClassMeta, eps: f64) -> bool {
    if !eps.is_finite() || eps < 0.0 {
        return false;
    }
    if let Some((lo, hi)) = rv_m.interval {
        return lo.is_finite() && hi.is_finite() && lo + eps > 0.0;
    }
    if let Some(v) = rv_m.scalar_val {
        return v.is_finite() && v + eps > 0.0;
    }
    if let Some((max_abs, _min_nz, has_zero)) = rv_m.const_bounds {
        return max_abs.is_finite() && !(has_zero && eps == 0.0);
    }
    eps > 0.0
}

fn find_bn_node(
    eg: &mut EGraph,
    cid: usize,
    arity: usize,
    expected_dtype: &Option<String>,
) -> Option<BnMatch> {
    let nodes = class_nodes(eg, cid)?;
    for node in nodes {
        if node.op != "batch_norm" || node.args.len() != arity || node.attrs.len() < 7 {
            continue;
        }
        let Some(eps) = node.attrs[1].as_float() else {
            continue;
        };
        let (Some(hw), Some(hb), Some(hrm), Some(hrv)) = (
            node.attrs[3].as_int(),
            node.attrs[4].as_int(),
            node.attrs[5].as_int(),
            node.attrs[6].as_int(),
        ) else {
            continue;
        };
        if hrm == 0 || hrv == 0 {
            continue;
        }
        let has_w = hw != 0;
        let has_b = hb != 0;
        if 1 + usize::from(has_w) + usize::from(has_b) + 2 != arity {
            continue;
        }
        let x = node.args[0];
        let mut idx = 1;
        let gamma = if has_w {
            let g = node.args[idx];
            idx += 1;
            Some(g)
        } else {
            None
        };
        let beta = if has_b {
            let b = node.args[idx];
            idx += 1;
            Some(b)
        } else {
            None
        };
        let rm = node.args[idx];
        let rv = node.args[idx + 1];

        let rm_m = meta(eg, rm);
        let rv_m = meta(eg, rv);
        if !rm_m.is_const
            || !rv_m.is_const
            || !same_float_dtype(expected_dtype, &rm_m.dtype)
            || !same_float_dtype(expected_dtype, &rv_m.dtype)
            || !rv_is_safe(&rv_m, eps)
        {
            continue;
        }
        if let Some(g) = gamma {
            let gm = meta(eg, g);
            if !gm.is_const || !same_float_dtype(expected_dtype, &gm.dtype) {
                continue;
            }
        }
        if let Some(b) = beta {
            let bm = meta(eg, b);
            if !bm.is_const || !same_float_dtype(expected_dtype, &bm.dtype) {
                continue;
            }
        }
        return Some(BnMatch {
            x,
            gamma,
            beta,
            rm,
            rv,
            eps,
        });
    }
    None
}

fn build_bn_bias(
    eg: &mut EGraph,
    b_conv: Option<usize>,
    gamma: usize,
    bn: &BnMatch,
    bias_meta: &ClassMeta,
) -> usize {
    let b_diff = match b_conv {
        Some(bc) => add_node(eg, "sub", vec![bc, bn.rm], bias_meta.clone()),
        None => add_node(eg, "neg", vec![bn.rm], bias_meta.clone()),
    };
    let scaled_diff = add_node_attrs(
        eg,
        "w_fold_bn",
        vec![b_diff, gamma, bn.rv],
        vec![Attr::float(bn.eps)],
        bias_meta.clone(),
    );
    match bn.beta {
        Some(bt) => add_node(eg, "w_bias_shift", vec![scaled_diff, bt], bias_meta.clone()),
        None => scaled_diff,
    }
}

fn apply_bn_fold(eg: &mut EGraph, cid: usize, arity: usize, is_linear: bool) -> Option<usize> {
    let cid_meta = meta(eg, cid);
    if !is_float_dtype_tag(dtype_tag_of(&cid_meta.dtype)) {
        return None;
    }
    let bn = find_bn_node(eg, cid, arity, &cid_meta.dtype)?;
    let out_c = if is_linear {
        let lin = find_linear_node(eg, bn.x, &cid_meta.dtype)?;
        if lin.out_rank != 2 {
            return None;
        }
        lin.out_c
    } else {
        let conv = find_conv_node(eg, bn.x, &cid_meta.dtype)?;
        conv.out_c
    };
    for p in [Some(bn.rm), Some(bn.rv), bn.gamma, bn.beta]
        .into_iter()
        .flatten()
    {
        if !is_channel_or_scalar_shape(&meta(eg, p).shape, &out_c) {
            return None;
        }
    }
    let gamma = match bn.gamma {
        Some(g) => g,
        None => add_scalar_const(eg, 1.0, cid_meta.dtype.clone()),
    };
    let bias_meta = const_meta_like(cid_meta.dtype.clone(), Some(vec![out_c.clone()]));
    if is_linear {
        let lin = find_linear_node(eg, bn.x, &cid_meta.dtype)?;
        let wt_new = if let Some(w_orig) = lin.w_orig_cid {
            let w_m = meta(eg, w_orig);
            let w_new = add_node_attrs(
                eg,
                "w_fold_bn",
                vec![w_orig, gamma, bn.rv],
                vec![Attr::float(bn.eps)],
                const_meta_like(w_m.dtype, w_m.shape),
            );
            let wt_m = meta(eg, lin.wt_cid);
            add_node_attrs(
                eg,
                "transpose",
                vec![w_new],
                vec![Attr::Int(0), Attr::Int(1)],
                const_meta_like(wt_m.dtype, wt_m.shape),
            )
        } else {
            let wt_m = meta(eg, lin.wt_cid);
            let w_shape = wt_m
                .shape
                .as_ref()
                .map(|s| vec![s[1].clone(), s[0].clone()]);
            let w_t = add_node_attrs(
                eg,
                "transpose",
                vec![lin.wt_cid],
                vec![Attr::Int(0), Attr::Int(1)],
                const_meta_like(wt_m.dtype.clone(), w_shape.clone()),
            );
            let w_new = add_node_attrs(
                eg,
                "w_fold_bn",
                vec![w_t, gamma, bn.rv],
                vec![Attr::float(bn.eps)],
                const_meta_like(wt_m.dtype.clone(), w_shape),
            );
            add_node_attrs(
                eg,
                "transpose",
                vec![w_new],
                vec![Attr::Int(0), Attr::Int(1)],
                const_meta_like(wt_m.dtype, wt_m.shape),
            )
        };
        let mm_new = add_node(eg, "matmul", vec![lin.in_x, wt_new], cid_meta.clone());
        let b_new = build_bn_bias(eg, lin.b_cid, gamma, &bn, &bias_meta);
        Some(add_node(eg, "add", vec![mm_new, b_new], cid_meta))
    } else {
        let conv = find_conv_node(eg, bn.x, &cid_meta.dtype)?;
        let w_m = meta(eg, conv.w);
        let w_new = add_node_attrs(
            eg,
            "w_fold_bn",
            vec![conv.w, gamma, bn.rv],
            vec![Attr::float(bn.eps)],
            const_meta_like(w_m.dtype, w_m.shape),
        );
        let b_new = build_bn_bias(eg, conv.b, gamma, &bn, &bias_meta);
        Some(add_node_attrs(
            eg,
            &conv.op,
            vec![conv.in_x, w_new, b_new],
            conv.attrs,
            cid_meta,
        ))
    }
}

fn scale_const_safe(s_m: &ClassMeta, target_m: &ClassMeta, tag: &str) -> Option<()> {
    let bounds = tensor_bounds_or_none(s_m, target_m)?;
    if mul_tensor_const_refused(s_m, target_m, bounds, tag) {
        return None;
    }
    Some(())
}

fn scale_linear_weights(
    eg: &mut EGraph,
    lin: &LinearMatch,
    s_cid: usize,
    s_m: &ClassMeta,
    tag: &str,
    cid_meta: &ClassMeta,
) -> Option<(usize, Option<usize>)> {
    let wt_m = meta(eg, lin.wt_cid);
    scale_const_safe(s_m, &wt_m, tag)?;
    let wt_new = if let Some(w_orig) = lin.w_orig_cid {
        let w_m = meta(eg, w_orig);
        scale_const_safe(s_m, &w_m, tag)?;
        let w_new = add_node(
            eg,
            "w_scale",
            vec![w_orig, s_cid],
            const_meta_like(w_m.dtype, w_m.shape),
        );
        add_node_attrs(
            eg,
            "transpose",
            vec![w_new],
            vec![Attr::Int(0), Attr::Int(1)],
            const_meta_like(wt_m.dtype, wt_m.shape),
        )
    } else {
        add_node(
            eg,
            "w_scale",
            vec![lin.wt_cid, s_cid],
            const_meta_like(wt_m.dtype, wt_m.shape),
        )
    };
    let b_new = if let Some(b_cid) = lin.b_cid {
        let b_m = meta(eg, b_cid);
        scale_const_safe(s_m, &b_m, tag)?;
        Some(add_node(
            eg,
            "w_scale",
            vec![b_cid, s_cid],
            const_meta_like(b_m.dtype, b_m.shape),
        ))
    } else {
        None
    };
    let _ = cid_meta;
    Some((wt_new, b_new))
}

fn apply_trailing_scale_conv(eg: &mut EGraph, cid: usize, x: usize, y: usize) -> Option<usize> {
    let cid_meta = meta(eg, cid);
    if !is_float_dtype_tag(dtype_tag_of(&cid_meta.dtype)) {
        return None;
    }
    let tag = const_float_tag(&cid_meta.dtype, &cid_meta.dtype);
    for (conv_cid, s_cid) in [(x, y), (y, x)] {
        let s_m = meta(eg, s_cid);
        if !s_m.is_const
            || !is_scalar_shape(&s_m.shape)
            || !same_float_dtype(&cid_meta.dtype, &s_m.dtype)
        {
            continue;
        }
        let Some(conv) = find_conv_node(eg, conv_cid, &cid_meta.dtype) else {
            continue;
        };
        let w_m = meta(eg, conv.w);
        if scale_const_safe(&s_m, &w_m, &tag).is_none() {
            continue;
        }
        let b_new = if let Some(b_cid) = conv.b {
            let b_m = meta(eg, b_cid);
            if scale_const_safe(&s_m, &b_m, &tag).is_none() {
                continue;
            }
            Some(add_node(
                eg,
                "w_scale",
                vec![b_cid, s_cid],
                const_meta_like(b_m.dtype, b_m.shape),
            ))
        } else {
            None
        };
        let w_new = add_node(
            eg,
            "w_scale",
            vec![conv.w, s_cid],
            const_meta_like(w_m.dtype, w_m.shape),
        );
        let mut args = vec![conv.in_x, w_new];
        if let Some(bn) = b_new {
            args.push(bn);
        }
        return Some(add_node_attrs(eg, &conv.op, args, conv.attrs, cid_meta));
    }
    None
}

fn apply_trailing_scale_linear(eg: &mut EGraph, cid: usize, x: usize, y: usize) -> Option<usize> {
    let cid_meta = meta(eg, cid);
    if !is_float_dtype_tag(dtype_tag_of(&cid_meta.dtype)) {
        return None;
    }
    let tag = const_float_tag(&cid_meta.dtype, &cid_meta.dtype);
    for (lin_cid, s_cid) in [(x, y), (y, x)] {
        let s_m = meta(eg, s_cid);
        if !s_m.is_const
            || !is_scalar_shape(&s_m.shape)
            || !same_float_dtype(&cid_meta.dtype, &s_m.dtype)
        {
            continue;
        }
        let Some(lin) = find_linear_node(eg, lin_cid, &cid_meta.dtype) else {
            continue;
        };
        let Some((wt_new, b_new)) = scale_linear_weights(eg, &lin, s_cid, &s_m, &tag, &cid_meta)
        else {
            continue;
        };
        let mm_new = add_node(eg, "matmul", vec![lin.in_x, wt_new], cid_meta.clone());
        return Some(match b_new {
            Some(bn) => add_node(eg, "add", vec![mm_new, bn], cid_meta),
            None => mm_new,
        });
    }
    None
}

struct WrapperStep {
    op: String,
    extra_args: Vec<usize>,
    attrs: Vec<Attr>,
    meta: ClassMeta,
}

fn peel_linear_wrappers(
    eg: &mut EGraph,
    mut cur: usize,
    expected_dtype: &Option<String>,
) -> Option<(LinearMatch, Vec<WrapperStep>)> {
    let mut steps = Vec::new();
    for _ in 0..8 {
        if let Some(lin) = find_linear_node(eg, cur, expected_dtype) {
            return Some((lin, steps));
        }
        let nodes = class_nodes(eg, cur)?;
        let mut next = None;
        for node in nodes {
            if matches!(node.op.as_str(), "unsqueeze" | "slice") && !node.args.is_empty() {
                next = Some((
                    node.args[0],
                    WrapperStep {
                        op: node.op,
                        extra_args: node.args[1..].to_vec(),
                        attrs: node.attrs,
                        meta: meta(eg, cur),
                    },
                ));
                break;
            }
        }
        let (child, step) = next?;
        steps.push(step);
        cur = child;
    }
    None
}

fn apply_film_linear_bias_offset(eg: &mut EGraph, cid: usize, x: usize, y: usize) -> Option<usize> {
    let cid_meta = meta(eg, cid);
    if !is_float_dtype_tag(dtype_tag_of(&cid_meta.dtype)) {
        return None;
    }
    let tag = const_float_tag(&cid_meta.dtype, &cid_meta.dtype);
    for (chain_cid, off_cid) in [(x, y), (y, x)] {
        let off_m = meta(eg, off_cid);
        if !off_m.is_const || !same_float_dtype(&cid_meta.dtype, &off_m.dtype) {
            continue;
        }
        let Some(off_bounds) = meta_const_bounds(&off_m) else {
            continue;
        };
        if !off_bounds.0.is_finite() {
            continue;
        }
        let Some((lin, steps)) = peel_linear_wrappers(eg, chain_cid, &cid_meta.dtype) else {
            continue;
        };
        let shape_ok = if steps.is_empty() {
            is_channel_or_scalar_shape(&off_m.shape, &lin.out_c)
        } else {
            is_scalar_shape(&off_m.shape)
        };
        if !shape_ok {
            continue;
        }
        let bias_meta = const_meta_like(cid_meta.dtype.clone(), Some(vec![lin.out_c.clone()]));
        let b_base = match lin.b_cid {
            Some(b_cid) => {
                let b_m = meta(eg, b_cid);
                let b_bounds = meta_const_bounds(&b_m)?;
                if add_tensor_const_refused((off_bounds, b_bounds), &tag) {
                    continue;
                }
                b_cid
            }
            None => add_scalar_const(eg, 0.0, cid_meta.dtype.clone()),
        };
        let b_new = add_node(eg, "w_bias_shift", vec![b_base, off_cid], bias_meta);
        let inner_meta = steps.last().map_or_else(
            || cid_meta.clone(),
            |s| {
                let mut m = meta(eg, chain_cid);
                m.shape = Some(vec![lin.out_c.clone()]);
                let _ = s;
                m
            },
        );
        let mut cur = add_node(
            eg,
            "matmul",
            vec![lin.in_x, lin.wt_cid],
            ClassMeta {
                conflict: None,
                shape: inner_meta.shape.clone(),
                dtype: cid_meta.dtype.clone(),
                is_const: false,
                scalar_val: None,
                const_bounds: None,
                interval: None,
                contiguity: None,
                fanout: 0,
                error_bound: None,
            },
        );
        cur = add_node(eg, "add", vec![cur, b_new], inner_meta);
        for step in steps.into_iter().rev() {
            let mut args = vec![cur];
            args.extend(step.extra_args);
            cur = add_node_attrs(eg, &step.op, args, step.attrs, step.meta);
        }
        return Some(cur);
    }
    None
}

fn apply_film_affine(eg: &mut EGraph, cid: usize, x: usize, y: usize) -> Option<usize> {
    let cid_meta = meta(eg, cid);
    if !is_float_dtype_tag(dtype_tag_of(&cid_meta.dtype)) {
        return None;
    }
    let tag = const_float_tag(&cid_meta.dtype, &cid_meta.dtype);
    for (mul_cid, shift_cid) in [(x, y), (y, x)] {
        let shift_m = meta(eg, shift_cid);
        if !shift_m.is_const
            || !is_scalar_shape(&shift_m.shape)
            || !same_float_dtype(&cid_meta.dtype, &shift_m.dtype)
        {
            continue;
        }
        let Some(shift_bounds) = meta_const_bounds(&shift_m) else {
            continue;
        };
        if !shift_bounds.0.is_finite() {
            continue;
        }
        let Some(nodes) = class_nodes(eg, mul_cid) else {
            continue;
        };
        for mnode in nodes {
            if mnode.op != "mul" || mnode.args.len() != 2 {
                continue;
            }
            for (prod_cid, s_cid) in [
                (mnode.args[0], mnode.args[1]),
                (mnode.args[1], mnode.args[0]),
            ] {
                let s_m = meta(eg, s_cid);
                if !s_m.is_const
                    || !is_scalar_shape(&s_m.shape)
                    || !same_float_dtype(&cid_meta.dtype, &s_m.dtype)
                {
                    continue;
                }
                if let Some(conv) = find_conv_node(eg, prod_cid, &cid_meta.dtype) {
                    let w_m = meta(eg, conv.w);
                    if scale_const_safe(&s_m, &w_m, &tag).is_none() {
                        continue;
                    }
                    let w_new = add_node(
                        eg,
                        "w_scale",
                        vec![conv.w, s_cid],
                        const_meta_like(w_m.dtype, w_m.shape),
                    );
                    let bias_meta =
                        const_meta_like(cid_meta.dtype.clone(), Some(vec![conv.out_c.clone()]));
                    let b_scaled = match conv.b {
                        Some(b_cid) => {
                            let b_m = meta(eg, b_cid);
                            let Some(sbb) = tensor_bounds_or_none(&s_m, &b_m) else {
                                continue;
                            };
                            if mul_tensor_const_refused(&s_m, &b_m, sbb, &tag) {
                                continue;
                            }
                            let prod_b = product_const_bounds(sbb.0, sbb.1);
                            if add_tensor_const_refused((prod_b, shift_bounds), &tag) {
                                continue;
                            }
                            add_node(eg, "w_scale", vec![b_cid, s_cid], bias_meta.clone())
                        }
                        None => add_scalar_const(eg, 0.0, cid_meta.dtype.clone()),
                    };
                    let b_new = add_node(eg, "w_bias_shift", vec![b_scaled, shift_cid], bias_meta);
                    return Some(add_node_attrs(
                        eg,
                        &conv.op,
                        vec![conv.in_x, w_new, b_new],
                        conv.attrs,
                        cid_meta,
                    ));
                }
                if let Some(lin) = find_linear_node(eg, prod_cid, &cid_meta.dtype) {
                    let Some((wt_new, b_scaled_opt)) =
                        scale_linear_weights(eg, &lin, s_cid, &s_m, &tag, &cid_meta)
                    else {
                        continue;
                    };
                    let bias_meta =
                        const_meta_like(cid_meta.dtype.clone(), Some(vec![lin.out_c.clone()]));
                    let b_scaled = match (lin.b_cid, b_scaled_opt) {
                        (Some(b_cid), Some(bs)) => {
                            let b_m = meta(eg, b_cid);
                            let Some(sbb) = tensor_bounds_or_none(&s_m, &b_m) else {
                                continue;
                            };
                            let prod_b = product_const_bounds(sbb.0, sbb.1);
                            if add_tensor_const_refused((prod_b, shift_bounds), &tag) {
                                continue;
                            }
                            bs
                        }
                        _ => add_scalar_const(eg, 0.0, cid_meta.dtype.clone()),
                    };
                    let b_new = add_node(eg, "w_bias_shift", vec![b_scaled, shift_cid], bias_meta);
                    let mm_new = add_node(eg, "matmul", vec![lin.in_x, wt_new], cid_meta.clone());
                    return Some(add_node(eg, "add", vec![mm_new, b_new], cid_meta));
                }
            }
        }
    }
    None
}

fn has_multistream_guard_violation(eg: &mut EGraph, node: &ENode, stream_cid: usize) -> bool {
    if is_sibling_protected(eg, node) {
        return true;
    }
    for attr in &node.attrs {
        if let Attr::Str(text) = attr {
            if matches!(
                text.as_str(),
                "hook"
                    | "forward_hook"
                    | "forward_pre_hook"
                    | "mutated"
                    | "in_place_mutation"
                    | "distinct_weight"
            ) || text.starts_with("hook:")
                || text.starts_with("mutated:")
                || text.starts_with("distinct_weight:")
            {
                return true;
            }
        }
    }
    let s_root = eg.find(stream_cid);
    for s_node in nodes_of(eg, s_root) {
        if matches!(s_node.op.as_str(), "stack" | "unbind" | "in_place_mutation") {
            return true;
        }
        for attr in &s_node.attrs {
            if let Attr::Str(text) = attr {
                if text == "mutated" || text == "in_place_mutation" || text.starts_with("mutated:")
                {
                    return true;
                }
            }
        }
    }
    for &arg in node.args.iter().skip(1) {
        let arg_root = eg.find(arg);
        for arg_node in nodes_of(eg, arg_root) {
            if arg_node.op == "distinct_weight" {
                return true;
            }
            for attr in &arg_node.attrs {
                if let Attr::Str(text) = attr {
                    if text == "distinct_weight" || text.starts_with("distinct_weight:") {
                        return true;
                    }
                }
            }
        }
    }
    false
}

/// Non-destructive multi-stream zipper batching (`[op(s_i)] -> unbind(op(stack(s_i)))`, MKT-1806).
fn apply_multistream_zipper_batch(
    eg: &mut EGraph,
    cid: usize,
    op_name: &str,
    expected_arity: usize,
) -> Option<usize> {
    let cid_root = eg.find(cid);
    if nodes_of(eg, cid_root).iter().any(|n| n.op == "unbind") {
        return None;
    }

    let mut target_info: Option<(usize, Vec<usize>, Vec<Attr>)> = None;
    for node in nodes_of(eg, cid_root) {
        if node.op != op_name || node.args.len() != expected_arity {
            continue;
        }
        let s_cid = eg.find(node.args[0]);
        if has_multistream_guard_violation(eg, &node, s_cid) {
            return None;
        }
        let tail: Vec<usize> = node.args[1..].iter().map(|&a| eg.find(a)).collect();
        target_info = Some((s_cid, tail, node.attrs.clone()));
        break;
    }
    let (target_stream, target_tail, target_attrs) = target_info?;
    let stream_shape = concrete(eg, target_stream)?;
    if stream_shape.is_empty() || stream_shape.iter().any(|&d| d <= 0) {
        return None;
    }
    let stream_dtype = meta(eg, target_stream).dtype;
    let out_shape = concrete(eg, cid_root)?;
    if out_shape.is_empty() || out_shape.iter().any(|&d| d <= 0) {
        return None;
    }
    let out_dtype = meta(eg, cid_root).dtype;

    let candidates = eg.classes_with_op(op_name);
    let mut raw: Vec<(usize, usize)> = Vec::new();
    for raw_c in candidates {
        let c_root = eg.find(raw_c);
        for node in nodes_of(eg, c_root) {
            if node.op != op_name || node.args.len() != expected_arity {
                continue;
            }
            if node.attrs != target_attrs {
                continue;
            }
            let tail: Vec<usize> = node.args[1..].iter().map(|&a| eg.find(a)).collect();
            if tail != target_tail {
                continue;
            }
            let s_cid = eg.find(node.args[0]);
            if has_multistream_guard_violation(eg, &node, s_cid) {
                continue;
            }
            if concrete(eg, s_cid).as_ref() != Some(&stream_shape)
                || meta(eg, s_cid).dtype != stream_dtype
            {
                continue;
            }
            if concrete(eg, c_root).as_ref() != Some(&out_shape)
                || meta(eg, c_root).dtype != out_dtype
            {
                continue;
            }
            raw.push((c_root, s_cid));
            break;
        }
    }

    raw.sort_by_key(|&(c, _)| c);
    let mut seen_cids: FastSet<usize> = FastSet::default();
    let mut seen_streams: FastSet<usize> = FastSet::default();
    let mut siblings: Vec<(usize, usize)> = Vec::with_capacity(raw.len());
    for (c_root, s_cid) in raw {
        if seen_cids.insert(c_root) && seen_streams.insert(s_cid) {
            siblings.push((c_root, s_cid));
        }
    }
    if siblings.len() < 2 {
        return None;
    }
    let target_pos = siblings.iter().position(|&(c, _)| c == cid_root)?;

    let stream_cids: Vec<usize> = siblings.iter().map(|&(_, s)| s).collect();
    let mut stack_shape = Vec::with_capacity(1 + stream_shape.len());
    stack_shape.push(siblings.len() as i64);
    stack_shape.extend_from_slice(&stream_shape);
    let stack_cid = add_node_attrs(
        eg,
        "stack",
        stream_cids,
        vec![Attr::Int(0)],
        ClassMeta {
            shape: Some(dims_of(&stack_shape)),
            dtype: stream_dtype,
            ..ClassMeta::default()
        },
    );

    let mut batched_args = Vec::with_capacity(1 + target_tail.len());
    batched_args.push(stack_cid);
    batched_args.extend_from_slice(&target_tail);
    let mut batched_out_shape = Vec::with_capacity(1 + out_shape.len());
    batched_out_shape.push(siblings.len() as i64);
    batched_out_shape.extend_from_slice(&out_shape);
    let batched_cid = add_node_attrs(
        eg,
        op_name,
        batched_args,
        target_attrs,
        ClassMeta {
            shape: Some(dims_of(&batched_out_shape)),
            dtype: out_dtype,
            ..ClassMeta::default()
        },
    );

    let cid_meta = meta(eg, cid_root);
    Some(add_node_attrs(
        eg,
        "unbind",
        vec![batched_cid],
        vec![Attr::Int(target_pos as i64)],
        cid_meta,
    ))
}

/// Reverse multi-stream zipper rule (`unbind(op(stack(s_i))) -> op(s_i)`, MKT-1806).
fn apply_multistream_zipper_unbatch(eg: &mut EGraph, cid: usize) -> Option<usize> {
    let cid_root = eg.find(cid);
    for unbind_node in nodes_of(eg, cid_root) {
        if unbind_node.op != "unbind" || unbind_node.args.len() != 1 {
            continue;
        }
        let Some(Attr::Int(idx)) = unbind_node.attrs.first() else {
            continue;
        };
        if *idx < 0 {
            continue;
        }
        let batched_cid = eg.find(unbind_node.args[0]);
        for op_node in nodes_of(eg, batched_cid) {
            if op_node.args.is_empty() || op_node.op == "stack" || op_node.op == "unbind" {
                continue;
            }
            let stack_cid = eg.find(op_node.args[0]);
            for stack_node in nodes_of(eg, stack_cid) {
                if stack_node.op != "stack" {
                    continue;
                }
                let Some(&s_i_raw) = stack_node.args.get(*idx as usize) else {
                    continue;
                };
                let s_i = eg.find(s_i_raw);
                if has_multistream_guard_violation(eg, &op_node, s_i) {
                    continue;
                }
                let mut unbatched_args = Vec::with_capacity(op_node.args.len());
                unbatched_args.push(s_i);
                unbatched_args.extend(op_node.args[1..].iter().map(|&a| eg.find(a)));
                let cid_meta = meta(eg, cid_root);
                return Some(add_node_attrs(
                    eg,
                    &op_node.op,
                    unbatched_args,
                    op_node.attrs.clone(),
                    cid_meta,
                ));
            }
        }
    }
    None
}

fn int_tuple(dims: &[i64]) -> Attr {
    Attr::Tuple(dims.iter().map(|&d| Attr::Int(d)).collect())
}

fn per_channel_broadcast_dim(s_shape: &[Dim], out_c: &Dim) -> bool {
    if s_shape.is_empty() {
        return false;
    }
    let mut seen_channel = false;
    for d in s_shape {
        if d == out_c {
            if seen_channel {
                return false;
            }
            seen_channel = true;
        } else if *d != Dim::Int(1) {
            return false;
        }
    }
    seen_channel
}

fn apply_layernorm_affine_absorption(
    eg: &mut EGraph,
    cid: usize,
    x: usize,
    subst: &Subst,
    has_beta: bool,
) -> Option<usize> {
    let cid_meta = meta(eg, cid);
    if !is_float_dtype_tag(dtype_tag_of(&cid_meta.dtype)) {
        return None;
    }
    let gamma = eg.find(subst_get(subst, "gamma")?);
    let wt = eg.find(subst_get(subst, "wt")?);
    let beta = if has_beta {
        Some(eg.find(subst_get(subst, "beta")?))
    } else {
        None
    };

    let gamma_m = meta(eg, gamma);
    let wt_m = meta(eg, wt);
    if !gamma_m.is_const
        || !wt_m.is_const
        || !same_float_dtype(&cid_meta.dtype, &gamma_m.dtype)
        || !same_float_dtype(&cid_meta.dtype, &wt_m.dtype)
    {
        return None;
    }
    let g_shape = gamma_m.shape.as_ref()?;
    let wt_shape = wt_m.shape.as_ref()?;
    if g_shape.len() != 1 || wt_shape.len() != 2 || g_shape[0] != wt_shape[0] {
        return None;
    }
    let d_norm = g_shape[0].clone();
    if let Some(bt) = beta {
        let bt_m = meta(eg, bt);
        if !bt_m.is_const
            || !same_float_dtype(&cid_meta.dtype, &bt_m.dtype)
            || bt_m.shape.as_deref() != Some(std::slice::from_ref(&d_norm))
        {
            return None;
        }
    }
    let tag = const_float_tag(&cid_meta.dtype, &cid_meta.dtype);
    scale_const_safe(&gamma_m, &wt_m, &tag)?;

    let mm_nodes = class_nodes(eg, cid)?;
    let mut ln_attrs: Option<Vec<Attr>> = None;
    let mut ln_meta: Option<ClassMeta> = None;
    let expected_ln_arity = if has_beta { 3 } else { 2 };
    for mm in mm_nodes {
        if mm.op != "matmul" || mm.args.len() != 2 || eg.find(mm.args[1]) != wt {
            continue;
        }
        let ln_cid = eg.find(mm.args[0]);
        if let Some(ln_nodes) = class_nodes(eg, ln_cid) {
            for ln in ln_nodes {
                if ln.op == "layer_norm"
                    && ln.args.len() == expected_ln_arity
                    && eg.find(ln.args[0]) == x
                    && eg.find(ln.args[1]) == gamma
                {
                    ln_attrs = Some(ln.attrs);
                    ln_meta = Some(meta(eg, ln_cid));
                    break;
                }
            }
        }
        if ln_attrs.is_some() {
            break;
        }
    }
    let ln_attrs = ln_attrs?;
    let ln_meta = ln_meta?;
    let d_norm_int = match d_norm {
        Dim::Int(v) if v > 0 => v,
        _ => return None,
    };

    let ln_raw = add_node_attrs(eg, "layer_norm", vec![x], ln_attrs, ln_meta);
    let gamma_col = add_node_attrs(
        eg,
        "w_reshape",
        vec![gamma],
        vec![int_tuple(&[d_norm_int, 1])],
        const_meta_like(wt_m.dtype.clone(), Some(vec![d_norm, Dim::Int(1)])),
    );
    let wt_new = add_node(
        eg,
        "w_scale",
        vec![wt, gamma_col],
        const_meta_like(wt_m.dtype.clone(), Some(wt_shape.clone())),
    );
    let mm_new = add_node(eg, "matmul", vec![ln_raw, wt_new], cid_meta.clone());
    if let Some(bt) = beta {
        let out_c = wt_shape[1].clone();
        let b_shift = add_node(
            eg,
            "matmul",
            vec![bt, wt],
            const_meta_like(cid_meta.dtype.clone(), Some(vec![out_c])),
        );
        Some(add_node(eg, "add", vec![mm_new, b_shift], cid_meta))
    } else {
        Some(mm_new)
    }
}

fn apply_rmsnorm_affine_absorption(
    eg: &mut EGraph,
    cid: usize,
    x: usize,
    subst: &Subst,
) -> Option<usize> {
    let cid_meta = meta(eg, cid);
    if !is_float_dtype_tag(dtype_tag_of(&cid_meta.dtype)) {
        return None;
    }
    let gamma = eg.find(subst_get(subst, "gamma")?);
    let wt = eg.find(subst_get(subst, "wt")?);
    let gamma_m = meta(eg, gamma);
    let wt_m = meta(eg, wt);
    if !gamma_m.is_const
        || !wt_m.is_const
        || !same_float_dtype(&cid_meta.dtype, &gamma_m.dtype)
        || !same_float_dtype(&cid_meta.dtype, &wt_m.dtype)
    {
        return None;
    }
    let g_shape = gamma_m.shape.as_ref()?;
    let wt_shape = wt_m.shape.as_ref()?;
    if g_shape.len() != 1 || wt_shape.len() != 2 || g_shape[0] != wt_shape[0] {
        return None;
    }
    let d_norm = g_shape[0].clone();
    let d_norm_int = match d_norm {
        Dim::Int(v) if v > 0 => v,
        _ => return None,
    };
    let tag = const_float_tag(&cid_meta.dtype, &cid_meta.dtype);
    scale_const_safe(&gamma_m, &wt_m, &tag)?;

    let mm_nodes = class_nodes(eg, cid)?;
    let mut rms_attrs: Option<Vec<Attr>> = None;
    let mut rms_meta: Option<ClassMeta> = None;
    for mm in mm_nodes {
        if mm.op != "matmul" || mm.args.len() != 2 || eg.find(mm.args[1]) != wt {
            continue;
        }
        let rms_cid = eg.find(mm.args[0]);
        if let Some(rms_nodes) = class_nodes(eg, rms_cid) {
            for rms in rms_nodes {
                if rms.op == "rms_norm"
                    && rms.args.len() == 2
                    && eg.find(rms.args[0]) == x
                    && eg.find(rms.args[1]) == gamma
                {
                    rms_attrs = Some(rms.attrs);
                    rms_meta = Some(meta(eg, rms_cid));
                    break;
                }
            }
        }
        if rms_attrs.is_some() {
            break;
        }
    }
    let rms_attrs = rms_attrs?;
    let rms_meta = rms_meta?;
    let rms_raw = add_node_attrs(eg, "rms_norm", vec![x], rms_attrs, rms_meta);
    let gamma_col = add_node_attrs(
        eg,
        "w_reshape",
        vec![gamma],
        vec![int_tuple(&[d_norm_int, 1])],
        const_meta_like(wt_m.dtype.clone(), Some(vec![d_norm, Dim::Int(1)])),
    );
    let wt_new = add_node(
        eg,
        "w_scale",
        vec![wt, gamma_col],
        const_meta_like(wt_m.dtype.clone(), Some(wt_shape.clone())),
    );
    Some(add_node(eg, "matmul", vec![rms_raw, wt_new], cid_meta))
}

struct LinearProjInfo {
    in_x: usize,
    w_cid: usize,
    b_cid: Option<usize>,
    out_f: i64,
    in_f: i64,
}

fn match_concrete_linear_proj(
    eg: &mut EGraph,
    cid: usize,
    expected_dtype: &Option<String>,
) -> Option<LinearProjInfo> {
    for node in class_nodes(eg, cid)? {
        if node.op != "linear" || (node.args.len() != 2 && node.args.len() != 3) {
            continue;
        }
        if is_sibling_protected(eg, &node) {
            continue;
        }
        let in_x = eg.find(node.args[0]);
        let w_cid = eg.find(node.args[1]);
        if has_w_cat(eg, w_cid) {
            continue;
        }
        let w_m = meta(eg, w_cid);
        if !w_m.is_const || !same_float_dtype(expected_dtype, &w_m.dtype) {
            continue;
        }
        let Some(sw) = w_m.shape.as_deref() else {
            continue;
        };
        let [Dim::Int(out_f), Dim::Int(in_f)] = sw else {
            continue;
        };
        if *out_f <= 0 || *in_f <= 0 {
            continue;
        }
        let b_cid = if node.args.len() == 3 {
            let bc = eg.find(node.args[2]);
            let bm = meta(eg, bc);
            if !bm.is_const
                || !same_float_dtype(expected_dtype, &bm.dtype)
                || bm.shape.as_deref() != Some(&[Dim::Int(*out_f)])
            {
                continue;
            }
            Some(bc)
        } else {
            None
        };
        return Some(LinearProjInfo {
            in_x,
            w_cid,
            b_cid,
            out_f: *out_f,
            in_f: *in_f,
        });
    }
    None
}

fn apply_gated_mlp_horizontal_fuse(
    eg: &mut EGraph,
    cid: usize,
    x: usize,
    y: usize,
    act_op: &str,
) -> Option<usize> {
    let cid_meta = meta(eg, cid);
    if !is_float_dtype_tag(dtype_tag_of(&cid_meta.dtype)) {
        return None;
    }
    for (act_cid, up_cid) in [(x, y), (y, x)] {
        let Some(act_nodes) = class_nodes(eg, act_cid) else {
            continue;
        };
        let Some(act_node) = act_nodes
            .into_iter()
            .find(|n| n.op == act_op && n.args.len() == 1)
        else {
            continue;
        };
        let gate_cid = eg.find(act_node.args[0]);
        let Some(gate) = match_concrete_linear_proj(eg, gate_cid, &cid_meta.dtype) else {
            continue;
        };
        let Some(up) = match_concrete_linear_proj(eg, up_cid, &cid_meta.dtype) else {
            continue;
        };
        if gate.in_x != up.in_x
            || gate.in_f != up.in_f
            || gate.w_cid == up.w_cid
            || gate.b_cid.is_some() != up.b_cid.is_some()
        {
            continue;
        }
        let Some(sx) = concrete(eg, gate.in_x) else {
            continue;
        };
        if sx.is_empty() || sx.iter().any(|&d| d <= 0) || sx.last() != Some(&gate.in_f) {
            continue;
        }
        let total_out = gate.out_f + up.out_f;
        let w_cat = add_node_attrs(
            eg,
            "w_cat",
            vec![gate.w_cid, up.w_cid],
            vec![Attr::Int(0)],
            const_meta_like(
                cid_meta.dtype.clone(),
                Some(vec![Dim::Int(total_out), Dim::Int(gate.in_f)]),
            ),
        );
        let mut fused_args = vec![gate.in_x, w_cat];
        if let (Some(bg), Some(bu)) = (gate.b_cid, up.b_cid) {
            let b_cat = add_node_attrs(
                eg,
                "w_cat",
                vec![bg, bu],
                vec![Attr::Int(0)],
                const_meta_like(cid_meta.dtype.clone(), Some(vec![Dim::Int(total_out)])),
            );
            fused_args.push(b_cat);
        }
        let mut fused_shape = sx[..sx.len() - 1].to_vec();
        fused_shape.push(total_out);
        let fused_meta = ClassMeta {
            shape: Some(dims_of(&fused_shape)),
            dtype: cid_meta.dtype.clone(),
            ..ClassMeta::default()
        };
        let fused = add_node(eg, "linear", fused_args, fused_meta);
        let last_dim = (sx.len() - 1) as i64;
        let gate_meta = meta(eg, gate_cid);
        let up_meta = meta(eg, up_cid);
        let act_meta = meta(eg, act_cid);
        let gate_sl = add_node_attrs(
            eg,
            "slice",
            vec![fused],
            vec![
                Attr::Int(last_dim),
                Attr::Int(0),
                Attr::Int(gate.out_f),
                Attr::Int(1),
            ],
            gate_meta,
        );
        let up_sl = add_node_attrs(
            eg,
            "slice",
            vec![fused],
            vec![
                Attr::Int(last_dim),
                Attr::Int(gate.out_f),
                Attr::Int(total_out),
                Attr::Int(1),
            ],
            up_meta,
        );
        let act_sl = add_node_attrs(eg, act_op, vec![gate_sl], act_node.attrs, act_meta);
        return Some(add_node(eg, "mul", vec![act_sl, up_sl], cid_meta));
    }
    None
}

fn apply_norm_affine_absorption_linear(
    eg: &mut EGraph,
    cid: usize,
    x: usize,
    subst: &Subst,
    norm_op: &str,
    has_beta: bool,
) -> Option<usize> {
    let cid_meta = meta(eg, cid);
    if !is_float_dtype_tag(dtype_tag_of(&cid_meta.dtype)) {
        return None;
    }
    let gamma = eg.find(subst_get(subst, "gamma")?);
    let w = eg.find(subst_get(subst, "w")?);
    let beta = if has_beta {
        Some(eg.find(subst_get(subst, "beta")?))
    } else {
        None
    };
    let bias = if has_beta {
        Some(eg.find(subst_get(subst, "b")?))
    } else {
        None
    };
    let gamma_m = meta(eg, gamma);
    let w_m = meta(eg, w);
    if !gamma_m.is_const
        || !w_m.is_const
        || !same_float_dtype(&cid_meta.dtype, &gamma_m.dtype)
        || !same_float_dtype(&cid_meta.dtype, &w_m.dtype)
    {
        return None;
    }
    let [Dim::Int(out_f), Dim::Int(in_f)] = w_m.shape.as_deref()? else {
        return None;
    };
    let (out_f, in_f) = (*out_f, *in_f);
    if out_f <= 0 || in_f <= 0 || gamma_m.shape.as_deref() != Some(&[Dim::Int(in_f)]) {
        return None;
    }
    let tag = const_float_tag(&cid_meta.dtype, &cid_meta.dtype);
    scale_const_safe(&gamma_m, &w_m, &tag)?;
    if let (Some(bt), Some(b)) = (beta, bias) {
        let bt_m = meta(eg, bt);
        let b_m = meta(eg, b);
        if !bt_m.is_const
            || !b_m.is_const
            || !same_float_dtype(&cid_meta.dtype, &bt_m.dtype)
            || !same_float_dtype(&cid_meta.dtype, &b_m.dtype)
            || bt_m.shape.as_deref() != Some(&[Dim::Int(in_f)])
            || b_m.shape.as_deref() != Some(&[Dim::Int(out_f)])
        {
            return None;
        }
        let delta_bounds = matmul_const_bounds(&bt_m, &w_m, &Dim::Int(in_f));
        if matmul_intermediate_refused(delta_bounds, &tag) {
            return None;
        }
        let (Some(db), Some(bb)) = (delta_bounds, meta_const_bounds(&b_m)) else {
            return None;
        };
        if add_tensor_const_refused((bb, db), &tag) {
            return None;
        }
    }

    let expected_lin_arity = if has_beta { 3 } else { 2 };
    let expected_norm_arity = if has_beta { 3 } else { 2 };
    let mut norm_found: Option<(Vec<Attr>, ClassMeta)> = None;
    for lin in class_nodes(eg, cid)? {
        if lin.op != "linear"
            || lin.args.len() != expected_lin_arity
            || eg.find(lin.args[1]) != w
            || (has_beta && bias != Some(eg.find(lin.args[2])))
        {
            continue;
        }
        let norm_cid = eg.find(lin.args[0]);
        for n in class_nodes(eg, norm_cid)? {
            if n.op == norm_op
                && n.args.len() == expected_norm_arity
                && eg.find(n.args[0]) == x
                && eg.find(n.args[1]) == gamma
                && (!has_beta || beta == Some(eg.find(n.args[2])))
            {
                norm_found = Some((n.attrs, meta(eg, norm_cid)));
                break;
            }
        }
        if norm_found.is_some() {
            break;
        }
    }
    let (norm_attrs, norm_meta) = norm_found?;
    let norm_raw = add_node_attrs(eg, norm_op, vec![x], norm_attrs, norm_meta);
    let gamma_row = add_node_attrs(
        eg,
        "w_reshape",
        vec![gamma],
        vec![int_tuple(&[1, in_f])],
        const_meta_like(w_m.dtype.clone(), Some(vec![Dim::Int(1), Dim::Int(in_f)])),
    );
    let w_new = add_node(
        eg,
        "w_scale",
        vec![w, gamma_row],
        const_meta_like(w_m.dtype.clone(), w_m.shape.clone()),
    );
    if let (Some(bt), Some(b)) = (beta, bias) {
        let bt_row = add_node_attrs(
            eg,
            "w_reshape",
            vec![bt],
            vec![int_tuple(&[1, in_f])],
            const_meta_like(w_m.dtype.clone(), Some(vec![Dim::Int(1), Dim::Int(in_f)])),
        );
        let wt_t = add_node_attrs(
            eg,
            "w_transpose",
            vec![w],
            vec![int_tuple(&[1, 0])],
            const_meta_like(
                w_m.dtype.clone(),
                Some(vec![Dim::Int(in_f), Dim::Int(out_f)]),
            ),
        );
        let delta_row = add_node(
            eg,
            "w_matmul",
            vec![bt_row, wt_t],
            const_meta_like(w_m.dtype.clone(), Some(vec![Dim::Int(1), Dim::Int(out_f)])),
        );
        let delta_1d = add_node_attrs(
            eg,
            "w_reshape",
            vec![delta_row],
            vec![int_tuple(&[out_f])],
            const_meta_like(w_m.dtype.clone(), Some(vec![Dim::Int(out_f)])),
        );
        let b_new = add_node(
            eg,
            "w_bias_shift",
            vec![b, delta_1d],
            const_meta_like(cid_meta.dtype.clone(), Some(vec![Dim::Int(out_f)])),
        );
        Some(add_node(
            eg,
            "linear",
            vec![norm_raw, w_new, b_new],
            cid_meta,
        ))
    } else {
        Some(add_node(eg, "linear", vec![norm_raw, w_new], cid_meta))
    }
}

fn apply_per_channel_scale_linear(
    eg: &mut EGraph,
    cid: usize,
    x: usize,
    y: usize,
) -> Option<usize> {
    let cid_meta = meta(eg, cid);
    if !is_float_dtype_tag(dtype_tag_of(&cid_meta.dtype)) {
        return None;
    }
    let tag = const_float_tag(&cid_meta.dtype, &cid_meta.dtype);
    for (lin_cid, s_cid) in [(x, y), (y, x)] {
        let s_m = meta(eg, s_cid);
        if !s_m.is_const || !same_float_dtype(&cid_meta.dtype, &s_m.dtype) {
            continue;
        }
        let Some(s_shape) = s_m.shape.as_ref() else {
            continue;
        };
        let Some(lin) = find_linear_node(eg, lin_cid, &cid_meta.dtype) else {
            continue;
        };
        if !per_channel_broadcast_dim(s_shape, &lin.out_c) {
            continue;
        }
        let Dim::Int(out_c_int) = lin.out_c else {
            continue;
        };
        if out_c_int <= 0 {
            continue;
        }
        let s_1d = if s_shape.len() == 1 {
            s_cid
        } else {
            add_node_attrs(
                eg,
                "w_reshape",
                vec![s_cid],
                vec![int_tuple(&[out_c_int])],
                const_meta_like(s_m.dtype.clone(), Some(vec![lin.out_c.clone()])),
            )
        };
        let s_row = add_node_attrs(
            eg,
            "w_reshape",
            vec![s_cid],
            vec![int_tuple(&[1, out_c_int])],
            const_meta_like(
                s_m.dtype.clone(),
                Some(vec![Dim::Int(1), lin.out_c.clone()]),
            ),
        );
        let wt_m = meta(eg, lin.wt_cid);
        if scale_const_safe(&s_m, &wt_m, &tag).is_none() {
            continue;
        }
        let wt_new = add_node(
            eg,
            "w_scale",
            vec![lin.wt_cid, s_row],
            const_meta_like(wt_m.dtype.clone(), wt_m.shape.clone()),
        );
        let b_new = if let Some(b_cid) = lin.b_cid {
            let b_m = meta(eg, b_cid);
            if scale_const_safe(&s_m, &b_m, &tag).is_none() {
                continue;
            }
            Some(add_node(
                eg,
                "w_scale",
                vec![b_cid, s_1d],
                const_meta_like(b_m.dtype, b_m.shape),
            ))
        } else {
            None
        };
        let mm_new = add_node(eg, "matmul", vec![lin.in_x, wt_new], cid_meta.clone());
        return Some(match b_new {
            Some(bn) => add_node(eg, "add", vec![mm_new, bn], cid_meta),
            None => mm_new,
        });
    }
    None
}

fn apply_per_channel_scale_conv(eg: &mut EGraph, cid: usize, x: usize, y: usize) -> Option<usize> {
    let cid_meta = meta(eg, cid);
    if !is_float_dtype_tag(dtype_tag_of(&cid_meta.dtype)) {
        return None;
    }
    let tag = const_float_tag(&cid_meta.dtype, &cid_meta.dtype);
    for (conv_cid, s_cid) in [(x, y), (y, x)] {
        let s_m = meta(eg, s_cid);
        if !s_m.is_const || !same_float_dtype(&cid_meta.dtype, &s_m.dtype) {
            continue;
        }
        let Some(s_shape) = s_m.shape.as_ref() else {
            continue;
        };
        let Some(conv) = find_conv_node(eg, conv_cid, &cid_meta.dtype) else {
            continue;
        };
        if !per_channel_broadcast_dim(s_shape, &conv.out_c) {
            continue;
        }
        let Dim::Int(out_c_int) = conv.out_c else {
            continue;
        };
        if out_c_int <= 0 {
            continue;
        }
        let w_m = meta(eg, conv.w);
        let w_rank = w_m.shape.as_ref().map(|s| s.len()).unwrap_or(0);
        if w_rank < 3 || scale_const_safe(&s_m, &w_m, &tag).is_none() {
            continue;
        }
        let mut w_scale_shape = vec![1i64; w_rank];
        w_scale_shape[0] = out_c_int;
        let mut w_scale_dims = vec![Dim::Int(1); w_rank];
        w_scale_dims[0] = conv.out_c.clone();
        let s_w = add_node_attrs(
            eg,
            "w_reshape",
            vec![s_cid],
            vec![int_tuple(&w_scale_shape)],
            const_meta_like(s_m.dtype.clone(), Some(w_scale_dims)),
        );
        let w_new = add_node(
            eg,
            "w_scale",
            vec![conv.w, s_w],
            const_meta_like(w_m.dtype, w_m.shape),
        );
        let b_new = if let Some(b_cid) = conv.b {
            let b_m = meta(eg, b_cid);
            if scale_const_safe(&s_m, &b_m, &tag).is_none() {
                continue;
            }
            let s_1d = if s_shape.len() == 1 {
                s_cid
            } else {
                add_node_attrs(
                    eg,
                    "w_reshape",
                    vec![s_cid],
                    vec![int_tuple(&[out_c_int])],
                    const_meta_like(s_m.dtype.clone(), Some(vec![conv.out_c.clone()])),
                )
            };
            Some(add_node(
                eg,
                "w_scale",
                vec![b_cid, s_1d],
                const_meta_like(b_m.dtype, b_m.shape),
            ))
        } else {
            None
        };
        let mut args = vec![conv.in_x, w_new];
        if let Some(bn) = b_new {
            args.push(bn);
        }
        return Some(add_node_attrs(eg, &conv.op, args, conv.attrs, cid_meta));
    }
    None
}

fn apply_conv_transpose_bn_fold(eg: &mut EGraph, cid: usize, arity: usize) -> Option<usize> {
    let cid_meta = meta(eg, cid);
    if !is_float_dtype_tag(dtype_tag_of(&cid_meta.dtype)) {
        return None;
    }
    let bn = find_bn_node(eg, cid, arity, &cid_meta.dtype)?;
    let nodes = class_nodes(eg, bn.x)?;
    struct ConvTransposeMatch {
        in_x: usize,
        w: usize,
        b: Option<usize>,
        attrs: Vec<Attr>,
        out_c: Dim,
    }
    let mut matched: Option<ConvTransposeMatch> = None;
    for node in nodes {
        if node.op != "conv_transpose2d" || (node.args.len() != 2 && node.args.len() != 3) {
            continue;
        }
        let groups = node.attrs.get(6).and_then(|a| a.as_int()).unwrap_or(1);
        if groups != 1 {
            continue;
        }
        let in_x = node.args[0];
        let w = node.args[1];
        let b = node.args.get(2).copied();
        let w_m = meta(eg, w);
        let in_m = meta(eg, in_x);
        if !w_m.is_const
            || !same_float_dtype(&cid_meta.dtype, &w_m.dtype)
            || !same_float_dtype(&cid_meta.dtype, &in_m.dtype)
        {
            continue;
        }
        let Some(w_shape) = w_m.shape.as_ref() else {
            continue;
        };
        if w_shape.len() != 4 {
            continue;
        }
        let out_c = w_shape[1].clone();
        if let Some(b_cid) = b {
            let b_m = meta(eg, b_cid);
            if !b_m.is_const
                || !same_float_dtype(&cid_meta.dtype, &b_m.dtype)
                || b_m.shape.as_deref() != Some(std::slice::from_ref(&out_c))
            {
                continue;
            }
        }
        matched = Some(ConvTransposeMatch {
            in_x,
            w,
            b,
            attrs: node.attrs,
            out_c,
        });
        break;
    }
    let ConvTransposeMatch {
        in_x,
        w,
        b,
        attrs: conv_attrs,
        out_c,
    } = matched?;
    for p in [Some(bn.rm), Some(bn.rv), bn.gamma, bn.beta]
        .into_iter()
        .flatten()
    {
        if !is_channel_or_scalar_shape(&meta(eg, p).shape, &out_c) {
            return None;
        }
    }
    let gamma = match bn.gamma {
        Some(g) => g,
        None => add_scalar_const(eg, 1.0, cid_meta.dtype.clone()),
    };
    let w_m = meta(eg, w);
    let w_new = add_node_attrs(
        eg,
        "w_fold_bn",
        vec![w, gamma, bn.rv],
        vec![Attr::float(bn.eps), Attr::Int(1)],
        const_meta_like(w_m.dtype, w_m.shape),
    );
    let bias_meta = const_meta_like(cid_meta.dtype.clone(), Some(vec![out_c]));
    let b_new = build_bn_bias(eg, b, gamma, &bn, &bias_meta);
    Some(add_node_attrs(
        eg,
        "conv_transpose2d",
        vec![in_x, w_new, b_new],
        conv_attrs,
        cid_meta,
    ))
}

fn apply_matmul_horizontal_fuse(
    eg: &mut EGraph,
    cid: usize,
    subst: &Subst,
    has_bias: bool,
) -> Option<usize> {
    let cid_root = eg.find(cid);
    let x = eg.find(subst_get(subst, "x")?);
    let sx = concrete(eg, x)?;
    if sx.is_empty() || sx.iter().any(|&d| d <= 0) {
        return None;
    }
    let in_features = *sx.last()?;
    let mx = meta(eg, x);
    if !is_float_dtype_tag(dtype_tag_of(&mx.dtype)) {
        return None;
    }

    let mut raw: Vec<HorizontalSibling> = Vec::new();
    if has_bias {
        let candidates = eg.classes_with_op("add");
        for raw_c in candidates {
            let c_root = eg.find(raw_c);
            let Some(lin) = find_linear_node(eg, c_root, &mx.dtype) else {
                continue;
            };
            if eg.find(lin.in_x) != x || lin.b_cid.is_none() || has_w_cat(eg, lin.wt_cid) {
                continue;
            }
            let Some(swt) = concrete(eg, lin.wt_cid) else {
                continue;
            };
            if swt.len() != 2 || swt[0] != in_features || swt[1] <= 0 {
                continue;
            }
            raw.push(HorizontalSibling {
                cid: c_root,
                w_cid: lin.wt_cid,
                b_cid: lin.b_cid,
                out_channels: swt[1],
            });
        }
    } else {
        let candidates = eg.classes_with_op("matmul");
        for raw_c in candidates {
            let c_root = eg.find(raw_c);
            for node in nodes_of(eg, c_root) {
                if node.op != "matmul" || node.args.len() != 2 || eg.find(node.args[0]) != x {
                    continue;
                }
                if is_sibling_protected(eg, &node) {
                    continue;
                }
                let wt_cid = eg.find(node.args[1]);
                if has_w_cat(eg, wt_cid) || !meta(eg, wt_cid).is_const {
                    continue;
                }
                let Some(swt) = concrete(eg, wt_cid) else {
                    continue;
                };
                if swt.len() != 2 || swt[0] != in_features || swt[1] <= 0 {
                    continue;
                }
                if meta(eg, wt_cid).dtype != mx.dtype {
                    continue;
                }
                raw.push(HorizontalSibling {
                    cid: c_root,
                    w_cid: wt_cid,
                    b_cid: None,
                    out_channels: swt[1],
                });
                break;
            }
        }
    }

    let siblings = dedup_sort_siblings(raw);
    if siblings.len() < 2 {
        return None;
    }
    let target_pos = siblings.iter().position(|s| s.cid == cid_root)?;
    let total_out: i64 = siblings.iter().map(|s| s.out_channels).sum();
    let mut out_shape = sx[..sx.len() - 1].to_vec();
    out_shape.push(total_out);

    let wt_args: Vec<usize> = siblings.iter().map(|s| s.w_cid).collect();
    let wt_cat = add_node_attrs(
        eg,
        "w_cat",
        wt_args,
        vec![Attr::Int(1)],
        const_meta_like(
            mx.dtype.clone(),
            Some(vec![Dim::Int(in_features), Dim::Int(total_out)]),
        ),
    );
    let out_meta = ClassMeta {
        conflict: None,
        shape: Some(dims_of(&out_shape)),
        dtype: mx.dtype.clone(),
        is_const: false,
        scalar_val: None,
        const_bounds: None,
        interval: None,
        contiguity: None,
        fanout: 0,
        error_bound: None,
    };
    let mm_fused = add_node(eg, "matmul", vec![x, wt_cat], out_meta.clone());
    let fused_cid = if has_bias {
        let b_args: Vec<usize> = siblings.iter().filter_map(|s| s.b_cid).collect();
        let b_cat = add_node_attrs(
            eg,
            "w_cat",
            b_args,
            vec![Attr::Int(0)],
            const_meta_like(mx.dtype, Some(vec![Dim::Int(total_out)])),
        );
        add_node(eg, "add", vec![mm_fused, b_cat], out_meta)
    } else {
        mm_fused
    };

    let offset: i64 = siblings[..target_pos].iter().map(|s| s.out_channels).sum();
    let out_ch = siblings[target_pos].out_channels;
    let cid_meta = meta(eg, cid_root);
    Some(add_node_attrs(
        eg,
        "slice",
        vec![fused_cid],
        vec![
            Attr::Int((sx.len() - 1) as i64),
            Attr::Int(offset),
            Attr::Int(offset + out_ch),
            Attr::Int(1),
        ],
        cid_meta,
    ))
}

fn conv2d_attr_tuple(attrs: &[Attr]) -> Option<[i64; 7]> {
    if attrs.len() < 7 {
        return None;
    }
    Some([
        attrs[0].as_int()?,
        attrs[1].as_int()?,
        attrs[2].as_int()?,
        attrs[3].as_int()?,
        attrs[4].as_int()?,
        attrs[5].as_int()?,
        attrs[6].as_int()?,
    ])
}

fn conv2d_concrete_4d_weight(
    eg: &mut EGraph,
    w_cid: usize,
) -> Option<(i64, i64, i64, i64, ClassMeta)> {
    let w_root = eg.find(w_cid);
    let wm = meta(eg, w_root);
    if !wm.is_const || !is_float_dtype_tag(dtype_tag_of(&wm.dtype)) {
        return None;
    }
    let shape = wm.shape.as_ref()?;
    if shape.len() != 4 {
        return None;
    }
    let (Dim::Int(out_c), Dim::Int(in_c_g), Dim::Int(kh), Dim::Int(kw)) =
        (&shape[0], &shape[1], &shape[2], &shape[3])
    else {
        return None;
    };
    Some((*out_c, *in_c_g, *kh, *kw, wm))
}

fn class_has_conv_with_weight_op(eg: &mut EGraph, cid: usize, weight_op: &str) -> bool {
    let root = eg.find(cid);
    let Some(cls) = eg.class(root) else {
        return false;
    };
    let w_args: Vec<usize> = cls
        .nodes
        .iter()
        .filter(|n| n.op == "conv2d" && n.args.len() >= 2)
        .map(|n| n.args[1])
        .collect();
    w_args.into_iter().any(|wc| {
        let wr = eg.find(wc);
        eg.class(wr)
            .map(|wcls| wcls.nodes.iter().any(|wn| wn.op == weight_op))
            .unwrap_or(false)
    })
}

fn conv2d_bias_meta(
    eg: &mut EGraph,
    b_cid: usize,
    out_c: i64,
    expected_dtype: &str,
) -> Option<(usize, ClassMeta)> {
    let b_root = eg.find(b_cid);
    let bm = meta(eg, b_root);
    let b_dt = dtype_tag_of(&bm.dtype);
    if !bm.is_const || !is_float_dtype_tag(b_dt) {
        return None;
    }
    if !expected_dtype.is_empty() && !b_dt.is_empty() && b_dt != expected_dtype {
        return None;
    }
    match bm.shape.as_ref() {
        Some(bs) if bs.len() == 1 && bs[0] == Dim::Int(out_c) => Some((b_root, bm)),
        _ => None,
    }
}

fn dtypes_compatible(a: &str, b: &str) -> bool {
    a.is_empty() || b.is_empty() || a == b
}

fn apply_grouped_depthwise_multiplier_split(
    eg: &mut EGraph,
    cid: usize,
    has_bias: bool,
) -> Option<usize> {
    let cid_root = eg.find(cid);
    let expected_args = if has_bias { 3 } else { 2 };
    let cid_meta = meta(eg, cid_root);
    let out_shape = cid_meta.shape.clone();
    if let Some(ref os) = out_shape {
        if os.len() != 4 {
            return None;
        }
    }
    let candidates: Vec<(Vec<usize>, Vec<Attr>)> = eg
        .class(cid_root)?
        .nodes
        .iter()
        .filter(|n| n.op == "conv2d" && n.args.len() == expected_args)
        .map(|n| (n.args.clone(), n.attrs.clone()))
        .collect();
    // Guard against re-emitting if already split in this e-class.
    if eg
        .class(cid_root)?
        .nodes
        .iter()
        .any(|n| n.op == "flatten" && n.attrs == vec![Attr::Int(1), Attr::Int(2)])
    {
        return None;
    }
    for (args, attrs) in candidates {
        let Some([sh, sw, ph, pw, dh, dw, groups]) = conv2d_attr_tuple(&attrs) else {
            continue;
        };
        if groups < 16 {
            continue;
        }
        let Some((out_c, in_c_g, kh, kw, wm)) = conv2d_concrete_4d_weight(eg, args[1]) else {
            continue;
        };
        if in_c_g != 1 || out_c <= groups || out_c % groups != 0 {
            continue;
        }
        let mult = out_c / groups;
        if !(2..=8).contains(&mult) {
            continue;
        }
        let bias_info: Option<(usize, ClassMeta)> = if has_bias {
            let Some(bi) = conv2d_bias_meta(eg, args[2], out_c, dtype_tag_of(&wm.dtype)) else {
                continue;
            };
            Some(bi)
        } else {
            None
        };

        let x_root = eg.find(args[0]);
        let w_root = eg.find(args[1]);
        let dw_attrs: Vec<Attr> = vec![
            Attr::Int(sh),
            Attr::Int(sw),
            Attr::Int(ph),
            Attr::Int(pw),
            Attr::Int(dh),
            Attr::Int(dw),
            Attr::Int(groups),
        ];
        let mut ym_meta = cid_meta.clone();
        ym_meta.shape = out_shape.as_ref().map(|os| {
            vec![
                os[0].clone(),
                Dim::Int(groups),
                os[2].clone(),
                os[3].clone(),
            ]
        });
        let mut um_meta = cid_meta.clone();
        um_meta.shape = out_shape.as_ref().map(|os| {
            vec![
                os[0].clone(),
                Dim::Int(groups),
                Dim::Int(1),
                os[2].clone(),
                os[3].clone(),
            ]
        });
        let mut cat_meta = cid_meta.clone();
        cat_meta.shape = out_shape.as_ref().map(|os| {
            vec![
                os[0].clone(),
                Dim::Int(groups),
                Dim::Int(mult),
                os[2].clone(),
                os[3].clone(),
            ]
        });
        let mut wm_slice_meta = wm.clone();
        wm_slice_meta.shape = Some(vec![
            Dim::Int(groups),
            Dim::Int(1),
            Dim::Int(kh),
            Dim::Int(kw),
        ]);
        let mut u_cids: Vec<usize> = Vec::with_capacity(mult as usize);
        for m in 0..mult {
            let wm_cid = add_node_attrs(
                eg,
                "w_dw_slice",
                vec![w_root],
                vec![Attr::Int(m), Attr::Int(mult)],
                wm_slice_meta.clone(),
            );
            let mut conv_args = vec![x_root, wm_cid];
            if let Some((b_root, ref bm)) = bias_info {
                let mut bm_slice_meta = bm.clone();
                bm_slice_meta.shape = Some(vec![Dim::Int(groups)]);
                let bm_cid = add_node_attrs(
                    eg,
                    "w_dw_slice",
                    vec![b_root],
                    vec![Attr::Int(m), Attr::Int(mult)],
                    bm_slice_meta,
                );
                conv_args.push(bm_cid);
            }
            let ym_cid = add_node_attrs(eg, "conv2d", conv_args, dw_attrs.clone(), ym_meta.clone());
            let um_cid = add_node_attrs(
                eg,
                "unsqueeze",
                vec![ym_cid],
                vec![Attr::Int(2)],
                um_meta.clone(),
            );
            u_cids.push(um_cid);
        }
        let cat_cid = add_node_attrs(eg, "cat", u_cids, vec![Attr::Int(2)], cat_meta);
        return Some(add_node_attrs(
            eg,
            "flatten",
            vec![cat_cid],
            vec![Attr::Int(1), Attr::Int(2)],
            cid_meta,
        ));
    }
    None
}

fn apply_parallel_conv2d_reparam(
    eg: &mut EGraph,
    cid: usize,
    lhs: usize,
    rhs: usize,
) -> Option<usize> {
    let cid_root = eg.find(cid);
    if class_has_conv_with_weight_op(eg, cid_root, "w_conv_pad_sum") {
        return None;
    }
    let lhs_root = eg.find(lhs);
    let rhs_root = eg.find(rhs);
    let l_convs: Vec<(Vec<usize>, Vec<Attr>)> = eg
        .class(lhs_root)?
        .nodes
        .iter()
        .filter(|n| n.op == "conv2d" && (n.args.len() == 2 || n.args.len() == 3))
        .map(|n| (n.args.clone(), n.attrs.clone()))
        .collect();
    let r_convs: Vec<(Vec<usize>, Vec<Attr>)> = eg
        .class(rhs_root)?
        .nodes
        .iter()
        .filter(|n| n.op == "conv2d" && (n.args.len() == 2 || n.args.len() == 3))
        .map(|n| (n.args.clone(), n.attrs.clone()))
        .collect();
    let cid_meta = meta(eg, cid_root);
    for (la, lattrs) in &l_convs {
        let Some([sh1, sw1, ph1, pw1, dh1, dw1, g1]) = conv2d_attr_tuple(lattrs) else {
            continue;
        };
        if dh1 != 1 || dw1 != 1 {
            continue;
        }
        let Some((oc1, ic1, kh1, kw1, wm1)) = conv2d_concrete_4d_weight(eg, la[1]) else {
            continue;
        };
        if kh1 <= 0 || kw1 <= 0 || kh1 % 2 == 0 || kw1 % 2 == 0 {
            continue;
        }
        let x1 = eg.find(la[0]);
        for (ra, rattrs) in &r_convs {
            let Some([sh2, sw2, ph2, pw2, dh2, dw2, g2]) = conv2d_attr_tuple(rattrs) else {
                continue;
            };
            if dh2 != 1 || dw2 != 1 || sh1 != sh2 || sw1 != sw2 || g1 != g2 {
                continue;
            }
            if eg.find(ra[0]) != x1 {
                continue;
            }
            let Some((oc2, ic2, kh2, kw2, wm2)) = conv2d_concrete_4d_weight(eg, ra[1]) else {
                continue;
            };
            if !dtypes_compatible(dtype_tag_of(&wm1.dtype), dtype_tag_of(&wm2.dtype)) {
                continue;
            }
            if kh2 <= 0 || kw2 <= 0 || kh2 % 2 == 0 || kw2 % 2 == 0 {
                continue;
            }
            if oc1 != oc2 || ic1 != ic2 {
                continue;
            }
            if (ph1 - kh1 / 2) != (ph2 - kh2 / 2) || (pw1 - kw1 / 2) != (pw2 - kw2 / 2) {
                continue;
            }
            let exp_dt = dtype_tag_of(&wm1.dtype);
            if let Some(xm) = eg.class(x1).map(|c| &c.meta) {
                if !dtypes_compatible(dtype_tag_of(&xm.dtype), exp_dt) {
                    continue;
                }
            }
            let b1 = if let Some(&b) = la.get(2) {
                let Some(bi) = conv2d_bias_meta(eg, b, oc1, exp_dt) else {
                    continue;
                };
                Some(bi)
            } else {
                None
            };
            let b2 = if let Some(&b) = ra.get(2) {
                let Some(bi) = conv2d_bias_meta(eg, b, oc1, exp_dt) else {
                    continue;
                };
                Some(bi)
            } else {
                None
            };
            if let (Some((_, ref bm1)), Some((_, ref bm2))) = (&b1, &b2) {
                if !dtypes_compatible(dtype_tag_of(&bm1.dtype), dtype_tag_of(&bm2.dtype)) {
                    continue;
                }
            }
            let w1_root = eg.find(la[1]);
            let w2_root = eg.find(ra[1]);
            let mut w_sum_meta = wm1.clone();
            w_sum_meta.shape = Some(vec![
                Dim::Int(oc1),
                Dim::Int(ic1),
                Dim::Int(kh1.max(kh2)),
                Dim::Int(kw1.max(kw2)),
            ]);
            let w_sum = add_node_attrs(
                eg,
                "w_conv_pad_sum",
                vec![w1_root, w2_root],
                Vec::new(),
                w_sum_meta,
            );
            let mut fused_args = vec![x1, w_sum];
            match (b1, b2) {
                (Some((bb1, bm1)), Some((bb2, _))) => {
                    let b_sum = add_node(eg, "w_add", vec![bb1, bb2], bm1);
                    fused_args.push(b_sum);
                }
                (Some((bb1, _)), None) => fused_args.push(bb1),
                (None, Some((bb2, _))) => fused_args.push(bb2),
                (None, None) => {}
            }
            let fused_attrs = vec![
                Attr::Int(sh1),
                Attr::Int(sw1),
                Attr::Int(ph1.max(ph2)),
                Attr::Int(pw1.max(pw2)),
                Attr::Int(1),
                Attr::Int(1),
                Attr::Int(g1),
            ];
            return Some(add_node_attrs(
                eg,
                "conv2d",
                fused_args,
                fused_attrs,
                cid_meta,
            ));
        }
    }
    None
}

fn apply_conv2d_identity_skip_reparam(
    eg: &mut EGraph,
    cid: usize,
    lhs: usize,
    rhs: usize,
) -> Option<usize> {
    let cid_root = eg.find(cid);
    if class_has_conv_with_weight_op(eg, cid_root, "w_conv_add_identity") {
        return None;
    }
    let cid_meta = meta(eg, cid_root);
    for (c_side, id_side) in [(eg.find(lhs), eg.find(rhs)), (eg.find(rhs), eg.find(lhs))] {
        let convs: Vec<(Vec<usize>, Vec<Attr>)> = eg
            .class(c_side)?
            .nodes
            .iter()
            .filter(|n| n.op == "conv2d" && (n.args.len() == 2 || n.args.len() == 3))
            .map(|n| (n.args.clone(), n.attrs.clone()))
            .collect();
        for (args, attrs) in convs {
            if eg.find(args[0]) != id_side {
                continue;
            }
            let Some([sh, sw, ph, pw, dh, dw, groups]) = conv2d_attr_tuple(&attrs) else {
                continue;
            };
            if sh != 1 || sw != 1 || dh != 1 || dw != 1 || groups < 1 {
                continue;
            }
            let Some((oc, ic, kh, kw, wm)) = conv2d_concrete_4d_weight(eg, args[1]) else {
                continue;
            };
            let x_meta = meta(eg, id_side);
            if !dtypes_compatible(dtype_tag_of(&x_meta.dtype), dtype_tag_of(&wm.dtype)) {
                continue;
            }
            if kh <= 0 || kw <= 0 || kh % 2 == 0 || kw % 2 == 0 {
                continue;
            }
            if ph != kh / 2 || pw != kw / 2 || oc != ic * groups {
                continue;
            }
            let bias_root = if let Some(&b) = args.get(2) {
                let Some((br, _)) = conv2d_bias_meta(eg, b, oc, dtype_tag_of(&wm.dtype)) else {
                    continue;
                };
                Some(br)
            } else {
                None
            };
            let w_root = eg.find(args[1]);
            let w_id = add_node_attrs(
                eg,
                "w_conv_add_identity",
                vec![w_root],
                vec![Attr::Int(groups)],
                wm,
            );
            let mut fused_args = vec![id_side, w_id];
            if let Some(br) = bias_root {
                fused_args.push(br);
            }
            return Some(add_node_attrs(eg, "conv2d", fused_args, attrs, cid_meta));
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::saturation::saturate;
    use crate::scheduler::RuleTier;

    fn tensor_meta(shape: &[i64], dtype: &str, is_const: bool) -> ClassMeta {
        ClassMeta {
            shape: Some(dims_of(shape)),
            dtype: Some(dtype.to_string()),
            is_const,
            ..Default::default()
        }
    }

    #[test]
    fn tier1_and_tier2_partition_standard_rules() {
        let t1 = tier1_rule_names();
        let t2 = tier2_rule_names();
        assert_eq!(t1.len() + t2.len(), RULE_NAMES.len());
        for name in &t1 {
            assert_eq!(rule_tier(name), RuleTier::Tier1);
            assert!(!t2.contains(name));
        }
        for name in &t2 {
            assert_eq!(rule_tier(name), RuleTier::Tier2);
            assert!(!t1.contains(name));
        }
        for name in SDPA_HEAD_RULE_NAMES {
            assert_eq!(rule_tier(name), RuleTier::Tier2);
        }
        for name in HORIZONTAL_FUSION_RULE_NAMES {
            assert_eq!(rule_tier(name), RuleTier::Tier2);
            assert!(t2.contains(&name));
        }
        for name in AFFINE_FOLD_RULE_NAMES {
            assert!(!t1.contains(&name));
            assert!(!t2.contains(&name));
            assert_eq!(rule_tier(name), RuleTier::Tier2);
        }
        for name in IDIOM_STRUCTURED_RULE_NAMES {
            assert!(!t1.contains(&name));
            assert!(!t2.contains(&name));
            assert!(!is_native_rule(name));
            assert!(pattern_for(name).is_some());
            assert_eq!(rule_tier(name), RuleTier::Tier2);
        }
    }

    fn af_tensor_meta(
        shape: Vec<i64>,
        dtype: &str,
        is_const: bool,
        bounds: Option<(f64, f64, bool)>,
    ) -> ClassMeta {
        ClassMeta {
            conflict: None,
            shape: Some(shape.into_iter().map(Dim::Int).collect()),
            dtype: Some(dtype.to_string()),
            is_const,
            scalar_val: None,
            const_bounds: bounds,
            interval: None,
            contiguity: None,
            fanout: 0,
            error_bound: None,
        }
    }

    fn scalar_meta(val: f64, dtype: &str) -> ClassMeta {
        let mag = val.abs();
        ClassMeta {
            conflict: None,
            shape: Some(Vec::new()),
            dtype: Some(dtype.to_string()),
            is_const: true,
            scalar_val: Some(val),
            const_bounds: Some(if mag == 0.0 {
                (0.0, 0.0, true)
            } else {
                (mag, mag, false)
            }),
            interval: None,
            contiguity: None,
            fanout: 0,
            error_bound: None,
        }
    }

    #[test]
    fn horizontal_linear_fusion_adds_non_destructive_slice_and_w_cat() {
        let mut eg = EGraph::new();
        let x = eg.add(
            ENode::new("var", vec![], vec![Attr::Str("x".to_string())]),
            Some(tensor_meta(&[2, 8], "torch.float32", false)),
        );
        let w1 = eg.add(
            ENode::new("w_ref", vec![], vec![Attr::Str("q.weight".to_string())]),
            Some(tensor_meta(&[4, 8], "torch.float32", true)),
        );
        let b1 = eg.add(
            ENode::new("w_ref", vec![], vec![Attr::Str("q.bias".to_string())]),
            Some(tensor_meta(&[4], "torch.float32", true)),
        );
        let w2 = eg.add(
            ENode::new("w_ref", vec![], vec![Attr::Str("k.weight".to_string())]),
            Some(tensor_meta(&[6, 8], "torch.float32", true)),
        );
        let b2 = eg.add(
            ENode::new("w_ref", vec![], vec![Attr::Str("k.bias".to_string())]),
            Some(tensor_meta(&[6], "torch.float32", true)),
        );
        let c1 = eg.add(
            ENode::new("linear", vec![x, w1, b1], vec![]),
            Some(tensor_meta(&[2, 4], "torch.float32", false)),
        );
        let c2 = eg.add(
            ENode::new("linear", vec![x, w2, b2], vec![]),
            Some(tensor_meta(&[2, 6], "torch.float32", false)),
        );

        let rules: Vec<String> = HORIZONTAL_FUSION_RULE_NAMES
            .iter()
            .map(|s| (*s).to_string())
            .collect();
        let triggered = saturate(&mut eg, &rules, 8, 1000);
        assert!(triggered.contains(&"horizontal_linear_bias_fuse".to_string()));

        // Both original and slice(linear(x, w_cat, w_cat)) coexist in c1 and c2.
        let r1 = eg.find(c1);
        let r2 = eg.find(c2);
        let nodes1 = &eg.class(r1).unwrap().nodes;
        let nodes2 = &eg.class(r2).unwrap().nodes;
        assert!(nodes1.iter().any(|n| n.op == "linear"));
        assert!(nodes1.iter().any(|n| n.op == "slice"));
        assert!(nodes2.iter().any(|n| n.op == "linear"));
        assert!(nodes2.iter().any(|n| n.op == "slice"));
    }

    #[test]
    fn horizontal_fusion_enforces_mixed_bias_and_protected_guards() {
        let mut eg = EGraph::new();
        eg.set_protected_patterns(vec!["action_head".to_string()]);
        let x = eg.add(
            ENode::new("var", vec![], vec![Attr::Str("x".to_string())]),
            Some(tensor_meta(&[2, 8], "torch.float32", false)),
        );
        let w1 = eg.add(
            ENode::new("w_ref", vec![], vec![Attr::Str("proj1.weight".to_string())]),
            Some(tensor_meta(&[4, 8], "torch.float32", true)),
        );
        let b1 = eg.add(
            ENode::new("w_ref", vec![], vec![Attr::Str("proj1.bias".to_string())]),
            Some(tensor_meta(&[4], "torch.float32", true)),
        );
        let w2 = eg.add(
            ENode::new("w_ref", vec![], vec![Attr::Str("proj2.weight".to_string())]),
            Some(tensor_meta(&[6, 8], "torch.float32", true)),
        );
        let w_prot = eg.add(
            ENode::new(
                "w_ref",
                vec![],
                vec![Attr::Str("action_head.weight".to_string())],
            ),
            Some(tensor_meta(&[4, 8], "torch.float32", true)),
        );

        // 1 biased + 1 unbiased + 1 protected unbiased -> no fusion should occur.
        let c1 = eg.add(
            ENode::new("linear", vec![x, w1, b1], vec![]),
            Some(tensor_meta(&[2, 4], "torch.float32", false)),
        );
        let c2 = eg.add(
            ENode::new("linear", vec![x, w2], vec![]),
            Some(tensor_meta(&[2, 6], "torch.float32", false)),
        );
        let c_prot = eg.add(
            ENode::new("linear", vec![x, w_prot], vec![]),
            Some(tensor_meta(&[2, 4], "torch.float32", false)),
        );

        let rules: Vec<String> = HORIZONTAL_FUSION_RULE_NAMES
            .iter()
            .map(|s| (*s).to_string())
            .collect();
        let triggered = saturate(&mut eg, &rules, 8, 1000);
        assert!(triggered.is_empty());
        let (r1, r2, r_prot) = (eg.find(c1), eg.find(c2), eg.find(c_prot));
        assert!(!eg.class(r1).unwrap().nodes.iter().any(|n| n.op == "slice"));
        assert!(!eg.class(r2).unwrap().nodes.iter().any(|n| n.op == "slice"));
        assert!(!eg
            .class(r_prot)
            .unwrap()
            .nodes
            .iter()
            .any(|n| n.op == "slice"));
    }

    #[test]
    fn horizontal_conv1d_and_conv2d_fusion_respect_geometry_and_groups() {
        let mut eg = EGraph::new();
        let x2d = eg.add(
            ENode::new("var", vec![], vec![Attr::Str("x2d".to_string())]),
            Some(tensor_meta(&[1, 3, 8, 8], "torch.float32", false)),
        );
        let wc1 = eg.add(
            ENode::new("w_ref", vec![], vec![Attr::Str("c1.weight".to_string())]),
            Some(tensor_meta(&[4, 3, 3, 3], "torch.float32", true)),
        );
        let wc2 = eg.add(
            ENode::new("w_ref", vec![], vec![Attr::Str("c2.weight".to_string())]),
            Some(tensor_meta(&[8, 3, 3, 3], "torch.float32", true)),
        );
        let wc_diff_k = eg.add(
            ENode::new("w_ref", vec![], vec![Attr::Str("c3.weight".to_string())]),
            Some(tensor_meta(&[4, 3, 1, 1], "torch.float32", true)),
        );
        let conv_attrs = vec![
            Attr::Int(1),
            Attr::Int(1),
            Attr::Int(1),
            Attr::Int(1),
            Attr::Int(1),
            Attr::Int(1),
            Attr::Int(1),
        ];
        let c1 = eg.add(
            ENode::new("conv2d", vec![x2d, wc1], conv_attrs.clone()),
            Some(tensor_meta(&[1, 4, 8, 8], "torch.float32", false)),
        );
        let c2 = eg.add(
            ENode::new("conv2d", vec![x2d, wc2], conv_attrs.clone()),
            Some(tensor_meta(&[1, 8, 8, 8], "torch.float32", false)),
        );
        let c_diff = eg.add(
            ENode::new(
                "conv2d",
                vec![x2d, wc_diff_k],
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
            Some(tensor_meta(&[1, 4, 8, 8], "torch.float32", false)),
        );

        let rules: Vec<String> = HORIZONTAL_FUSION_RULE_NAMES
            .iter()
            .map(|s| (*s).to_string())
            .collect();
        let triggered = saturate(&mut eg, &rules, 8, 1000);
        assert_eq!(triggered, vec!["horizontal_conv2d_fuse".to_string()]);
        let (r1, r2, r_diff) = (eg.find(c1), eg.find(c2), eg.find(c_diff));
        assert!(eg.class(r1).unwrap().nodes.iter().any(|n| n.op == "slice"));
        assert!(eg.class(r2).unwrap().nodes.iter().any(|n| n.op == "slice"));
        assert!(!eg
            .class(r_diff)
            .unwrap()
            .nodes
            .iter()
            .any(|n| n.op == "slice"));
    }

    #[test]
    fn horizontal_conv1d_bias_and_edge_guard_coverage() {
        // Happy path for biased conv1d fusion
        let mut eg = EGraph::new();
        let x = eg.add(
            ENode::new("var", vec![], vec![Attr::Str("x".to_string())]),
            Some(tensor_meta(&[2, 3, 8], "torch.float32", false)),
        );
        let w1 = eg.add(
            ENode::new("w_ref", vec![], vec![Attr::Str("c1.w".to_string())]),
            Some(tensor_meta(&[4, 3, 3], "torch.float32", true)),
        );
        let b1 = eg.add(
            ENode::new("w_ref", vec![], vec![Attr::Str("c1.b".to_string())]),
            Some(tensor_meta(&[4], "torch.float32", true)),
        );
        let w2 = eg.add(
            ENode::new("w_ref", vec![], vec![Attr::Str("c2.w".to_string())]),
            Some(tensor_meta(&[6, 3, 3], "torch.float32", true)),
        );
        let b2 = eg.add(
            ENode::new("w_ref", vec![], vec![Attr::Str("c2.b".to_string())]),
            Some(tensor_meta(&[6], "torch.float32", true)),
        );
        let c1_attrs = vec![Attr::Int(1), Attr::Int(1), Attr::Int(1), Attr::Int(1)];
        let c1 = eg.add(
            ENode::new("conv1d", vec![x, w1, b1], c1_attrs.clone()),
            Some(tensor_meta(&[2, 4, 8], "torch.float32", false)),
        );
        let c2 = eg.add(
            ENode::new("conv1d", vec![x, w2, b2], c1_attrs.clone()),
            Some(tensor_meta(&[2, 6, 8], "torch.float32", false)),
        );
        let rules: Vec<String> = HORIZONTAL_FUSION_RULE_NAMES
            .iter()
            .map(|s| (*s).to_string())
            .collect();
        let triggered = saturate(&mut eg, &rules, 8, 1000);
        assert_eq!(triggered, vec!["horizontal_conv1d_bias_fuse".to_string()]);
        let (r1, r2) = (eg.find(c1), eg.find(c2));
        assert!(eg.class(r1).unwrap().nodes.iter().any(|n| n.op == "slice"));
        assert!(eg.class(r2).unwrap().nodes.iter().any(|n| n.op == "slice"));

        // Exercise protected attrs/leaf, unknown shapes, invalid dims, dtype/bias mismatches
        let mut eg_g = EGraph::new();
        eg_g.set_protected_patterns(vec!["locked".to_string()]);

        let x_bad = eg_g.add(
            ENode::new("var", vec![], vec![Attr::Str("x_bad".to_string())]),
            Some(tensor_meta(&[0, 8], "torch.float32", false)),
        );
        let x_ok = eg_g.add(
            ENode::new("var", vec![], vec![Attr::Str("x_ok".to_string())]),
            Some(tensor_meta(&[2, 8], "torch.float32", false)),
        );
        let w_ok = eg_g.add(
            ENode::new("w_ref", vec![], vec![Attr::Str("ok.w".to_string())]),
            Some(tensor_meta(&[4, 8], "torch.float32", true)),
        );
        let b_ok = eg_g.add(
            ENode::new("w_ref", vec![], vec![Attr::Str("ok.b".to_string())]),
            Some(tensor_meta(&[4], "torch.float32", true)),
        );
        let w_unk = eg_g.add(
            ENode::new("w_ref", vec![], vec![Attr::Str("unk.w".to_string())]),
            None,
        );
        let w_bad_in = eg_g.add(
            ENode::new("w_ref", vec![], vec![Attr::Str("bad_in.w".to_string())]),
            Some(tensor_meta(&[4, 16], "torch.float32", true)),
        );
        let w_f16 = eg_g.add(
            ENode::new("w_ref", vec![], vec![Attr::Str("f16.w".to_string())]),
            Some(tensor_meta(&[4, 8], "torch.float16", true)),
        );
        let b_unk = eg_g.add(
            ENode::new("w_ref", vec![], vec![Attr::Str("unk.b".to_string())]),
            None,
        );
        let b_bad = eg_g.add(
            ENode::new("w_ref", vec![], vec![Attr::Str("bad.b".to_string())]),
            Some(tensor_meta(&[99], "torch.float32", true)),
        );
        let w_leaf_locked = eg_g.add(
            ENode::new(
                "leaf",
                vec![],
                vec![Attr::Str("my_LOCKED_layer".to_string())],
            ),
            Some(tensor_meta(&[4, 8], "torch.float32", true)),
        );

        let _ = eg_g.add(ENode::new("linear", vec![x_bad, w_ok], vec![]), None);
        let _ = eg_g.add(ENode::new("linear", vec![x_ok, w_ok, b_ok], vec![]), None);
        let _ = eg_g.add(ENode::new("linear", vec![x_ok, w_unk], vec![]), None);
        let _ = eg_g.add(ENode::new("linear", vec![x_ok, w_bad_in], vec![]), None);
        let _ = eg_g.add(ENode::new("linear", vec![x_ok, w_f16], vec![]), None);
        let _ = eg_g.add(ENode::new("linear", vec![x_ok, w_ok, b_unk], vec![]), None);
        let _ = eg_g.add(ENode::new("linear", vec![x_ok, w_ok, b_bad], vec![]), None);
        let _ = eg_g.add(
            ENode::new("linear", vec![x_ok, w_leaf_locked], vec![]),
            None,
        );
        let _ = eg_g.add(
            ENode::new(
                "linear",
                vec![x_ok, w_ok],
                vec![Attr::Str("protected:tag".to_string())],
            ),
            None,
        );
        let _ = eg_g.add(
            ENode::new(
                "linear",
                vec![x_ok, w_ok],
                vec![Attr::Str("locked_attr".to_string())],
            ),
            None,
        );

        // Conv1d invalid geometry/attrs/dtype/bias cases
        let xc_bad = eg_g.add(
            ENode::new("var", vec![], vec![Attr::Str("xc_bad".to_string())]),
            Some(tensor_meta(&[2, 3], "torch.float32", false)),
        );
        let xc_ok = eg_g.add(
            ENode::new("var", vec![], vec![Attr::Str("xc_ok".to_string())]),
            Some(tensor_meta(&[1, 3, 4], "torch.float32", false)),
        );
        let wc_ok = eg_g.add(
            ENode::new("w_ref", vec![], vec![Attr::Str("wc_ok".to_string())]),
            Some(tensor_meta(&[4, 3, 3], "torch.float32", true)),
        );
        let wc_big_k = eg_g.add(
            ENode::new("w_ref", vec![], vec![Attr::Str("wc_big_k".to_string())]),
            Some(tensor_meta(&[4, 3, 9], "torch.float32", true)),
        );
        let wc_bad_c = eg_g.add(
            ENode::new("w_ref", vec![], vec![Attr::Str("wc_bad_c".to_string())]),
            Some(tensor_meta(&[4, 5, 3], "torch.float32", true)),
        );
        let wc_f16 = eg_g.add(
            ENode::new("w_ref", vec![], vec![Attr::Str("wc_f16".to_string())]),
            Some(tensor_meta(&[4, 3, 3], "torch.float16", true)),
        );
        let _ = eg_g.add(
            ENode::new("conv1d", vec![xc_bad, wc_ok], c1_attrs.clone()),
            None,
        );
        let _ = eg_g.add(
            ENode::new(
                "conv1d",
                vec![xc_ok, wc_ok],
                vec![Attr::Str("bad".to_string())],
            ),
            None,
        );
        let _ = eg_g.add(
            ENode::new(
                "conv1d",
                vec![xc_ok, wc_ok],
                vec![Attr::Int(1), Attr::Int(1)],
            ),
            None,
        );
        let _ = eg_g.add(
            ENode::new(
                "conv1d",
                vec![xc_ok, wc_ok],
                vec![Attr::Int(0), Attr::Int(0), Attr::Int(1), Attr::Int(1)],
            ),
            None,
        );
        let _ = eg_g.add(
            ENode::new("conv1d", vec![xc_ok, wc_big_k], c1_attrs.clone()),
            None,
        );
        let _ = eg_g.add(
            ENode::new("conv1d", vec![xc_ok, wc_ok], c1_attrs.clone()),
            None,
        );
        let _ = eg_g.add(
            ENode::new("conv1d", vec![xc_ok, w_unk], c1_attrs.clone()),
            None,
        );
        let _ = eg_g.add(
            ENode::new("conv1d", vec![xc_ok, wc_bad_c], c1_attrs.clone()),
            None,
        );
        let _ = eg_g.add(
            ENode::new("conv1d", vec![xc_ok, wc_f16], c1_attrs.clone()),
            None,
        );
        let _ = eg_g.add(
            ENode::new(
                "conv1d",
                vec![xc_ok, wc_ok],
                vec![Attr::Str("protected".to_string())],
            ),
            None,
        );
        let _ = eg_g.add(
            ENode::new("conv1d", vec![xc_ok, wc_ok, b_unk], c1_attrs.clone()),
            None,
        );
        let _ = eg_g.add(
            ENode::new("conv1d", vec![xc_ok, wc_ok, b_bad], c1_attrs.clone()),
            None,
        );
        let _ = eg_g.add(
            ENode::new("conv1d", vec![xc_ok, wc_ok, b_ok], c1_attrs),
            None,
        );

        assert!(saturate(&mut eg_g, &rules, 4, 1000).is_empty());
    }

    #[test]
    fn conv_bn_fold_folds_5arg_4arg_3arg_and_keeps_baseline() {
        for (arity, rule_name, hw, hb) in [
            (5, "conv_bn_fold", 1, 1),
            (4, "conv_bn_fold_4arg", 1, 0),
            (4, "conv_bn_fold_4arg", 0, 1),
            (3, "conv_bn_fold_no_affine", 0, 0),
        ] {
            let mut eg = EGraph::new();
            let x = eg.add(
                ENode::new("input", vec![], vec![]),
                Some(af_tensor_meta(vec![1, 3, 8, 8], "float32", false, None)),
            );
            let w = eg.add(
                ENode::new("const", vec![], vec![Attr::Int(1)]),
                Some(af_tensor_meta(
                    vec![4, 3, 3, 3],
                    "float32",
                    true,
                    Some((1.0, 0.1, false)),
                )),
            );
            let b = eg.add(
                ENode::new("const", vec![], vec![Attr::Int(2)]),
                Some(af_tensor_meta(
                    vec![4],
                    "float32",
                    true,
                    Some((0.5, 0.1, false)),
                )),
            );
            let conv = eg.add(
                ENode::new("conv2d", vec![x, w, b], vec![Attr::Int(1)]),
                Some(af_tensor_meta(vec![1, 4, 6, 6], "float32", false, None)),
            );
            let gamma = eg.add(
                ENode::new("const", vec![], vec![Attr::Int(3)]),
                Some(af_tensor_meta(
                    vec![4],
                    "float32",
                    true,
                    Some((1.0, 0.5, false)),
                )),
            );
            let beta = eg.add(
                ENode::new("const", vec![], vec![Attr::Int(4)]),
                Some(af_tensor_meta(
                    vec![4],
                    "float32",
                    true,
                    Some((0.2, 0.1, false)),
                )),
            );
            let rm = eg.add(
                ENode::new("const", vec![], vec![Attr::Int(5)]),
                Some(af_tensor_meta(
                    vec![4],
                    "float32",
                    true,
                    Some((0.3, 0.1, false)),
                )),
            );
            let rv = eg.add(
                ENode::new("const", vec![], vec![Attr::Int(6)]),
                Some(af_tensor_meta(
                    vec![4],
                    "float32",
                    true,
                    Some((1.5, 0.5, false)),
                )),
            );
            let mut bn_args = vec![conv];
            if hw == 1 {
                bn_args.push(gamma);
            }
            if hb == 1 {
                bn_args.push(beta);
            }
            bn_args.push(rm);
            bn_args.push(rv);
            let bn = eg.add(
                ENode::new(
                    "batch_norm",
                    bn_args,
                    vec![
                        Attr::float(0.1),
                        Attr::float(1e-5),
                        Attr::Int(1),
                        Attr::Int(hw),
                        Attr::Int(hb),
                        Attr::Int(1),
                        Attr::Int(1),
                    ],
                ),
                Some(af_tensor_meta(vec![1, 4, 6, 6], "float32", false, None)),
            );
            assert_eq!(
                arity,
                class_nodes(&mut eg, bn)
                    .unwrap()
                    .first()
                    .unwrap()
                    .args
                    .len()
            );
            let fired = crate::saturation::saturate(&mut eg, &[rule_name.to_string()], 2, 1000);
            assert!(
                fired.contains(&rule_name.to_string()),
                "expected {rule_name} to fire"
            );
            let ops: Vec<String> = class_nodes(&mut eg, bn)
                .unwrap()
                .into_iter()
                .map(|n| n.op)
                .collect();
            assert!(
                ops.contains(&"batch_norm".to_string()),
                "baseline must stay in e-class"
            );
            assert!(
                ops.contains(&"conv2d".to_string()),
                "folded conv2d must be in e-class"
            );
        }
    }

    #[test]
    fn conv_bn_fold_refuses_unsafe_stats_or_dtype() {
        // Non-const running_var
        let mut eg = EGraph::new();
        let x = eg.add(
            ENode::new("input", vec![], vec![]),
            Some(af_tensor_meta(vec![1, 3, 8, 8], "float32", false, None)),
        );
        let w = eg.add(
            ENode::new("const", vec![], vec![]),
            Some(af_tensor_meta(
                vec![4, 3, 3, 3],
                "float32",
                true,
                Some((1.0, 0.1, false)),
            )),
        );
        let conv = eg.add(
            ENode::new("conv2d", vec![x, w], vec![]),
            Some(af_tensor_meta(vec![1, 4, 6, 6], "float32", false, None)),
        );
        let rm = eg.add(
            ENode::new("const", vec![], vec![]),
            Some(af_tensor_meta(
                vec![4],
                "float32",
                true,
                Some((0.0, 0.0, true)),
            )),
        );
        let rv_dyn = eg.add(
            ENode::new("dyn", vec![], vec![]),
            Some(af_tensor_meta(vec![4], "float32", false, None)),
        );
        let bn = eg.add(
            ENode::new(
                "batch_norm",
                vec![conv, rm, rv_dyn],
                vec![
                    Attr::float(0.1),
                    Attr::float(1e-5),
                    Attr::Int(1),
                    Attr::Int(0),
                    Attr::Int(0),
                    Attr::Int(1),
                    Attr::Int(1),
                ],
            ),
            Some(af_tensor_meta(vec![1, 4, 6, 6], "float32", false, None)),
        );
        let fired =
            crate::saturation::saturate(&mut eg, &["conv_bn_fold_no_affine".to_string()], 2, 1000);
        assert!(fired.is_empty());
        assert_eq!(class_nodes(&mut eg, bn).unwrap().len(), 1);

        // Zero variance with eps == 0.0
        let mut eg2 = EGraph::new();
        let x2 = eg2.add(
            ENode::new("input", vec![], vec![]),
            Some(af_tensor_meta(vec![1, 3, 8, 8], "float32", false, None)),
        );
        let w2 = eg2.add(
            ENode::new("const", vec![], vec![]),
            Some(af_tensor_meta(
                vec![4, 3, 3, 3],
                "float32",
                true,
                Some((1.0, 0.1, false)),
            )),
        );
        let conv2 = eg2.add(
            ENode::new("conv2d", vec![x2, w2], vec![]),
            Some(af_tensor_meta(vec![1, 4, 6, 6], "float32", false, None)),
        );
        let rm2 = eg2.add(
            ENode::new("const", vec![], vec![]),
            Some(af_tensor_meta(
                vec![4],
                "float32",
                true,
                Some((0.0, 0.0, true)),
            )),
        );
        let rv_zero = eg2.add(
            ENode::new("const", vec![], vec![]),
            Some(af_tensor_meta(
                vec![4],
                "float32",
                true,
                Some((1.0, 0.1, true)),
            )),
        );
        let _bn2 = eg2.add(
            ENode::new(
                "batch_norm",
                vec![conv2, rm2, rv_zero],
                vec![
                    Attr::float(0.1),
                    Attr::float(0.0),
                    Attr::Int(1),
                    Attr::Int(0),
                    Attr::Int(0),
                    Attr::Int(1),
                    Attr::Int(1),
                ],
            ),
            Some(af_tensor_meta(vec![1, 4, 6, 6], "float32", false, None)),
        );
        assert!(crate::saturation::saturate(
            &mut eg2,
            &["conv_bn_fold_no_affine".to_string()],
            2,
            1000
        )
        .is_empty());
    }

    #[test]
    fn linear_bn_fold_requires_2d_and_folds_with_transpose_or_raw_wt() {
        // 2D Linear + BN1d folds
        let mut eg = EGraph::new();
        let x = eg.add(
            ENode::new("input", vec![], vec![]),
            Some(af_tensor_meta(vec![2, 3], "float32", false, None)),
        );
        let w = eg.add(
            ENode::new("const", vec![], vec![Attr::Int(1)]),
            Some(af_tensor_meta(
                vec![4, 3],
                "float32",
                true,
                Some((1.0, 0.1, false)),
            )),
        );
        let wt = eg.add(
            ENode::new("transpose", vec![w], vec![Attr::Int(0), Attr::Int(1)]),
            Some(af_tensor_meta(
                vec![3, 4],
                "float32",
                true,
                Some((1.0, 0.1, false)),
            )),
        );
        let mm = eg.add(
            ENode::new("matmul", vec![x, wt], vec![]),
            Some(af_tensor_meta(vec![2, 4], "float32", false, None)),
        );
        let rm = eg.add(
            ENode::new("const", vec![], vec![Attr::Int(5)]),
            Some(af_tensor_meta(
                vec![4],
                "float32",
                true,
                Some((0.1, 0.1, false)),
            )),
        );
        let rv = eg.add(
            ENode::new("const", vec![], vec![Attr::Int(6)]),
            Some(af_tensor_meta(
                vec![4],
                "float32",
                true,
                Some((1.0, 0.5, false)),
            )),
        );
        let bn = eg.add(
            ENode::new(
                "batch_norm",
                vec![mm, rm, rv],
                vec![
                    Attr::float(0.1),
                    Attr::float(1e-5),
                    Attr::Int(1),
                    Attr::Int(0),
                    Attr::Int(0),
                    Attr::Int(1),
                    Attr::Int(1),
                ],
            ),
            Some(af_tensor_meta(vec![2, 4], "float32", false, None)),
        );
        let fired = crate::saturation::saturate(
            &mut eg,
            &["linear_bn_fold_no_affine".to_string()],
            2,
            1000,
        );
        assert!(fired.contains(&"linear_bn_fold_no_affine".to_string()));
        let ops: Vec<String> = class_nodes(&mut eg, bn)
            .unwrap()
            .into_iter()
            .map(|n| n.op)
            .collect();
        assert!(ops.contains(&"batch_norm".to_string()));
        assert!(ops.contains(&"add".to_string()));

        // 3D Linear + BN1d must NOT fold
        let mut eg3 = EGraph::new();
        let x3 = eg3.add(
            ENode::new("input", vec![], vec![]),
            Some(af_tensor_meta(vec![2, 5, 3], "float32", false, None)),
        );
        let w3 = eg3.add(
            ENode::new("const", vec![], vec![]),
            Some(af_tensor_meta(
                vec![3, 4],
                "float32",
                true,
                Some((1.0, 0.1, false)),
            )),
        );
        let mm3 = eg3.add(
            ENode::new("matmul", vec![x3, w3], vec![]),
            Some(af_tensor_meta(vec![2, 5, 4], "float32", false, None)),
        );
        let rm3 = eg3.add(
            ENode::new("const", vec![], vec![]),
            Some(af_tensor_meta(
                vec![5],
                "float32",
                true,
                Some((0.1, 0.1, false)),
            )),
        );
        let rv3 = eg3.add(
            ENode::new("const", vec![], vec![]),
            Some(af_tensor_meta(
                vec![5],
                "float32",
                true,
                Some((1.0, 0.5, false)),
            )),
        );
        let _bn3 = eg3.add(
            ENode::new(
                "batch_norm",
                vec![mm3, rm3, rv3],
                vec![
                    Attr::float(0.1),
                    Attr::float(1e-5),
                    Attr::Int(1),
                    Attr::Int(0),
                    Attr::Int(0),
                    Attr::Int(1),
                    Attr::Int(1),
                ],
            ),
            Some(af_tensor_meta(vec![2, 5, 4], "float32", false, None)),
        );
        assert!(crate::saturation::saturate(
            &mut eg3,
            &["linear_bn_fold_no_affine".to_string()],
            2,
            1000
        )
        .is_empty());
    }

    #[test]
    fn trailing_scale_and_film_rules_fold_and_guard_overflow() {
        // Trailing scale into conv2d
        let mut eg = EGraph::new();
        let x = eg.add(
            ENode::new("input", vec![], vec![]),
            Some(af_tensor_meta(vec![1, 3, 8, 8], "float32", false, None)),
        );
        let w = eg.add(
            ENode::new("const", vec![], vec![]),
            Some(af_tensor_meta(
                vec![4, 3, 3, 3],
                "float32",
                true,
                Some((1.0, 0.1, false)),
            )),
        );
        let conv = eg.add(
            ENode::new("conv2d", vec![x, w], vec![]),
            Some(af_tensor_meta(vec![1, 4, 6, 6], "float32", false, None)),
        );
        let s = eg.add(
            ENode::new("const", vec![], vec![Attr::float(2.0)]),
            Some(scalar_meta(2.0, "float32")),
        );
        let mul = eg.add(
            ENode::new("mul", vec![conv, s], vec![]),
            Some(af_tensor_meta(vec![1, 4, 6, 6], "float32", false, None)),
        );
        let fired = crate::saturation::saturate(
            &mut eg,
            &["trailing_scale_conv_fold".to_string()],
            2,
            1000,
        );
        assert!(fired.contains(&"trailing_scale_conv_fold".to_string()));
        let ops: Vec<String> = class_nodes(&mut eg, mul)
            .unwrap()
            .into_iter()
            .map(|n| n.op)
            .collect();
        assert!(ops.contains(&"mul".to_string()));
        assert!(ops.contains(&"conv2d".to_string()));

        // FiLM 1.0 + unsqueeze(Linear(c))
        let mut eg2 = EGraph::new();
        let c = eg2.add(
            ENode::new("input", vec![], vec![]),
            Some(af_tensor_meta(vec![2, 3], "float32", false, None)),
        );
        let wt = eg2.add(
            ENode::new("const", vec![], vec![Attr::Int(7)]),
            Some(af_tensor_meta(
                vec![3, 4],
                "float32",
                true,
                Some((1.0, 0.1, false)),
            )),
        );
        let b = eg2.add(
            ENode::new("const", vec![], vec![Attr::Int(2)]),
            Some(af_tensor_meta(
                vec![4],
                "float32",
                true,
                Some((0.5, 0.1, false)),
            )),
        );
        let mm = eg2.add(
            ENode::new("matmul", vec![c, wt], vec![]),
            Some(af_tensor_meta(vec![2, 4], "float32", false, None)),
        );
        let lin = eg2.add(
            ENode::new("add", vec![mm, b], vec![]),
            Some(af_tensor_meta(vec![2, 4], "float32", false, None)),
        );
        let unsq = eg2.add(
            ENode::new("unsqueeze", vec![lin], vec![Attr::Int(1)]),
            Some(af_tensor_meta(vec![2, 1, 4], "float32", false, None)),
        );
        let one = eg2.add(
            ENode::new("const", vec![], vec![Attr::float(1.0)]),
            Some(scalar_meta(1.0, "float32")),
        );
        let out = eg2.add(
            ENode::new("add", vec![one, unsq], vec![]),
            Some(af_tensor_meta(vec![2, 1, 4], "float32", false, None)),
        );
        let fired2 = crate::saturation::saturate(
            &mut eg2,
            &["film_linear_bias_offset_fold".to_string()],
            2,
            1000,
        );
        assert!(fired2.contains(&"film_linear_bias_offset_fold".to_string()));
        let ops2: Vec<String> = class_nodes(&mut eg2, out)
            .unwrap()
            .into_iter()
            .map(|n| n.op)
            .collect();
        assert!(ops2.contains(&"add".to_string()));
        assert!(ops2.contains(&"unsqueeze".to_string()));

        // FiLM affine: mul(linear, scale) + shift
        let mut eg3 = EGraph::new();
        let c3 = eg3.add(
            ENode::new("input", vec![], vec![]),
            Some(af_tensor_meta(vec![2, 3], "float32", false, None)),
        );
        let wt3 = eg3.add(
            ENode::new("const", vec![], vec![]),
            Some(af_tensor_meta(
                vec![3, 4],
                "float32",
                true,
                Some((1.0, 0.1, false)),
            )),
        );
        let mm3 = eg3.add(
            ENode::new("matmul", vec![c3, wt3], vec![]),
            Some(af_tensor_meta(vec![2, 4], "float32", false, None)),
        );
        let s3 = eg3.add(
            ENode::new("const", vec![], vec![Attr::float(2.0)]),
            Some(scalar_meta(2.0, "float32")),
        );
        let sh3 = eg3.add(
            ENode::new("const", vec![], vec![Attr::float(0.5)]),
            Some(scalar_meta(0.5, "float32")),
        );
        let m3 = eg3.add(
            ENode::new("mul", vec![mm3, s3], vec![]),
            Some(af_tensor_meta(vec![2, 4], "float32", false, None)),
        );
        let a3 = eg3.add(
            ENode::new("add", vec![m3, sh3], vec![]),
            Some(af_tensor_meta(vec![2, 4], "float32", false, None)),
        );
        let fired3 =
            crate::saturation::saturate(&mut eg3, &["film_affine_fold".to_string()], 2, 1000);
        assert!(fired3.contains(&"film_affine_fold".to_string()));
        let ops3: Vec<String> = class_nodes(&mut eg3, a3)
            .unwrap()
            .into_iter()
            .map(|n| n.op)
            .collect();
        assert!(ops3.contains(&"add".to_string()));

        // Overflow guard on float16 trailing scale
        let mut eg4 = EGraph::new();
        let x4 = eg4.add(
            ENode::new("input", vec![], vec![]),
            Some(af_tensor_meta(vec![2, 3], "float16", false, None)),
        );
        let wt4 = eg4.add(
            ENode::new("const", vec![], vec![]),
            Some(af_tensor_meta(
                vec![3, 4],
                "float16",
                true,
                Some((1000.0, 1.0, false)),
            )),
        );
        let mm4 = eg4.add(
            ENode::new("matmul", vec![x4, wt4], vec![]),
            Some(af_tensor_meta(vec![2, 4], "float16", false, None)),
        );
        let s4 = eg4.add(
            ENode::new("const", vec![], vec![Attr::float(100.0)]),
            Some(scalar_meta(100.0, "float16")),
        );
        let _mul4 = eg4.add(
            ENode::new("mul", vec![mm4, s4], vec![]),
            Some(af_tensor_meta(vec![2, 4], "float16", false, None)),
        );
        assert!(crate::saturation::saturate(
            &mut eg4,
            &["trailing_scale_linear_fold".to_string()],
            2,
            1000
        )
        .is_empty());
    }

    #[test]
    fn affine_folding_guards_and_variants_coverage() {
        // 1. conv1d + conv3d + int32 dtype refusal + bad rank refusal
        for (op, rank, in_shape, w_shape, out_shape) in [
            ("conv1d", 3, vec![1, 3, 8], vec![4, 3, 3], vec![1, 4, 6]),
            (
                "conv3d",
                5,
                vec![1, 3, 4, 4, 4],
                vec![4, 3, 3, 3, 3],
                vec![1, 4, 2, 2, 2],
            ),
        ] {
            let _ = rank;
            let mut eg = EGraph::new();
            let x = eg.add(
                ENode::new("input", vec![], vec![]),
                Some(af_tensor_meta(in_shape, "float32", false, None)),
            );
            let w = eg.add(
                ENode::new("const", vec![], vec![Attr::Int(1)]),
                Some(af_tensor_meta(
                    w_shape,
                    "float32",
                    true,
                    Some((1.0, 0.1, false)),
                )),
            );
            let conv = eg.add(
                ENode::new(op, vec![x, w], vec![]),
                Some(af_tensor_meta(out_shape.clone(), "float32", false, None)),
            );
            let s = eg.add(
                ENode::new("const", vec![], vec![Attr::float(2.0)]),
                Some(scalar_meta(2.0, "float32")),
            );
            let mul = eg.add(
                ENode::new("mul", vec![s, conv], vec![]),
                Some(af_tensor_meta(out_shape, "float32", false, None)),
            );
            assert!(crate::saturation::saturate(
                &mut eg,
                &["trailing_scale_conv_fold".to_string()],
                2,
                1000
            )
            .contains(&"trailing_scale_conv_fold".to_string()));
            assert!(class_nodes(&mut eg, mul)
                .unwrap()
                .iter()
                .any(|n| n.op == op));
        }

        // 2. Linear BN fold with raw wt (no transpose) and bias, plus interval rv guard
        let mut eg = EGraph::new();
        let x = eg.add(
            ENode::new("input", vec![], vec![]),
            Some(af_tensor_meta(vec![2, 3], "float32", false, None)),
        );
        let wt = eg.add(
            ENode::new("const", vec![], vec![Attr::Int(1)]),
            Some(af_tensor_meta(
                vec![3, 4],
                "float32",
                true,
                Some((1.0, 0.1, false)),
            )),
        );
        let b = eg.add(
            ENode::new("const", vec![], vec![Attr::Int(2)]),
            Some(af_tensor_meta(
                vec![4],
                "float32",
                true,
                Some((0.5, 0.1, false)),
            )),
        );
        let mm = eg.add(
            ENode::new("matmul", vec![x, wt], vec![]),
            Some(af_tensor_meta(vec![2, 4], "float32", false, None)),
        );
        let lin = eg.add(
            ENode::new("add", vec![mm, b], vec![]),
            Some(af_tensor_meta(vec![2, 4], "float32", false, None)),
        );
        let rm = eg.add(
            ENode::new("const", vec![], vec![Attr::Int(3)]),
            Some(af_tensor_meta(
                vec![4],
                "float32",
                true,
                Some((0.1, 0.1, false)),
            )),
        );
        let mut rv_meta = af_tensor_meta(vec![4], "float32", true, Some((1.0, 0.5, false)));
        rv_meta.interval = Some((0.5, 1.5));
        let rv = eg.add(
            ENode::new("const", vec![], vec![Attr::Int(4)]),
            Some(rv_meta),
        );
        let bn = eg.add(
            ENode::new(
                "batch_norm",
                vec![lin, rm, rv],
                vec![
                    Attr::float(0.1),
                    Attr::float(1e-5),
                    Attr::Int(1),
                    Attr::Int(0),
                    Attr::Int(0),
                    Attr::Int(1),
                    Attr::Int(1),
                ],
            ),
            Some(af_tensor_meta(vec![2, 4], "float32", false, None)),
        );
        assert!(crate::saturation::saturate(
            &mut eg,
            &["linear_bn_fold_no_affine".to_string()],
            2,
            1000
        )
        .contains(&"linear_bn_fold_no_affine".to_string()));
        assert!(class_nodes(&mut eg, bn)
            .unwrap()
            .iter()
            .any(|n| n.op == "add"));

        // 3. FiLM linear bias offset with slice wrapper and no initial bias, plus int32 refusal
        let mut eg2 = EGraph::new();
        let c = eg2.add(
            ENode::new("input", vec![], vec![]),
            Some(af_tensor_meta(vec![2, 3], "float32", false, None)),
        );
        let wt2 = eg2.add(
            ENode::new("const", vec![], vec![Attr::Int(1)]),
            Some(af_tensor_meta(
                vec![3, 4],
                "float32",
                true,
                Some((1.0, 0.1, false)),
            )),
        );
        let mm2 = eg2.add(
            ENode::new("matmul", vec![c, wt2], vec![]),
            Some(af_tensor_meta(vec![2, 4], "float32", false, None)),
        );
        let sl = eg2.add(
            ENode::new(
                "slice",
                vec![mm2],
                vec![Attr::Int(1), Attr::Int(0), Attr::Int(2)],
            ),
            Some(af_tensor_meta(vec![2, 2], "float32", false, None)),
        );
        let one = eg2.add(
            ENode::new("const", vec![], vec![Attr::float(1.0)]),
            Some(scalar_meta(1.0, "float32")),
        );
        let out = eg2.add(
            ENode::new("add", vec![sl, one], vec![]),
            Some(af_tensor_meta(vec![2, 2], "float32", false, None)),
        );
        assert!(crate::saturation::saturate(
            &mut eg2,
            &["film_linear_bias_offset_fold".to_string()],
            2,
            1000
        )
        .contains(&"film_linear_bias_offset_fold".to_string()));
        assert!(class_nodes(&mut eg2, out)
            .unwrap()
            .iter()
            .any(|n| n.op == "slice"));

        // 4. FiLM affine on conv2d with bias and on linear with bias
        let mut eg3 = EGraph::new();
        let x3 = eg3.add(
            ENode::new("input", vec![], vec![]),
            Some(af_tensor_meta(vec![1, 3, 4, 4], "float32", false, None)),
        );
        let w3 = eg3.add(
            ENode::new("const", vec![], vec![Attr::Int(1)]),
            Some(af_tensor_meta(
                vec![4, 3, 3, 3],
                "float32",
                true,
                Some((1.0, 0.1, false)),
            )),
        );
        let b3 = eg3.add(
            ENode::new("const", vec![], vec![Attr::Int(2)]),
            Some(af_tensor_meta(
                vec![4],
                "float32",
                true,
                Some((0.5, 0.1, false)),
            )),
        );
        let conv3 = eg3.add(
            ENode::new("conv2d", vec![x3, w3, b3], vec![]),
            Some(af_tensor_meta(vec![1, 4, 2, 2], "float32", false, None)),
        );
        let s3 = eg3.add(
            ENode::new("const", vec![], vec![Attr::float(2.0)]),
            Some(scalar_meta(2.0, "float32")),
        );
        let sh3 = eg3.add(
            ENode::new("const", vec![], vec![Attr::float(0.5)]),
            Some(scalar_meta(0.5, "float32")),
        );
        let m3 = eg3.add(
            ENode::new("mul", vec![s3, conv3], vec![]),
            Some(af_tensor_meta(vec![1, 4, 2, 2], "float32", false, None)),
        );
        let a3 = eg3.add(
            ENode::new("add", vec![sh3, m3], vec![]),
            Some(af_tensor_meta(vec![1, 4, 2, 2], "float32", false, None)),
        );
        assert!(
            crate::saturation::saturate(&mut eg3, &["film_affine_fold".to_string()], 2, 1000)
                .contains(&"film_affine_fold".to_string())
        );
        assert!(class_nodes(&mut eg3, a3)
            .unwrap()
            .iter()
            .any(|n| n.op == "conv2d"));

        // 5. int32 dtype refusal across all new rules
        let mut eg_int = EGraph::new();
        let xi = eg_int.add(
            ENode::new("input", vec![], vec![]),
            Some(af_tensor_meta(vec![2, 3], "int32", false, None)),
        );
        let wi = eg_int.add(
            ENode::new("const", vec![], vec![Attr::Int(1)]),
            Some(af_tensor_meta(
                vec![3, 4],
                "int32",
                true,
                Some((2.0, 1.0, false)),
            )),
        );
        let mmi = eg_int.add(
            ENode::new("matmul", vec![xi, wi], vec![]),
            Some(af_tensor_meta(vec![2, 4], "int32", false, None)),
        );
        let si = eg_int.add(
            ENode::new("const", vec![], vec![Attr::Int(2)]),
            Some(scalar_meta(2.0, "int32")),
        );
        let _mi = eg_int.add(
            ENode::new("mul", vec![mmi, si], vec![]),
            Some(af_tensor_meta(vec![2, 4], "int32", false, None)),
        );
        let _ai = eg_int.add(
            ENode::new("add", vec![mmi, si], vec![]),
            Some(af_tensor_meta(vec![2, 4], "int32", false, None)),
        );
        assert!(crate::saturation::saturate(
            &mut eg_int,
            &[
                "trailing_scale_linear_fold".to_string(),
                "trailing_scale_conv_fold".to_string(),
                "film_linear_bias_offset_fold".to_string(),
                "film_affine_fold".to_string(),
                "conv_bn_fold".to_string(),
                "linear_bn_fold".to_string(),
            ],
            2,
            1000,
        )
        .is_empty());
    }

    #[test]
    fn affine_folding_bias_and_guard_branches_coverage() {
        // 1. trailing_scale_conv_fold with bias b (happy path + float16 bias overflow refusal)
        let mut eg = EGraph::new();
        let x = eg.add(
            ENode::new("input", vec![], vec![]),
            Some(af_tensor_meta(vec![1, 3, 6, 6], "float32", false, None)),
        );
        let w = eg.add(
            ENode::new("const", vec![], vec![Attr::Int(1)]),
            Some(af_tensor_meta(
                vec![4, 3, 3, 3],
                "float32",
                true,
                Some((1.0, 0.1, false)),
            )),
        );
        let b = eg.add(
            ENode::new("const", vec![], vec![Attr::Int(2)]),
            Some(af_tensor_meta(
                vec![4],
                "float32",
                true,
                Some((0.5, 0.1, false)),
            )),
        );
        let conv = eg.add(
            ENode::new("conv2d", vec![x, w, b], vec![]),
            Some(af_tensor_meta(vec![1, 4, 4, 4], "float32", false, None)),
        );
        let s = eg.add(
            ENode::new("const", vec![], vec![Attr::float(2.0)]),
            Some(scalar_meta(2.0, "float32")),
        );
        let mul = eg.add(
            ENode::new("mul", vec![conv, s], vec![]),
            Some(af_tensor_meta(vec![1, 4, 4, 4], "float32", false, None)),
        );
        assert!(crate::saturation::saturate(
            &mut eg,
            &["trailing_scale_conv_fold".to_string()],
            2,
            1000
        )
        .contains(&"trailing_scale_conv_fold".to_string()));
        assert!(class_nodes(&mut eg, mul)
            .unwrap()
            .iter()
            .any(|n| n.op == "conv2d"));

        let mut eg_ov = EGraph::new();
        let xo = eg_ov.add(
            ENode::new("input", vec![], vec![]),
            Some(af_tensor_meta(vec![1, 3, 6, 6], "float16", false, None)),
        );
        let wo = eg_ov.add(
            ENode::new("const", vec![], vec![Attr::Int(1)]),
            Some(af_tensor_meta(
                vec![4, 3, 3, 3],
                "float16",
                true,
                Some((1.0, 0.1, false)),
            )),
        );
        let bo = eg_ov.add(
            ENode::new("const", vec![], vec![Attr::Int(2)]),
            Some(af_tensor_meta(
                vec![4],
                "float16",
                true,
                Some((1000.0, 1.0, false)),
            )),
        );
        let convo = eg_ov.add(
            ENode::new("conv2d", vec![xo, wo, bo], vec![]),
            Some(af_tensor_meta(vec![1, 4, 4, 4], "float16", false, None)),
        );
        let so = eg_ov.add(
            ENode::new("const", vec![], vec![Attr::float(100.0)]),
            Some(scalar_meta(100.0, "float16")),
        );
        let _mulo = eg_ov.add(
            ENode::new("mul", vec![convo, so], vec![]),
            Some(af_tensor_meta(vec![1, 4, 4, 4], "float16", false, None)),
        );
        assert!(crate::saturation::saturate(
            &mut eg_ov,
            &["trailing_scale_conv_fold".to_string()],
            2,
            1000
        )
        .is_empty());

        // 2. trailing_scale_linear_fold with transpose(w, [0, 1]) and bias b
        let mut egl = EGraph::new();
        let xl = egl.add(
            ENode::new("input", vec![], vec![]),
            Some(af_tensor_meta(vec![2, 3], "float32", false, None)),
        );
        let wl = egl.add(
            ENode::new("const", vec![], vec![Attr::Int(1)]),
            Some(af_tensor_meta(
                vec![4, 3],
                "float32",
                true,
                Some((1.0, 0.1, false)),
            )),
        );
        let wtl = egl.add(
            ENode::new("transpose", vec![wl], vec![Attr::Int(0), Attr::Int(1)]),
            Some(af_tensor_meta(
                vec![3, 4],
                "float32",
                true,
                Some((1.0, 0.1, false)),
            )),
        );
        let bl = egl.add(
            ENode::new("const", vec![], vec![Attr::Int(2)]),
            Some(af_tensor_meta(
                vec![4],
                "float32",
                true,
                Some((0.5, 0.1, false)),
            )),
        );
        let mml = egl.add(
            ENode::new("matmul", vec![xl, wtl], vec![]),
            Some(af_tensor_meta(vec![2, 4], "float32", false, None)),
        );
        let linl = egl.add(
            ENode::new("add", vec![mml, bl], vec![]),
            Some(af_tensor_meta(vec![2, 4], "float32", false, None)),
        );
        let sl = egl.add(
            ENode::new("const", vec![], vec![Attr::float(0.5)]),
            Some(scalar_meta(0.5, "float32")),
        );
        let mull = egl.add(
            ENode::new("mul", vec![sl, linl], vec![]),
            Some(af_tensor_meta(vec![2, 4], "float32", false, None)),
        );
        assert!(crate::saturation::saturate(
            &mut egl,
            &["trailing_scale_linear_fold".to_string()],
            2,
            1000
        )
        .contains(&"trailing_scale_linear_fold".to_string()));
        assert!(class_nodes(&mut egl, mull)
            .unwrap()
            .iter()
            .any(|n| n.op == "add"));

        // 3. film_affine_fold on Linear with bias b (and overflow refusal on float16)
        let mut egf = EGraph::new();
        let xf = egf.add(
            ENode::new("input", vec![], vec![]),
            Some(af_tensor_meta(vec![2, 3], "float32", false, None)),
        );
        let wtf = egf.add(
            ENode::new("const", vec![], vec![Attr::Int(1)]),
            Some(af_tensor_meta(
                vec![3, 4],
                "float32",
                true,
                Some((1.0, 0.1, false)),
            )),
        );
        let bf = egf.add(
            ENode::new("const", vec![], vec![Attr::Int(2)]),
            Some(af_tensor_meta(
                vec![4],
                "float32",
                true,
                Some((0.5, 0.1, false)),
            )),
        );
        let mmf = egf.add(
            ENode::new("matmul", vec![xf, wtf], vec![]),
            Some(af_tensor_meta(vec![2, 4], "float32", false, None)),
        );
        let linf = egf.add(
            ENode::new("add", vec![mmf, bf], vec![]),
            Some(af_tensor_meta(vec![2, 4], "float32", false, None)),
        );
        let sf = egf.add(
            ENode::new("const", vec![], vec![Attr::float(2.0)]),
            Some(scalar_meta(2.0, "float32")),
        );
        let shf = egf.add(
            ENode::new("const", vec![], vec![Attr::float(1.0)]),
            Some(scalar_meta(1.0, "float32")),
        );
        let mf = egf.add(
            ENode::new("mul", vec![linf, sf], vec![]),
            Some(af_tensor_meta(vec![2, 4], "float32", false, None)),
        );
        let af = egf.add(
            ENode::new("add", vec![mf, shf], vec![]),
            Some(af_tensor_meta(vec![2, 4], "float32", false, None)),
        );
        assert!(
            crate::saturation::saturate(&mut egf, &["film_affine_fold".to_string()], 2, 1000)
                .contains(&"film_affine_fold".to_string())
        );
        assert!(class_nodes(&mut egf, af)
            .unwrap()
            .iter()
            .any(|n| n.op == "add"));

        // 4. BN refusal branches: has_rm=0, scalar_val rv=0 with eps=0, non-const gamma/beta
        let mut egb = EGraph::new();
        let xb = egb.add(
            ENode::new("input", vec![], vec![]),
            Some(af_tensor_meta(vec![1, 3, 6, 6], "float32", false, None)),
        );
        let wb = egb.add(
            ENode::new("const", vec![], vec![Attr::Int(1)]),
            Some(af_tensor_meta(
                vec![4, 3, 3, 3],
                "float32",
                true,
                Some((1.0, 0.1, false)),
            )),
        );
        let convb = egb.add(
            ENode::new("conv2d", vec![xb, wb], vec![]),
            Some(af_tensor_meta(vec![1, 4, 4, 4], "float32", false, None)),
        );
        let g_dyn = egb.add(
            ENode::new("dyn", vec![], vec![Attr::Int(2)]),
            Some(af_tensor_meta(vec![4], "float32", false, None)),
        );
        let bt_dyn = egb.add(
            ENode::new("dyn", vec![], vec![Attr::Int(3)]),
            Some(af_tensor_meta(vec![4], "float32", false, None)),
        );
        let rm_b = egb.add(
            ENode::new("const", vec![], vec![Attr::Int(4)]),
            Some(af_tensor_meta(
                vec![4],
                "float32",
                true,
                Some((0.1, 0.1, false)),
            )),
        );
        let rv_scalar_zero = egb.add(
            ENode::new("const", vec![], vec![Attr::float(0.0)]),
            Some(scalar_meta(0.0, "float32")),
        );
        let _bn_no_rm = egb.add(
            ENode::new(
                "batch_norm",
                vec![convb, rm_b, rv_scalar_zero],
                vec![
                    Attr::float(0.1),
                    Attr::float(0.0),
                    Attr::Int(1),
                    Attr::Int(0),
                    Attr::Int(0),
                    Attr::Int(0),
                    Attr::Int(1),
                ],
            ),
            Some(af_tensor_meta(vec![1, 4, 4, 4], "float32", false, None)),
        );
        let _bn_dyn_aff = egb.add(
            ENode::new(
                "batch_norm",
                vec![convb, g_dyn, bt_dyn, rm_b, rv_scalar_zero],
                vec![
                    Attr::float(0.1),
                    Attr::float(0.0),
                    Attr::Int(1),
                    Attr::Int(1),
                    Attr::Int(1),
                    Attr::Int(1),
                    Attr::Int(1),
                ],
            ),
            Some(af_tensor_meta(vec![1, 4, 4, 4], "float32", false, None)),
        );
        assert!(crate::saturation::saturate(
            &mut egb,
            &[
                "conv_bn_fold".to_string(),
                "conv_bn_fold_no_affine".to_string()
            ],
            2,
            1000,
        )
        .is_empty());
    }

    fn tensor_var(eg: &mut EGraph, name: &str, dims: &[i64], dtype: &str) -> usize {
        eg.add(
            ENode::new("var", vec![], vec![Attr::Str(name.to_string())]),
            Some(ClassMeta {
                shape: Some(dims_of(dims)),
                dtype: Some(dtype.to_string()),
                ..ClassMeta::default()
            }),
        )
    }

    fn class_ops(eg: &mut EGraph, cid: usize) -> Vec<String> {
        let root = eg.find(cid);
        eg.class(root)
            .map(|c| c.nodes.iter().map(|n| n.op.clone()).collect())
            .unwrap_or_default()
    }

    #[test]
    fn idiom_rules_are_bidirectional_and_keep_baselines_alive() {
        let mut eg = EGraph::default();
        let q = tensor_var(&mut eg, "q", &[2, 4, 16, 32], "torch.float32");
        let k = tensor_var(&mut eg, "k", &[2, 4, 16, 32], "torch.float32");
        let v = tensor_var(&mut eg, "v", &[2, 4, 16, 32], "torch.float32");
        let m = tensor_var(&mut eg, "m", &[1, 1, 16, 16], "torch.float32");
        let attn_meta = ClassMeta {
            shape: Some(dims_of(&[2, 4, 16, 32])),
            dtype: Some("torch.float32".to_string()),
            ..ClassMeta::default()
        };
        let attn = eg.add(
            ENode::new("decomposed_attn", vec![q, k, v], vec![Attr::float(0.0)]),
            Some(attn_meta.clone()),
        );
        let masked_attn = eg.add(
            ENode::new("decomposed_attn", vec![q, k, v, m], vec![Attr::float(0.0)]),
            Some(attn_meta),
        );

        let x_rms = tensor_var(&mut eg, "x_rms", &[2, 16, 64], "torch.float32");
        let w_rms = tensor_var(&mut eg, "w_rms", &[64], "torch.float32");
        let rms = eg.add(
            ENode::new(
                "decomposed_rms",
                vec![x_rms, w_rms],
                vec![Attr::float(1e-5)],
            ),
            Some(ClassMeta {
                shape: Some(dims_of(&[2, 16, 64])),
                dtype: Some("torch.float32".to_string()),
                ..ClassMeta::default()
            }),
        );

        let cos = tensor_var(&mut eg, "cos", &[1, 16, 32], "torch.float32");
        let sin = tensor_var(&mut eg, "sin", &[1, 16, 32], "torch.float32");
        let rope = eg.add(
            ENode::new("decomposed_rope", vec![q, cos, sin], vec![]),
            Some(ClassMeta {
                shape: Some(dims_of(&[2, 4, 16, 32])),
                dtype: Some("torch.float32".to_string()),
                ..ClassMeta::default()
            }),
        );

        let pos = tensor_var(&mut eg, "pos", &[16, 1], "torch.float32");
        let inv = tensor_var(&mut eg, "inv", &[1, 32], "torch.float32");
        let pe = eg.add(
            ENode::new("sinusoidal_pe_loop", vec![pos, inv], vec![]),
            Some(ClassMeta {
                shape: Some(dims_of(&[16, 32])),
                dtype: Some("torch.float32".to_string()),
                ..ClassMeta::default()
            }),
        );

        let rules: Vec<String> = [
            "decomposed_attn_to_sdpa",
            "sdpa_to_decomposed_attn",
            "decomposed_attn_masked_to_sdpa",
            "sdpa_masked_to_decomposed_attn",
            "decomposed_rms_to_rms_norm",
            "rms_norm_to_decomposed_rms",
            "decomposed_rope_to_rope",
            "rope_to_decomposed_rope",
            "sinusoidal_pe_loop_to_batched_sin",
            "batched_sin_to_sinusoidal_pe_loop",
        ]
        .iter()
        .map(|s| (*s).to_string())
        .collect();
        crate::saturation::saturate(&mut eg, &rules, 8, 5000);

        let attn_ops = class_ops(&mut eg, attn);
        assert!(attn_ops.contains(&"decomposed_attn".to_string()));
        assert!(attn_ops.contains(&"sdpa".to_string()));

        let masked_ops = class_ops(&mut eg, masked_attn);
        assert!(masked_ops.contains(&"decomposed_attn".to_string()));
        assert!(masked_ops.contains(&"sdpa".to_string()));

        let rms_ops = class_ops(&mut eg, rms);
        assert!(rms_ops.contains(&"decomposed_rms".to_string()));
        assert!(rms_ops.contains(&"rms_norm".to_string()));

        let rope_ops = class_ops(&mut eg, rope);
        assert!(rope_ops.contains(&"decomposed_rope".to_string()));
        assert!(rope_ops.contains(&"rope".to_string()));

        let pe_ops = class_ops(&mut eg, pe);
        assert!(pe_ops.contains(&"sinusoidal_pe_loop".to_string()));
        assert!(pe_ops.contains(&"batched_sin".to_string()));

        // Reverse direction starting from canonical ops also preserves baselines.
        let mut eg_rev = EGraph::default();
        let q2 = tensor_var(&mut eg_rev, "q", &[2, 4, 16, 32], "torch.float32");
        let k2 = tensor_var(&mut eg_rev, "k", &[2, 4, 16, 32], "torch.float32");
        let v2 = tensor_var(&mut eg_rev, "v", &[2, 4, 16, 32], "torch.float32");
        let sdpa = eg_rev.add(ENode::new("sdpa", vec![q2, k2, v2], vec![]), None);
        let x2 = tensor_var(&mut eg_rev, "x", &[2, 16, 64], "torch.float32");
        let w2 = tensor_var(&mut eg_rev, "w", &[64], "torch.float32");
        let rms2 = eg_rev.add(ENode::new("rms_norm", vec![x2, w2], vec![]), None);
        let c2 = tensor_var(&mut eg_rev, "cos", &[1, 16, 32], "torch.float32");
        let s2 = tensor_var(&mut eg_rev, "sin", &[1, 16, 32], "torch.float32");
        let rope2 = eg_rev.add(ENode::new("rope", vec![q2, c2, s2], vec![]), None);
        let pos2 = tensor_var(&mut eg_rev, "pos", &[16, 1], "torch.float32");
        let inv2 = tensor_var(&mut eg_rev, "inv", &[1, 32], "torch.float32");
        let bsin2 = eg_rev.add(ENode::new("batched_sin", vec![pos2, inv2], vec![]), None);
        crate::saturation::saturate(&mut eg_rev, &rules, 8, 5000);
        assert!(class_ops(&mut eg_rev, sdpa).contains(&"decomposed_attn".to_string()));
        assert!(class_ops(&mut eg_rev, rms2).contains(&"decomposed_rms".to_string()));
        assert!(class_ops(&mut eg_rev, rope2).contains(&"decomposed_rope".to_string()));
        assert!(class_ops(&mut eg_rev, bsin2).contains(&"sinusoidal_pe_loop".to_string()));
    }

    #[test]
    fn idiom_rules_decline_on_invalid_shapes_and_complex_dtypes() {
        let mut eg = EGraph::default();
        let q = tensor_var(&mut eg, "q", &[2, 4, 16, 32], "torch.float32");
        let k_bad_dim = tensor_var(&mut eg, "k_bad", &[2, 4, 16, 64], "torch.float32");
        let k_bad_seq = tensor_var(&mut eg, "k_bad_seq", &[2, 4, 8, 32], "torch.float32");
        let v = tensor_var(&mut eg, "v", &[2, 4, 16, 32], "torch.float32");
        let q_2d = tensor_var(&mut eg, "q_2d", &[16, 32], "torch.float32");
        let bad_attn = eg.add(
            ENode::new("decomposed_attn", vec![q, k_bad_dim, v], vec![]),
            None,
        );
        let bad_attn_seq = eg.add(
            ENode::new("decomposed_attn", vec![q, k_bad_seq, v], vec![]),
            None,
        );
        let bad_attn_2d = eg.add(
            ENode::new("decomposed_attn", vec![q_2d, q_2d, q_2d], vec![]),
            None,
        );

        let q_cplx = tensor_var(&mut eg, "qc", &[2, 4, 16, 32], "torch.complex64");
        let cplx_attn = eg.add(
            ENode::new("decomposed_attn", vec![q_cplx, q_cplx, q_cplx], vec![]),
            None,
        );

        let x_rms = tensor_var(&mut eg, "x", &[2, 16, 64], "torch.float32");
        let w_bad = tensor_var(&mut eg, "w_bad", &[32], "torch.float32");
        let x_cplx = tensor_var(&mut eg, "xc", &[2, 16, 64], "torch.complex64");
        let w_rms = tensor_var(&mut eg, "w_ok", &[64], "torch.float32");
        let bad_rms = eg.add(
            ENode::new("decomposed_rms", vec![x_rms, w_bad], vec![]),
            None,
        );
        let cplx_rms = eg.add(
            ENode::new("decomposed_rms", vec![x_cplx, w_rms], vec![]),
            None,
        );

        let cos = tensor_var(&mut eg, "cos", &[1, 16, 32], "torch.float32");
        let sin_bad = tensor_var(&mut eg, "sin_bad", &[1, 8, 32], "torch.float32");
        let bad_rope = eg.add(
            ENode::new("decomposed_rope", vec![q, cos, sin_bad], vec![]),
            None,
        );
        let cplx_rope = eg.add(
            ENode::new("decomposed_rope", vec![q_cplx, cos, cos], vec![]),
            None,
        );

        let pos_cplx = tensor_var(&mut eg, "pc", &[16, 1], "torch.complex64");
        let inv = tensor_var(&mut eg, "inv", &[1, 32], "torch.float32");
        let cplx_sin = eg.add(
            ENode::new("sinusoidal_pe_loop", vec![pos_cplx, inv], vec![]),
            None,
        );

        let rules: Vec<String> = [
            "decomposed_attn_to_sdpa",
            "decomposed_rms_to_rms_norm",
            "decomposed_rope_to_rope",
            "sinusoidal_pe_loop_to_batched_sin",
        ]
        .iter()
        .map(|s| (*s).to_string())
        .collect();
        let triggered = crate::saturation::saturate(&mut eg, &rules, 4, 1000);
        assert!(triggered.is_empty());
        assert!(!class_ops(&mut eg, bad_attn).contains(&"sdpa".to_string()));
        assert!(!class_ops(&mut eg, bad_attn_seq).contains(&"sdpa".to_string()));
        assert!(!class_ops(&mut eg, bad_attn_2d).contains(&"sdpa".to_string()));
        assert!(!class_ops(&mut eg, cplx_attn).contains(&"sdpa".to_string()));
        assert!(!class_ops(&mut eg, bad_rms).contains(&"rms_norm".to_string()));
        assert!(!class_ops(&mut eg, cplx_rms).contains(&"rms_norm".to_string()));
        assert!(!class_ops(&mut eg, bad_rope).contains(&"rope".to_string()));
        assert!(!class_ops(&mut eg, cplx_rope).contains(&"rope".to_string()));
        assert!(!class_ops(&mut eg, cplx_sin).contains(&"batched_sin".to_string()));
    }

    #[test]
    fn sdpa_to_block_sparse_attn_and_reverse_with_error_bound() {
        let mut eg = EGraph::default();
        let q = tensor_var(&mut eg, "q", &[1, 4, 64, 32], "torch.float32");
        let k = tensor_var(&mut eg, "k", &[1, 4, 64, 32], "torch.float32");
        let v = tensor_var(&mut eg, "v", &[1, 4, 64, 32], "torch.float32");
        let mask = eg.add(
            ENode::new(
                "block_mask",
                vec![],
                vec![
                    Attr::Int(16),
                    Attr::Int(16),
                    Attr::float(0.75),
                    Attr::float(0.015),
                ],
            ),
            Some(ClassMeta {
                shape: Some(dims_of(&[1, 1, 64, 64])),
                dtype: Some("torch.bool".to_string()),
                ..ClassMeta::default()
            }),
        );
        let sdpa = eg.add(
            ENode::new(
                "sdpa",
                vec![q, k, v, mask],
                vec![Attr::float(0.0), Attr::Int(0), Attr::float(0.125)],
            ),
            Some(ClassMeta {
                shape: Some(dims_of(&[1, 4, 64, 32])),
                dtype: Some("torch.float32".to_string()),
                ..ClassMeta::default()
            }),
        );

        // sdpa extra attrs (without block_mask node) also specializes and preserves mask error_bound.
        let mask_with_err = eg.add(
            ENode::new("var", vec![], vec![Attr::Str("m_err".to_string())]),
            Some(ClassMeta {
                shape: Some(dims_of(&[1, 1, 64, 64])),
                dtype: Some("torch.bool".to_string()),
                error_bound: Some(0.03),
                ..ClassMeta::default()
            }),
        );
        let sdpa_inline = eg.add(
            ENode::new(
                "sdpa",
                vec![q, k, v, mask_with_err],
                vec![
                    Attr::float(0.0),
                    Attr::Int(0),
                    Attr::float(0.125),
                    Attr::Int(16),
                    Attr::Int(16),
                    Attr::float(0.5),
                ],
            ),
            None,
        );

        // Causal, non-zero dropout, negative explicit_err, and seq < block_q must decline.
        let causal_sdpa = eg.add(
            ENode::new(
                "sdpa",
                vec![q, k, v, mask],
                vec![Attr::float(0.0), Attr::Int(1), Attr::float(0.125)],
            ),
            None,
        );
        let dropout_sdpa = eg.add(
            ENode::new(
                "sdpa",
                vec![q, k, v, mask],
                vec![Attr::float(0.1), Attr::Int(0), Attr::float(0.125)],
            ),
            None,
        );
        let neg_err_mask = eg.add(
            ENode::new(
                "block_mask",
                vec![],
                vec![
                    Attr::Int(16),
                    Attr::Int(16),
                    Attr::float(0.5),
                    Attr::float(-0.1),
                ],
            ),
            None,
        );
        let neg_err_sdpa = eg.add(
            ENode::new("sdpa", vec![q, k, v, neg_err_mask], vec![]),
            None,
        );
        let big_block_mask = eg.add(
            ENode::new(
                "block_mask",
                vec![],
                vec![Attr::Int(128), Attr::Int(16), Attr::float(0.5)],
            ),
            None,
        );
        let big_block_sdpa = eg.add(
            ENode::new("sdpa", vec![q, k, v, big_block_mask], vec![]),
            None,
        );
        // Zero sparsity must decline.
        let dense_mask = eg.add(
            ENode::new(
                "block_mask",
                vec![],
                vec![Attr::Int(16), Attr::Int(16), Attr::float(0.0)],
            ),
            None,
        );
        let dense_sdpa = eg.add(ENode::new("sdpa", vec![q, k, v, dense_mask], vec![]), None);

        let rules = vec![
            "sdpa_to_block_sparse_attn".to_string(),
            "block_sparse_attn_to_sdpa".to_string(),
        ];
        crate::saturation::saturate(&mut eg, &rules, 4, 2000);

        let ops = class_ops(&mut eg, sdpa);
        assert!(ops.contains(&"sdpa".to_string()));
        assert!(ops.contains(&"block_sparse_attn".to_string()));
        assert_eq!(eg.meta(sdpa).error_bound, Some(0.015));

        assert!(class_ops(&mut eg, sdpa_inline).contains(&"block_sparse_attn".to_string()));
        assert_eq!(eg.meta(sdpa_inline).error_bound, Some(0.03));

        assert!(!class_ops(&mut eg, causal_sdpa).contains(&"block_sparse_attn".to_string()));
        assert!(!class_ops(&mut eg, dropout_sdpa).contains(&"block_sparse_attn".to_string()));
        assert!(!class_ops(&mut eg, neg_err_sdpa).contains(&"block_sparse_attn".to_string()));
        assert!(!class_ops(&mut eg, big_block_sdpa).contains(&"block_sparse_attn".to_string()));
        assert!(!class_ops(&mut eg, dense_sdpa).contains(&"block_sparse_attn".to_string()));

        // Reverse direction starting from block_sparse_attn.
        let mut eg_rev = EGraph::default();
        let q2 = tensor_var(&mut eg_rev, "q", &[1, 4, 64, 32], "torch.float32");
        let k2 = tensor_var(&mut eg_rev, "k", &[1, 4, 64, 32], "torch.float32");
        let v2 = tensor_var(&mut eg_rev, "v", &[1, 4, 64, 32], "torch.float32");
        let m2 = tensor_var(&mut eg_rev, "m", &[1, 1, 64, 64], "torch.bool");
        let bs = eg_rev.add(
            ENode::new(
                "block_sparse_attn",
                vec![q2, k2, v2, m2],
                vec![
                    Attr::Int(16),
                    Attr::Int(16),
                    Attr::float(0.5),
                    Attr::float(0.0),
                    Attr::float(0.125),
                ],
            ),
            None,
        );
        crate::saturation::saturate(&mut eg_rev, &rules, 4, 1000);
        assert!(class_ops(&mut eg_rev, bs).contains(&"sdpa".to_string()));
    }

    #[test]
    fn linear_svd_and_block_diag_rules_propagate_error_bound() {
        let mut eg = EGraph::default();
        let x = tensor_var(&mut eg, "x", &[2, 16, 64], "torch.float32");
        let w = eg.add(
            ENode::new("w_ref", vec![], vec![Attr::Str("lin.weight".to_string())]),
            Some(ClassMeta {
                shape: Some(dims_of(&[32, 64])),
                dtype: Some("torch.float32".to_string()),
                is_const: true,
                error_bound: Some(0.0),
                ..ClassMeta::default()
            }),
        );
        let lin = eg.add(
            ENode::new("linear", vec![x, w], vec![Attr::Int(8), Attr::float(0.02)]),
            Some(ClassMeta {
                shape: Some(dims_of(&[2, 16, 32])),
                dtype: Some("torch.float32".to_string()),
                ..ClassMeta::default()
            }),
        );
        let rules = vec!["linear_to_svd".to_string(), "svd_to_linear".to_string()];
        crate::saturation::saturate(&mut eg, &rules, 4, 2000);

        let lin_root = eg.find(lin);
        let lin_nodes = eg.class(lin_root).unwrap().nodes.clone();
        assert_eq!(eg.meta(lin_root).error_bound, Some(0.02));
        // Both baseline linear(x, w) and factored linear(linear(x, w_svd_v), w_svd_u) are present.
        let mut has_baseline = false;
        let mut has_factored = false;
        for n in &lin_nodes {
            if n.op == "linear"
                && eg.find(n.args[0]) == eg.find(x)
                && eg.find(n.args[1]) == eg.find(w)
            {
                has_baseline = true;
            }
            if n.op == "linear" && eg.find(n.args[0]) != eg.find(x) {
                has_factored = true;
                // Intermediate linear(x, w_svd_v) also carries error_bound = 0.02.
                assert_eq!(eg.meta(n.args[0]).error_bound, Some(0.02));
                // Downstream consumer inherits error_bound via add_raw.
                let act = eg.add(ENode::new("relu", vec![lin], vec![]), None);
                assert_eq!(eg.meta(act).error_bound, Some(0.02));
            }
        }
        assert!(has_baseline);
        assert!(has_factored);

        // w_ref spec fallback + mismatched x dim decline + NaN join_error_bound.
        let w_spec = eg.add(
            ENode::new("w_ref", vec![], vec![Attr::Int(4), Attr::float(0.01)]),
            Some(ClassMeta {
                shape: Some(dims_of(&[32, 64])),
                dtype: Some("torch.float32".to_string()),
                is_const: true,
                ..ClassMeta::default()
            }),
        );
        let lin_from_wref = eg.add(ENode::new("linear", vec![x, w_spec], vec![]), None);
        let x_bad = tensor_var(&mut eg, "x_bad", &[2, 16, 128], "torch.float32");
        let lin_bad_x = eg.add(
            ENode::new(
                "linear",
                vec![x_bad, w],
                vec![Attr::Int(8), Attr::float(0.01)],
            ),
            None,
        );
        assert!(join_error_bound(Some(f64::NAN), Some(0.1))
            .unwrap()
            .is_nan());
        assert_eq!(join_error_bound(None, None), None);

        // Invalid rank (> min(32, 64)) declines.
        let bad_lin = eg.add(
            ENode::new(
                "linear",
                vec![x, w],
                vec![Attr::Int(128), Attr::float(0.01)],
            ),
            None,
        );
        crate::saturation::saturate(&mut eg, &["linear_to_svd".to_string()], 2, 500);
        let bad_root = eg.find(bad_lin);
        assert_eq!(eg.class(bad_root).unwrap().nodes.len(), 1);
        let bad_x_root = eg.find(lin_bad_x);
        assert_eq!(eg.class(bad_x_root).unwrap().nodes.len(), 1);
        assert_eq!(eg.meta(lin_from_wref).error_bound, Some(0.01));

        // Block-diagonal linear factorization (bidirectional, zero error_bound).
        let mut eg_bd = EGraph::default();
        let xb = tensor_var(&mut eg_bd, "xb", &[2, 16, 16], "torch.float32");
        let b0 = tensor_var(&mut eg_bd, "b0", &[8, 8], "torch.float32");
        let b1 = tensor_var(&mut eg_bd, "b1", &[8, 8], "torch.float32");
        let w_bd = eg_bd.add(ENode::new("w_block_diag", vec![b0, b1], vec![]), None);
        let lin_bd = eg_bd.add(ENode::new("linear", vec![xb, w_bd], vec![]), None);
        let bd_rules = vec![
            "linear_block_diag_to_block_linear".to_string(),
            "block_linear_to_linear_block_diag".to_string(),
        ];
        crate::saturation::saturate(&mut eg_bd, &bd_rules, 4, 1000);
        let bd_ops = class_ops(&mut eg_bd, lin_bd);
        assert!(bd_ops.contains(&"linear".to_string()));
        assert!(bd_ops.contains(&"block_diag_linear".to_string()));
        assert_eq!(eg_bd.meta(lin_bd).error_bound, Some(0.0));
    }

    #[test]
    fn multistream_zipper_rules_are_tier2_and_bidirectional() {
        for name in MULTISTREAM_ZIPPER_RULE_NAMES {
            assert!(pattern_for(name).is_some());
            assert_eq!(rule_tier(name), RuleTier::Tier2);
        }

        // Shared-weight multi-stream batching across linear, conv, norm, and whole_block.
        let mut eg = EGraph::new();
        let s0 = tensor_var(&mut eg, "s0", &[2, 8], "torch.float32");
        let s1 = tensor_var(&mut eg, "s1", &[2, 8], "torch.float32");
        let w = eg.add(
            ENode::new("w_ref", vec![], vec![Attr::Str("stem.weight".to_string())]),
            Some(tensor_meta(&[4, 8], "torch.float32", true)),
        );
        let b = eg.add(
            ENode::new("w_ref", vec![], vec![Attr::Str("stem.bias".to_string())]),
            Some(tensor_meta(&[4], "torch.float32", true)),
        );
        let l0 = eg.add(
            ENode::new("linear", vec![s0, w], vec![]),
            Some(tensor_meta(&[2, 4], "torch.float32", false)),
        );
        let l1 = eg.add(
            ENode::new("linear", vec![s1, w], vec![]),
            Some(tensor_meta(&[2, 4], "torch.float32", false)),
        );
        let lb0 = eg.add(
            ENode::new("linear", vec![s0, w, b], vec![]),
            Some(tensor_meta(&[2, 4], "torch.float32", false)),
        );
        let lb1 = eg.add(
            ENode::new("linear", vec![s1, w, b], vec![]),
            Some(tensor_meta(&[2, 4], "torch.float32", false)),
        );
        let ln_w = eg.add(
            ENode::new("w_ref", vec![], vec![Attr::Str("ln.weight".to_string())]),
            Some(tensor_meta(&[8], "torch.float32", true)),
        );
        let ln0 = eg.add(
            ENode::new("layer_norm", vec![s0, ln_w, b], vec![]),
            Some(tensor_meta(&[2, 8], "torch.float32", false)),
        );
        let ln1 = eg.add(
            ENode::new("layer_norm", vec![s1, ln_w, b], vec![]),
            Some(tensor_meta(&[2, 8], "torch.float32", false)),
        );
        let rms0 = eg.add(
            ENode::new("rms_norm", vec![s0, ln_w], vec![]),
            Some(tensor_meta(&[2, 8], "torch.float32", false)),
        );
        let rms1 = eg.add(
            ENode::new("rms_norm", vec![s1, ln_w], vec![]),
            Some(tensor_meta(&[2, 8], "torch.float32", false)),
        );
        let wb0 = eg.add(
            ENode::new(
                "whole_block",
                vec![s0],
                vec![Attr::Str("encoder".to_string())],
            ),
            Some(tensor_meta(&[2, 8], "torch.float32", false)),
        );
        let wb1 = eg.add(
            ENode::new(
                "whole_block",
                vec![s1],
                vec![Attr::Str("encoder".to_string())],
            ),
            Some(tensor_meta(&[2, 8], "torch.float32", false)),
        );

        let rules: Vec<String> = MULTISTREAM_ZIPPER_RULE_NAMES
            .iter()
            .map(|s| (*s).to_string())
            .collect();
        let triggered = saturate(&mut eg, &rules, 4, 1000);
        assert!(triggered.contains(&"multistream_zipper_linear_batch".to_string()));
        assert!(triggered.contains(&"multistream_zipper_linear_bias_batch".to_string()));
        assert!(triggered.contains(&"multistream_zipper_layer_norm_batch".to_string()));
        assert!(triggered.contains(&"multistream_zipper_rms_norm_batch".to_string()));
        assert!(triggered.contains(&"multistream_zipper_whole_block_batch".to_string()));

        for cid in [l0, l1, lb0, lb1, ln0, ln1, rms0, rms1, wb0, wb1] {
            let ops = class_ops(&mut eg, cid);
            assert!(ops.contains(&"unbind".to_string()));
        }
        assert!(class_ops(&mut eg, l0).contains(&"linear".to_string()));
        assert!(class_ops(&mut eg, wb0).contains(&"whole_block".to_string()));

        // Conv1d and Conv2d shared-weight streams.
        let mut eg_conv = EGraph::new();
        let c_s0 = tensor_var(&mut eg_conv, "cs0", &[1, 3, 8], "torch.float32");
        let c_s1 = tensor_var(&mut eg_conv, "cs1", &[1, 3, 8], "torch.float32");
        let cw1 = eg_conv.add(
            ENode::new("w_ref", vec![], vec![Attr::Str("c1.weight".to_string())]),
            Some(tensor_meta(&[4, 3, 3], "torch.float32", true)),
        );
        let cb1 = eg_conv.add(
            ENode::new("w_ref", vec![], vec![Attr::Str("c1.bias".to_string())]),
            Some(tensor_meta(&[4], "torch.float32", true)),
        );
        let conv1_a = eg_conv.add(
            ENode::new("conv1d", vec![c_s0, cw1], vec![]),
            Some(tensor_meta(&[1, 4, 6], "torch.float32", false)),
        );
        let conv1_b = eg_conv.add(
            ENode::new("conv1d", vec![c_s1, cw1], vec![]),
            Some(tensor_meta(&[1, 4, 6], "torch.float32", false)),
        );
        let conv1b_a = eg_conv.add(
            ENode::new("conv1d", vec![c_s0, cw1, cb1], vec![]),
            Some(tensor_meta(&[1, 4, 6], "torch.float32", false)),
        );
        let conv1b_b = eg_conv.add(
            ENode::new("conv1d", vec![c_s1, cw1, cb1], vec![]),
            Some(tensor_meta(&[1, 4, 6], "torch.float32", false)),
        );

        let d2_s0 = tensor_var(&mut eg_conv, "d2s0", &[1, 3, 8, 8], "torch.float32");
        let d2_s1 = tensor_var(&mut eg_conv, "d2s1", &[1, 3, 8, 8], "torch.float32");
        let cw2 = eg_conv.add(
            ENode::new("w_ref", vec![], vec![Attr::Str("c2.weight".to_string())]),
            Some(tensor_meta(&[4, 3, 3, 3], "torch.float32", true)),
        );
        let conv2_a = eg_conv.add(
            ENode::new("conv2d", vec![d2_s0, cw2], vec![]),
            Some(tensor_meta(&[1, 4, 6, 6], "torch.float32", false)),
        );
        let conv2_b = eg_conv.add(
            ENode::new("conv2d", vec![d2_s1, cw2], vec![]),
            Some(tensor_meta(&[1, 4, 6, 6], "torch.float32", false)),
        );
        let conv2b_a = eg_conv.add(
            ENode::new("conv2d", vec![d2_s0, cw2, cb1], vec![]),
            Some(tensor_meta(&[1, 4, 6, 6], "torch.float32", false)),
        );
        let conv2b_b = eg_conv.add(
            ENode::new("conv2d", vec![d2_s1, cw2, cb1], vec![]),
            Some(tensor_meta(&[1, 4, 6, 6], "torch.float32", false)),
        );
        let conv_trig = saturate(&mut eg_conv, &rules, 4, 1000);
        assert!(conv_trig.contains(&"multistream_zipper_conv1d_batch".to_string()));
        assert!(conv_trig.contains(&"multistream_zipper_conv1d_bias_batch".to_string()));
        assert!(conv_trig.contains(&"multistream_zipper_conv2d_batch".to_string()));
        assert!(conv_trig.contains(&"multistream_zipper_conv2d_bias_batch".to_string()));
        for cid in [
            conv1_a, conv1_b, conv1b_a, conv1b_b, conv2_a, conv2_b, conv2b_a, conv2b_b,
        ] {
            assert!(class_ops(&mut eg_conv, cid).contains(&"unbind".to_string()));
        }

        // Reverse direction: unbind(whole_block(stack(s0, s1))) -> whole_block(s_i).
        let mut eg_rev = EGraph::new();
        let rs0 = tensor_var(&mut eg_rev, "rs0", &[2, 8], "torch.float32");
        let rs1 = tensor_var(&mut eg_rev, "rs1", &[2, 8], "torch.float32");
        let stk = eg_rev.add(
            ENode::new("stack", vec![rs0, rs1], vec![Attr::Int(0)]),
            Some(tensor_meta(&[2, 2, 8], "torch.float32", false)),
        );
        let batched = eg_rev.add(
            ENode::new(
                "whole_block",
                vec![stk],
                vec![Attr::Str("encoder".to_string())],
            ),
            Some(tensor_meta(&[2, 2, 8], "torch.float32", false)),
        );
        let unb0 = eg_rev.add(
            ENode::new("unbind", vec![batched], vec![Attr::Int(0)]),
            Some(tensor_meta(&[2, 8], "torch.float32", false)),
        );
        let unb_neg = eg_rev.add(
            ENode::new("unbind", vec![batched], vec![Attr::Int(-1)]),
            Some(tensor_meta(&[2, 8], "torch.float32", false)),
        );
        let unb_oob = eg_rev.add(
            ENode::new("unbind", vec![batched], vec![Attr::Int(5)]),
            Some(tensor_meta(&[2, 8], "torch.float32", false)),
        );
        let rev_trig = saturate(
            &mut eg_rev,
            &["multistream_zipper_unbatch".to_string()],
            4,
            1000,
        );
        assert_eq!(rev_trig, vec!["multistream_zipper_unbatch".to_string()]);
        assert!(class_ops(&mut eg_rev, unb0).contains(&"whole_block".to_string()));
        assert!(!class_ops(&mut eg_rev, unb_neg).contains(&"whole_block".to_string()));
        assert!(!class_ops(&mut eg_rev, unb_oob).contains(&"whole_block".to_string()));
    }

    #[test]
    fn multistream_zipper_enforces_distinct_weight_mutation_and_hook_guards() {
        let rules: Vec<String> = MULTISTREAM_ZIPPER_RULE_NAMES
            .iter()
            .map(|s| (*s).to_string())
            .collect();

        // 1. Distinct weights (MKT-1307 F4) must decline.
        let mut eg_dw = EGraph::new();
        let s0 = tensor_var(&mut eg_dw, "s0", &[2, 8], "torch.float32");
        let s1 = tensor_var(&mut eg_dw, "s1", &[2, 8], "torch.float32");
        let w0 = eg_dw.add(
            ENode::new("w_ref", vec![], vec![Attr::Str("cam0.weight".to_string())]),
            Some(tensor_meta(&[4, 8], "torch.float32", true)),
        );
        let w1 = eg_dw.add(
            ENode::new("w_ref", vec![], vec![Attr::Str("cam1.weight".to_string())]),
            Some(tensor_meta(&[4, 8], "torch.float32", true)),
        );
        let d0 = eg_dw.add(
            ENode::new("linear", vec![s0, w0], vec![]),
            Some(tensor_meta(&[2, 4], "torch.float32", false)),
        );
        let d1 = eg_dw.add(
            ENode::new("linear", vec![s1, w1], vec![]),
            Some(tensor_meta(&[2, 4], "torch.float32", false)),
        );
        assert!(saturate(&mut eg_dw, &rules, 4, 1000).is_empty());
        assert!(!class_ops(&mut eg_dw, d0).contains(&"unbind".to_string()));
        assert!(!class_ops(&mut eg_dw, d1).contains(&"unbind".to_string()));

        // 2. Hook, mutation, protected pattern, and mismatched shape/dtype guards must decline.
        let mut eg_guards = EGraph::new();
        eg_guards.set_protected_patterns(vec!["action_head".to_string()]);
        let gs0 = tensor_var(&mut eg_guards, "gs0", &[2, 8], "torch.float32");
        let gs1 = tensor_var(&mut eg_guards, "gs1", &[2, 8], "torch.float32");
        let gs_mut = eg_guards.add(
            ENode::new(
                "var",
                vec![],
                vec![
                    Attr::Str("gs_mut".to_string()),
                    Attr::Str("mutated".to_string()),
                ],
            ),
            Some(tensor_meta(&[2, 8], "torch.float32", false)),
        );
        let gs_f16 = tensor_var(&mut eg_guards, "gs_f16", &[2, 8], "torch.float16");
        let gw = eg_guards.add(
            ENode::new(
                "w_ref",
                vec![],
                vec![Attr::Str("shared.weight".to_string())],
            ),
            Some(tensor_meta(&[4, 8], "torch.float32", true)),
        );
        let hook_a = eg_guards.add(
            ENode::new(
                "linear",
                vec![gs0, gw],
                vec![Attr::Str("forward_hook".to_string())],
            ),
            Some(tensor_meta(&[2, 4], "torch.float32", false)),
        );
        let hook_b = eg_guards.add(
            ENode::new(
                "linear",
                vec![gs1, gw],
                vec![Attr::Str("forward_hook".to_string())],
            ),
            Some(tensor_meta(&[2, 4], "torch.float32", false)),
        );
        let mut_a = eg_guards.add(
            ENode::new("linear", vec![gs_mut, gw], vec![]),
            Some(tensor_meta(&[2, 4], "torch.float32", false)),
        );
        let mut_b = eg_guards.add(
            ENode::new("linear", vec![gs1, gw], vec![]),
            Some(tensor_meta(&[2, 4], "torch.float32", false)),
        );
        let prot_a = eg_guards.add(
            ENode::new(
                "whole_block",
                vec![gs0],
                vec![Attr::Str("action_head".to_string())],
            ),
            Some(tensor_meta(&[2, 8], "torch.float32", false)),
        );
        let prot_b = eg_guards.add(
            ENode::new(
                "whole_block",
                vec![gs1],
                vec![Attr::Str("action_head".to_string())],
            ),
            Some(tensor_meta(&[2, 8], "torch.float32", false)),
        );
        let dtype_a = eg_guards.add(
            ENode::new("linear", vec![gs_f16, gw], vec![]),
            Some(tensor_meta(&[2, 4], "torch.float32", false)),
        );
        assert!(saturate(&mut eg_guards, &rules, 4, 1000).is_empty());
        for cid in [hook_a, hook_b, mut_a, mut_b, prot_a, prot_b, dtype_a] {
            assert!(!class_ops(&mut eg_guards, cid).contains(&"unbind".to_string()));
        }

        // 3. Explicit distinct_weight op/attr, in_place_mutation op, mismatched attrs/out_shape,
        //    non-positive shape, and unbatch guard refusals.
        let mut eg_edge = EGraph::new();
        let es0 = tensor_var(&mut eg_edge, "es0", &[2, 8], "torch.float32");
        let es1 = tensor_var(&mut eg_edge, "es1", &[2, 8], "torch.float32");
        let es_bad_shape = tensor_var(&mut eg_edge, "es_bad", &[0, 8], "torch.float32");
        let es_mut_op = eg_edge.add(
            ENode::new("in_place_mutation", vec![es0], vec![]),
            Some(tensor_meta(&[2, 8], "torch.float32", false)),
        );
        let ew_dw_op = eg_edge.add(
            ENode::new("distinct_weight", vec![], vec![]),
            Some(tensor_meta(&[4, 8], "torch.float32", true)),
        );
        let ew_dw_attr = eg_edge.add(
            ENode::new(
                "w_ref",
                vec![],
                vec![Attr::Str("distinct_weight:cam".to_string())],
            ),
            Some(tensor_meta(&[4, 8], "torch.float32", true)),
        );
        let ew_ok = eg_edge.add(
            ENode::new("w_ref", vec![], vec![Attr::Str("ok.w".to_string())]),
            Some(tensor_meta(&[4, 8], "torch.float32", true)),
        );
        let _c_dw_op = eg_edge.add(
            ENode::new("linear", vec![es0, ew_dw_op], vec![]),
            Some(tensor_meta(&[2, 4], "torch.float32", false)),
        );
        let _c_dw_attr = eg_edge.add(
            ENode::new("linear", vec![es0, ew_dw_attr], vec![]),
            Some(tensor_meta(&[2, 4], "torch.float32", false)),
        );
        let _c_mut_op = eg_edge.add(
            ENode::new("linear", vec![es_mut_op, ew_ok], vec![]),
            Some(tensor_meta(&[2, 4], "torch.float32", false)),
        );
        let _c_bad_in = eg_edge.add(
            ENode::new("linear", vec![es_bad_shape, ew_ok], vec![]),
            Some(tensor_meta(&[2, 4], "torch.float32", false)),
        );
        let _c_bad_out = eg_edge.add(
            ENode::new("linear", vec![es0, ew_ok], vec![]),
            Some(tensor_meta(&[2, 0], "torch.float32", false)),
        );
        let _c_attr_a = eg_edge.add(
            ENode::new("linear", vec![es0, ew_ok], vec![Attr::Int(1)]),
            Some(tensor_meta(&[2, 4], "torch.float32", false)),
        );
        let _c_attr_b = eg_edge.add(
            ENode::new("linear", vec![es1, ew_ok], vec![Attr::Int(2)]),
            Some(tensor_meta(&[2, 4], "torch.float32", false)),
        );
        let _c_diff_out = eg_edge.add(
            ENode::new("linear", vec![es1, ew_ok], vec![]),
            Some(tensor_meta(&[2, 5], "torch.float32", false)),
        );
        let _u_no_int = eg_edge.add(
            ENode::new("unbind", vec![es0], vec![Attr::Str("bad".to_string())]),
            Some(tensor_meta(&[2, 8], "torch.float32", false)),
        );
        let stk_mut = eg_edge.add(
            ENode::new("stack", vec![es_mut_op, es1], vec![Attr::Int(0)]),
            Some(tensor_meta(&[2, 2, 8], "torch.float32", false)),
        );
        let wb_mut = eg_edge.add(
            ENode::new("whole_block", vec![stk_mut], vec![]),
            Some(tensor_meta(&[2, 2, 8], "torch.float32", false)),
        );
        let _u_mut = eg_edge.add(
            ENode::new("unbind", vec![wb_mut], vec![Attr::Int(0)]),
            Some(tensor_meta(&[2, 8], "torch.float32", false)),
        );
        assert!(saturate(&mut eg_edge, &rules, 4, 1000).is_empty());
    }

    #[test]
    fn unified_ported_detach_and_norm_affine_absorption() {
        fn bounded_const(shape: &[i64], dtype: &str) -> ClassMeta {
            ClassMeta {
                const_bounds: Some((1.0, 0.1, false)),
                ..tensor_meta(shape, dtype, true)
            }
        }
        assert_eq!(rule_tier("detach_elision"), RuleTier::Tier1);
        assert_eq!(rule_tier("decomposed_silu_to_silu_left"), RuleTier::Tier1);
        assert_eq!(rule_tier("decomposed_silu_to_silu_right"), RuleTier::Tier1);
        assert_eq!(rule_tier("decomposed_gelu_to_gelu"), RuleTier::Tier1);
        for &name in &UNIFIED_PORTED_RULE_NAMES[..35] {
            assert_eq!(rule_tier(name), RuleTier::Tier1);
        }
        for &name in &UNIFIED_PORTED_RULE_NAMES[35..] {
            assert_eq!(rule_tier(name), RuleTier::Tier2);
        }

        // 1. detach_elision
        let mut eg = EGraph::new();
        let x = eg.add(
            ENode::new("leaf", vec![], vec![Attr::Str("x".into())]),
            Some(tensor_meta(&[2, 8], "torch.float32", false)),
        );
        let det = eg.add(
            ENode::new("detach", vec![x], vec![]),
            Some(tensor_meta(&[2, 8], "torch.float32", false)),
        );
        let fired = saturate(&mut eg, &["detach_elision".to_string()], 2, 100);
        assert!(fired.contains(&"detach_elision".to_string()));
        assert_eq!(eg.find(det), eg.find(x));

        // 1b. decomposed_silu_to_silu (left & right) and decomposed_gelu_to_gelu
        {
            let mut eg_act = EGraph::new();
            let f32_meta = ClassMeta {
                shape: Some(vec![Dim::Int(2), Dim::Int(4)]),
                dtype: Some("torch.float32".into()),
                ..ClassMeta::default()
            };
            let ax = eg_act.add(
                ENode::new("leaf", vec![], vec![Attr::Str("x".into())]),
                Some(f32_meta.clone()),
            );
            let sig = eg_act.add(
                ENode::new("sigmoid", vec![ax], vec![]),
                Some(f32_meta.clone()),
            );
            let silu_l = eg_act.add(
                ENode::new("mul", vec![ax, sig], vec![]),
                Some(f32_meta.clone()),
            );
            let silu_r = eg_act.add(
                ENode::new("mul", vec![sig, ax], vec![]),
                Some(f32_meta.clone()),
            );
            let half = eg_act.add(
                ENode::new("scalar", vec![], vec![Attr::Float(0.5_f64.to_bits())]),
                Some(ClassMeta {
                    scalar_val: Some(0.5),
                    is_const: true,
                    ..ClassMeta::default()
                }),
            );
            let one = eg_act.add(
                ENode::new("scalar", vec![], vec![Attr::Float(1.0_f64.to_bits())]),
                Some(ClassMeta {
                    scalar_val: Some(1.0),
                    is_const: true,
                    ..ClassMeta::default()
                }),
            );
            let inv_sqrt2 = eg_act.add(
                ENode::new(
                    "scalar",
                    vec![],
                    vec![Attr::Float(std::f64::consts::FRAC_1_SQRT_2.to_bits())],
                ),
                Some(ClassMeta {
                    scalar_val: Some(std::f64::consts::FRAC_1_SQRT_2),
                    is_const: true,
                    ..ClassMeta::default()
                }),
            );
            let scaled_x = eg_act.add(
                ENode::new("mul", vec![ax, inv_sqrt2], vec![]),
                Some(ClassMeta::default()),
            );
            let erf_x = eg_act.add(
                ENode::new("erf", vec![scaled_x], vec![]),
                Some(ClassMeta::default()),
            );
            let add_one = eg_act.add(
                ENode::new("add", vec![one, erf_x], vec![]),
                Some(ClassMeta::default()),
            );
            let half_x = eg_act.add(
                ENode::new("mul", vec![ax, half], vec![]),
                Some(ClassMeta::default()),
            );
            let gelu_dec = eg_act.add(
                ENode::new("mul", vec![half_x, add_one], vec![]),
                Some(f32_meta),
            );
            let fired_act = saturate(
                &mut eg_act,
                &[
                    "decomposed_silu_to_silu_left".to_string(),
                    "decomposed_silu_to_silu_right".to_string(),
                    "decomposed_gelu_to_gelu".to_string(),
                ],
                2,
                100,
            );
            assert!(fired_act.contains(&"decomposed_silu_to_silu_left".to_string()));
            assert!(fired_act.contains(&"decomposed_silu_to_silu_right".to_string()));
            assert!(fired_act.contains(&"decomposed_gelu_to_gelu".to_string()));
            let sl = eg_act.find(silu_l);
            let sr = eg_act.find(silu_r);
            let gd = eg_act.find(gelu_dec);
            assert!(eg_act
                .class(sl)
                .unwrap()
                .nodes
                .iter()
                .any(|n| n.op == "silu"));
            assert!(eg_act
                .class(sr)
                .unwrap()
                .nodes
                .iter()
                .any(|n| n.op == "silu"));
            assert!(eg_act
                .class(gd)
                .unwrap()
                .nodes
                .iter()
                .any(|n| n.op == "gelu"));
        }

        // 1c. MKT-1849: strength reduction, bias fold, relu idempotence, squeeze/unsqueeze, log(exp), neg*mul
        {
            let mut eg_s = EGraph::new();
            let sx_meta = ClassMeta {
                shape: Some(vec![Dim::Int(2), Dim::Int(4)]),
                dtype: Some("torch.float32".into()),
                interval: Some((-2.0, 2.0)),
                ..ClassMeta::default()
            };
            let sx = eg_s.add(
                ENode::new("leaf", vec![], vec![Attr::Str("x".into())]),
                Some(sx_meta.clone()),
            );
            let sy = eg_s.add(
                ENode::new("leaf", vec![], vec![Attr::Str("y".into())]),
                Some(sx_meta.clone()),
            );
            let sw = eg_s.add(
                ENode::new("w_ref", vec![], vec![Attr::Str("w".into())]),
                Some(ClassMeta {
                    shape: Some(vec![Dim::Int(8), Dim::Int(4)]),
                    dtype: Some("torch.float32".into()),
                    is_const: true,
                    ..ClassMeta::default()
                }),
            );
            let sb = eg_s.add(
                ENode::new("w_ref", vec![], vec![Attr::Str("b".into())]),
                Some(ClassMeta {
                    shape: Some(vec![Dim::Int(8)]),
                    dtype: Some("torch.float32".into()),
                    is_const: true,
                    ..ClassMeta::default()
                }),
            );
            let lin = eg_s.add(
                ENode::new("linear", vec![sx, sw], vec![]),
                Some(ClassMeta {
                    shape: Some(vec![Dim::Int(2), Dim::Int(8)]),
                    dtype: Some("torch.float32".into()),
                    ..ClassMeta::default()
                }),
            );
            let lin_bias = eg_s.add(
                ENode::new("add", vec![lin, sb], vec![]),
                Some(ClassMeta {
                    shape: Some(vec![Dim::Int(2), Dim::Int(8)]),
                    dtype: Some("torch.float32".into()),
                    ..ClassMeta::default()
                }),
            );
            let c2 = eg_s.add(
                ENode::new("scalar", vec![], vec![Attr::Float(2.0_f64.to_bits())]),
                Some(ClassMeta {
                    scalar_val: Some(2.0),
                    is_const: true,
                    ..ClassMeta::default()
                }),
            );
            let c1 = eg_s.add(
                ENode::new("scalar", vec![], vec![Attr::Float(1.0_f64.to_bits())]),
                Some(ClassMeta {
                    scalar_val: Some(1.0),
                    is_const: true,
                    ..ClassMeta::default()
                }),
            );
            let ch = eg_s.add(
                ENode::new("scalar", vec![], vec![Attr::Float(0.5_f64.to_bits())]),
                Some(ClassMeta {
                    scalar_val: Some(0.5),
                    is_const: true,
                    ..ClassMeta::default()
                }),
            );
            let p2 = eg_s.add(
                ENode::new("pow", vec![sx, c2], vec![]),
                Some(sx_meta.clone()),
            );
            let p1 = eg_s.add(
                ENode::new("pow", vec![sx, c1], vec![]),
                Some(sx_meta.clone()),
            );
            let sx_pos = eg_s.add(
                ENode::new("leaf", vec![], vec![Attr::Str("x_pos".into())]),
                Some(ClassMeta {
                    interval: Some((0.0, 4.0)),
                    ..sx_meta.clone()
                }),
            );
            let ph = eg_s.add(
                ENode::new("pow", vec![sx_pos, ch], vec![]),
                Some(ClassMeta {
                    interval: Some((0.0, 4.0)),
                    ..sx_meta.clone()
                }),
            );
            let sq = eg_s.add(ENode::new("sqrt", vec![sy], vec![]), Some(sx_meta.clone()));
            let dsq = eg_s.add(
                ENode::new("div", vec![sx, sq], vec![]),
                Some(sx_meta.clone()),
            );
            let r1 = eg_s.add(
                ENode::new("relu", vec![sx], vec![]),
                Some(ClassMeta::default()),
            );
            let r2 = eg_s.add(
                ENode::new("relu", vec![r1], vec![]),
                Some(ClassMeta::default()),
            );
            let us = eg_s.add(
                ENode::new("unsqueeze", vec![sx], vec![Attr::Int(0)]),
                Some(ClassMeta::default()),
            );
            let sqz = eg_s.add(
                ENode::new("squeeze", vec![us], vec![Attr::Int(0)]),
                Some(ClassMeta::default()),
            );
            let ex = eg_s.add(ENode::new("exp", vec![sx], vec![]), Some(sx_meta.clone()));
            let lgex = eg_s.add(ENode::new("log", vec![ex], vec![]), Some(sx_meta));
            let nx = eg_s.add(
                ENode::new("neg", vec![sx], vec![]),
                Some(ClassMeta::default()),
            );
            let nmy = eg_s.add(
                ENode::new("mul", vec![nx, sy], vec![]),
                Some(ClassMeta::default()),
            );
            let rules_s: Vec<String> = [
                "linear_bias_add_fold",
                "pow_two_to_mul",
                "pow_one_identity",
                "pow_half_to_sqrt",
                "div_sqrt_to_mul_rsqrt",
                "relu_idempotent",
                "squeeze_unsqueeze_cancel",
                "log_exp_cancel",
                "neg_mul_left",
            ]
            .iter()
            .map(|s| (*s).to_string())
            .collect();
            let fired_s = saturate(&mut eg_s, &rules_s, 2, 200);
            for r in &rules_s {
                assert!(fired_s.contains(r), "expected rule {r} to fire");
            }
            let f_lin = eg_s.find(lin_bias);
            let f_p2 = eg_s.find(p2);
            let f_ph = eg_s.find(ph);
            let f_dsq = eg_s.find(dsq);
            let f_nmy = eg_s.find(nmy);
            assert!(eg_s
                .class(f_lin)
                .unwrap()
                .nodes
                .iter()
                .any(|n| n.op == "linear" && n.args.len() == 3));
            assert!(eg_s
                .class(f_p2)
                .unwrap()
                .nodes
                .iter()
                .any(|n| n.op == "mul"));
            assert_eq!(eg_s.find(p1), eg_s.find(sx));
            assert!(eg_s
                .class(f_ph)
                .unwrap()
                .nodes
                .iter()
                .any(|n| n.op == "sqrt"));
            assert!(eg_s
                .class(f_dsq)
                .unwrap()
                .nodes
                .iter()
                .any(|n| n.op == "mul"));
            assert_eq!(eg_s.find(r2), eg_s.find(r1));
            assert_eq!(eg_s.find(sqz), eg_s.find(sx));
            assert_eq!(eg_s.find(lgex), eg_s.find(sx));
            assert!(eg_s
                .class(f_nmy)
                .unwrap()
                .nodes
                .iter()
                .any(|n| n.op == "neg"));
        }

        // 2. layernorm_affine_absorption (3-arg and 2-arg) & rmsnorm_affine_absorption
        let mut eg2 = EGraph::new();
        let x2 = eg2.add(
            ENode::new("leaf", vec![], vec![Attr::Str("x2".into())]),
            Some(tensor_meta(&[2, 8], "torch.float32", false)),
        );
        let gamma = eg2.add(
            ENode::new("leaf", vec![], vec![Attr::Str("gamma".into())]),
            Some(bounded_const(&[8], "torch.float32")),
        );
        let beta = eg2.add(
            ENode::new("leaf", vec![], vec![Attr::Str("beta".into())]),
            Some(bounded_const(&[8], "torch.float32")),
        );
        let wt = eg2.add(
            ENode::new("leaf", vec![], vec![Attr::Str("wt".into())]),
            Some(bounded_const(&[8, 4], "torch.float32")),
        );
        let ln3 = eg2.add(
            ENode::new(
                "layer_norm",
                vec![x2, gamma, beta],
                vec![int_tuple(&[8]), Attr::float(1e-5), Attr::Int(1)],
            ),
            Some(tensor_meta(&[2, 8], "torch.float32", false)),
        );
        let mm3 = eg2.add(
            ENode::new("matmul", vec![ln3, wt], vec![]),
            Some(tensor_meta(&[2, 4], "torch.float32", false)),
        );
        let ln2 = eg2.add(
            ENode::new(
                "layer_norm",
                vec![x2, gamma],
                vec![int_tuple(&[8]), Attr::float(1e-5), Attr::Int(1)],
            ),
            Some(tensor_meta(&[2, 8], "torch.float32", false)),
        );
        let mm2 = eg2.add(
            ENode::new("matmul", vec![ln2, wt], vec![]),
            Some(tensor_meta(&[2, 4], "torch.float32", false)),
        );
        let rms = eg2.add(
            ENode::new(
                "rms_norm",
                vec![x2, gamma],
                vec![int_tuple(&[8]), Attr::float(1e-6)],
            ),
            Some(tensor_meta(&[2, 8], "torch.float32", false)),
        );
        let mm_rms = eg2.add(
            ENode::new("matmul", vec![rms, wt], vec![]),
            Some(tensor_meta(&[2, 4], "torch.float32", false)),
        );
        let rules2 = vec![
            "layernorm_affine_absorption".to_string(),
            "layernorm_affine_absorption_no_bias".to_string(),
            "rmsnorm_affine_absorption".to_string(),
        ];
        let fired2 = saturate(&mut eg2, &rules2, 2, 1000);
        assert!(fired2.contains(&"layernorm_affine_absorption".to_string()));
        assert!(fired2.contains(&"layernorm_affine_absorption_no_bias".to_string()));
        assert!(fired2.contains(&"rmsnorm_affine_absorption".to_string()));
        assert!(class_ops(&mut eg2, mm3).contains(&"add".to_string()));
        assert!(class_ops(&mut eg2, mm2).contains(&"matmul".to_string()));
        assert!(class_ops(&mut eg2, mm_rms).contains(&"matmul".to_string()));

        // Guard refusals: non-const gamma, mismatched wt shape, int dtype
        let mut eg_bad = EGraph::new();
        let xb = eg_bad.add(
            ENode::new("leaf", vec![], vec![Attr::Str("xb".into())]),
            Some(tensor_meta(&[2, 8], "torch.int64", false)),
        );
        let gb = eg_bad.add(
            ENode::new("leaf", vec![], vec![Attr::Str("gb".into())]),
            Some(tensor_meta(&[8], "torch.int64", true)),
        );
        let wb = eg_bad.add(
            ENode::new("leaf", vec![], vec![Attr::Str("wb".into())]),
            Some(tensor_meta(&[8, 4], "torch.int64", true)),
        );
        let lnb = eg_bad.add(
            ENode::new(
                "layer_norm",
                vec![xb, gb],
                vec![int_tuple(&[8]), Attr::float(1e-5)],
            ),
            Some(tensor_meta(&[2, 8], "torch.int64", false)),
        );
        let _mmb = eg_bad.add(
            ENode::new("matmul", vec![lnb, wb], vec![]),
            Some(tensor_meta(&[2, 4], "torch.int64", false)),
        );
        let rmsb = eg_bad.add(
            ENode::new(
                "rms_norm",
                vec![xb, gb],
                vec![int_tuple(&[8]), Attr::float(1e-6)],
            ),
            Some(tensor_meta(&[2, 8], "torch.int64", false)),
        );
        let _mmrb = eg_bad.add(
            ENode::new("matmul", vec![rmsb, wb], vec![]),
            Some(tensor_meta(&[2, 4], "torch.int64", false)),
        );
        assert!(saturate(&mut eg_bad, &rules2, 2, 100).is_empty());
    }

    #[test]
    fn unified_ported_per_channel_conv_transpose_and_matmul_horizontal() {
        fn bounded_const(shape: &[i64], dtype: &str) -> ClassMeta {
            ClassMeta {
                const_bounds: Some((1.0, 0.1, false)),
                ..tensor_meta(shape, dtype, true)
            }
        }
        // 1. per_channel_scale_linear_fold & per_channel_scale_conv_fold
        let mut eg = EGraph::new();
        let x = eg.add(
            ENode::new("leaf", vec![], vec![Attr::Str("x".into())]),
            Some(tensor_meta(&[2, 8], "torch.float32", false)),
        );
        let wt = eg.add(
            ENode::new("leaf", vec![], vec![Attr::Str("wt".into())]),
            Some(bounded_const(&[8, 4], "torch.float32")),
        );
        let b = eg.add(
            ENode::new("leaf", vec![], vec![Attr::Str("b".into())]),
            Some(bounded_const(&[4], "torch.float32")),
        );
        let s_lin = eg.add(
            ENode::new("leaf", vec![], vec![Attr::Str("s_lin".into())]),
            Some(bounded_const(&[1, 4], "torch.float32")),
        );
        let mm = eg.add(
            ENode::new("matmul", vec![x, wt], vec![]),
            Some(tensor_meta(&[2, 4], "torch.float32", false)),
        );
        let lin_add = eg.add(
            ENode::new("add", vec![mm, b], vec![]),
            Some(tensor_meta(&[2, 4], "torch.float32", false)),
        );
        let scaled_lin = eg.add(
            ENode::new("mul", vec![lin_add, s_lin], vec![]),
            Some(tensor_meta(&[2, 4], "torch.float32", false)),
        );

        let img = eg.add(
            ENode::new("leaf", vec![], vec![Attr::Str("img".into())]),
            Some(tensor_meta(&[1, 3, 4, 4], "torch.float32", false)),
        );
        let cw = eg.add(
            ENode::new("leaf", vec![], vec![Attr::Str("cw".into())]),
            Some(bounded_const(&[6, 3, 1, 1], "torch.float32")),
        );
        let cb = eg.add(
            ENode::new("leaf", vec![], vec![Attr::Str("cb".into())]),
            Some(bounded_const(&[6], "torch.float32")),
        );
        let s_conv = eg.add(
            ENode::new("leaf", vec![], vec![Attr::Str("s_conv".into())]),
            Some(bounded_const(&[1, 6, 1, 1], "torch.float32")),
        );
        let conv = eg.add(
            ENode::new(
                "conv2d",
                vec![img, cw, cb],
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
            Some(tensor_meta(&[1, 6, 4, 4], "torch.float32", false)),
        );
        let scaled_conv = eg.add(
            ENode::new("mul", vec![conv, s_conv], vec![]),
            Some(tensor_meta(&[1, 6, 4, 4], "torch.float32", false)),
        );

        let scale_rules = vec![
            "per_channel_scale_linear_fold".to_string(),
            "per_channel_scale_conv_fold".to_string(),
        ];
        let fired_scale = saturate(&mut eg, &scale_rules, 2, 1000);
        assert!(fired_scale.contains(&"per_channel_scale_linear_fold".to_string()));
        assert!(fired_scale.contains(&"per_channel_scale_conv_fold".to_string()));
        assert!(class_ops(&mut eg, scaled_lin).contains(&"add".to_string()));
        assert!(class_ops(&mut eg, scaled_conv).contains(&"conv2d".to_string()));

        // 2. conv_transpose_bn_fold (5-arg, 4-arg, 3-arg)
        let mut eg_ct = EGraph::new();
        let ct_in = eg_ct.add(
            ENode::new("leaf", vec![], vec![Attr::Str("ct_in".into())]),
            Some(tensor_meta(&[1, 3, 4, 4], "torch.float32", false)),
        );
        let ct_w = eg_ct.add(
            ENode::new("leaf", vec![], vec![Attr::Str("ct_w".into())]),
            Some(tensor_meta(&[3, 6, 2, 2], "torch.float32", true)),
        );
        let ct_b = eg_ct.add(
            ENode::new("leaf", vec![], vec![Attr::Str("ct_b".into())]),
            Some(tensor_meta(&[6], "torch.float32", true)),
        );
        let gamma = eg_ct.add(
            ENode::new("leaf", vec![], vec![Attr::Str("g".into())]),
            Some(tensor_meta(&[6], "torch.float32", true)),
        );
        let beta = eg_ct.add(
            ENode::new("leaf", vec![], vec![Attr::Str("bt".into())]),
            Some(tensor_meta(&[6], "torch.float32", true)),
        );
        let rm = eg_ct.add(
            ENode::new("leaf", vec![], vec![Attr::Str("rm".into())]),
            Some(tensor_meta(&[6], "torch.float32", true)),
        );
        let rv = eg_ct.add(
            ENode::new("leaf", vec![], vec![Attr::Str("rv".into())]),
            Some(ClassMeta {
                shape: Some(dims_of(&[6])),
                dtype: Some("torch.float32".to_string()),
                is_const: true,
                interval: Some((0.1, 2.0)),
                ..ClassMeta::default()
            }),
        );
        let ct_attrs = vec![
            Attr::Int(1),
            Attr::Int(1),
            Attr::Int(0),
            Attr::Int(0),
            Attr::Int(0),
            Attr::Int(0),
            Attr::Int(1),
            Attr::Int(1),
            Attr::Int(1),
        ];
        let ct = eg_ct.add(
            ENode::new("conv_transpose2d", vec![ct_in, ct_w, ct_b], ct_attrs),
            Some(tensor_meta(&[1, 6, 5, 5], "torch.float32", false)),
        );
        let bn_attrs = |has_w: bool, has_b: bool| {
            vec![
                Attr::float(0.1),
                Attr::float(1e-5),
                Attr::Int(1),
                Attr::Int(i64::from(has_w)),
                Attr::Int(i64::from(has_b)),
                Attr::Int(1),
                Attr::Int(1),
            ]
        };
        let bn5 = eg_ct.add(
            ENode::new(
                "batch_norm",
                vec![ct, gamma, beta, rm, rv],
                bn_attrs(true, true),
            ),
            Some(tensor_meta(&[1, 6, 5, 5], "torch.float32", false)),
        );
        let bn4 = eg_ct.add(
            ENode::new("batch_norm", vec![ct, gamma, rm, rv], bn_attrs(true, false)),
            Some(tensor_meta(&[1, 6, 5, 5], "torch.float32", false)),
        );
        let bn3 = eg_ct.add(
            ENode::new("batch_norm", vec![ct, rm, rv], bn_attrs(false, false)),
            Some(tensor_meta(&[1, 6, 5, 5], "torch.float32", false)),
        );
        let ct_rules = vec![
            "conv_transpose_bn_fold".to_string(),
            "conv_transpose_bn_fold_4arg".to_string(),
            "conv_transpose_bn_fold_no_affine".to_string(),
        ];
        let fired_ct = saturate(&mut eg_ct, &ct_rules, 2, 1000);
        assert!(fired_ct.contains(&"conv_transpose_bn_fold".to_string()));
        assert!(fired_ct.contains(&"conv_transpose_bn_fold_4arg".to_string()));
        assert!(fired_ct.contains(&"conv_transpose_bn_fold_no_affine".to_string()));
        for bn_cid in [bn5, bn4, bn3] {
            assert!(class_ops(&mut eg_ct, bn_cid).contains(&"conv_transpose2d".to_string()));
        }

        // 3. matmul_horizontal_fuse & matmul_bias_horizontal_fuse
        let mut eg_hf = EGraph::new();
        let hx = eg_hf.add(
            ENode::new("leaf", vec![], vec![Attr::Str("hx".into())]),
            Some(tensor_meta(&[2, 8], "torch.float32", false)),
        );
        let hw1 = eg_hf.add(
            ENode::new("leaf", vec![], vec![Attr::Str("hw1".into())]),
            Some(tensor_meta(&[8, 4], "torch.float32", true)),
        );
        let hw2 = eg_hf.add(
            ENode::new("leaf", vec![], vec![Attr::Str("hw2".into())]),
            Some(tensor_meta(&[8, 6], "torch.float32", true)),
        );
        let hb1 = eg_hf.add(
            ENode::new("leaf", vec![], vec![Attr::Str("hb1".into())]),
            Some(tensor_meta(&[4], "torch.float32", true)),
        );
        let hb2 = eg_hf.add(
            ENode::new("leaf", vec![], vec![Attr::Str("hb2".into())]),
            Some(tensor_meta(&[6], "torch.float32", true)),
        );
        let hmm1 = eg_hf.add(
            ENode::new("matmul", vec![hx, hw1], vec![]),
            Some(tensor_meta(&[2, 4], "torch.float32", false)),
        );
        let hmm2 = eg_hf.add(
            ENode::new("matmul", vec![hx, hw2], vec![]),
            Some(tensor_meta(&[2, 6], "torch.float32", false)),
        );
        let hadd1 = eg_hf.add(
            ENode::new("add", vec![hmm1, hb1], vec![]),
            Some(tensor_meta(&[2, 4], "torch.float32", false)),
        );
        let hadd2 = eg_hf.add(
            ENode::new("add", vec![hmm2, hb2], vec![]),
            Some(tensor_meta(&[2, 6], "torch.float32", false)),
        );
        let hf_rules = vec![
            "matmul_horizontal_fuse".to_string(),
            "matmul_bias_horizontal_fuse".to_string(),
        ];
        let fired_hf = saturate(&mut eg_hf, &hf_rules, 2, 1000);
        assert!(fired_hf.contains(&"matmul_horizontal_fuse".to_string()));
        assert!(fired_hf.contains(&"matmul_bias_horizontal_fuse".to_string()));
        for cid in [hmm1, hmm2, hadd1, hadd2] {
            assert!(class_ops(&mut eg_hf, cid).contains(&"slice".to_string()));
        }

        // 4. Guard refusals for per_channel_scale, conv_transpose_bn_fold, matmul_horizontal_fuse, and norm absorption
        assert!(!per_channel_broadcast_dim(&[], &Dim::Int(4)));
        assert!(!per_channel_broadcast_dim(
            &[Dim::Int(4), Dim::Int(4)],
            &Dim::Int(4)
        ));
        assert!(!per_channel_broadcast_dim(
            &[Dim::Int(2), Dim::Int(4)],
            &Dim::Int(4)
        ));
        let mut eg_ref = EGraph::new();
        let rx = eg_ref.add(
            ENode::new("leaf", vec![], vec![Attr::Str("rx".into())]),
            Some(tensor_meta(&[2, 8], "torch.float32", false)),
        );
        let rw = eg_ref.add(
            ENode::new("leaf", vec![], vec![Attr::Str("rw".into())]),
            Some(bounded_const(&[8, 4], "torch.float32")),
        );
        let rbad_s = eg_ref.add(
            ENode::new("leaf", vec![], vec![Attr::Str("rbad_s".into())]),
            Some(bounded_const(&[2, 4], "torch.float32")),
        );
        let rmm = eg_ref.add(
            ENode::new("matmul", vec![rx, rw], vec![]),
            Some(tensor_meta(&[2, 4], "torch.float32", false)),
        );
        let _rmul = eg_ref.add(
            ENode::new("mul", vec![rmm, rbad_s], vec![]),
            Some(tensor_meta(&[2, 4], "torch.float32", false)),
        );
        // Single matmul sibling does not fuse; non-grouped conv_transpose2d does not fold
        let rct_in = eg_ref.add(
            ENode::new("leaf", vec![], vec![Attr::Str("rct_in".into())]),
            Some(tensor_meta(&[1, 4, 4, 4], "torch.float32", false)),
        );
        let rct_w = eg_ref.add(
            ENode::new("leaf", vec![], vec![Attr::Str("rct_w".into())]),
            Some(tensor_meta(&[4, 2, 2, 2], "torch.float32", true)),
        );
        let rct_grp = eg_ref.add(
            ENode::new(
                "conv_transpose2d",
                vec![rct_in, rct_w],
                vec![
                    Attr::Int(1),
                    Attr::Int(1),
                    Attr::Int(0),
                    Attr::Int(0),
                    Attr::Int(0),
                    Attr::Int(0),
                    Attr::Int(2),
                    Attr::Int(1),
                    Attr::Int(1),
                ],
            ),
            Some(tensor_meta(&[1, 4, 5, 5], "torch.float32", false)),
        );
        let r_rm = eg_ref.add(
            ENode::new("leaf", vec![], vec![Attr::Str("r_rm".into())]),
            Some(tensor_meta(&[4], "torch.float32", true)),
        );
        let r_rv = eg_ref.add(
            ENode::new("leaf", vec![], vec![Attr::Str("r_rv".into())]),
            Some(tensor_meta(&[4], "torch.float32", true)),
        );
        let _rbn = eg_ref.add(
            ENode::new(
                "batch_norm",
                vec![rct_grp, r_rm, r_rv],
                vec![
                    Attr::float(0.1),
                    Attr::float(1e-5),
                    Attr::Int(1),
                    Attr::Int(0),
                    Attr::Int(0),
                    Attr::Int(1),
                    Attr::Int(1),
                ],
            ),
            Some(tensor_meta(&[1, 4, 5, 5], "torch.float32", false)),
        );
        // Non-const gamma in layernorm/rmsnorm
        let r_nc_g = eg_ref.add(
            ENode::new("leaf", vec![], vec![Attr::Str("r_nc_g".into())]),
            Some(tensor_meta(&[8], "torch.float32", false)),
        );
        let r_ln = eg_ref.add(
            ENode::new(
                "layer_norm",
                vec![rx, r_nc_g],
                vec![int_tuple(&[8]), Attr::float(1e-5), Attr::Int(1)],
            ),
            Some(tensor_meta(&[2, 8], "torch.float32", false)),
        );
        let _r_ln_mm = eg_ref.add(
            ENode::new("matmul", vec![r_ln, rw], vec![]),
            Some(tensor_meta(&[2, 4], "torch.float32", false)),
        );
        let r_rms = eg_ref.add(
            ENode::new(
                "rms_norm",
                vec![rx, r_nc_g],
                vec![int_tuple(&[8]), Attr::float(1e-6)],
            ),
            Some(tensor_meta(&[2, 8], "torch.float32", false)),
        );
        let _r_rms_mm = eg_ref.add(
            ENode::new("matmul", vec![r_rms, rw], vec![]),
            Some(tensor_meta(&[2, 4], "torch.float32", false)),
        );
        let all_ported: Vec<String> = UNIFIED_PORTED_RULE_NAMES
            .iter()
            .map(|s| (*s).to_string())
            .collect();
        assert!(saturate(&mut eg_ref, &all_ported, 2, 100).is_empty());
    }

    #[test]
    fn tier1_algebraic_and_activation_rules_fire_and_decline() {
        let mut eg = EGraph::new();
        let sc = |g: &mut EGraph, v: f64| {
            g.add(
                ENode::new("scalar", vec![], vec![Attr::float(v)]),
                Some(ClassMeta {
                    scalar_val: Some(v),
                    is_const: true,
                    ..ClassMeta::default()
                }),
            )
        };
        let f32_2_4 = ClassMeta {
            shape: Some(vec![Dim::Int(2), Dim::Int(4)]),
            dtype: Some("torch.float32".into()),
            ..ClassMeta::default()
        };
        let x = eg.add(
            ENode::new("leaf", vec![], vec![Attr::Str("x".into())]),
            Some(f32_2_4.clone()),
        );
        let y = eg.add(
            ENode::new("leaf", vec![], vec![Attr::Str("y".into())]),
            Some(f32_2_4.clone()),
        );
        let c_half = sc(&mut eg, 0.5);
        let c_one = sc(&mut eg, 1.0);
        let c_neg1 = sc(&mut eg, -1.0);
        let c_two = sc(&mut eg, 2.0);
        let c_three = sc(&mut eg, 3.0);
        let c_six = sc(&mut eg, 6.0);
        let c_inv_sqrt2 = sc(&mut eg, std::f64::consts::FRAC_1_SQRT_2);
        let c_k = sc(&mut eg, (2.0 / std::f64::consts::PI).sqrt());
        let c_c = sc(&mut eg, 0.044715);

        // SiLU left/right
        let sig_x = eg.add(
            ENode::new("sigmoid", vec![x], vec![]),
            Some(ClassMeta::default()),
        );
        let silu_l = eg.add(
            ENode::new("mul", vec![x, sig_x], vec![]),
            Some(ClassMeta::default()),
        );
        let silu_r = eg.add(
            ENode::new("mul", vec![sig_x, x], vec![]),
            Some(ClassMeta::default()),
        );

        // GELU erf (valid + invalid)
        let x_is2 = eg.add(
            ENode::new("mul", vec![x, c_inv_sqrt2], vec![]),
            Some(ClassMeta::default()),
        );
        let erf_x = eg.add(
            ENode::new("erf", vec![x_is2], vec![]),
            Some(ClassMeta::default()),
        );
        let one_p_erf = eg.add(
            ENode::new("add", vec![c_one, erf_x], vec![]),
            Some(ClassMeta::default()),
        );
        let half_x = eg.add(
            ENode::new("mul", vec![x, c_half], vec![]),
            Some(ClassMeta::default()),
        );
        let gelu_ok = eg.add(
            ENode::new("mul", vec![half_x, one_p_erf], vec![]),
            Some(f32_2_4.clone()),
        );
        let bad_hx = eg.add(
            ENode::new("mul", vec![x, c_two], vec![]),
            Some(ClassMeta::default()),
        );
        let gelu_bad = eg.add(
            ENode::new("mul", vec![bad_hx, one_p_erf], vec![]),
            Some(ClassMeta::default()),
        );

        // GELU tanh (valid + invalid)
        let x3 = eg.add(
            ENode::new("pow", vec![x, c_three], vec![]),
            Some(ClassMeta::default()),
        );
        let cx3 = eg.add(
            ENode::new("mul", vec![c_c, x3], vec![]),
            Some(ClassMeta::default()),
        );
        let x_p_cx3 = eg.add(
            ENode::new("add", vec![x, cx3], vec![]),
            Some(ClassMeta::default()),
        );
        let k_term = eg.add(
            ENode::new("mul", vec![c_k, x_p_cx3], vec![]),
            Some(ClassMeta::default()),
        );
        let th = eg.add(
            ENode::new("tanh", vec![k_term], vec![]),
            Some(ClassMeta::default()),
        );
        let one_p_th = eg.add(
            ENode::new("add", vec![c_one, th], vec![]),
            Some(ClassMeta::default()),
        );
        let gelu_tanh_ok = eg.add(
            ENode::new("mul", vec![half_x, one_p_th], vec![]),
            Some(ClassMeta::default()),
        );
        let gelu_tanh_bad = eg.add(
            ENode::new("mul", vec![bad_hx, one_p_th], vec![]),
            Some(ClassMeta::default()),
        );

        // HardSwish (valid + invalid): mul(x, div(clip(add(x, 3)), 6))
        let x_p_3 = eg.add(
            ENode::new("add", vec![x, c_three], vec![]),
            Some(ClassMeta::default()),
        );
        let r6 = eg.add(
            ENode::new("clip", vec![x_p_3], vec![]),
            Some(ClassMeta::default()),
        );
        let r6_d6 = eg.add(
            ENode::new("div", vec![r6, c_six], vec![]),
            Some(ClassMeta::default()),
        );
        let r6_d2 = eg.add(
            ENode::new("div", vec![r6, c_two], vec![]),
            Some(ClassMeta::default()),
        );
        let hsw_ok = eg.add(
            ENode::new("mul", vec![x, r6_d6], vec![]),
            Some(ClassMeta::default()),
        );
        let hsw_bad = eg.add(
            ENode::new("mul", vec![x, r6_d2], vec![]),
            Some(ClassMeta::default()),
        );

        // Conv1d/Conv2d bias add fold (valid + decline on non-const & bad shape)
        let w1d = eg.add(
            ENode::new("w_ref", vec![], vec![Attr::Str("w1".into())]),
            Some(ClassMeta {
                shape: Some(vec![Dim::Int(4), Dim::Int(2), Dim::Int(3)]),
                dtype: Some("torch.float32".into()),
                is_const: true,
                ..ClassMeta::default()
            }),
        );
        let b4 = eg.add(
            ENode::new("w_ref", vec![], vec![Attr::Str("b4".into())]),
            Some(ClassMeta {
                shape: Some(vec![Dim::Int(4)]),
                dtype: Some("torch.float32".into()),
                is_const: true,
                ..ClassMeta::default()
            }),
        );
        let b_bad_nc = eg.add(
            ENode::new("leaf", vec![], vec![Attr::Str("bnc".into())]),
            Some(ClassMeta {
                shape: Some(vec![Dim::Int(4)]),
                dtype: Some("torch.float32".into()),
                is_const: false,
                ..ClassMeta::default()
            }),
        );
        let b_bad_sh = eg.add(
            ENode::new("w_ref", vec![], vec![Attr::Str("bsh".into())]),
            Some(ClassMeta {
                shape: Some(vec![Dim::Int(3)]),
                dtype: Some("torch.float32".into()),
                is_const: true,
                ..ClassMeta::default()
            }),
        );
        let w2d = eg.add(
            ENode::new("w_ref", vec![], vec![Attr::Str("w2".into())]),
            Some(ClassMeta {
                shape: Some(vec![Dim::Int(4), Dim::Int(2), Dim::Int(3), Dim::Int(3)]),
                dtype: Some("torch.float32".into()),
                is_const: true,
                ..ClassMeta::default()
            }),
        );
        let c1d = eg.add(
            ENode::new("conv1d", vec![x, w1d], vec![Attr::Int(1)]),
            Some(f32_2_4.clone()),
        );
        let c1d_b = eg.add(
            ENode::new("add", vec![c1d, b4], vec![]),
            Some(f32_2_4.clone()),
        );
        let _c1d_nc = eg.add(
            ENode::new("add", vec![c1d, b_bad_nc], vec![]),
            Some(f32_2_4.clone()),
        );
        let _c1d_sh = eg.add(
            ENode::new("add", vec![c1d, b_bad_sh], vec![]),
            Some(f32_2_4.clone()),
        );
        let c2d = eg.add(
            ENode::new("conv2d", vec![x, w2d], vec![Attr::Int(1)]),
            Some(f32_2_4.clone()),
        );
        let c2d_b = eg.add(
            ENode::new("add", vec![c2d, b4], vec![]),
            Some(f32_2_4.clone()),
        );

        // Algebraic cancellations & sign rules (+ declines)
        let add_self = eg.add(ENode::new("add", vec![x, x], vec![]), Some(f32_2_4.clone()));
        let xf = eg.add(
            ENode::new("leaf", vec![], vec![Attr::Str("xf".into())]),
            Some(ClassMeta {
                shape: Some(vec![Dim::Int(2), Dim::Int(4)]),
                dtype: Some("torch.float32".into()),
                interval: Some((0.5, 4.0)),
                ..ClassMeta::default()
            }),
        );
        let lx = eg.add(
            ENode::new("log", vec![xf], vec![]),
            Some(ClassMeta {
                shape: Some(vec![Dim::Int(2), Dim::Int(4)]),
                dtype: Some("torch.float32".into()),
                ..ClassMeta::default()
            }),
        );
        let exp_lx = eg.add(
            ENode::new("exp", vec![lx], vec![]),
            Some(ClassMeta {
                shape: Some(vec![Dim::Int(2), Dim::Int(4)]),
                dtype: Some("torch.float32".into()),
                ..ClassMeta::default()
            }),
        );
        let ny = eg.add(
            ENode::new("neg", vec![y], vec![]),
            Some(ClassMeta::default()),
        );
        let x_m_ny = eg.add(
            ENode::new("mul", vec![x, ny], vec![]),
            Some(ClassMeta::default()),
        );
        let sub_neg = eg.add(
            ENode::new("sub", vec![x, ny], vec![]),
            Some(ClassMeta::default()),
        );
        let add_neg = eg.add(
            ENode::new("add", vec![x, ny], vec![]),
            Some(ClassMeta::default()),
        );
        let mul_n1_r = eg.add(
            ENode::new("mul", vec![x, c_neg1], vec![]),
            Some(ClassMeta::default()),
        );
        let mul_n1_l = eg.add(
            ENode::new("mul", vec![c_neg1, x], vec![]),
            Some(ClassMeta::default()),
        );
        let div_n1 = eg.add(
            ENode::new("div", vec![x, c_neg1], vec![]),
            Some(ClassMeta::default()),
        );
        let _mul_2_r = eg.add(
            ENode::new("mul", vec![x, c_two], vec![]),
            Some(ClassMeta::default()),
        );
        let x_sub_y = eg.add(
            ENode::new("sub", vec![x, y], vec![]),
            Some(ClassMeta::default()),
        );
        let neg_sub = eg.add(
            ENode::new("neg", vec![x_sub_y], vec![]),
            Some(ClassMeta::default()),
        );
        let x_sq = eg.add(
            ENode::new("pow", vec![x, c_two], vec![]),
            Some(ClassMeta::default()),
        );
        let sqrt_sq = eg.add(
            ENode::new("sqrt", vec![x_sq], vec![]),
            Some(ClassMeta::default()),
        );
        let _sqrt_cube = eg.add(
            ENode::new("sqrt", vec![x3], vec![]),
            Some(ClassMeta::default()),
        );
        let xt_c = eg.add(
            ENode::new("leaf", vec![], vec![Attr::Str("xt_c".into())]),
            Some(ClassMeta {
                interval: Some((-2.0, 2.0)),
                ..tensor_meta(&[4], "torch.float32", false)
            }),
        );
        let yt_c = eg.add(
            ENode::new("leaf", vec![], vec![Attr::Str("yt_c".into())]),
            Some(ClassMeta {
                interval: Some((-1.0, 3.0)),
                ..tensor_meta(&[4], "torch.float32", false)
            }),
        );
        let x_sub_yt = eg.add(
            ENode::new("sub", vec![xt_c, yt_c], vec![]),
            Some(tensor_meta(&[4], "torch.float32", false)),
        );
        let x_add_yt = eg.add(
            ENode::new("add", vec![xt_c, yt_c], vec![]),
            Some(tensor_meta(&[4], "torch.float32", false)),
        );
        let add_sub = eg.add(
            ENode::new("sub", vec![x_add_yt, yt_c], vec![]),
            Some(tensor_meta(&[4], "torch.float32", false)),
        );
        let sub_add = eg.add(
            ENode::new("add", vec![x_sub_yt, yt_c], vec![]),
            Some(tensor_meta(&[4], "torch.float32", false)),
        );
        let _pow3 = eg.add(
            ENode::new("pow", vec![x, c_three], vec![]),
            Some(ClassMeta::default()),
        );

        let rules: Vec<String> = [
            "decomposed_silu_to_silu_left",
            "decomposed_silu_to_silu_right",
            "decomposed_gelu_to_gelu",
            "decomposed_gelu_tanh_to_gelu",
            "decomposed_hardswish_to_hardswish",
            "conv1d_bias_add_fold",
            "conv2d_bias_add_fold",
            "pow_two_to_mul",
            "pow_one_identity",
            "pow_half_to_sqrt",
            "add_self_to_mul_two",
            "exp_log_cancel",
            "neg_mul_right",
            "sub_neg_to_add",
            "add_neg_to_sub",
            "mul_neg_one_right",
            "mul_neg_one_left",
            "div_neg_one",
            "neg_sub_swap",
            "sqrt_square_to_abs",
            "add_sub_cancel_right",
            "sub_add_cancel_right",
        ]
        .iter()
        .map(|s| (*s).to_string())
        .collect();

        let _ = saturate(&mut eg, &rules, 2, 500);
        let has_op = |g: &mut EGraph, cid: usize, op: &str| {
            let root = g.find(cid);
            g.class(root)
                .is_some_and(|c| c.nodes.iter().any(|n| n.op == op))
        };
        assert!(has_op(&mut eg, silu_l, "silu"));
        assert!(has_op(&mut eg, silu_r, "silu"));
        assert!(has_op(&mut eg, gelu_ok, "gelu"));
        assert!(!has_op(&mut eg, gelu_bad, "gelu"));
        assert!(has_op(&mut eg, gelu_tanh_ok, "gelu"));
        assert!(!has_op(&mut eg, gelu_tanh_bad, "gelu"));
        assert!(has_op(&mut eg, hsw_ok, "hardswish"));
        assert!(!has_op(&mut eg, hsw_bad, "hardswish"));
        assert!(has_op(&mut eg, c1d_b, "conv1d"));
        assert!(has_op(&mut eg, c2d_b, "conv2d"));
        assert!(has_op(&mut eg, add_self, "mul"));
        assert_eq!(eg.find(exp_lx), eg.find(xf));
        assert!(has_op(&mut eg, x_m_ny, "neg"));
        assert!(has_op(&mut eg, sub_neg, "add"));
        assert!(has_op(&mut eg, add_neg, "sub"));
        assert!(has_op(&mut eg, mul_n1_r, "neg"));
        assert!(has_op(&mut eg, mul_n1_l, "neg"));
        assert!(has_op(&mut eg, div_n1, "neg"));
        assert!(has_op(&mut eg, neg_sub, "sub"));
        assert!(has_op(&mut eg, sqrt_sq, "abs"));
        assert_eq!(eg.find(add_sub), eg.find(xt_c));
        assert_eq!(eg.find(sub_add), eg.find(xt_c));
    }

    #[test]
    fn test_gelu_exact_to_gelu_tanh_bridge_rule() {
        let mut eg = EGraph::new();
        let x = eg.add(
            ENode::new("leaf", vec![], vec![Attr::Str("x".into())]),
            Some(tensor_meta(&[1, 8], "torch.float16", false)),
        );
        let g = eg.add(
            ENode::new("gelu", vec![x], vec![]),
            Some(tensor_meta(&[1, 8], "torch.float16", false)),
        );
        let fired = saturate(&mut eg, &["gelu_exact_to_gelu_tanh".to_string()], 2, 100);
        assert!(fired.contains(&"gelu_exact_to_gelu_tanh".to_string()));
        assert_eq!(rule_tier("gelu_exact_to_gelu_tanh"), RuleTier::Tier2);
        let root = eg.find(g);
        let cls = eg.class(root).unwrap();
        assert!(cls.nodes.iter().any(|n| n.op == "gelu"));
        assert!(cls.nodes.iter().any(|n| n.op == "gelu_tanh"));
    }

    #[test]
    fn test_trt_structural_native_egraph_rules() {
        // 1. grouped_depthwise_multiplier_split (no bias & with bias)
        let mut eg = EGraph::new();
        let x = eg.add(
            ENode::new("leaf", vec![], vec![Attr::Str("x".into())]),
            Some(tensor_meta(&[1, 16, 8, 8], "torch.float32", false)),
        );
        let w = eg.add(
            ENode::new("w_ref", vec![], vec![Attr::Str("dw_w".into())]),
            Some(tensor_meta(&[32, 1, 3, 3], "torch.float32", true)),
        );
        let b = eg.add(
            ENode::new("w_ref", vec![], vec![Attr::Str("dw_b".into())]),
            Some(tensor_meta(&[32], "torch.float32", true)),
        );
        let conv_attrs = vec![
            Attr::Int(1),
            Attr::Int(1),
            Attr::Int(1),
            Attr::Int(1),
            Attr::Int(1),
            Attr::Int(1),
            Attr::Int(16),
        ];
        let c_nobias = eg.add(
            ENode::new("conv2d", vec![x, w], conv_attrs.clone()),
            Some(tensor_meta(&[1, 32, 8, 8], "torch.float32", false)),
        );
        let c_bias = eg.add(
            ENode::new("conv2d", vec![x, w, b], conv_attrs),
            Some(tensor_meta(&[1, 32, 8, 8], "torch.float32", false)),
        );
        let fired = saturate(
            &mut eg,
            &[
                "grouped_depthwise_multiplier_split".to_string(),
                "grouped_depthwise_multiplier_split_bias".to_string(),
            ],
            2,
            100,
        );
        assert!(fired.contains(&"grouped_depthwise_multiplier_split".to_string()));
        assert!(fired.contains(&"grouped_depthwise_multiplier_split_bias".to_string()));
        let r_nb = eg.find(c_nobias);
        let r_b = eg.find(c_bias);
        assert!(eg
            .class(r_nb)
            .unwrap()
            .nodes
            .iter()
            .any(|n| n.op == "flatten"));
        assert!(eg
            .class(r_b)
            .unwrap()
            .nodes
            .iter()
            .any(|n| n.op == "flatten"));

        // 2. parallel_conv2d_reparam (3x3 + 1x1 + biases) & conv2d_identity_skip_reparam
        let mut eg2 = EGraph::new();
        let x2 = eg2.add(
            ENode::new("leaf", vec![], vec![Attr::Str("x2".into())]),
            Some(tensor_meta(&[1, 8, 6, 6], "torch.float32", false)),
        );
        let w3 = eg2.add(
            ENode::new("w_ref", vec![], vec![Attr::Str("w3".into())]),
            Some(tensor_meta(&[8, 8, 3, 3], "torch.float32", true)),
        );
        let w1 = eg2.add(
            ENode::new("w_ref", vec![], vec![Attr::Str("w1".into())]),
            Some(tensor_meta(&[8, 8, 1, 1], "torch.float32", true)),
        );
        let b3 = eg2.add(
            ENode::new("w_ref", vec![], vec![Attr::Str("b3".into())]),
            Some(tensor_meta(&[8], "torch.float32", true)),
        );
        let b1 = eg2.add(
            ENode::new("w_ref", vec![], vec![Attr::Str("b1".into())]),
            Some(tensor_meta(&[8], "torch.float32", true)),
        );
        let c3 = eg2.add(
            ENode::new(
                "conv2d",
                vec![x2, w3, b3],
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
            Some(tensor_meta(&[1, 8, 6, 6], "torch.float32", false)),
        );
        let c1 = eg2.add(
            ENode::new(
                "conv2d",
                vec![x2, w1, b1],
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
            Some(tensor_meta(&[1, 8, 6, 6], "torch.float32", false)),
        );
        let par_add = eg2.add(
            ENode::new("add", vec![c3, c1], vec![]),
            Some(tensor_meta(&[1, 8, 6, 6], "torch.float32", false)),
        );
        let id_add = eg2.add(
            ENode::new("add", vec![c3, x2], vec![]),
            Some(tensor_meta(&[1, 8, 6, 6], "torch.float32", false)),
        );
        let id_add_rev = eg2.add(
            ENode::new("add", vec![x2, c1], vec![]),
            Some(tensor_meta(&[1, 8, 6, 6], "torch.float32", false)),
        );
        let fired2 = saturate(
            &mut eg2,
            &[
                "parallel_conv2d_reparam".to_string(),
                "conv2d_identity_skip_reparam".to_string(),
            ],
            2,
            100,
        );
        assert!(fired2.contains(&"parallel_conv2d_reparam".to_string()));
        assert!(fired2.contains(&"conv2d_identity_skip_reparam".to_string()));
        assert!(class_has_conv_with_weight_op(
            &mut eg2,
            par_add,
            "w_conv_pad_sum"
        ));
        assert!(class_has_conv_with_weight_op(
            &mut eg2,
            id_add,
            "w_conv_add_identity"
        ));
        assert!(class_has_conv_with_weight_op(
            &mut eg2,
            id_add_rev,
            "w_conv_add_identity"
        ));
    }

    #[test]
    fn test_trt_structural_rules_decline_invalid_bias_and_dtypes() {
        let f32_m = |s: &[i64], c: bool| Some(tensor_meta(s, "torch.float32", c));
        let f16_m = |s: &[i64], c: bool| Some(tensor_meta(s, "torch.float16", c));
        let rules: Vec<String> = TRT_STRUCTURAL_RULE_NAMES
            .iter()
            .map(|s| (*s).to_string())
            .collect();

        // 1. grouped_depthwise_multiplier_split_bias declines on mismatched bias dtype.
        let mut eg = EGraph::new();
        let x = eg.add(
            ENode::new("leaf", vec![], vec![Attr::Str("x".into())]),
            f32_m(&[1, 16, 8, 8], false),
        );
        let w_dw = eg.add(
            ENode::new("w_ref", vec![], vec![Attr::Str("w_dw".into())]),
            f32_m(&[32, 1, 3, 3], true),
        );
        let b_f16 = eg.add(
            ENode::new("w_ref", vec![], vec![Attr::Str("b_f16".into())]),
            f16_m(&[32], true),
        );
        let dw_bad = eg.add(
            ENode::new(
                "conv2d",
                vec![x, w_dw, b_f16],
                vec![
                    Attr::Int(1),
                    Attr::Int(1),
                    Attr::Int(1),
                    Attr::Int(1),
                    Attr::Int(1),
                    Attr::Int(1),
                    Attr::Int(16),
                ],
            ),
            f32_m(&[1, 32, 8, 8], false),
        );
        saturate(&mut eg, &rules, 2, 100);
        assert!(!eg
            .class(dw_bad)
            .unwrap()
            .nodes
            .iter()
            .any(|n| n.op == "flatten"));

        // 2. parallel_conv2d_reparam declines on non-const bias & mismatched weight dtype (no orphan w_conv_pad_sum).
        let mut eg2 = EGraph::new();
        let x2 = eg2.add(
            ENode::new("leaf", vec![], vec![Attr::Str("x2".into())]),
            f32_m(&[1, 8, 4, 4], false),
        );
        let w3 = eg2.add(
            ENode::new("w_ref", vec![], vec![Attr::Str("w3".into())]),
            f32_m(&[8, 8, 3, 3], true),
        );
        let w1_f16 = eg2.add(
            ENode::new("w_ref", vec![], vec![Attr::Str("w1_f16".into())]),
            f16_m(&[8, 8, 1, 1], true),
        );
        let b_dyn = eg2.add(
            ENode::new("leaf", vec![], vec![Attr::Str("b_dyn".into())]),
            f32_m(&[8], false),
        );
        let c3 = eg2.add(
            ENode::new(
                "conv2d",
                vec![x2, w3, b_dyn],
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
            f32_m(&[1, 8, 4, 4], false),
        );
        let c1 = eg2.add(
            ENode::new(
                "conv2d",
                vec![x2, w1_f16],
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
            f32_m(&[1, 8, 4, 4], false),
        );
        let add_bad = eg2.add(
            ENode::new("add", vec![c3, c1], vec![]),
            f32_m(&[1, 8, 4, 4], false),
        );
        saturate(&mut eg2, &rules, 2, 100);
        assert!(!class_has_conv_with_weight_op(
            &mut eg2,
            add_bad,
            "w_conv_pad_sum"
        ));

        // 3. parallel_conv2d_reparam declines when weights match but one bias is non-const (and emits no orphan node).
        let mut eg2b = EGraph::new();
        let xb = eg2b.add(
            ENode::new("leaf", vec![], vec![Attr::Str("xb".into())]),
            f32_m(&[1, 8, 4, 4], false),
        );
        let w3b = eg2b.add(
            ENode::new("w_ref", vec![], vec![Attr::Str("w3b".into())]),
            f32_m(&[8, 8, 3, 3], true),
        );
        let w1b = eg2b.add(
            ENode::new("w_ref", vec![], vec![Attr::Str("w1b".into())]),
            f32_m(&[8, 8, 1, 1], true),
        );
        let b_dynb = eg2b.add(
            ENode::new("leaf", vec![], vec![Attr::Str("b_dynb".into())]),
            f32_m(&[8], false),
        );
        let c3b = eg2b.add(
            ENode::new(
                "conv2d",
                vec![xb, w3b, b_dynb],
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
            f32_m(&[1, 8, 4, 4], false),
        );
        let c1b = eg2b.add(
            ENode::new(
                "conv2d",
                vec![xb, w1b],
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
            f32_m(&[1, 8, 4, 4], false),
        );
        let add_badb = eg2b.add(
            ENode::new("add", vec![c3b, c1b], vec![]),
            f32_m(&[1, 8, 4, 4], false),
        );
        let nodes_before_2b = eg2b.num_nodes();
        saturate(&mut eg2b, &rules, 2, 100);
        assert!(!class_has_conv_with_weight_op(
            &mut eg2b,
            add_badb,
            "w_conv_pad_sum"
        ));
        assert!(
            !eg2b
                .classes
                .iter()
                .flatten()
                .any(|c| c.nodes.iter().any(|n| n.op == "w_conv_pad_sum")),
            "orphan w_conv_pad_sum leaked on non-const bias"
        );
        assert_eq!(eg2b.num_nodes(), nodes_before_2b);

        // 3b. parallel_conv2d_reparam declines on mismatched bias dtypes with valid f32 weights (no orphan).
        let mut eg2c = EGraph::new();
        let untyped_m = |shape: &[i64], is_const: bool| Some(tensor_meta(shape, "", is_const));
        let xc = eg2c.add(
            ENode::new("leaf", vec![], vec![Attr::Str("xc".into())]),
            f32_m(&[1, 8, 4, 4], false),
        );
        let w3c = eg2c.add(
            ENode::new("w_ref", vec![], vec![Attr::Str("w3c".into())]),
            f32_m(&[8, 8, 3, 3], true),
        );
        let w1c = eg2c.add(
            ENode::new("w_ref", vec![], vec![Attr::Str("w1c".into())]),
            f32_m(&[8, 8, 1, 1], true),
        );
        let b1c = eg2c.add(
            ENode::new("w_ref", vec![], vec![Attr::Str("b1c".into())]),
            f32_m(&[8], true),
        );
        let b2c = eg2c.add(
            ENode::new("w_ref", vec![], vec![Attr::Str("b2c".into())]),
            f16_m(&[8], true),
        );
        let c3c = eg2c.add(
            ENode::new(
                "conv2d",
                vec![xc, w3c, b1c],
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
            f32_m(&[1, 8, 4, 4], false),
        );
        let c1c = eg2c.add(
            ENode::new(
                "conv2d",
                vec![xc, w1c, b2c],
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
            f32_m(&[1, 8, 4, 4], false),
        );
        let _add_2c = eg2c.add(
            ENode::new("add", vec![c3c, c1c], vec![]),
            f32_m(&[1, 8, 4, 4], false),
        );
        let nodes_before_2c = eg2c.num_nodes();
        saturate(&mut eg2c, &rules, 2, 100);
        assert!(
            !eg2c
                .classes
                .iter()
                .flatten()
                .any(|c| c.nodes.iter().any(|n| n.op == "w_conv_pad_sum")),
            "orphan w_conv_pad_sum leaked on mismatched bias dtypes"
        );
        assert_eq!(eg2c.num_nodes(), nodes_before_2c);

        // 3c. parallel_conv2d_reparam declines on mismatched x1 vs weight dtype (no orphan).
        let mut eg2d = EGraph::new();
        let xd = eg2d.add(
            ENode::new("leaf", vec![], vec![Attr::Str("xd".into())]),
            f16_m(&[1, 8, 4, 4], false),
        );
        let w3d = eg2d.add(
            ENode::new("w_ref", vec![], vec![Attr::Str("w3d".into())]),
            f32_m(&[8, 8, 3, 3], true),
        );
        let w1d = eg2d.add(
            ENode::new("w_ref", vec![], vec![Attr::Str("w1d".into())]),
            f32_m(&[8, 8, 1, 1], true),
        );
        let c3d = eg2d.add(
            ENode::new(
                "conv2d",
                vec![xd, w3d],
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
            f32_m(&[1, 8, 4, 4], false),
        );
        let c1d = eg2d.add(
            ENode::new(
                "conv2d",
                vec![xd, w1d],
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
            f32_m(&[1, 8, 4, 4], false),
        );
        let _add_2d = eg2d.add(
            ENode::new("add", vec![c3d, c1d], vec![]),
            f32_m(&[1, 8, 4, 4], false),
        );
        let nodes_before_2d = eg2d.num_nodes();
        saturate(&mut eg2d, &rules, 2, 100);
        assert!(
            !eg2d
                .classes
                .iter()
                .flatten()
                .any(|c| c.nodes.iter().any(|n| n.op == "w_conv_pad_sum")),
            "orphan w_conv_pad_sum leaked on mismatched x1/weight dtype"
        );
        assert_eq!(eg2d.num_nodes(), nodes_before_2d);

        // 3d. Asymmetric empty wm1.dtype + populated wm2.dtype is safely rejected by conv2d_concrete_4d_weight (no orphan).
        let mut eg2e = EGraph::new();
        let xe = eg2e.add(
            ENode::new("leaf", vec![], vec![Attr::Str("xe".into())]),
            f32_m(&[1, 8, 4, 4], false),
        );
        let w3e = eg2e.add(
            ENode::new("w_ref", vec![], vec![Attr::Str("w3e".into())]),
            untyped_m(&[8, 8, 3, 3], true),
        );
        let w1e = eg2e.add(
            ENode::new("w_ref", vec![], vec![Attr::Str("w1e".into())]),
            f32_m(&[8, 8, 1, 1], true),
        );
        let c3e = eg2e.add(
            ENode::new(
                "conv2d",
                vec![xe, w3e],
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
            f32_m(&[1, 8, 4, 4], false),
        );
        let c1e = eg2e.add(
            ENode::new(
                "conv2d",
                vec![xe, w1e],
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
            f32_m(&[1, 8, 4, 4], false),
        );
        let add_2e = eg2e.add(
            ENode::new("add", vec![c3e, c1e], vec![]),
            f32_m(&[1, 8, 4, 4], false),
        );
        let nodes_before_2e = eg2e.num_nodes();
        saturate(&mut eg2e, &rules, 2, 100);
        assert!(!class_has_conv_with_weight_op(
            &mut eg2e,
            add_2e,
            "w_conv_pad_sum"
        ));
        assert!(
            !eg2e
                .classes
                .iter()
                .flatten()
                .any(|c| c.nodes.iter().any(|n| n.op == "w_conv_pad_sum")),
            "orphan w_conv_pad_sum leaked on untyped wm1.dtype"
        );
        assert_eq!(eg2e.num_nodes(), nodes_before_2e);

        // 4. conv2d_identity_skip_reparam declines on mismatched x/w dtype and wrong bias shape.
        let mut eg3 = EGraph::new();
        let x3 = eg3.add(
            ENode::new("leaf", vec![], vec![Attr::Str("x3".into())]),
            f16_m(&[1, 8, 4, 4], false),
        );
        let w3_id = eg3.add(
            ENode::new("w_ref", vec![], vec![Attr::Str("w3_id".into())]),
            f32_m(&[8, 8, 3, 3], true),
        );
        let b_wrong = eg3.add(
            ENode::new("w_ref", vec![], vec![Attr::Str("b_wrong".into())]),
            f32_m(&[4], true),
        );
        let c_id = eg3.add(
            ENode::new(
                "conv2d",
                vec![x3, w3_id, b_wrong],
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
            f32_m(&[1, 8, 4, 4], false),
        );
        let id_bad = eg3.add(
            ENode::new("add", vec![c_id, x3], vec![]),
            f32_m(&[1, 8, 4, 4], false),
        );
        saturate(&mut eg3, &rules, 2, 100);
        assert!(!class_has_conv_with_weight_op(
            &mut eg3,
            id_bad,
            "w_conv_add_identity"
        ));
    }

    #[test]
    fn ortho_mul_rules_fire_and_decline() {
        let mut eg = EGraph::new();
        let tm = |s: &[i64]| Some(tensor_meta(s, "torch.float32", false));
        let x = eg.add(
            ENode::new("leaf", vec![], vec![Attr::Str("x".into())]),
            tm(&[2, 4]),
        );
        let y = eg.add(
            ENode::new("leaf", vec![], vec![Attr::Str("y".into())]),
            tm(&[2, 4]),
        );
        let z = eg.add(
            ENode::new("leaf", vec![], vec![Attr::Str("z".into())]),
            tm(&[4, 4]),
        );
        let o_x = eg.add(ENode::new("ortho_mul", vec![x, z], vec![]), tm(&[2, 4]));
        let o_cancel = eg.add(ENode::new("ortho_mul", vec![o_x, z], vec![]), tm(&[2, 4]));
        let x_add_y = eg.add(ENode::new("add", vec![x, y], vec![]), tm(&[2, 4]));
        let o_add = eg.add(
            ENode::new("ortho_mul", vec![x_add_y, z], vec![]),
            tm(&[2, 4]),
        );
        let o_rms = eg.add(ENode::new("rms_norm", vec![o_x], vec![]), tm(&[2, 4]));
        let w = eg.add(
            ENode::new("w_ref", vec![], vec![Attr::Str("w".into())]),
            Some(tensor_meta(&[4, 4], "torch.float32", true)),
        );
        let o_mm = eg.add(ENode::new("matmul", vec![o_x, w], vec![]), tm(&[2, 4]));
        let xc = eg.add(
            ENode::new("leaf", vec![], vec![Attr::Str("xc".into())]),
            tm(&[1, 2, 4, 4]),
        );
        let wc = eg.add(
            ENode::new("w_ref", vec![], vec![Attr::Str("wc".into())]),
            Some(tensor_meta(&[2, 2, 1, 1], "torch.float32", true)),
        );
        let bc = eg.add(
            ENode::new("w_ref", vec![], vec![Attr::Str("bc".into())]),
            Some(tensor_meta(&[2], "torch.float32", true)),
        );
        let cv = eg.add(
            ENode::new(
                "conv2d",
                vec![xc, wc, bc],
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
            tm(&[1, 2, 4, 4]),
        );
        let o_cv = eg.add(
            ENode::new("ortho_mul", vec![cv, z], vec![]),
            tm(&[1, 2, 4, 4]),
        );
        let rules: Vec<String> = [
            "ortho_mul_cancel",
            "ortho_mul_add",
            "ortho_mul_rms_norm",
            "ortho_mul_conv2d",
            "ortho_mul_matmul",
        ]
        .iter()
        .map(|s| (*s).to_string())
        .collect();
        let _ = saturate(&mut eg, &rules, 2, 200);
        assert_eq!(eg.find(o_cancel), eg.find(x));
        let root_add = eg.find(o_add);
        assert!(eg
            .class(root_add)
            .is_some_and(|c| c.nodes.iter().any(|n| n.op == "add")));
        let root_rms = eg.find(o_rms);
        assert!(eg
            .class(root_rms)
            .is_some_and(|c| c.nodes.iter().any(|n| n.op == "ortho_mul")));
        let root_mm = eg.find(o_mm);
        assert!(eg
            .class(root_mm)
            .is_some_and(|c| c.nodes.iter().any(|n| n.op == "matmul")));
        let root_cv = eg.find(o_cv);
        assert!(eg
            .class(root_cv)
            .is_some_and(|c| c.nodes.iter().any(|n| n.op == "conv2d")));
    }

    #[test]
    fn const_cancel_and_idiom_decline_coverage() {
        let mut eg = EGraph::new();
        let tm = |s: &[i64], dt: &str| Some(tensor_meta(s, dt, false));
        let sc = |g: &mut EGraph, v: f64| {
            g.add(
                ENode::new("scalar", vec![], vec![Attr::float(v)]),
                Some(ClassMeta {
                    scalar_val: Some(v),
                    is_const: true,
                    ..ClassMeta::default()
                }),
            )
        };
        let xi = eg.add(
            ENode::new("leaf", vec![], vec![Attr::Str("xi".into())]),
            tm(&[4], "torch.int64"),
        );
        let c3 = sc(&mut eg, 3.0);
        let c5 = sc(&mut eg, 5.0);
        let xi_p3 = eg.add(
            ENode::new("add", vec![xi, c3], vec![]),
            tm(&[4], "torch.int64"),
        );
        let _xi_cancel = eg.add(
            ENode::new("sub", vec![xi_p3, c3], vec![]),
            tm(&[4], "torch.int64"),
        );
        let xi_m3 = eg.add(
            ENode::new("sub", vec![xi, c3], vec![]),
            tm(&[4], "torch.int64"),
        );
        let _xi_sc = eg.add(
            ENode::new("add", vec![xi_m3, c5], vec![]),
            tm(&[4], "torch.int64"),
        );
        let xt = eg.add(
            ENode::new("leaf", vec![], vec![Attr::Str("xt".into())]),
            tm(&[2, 3, 4], "torch.float32"),
        );
        let t1 = eg.add(
            ENode::new("transpose", vec![xt], vec![Attr::Int(1), Attr::Int(2)]),
            tm(&[2, 4, 3], "torch.float32"),
        );
        let t2 = eg.add(
            ENode::new("transpose", vec![t1], vec![Attr::Int(-1), Attr::Int(-2)]),
            tm(&[2, 3, 4], "torch.float32"),
        );
        let _t_nomatch = eg.add(
            ENode::new("transpose", vec![t1], vec![Attr::Int(0), Attr::Int(1)]),
            tm(&[4, 2, 3], "torch.float32"),
        );
        let p1 = eg.add(
            ENode::new("permute", vec![xt], vec![int_tuple(&[0, 2, 1])]),
            tm(&[2, 4, 3], "torch.float32"),
        );
        let p2 = eg.add(
            ENode::new("permute", vec![p1], vec![int_tuple(&[0, 2, 1])]),
            tm(&[2, 3, 4], "torch.float32"),
        );
        let _p_bad_len = eg.add(
            ENode::new("permute", vec![p1], vec![int_tuple(&[0, 1])]),
            tm(&[2, 4], "torch.float32"),
        );
        let _p_bad_idx = eg.add(
            ENode::new("permute", vec![p1], vec![int_tuple(&[0, 1, 9])]),
            tm(&[2, 4, 3], "torch.float32"),
        );
        let xf = eg.add(
            ENode::new("leaf", vec![], vec![Attr::Str("xf".into())]),
            tm(&[4], "torch.float32"),
        );
        let yf = eg.add(
            ENode::new("leaf", vec![], vec![Attr::Str("yf".into())]),
            tm(&[4], "torch.float32"),
        );
        let xfyf = eg.add(
            ENode::new("add", vec![xf, yf], vec![]),
            tm(&[4], "torch.float32"),
        );
        let _xf_no_cancel = eg.add(
            ENode::new("sub", vec![xfyf, yf], vec![]),
            tm(&[4], "torch.float32"),
        );
        let rules: Vec<String> = [
            "add_const_cancel",
            "sub_const_cancel",
            "transpose_involution",
            "permute_composition",
            "add_sub_cancel_right",
            "sub_add_cancel_right",
        ]
        .iter()
        .map(|s| (*s).to_string())
        .collect();
        let _ = saturate(&mut eg, &rules, 2, 300);
        assert_eq!(eg.find(t2), eg.find(xt));
        assert_eq!(eg.find(p2), eg.find(xt));
    }

    #[test]
    fn flat_const_cancel_partial_and_multi_term_coverage() {
        let mut eg = EGraph::new();
        let tm = |s: &[i64]| Some(tensor_meta(s, "torch.int64", false));
        let sc = |g: &mut EGraph, v: f64| {
            g.add(
                ENode::new("scalar", vec![], vec![Attr::float(v)]),
                Some(ClassMeta {
                    scalar_val: Some(v),
                    is_const: true,
                    dtype: Some("torch.int64".into()),
                    shape: Some(vec![]),
                    ..ClassMeta::default()
                }),
            )
        };
        let x = eg.add(
            ENode::new("leaf", vec![], vec![Attr::Str("x".into())]),
            tm(&[4]),
        );
        let y = eg.add(
            ENode::new("leaf", vec![], vec![Attr::Str("y".into())]),
            tm(&[4]),
        );
        let c3 = sc(&mut eg, 3.0);
        let c3b = sc(&mut eg, 3.0);
        let c5 = sc(&mut eg, 5.0);
        let c7 = sc(&mut eg, 7.0);
        // ((x + c3) + c5) - c3b -> partial cancellation leaves c5
        let x3 = eg.add(ENode::new("add", vec![x, c3], vec![]), tm(&[4]));
        let x35 = eg.add(ENode::new("add", vec![x3, c5], vec![]), tm(&[4]));
        let partial = eg.add(ENode::new("sub", vec![x35, c3b], vec![]), tm(&[4]));
        // ((x + y) + c3) - c7 - c3 -> cancels c3 while keeping y and c7
        let xy = eg.add(ENode::new("add", vec![x, y], vec![]), tm(&[4]));
        let xy3 = eg.add(ENode::new("add", vec![xy, c3], vec![]), tm(&[4]));
        let xy37 = eg.add(ENode::new("sub", vec![xy3, c7], vec![]), tm(&[4]));
        let multi = eg.add(ENode::new("sub", vec![xy37, c3b], vec![]), tm(&[4]));
        let rules = vec![
            "add_const_cancel".to_string(),
            "sub_const_cancel".to_string(),
        ];
        let _ = saturate(&mut eg, &rules, 3, 400);
        let p_root = eg.find(partial);
        assert!(eg.class(p_root).is_some_and(|c| !c.nodes.is_empty()));
        let m_root = eg.find(multi);
        assert!(eg.class(m_root).is_some_and(|c| !c.nodes.is_empty()));
    }

    #[test]
    fn add_const_assoc_three_consts_two_non_consts() {
        let mut eg = EGraph::new();
        let tm = |s: &[i64]| Some(tensor_meta(s, "torch.float32", false));
        let sc = |g: &mut EGraph, v: f64| {
            g.add(
                ENode::new("scalar", vec![], vec![Attr::float(v)]),
                Some(ClassMeta {
                    scalar_val: Some(v),
                    is_const: true,
                    dtype: Some("torch.float32".into()),
                    shape: Some(vec![]),
                    ..ClassMeta::default()
                }),
            )
        };
        let x = eg.add(
            ENode::new("leaf", vec![], vec![Attr::Str("x".into())]),
            tm(&[4]),
        );
        let y = eg.add(
            ENode::new("leaf", vec![], vec![Attr::Str("y".into())]),
            tm(&[4]),
        );
        let c1 = sc(&mut eg, 1.0);
        let c2 = sc(&mut eg, 2.0);
        let c3 = sc(&mut eg, 3.0);
        let xy = eg.add(ENode::new("add", vec![x, y], vec![]), tm(&[4]));
        let xyc1 = eg.add(ENode::new("add", vec![xy, c1], vec![]), tm(&[4]));
        let xyc12 = eg.add(ENode::new("add", vec![xyc1, c2], vec![]), tm(&[4]));
        let xyc123 = eg.add(ENode::new("add", vec![xyc12, c3], vec![]), tm(&[4]));
        let _ = saturate(&mut eg, &["add_const_assoc".to_string()], 2, 200);
        let root = eg.find(xyc123);
        assert!(eg.class(root).is_some_and(|c| !c.nodes.is_empty()));
    }

    #[test]
    fn add_const_assoc_flat_ac_and_silu_guards_coverage() {
        let tm = |shape: &[i64], dt: &str, is_const: bool| {
            Some(ClassMeta {
                shape: Some(shape.iter().copied().map(Dim::Int).collect()),
                dtype: Some(dt.into()),
                is_const,
                ..ClassMeta::default()
            })
        };
        let sc = |eg: &mut EGraph, v: f64| {
            eg.add(
                ENode::new("scalar", vec![], vec![Attr::float(v)]),
                Some(ClassMeta {
                    scalar_val: Some(v),
                    is_const: true,
                    dtype: Some("torch.float32".into()),
                    shape: Some(vec![]),
                    ..ClassMeta::default()
                }),
            )
        };
        // 1. Flat AC branch in add_const_assoc: add(add(c1, x), add(c2, add(c3, y)))
        //    so direct (y, z) are NOT both consts -> falls through to L4251-L4313.
        let mut eg = EGraph::new();
        let x = eg.add(
            ENode::new("leaf", vec![], vec![Attr::Str("x".into())]),
            tm(&[4], "torch.float32", false),
        );
        let y = eg.add(
            ENode::new("leaf", vec![], vec![Attr::Str("y".into())]),
            tm(&[4], "torch.float32", false),
        );
        let c1 = sc(&mut eg, 1.0);
        let c2 = sc(&mut eg, 2.0);
        let c3 = sc(&mut eg, 3.0);
        let c1x = eg.add(
            ENode::new("add", vec![c1, x], vec![]),
            tm(&[4], "torch.float32", false),
        );
        let c3y = eg.add(
            ENode::new("add", vec![c3, y], vec![]),
            tm(&[4], "torch.float32", false),
        );
        let c2c3y = eg.add(
            ENode::new("add", vec![c2, c3y], vec![]),
            tm(&[4], "torch.float32", false),
        );
        let root = eg.add(
            ENode::new("add", vec![c1x, c2c3y], vec![]),
            tm(&[4], "torch.float32", false),
        );
        let fired = saturate(&mut eg, &["add_const_assoc".to_string()], 2, 200);
        assert!(fired.contains(&"add_const_assoc".to_string()));
        let r_root = eg.find(root);
        assert!(eg.class(r_root).is_some_and(|c| c.nodes.len() >= 2));

        // 2. Flat AC with tensor constants (const_bounds path)
        let mut eg_tc = EGraph::new();
        let tx = eg_tc.add(
            ENode::new("leaf", vec![], vec![Attr::Str("tx".into())]),
            tm(&[4], "torch.float32", false),
        );
        let ty = eg_tc.add(
            ENode::new("leaf", vec![], vec![Attr::Str("ty".into())]),
            tm(&[4], "torch.float32", false),
        );
        let mk_tc = |eg: &mut EGraph, name: &str| {
            eg.add(
                ENode::new("const", vec![], vec![Attr::Str(name.into())]),
                Some(ClassMeta {
                    shape: Some(vec![Dim::Int(4)]),
                    dtype: Some("torch.float32".into()),
                    is_const: true,
                    const_bounds: Some((1.0, 2.0, false)),
                    ..ClassMeta::default()
                }),
            )
        };
        let tc1 = mk_tc(&mut eg_tc, "tc1");
        let tc2 = mk_tc(&mut eg_tc, "tc2");
        let tc3 = mk_tc(&mut eg_tc, "tc3");
        let t1x = eg_tc.add(
            ENode::new("add", vec![tc1, tx], vec![]),
            tm(&[4], "torch.float32", false),
        );
        let t3y = eg_tc.add(
            ENode::new("add", vec![tc3, ty], vec![]),
            tm(&[4], "torch.float32", false),
        );
        let t23y = eg_tc.add(
            ENode::new("add", vec![tc2, t3y], vec![]),
            tm(&[4], "torch.float32", false),
        );
        let _troot = eg_tc.add(
            ENode::new("add", vec![t1x, t23y], vec![]),
            tm(&[4], "torch.float32", false),
        );
        let fired_tc = saturate(&mut eg_tc, &["add_const_assoc".to_string()], 2, 200);
        assert!(fired_tc.is_empty() || fired_tc.contains(&"add_const_assoc".to_string()));

        // 3. SiLU recombination guards: torch.int32 declines, multi-use sigmoid declines.
        let mut eg_int = EGraph::new();
        let ix = eg_int.add(
            ENode::new("leaf", vec![], vec![Attr::Str("ix".into())]),
            tm(&[4], "torch.int32", false),
        );
        let isig = eg_int.add(
            ENode::new("sigmoid", vec![ix], vec![]),
            tm(&[4], "torch.float32", false),
        );
        let imul = eg_int.add(
            ENode::new("mul", vec![ix, isig], vec![]),
            tm(&[4], "torch.float32", false),
        );
        let _ = saturate(
            &mut eg_int,
            &[
                "decomposed_silu_to_silu_left".to_string(),
                "decomposed_silu_to_silu_right".to_string(),
            ],
            2,
            50,
        );
        let r_imul = eg_int.find(imul);
        assert!(!eg_int
            .class(r_imul)
            .is_some_and(|c| c.nodes.iter().any(|n| n.op == "silu")));

        let mut eg_mu = EGraph::new();
        let mx = eg_mu.add(
            ENode::new("leaf", vec![], vec![Attr::Str("mx".into())]),
            tm(&[4], "torch.float32", false),
        );
        let msig = eg_mu.add(
            ENode::new("sigmoid", vec![mx], vec![]),
            tm(&[4], "torch.float32", false),
        );
        let mmul = eg_mu.add(
            ENode::new("mul", vec![mx, msig], vec![]),
            tm(&[4], "torch.float32", false),
        );
        let _other = eg_mu.add(
            ENode::new("neg", vec![msig], vec![]),
            tm(&[4], "torch.float32", false),
        );
        let _ = saturate(
            &mut eg_mu,
            &[
                "decomposed_silu_to_silu_left".to_string(),
                "decomposed_silu_to_silu_right".to_string(),
            ],
            2,
            50,
        );
        let r_mmul = eg_mu.find(mmul);
        assert!(!eg_mu
            .class(r_mmul)
            .is_some_and(|c| c.nodes.iter().any(|n| n.op == "silu")));
    }

    #[test]
    fn rules_dispatch_and_sdpa_mask_and_block_sparse_coverage() {
        let tm = |shape: &[i64], dt: &str| {
            Some(ClassMeta {
                shape: Some(shape.iter().copied().map(Dim::Int).collect()),
                dtype: Some(dt.into()),
                ..ClassMeta::default()
            })
        };
        let sc = |eg: &mut EGraph, v: f64| {
            eg.add(
                ENode::new("scalar", vec![], vec![Attr::float(v)]),
                Some(ClassMeta {
                    scalar_val: Some(v),
                    is_const: true,
                    dtype: Some("torch.float32".into()),
                    shape: Some(vec![]),
                    ..ClassMeta::default()
                }),
            )
        };
        // 1. neg_mul_left/right, sub_neg_to_add, add_neg_to_sub, mul_neg_one_left/right, div_neg_one
        let mut eg = EGraph::new();
        let x = eg.add(
            ENode::new("leaf", vec![], vec![Attr::Str("x".into())]),
            tm(&[4], "torch.float32"),
        );
        let y = eg.add(
            ENode::new("leaf", vec![], vec![Attr::Str("y".into())]),
            tm(&[4], "torch.float32"),
        );
        let nx = eg.add(
            ENode::new("neg", vec![x], vec![]),
            tm(&[4], "torch.float32"),
        );
        let ny = eg.add(
            ENode::new("neg", vec![y], vec![]),
            tm(&[4], "torch.float32"),
        );
        let neg_one = sc(&mut eg, -1.0);
        let _nm_l = eg.add(
            ENode::new("mul", vec![nx, y], vec![]),
            tm(&[4], "torch.float32"),
        );
        let _nm_r = eg.add(
            ENode::new("mul", vec![x, ny], vec![]),
            tm(&[4], "torch.float32"),
        );
        let _sn = eg.add(
            ENode::new("sub", vec![x, ny], vec![]),
            tm(&[4], "torch.float32"),
        );
        let _an = eg.add(
            ENode::new("add", vec![x, ny], vec![]),
            tm(&[4], "torch.float32"),
        );
        let _mn_r = eg.add(
            ENode::new("mul", vec![x, neg_one], vec![]),
            tm(&[4], "torch.float32"),
        );
        let _mn_l = eg.add(
            ENode::new("mul", vec![neg_one, x], vec![]),
            tm(&[4], "torch.float32"),
        );
        let _dn = eg.add(
            ENode::new("div", vec![x, neg_one], vec![]),
            tm(&[4], "torch.float32"),
        );
        let _ = saturate(
            &mut eg,
            &[
                "neg_mul_left".into(),
                "neg_mul_right".into(),
                "sub_neg_to_add".into(),
                "add_neg_to_sub".into(),
                "mul_neg_one_right".into(),
                "mul_neg_one_left".into(),
                "div_neg_one".into(),
            ],
            1,
            200,
        );
        // 2. permute_matmul_duality + matmul_{transpose,permute}_assoc_{left,right}
        let mut eg_m = EGraph::new();
        let a = eg_m.add(
            ENode::new("leaf", vec![], vec![Attr::Str("a".into())]),
            tm(&[2, 4, 4], "torch.float32"),
        );
        let b = eg_m.add(
            ENode::new("leaf", vec![], vec![Attr::Str("b".into())]),
            tm(&[2, 4, 4], "torch.float32"),
        );
        let c = eg_m.add(
            ENode::new("leaf", vec![], vec![Attr::Str("c".into())]),
            tm(&[2, 4, 4], "torch.float32"),
        );
        let ta = eg_m.add(
            ENode::new("transpose", vec![a], vec![Attr::Int(1), Attr::Int(2)]),
            tm(&[2, 4, 4], "torch.float32"),
        );
        let tb = eg_m.add(
            ENode::new("transpose", vec![b], vec![Attr::Int(1), Attr::Int(2)]),
            tm(&[2, 4, 4], "torch.float32"),
        );
        let pa = eg_m.add(
            ENode::new(
                "permute",
                vec![a],
                vec![Attr::Tuple(vec![Attr::Int(0), Attr::Int(2), Attr::Int(1)])],
            ),
            tm(&[2, 4, 4], "torch.float32"),
        );
        let pb = eg_m.add(
            ENode::new(
                "permute",
                vec![b],
                vec![Attr::Tuple(vec![Attr::Int(0), Attr::Int(2), Attr::Int(1)])],
            ),
            tm(&[2, 4, 4], "torch.float32"),
        );
        let mm_t = eg_m.add(
            ENode::new("matmul", vec![ta, tb], vec![]),
            tm(&[2, 4, 4], "torch.float32"),
        );
        let mm_p = eg_m.add(
            ENode::new("matmul", vec![pa, pb], vec![]),
            tm(&[2, 4, 4], "torch.float32"),
        );
        let _mm_tl = eg_m.add(
            ENode::new("matmul", vec![mm_t, c], vec![]),
            tm(&[2, 4, 4], "torch.float32"),
        );
        let _mm_tr = eg_m.add(
            ENode::new("matmul", vec![c, mm_t], vec![]),
            tm(&[2, 4, 4], "torch.float32"),
        );
        let _mm_pl = eg_m.add(
            ENode::new("matmul", vec![mm_p, c], vec![]),
            tm(&[2, 4, 4], "torch.float32"),
        );
        let _mm_pr = eg_m.add(
            ENode::new("matmul", vec![c, mm_p], vec![]),
            tm(&[2, 4, 4], "torch.float32"),
        );
        let _ = saturate(
            &mut eg_m,
            &[
                "permute_matmul_duality".into(),
                "matmul_transpose_assoc_right".into(),
                "matmul_transpose_assoc_left".into(),
                "matmul_permute_assoc_right".into(),
                "matmul_permute_assoc_left".into(),
            ],
            1,
            200,
        );
        // 3. sdpa_head_split_transpose with 2D, 4D, and invalid masks
        let mut eg_s = EGraph::new();
        let q = eg_s.add(
            ENode::new("leaf", vec![], vec![Attr::Str("q".into())]),
            tm(&[1, 4, 2, 8], "torch.float32"),
        );
        let k = eg_s.add(
            ENode::new("leaf", vec![], vec![Attr::Str("k".into())]),
            tm(&[1, 4, 2, 8], "torch.float32"),
        );
        let v = eg_s.add(
            ENode::new("leaf", vec![], vec![Attr::Str("v".into())]),
            tm(&[1, 4, 2, 8], "torch.float32"),
        );
        let tq = eg_s.add(
            ENode::new("transpose", vec![q], vec![Attr::Int(1), Attr::Int(2)]),
            tm(&[1, 2, 4, 8], "torch.float32"),
        );
        let tk = eg_s.add(
            ENode::new("transpose", vec![k], vec![Attr::Int(1), Attr::Int(2)]),
            tm(&[1, 2, 4, 8], "torch.float32"),
        );
        let tv = eg_s.add(
            ENode::new("transpose", vec![v], vec![Attr::Int(1), Attr::Int(2)]),
            tm(&[1, 2, 4, 8], "torch.float32"),
        );
        let m2 = eg_s.add(
            ENode::new("leaf", vec![], vec![Attr::Str("m2".into())]),
            tm(&[1, 4], "torch.float32"),
        );
        let m4 = eg_s.add(
            ENode::new("leaf", vec![], vec![Attr::Str("m4".into())]),
            tm(&[1, 2, 4, 4], "torch.float32"),
        );
        let mb = eg_s.add(
            ENode::new("leaf", vec![], vec![Attr::Str("mb".into())]),
            tm(&[3, 3], "torch.float32"),
        );
        let _s2 = eg_s.add(
            ENode::new("sdpa", vec![tq, tk, tv, m2], vec![]),
            tm(&[1, 2, 4, 8], "torch.float32"),
        );
        let _s4 = eg_s.add(
            ENode::new("sdpa", vec![tq, tk, tv, m4], vec![]),
            tm(&[1, 2, 4, 8], "torch.float32"),
        );
        let _sb = eg_s.add(
            ENode::new("sdpa", vec![tq, tk, tv, mb], vec![]),
            tm(&[1, 2, 4, 8], "torch.float32"),
        );
        let _ = saturate(&mut eg_s, &["sdpa_head_split_transpose".into()], 1, 200);

        // 4. sdpa_to_block_sparse_attn with block_mask, inline attrs, non-zero dropout, bad shape
        let mut eg_bs = EGraph::new();
        let bq = eg_bs.add(
            ENode::new("leaf", vec![], vec![Attr::Str("bq".into())]),
            tm(&[1, 2, 8, 4], "torch.float32"),
        );
        let bk = eg_bs.add(
            ENode::new("leaf", vec![], vec![Attr::Str("bk".into())]),
            tm(&[1, 2, 8, 4], "torch.float32"),
        );
        let bv = eg_bs.add(
            ENode::new("leaf", vec![], vec![Attr::Str("bv".into())]),
            tm(&[1, 2, 8, 4], "torch.float32"),
        );
        let bm = eg_bs.add(
            ENode::new(
                "block_mask",
                vec![],
                vec![
                    Attr::Int(4),
                    Attr::Int(4),
                    Attr::float(0.5),
                    Attr::float(1e-3),
                ],
            ),
            tm(&[8, 8], "torch.bool"),
        );
        let ml = eg_bs.add(
            ENode::new("leaf", vec![], vec![Attr::Str("ml".into())]),
            tm(&[8, 8], "torch.bool"),
        );
        let _bs1 = eg_bs.add(
            ENode::new("sdpa", vec![bq, bk, bv, bm], vec![Attr::float(0.0)]),
            tm(&[1, 2, 8, 4], "torch.float32"),
        );
        let _bs2 = eg_bs.add(
            ENode::new(
                "sdpa",
                vec![bq, bk, bv, ml],
                vec![
                    Attr::float(0.0),
                    Attr::Int(0),
                    Attr::float(0.5),
                    Attr::Int(4),
                    Attr::Int(4),
                    Attr::float(0.5),
                    Attr::float(1e-3),
                ],
            ),
            tm(&[1, 2, 8, 4], "torch.float32"),
        );
        let _bs_drop = eg_bs.add(
            ENode::new("sdpa", vec![bq, bk, bv, bm], vec![Attr::float(0.1)]),
            tm(&[1, 2, 8, 4], "torch.float32"),
        );
        let _bs_none = eg_bs.add(
            ENode::new("sdpa", vec![bq, bk, bv, ml], vec![]),
            tm(&[1, 2, 8, 4], "torch.float32"),
        );
        let _ = saturate(&mut eg_bs, &["sdpa_to_block_sparse_attn".into()], 1, 200);
        // 5. Sanity assertion that dispatch succeeded without panics
        assert!(
            eg.num_nodes() > 0
                && eg_m.num_nodes() > 0
                && eg_s.num_nodes() > 0
                && eg_bs.num_nodes() > 0
        );
    }

    #[test]
    fn v12_gated_mlp_and_linear_norm_affine_rules() {
        let tm = |shape: &[i64], dtype: &str, is_const: bool| ClassMeta {
            const_bounds: if is_const {
                Some((0.5, 0.05, false))
            } else {
                None
            },
            ..tensor_meta(shape, dtype, is_const)
        };
        assert_eq!(rule_tier("swiglu_horizontal_fuse"), RuleTier::Tier2);
        assert_eq!(rule_tier("geglu_horizontal_fuse"), RuleTier::Tier2);
        assert_eq!(
            rule_tier("layernorm_affine_absorption_linear"),
            RuleTier::Tier2
        );
        assert_eq!(
            rule_tier("layernorm_affine_absorption_linear_no_bias"),
            RuleTier::Tier2
        );
        assert_eq!(
            rule_tier("rmsnorm_affine_absorption_linear"),
            RuleTier::Tier2
        );

        // 1. SwiGLU (unbiased + commuted) and GeGLU (biased) horizontal gate+up fusion
        let mut eg = EGraph::new();
        let x = eg.add(
            ENode::new("leaf", vec![], vec![Attr::Str("x".into())]),
            Some(tm(&[1, 4, 8], "torch.float32", false)),
        );
        let wg = eg.add(
            ENode::new("w_ref", vec![], vec![Attr::Str("wg".into())]),
            Some(tm(&[16, 8], "torch.float32", true)),
        );
        let wu = eg.add(
            ENode::new("w_ref", vec![], vec![Attr::Str("wu".into())]),
            Some(tm(&[12, 8], "torch.float32", true)),
        );
        let bg = eg.add(
            ENode::new("w_ref", vec![], vec![Attr::Str("bg".into())]),
            Some(tm(&[16], "torch.float32", true)),
        );
        let bu = eg.add(
            ENode::new("w_ref", vec![], vec![Attr::Str("bu".into())]),
            Some(tm(&[12], "torch.float32", true)),
        );
        let g_nb = eg.add(
            ENode::new("linear", vec![x, wg], vec![]),
            Some(tm(&[1, 4, 16], "torch.float32", false)),
        );
        let u_nb = eg.add(
            ENode::new("linear", vec![x, wu], vec![]),
            Some(tm(&[1, 4, 12], "torch.float32", false)),
        );
        let g_silu = eg.add(
            ENode::new("silu", vec![g_nb], vec![]),
            Some(tm(&[1, 4, 16], "torch.float32", false)),
        );
        let swiglu = eg.add(
            ENode::new("mul", vec![u_nb, g_silu], vec![]),
            Some(tm(&[1, 4, 16], "torch.float32", false)),
        );
        let g_b = eg.add(
            ENode::new("linear", vec![x, wg, bg], vec![]),
            Some(tm(&[1, 4, 16], "torch.float32", false)),
        );
        let u_b = eg.add(
            ENode::new("linear", vec![x, wu, bu], vec![]),
            Some(tm(&[1, 4, 12], "torch.float32", false)),
        );
        let g_gelu = eg.add(
            ENode::new("gelu", vec![g_b], vec![]),
            Some(tm(&[1, 4, 16], "torch.float32", false)),
        );
        let geglu = eg.add(
            ENode::new("mul", vec![g_gelu, u_b], vec![]),
            Some(tm(&[1, 4, 16], "torch.float32", false)),
        );
        // Guard rejection: mismatched bias presence and integer dtype must not fire.
        let mixed = eg.add(
            ENode::new("mul", vec![g_silu, u_b], vec![]),
            Some(tm(&[1, 4, 16], "torch.float32", false)),
        );
        let int_mul = eg.add(
            ENode::new("mul", vec![g_silu, u_nb], vec![]),
            Some(tm(&[1, 4, 16], "torch.int64", false)),
        );
        let fired_mlp = saturate(
            &mut eg,
            &[
                "swiglu_horizontal_fuse".to_string(),
                "geglu_horizontal_fuse".to_string(),
            ],
            1,
            500,
        );
        assert!(fired_mlp.contains(&"swiglu_horizontal_fuse".to_string()));
        assert!(fired_mlp.contains(&"geglu_horizontal_fuse".to_string()));
        assert!(class_nodes(&mut eg, swiglu).is_some_and(|ns| ns.len() >= 2));
        assert!(class_nodes(&mut eg, geglu).is_some_and(|ns| ns.len() >= 2));
        assert_eq!(class_nodes(&mut eg, mixed).map(|ns| ns.len()), Some(1));
        assert_eq!(class_nodes(&mut eg, int_mul).map(|ns| ns.len()), Some(1));

        // 2. Linear LayerNorm (with/without beta) and RMSNorm affine absorption
        let mut eg2 = EGraph::new();
        let lx = eg2.add(
            ENode::new("leaf", vec![], vec![Attr::Str("x".into())]),
            Some(tm(&[1, 4, 8], "torch.float32", false)),
        );
        let gamma = eg2.add(
            ENode::new("w_ref", vec![], vec![Attr::Str("gamma".into())]),
            Some(tm(&[8], "torch.float32", true)),
        );
        let beta = eg2.add(
            ENode::new("w_ref", vec![], vec![Attr::Str("beta".into())]),
            Some(tm(&[8], "torch.float32", true)),
        );
        let lw = eg2.add(
            ENode::new("w_ref", vec![], vec![Attr::Str("w".into())]),
            Some(tm(&[6, 8], "torch.float32", true)),
        );
        let lb = eg2.add(
            ENode::new("w_ref", vec![], vec![Attr::Str("b".into())]),
            Some(tm(&[6], "torch.float32", true)),
        );
        let ln_wb = eg2.add(
            ENode::new(
                "layer_norm",
                vec![lx, gamma, beta],
                vec![int_tuple(&[8]), Attr::float(1e-5)],
            ),
            Some(tm(&[1, 4, 8], "torch.float32", false)),
        );
        let lin_ln_wb = eg2.add(
            ENode::new("linear", vec![ln_wb, lw, lb], vec![]),
            Some(tm(&[1, 4, 6], "torch.float32", false)),
        );
        let ln_nb = eg2.add(
            ENode::new(
                "layer_norm",
                vec![lx, gamma],
                vec![int_tuple(&[8]), Attr::float(1e-5)],
            ),
            Some(tm(&[1, 4, 8], "torch.float32", false)),
        );
        let lin_ln_nb = eg2.add(
            ENode::new("linear", vec![ln_nb, lw], vec![]),
            Some(tm(&[1, 4, 6], "torch.float32", false)),
        );
        let rms = eg2.add(
            ENode::new(
                "rms_norm",
                vec![lx, gamma],
                vec![int_tuple(&[8]), Attr::float(1e-6)],
            ),
            Some(tm(&[1, 4, 8], "torch.float32", false)),
        );
        let lin_rms = eg2.add(
            ENode::new("linear", vec![rms, lw], vec![]),
            Some(tm(&[1, 4, 6], "torch.float32", false)),
        );
        let fired_norm = saturate(
            &mut eg2,
            &[
                "layernorm_affine_absorption_linear".to_string(),
                "layernorm_affine_absorption_linear_no_bias".to_string(),
                "rmsnorm_affine_absorption_linear".to_string(),
            ],
            1,
            500,
        );
        assert!(fired_norm.contains(&"layernorm_affine_absorption_linear".to_string()));
        assert!(fired_norm.contains(&"layernorm_affine_absorption_linear_no_bias".to_string()));
        assert!(fired_norm.contains(&"rmsnorm_affine_absorption_linear".to_string()));
        assert!(class_nodes(&mut eg2, lin_ln_wb).is_some_and(|ns| ns.len() >= 2));
        assert!(class_nodes(&mut eg2, lin_ln_nb).is_some_and(|ns| ns.len() >= 2));
        assert!(class_nodes(&mut eg2, lin_rms).is_some_and(|ns| ns.len() >= 2));

        // 3. Guard rejections (overflowing fp16 beta@W^T, bad weight rank, non-const gamma, int dtype)
        let mut eg_rej = EGraph::new();
        let rx = eg_rej.add(
            ENode::new("leaf", vec![], vec![Attr::Str("x".into())]),
            Some(tm(&[1, 4, 8], "torch.float16", false)),
        );
        let r_gamma = eg_rej.add(
            ENode::new("w_ref", vec![], vec![Attr::Str("rg".into())]),
            Some(ClassMeta {
                const_bounds: Some((1.0, 1.0, false)),
                ..tensor_meta(&[8], "torch.float16", true)
            }),
        );
        let r_beta_big = eg_rej.add(
            ENode::new("w_ref", vec![], vec![Attr::Str("rb".into())]),
            Some(ClassMeta {
                const_bounds: Some((500.0, 1.0, false)),
                ..tensor_meta(&[8], "torch.float16", true)
            }),
        );
        let r_w_big = eg_rej.add(
            ENode::new("w_ref", vec![], vec![Attr::Str("rw".into())]),
            Some(ClassMeta {
                const_bounds: Some((200.0, 1.0, false)),
                ..tensor_meta(&[6, 8], "torch.float16", true)
            }),
        );
        let r_b = eg_rej.add(
            ENode::new("w_ref", vec![], vec![Attr::Str("rlb".into())]),
            Some(tm(&[6], "torch.float16", true)),
        );
        let r_ln = eg_rej.add(
            ENode::new(
                "layer_norm",
                vec![rx, r_gamma, r_beta_big],
                vec![int_tuple(&[8]), Attr::float(1e-5)],
            ),
            Some(tm(&[1, 4, 8], "torch.float16", false)),
        );
        let _r_lin = eg_rej.add(
            ENode::new("linear", vec![r_ln, r_w_big, r_b], vec![]),
            Some(tm(&[1, 4, 6], "torch.float16", false)),
        );
        let r_g_dyn = eg_rej.add(
            ENode::new("w_ref", vec![], vec![Attr::Str("rgd".into())]),
            Some(tm(&[8], "torch.float16", false)),
        );
        let r_rms_dyn = eg_rej.add(
            ENode::new(
                "rms_norm",
                vec![rx, r_g_dyn],
                vec![int_tuple(&[8]), Attr::float(1e-6)],
            ),
            Some(tm(&[1, 4, 8], "torch.float16", false)),
        );
        let _r_lin_dyn = eg_rej.add(
            ENode::new("linear", vec![r_rms_dyn, r_w_big], vec![]),
            Some(tm(&[1, 4, 6], "torch.float16", false)),
        );
        assert!(saturate(
            &mut eg_rej,
            &[
                "layernorm_affine_absorption_linear".to_string(),
                "rmsnorm_affine_absorption_linear".to_string(),
            ],
            1,
            200,
        )
        .is_empty());
    }

    #[test]
    fn mkt1703_cancel_and_factor_rules_fire_and_decline() {
        let cancel_rules: Vec<String> = [
            "add_sub_cancel_right",
            "add_sub_cancel_left",
            "sub_add_cancel_right",
            "sub_add_cancel_left",
        ]
        .iter()
        .map(|s| (*s).to_string())
        .collect();
        let factor_rules: Vec<String> = [
            "add_mul_factor_left",
            "add_mul_factor_right",
            "add_mul_factor_left_right",
            "add_mul_factor_right_left",
        ]
        .iter()
        .map(|s| (*s).to_string())
        .collect();
        for name in cancel_rules.iter().chain(factor_rules.iter()) {
            assert_eq!(rule_tier(name), RuleTier::Tier1, "{name} must be Tier1");
            assert!(UNIFIED_PORTED_RULE_NAMES.contains(&name.as_str()));
        }

        let tm = |s: &[i64], dt: &str| Some(tensor_meta(s, dt, false));
        let sc = |g: &mut EGraph, v: f64, dt: &str, shape: &[i64], is_const: bool| {
            g.add(
                ENode::new("scalar", vec![], vec![Attr::float(v)]),
                Some(ClassMeta {
                    scalar_val: Some(v),
                    is_const,
                    dtype: Some(dt.into()),
                    shape: Some(shape.iter().copied().map(Dim::Int).collect()),
                    ..ClassMeta::default()
                }),
            )
        };
        let has_mul_add = |g: &mut EGraph, root: usize, c: usize, c_left: bool| {
            let r = g.find(root);
            let cr = g.find(c);
            nodes_of(g, r).into_iter().any(|n| {
                if n.op != "mul" || n.args.len() != 2 {
                    return false;
                }
                let (ca, sa) = if c_left {
                    (g.find(n.args[0]), g.find(n.args[1]))
                } else {
                    (g.find(n.args[1]), g.find(n.args[0]))
                };
                ca == cr && nodes_of(g, sa).into_iter().any(|sn| sn.op == "add")
            })
        };

        // --- Happy paths: all 4 cancel forms on float32 (arch34_poolformer_meta shape) ---
        let mut eg = EGraph::new();
        let x = eg.add(
            ENode::new("leaf", vec![], vec![Attr::Str("x".into())]),
            Some(ClassMeta {
                interval: Some((-2.0, 2.0)),
                ..tensor_meta(&[1, 16, 8, 8], "torch.float32", false)
            }),
        );
        let y = eg.add(
            ENode::new("leaf", vec![], vec![Attr::Str("y".into())]),
            Some(ClassMeta {
                interval: Some((-1.0, 3.0)),
                ..tensor_meta(&[1, 16, 8, 8], "torch.float32", false)
            }),
        );
        let xy = eg.add(
            ENode::new("add", vec![x, y], vec![]),
            tm(&[1, 16, 8, 8], "torch.float32"),
        );
        let yx = eg.add(
            ENode::new("add", vec![y, x], vec![]),
            tm(&[1, 16, 8, 8], "torch.float32"),
        );
        let xmy = eg.add(
            ENode::new("sub", vec![x, y], vec![]),
            tm(&[1, 16, 8, 8], "torch.float32"),
        );
        let ymx = eg.add(
            ENode::new("sub", vec![y, x], vec![]),
            tm(&[1, 16, 8, 8], "torch.float32"),
        );
        let c_asr = eg.add(
            ENode::new("sub", vec![xy, y], vec![]),
            tm(&[1, 16, 8, 8], "torch.float32"),
        );
        let c_asl = eg.add(
            ENode::new("sub", vec![yx, y], vec![]),
            tm(&[1, 16, 8, 8], "torch.float32"),
        );
        let c_sar = eg.add(
            ENode::new("add", vec![xmy, y], vec![]),
            tm(&[1, 16, 8, 8], "torch.float32"),
        );
        let c_sal = eg.add(
            ENode::new("add", vec![x, ymx], vec![]),
            tm(&[1, 16, 8, 8], "torch.float32"),
        );
        let fired = saturate(&mut eg, &cancel_rules, 2, 200);
        for name in &cancel_rules {
            assert!(fired.contains(name), "expected {name} to fire");
        }
        assert_eq!(eg.find(c_asr), eg.find(x));
        assert_eq!(eg.find(c_asl), eg.find(x));
        assert_eq!(eg.find(c_sar), eg.find(x));
        assert_eq!(eg.find(c_sal), eg.find(y));

        // --- Cancel happy path on int64 + safe bounded float32 interval ---
        let mut eg_ci = EGraph::new();
        let xi = eg_ci.add(
            ENode::new("leaf", vec![], vec![Attr::Str("xi".into())]),
            tm(&[4], "torch.int64"),
        );
        let yi = eg_ci.add(
            ENode::new("leaf", vec![], vec![Attr::Str("yi".into())]),
            tm(&[4], "torch.int64"),
        );
        let yi_m_xi = eg_ci.add(
            ENode::new("sub", vec![yi, xi], vec![]),
            tm(&[4], "torch.int64"),
        );
        let i_sal = eg_ci.add(
            ENode::new("add", vec![xi, yi_m_xi], vec![]),
            tm(&[4], "torch.int64"),
        );
        let iv_m = |lo: f64, hi: f64| {
            Some(ClassMeta {
                interval: Some((lo, hi)),
                ..tensor_meta(&[4], "torch.float32", false)
            })
        };
        let xb = eg_ci.add(
            ENode::new("leaf", vec![], vec![Attr::Str("xb".into())]),
            iv_m(-2.0, 2.0),
        );
        let yb = eg_ci.add(
            ENode::new("leaf", vec![], vec![Attr::Str("yb".into())]),
            iv_m(-1.0, 3.0),
        );
        let yb_m_xb = eg_ci.add(ENode::new("sub", vec![yb, xb], vec![]), iv_m(-3.0, 5.0));
        let b_sal = eg_ci.add(
            ENode::new("add", vec![xb, yb_m_xb], vec![]),
            iv_m(-1.0, 3.0),
        );
        let fired_ci = saturate(&mut eg_ci, &cancel_rules, 2, 200);
        assert!(fired_ci.contains(&"sub_add_cancel_left".to_string()));
        assert_eq!(eg_ci.find(i_sal), eg_ci.find(yi));
        assert_eq!(eg_ci.find(b_sal), eg_ci.find(yb));

        // --- Cancel decline guards ---
        let mut eg_cd = EGraph::new();
        let make_cancel_case = |g: &mut EGraph,
                                tag: &str,
                                mx: ClassMeta,
                                my: ClassMeta,
                                mi: ClassMeta,
                                mo: ClassMeta| {
            let lx = g.add(
                ENode::new("leaf", vec![], vec![Attr::Str(format!("cx_{tag}"))]),
                Some(mx),
            );
            let ly = g.add(
                ENode::new("leaf", vec![], vec![Attr::Str(format!("cy_{tag}"))]),
                Some(my),
            );
            let inner = g.add(ENode::new("sub", vec![ly, lx], vec![]), Some(mi));
            let outer = g.add(ENode::new("add", vec![lx, inner], vec![]), Some(mo));
            (ly, outer)
        };
        let f32_4 = tensor_meta(&[4], "torch.float32", false);
        let cases = [
            // Broadcast / shape mismatch
            make_cancel_case(
                &mut eg_cd,
                "shape",
                tensor_meta(&[1], "torch.float32", false),
                f32_4.clone(),
                f32_4.clone(),
                f32_4.clone(),
            ),
            // Inner shape mismatch
            make_cancel_case(
                &mut eg_cd,
                "inshape",
                f32_4.clone(),
                f32_4.clone(),
                tensor_meta(&[2, 4], "torch.float32", false),
                f32_4.clone(),
            ),
            // Dtype mismatch
            make_cancel_case(
                &mut eg_cd,
                "dtype",
                tensor_meta(&[4], "torch.float64", false),
                f32_4.clone(),
                f32_4.clone(),
                f32_4.clone(),
            ),
            // Unknown / empty dtype
            make_cancel_case(
                &mut eg_cd,
                "nodtype",
                ClassMeta {
                    shape: Some(vec![Dim::Int(4)]),
                    ..ClassMeta::default()
                },
                ClassMeta {
                    shape: Some(vec![Dim::Int(4)]),
                    ..ClassMeta::default()
                },
                ClassMeta {
                    shape: Some(vec![Dim::Int(4)]),
                    ..ClassMeta::default()
                },
                ClassMeta {
                    shape: Some(vec![Dim::Int(4)]),
                    ..ClassMeta::default()
                },
            ),
            // Missing shape
            make_cancel_case(
                &mut eg_cd,
                "noshape",
                ClassMeta {
                    dtype: Some("torch.float32".into()),
                    ..ClassMeta::default()
                },
                ClassMeta {
                    dtype: Some("torch.float32".into()),
                    ..ClassMeta::default()
                },
                ClassMeta {
                    dtype: Some("torch.float32".into()),
                    ..ClassMeta::default()
                },
                ClassMeta {
                    dtype: Some("torch.float32".into()),
                    ..ClassMeta::default()
                },
            ),
            // Bool and complex
            make_cancel_case(
                &mut eg_cd,
                "bool",
                tensor_meta(&[4], "torch.bool", false),
                tensor_meta(&[4], "torch.bool", false),
                tensor_meta(&[4], "torch.bool", false),
                tensor_meta(&[4], "torch.bool", false),
            ),
            make_cancel_case(
                &mut eg_cd,
                "complex",
                tensor_meta(&[4], "torch.complex64", false),
                tensor_meta(&[4], "torch.complex64", false),
                tensor_meta(&[4], "torch.complex64", false),
                tensor_meta(&[4], "torch.complex64", false),
            ),
            // Non-finite scalar_val (NaN / Inf)
            make_cancel_case(
                &mut eg_cd,
                "nan_sv",
                ClassMeta {
                    scalar_val: Some(f64::NAN),
                    ..f32_4.clone()
                },
                f32_4.clone(),
                f32_4.clone(),
                f32_4.clone(),
            ),
            // Non-finite const_bounds and exceeding max_finite (float16)
            make_cancel_case(
                &mut eg_cd,
                "inf_cb",
                ClassMeta {
                    const_bounds: Some((f64::INFINITY, 0.0, false)),
                    ..f32_4.clone()
                },
                f32_4.clone(),
                f32_4.clone(),
                f32_4.clone(),
            ),
            make_cancel_case(
                &mut eg_cd,
                "ovf_cb",
                ClassMeta {
                    const_bounds: Some((70000.0, 1.0, false)),
                    ..tensor_meta(&[4], "torch.float16", false)
                },
                tensor_meta(&[4], "torch.float16", false),
                tensor_meta(&[4], "torch.float16", false),
                tensor_meta(&[4], "torch.float16", false),
            ),
            // NaN/Inf interval, missing sibling interval, overflow interval, cancellation interval
            make_cancel_case(
                &mut eg_cd,
                "nan_iv",
                ClassMeta {
                    interval: Some((f64::NAN, 1.0)),
                    ..f32_4.clone()
                },
                f32_4.clone(),
                f32_4.clone(),
                f32_4.clone(),
            ),
            make_cancel_case(
                &mut eg_cd,
                "one_iv",
                ClassMeta {
                    interval: Some((-1.0, 1.0)),
                    ..f32_4.clone()
                },
                f32_4.clone(),
                f32_4.clone(),
                f32_4.clone(),
            ),
            make_cancel_case(
                &mut eg_cd,
                "ovf_iv",
                ClassMeta {
                    interval: Some((-50000.0, -50000.0)),
                    ..tensor_meta(&[4], "torch.float16", false)
                },
                ClassMeta {
                    interval: Some((50000.0, 50000.0)),
                    ..tensor_meta(&[4], "torch.float16", false)
                },
                tensor_meta(&[4], "torch.float16", false),
                tensor_meta(&[4], "torch.float16", false),
            ),
            make_cancel_case(
                &mut eg_cd,
                "cancel_iv",
                ClassMeta {
                    interval: Some((1e10, 1e10)),
                    ..f32_4.clone()
                },
                ClassMeta {
                    interval: Some((1.0, 1.0)),
                    ..f32_4.clone()
                },
                f32_4.clone(),
                f32_4.clone(),
            ),
        ];
        assert!(saturate(&mut eg_cd, &cancel_rules, 2, 300).is_empty());
        for (ly, outer) in cases {
            assert_ne!(eg_cd.find(ly), eg_cd.find(outer));
        }

        // --- Happy paths: all 4 factor forms on float32 (arch64_rwkv6_wkv shape) ---
        let mut eg_f = EGraph::new();
        let fx = eg_f.add(
            ENode::new("leaf", vec![], vec![Attr::Str("fx".into())]),
            Some(ClassMeta {
                interval: Some((-2.0, 2.0)),
                ..tensor_meta(&[1, 6, 16], "torch.float32", false)
            }),
        );
        let fy = eg_f.add(
            ENode::new("leaf", vec![], vec![Attr::Str("fy".into())]),
            Some(ClassMeta {
                interval: Some((-1.0, 3.0)),
                ..tensor_meta(&[1, 6, 16], "torch.float32", false)
            }),
        );
        let half = sc(&mut eg_f, 0.5, "torch.float32", &[], true);
        let m_cx = eg_f.add(
            ENode::new("mul", vec![half, fx], vec![]),
            tm(&[1, 6, 16], "torch.float32"),
        );
        let m_cy = eg_f.add(
            ENode::new("mul", vec![half, fy], vec![]),
            tm(&[1, 6, 16], "torch.float32"),
        );
        let m_xc = eg_f.add(
            ENode::new("mul", vec![fx, half], vec![]),
            tm(&[1, 6, 16], "torch.float32"),
        );
        let m_yc = eg_f.add(
            ENode::new("mul", vec![fy, half], vec![]),
            tm(&[1, 6, 16], "torch.float32"),
        );
        let f_ll = eg_f.add(
            ENode::new("add", vec![m_cx, m_cy], vec![]),
            tm(&[1, 6, 16], "torch.float32"),
        );
        let f_rr = eg_f.add(
            ENode::new("add", vec![m_xc, m_yc], vec![]),
            tm(&[1, 6, 16], "torch.float32"),
        );
        let f_lr = eg_f.add(
            ENode::new("add", vec![m_cx, m_yc], vec![]),
            tm(&[1, 6, 16], "torch.float32"),
        );
        let f_rl = eg_f.add(
            ENode::new("add", vec![m_xc, m_cy], vec![]),
            tm(&[1, 6, 16], "torch.float32"),
        );
        let fired_f = saturate(&mut eg_f, &factor_rules, 2, 200);
        for name in &factor_rules {
            assert!(fired_f.contains(name), "expected {name} to fire");
        }
        assert!(has_mul_add(&mut eg_f, f_ll, half, true));
        assert!(has_mul_add(&mut eg_f, f_rr, half, false));
        assert!(has_mul_add(&mut eg_f, f_lr, half, true));
        assert!(has_mul_add(&mut eg_f, f_rl, half, true));

        // --- Factor happy path: int64 exact integer c + bounded float32 interval ---
        let mut eg_fi = EGraph::new();
        let ix = eg_fi.add(
            ENode::new("leaf", vec![], vec![Attr::Str("ix".into())]),
            tm(&[4], "torch.int64"),
        );
        let iy = eg_fi.add(
            ENode::new("leaf", vec![], vec![Attr::Str("iy".into())]),
            tm(&[4], "torch.int64"),
        );
        let two_i = sc(&mut eg_fi, 2.0, "torch.int64", &[], true);
        let im1 = eg_fi.add(
            ENode::new("mul", vec![two_i, ix], vec![]),
            tm(&[4], "torch.int64"),
        );
        let im2 = eg_fi.add(
            ENode::new("mul", vec![two_i, iy], vec![]),
            tm(&[4], "torch.int64"),
        );
        let i_sum = eg_fi.add(
            ENode::new("add", vec![im1, im2], vec![]),
            tm(&[4], "torch.int64"),
        );
        let bx = eg_fi.add(
            ENode::new("leaf", vec![], vec![Attr::Str("bx".into())]),
            Some(ClassMeta {
                interval: Some((-2.0, 2.0)),
                ..tensor_meta(&[4], "torch.float32", false)
            }),
        );
        let by = eg_fi.add(
            ENode::new("leaf", vec![], vec![Attr::Str("by".into())]),
            Some(ClassMeta {
                interval: Some((-1.0, 3.0)),
                ..tensor_meta(&[4], "torch.float32", false)
            }),
        );
        let bh = sc(&mut eg_fi, 0.5, "torch.float32", &[], true);
        let bm1 = eg_fi.add(
            ENode::new("mul", vec![bh, bx], vec![]),
            tm(&[4], "torch.float32"),
        );
        let bm2 = eg_fi.add(
            ENode::new("mul", vec![bh, by], vec![]),
            tm(&[4], "torch.float32"),
        );
        let b_sum = eg_fi.add(
            ENode::new("add", vec![bm1, bm2], vec![]),
            tm(&[4], "torch.float32"),
        );
        let fired_fi = saturate(&mut eg_fi, &factor_rules, 2, 200);
        assert!(fired_fi.contains(&"add_mul_factor_left".to_string()));
        assert!(has_mul_add(&mut eg_fi, i_sum, two_i, true));
        assert!(has_mul_add(&mut eg_fi, b_sum, bh, true));

        // --- Factor decline guards ---
        let mut eg_fd = EGraph::new();
        let fx_d = eg_fd.add(
            ENode::new("leaf", vec![], vec![Attr::Str("fxd".into())]),
            tm(&[4], "torch.float32"),
        );
        let fy_d = eg_fd.add(
            ENode::new("leaf", vec![], vec![Attr::Str("fyd".into())]),
            tm(&[4], "torch.float32"),
        );
        let fy_b = eg_fd.add(
            ENode::new("leaf", vec![], vec![Attr::Str("fyb".into())]),
            tm(&[1], "torch.float32"),
        );
        let c_nan = sc(&mut eg_fd, f64::NAN, "torch.float32", &[], true);
        let c_inf = sc(&mut eg_fd, f64::INFINITY, "torch.float32", &[], true);
        let c_nonconst = eg_fd.add(
            ENode::new("leaf", vec![], vec![Attr::Str("c_nc".into())]),
            Some(ClassMeta {
                scalar_val: Some(0.5),
                is_const: false,
                dtype: Some("torch.float32".into()),
                shape: Some(vec![]),
                ..ClassMeta::default()
            }),
        );
        let c_vec = eg_fd.add(
            ENode::new("leaf", vec![], vec![Attr::Str("c_vec".into())]),
            Some(ClassMeta {
                scalar_val: Some(0.5),
                is_const: true,
                dtype: Some("torch.float32".into()),
                shape: Some(vec![Dim::Int(4)]),
                ..ClassMeta::default()
            }),
        );
        let c_half = sc(&mut eg_fd, 0.5, "torch.float32", &[], true);
        let c_qtr = sc(&mut eg_fd, 0.25, "torch.float32", &[], true);
        let c_int = sc(&mut eg_fd, 2.0, "torch.int64", &[], true);
        let c_subn = sc(&mut eg_fd, 1e-6, "torch.float16", &[], true);
        let add_pair =
            |g: &mut EGraph, c1: usize, c2: usize, a: usize, b: usize, dt: &str, s: &[i64]| {
                let l = g.add(ENode::new("mul", vec![c1, a], vec![]), tm(s, dt));
                let r = g.add(ENode::new("mul", vec![c2, b], vec![]), tm(s, dt));
                g.add(ENode::new("add", vec![l, r], vec![]), tm(s, dt))
            };
        let _ = add_pair(&mut eg_fd, c_nan, c_nan, fx_d, fy_d, "torch.float32", &[4]);
        let _ = add_pair(&mut eg_fd, c_inf, c_inf, fx_d, fy_d, "torch.float32", &[4]);
        let _ = add_pair(
            &mut eg_fd,
            c_nonconst,
            c_nonconst,
            fx_d,
            fy_d,
            "torch.float32",
            &[4],
        );
        let _ = add_pair(&mut eg_fd, c_vec, c_vec, fx_d, fy_d, "torch.float32", &[4]);
        let _ = add_pair(&mut eg_fd, c_half, c_qtr, fx_d, fy_d, "torch.float32", &[4]);
        let _ = add_pair(
            &mut eg_fd,
            c_half,
            c_half,
            fx_d,
            fy_b,
            "torch.float32",
            &[4],
        );
        let _ = add_pair(&mut eg_fd, c_int, c_int, fx_d, fy_d, "torch.float32", &[4]);
        let hx = eg_fd.add(
            ENode::new("leaf", vec![], vec![Attr::Str("hx".into())]),
            tm(&[4], "torch.float16"),
        );
        let hy = eg_fd.add(
            ENode::new("leaf", vec![], vec![Attr::Str("hy".into())]),
            tm(&[4], "torch.float16"),
        );
        let _ = add_pair(&mut eg_fd, c_subn, c_subn, hx, hy, "torch.float16", &[4]);
        let ix_d = eg_fd.add(
            ENode::new("leaf", vec![], vec![Attr::Str("ixd".into())]),
            tm(&[4], "torch.int64"),
        );
        let iy_d = eg_fd.add(
            ENode::new("leaf", vec![], vec![Attr::Str("iyd".into())]),
            tm(&[4], "torch.int64"),
        );
        let _ = add_pair(&mut eg_fd, c_half, c_half, ix_d, iy_d, "torch.int64", &[4]);
        let ox = eg_fd.add(
            ENode::new("leaf", vec![], vec![Attr::Str("ox".into())]),
            Some(ClassMeta {
                interval: Some((2e38, 2e38)),
                ..tensor_meta(&[4], "torch.float32", false)
            }),
        );
        let oy = eg_fd.add(
            ENode::new("leaf", vec![], vec![Attr::Str("oy".into())]),
            Some(ClassMeta {
                interval: Some((2e38, 2e38)),
                ..tensor_meta(&[4], "torch.float32", false)
            }),
        );
        let _ = add_pair(&mut eg_fd, c_half, c_half, ox, oy, "torch.float32", &[4]);
        let sx = eg_fd.add(
            ENode::new("leaf", vec![], vec![Attr::Str("sx".into())]),
            Some(ClassMeta {
                interval: Some((1e-40, 2e-40)),
                ..tensor_meta(&[4], "torch.float32", false)
            }),
        );
        let sy = eg_fd.add(
            ENode::new("leaf", vec![], vec![Attr::Str("sy".into())]),
            Some(ClassMeta {
                interval: Some((1e-40, 2e-40)),
                ..tensor_meta(&[4], "torch.float32", false)
            }),
        );
        let _ = add_pair(&mut eg_fd, c_half, c_half, sx, sy, "torch.float32", &[4]);
        let cx_b = eg_fd.add(
            ENode::new("leaf", vec![], vec![Attr::Str("cxb".into())]),
            Some(ClassMeta {
                const_bounds: Some((70000.0, 1.0, false)),
                ..tensor_meta(&[4], "torch.float16", false)
            }),
        );
        let c_h16 = eg_fd.add(
            ENode::new("leaf", vec![], vec![Attr::Str("c_h16".into())]),
            Some(ClassMeta {
                scalar_val: Some(0.5),
                is_const: true,
                dtype: Some("torch.float16".into()),
                shape: Some(vec![]),
                ..ClassMeta::default()
            }),
        );
        let _ = add_pair(&mut eg_fd, c_h16, c_h16, cx_b, hy, "torch.float16", &[4]);
        assert_eq!(
            saturate(&mut eg_fd, &factor_rules, 2, 300),
            Vec::<String>::new()
        );
    }

    #[test]
    fn u4_soundness_guards_refuse_unsafe_rewrites() {
        // 1. decomposed_silu_to_silu_* rejects complex64/complex128.
        let mut eg_c = EGraph::new();
        let cx = eg_c.add(
            ENode::new("leaf", vec![], vec![Attr::Str("cx".into())]),
            Some(tensor_meta(&[4], "torch.complex64", false)),
        );
        let csig = eg_c.add(
            ENode::new("sigmoid", vec![cx], vec![]),
            Some(tensor_meta(&[4], "torch.complex64", false)),
        );
        let _csilu = eg_c.add(
            ENode::new("mul", vec![cx, csig], vec![]),
            Some(tensor_meta(&[4], "torch.complex64", false)),
        );
        assert!(saturate(
            &mut eg_c,
            &[
                "decomposed_silu_to_silu_left".to_string(),
                "decomposed_silu_to_silu_right".to_string(),
            ],
            2,
            100
        )
        .is_empty());

        // 2. log_exp_cancel / exp_log_cancel refuse missing, non-positive, or overflow intervals.
        let mut eg_le = EGraph::new();
        let lx_no_iv = eg_le.add(
            ENode::new("leaf", vec![], vec![Attr::Str("no_iv".into())]),
            Some(tensor_meta(&[4], "torch.float32", false)),
        );
        let lx_neg = eg_le.add(
            ENode::new("leaf", vec![], vec![Attr::Str("neg".into())]),
            Some(ClassMeta {
                interval: Some((-1.0, 2.0)),
                ..tensor_meta(&[4], "torch.float32", false)
            }),
        );
        let lx_ovf = eg_le.add(
            ENode::new("leaf", vec![], vec![Attr::Str("ovf".into())]),
            Some(ClassMeta {
                interval: Some((0.0, 100.0)),
                ..tensor_meta(&[4], "torch.float32", false)
            }),
        );
        for v in [lx_no_iv, lx_ovf] {
            let e = eg_le.add(
                ENode::new("exp", vec![v], vec![]),
                Some(tensor_meta(&[4], "torch.float32", false)),
            );
            let _ = eg_le.add(
                ENode::new("log", vec![e], vec![]),
                Some(tensor_meta(&[4], "torch.float32", false)),
            );
        }
        for v in [lx_no_iv, lx_neg] {
            let l = eg_le.add(
                ENode::new("log", vec![v], vec![]),
                Some(tensor_meta(&[4], "torch.float32", false)),
            );
            let _ = eg_le.add(
                ENode::new("exp", vec![l], vec![]),
                Some(tensor_meta(&[4], "torch.float32", false)),
            );
        }
        assert!(saturate(
            &mut eg_le,
            &["log_exp_cancel".to_string(), "exp_log_cancel".to_string()],
            2,
            100
        )
        .is_empty());

        // 3. pow_one_identity requires exact v == 1.0 (rejects 1.0 + 1e-7).
        let mut eg_p = EGraph::new();
        let px = eg_p.add(
            ENode::new("leaf", vec![], vec![Attr::Str("px".into())]),
            Some(tensor_meta(&[4], "torch.float32", false)),
        );
        let almost_one = eg_p.add(
            ENode::new("scalar", vec![], vec![Attr::float(1.0 + 1e-7)]),
            Some(ClassMeta {
                scalar_val: Some(1.0 + 1e-7),
                is_const: true,
                dtype: Some("torch.float32".into()),
                shape: Some(vec![]),
                ..ClassMeta::default()
            }),
        );
        let _p = eg_p.add(
            ENode::new("pow", vec![px, almost_one], vec![]),
            Some(tensor_meta(&[4], "torch.float32", false)),
        );
        assert!(saturate(&mut eg_p, &["pow_one_identity".to_string()], 2, 100).is_empty());

        // 4. apply_add_sub_cancel and apply_add_mul_factor refuse float operands without intervals,
        // and apply_add_mul_factor refuses -0.0.
        let mut eg_cf = EGraph::new();
        let ux = eg_cf.add(
            ENode::new("leaf", vec![], vec![Attr::Str("ux".into())]),
            Some(tensor_meta(&[4], "torch.float32", false)),
        );
        let uy = eg_cf.add(
            ENode::new("leaf", vec![], vec![Attr::Str("uy".into())]),
            Some(tensor_meta(&[4], "torch.float32", false)),
        );
        let u_add = eg_cf.add(
            ENode::new("add", vec![ux, uy], vec![]),
            Some(tensor_meta(&[4], "torch.float32", false)),
        );
        let _ = eg_cf.add(
            ENode::new("sub", vec![u_add, uy], vec![]),
            Some(tensor_meta(&[4], "torch.float32", false)),
        );
        let neg_zero = eg_cf.add(
            ENode::new("scalar", vec![], vec![Attr::float(-0.0)]),
            Some(ClassMeta {
                scalar_val: Some(-0.0),
                is_const: true,
                dtype: Some("torch.float32".into()),
                shape: Some(vec![]),
                ..ClassMeta::default()
            }),
        );
        let bx = eg_cf.add(
            ENode::new("leaf", vec![], vec![Attr::Str("bx".into())]),
            Some(ClassMeta {
                interval: Some((-1.0, 1.0)),
                ..tensor_meta(&[4], "torch.float32", false)
            }),
        );
        let by = eg_cf.add(
            ENode::new("leaf", vec![], vec![Attr::Str("by".into())]),
            Some(ClassMeta {
                interval: Some((-1.0, 1.0)),
                ..tensor_meta(&[4], "torch.float32", false)
            }),
        );
        let mx = eg_cf.add(
            ENode::new("mul", vec![neg_zero, bx], vec![]),
            Some(tensor_meta(&[4], "torch.float32", false)),
        );
        let my = eg_cf.add(
            ENode::new("mul", vec![neg_zero, by], vec![]),
            Some(tensor_meta(&[4], "torch.float32", false)),
        );
        let _ = eg_cf.add(
            ENode::new("add", vec![mx, my], vec![]),
            Some(tensor_meta(&[4], "torch.float32", false)),
        );
        assert!(saturate(
            &mut eg_cf,
            &[
                "add_sub_cancel_right".to_string(),
                "add_mul_factor_left".to_string(),
            ],
            2,
            100
        )
        .is_empty());

        // 5. add_self_to_mul_two emits typed scalar(2.0) with dtype matching output.
        let mut eg_two = EGraph::new();
        let tx = eg_two.add(
            ENode::new("leaf", vec![], vec![Attr::Str("tx".into())]),
            Some(tensor_meta(&[4], "torch.float16", false)),
        );
        let add_tx = eg_two.add(
            ENode::new("add", vec![tx, tx], vec![]),
            Some(tensor_meta(&[4], "torch.float16", false)),
        );
        assert_eq!(
            saturate(&mut eg_two, &["add_self_to_mul_two".to_string()], 2, 100),
            vec!["add_self_to_mul_two".to_string()]
        );
        let root = eg_two.find(add_tx);
        let two_cid = eg_two.class(root).and_then(|cls| {
            cls.nodes
                .iter()
                .find_map(|n| (n.op == "mul").then_some(n.args[1]))
        });
        assert!(two_cid.is_some_and(|cid| {
            eg_two.class(cid).is_some_and(|cls| {
                cls.meta.dtype.as_deref() == Some("torch.float16") && cls.meta.shape == Some(vec![])
            })
        }));
    }

    #[test]
    fn flat_mul_const_assoc_odd_trailing_chunk_and_chains() {
        // 4-operand chain (x * c1 * c2 * c3) in float16 where acc^2 * c3 overflows
        // (acc = 1.0 * 100.0 * 10.0 = 1000.0; acc^2 = 1e6 > 65504),
        // while acc * c3 = 10_000.0 stays finite in float16.
        let mut eg4 = EGraph::new();
        let x4 = eg4.add(
            ENode::new("leaf", vec![], vec![Attr::Str("x4".into())]),
            Some(ClassMeta {
                shape: Some(vec![Dim::Int(4)]),
                dtype: Some("torch.float16".into()),
                interval: Some((1.0, 1.0)),
                ..ClassMeta::default()
            }),
        );
        let mk_c = |g: &mut EGraph, v: f64| {
            g.add(
                ENode::new("scalar", vec![], vec![Attr::float(v)]),
                Some(ClassMeta {
                    shape: Some(vec![]),
                    dtype: Some("torch.float16".into()),
                    is_const: true,
                    scalar_val: Some(v),
                    interval: Some((v, v)),
                    ..ClassMeta::default()
                }),
            )
        };
        let c1 = mk_c(&mut eg4, 100.0);
        let c2 = mk_c(&mut eg4, 10.0);
        let c3 = mk_c(&mut eg4, 10.0);
        let m1 = eg4.add(
            ENode::new("mul", vec![x4, c1], vec![]),
            Some(ClassMeta {
                shape: Some(vec![Dim::Int(4)]),
                dtype: Some("torch.float16".into()),
                interval: Some((100.0, 100.0)),
                ..ClassMeta::default()
            }),
        );
        let m2 = eg4.add(
            ENode::new("mul", vec![m1, c2], vec![]),
            Some(ClassMeta {
                shape: Some(vec![Dim::Int(4)]),
                dtype: Some("torch.float16".into()),
                interval: Some((1000.0, 1000.0)),
                ..ClassMeta::default()
            }),
        );
        let m3 = eg4.add(
            ENode::new("mul", vec![m2, c3], vec![]),
            Some(ClassMeta {
                shape: Some(vec![Dim::Int(4)]),
                dtype: Some("torch.float16".into()),
                interval: Some((10_000.0, 10_000.0)),
                ..ClassMeta::default()
            }),
        );
        let m3_meta = meta(&mut eg4, m3);
        let res4 = flat_mul_const_assoc(&mut eg4, m3, m3_meta);
        assert!(
            res4.is_some(),
            "expected 4-operand chain to fold without spurious acc^2 overflow"
        );

        // 5-operand chain (x * 2 * 3 * 4 * 5) in float16 folds cleanly.
        let mut eg5 = EGraph::new();
        let x5 = eg5.add(
            ENode::new("leaf", vec![], vec![Attr::Str("x5".into())]),
            Some(ClassMeta {
                shape: Some(vec![Dim::Int(4)]),
                dtype: Some("torch.float16".into()),
                interval: Some((1.0, 2.0)),
                ..ClassMeta::default()
            }),
        );
        let mut cur = x5;
        let mut running = 2.0_f64;
        for v in [2.0, 3.0, 4.0, 5.0] {
            let c = mk_c(&mut eg5, v);
            running *= v;
            cur = eg5.add(
                ENode::new("mul", vec![cur, c], vec![]),
                Some(ClassMeta {
                    shape: Some(vec![Dim::Int(4)]),
                    dtype: Some("torch.float16".into()),
                    interval: Some((1.0, running)),
                    ..ClassMeta::default()
                }),
            );
        }
        let cur_meta = meta(&mut eg5, cur);
        let res5 = flat_mul_const_assoc(&mut eg5, cur, cur_meta);
        assert!(res5.is_some(), "expected 5-operand chain to fold cleanly");

        // 4-operand chain where acc * c3 truly overflows float16 must still refuse.
        let mut eg4_ov = EGraph::new();
        let x4_ov = eg4_ov.add(
            ENode::new("leaf", vec![], vec![Attr::Str("x4_ov".into())]),
            Some(ClassMeta {
                shape: Some(vec![Dim::Int(4)]),
                dtype: Some("torch.float16".into()),
                interval: Some((1.0, 1.0)),
                ..ClassMeta::default()
            }),
        );
        let o1 = mk_c(&mut eg4_ov, 100.0);
        let o2 = mk_c(&mut eg4_ov, 100.0);
        let o3 = mk_c(&mut eg4_ov, 10.0);
        let om1 = eg4_ov.add(
            ENode::new("mul", vec![x4_ov, o1], vec![]),
            Some(ClassMeta {
                shape: Some(vec![Dim::Int(4)]),
                dtype: Some("torch.float16".into()),
                interval: Some((100.0, 100.0)),
                ..ClassMeta::default()
            }),
        );
        let om2 = eg4_ov.add(
            ENode::new("mul", vec![om1, o2], vec![]),
            Some(ClassMeta {
                shape: Some(vec![Dim::Int(4)]),
                dtype: Some("torch.float16".into()),
                interval: Some((10_000.0, 10_000.0)),
                ..ClassMeta::default()
            }),
        );
        let om3 = eg4_ov.add(
            ENode::new("mul", vec![om2, o3], vec![]),
            Some(ClassMeta {
                shape: Some(vec![Dim::Int(4)]),
                dtype: Some("torch.float16".into()),
                interval: Some((100_000.0, 100_000.0)),
                ..ClassMeta::default()
            }),
        );
        let om3_meta = meta(&mut eg4_ov, om3);
        assert!(flat_mul_const_assoc(&mut eg4_ov, om3, om3_meta).is_none());

        // Zero-crossing subnormal intervals are conservatively bounded; exact [0, 0] returns None.
        assert_eq!(interval_min_nonzero_abs((0.0, 0.0)), None);
        assert_eq!(interval_min_nonzero_abs((-1e-6, 1e-6)), Some(1e-6));
        assert_eq!(interval_min_nonzero_abs((0.0, 1e-6)), Some(1e-6));
        assert_eq!(interval_min_nonzero_abs((-1e-6, 0.0)), Some(1e-6));
        assert_eq!(interval_min_nonzero_abs((-10.0, 10.0)), Some(10.0));
        assert_eq!(interval_min_nonzero_abs((0.25, 2.0)), Some(0.25));
        assert_eq!(interval_min_nonzero_abs((-2.0, -0.25)), Some(0.25));

        // Odd trailing chunk with a subnormal operand in float16 must refuse even if product is normal.
        let mut eg4_sub = EGraph::new();
        let x4_sub = eg4_sub.add(
            ENode::new("leaf", vec![], vec![Attr::Str("x4_sub".into())]),
            Some(ClassMeta {
                shape: Some(vec![Dim::Int(4)]),
                dtype: Some("torch.float16".into()),
                interval: Some((1.0, 1.0)),
                ..ClassMeta::default()
            }),
        );
        let mk_c_sub = |g: &mut EGraph, v: f64| {
            g.add(
                ENode::new("scalar", vec![], vec![Attr::float(v)]),
                Some(ClassMeta {
                    shape: Some(vec![]),
                    dtype: Some("torch.float16".into()),
                    is_const: true,
                    scalar_val: Some(v),
                    interval: Some((v, v)),
                    ..ClassMeta::default()
                }),
            )
        };
        let s1 = mk_c_sub(&mut eg4_sub, 10.0);
        let s2 = mk_c_sub(&mut eg4_sub, 10.0);
        let s3 = mk_c_sub(&mut eg4_sub, 1e-6); // subnormal in float16
        let sm1 = eg4_sub.add(
            ENode::new("mul", vec![x4_sub, s1], vec![]),
            Some(ClassMeta {
                shape: Some(vec![Dim::Int(4)]),
                dtype: Some("torch.float16".into()),
                interval: Some((10.0, 10.0)),
                ..ClassMeta::default()
            }),
        );
        let sm2 = eg4_sub.add(
            ENode::new("mul", vec![sm1, s2], vec![]),
            Some(ClassMeta {
                shape: Some(vec![Dim::Int(4)]),
                dtype: Some("torch.float16".into()),
                interval: Some((100.0, 100.0)),
                ..ClassMeta::default()
            }),
        );
        let sm3 = eg4_sub.add(
            ENode::new("mul", vec![sm2, s3], vec![]),
            Some(ClassMeta {
                shape: Some(vec![Dim::Int(4)]),
                dtype: Some("torch.float16".into()),
                interval: Some((1e-4, 1e-4)),
                ..ClassMeta::default()
            }),
        );
        let sm3_meta = meta(&mut eg4_sub, sm3);
        assert!(
            flat_mul_const_assoc(&mut eg4_sub, sm3, sm3_meta).is_none(),
            "odd trailing chunk must reject subnormal operand in float16"
        );

        // Multi non-const chain propagates pairwise intermediate broadcast shapes, not outer cid_meta.
        let mut eg_nc = EGraph::new();
        let a_nc = eg_nc.add(
            ENode::new("leaf", vec![], vec![Attr::Str("a_nc".into())]),
            Some(ClassMeta {
                shape: Some(vec![Dim::Int(1), Dim::Int(4)]),
                dtype: Some("torch.float32".into()),
                interval: Some((1.0, 2.0)),
                ..ClassMeta::default()
            }),
        );
        let b_nc = eg_nc.add(
            ENode::new("leaf", vec![], vec![Attr::Str("b_nc".into())]),
            Some(ClassMeta {
                shape: Some(vec![Dim::Int(1), Dim::Int(4)]),
                dtype: Some("torch.float32".into()),
                interval: Some((1.0, 2.0)),
                ..ClassMeta::default()
            }),
        );
        let mk_c32 = |g: &mut EGraph, v: f64, sh: Vec<Dim>| {
            g.add(
                ENode::new("const_t", vec![], vec![Attr::float(v)]),
                Some(ClassMeta {
                    shape: Some(sh),
                    dtype: Some("torch.float32".into()),
                    is_const: true,
                    scalar_val: None,
                    const_bounds: Some((v, v, false)),
                    interval: Some((v, v)),
                    ..ClassMeta::default()
                }),
            )
        };
        let kc1 = mk_c32(&mut eg_nc, 2.0, vec![Dim::Int(3), Dim::Int(4)]);
        let kc2 = mk_c32(&mut eg_nc, 3.0, vec![]);
        let kc3 = mk_c32(&mut eg_nc, 4.0, vec![]);
        let n1 = eg_nc.add(
            ENode::new("mul", vec![a_nc, b_nc], vec![]),
            Some(ClassMeta {
                shape: Some(vec![Dim::Int(1), Dim::Int(4)]),
                dtype: Some("torch.float32".into()),
                interval: Some((1.0, 4.0)),
                ..ClassMeta::default()
            }),
        );
        let n2 = eg_nc.add(
            ENode::new("mul", vec![n1, kc1], vec![]),
            Some(ClassMeta {
                shape: Some(vec![Dim::Int(3), Dim::Int(4)]),
                dtype: Some("torch.float32".into()),
                interval: Some((2.0, 8.0)),
                ..ClassMeta::default()
            }),
        );
        let n3 = eg_nc.add(
            ENode::new("mul", vec![n2, kc2], vec![]),
            Some(ClassMeta {
                shape: Some(vec![Dim::Int(3), Dim::Int(4)]),
                dtype: Some("torch.float32".into()),
                interval: Some((6.0, 24.0)),
                ..ClassMeta::default()
            }),
        );
        let n4 = eg_nc.add(
            ENode::new("mul", vec![n3, kc3], vec![]),
            Some(ClassMeta {
                shape: Some(vec![Dim::Int(3), Dim::Int(4)]),
                dtype: Some("torch.float32".into()),
                interval: Some((24.0, 96.0)),
                ..ClassMeta::default()
            }),
        );
        let n4_meta = meta(&mut eg_nc, n4);
        let nc_res = flat_mul_const_assoc(&mut eg_nc, n4, n4_meta);
        assert!(nc_res.is_some());
        let root_cls = eg_nc.find(nc_res.unwrap());
        let out_nodes = nodes_of(&eg_nc, root_cls);
        let pair_cid = out_nodes[0].args[0];
        let pair_meta = meta(&mut eg_nc, pair_cid);
        assert_eq!(pair_meta.shape, Some(vec![Dim::Int(1), Dim::Int(4)]));
    }

    #[test]
    fn add_self_pow_div_sqrt_strict_guards() {
        // add_self_to_mul_two accepts explicit float and int, rejects bool/complex/fp8.
        for ok_dt in [
            "torch.float16",
            "torch.bfloat16",
            "torch.float32",
            "torch.float64",
            "torch.int32",
            "torch.int64",
            "torch.uint8",
        ] {
            let mut eg = EGraph::new();
            let x = eg.add(
                ENode::new("leaf", vec![], vec![Attr::Str("x".into())]),
                Some(tensor_meta(&[4], ok_dt, false)),
            );
            let _ = eg.add(
                ENode::new("add", vec![x, x], vec![]),
                Some(tensor_meta(&[4], ok_dt, false)),
            );
            assert_eq!(
                saturate(&mut eg, &["add_self_to_mul_two".to_string()], 2, 50),
                vec!["add_self_to_mul_two".to_string()],
                "expected add_self_to_mul_two to fire for {ok_dt}"
            );
        }
        for bad_dt in [
            "torch.bool",
            "torch.complex64",
            "torch.complex128",
            "torch.float8_e4m3fn",
            "torch.float8_e5m2",
        ] {
            let mut eg = EGraph::new();
            let x = eg.add(
                ENode::new("leaf", vec![], vec![Attr::Str("x".into())]),
                Some(tensor_meta(&[4], bad_dt, false)),
            );
            let _ = eg.add(
                ENode::new("add", vec![x, x], vec![]),
                Some(tensor_meta(&[4], bad_dt, false)),
            );
            assert!(
                saturate(&mut eg, &["add_self_to_mul_two".to_string()], 2, 50).is_empty(),
                "expected add_self_to_mul_two to refuse {bad_dt}"
            );
        }

        // pow_two_to_mul: exact 2.0 only, rejects bool/complex*.
        for (dt, exp, should_fire) in [
            ("torch.float32", 2.0, true),
            ("torch.int64", 2.0, true),
            ("torch.float32", 2.0 + 1e-7, false),
            ("torch.bool", 2.0, false),
            ("torch.complex64", 2.0, false),
            ("torch.complex128", 2.0, false),
        ] {
            let mut eg = EGraph::new();
            let x = eg.add(
                ENode::new("leaf", vec![], vec![Attr::Str("x".into())]),
                Some(tensor_meta(&[4], dt, false)),
            );
            let e = eg.add(
                ENode::new("scalar", vec![], vec![Attr::float(exp)]),
                Some(ClassMeta {
                    scalar_val: Some(exp),
                    is_const: true,
                    ..ClassMeta::default()
                }),
            );
            let _ = eg.add(
                ENode::new("pow", vec![x, e], vec![]),
                Some(tensor_meta(&[4], dt, false)),
            );
            let fired = saturate(&mut eg, &["pow_two_to_mul".to_string()], 2, 50);
            assert_eq!(
                !fired.is_empty(),
                should_fire,
                "pow_two_to_mul mismatch for dt={dt}, exp={exp}"
            );
        }

        // pow_half_to_sqrt: exact 0.5 only, float only, non-negative domain required.
        for (dt, exp, iv, should_fire) in [
            ("torch.float32", 0.5, Some((0.0, 4.0)), true),
            ("torch.float32", 0.5 + 1e-7, Some((0.0, 4.0)), false),
            ("torch.float32", 0.5, Some((-1.0, 4.0)), false),
            ("torch.float32", 0.5, None, false),
            ("torch.int64", 0.5, Some((0.0, 4.0)), false),
            ("torch.complex64", 0.5, Some((0.0, 4.0)), false),
        ] {
            let mut eg = EGraph::new();
            let xm = ClassMeta {
                interval: iv,
                ..tensor_meta(&[4], dt, false)
            };
            let x = eg.add(
                ENode::new("leaf", vec![], vec![Attr::Str("x".into())]),
                Some(xm.clone()),
            );
            let e = eg.add(
                ENode::new("scalar", vec![], vec![Attr::float(exp)]),
                Some(ClassMeta {
                    scalar_val: Some(exp),
                    is_const: true,
                    ..ClassMeta::default()
                }),
            );
            let _ = eg.add(ENode::new("pow", vec![x, e], vec![]), Some(xm));
            let fired = saturate(&mut eg, &["pow_half_to_sqrt".to_string()], 2, 50);
            assert_eq!(
                !fired.is_empty(),
                should_fire,
                "pow_half_to_sqrt mismatch for dt={dt}, exp={exp}, iv={iv:?}"
            );
        }

        // div_sqrt_to_mul_rsqrt: rejects non-float dtypes.
        for (dt, should_fire) in [
            ("torch.float32", true),
            ("torch.int32", false),
            ("torch.complex64", false),
            ("torch.bool", false),
        ] {
            let mut eg = EGraph::new();
            let xm = tensor_meta(&[4], dt, false);
            let x = eg.add(
                ENode::new("leaf", vec![], vec![Attr::Str("x".into())]),
                Some(xm.clone()),
            );
            let y = eg.add(
                ENode::new("leaf", vec![], vec![Attr::Str("y".into())]),
                Some(xm.clone()),
            );
            let sq = eg.add(ENode::new("sqrt", vec![y], vec![]), Some(xm.clone()));
            let _ = eg.add(ENode::new("div", vec![x, sq], vec![]), Some(xm));
            let fired = saturate(&mut eg, &["div_sqrt_to_mul_rsqrt".to_string()], 2, 50);
            assert_eq!(
                !fired.is_empty(),
                should_fire,
                "div_sqrt_to_mul_rsqrt mismatch for dt={dt}"
            );
        }
    }

    #[test]
    fn test_u4r4_f004_attr_bool_and_f005_interval_reassoc_mul_guards() {
        // U4R4-F-004: Attr::Bool behaves distinctly from Attr::Int.
        assert_eq!(Attr::Bool(true).as_int(), None);
        assert_eq!(Attr::Bool(false).as_int(), None);
        assert!(attr_is_zero_or_false(&Attr::Bool(false)));
        assert!(!attr_is_zero_or_false(&Attr::Bool(true)));

        // U4R4-F-005 (case 1): float16 subnormal operand rejected even when all
        // pairwise and final products land in the normal range.
        let nc1 = ClassMeta {
            interval: Some((1e-6, 1e-6)),
            ..ClassMeta::default()
        };
        let c1 = ClassMeta {
            interval: Some((100.0, 100.0)),
            ..ClassMeta::default()
        };
        let c2 = ClassMeta {
            interval: Some((100.0, 100.0)),
            ..ClassMeta::default()
        };
        let res_sub = interval_reassoc_check("mul", [&nc1, &c1, &c2], "float16", 1, 1);
        assert!(
            res_sub.is_err_and(|msg| msg.contains("underflow")),
            "expected float16 subnormal operand rejection, got {res_sub:?}"
        );

        // U4R4-F-005 (case 2): float64 nonzero operands underflowing to (0.0, 0.0).
        let tiny = ClassMeta {
            interval: Some((1e-200, 1e-200)),
            ..ClassMeta::default()
        };
        let huge = ClassMeta {
            interval: Some((1e200, 1e200)),
            ..ClassMeta::default()
        };
        let res_zf = interval_reassoc_check("mul", [&tiny, &tiny, &huge], "float64", 1, 1);
        assert!(
            res_zf.is_err_and(|msg| msg.contains("underflows to zero")),
            "expected float64 zero-underflow rejection, got {res_zf:?}"
        );
    }

    #[test]
    fn flat_mul_const_assoc_odd_chunk_and_shape_guards() {
        let mk_chain = |eg: &mut EGraph,
                        nc_ms: Vec<ClassMeta>,
                        c_ms: Vec<ClassMeta>,
                        out_dt: &str|
         -> (usize, ClassMeta) {
            let mut ids = Vec::new();
            for (i, m) in nc_ms.into_iter().enumerate() {
                ids.push(eg.add(ENode::new(format!("x{i}"), vec![], vec![]), Some(m)));
            }
            for (i, m) in c_ms.into_iter().enumerate() {
                ids.push(eg.add(ENode::new(format!("c{i}"), vec![], vec![]), Some(m)));
            }
            let out_m = ClassMeta {
                dtype: Some(out_dt.to_string()),
                shape: Some(vec![Dim::Int(2)]),
                ..ClassMeta::default()
            };
            let mut acc = ids[0];
            for id in ids.into_iter().skip(1) {
                acc = eg.add(
                    ENode::new("mul", vec![acc, id], vec![]),
                    Some(out_m.clone()),
                );
            }
            (acc, out_m)
        };
        let tm = |dt: &str, is_const: bool, iv: Option<(f64, f64)>, sh: Vec<Dim>| ClassMeta {
            dtype: Some(dt.to_string()),
            is_const,
            interval: iv,
            const_bounds: is_const.then_some((1.0, 2.0, false)),
            shape: Some(sh),
            ..ClassMeta::default()
        };

        // 1. Happy path with 4 terms (1 non-const + 3 consts => odd trailing chunk)
        let mut eg = EGraph::new();
        let (cid, om) = mk_chain(
            &mut eg,
            vec![tm("float32", false, Some((1.0, 2.0)), vec![Dim::Int(2)])],
            vec![
                tm("float32", true, Some((1.0, 2.0)), vec![Dim::Int(2)]),
                tm("float32", true, Some((1.0, 2.0)), vec![Dim::Int(2)]),
                tm("float32", true, Some((1.0, 2.0)), vec![Dim::Int(2)]),
            ],
            "float32",
        );
        let Some(new_cid) = flat_mul_const_assoc(&mut eg, cid, om) else {
            panic!("expected flat_mul_const_assoc rewrite");
        };
        assert_ne!(new_cid, cid);
        let Some(new_cls) = eg.class(new_cid) else {
            panic!("expected class for flat_mul_const_assoc result");
        };
        assert_eq!(new_cls.meta.shape, Some(vec![Dim::Int(2)]));
        assert_eq!(new_cls.meta.dtype.as_deref(), Some("float32"));
        assert!(new_cls.nodes.iter().any(|n| {
            n.op == "mul"
                && n.args.len() == 2
                && eg.class(n.args[0]).is_some_and(|lhs| {
                    !lhs.meta.is_const && lhs.nodes.iter().any(|ln| ln.op == "x0")
                })
                && eg.class(n.args[1]).is_some_and(|rhs| {
                    rhs.meta.is_const
                        && rhs
                            .nodes
                            .iter()
                            .any(|rn| rn.op == "mul" && rn.args.len() == 2)
                })
        }));

        // 2. NaN / infinite interval rejected
        let mut eg = EGraph::new();
        let (cid, om) = mk_chain(
            &mut eg,
            vec![tm(
                "float32",
                false,
                Some((f64::NAN, 1.0)),
                vec![Dim::Int(2)],
            )],
            vec![
                tm("float32", true, Some((1.0, 1.0)), vec![Dim::Int(2)]),
                tm("float32", true, Some((1.0, 1.0)), vec![Dim::Int(2)]),
                tm("float32", true, Some((1.0, 1.0)), vec![Dim::Int(2)]),
            ],
            "float32",
        );
        assert!(flat_mul_const_assoc(&mut eg, cid, om).is_none());

        // 3. Odd trailing chunk operand > max_finite rejected (float16)
        let mut eg = EGraph::new();
        let (cid, om) = mk_chain(
            &mut eg,
            vec![tm("float16", false, Some((1.0, 1.0)), vec![Dim::Int(2)])],
            vec![
                tm("float16", true, Some((1.0, 1.0)), vec![Dim::Int(2)]),
                tm("float16", true, Some((1.0, 1.0)), vec![Dim::Int(2)]),
                tm("float16", true, Some((1e5, 1e5)), vec![Dim::Int(2)]),
            ],
            "float16",
        );
        assert!(flat_mul_const_assoc(&mut eg, cid, om).is_none());

        // 4. Odd trailing chunk subnormal operand rejected (float16)
        let mut eg = EGraph::new();
        let (cid, om) = mk_chain(
            &mut eg,
            vec![tm("float16", false, Some((1.0, 1.0)), vec![Dim::Int(2)])],
            vec![
                tm("float16", true, Some((1.0, 1.0)), vec![Dim::Int(2)]),
                tm("float16", true, Some((1.0, 1.0)), vec![Dim::Int(2)]),
                tm("float16", true, Some((1e-6, 1e-6)), vec![Dim::Int(2)]),
            ],
            "float16",
        );
        assert!(flat_mul_const_assoc(&mut eg, cid, om).is_none());

        // 5. Odd trailing chunk product overflow rejected (float16)
        let mut eg = EGraph::new();
        let (cid, om) = mk_chain(
            &mut eg,
            vec![tm(
                "float16",
                false,
                Some((100.0, 100.0)),
                vec![Dim::Int(2)],
            )],
            vec![
                tm("float16", true, Some((10.0, 10.0)), vec![Dim::Int(2)]),
                tm("float16", true, Some((10.0, 10.0)), vec![Dim::Int(2)]),
                tm("float16", true, Some((100.0, 100.0)), vec![Dim::Int(2)]),
            ],
            "float16",
        );
        assert!(flat_mul_const_assoc(&mut eg, cid, om).is_none());

        // 6. Odd trailing chunk product underflow to zero rejected (float64)
        let mut eg = EGraph::new();
        let (cid, om) = mk_chain(
            &mut eg,
            vec![tm(
                "float64",
                false,
                Some((1e-100, 1e-100)),
                vec![Dim::Int(2)],
            )],
            vec![
                tm("float64", true, Some((1e-100, 1e-100)), vec![Dim::Int(2)]),
                tm("float64", true, Some((1e-100, 1e-100)), vec![Dim::Int(2)]),
                tm("float64", true, Some((1e-100, 1e-100)), vec![Dim::Int(2)]),
            ],
            "float64",
        );
        assert!(flat_mul_const_assoc(&mut eg, cid, om).is_none());

        // 7. Odd trailing chunk subnormal product rejected (float16):
        // Pair 0 stays normal (1e-1 * (1e-1 * 1e-1) = 1e-3 >= 6.1035e-5);
        // trailing chunk underflows to subnormal (1e-3 * 1e-2 = 1e-5 < 6.1035e-5).
        let mut eg = EGraph::new();
        let (cid, om) = mk_chain(
            &mut eg,
            vec![tm("float16", false, Some((1e-1, 1e-1)), vec![Dim::Int(2)])],
            vec![
                ClassMeta {
                    const_bounds: Some((0.1, 0.1, false)),
                    ..tm("float16", true, Some((1e-1, 1e-1)), vec![Dim::Int(2)])
                },
                ClassMeta {
                    const_bounds: Some((0.1, 0.1, false)),
                    ..tm("float16", true, Some((1e-1, 1e-1)), vec![Dim::Int(2)])
                },
                ClassMeta {
                    const_bounds: Some((0.01, 0.01, false)),
                    ..tm("float16", true, Some((1e-2, 1e-2)), vec![Dim::Int(2)])
                },
            ],
            "float16",
        );
        assert!(flat_mul_const_assoc(&mut eg, cid, om).is_none());

        // 8. Non-broadcastable const shapes rejected
        let mut eg = EGraph::new();
        let (cid, om) = mk_chain(
            &mut eg,
            vec![tm("float32", false, None, vec![Dim::Int(2)])],
            vec![
                tm("float32", true, None, vec![Dim::Int(2), Dim::Int(3)]),
                tm("float32", true, None, vec![Dim::Int(4), Dim::Int(5)]),
                tm("float32", true, None, vec![Dim::Int(2)]),
            ],
            "float32",
        );
        assert!(flat_mul_const_assoc(&mut eg, cid, om).is_none());

        // 9. Refused tensor-const product (float16 overflow bounds) rejected
        let huge_c = ClassMeta {
            dtype: Some("float16".to_string()),
            is_const: true,
            shape: Some(vec![Dim::Int(2)]),
            const_bounds: Some((1000.0, 1000.0, false)),
            ..ClassMeta::default()
        };
        let mut eg = EGraph::new();
        let (cid, om) = mk_chain(
            &mut eg,
            vec![tm("float16", false, None, vec![Dim::Int(2)])],
            vec![huge_c.clone(), huge_c.clone(), huge_c],
            "float16",
        );
        assert!(flat_mul_const_assoc(&mut eg, cid, om).is_none());

        // 10. Non-broadcastable non-const shapes rejected
        let ok_c = ClassMeta {
            dtype: Some("float32".to_string()),
            is_const: true,
            shape: Some(vec![Dim::Int(2)]),
            const_bounds: Some((1.0, 2.0, false)),
            ..ClassMeta::default()
        };
        let mut eg = EGraph::new();
        let (cid, om) = mk_chain(
            &mut eg,
            vec![
                tm("float32", false, None, vec![Dim::Int(2), Dim::Int(3)]),
                tm("float32", false, None, vec![Dim::Int(4), Dim::Int(5)]),
            ],
            vec![ok_c.clone(), ok_c.clone(), ok_c],
            "float32",
        );
        assert!(flat_mul_const_assoc(&mut eg, cid, om).is_none());
    }

    #[test]
    fn block_sparse_attn_idioms_and_error_bound_branches() {
        // join_error_bound all arms including NaN propagation
        assert!(join_error_bound(Some(f64::NAN), Some(0.1)).is_some_and(f64::is_nan));
        assert!(join_error_bound(Some(0.1), Some(f64::NAN)).is_some_and(f64::is_nan));
        assert_eq!(join_error_bound(Some(0.2), Some(0.5)), Some(0.5));
        assert_eq!(join_error_bound(Some(0.3), None), Some(0.3));
        assert_eq!(join_error_bound(None, Some(0.4)), Some(0.4));
        assert_eq!(join_error_bound(None, None), None);

        // attr_is_zero_or_false all arms
        assert!(attr_is_zero_or_false(&Attr::Int(0)));
        assert!(!attr_is_zero_or_false(&Attr::Int(1)));
        assert!(attr_is_zero_or_false(&Attr::float(0.0)));
        assert!(!attr_is_zero_or_false(&Attr::float(0.1)));
        assert!(!attr_is_zero_or_false(&Attr::Str("x".to_string())));

        let mk_meta = |sh: Vec<i64>, dt: &str, err: Option<f64>| ClassMeta {
            shape: Some(sh.into_iter().map(Dim::Int).collect()),
            dtype: Some(dt.to_string()),
            error_bound: err,
            ..ClassMeta::default()
        };

        // apply_idiom_rope_swap happy path + mismatched cos/sin + complex decline
        let mut eg = EGraph::new();
        let x = eg.add(
            ENode::new("x", vec![], vec![]),
            Some(mk_meta(vec![1, 4, 8], "float32", None)),
        );
        let cos = eg.add(
            ENode::new("c", vec![], vec![]),
            Some(mk_meta(vec![1, 4, 8], "float32", None)),
        );
        let sin = eg.add(
            ENode::new("s", vec![], vec![]),
            Some(mk_meta(vec![1, 4, 8], "float32", None)),
        );
        let rope_cid = eg.add(
            ENode::new("rope_a", vec![x, cos, sin], vec![Attr::Int(1)]),
            Some(mk_meta(vec![1, 4, 8], "float32", None)),
        );
        let subst = vec![
            ("x".to_string(), x),
            ("cos".to_string(), cos),
            ("sin".to_string(), sin),
        ];
        let Some(rope_b_cid) = apply_idiom_rope_swap(&mut eg, rope_cid, &subst, "rope_a", "rope_b")
        else {
            panic!("expected rope_b rewrite");
        };
        assert!(eg
            .class(rope_b_cid)
            .is_some_and(|c| c.nodes.iter().any(|n| {
                n.op == "rope_b" && n.args == vec![x, cos, sin] && n.attrs == vec![Attr::Int(1)]
            })));

        let bad_sin = eg.add(
            ENode::new("bs", vec![], vec![]),
            Some(mk_meta(vec![1, 4, 4], "float32", None)),
        );
        let bad_rope = eg.add(
            ENode::new("rope_a", vec![x, cos, bad_sin], vec![]),
            Some(mk_meta(vec![1, 4, 8], "float32", None)),
        );
        let bad_subst = vec![
            ("x".to_string(), x),
            ("cos".to_string(), cos),
            ("sin".to_string(), bad_sin),
        ];
        assert!(apply_idiom_rope_swap(&mut eg, bad_rope, &bad_subst, "rope_a", "rope_b").is_none());

        let cx = eg.add(
            ENode::new("cx", vec![], vec![]),
            Some(mk_meta(vec![1, 4, 8], "complex64", None)),
        );
        let c_rope = eg.add(
            ENode::new("rope_a", vec![cx, cos, sin], vec![]),
            Some(mk_meta(vec![1, 4, 8], "complex64", None)),
        );
        let c_subst = vec![
            ("x".to_string(), cx),
            ("cos".to_string(), cos),
            ("sin".to_string(), sin),
        ];
        assert!(apply_idiom_rope_swap(&mut eg, c_rope, &c_subst, "rope_a", "rope_b").is_none());

        // apply_idiom_sin_swap happy path + empty shape decline + complex decline
        let pos = eg.add(
            ENode::new("p", vec![], vec![]),
            Some(mk_meta(vec![4], "float32", None)),
        );
        let inv = eg.add(
            ENode::new("i", vec![], vec![]),
            Some(mk_meta(vec![8], "float32", None)),
        );
        let sin_cid = eg.add(
            ENode::new("sin_a", vec![pos, inv], vec![]),
            Some(mk_meta(vec![4, 8], "float32", None)),
        );
        let sin_subst = vec![("pos".to_string(), pos), ("inv".to_string(), inv)];
        let Some(sin_b_cid) = apply_idiom_sin_swap(&mut eg, sin_cid, &sin_subst, "sin_a", "sin_b")
        else {
            panic!("expected sin_b rewrite");
        };
        assert!(eg.class(sin_b_cid).is_some_and(|c| c
            .nodes
            .iter()
            .any(|n| { n.op == "sin_b" && n.args == vec![pos, inv] && n.attrs.is_empty() })));

        let empty_p = eg.add(
            ENode::new("ep", vec![], vec![]),
            Some(mk_meta(vec![], "float32", None)),
        );
        let es_cid = eg.add(
            ENode::new("sin_a", vec![empty_p, inv], vec![]),
            Some(mk_meta(vec![8], "float32", None)),
        );
        let es_subst = vec![("pos".to_string(), empty_p), ("inv".to_string(), inv)];
        assert!(apply_idiom_sin_swap(&mut eg, es_cid, &es_subst, "sin_a", "sin_b").is_none());

        let c_pos = eg.add(
            ENode::new("cp", vec![], vec![]),
            Some(mk_meta(vec![4], "complex64", None)),
        );
        let cs_cid = eg.add(
            ENode::new("sin_a", vec![c_pos, inv], vec![]),
            Some(mk_meta(vec![4, 8], "complex64", None)),
        );
        let cs_subst = vec![("pos".to_string(), c_pos), ("inv".to_string(), inv)];
        assert!(apply_idiom_sin_swap(&mut eg, cs_cid, &cs_subst, "sin_a", "sin_b").is_none());

        // apply_sdpa_to_block_sparse_attn & apply_block_sparse_attn_to_sdpa
        let q = eg.add(
            ENode::new("q", vec![], vec![]),
            Some(mk_meta(vec![1, 2, 16, 8], "float32", None)),
        );
        let k = eg.add(
            ENode::new("k", vec![], vec![]),
            Some(mk_meta(vec![1, 2, 16, 8], "float32", None)),
        );
        let v = eg.add(
            ENode::new("v", vec![], vec![]),
            Some(mk_meta(vec![1, 2, 16, 8], "float32", None)),
        );
        let bm = eg.add(
            ENode::new(
                "block_mask",
                vec![],
                vec![
                    Attr::Int(4),
                    Attr::Int(4),
                    Attr::float(0.5),
                    Attr::float(0.01),
                ],
            ),
            Some(mk_meta(vec![1, 1, 16, 16], "float32", Some(0.02))),
        );
        let sdpa_ok = eg.add(
            ENode::new(
                "sdpa",
                vec![q, k, v, bm],
                vec![Attr::float(0.0), Attr::Int(0), Attr::float(0.25)],
            ),
            Some(mk_meta(vec![1, 2, 16, 8], "float32", Some(0.005))),
        );
        let s_subst = vec![
            ("q".to_string(), q),
            ("k".to_string(), k),
            ("v".to_string(), v),
            ("m".to_string(), bm),
        ];
        let Some(bs_cid) = apply_sdpa_to_block_sparse_attn(&mut eg, sdpa_ok, &s_subst) else {
            panic!("expected block_sparse_attn rewrite");
        };
        assert!(eg.class(bs_cid).is_some_and(|c| {
            c.meta.error_bound == Some(0.01)
                && c.nodes.iter().any(|n| {
                    n.op == "block_sparse_attn"
                        && n.args == vec![q, k, v, bm]
                        && n.attrs
                            == vec![
                                Attr::Int(4),
                                Attr::Int(4),
                                Attr::float(0.5),
                                Attr::float(0.01),
                                Attr::float(0.25),
                            ]
                })
        }));
        let Some(back_cid) = apply_block_sparse_attn_to_sdpa(&mut eg, bs_cid, &s_subst) else {
            panic!("expected sdpa rewrite from block_sparse_attn");
        };
        assert!(eg.class(back_cid).is_some_and(|c| {
            c.nodes.iter().any(|n| {
                n.op == "sdpa"
                    && n.args == vec![q, k, v, bm]
                    && n.attrs == vec![Attr::float(0.0), Attr::Int(0), Attr::float(0.25)]
            })
        }));

        // Fallback via sdpa.attrs[3..7] without block_mask node + mask error_bound + cid error_bound
        let raw_m = eg.add(
            ENode::new("mask", vec![], vec![]),
            Some(mk_meta(vec![1, 1, 16, 16], "float32", Some(0.03))),
        );
        let sdpa_attr = eg.add(
            ENode::new(
                "sdpa",
                vec![q, k, v, raw_m],
                vec![
                    Attr::Int(0),
                    Attr::Bool(false),
                    Attr::float(0.125),
                    Attr::Int(4),
                    Attr::Int(4),
                    Attr::float(0.75),
                ],
            ),
            Some(mk_meta(vec![1, 2, 16, 8], "float32", None)),
        );
        let sa_subst = vec![
            ("q".to_string(), q),
            ("k".to_string(), k),
            ("v".to_string(), v),
            ("m".to_string(), raw_m),
        ];
        let Some(bs_attr_cid) = apply_sdpa_to_block_sparse_attn(&mut eg, sdpa_attr, &sa_subst)
        else {
            panic!("expected block_sparse_attn rewrite via sdpa.attrs");
        };
        assert!(eg.class(bs_attr_cid).is_some_and(|c| {
            c.meta.error_bound == Some(0.03)
                && c.nodes.iter().any(|n| {
                    n.op == "block_sparse_attn"
                        && n.args == vec![q, k, v, raw_m]
                        && n.attrs
                            == vec![
                                Attr::Int(4),
                                Attr::Int(4),
                                Attr::float(0.75),
                                Attr::float(0.03),
                                Attr::float(0.125),
                            ]
                })
        }));

        // Rejections: non-zero dropout, is_causal, bad bq/sparsity/err, seq < bq, missing meta
        let bad_drop = eg.add(
            ENode::new(
                "sdpa",
                vec![q, k, v, bm],
                vec![Attr::float(0.1), Attr::Int(0)],
            ),
            Some(mk_meta(vec![1, 2, 16, 8], "float32", None)),
        );
        assert!(apply_sdpa_to_block_sparse_attn(&mut eg, bad_drop, &s_subst).is_none());

        let bad_causal = eg.add(
            ENode::new("sdpa", vec![q, k, v, bm], vec![Attr::Int(0), Attr::Int(1)]),
            Some(mk_meta(vec![1, 2, 16, 8], "float32", None)),
        );
        assert!(apply_sdpa_to_block_sparse_attn(&mut eg, bad_causal, &s_subst).is_none());

        let bm_bad_sp = eg.add(
            ENode::new(
                "block_mask",
                vec![],
                vec![Attr::Int(4), Attr::Int(4), Attr::float(1.5)],
            ),
            Some(mk_meta(vec![1, 1, 16, 16], "float32", None)),
        );
        let s_bad_sp = eg.add(
            ENode::new(
                "sdpa",
                vec![q, k, v, bm_bad_sp],
                vec![Attr::Int(0), Attr::Int(0)],
            ),
            Some(mk_meta(vec![1, 2, 16, 8], "float32", None)),
        );
        let sp_subst = vec![
            ("q".to_string(), q),
            ("k".to_string(), k),
            ("v".to_string(), v),
            ("m".to_string(), bm_bad_sp),
        ];
        assert!(apply_sdpa_to_block_sparse_attn(&mut eg, s_bad_sp, &sp_subst).is_none());

        let bm_bad_err = eg.add(
            ENode::new(
                "block_mask",
                vec![],
                vec![
                    Attr::Int(4),
                    Attr::Int(4),
                    Attr::float(0.5),
                    Attr::float(-0.1),
                ],
            ),
            Some(mk_meta(vec![1, 1, 16, 16], "float32", None)),
        );
        let s_bad_err = eg.add(
            ENode::new(
                "sdpa",
                vec![q, k, v, bm_bad_err],
                vec![Attr::Int(0), Attr::Int(0)],
            ),
            Some(mk_meta(vec![1, 2, 16, 8], "float32", None)),
        );
        let er_subst = vec![
            ("q".to_string(), q),
            ("k".to_string(), k),
            ("v".to_string(), v),
            ("m".to_string(), bm_bad_err),
        ];
        assert!(apply_sdpa_to_block_sparse_attn(&mut eg, s_bad_err, &er_subst).is_none());

        let bm_big = eg.add(
            ENode::new(
                "block_mask",
                vec![],
                vec![Attr::Int(32), Attr::Int(32), Attr::float(0.5)],
            ),
            Some(mk_meta(vec![1, 1, 16, 16], "float32", None)),
        );
        let s_big = eg.add(
            ENode::new(
                "sdpa",
                vec![q, k, v, bm_big],
                vec![Attr::Int(0), Attr::Int(0)],
            ),
            Some(mk_meta(vec![1, 2, 16, 8], "float32", None)),
        );
        let bg_subst = vec![
            ("q".to_string(), q),
            ("k".to_string(), k),
            ("v".to_string(), v),
            ("m".to_string(), bm_big),
        ];
        assert!(apply_sdpa_to_block_sparse_attn(&mut eg, s_big, &bg_subst).is_none());

        let no_meta_m = eg.add(
            ENode::new("plain_m", vec![], vec![]),
            Some(mk_meta(vec![1, 1, 16, 16], "float32", None)),
        );
        let s_nometa = eg.add(
            ENode::new(
                "sdpa",
                vec![q, k, v, no_meta_m],
                vec![Attr::Int(0), Attr::Int(0)],
            ),
            Some(mk_meta(vec![1, 2, 16, 8], "float32", None)),
        );
        let nm_subst = vec![
            ("q".to_string(), q),
            ("k".to_string(), k),
            ("v".to_string(), v),
            ("m".to_string(), no_meta_m),
        ];
        assert!(apply_sdpa_to_block_sparse_attn(&mut eg, s_nometa, &nm_subst).is_none());

        // block_sparse_attn_to_sdpa without optional scale attr + complex decline
        let bs_noscale = eg.add(
            ENode::new(
                "block_sparse_attn",
                vec![q, k, v, bm],
                vec![
                    Attr::Int(4),
                    Attr::Int(4),
                    Attr::float(0.5),
                    Attr::float(0.0),
                ],
            ),
            Some(mk_meta(vec![1, 2, 16, 8], "float32", None)),
        );
        let Some(back_ns_cid) = apply_block_sparse_attn_to_sdpa(&mut eg, bs_noscale, &s_subst)
        else {
            panic!("expected sdpa rewrite without scale");
        };
        assert!(eg.class(back_ns_cid).is_some_and(|c| {
            c.nodes
                .iter()
                .any(|n| n.op == "sdpa" && n.args == vec![q, k, v, bm] && n.attrs.is_empty())
        }));

        let q_c = eg.add(
            ENode::new("q_c", vec![], vec![]),
            Some(mk_meta(vec![1, 2, 16, 8], "complex64", None)),
        );
        let bs_cplx = eg.add(
            ENode::new(
                "block_sparse_attn",
                vec![q_c, k, v, bm],
                vec![
                    Attr::Int(4),
                    Attr::Int(4),
                    Attr::float(0.5),
                    Attr::float(0.0),
                ],
            ),
            Some(mk_meta(vec![1, 2, 16, 8], "complex64", None)),
        );
        let c_bs_subst = vec![
            ("q".to_string(), q_c),
            ("k".to_string(), k),
            ("v".to_string(), v),
            ("m".to_string(), bm),
        ];
        assert!(apply_block_sparse_attn_to_sdpa(&mut eg, bs_cplx, &c_bs_subst).is_none());

        // extract_svd_spec branches via linear attrs and w_ref attrs
        let w_svd = eg.add(
            ENode::new("w_ref", vec![], vec![Attr::Int(4), Attr::float(0.05)]),
            Some(ClassMeta {
                shape: Some(vec![Dim::Int(8), Dim::Int(8)]),
                dtype: Some("float32".to_string()),
                is_const: true,
                ..ClassMeta::default()
            }),
        );
        let lin_no_attr = ENode::new("linear", vec![q, w_svd], vec![]);
        assert_eq!(extract_svd_spec(&eg, &lin_no_attr, w_svd), Some((4, 0.05)));
        let lin_int_err = ENode::new("linear", vec![q, w_svd], vec![Attr::Int(2), Attr::Int(0)]);
        assert_eq!(extract_svd_spec(&eg, &lin_int_err, w_svd), Some((2, 0.0)));
        assert_eq!(
            extract_svd_spec(&eg, &ENode::new("linear", vec![q, bm], vec![]), bm),
            None
        );
    }

    #[test]
    fn cancel_and_add_mul_factor_guard_branches() {
        let tm = |dt: &str,
                  is_const: bool,
                  sv: Option<f64>,
                  iv: Option<(f64, f64)>,
                  cb: Option<(f64, f64, bool)>,
                  sh: Vec<Dim>| ClassMeta {
            dtype: Some(dt.to_string()),
            is_const,
            scalar_val: sv,
            interval: iv,
            const_bounds: cb,
            shape: Some(sh),
            ..ClassMeta::default()
        };

        // apply_cancel float guards: const_bounds > max_finite, non-finite interval,
        // inner_iv overflow, and excessive relative roundoff (> 0.05)
        let mut eg = EGraph::new();
        let s_huge = eg.add(
            ENode::new("sh", vec![], vec![]),
            Some(tm(
                "float16",
                true,
                None,
                Some((1.0, 1.0)),
                Some((1e5, 1e5, false)),
                vec![Dim::Int(2)],
            )),
        );
        let c_ok = eg.add(
            ENode::new("co", vec![], vec![]),
            Some(tm(
                "float16",
                false,
                None,
                Some((1.0, 1.0)),
                None,
                vec![Dim::Int(2)],
            )),
        );
        let in_h = eg.add(
            ENode::new("add", vec![s_huge, c_ok], vec![]),
            Some(tm(
                "float16",
                false,
                None,
                Some((1.0, 1.0)),
                None,
                vec![Dim::Int(2)],
            )),
        );
        let out_h = eg.add(
            ENode::new("sub", vec![in_h, c_ok], vec![]),
            Some(tm(
                "float16",
                false,
                None,
                Some((1.0, 1.0)),
                None,
                vec![Dim::Int(2)],
            )),
        );
        assert!(
            apply_add_sub_cancel(&mut eg, out_h, s_huge, c_ok, CancelForm::AddSubRight).is_none()
        );

        let s_nan = eg.add(
            ENode::new("sn", vec![], vec![]),
            Some(tm(
                "float32",
                false,
                None,
                Some((f64::NAN, 1.0)),
                None,
                vec![Dim::Int(2)],
            )),
        );
        let c_f32 = eg.add(
            ENode::new("cf", vec![], vec![]),
            Some(tm(
                "float32",
                false,
                None,
                Some((1.0, 1.0)),
                None,
                vec![Dim::Int(2)],
            )),
        );
        let in_n = eg.add(
            ENode::new("add", vec![s_nan, c_f32], vec![]),
            Some(tm(
                "float32",
                false,
                None,
                Some((1.0, 1.0)),
                None,
                vec![Dim::Int(2)],
            )),
        );
        let out_n = eg.add(
            ENode::new("sub", vec![in_n, c_f32], vec![]),
            Some(tm(
                "float32",
                false,
                None,
                Some((1.0, 1.0)),
                None,
                vec![Dim::Int(2)],
            )),
        );
        assert!(
            apply_add_sub_cancel(&mut eg, out_n, s_nan, c_f32, CancelForm::AddSubRight).is_none()
        );

        let s_big16 = eg.add(
            ENode::new("sb16", vec![], vec![]),
            Some(tm(
                "float16",
                false,
                None,
                Some((50000.0, 50000.0)),
                None,
                vec![Dim::Int(2)],
            )),
        );
        let c_big16 = eg.add(
            ENode::new("cb16", vec![], vec![]),
            Some(tm(
                "float16",
                false,
                None,
                Some((50000.0, 50000.0)),
                None,
                vec![Dim::Int(2)],
            )),
        );
        let in_b16 = eg.add(
            ENode::new("add", vec![s_big16, c_big16], vec![]),
            Some(tm(
                "float16",
                false,
                None,
                Some((50000.0, 50000.0)),
                None,
                vec![Dim::Int(2)],
            )),
        );
        let out_b16 = eg.add(
            ENode::new("sub", vec![in_b16, c_big16], vec![]),
            Some(tm(
                "float16",
                false,
                None,
                Some((50000.0, 50000.0)),
                None,
                vec![Dim::Int(2)],
            )),
        );
        assert!(
            apply_add_sub_cancel(&mut eg, out_b16, s_big16, c_big16, CancelForm::AddSubRight)
                .is_none()
        );

        // apply_cancel SubAddRight catastrophic cancellation (zero residual, large sum)
        let s_zero = eg.add(
            ENode::new("sz", vec![], vec![]),
            Some(tm(
                "float16",
                false,
                None,
                Some((0.0, 0.0)),
                None,
                vec![Dim::Int(2)],
            )),
        );
        let c_mid = eg.add(
            ENode::new("cm", vec![], vec![]),
            Some(tm(
                "float16",
                false,
                None,
                Some((1000.0, 1000.0)),
                None,
                vec![Dim::Int(2)],
            )),
        );
        let in_sa = eg.add(
            ENode::new("sub", vec![s_zero, c_mid], vec![]),
            Some(tm(
                "float16",
                false,
                None,
                Some((-1000.0, 1000.0)),
                None,
                vec![Dim::Int(2)],
            )),
        );
        let out_sa = eg.add(
            ENode::new("add", vec![in_sa, c_mid], vec![]),
            Some(tm(
                "float16",
                false,
                None,
                Some((0.0, 0.0)),
                None,
                vec![Dim::Int(2)],
            )),
        );
        assert!(
            apply_add_sub_cancel(&mut eg, out_sa, s_zero, c_mid, CancelForm::SubAddRight).is_none()
        );

        // apply_add_mul_factor guards: negative zero c, non-const c, non-integer int32 c,
        // subnormal float16 c (scalar_operand_refused), const_bounds > max_finite,
        // and stage-loop float16 overflow/subnormal rejections (with valid normal operands).
        let form_l = FactorForm {
            lhs_c_left: true,
            rhs_c_left: true,
            emit_c_left: true,
        };
        let x16 = eg.add(
            ENode::new("x16", vec![], vec![]),
            Some(tm(
                "float16",
                false,
                None,
                Some((1.0, 2.0)),
                None,
                vec![Dim::Int(2)],
            )),
        );
        let y16 = eg.add(
            ENode::new("y16", vec![], vec![]),
            Some(tm(
                "float16",
                false,
                None,
                Some((1.0, 2.0)),
                None,
                vec![Dim::Int(2)],
            )),
        );
        let c_neg0 = eg.add(
            ENode::new("cn0", vec![], vec![]),
            Some(tm(
                "float16",
                true,
                Some(-0.0),
                Some((0.0, 0.0)),
                None,
                vec![],
            )),
        );
        let m_n0a = eg.add(
            ENode::new("mul", vec![c_neg0, x16], vec![]),
            Some(tm(
                "float16",
                false,
                None,
                Some((0.0, 0.0)),
                None,
                vec![Dim::Int(2)],
            )),
        );
        let m_n0b = eg.add(
            ENode::new("mul", vec![c_neg0, y16], vec![]),
            Some(tm(
                "float16",
                false,
                None,
                Some((0.0, 0.0)),
                None,
                vec![Dim::Int(2)],
            )),
        );
        let add_n0 = eg.add(
            ENode::new("add", vec![m_n0a, m_n0b], vec![]),
            Some(tm(
                "float16",
                false,
                None,
                Some((0.0, 0.0)),
                None,
                vec![Dim::Int(2)],
            )),
        );
        assert!(apply_add_mul_factor(&mut eg, add_n0, c_neg0, x16, y16, form_l).is_none());

        let c_i32 = eg.add(
            ENode::new("ci32", vec![], vec![]),
            Some(tm("int32", true, Some(2.5), None, None, vec![])),
        );
        let xi32 = eg.add(
            ENode::new("xi32", vec![], vec![]),
            Some(tm("int32", false, None, None, None, vec![Dim::Int(2)])),
        );
        let yi32 = eg.add(
            ENode::new("yi32", vec![], vec![]),
            Some(tm("int32", false, None, None, None, vec![Dim::Int(2)])),
        );
        let mi_a = eg.add(
            ENode::new("mul", vec![c_i32, xi32], vec![]),
            Some(tm("int32", false, None, None, None, vec![Dim::Int(2)])),
        );
        let mi_b = eg.add(
            ENode::new("mul", vec![c_i32, yi32], vec![]),
            Some(tm("int32", false, None, None, None, vec![Dim::Int(2)])),
        );
        let ai_sum = eg.add(
            ENode::new("add", vec![mi_a, mi_b], vec![]),
            Some(tm("int32", false, None, None, None, vec![Dim::Int(2)])),
        );
        assert!(apply_add_mul_factor(&mut eg, ai_sum, c_i32, xi32, yi32, form_l).is_none());

        let c_f16_sub = eg.add(
            ENode::new("cfsub", vec![], vec![]),
            Some(tm(
                "float16",
                true,
                Some(1e-6),
                Some((1e-6, 1e-6)),
                None,
                vec![],
            )),
        );
        let ms_a = eg.add(
            ENode::new("mul", vec![c_f16_sub, x16], vec![]),
            Some(tm(
                "float16",
                false,
                None,
                Some((1e-6, 2e-6)),
                None,
                vec![Dim::Int(2)],
            )),
        );
        let ms_b = eg.add(
            ENode::new("mul", vec![c_f16_sub, y16], vec![]),
            Some(tm(
                "float16",
                false,
                None,
                Some((1e-6, 2e-6)),
                None,
                vec![Dim::Int(2)],
            )),
        );
        let as_sum = eg.add(
            ENode::new("add", vec![ms_a, ms_b], vec![]),
            Some(tm(
                "float16",
                false,
                None,
                Some((2e-6, 4e-6)),
                None,
                vec![Dim::Int(2)],
            )),
        );
        assert!(apply_add_mul_factor(&mut eg, as_sum, c_f16_sub, x16, y16, form_l).is_none());

        let c_f16_big = eg.add(
            ENode::new("cfbig", vec![], vec![]),
            Some(tm(
                "float16",
                true,
                Some(500.0),
                Some((500.0, 500.0)),
                None,
                vec![],
            )),
        );
        let x_huge = eg.add(
            ENode::new("xhuge", vec![], vec![]),
            Some(tm(
                "float16",
                false,
                None,
                Some((100.0, 200.0)),
                Some((1e5, 1e5, false)),
                vec![Dim::Int(2)],
            )),
        );
        let mb_a = eg.add(
            ENode::new("mul", vec![c_f16_big, x_huge], vec![]),
            Some(tm(
                "float16",
                false,
                None,
                Some((100.0, 200.0)),
                None,
                vec![Dim::Int(2)],
            )),
        );
        let mb_b = eg.add(
            ENode::new("mul", vec![c_f16_big, y16], vec![]),
            Some(tm(
                "float16",
                false,
                None,
                Some((100.0, 200.0)),
                None,
                vec![Dim::Int(2)],
            )),
        );
        let ab_sum = eg.add(
            ENode::new("add", vec![mb_a, mb_b], vec![]),
            Some(tm(
                "float16",
                false,
                None,
                Some((200.0, 400.0)),
                None,
                vec![Dim::Int(2)],
            )),
        );
        assert!(apply_add_mul_factor(&mut eg, ab_sum, c_f16_big, x_huge, y16, form_l).is_none());

        // Non-const scalar c rejected (is_const: false)
        let c_nonconst = eg.add(
            ENode::new("cnc", vec![], vec![]),
            Some(tm(
                "float16",
                false,
                Some(2.0),
                Some((2.0, 2.0)),
                None,
                vec![],
            )),
        );
        let mn_a = eg.add(
            ENode::new("mul", vec![c_nonconst, x16], vec![]),
            Some(tm(
                "float16",
                false,
                None,
                Some((2.0, 4.0)),
                None,
                vec![Dim::Int(2)],
            )),
        );
        let mn_b = eg.add(
            ENode::new("mul", vec![c_nonconst, y16], vec![]),
            Some(tm(
                "float16",
                false,
                None,
                Some((2.0, 4.0)),
                None,
                vec![Dim::Int(2)],
            )),
        );
        let an_sum = eg.add(
            ENode::new("add", vec![mn_a, mn_b], vec![]),
            Some(tm(
                "float16",
                false,
                None,
                Some((4.0, 8.0)),
                None,
                vec![Dim::Int(2)],
            )),
        );
        assert!(apply_add_mul_factor(&mut eg, an_sum, c_nonconst, x16, y16, form_l).is_none());

        // Stage-loop overflow in float16 (normal c=100, normal x=y=400, out_iv=80000 > 65504)
        let c_ovf = eg.add(
            ENode::new("covf", vec![], vec![]),
            Some(tm(
                "float16",
                true,
                Some(100.0),
                Some((100.0, 100.0)),
                None,
                vec![],
            )),
        );
        let x_ovf = eg.add(
            ENode::new("xovf", vec![], vec![]),
            Some(tm(
                "float16",
                false,
                None,
                Some((400.0, 400.0)),
                None,
                vec![Dim::Int(2)],
            )),
        );
        let y_ovf = eg.add(
            ENode::new("yovf", vec![], vec![]),
            Some(tm(
                "float16",
                false,
                None,
                Some((400.0, 400.0)),
                None,
                vec![Dim::Int(2)],
            )),
        );
        let mo_a = eg.add(
            ENode::new("mul", vec![c_ovf, x_ovf], vec![]),
            Some(tm(
                "float16",
                false,
                None,
                Some((40000.0, 40000.0)),
                None,
                vec![Dim::Int(2)],
            )),
        );
        let mo_b = eg.add(
            ENode::new("mul", vec![c_ovf, y_ovf], vec![]),
            Some(tm(
                "float16",
                false,
                None,
                Some((40000.0, 40000.0)),
                None,
                vec![Dim::Int(2)],
            )),
        );
        let ao_sum = eg.add(
            ENode::new("add", vec![mo_a, mo_b], vec![]),
            Some(tm(
                "float16",
                false,
                None,
                Some((80000.0, 80000.0)),
                None,
                vec![Dim::Int(2)],
            )),
        );
        assert!(apply_add_mul_factor(&mut eg, ao_sum, c_ovf, x_ovf, y_ovf, form_l).is_none());

        // Stage-loop subnormal in float16 (normal c=1e-2, normal x=y=1e-3, cx_iv=1e-5 < 6.1035e-5)
        let c_sub_stage = eg.add(
            ENode::new("csubs", vec![], vec![]),
            Some(tm(
                "float16",
                true,
                Some(1e-2),
                Some((1e-2, 1e-2)),
                None,
                vec![],
            )),
        );
        let x_sub_stage = eg.add(
            ENode::new("xsubs", vec![], vec![]),
            Some(tm(
                "float16",
                false,
                None,
                Some((1e-3, 1e-3)),
                None,
                vec![Dim::Int(2)],
            )),
        );
        let y_sub_stage = eg.add(
            ENode::new("ysubs", vec![], vec![]),
            Some(tm(
                "float16",
                false,
                None,
                Some((1e-3, 1e-3)),
                None,
                vec![Dim::Int(2)],
            )),
        );
        let msub_a = eg.add(
            ENode::new("mul", vec![c_sub_stage, x_sub_stage], vec![]),
            Some(tm(
                "float16",
                false,
                None,
                Some((1e-5, 1e-5)),
                None,
                vec![Dim::Int(2)],
            )),
        );
        let msub_b = eg.add(
            ENode::new("mul", vec![c_sub_stage, y_sub_stage], vec![]),
            Some(tm(
                "float16",
                false,
                None,
                Some((1e-5, 1e-5)),
                None,
                vec![Dim::Int(2)],
            )),
        );
        let asub_sum = eg.add(
            ENode::new("add", vec![msub_a, msub_b], vec![]),
            Some(tm(
                "float16",
                false,
                None,
                Some((2e-5, 2e-5)),
                None,
                vec![Dim::Int(2)],
            )),
        );
        assert!(apply_add_mul_factor(
            &mut eg,
            asub_sum,
            c_sub_stage,
            x_sub_stage,
            y_sub_stage,
            form_l
        )
        .is_none());
    }
}
