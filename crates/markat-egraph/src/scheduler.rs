//! Deterministic CERES-style saturation scheduler (MKT-1385, slice 1).
//!
//! This module is the Rust mirror of `src/markat/egraph/scheduler.py`; the
//! saturation driver (`saturation.rs`) consults it only under node-budget
//! pressure ([`is_pressured`]), so non-pressured runs keep the legacy
//! caller order byte-identical. Every decision here is a pure function of
//! integer counts and class ids -- never wall-clock time.
//!
//! * **Classification.** Shrinking/Canonicalising rules (identity collapses,
//!   const folds, branch merges, layout canonicalisation) run first with an
//!   unlimited budget; Bridge rules (duality, pushdowns, form conversions)
//!   run second; Expansive rules (associativity, splits) run last under a
//!   per-iteration match quota. Unknown names are inert in the native loop
//!   and classify as Bridge.
//! * **Scheduled order** is a stable partition by class rank preserving
//!   caller order and duplicates inside a class.
//! * **Backoff** bans deferred `(rule, class)` pairs for `2**e` scheduled
//!   iterations and halves the rule quota per exceed (floor 1). State is
//!   run-lifetime per engine and lives on [`EGraph`](crate::egraph::EGraph).

use crate::fastmap::FastMap;

/// Scheduling class of a rewrite rule.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RuleClass {
    /// Collapses the graph (identities, const folds, canonical layouts).
    Shrinking,
    /// Equivalence-preserving form change (duality, pushdowns, conversions).
    Bridge,
    /// Associativity/split rules that multiply parenthesizations.
    Expansive,
}

impl RuleClass {
    /// Scheduling priority rank: lower runs earlier.
    pub fn rank(self) -> usize {
        match self {
            RuleClass::Shrinking => 0,
            RuleClass::Bridge => 1,
            RuleClass::Expansive => 2,
        }
    }

    /// Stratification tier of this rule class (MKT-1802).
    pub fn tier(self) -> RuleTier {
        match self {
            RuleClass::Shrinking => RuleTier::Tier1,
            RuleClass::Bridge | RuleClass::Expansive => RuleTier::Tier2,
        }
    }
}

/// Stratification tier of a rewrite rule (MKT-1802).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RuleTier {
    /// Tier 1: unconditional hardware-agnostic directed collapse / shrinking
    /// rules (identities, dead views/transposes/reshapes, pure constant
    /// folding, branch merges, layout canonicalisation).
    Tier1,
    /// Tier 2: hardware-ambiguous choice-preserving tactic rules (bridges
    /// and expansive rewrites).
    Tier2,
}

impl RuleTier {
    /// Priority rank: Tier 1 runs before Tier 2.
    pub fn rank(self) -> usize {
        match self {
            RuleTier::Tier1 => 0,
            RuleTier::Tier2 => 1,
        }
    }

    /// Canonical string label (`"tier1"` / `"tier2"`).
    pub fn as_str(self) -> &'static str {
        match self {
            RuleTier::Tier1 => "tier1",
            RuleTier::Tier2 => "tier2",
        }
    }
}

/// Per-iteration match quota for an expansive rule at backoff exponent 0.
pub const BASE_EXPANSIVE_QUOTA: usize = 8;

/// Cap on the per-(rule, class) backoff exponent (ban window `2**6`).
pub const MAX_BACKOFF_EXPONENT: u32 = 6;

const LAYOUT_CANONICAL_OPS: [&str; 7] = [
    "permute",
    "transpose",
    "reshape",
    "flatten",
    "unflatten",
    "unsqueeze",
    "squeeze",
];

/// Scheduling class of one rule name.
///
/// Layout families resolve by prefix exactly as in the Python mirror:
/// `layout_canonical_<op>` for a known layout op is Shrinking and every
/// `layout_pushdown_*` name is Bridge. Any other unknown name (including
/// the empty string) falls back to Bridge.
pub fn classify_rule(name: &str) -> RuleClass {
    match name {
        "add_zero_right"
        | "add_zero_left"
        | "sub_zero"
        | "sub_self"
        | "mul_one_right"
        | "mul_one_left"
        | "div_one"
        | "double_neg"
        | "redundant_contiguous"
        | "redundant_clone"
        | "expand_identity"
        | "mul_const_assoc"
        | "absorb_scale_into_matmul"
        | "matmul_branch_merge"
        | "affine_branch_lora_merge"
        | "double_affine_branch_merge"
        | "add_const_assoc"
        | "add_const_cancel"
        | "sub_const_cancel"
        | "transpose_involution"
        | "permute_composition"
        | "reshape_collapse"
        | "reshape_identity"
        | "concat_matmul_split"
        | "matmul_concat_fuse"
        | "ortho_mul_cancel"
        | "ortho_mul_sdpa"
        | "detach_elision"
        | "decomposed_silu_to_silu_left"
        | "decomposed_silu_to_silu_right"
        | "decomposed_gelu_to_gelu"
        | "decomposed_gelu_tanh_to_gelu"
        | "add_self_to_mul_two"
        | "exp_log_cancel"
        | "neg_mul_right"
        | "sub_neg_to_add"
        | "add_neg_to_sub"
        | "mul_neg_one_right"
        | "mul_neg_one_left"
        | "div_neg_one"
        | "neg_sub_swap"
        | "sqrt_square_to_abs"
        | "add_sub_cancel_right"
        | "sub_add_cancel_right"
        | "decomposed_hardswish_to_hardswish"
        | "linear_bias_add_fold"
        | "conv1d_bias_add_fold"
        | "conv2d_bias_add_fold"
        | "pow_two_to_mul"
        | "pow_one_identity"
        | "pow_half_to_sqrt"
        | "div_sqrt_to_mul_rsqrt"
        | "relu_idempotent"
        | "squeeze_unsqueeze_cancel"
        | "log_exp_cancel"
        | "neg_mul_left"
        | "conv_bn_fold"
        | "conv_bn_fold_4arg"
        | "conv_bn_fold_no_affine"
        | "linear_bn_fold"
        | "linear_bn_fold_4arg"
        | "linear_bn_fold_no_affine"
        | "conv_transpose_bn_fold"
        | "conv_transpose_bn_fold_4arg"
        | "conv_transpose_bn_fold_no_affine"
        | "layernorm_affine_absorption"
        | "layernorm_affine_absorption_no_bias"
        | "rmsnorm_affine_absorption"
        | "film_linear_bias_offset_fold"
        | "film_affine_fold"
        | "trailing_scale_conv_fold"
        | "trailing_scale_linear_fold"
        | "per_channel_scale_linear_fold"
        | "per_channel_scale_conv_fold"
        | "matmul_horizontal_fuse"
        | "matmul_bias_horizontal_fuse" => RuleClass::Shrinking,
        "matmul_assoc_right"
        | "matmul_assoc_left"
        | "affine_matmul_collapse"
        | "matmul_transpose_assoc_right"
        | "matmul_transpose_assoc_left"
        | "matmul_permute_assoc_right"
        | "matmul_permute_assoc_left"
        | "concat_matmul_fuse" => RuleClass::Expansive,
        "div_const_to_mul_recip"
        | "transpose_matmul_duality"
        | "permute_matmul_duality"
        | "slice_matmul"
        | "conv2d_1x1_to_matmul"
        | "conv2d_1x1_bias_to_matmul"
        | "layer_norm_transpose_outer"
        | "sdpa_transpose_batch"
        | "layer_norm_permute_outer"
        | "sdpa_permute_batch"
        | "layer_norm_reshape_outer"
        | "sdpa_reshape_batch"
        | "ortho_mul_add"
        | "ortho_mul_rms_norm"
        | "ortho_mul_conv2d"
        | "ortho_mul_matmul"
        | "sdpa_head_split_transpose"
        | "sdpa_head_split_permute"
        | "horizontal_linear_fuse"
        | "horizontal_linear_bias_fuse"
        | "horizontal_conv1d_fuse"
        | "horizontal_conv1d_bias_fuse"
        | "horizontal_conv2d_fuse"
        | "horizontal_conv2d_bias_fuse"
        | "decomposed_attn_to_sdpa"
        | "sdpa_to_decomposed_attn"
        | "decomposed_attn_masked_to_sdpa"
        | "sdpa_masked_to_decomposed_attn"
        | "decomposed_rms_to_rms_norm"
        | "rms_norm_to_decomposed_rms"
        | "decomposed_rope_to_rope"
        | "rope_to_decomposed_rope"
        | "sinusoidal_pe_loop_to_batched_sin"
        | "batched_sin_to_sinusoidal_pe_loop"
        | "sdpa_to_block_sparse_attn"
        | "block_sparse_attn_to_sdpa"
        | "linear_to_svd"
        | "svd_to_linear"
        | "linear_block_diag_to_block_linear"
        | "block_linear_to_linear_block_diag"
        | "multistream_zipper_linear_batch"
        | "multistream_zipper_linear_bias_batch"
        | "multistream_zipper_conv1d_batch"
        | "multistream_zipper_conv1d_bias_batch"
        | "multistream_zipper_conv2d_batch"
        | "multistream_zipper_conv2d_bias_batch"
        | "multistream_zipper_layer_norm_batch"
        | "multistream_zipper_rms_norm_batch"
        | "multistream_zipper_whole_block_batch"
        | "multistream_zipper_unbatch" => RuleClass::Bridge,
        _ => match name.strip_prefix("layout_canonical_") {
            Some(op) if LAYOUT_CANONICAL_OPS.contains(&op) => RuleClass::Shrinking,
            _ => RuleClass::Bridge,
        },
    }
}

/// Stratification tier of one rule name (MKT-1802).
pub fn classify_rule_tier(name: &str) -> RuleTier {
    classify_rule(name).tier()
}

/// Partition rule names into `(tier1, tier2)` preserving caller order and
/// duplicates within each tier (MKT-1802).
pub fn partition_rules_by_tier(names: &[String]) -> (Vec<String>, Vec<String>) {
    let mut tier1 = Vec::new();
    let mut tier2 = Vec::new();
    for name in names {
        match classify_rule_tier(name) {
            RuleTier::Tier1 => tier1.push(name.clone()),
            RuleTier::Tier2 => tier2.push(name.clone()),
        }
    }
    (tier1, tier2)
}

/// Stable scheduled order: Shrinking, then Bridge, then Expansive.
///
/// Caller order and duplicates inside each class are preserved (stable
/// partition by [`RuleClass::rank`]).
pub fn scheduled_rule_names(names: &[String]) -> Vec<String> {
    let mut indexed: Vec<(usize, String)> = names.iter().cloned().enumerate().collect();
    indexed.sort_by_key(|(_, name)| classify_rule(name).rank());
    indexed.into_iter().map(|(_, name)| name).collect()
}

/// Whether the node budget is pressured enough to engage scheduling.
///
/// Pressured iff the graph is non-empty and the remaining budget fits at
/// most the current graph again (`2 * num_nodes >= node_limit`). A zero
/// limit never pressures: the driver stops before iterating on an
/// exhausted budget regardless of order.
pub fn is_pressured(num_nodes: usize, node_limit: usize) -> bool {
    node_limit > 0 && num_nodes > 0 && 2 * num_nodes >= node_limit
}

/// Per-iteration expansive match quota at a backoff exponent: halves per
/// exponent from [`BASE_EXPANSIVE_QUOTA`], floored at 1.
pub fn expansive_quota(exponent: u32) -> usize {
    if exponent >= usize::BITS {
        1
    } else {
        (BASE_EXPANSIVE_QUOTA >> exponent).max(1)
    }
}

/// Structural utility of one expansive match, as a pure integer score.
///
/// Const-constant unlocks dominate (4 per const substitution value); a
/// const root class scores 2 and sharing a substitution class with a
/// sibling match scores 1. Higher wins; ties break by match sequence in
/// the driver.
pub fn match_utility(cid_is_const: bool, const_subst_count: usize, shared_subst: bool) -> usize {
    4 * const_subst_count + usize::from(cid_is_const) * 2 + usize::from(shared_subst)
}

/// Run-lifetime exponential-backoff state for one engine.
///
/// `iteration` counts scheduled (pressured) iterations only: the driver
/// calls [`SchedulerState::begin_iteration`] once per pressured saturation
/// iteration, so ban windows measure scheduled iterations, never time. Ban
/// windows expire in `begin_iteration`; per-pair exponents and per-rule
/// quota exponents are run-lifetime memory (expiry ends a ban, not the
/// backoff level).
#[derive(Default)]
pub struct SchedulerState {
    iteration: u64,
    /// (rule, class id) -> last banned iteration (inclusive).
    bans: FastMap<(String, usize), u64>,
    /// (rule, class id) -> run-lifetime exceed count, capped.
    ban_exponents: FastMap<(String, usize), u32>,
    /// rule -> run-lifetime exceed count driving its quota.
    rule_exponents: FastMap<String, u32>,
}

impl SchedulerState {
    /// A fresh state at scheduled iteration 0 with no bans.
    pub fn new() -> Self {
        Self::default()
    }

    /// Scheduled iterations begun so far.
    pub fn iteration(&self) -> u64 {
        self.iteration
    }

    /// Advance to the next scheduled iteration, pruning expired bans.
    pub fn begin_iteration(&mut self) -> u64 {
        self.iteration += 1;
        let iteration = self.iteration;
        self.bans.retain(|_, until| *until >= iteration);
        iteration
    }

    /// Whether `(rule, cid)` is banned in the current iteration.
    pub fn is_banned(&self, rule: &str, cid: usize) -> bool {
        match self.bans.get(&(rule.to_string(), cid)) {
            Some(until) => self.iteration <= *until,
            None => false,
        }
    }

    /// Run-lifetime exceed count for `(rule, cid)` (0 if never).
    pub fn ban_exponent(&self, rule: &str, cid: usize) -> u32 {
        self.ban_exponents
            .get(&(rule.to_string(), cid))
            .copied()
            .unwrap_or(0)
    }

    /// Last banned iteration for `(rule, cid)`, or `None` if unbanned.
    pub fn banned_until(&self, rule: &str, cid: usize) -> Option<u64> {
        self.bans.get(&(rule.to_string(), cid)).copied()
    }

    /// Run-lifetime exceed count driving `rule`'s quota.
    pub fn rule_exponent(&self, rule: &str) -> u32 {
        self.rule_exponents.get(rule).copied().unwrap_or(0)
    }

    /// Current per-iteration match quota for `rule`.
    pub fn quota(&self, rule: &str) -> usize {
        expansive_quota(self.rule_exponent(rule))
    }

    /// Record one quota exceed for `rule` and its deferred classes.
    ///
    /// The rule's quota exponent rises by one (capped) and each deferred
    /// class is banned through `iteration + 2**e` inclusive, where `e` is
    /// that pair's new exceed count: the ban covers exactly `2**e`
    /// scheduled iterations following the current one. An empty deferred
    /// set is a no-op (no exceed happened).
    pub fn record_exceed(&mut self, rule: &str, deferred_cids: &[usize]) {
        if deferred_cids.is_empty() {
            return;
        }
        // Several deferred matches can share one root class in an
        // iteration; that is one exceed for the pair, so duplicates
        // collapse before any exponent rises.
        let mut deferred: Vec<usize> = deferred_cids.to_vec();
        deferred.sort_unstable();
        deferred.dedup();
        let rule_exponent = self.rule_exponents.entry(rule.to_string()).or_insert(0);
        *rule_exponent = (*rule_exponent + 1).min(MAX_BACKOFF_EXPONENT);
        for &cid in &deferred {
            let key = (rule.to_string(), cid);
            let exponent = self.ban_exponents.entry(key.clone()).or_insert(0);
            *exponent = (*exponent + 1).min(MAX_BACKOFF_EXPONENT);
            let until = self.iteration + (1u64 << *exponent);
            self.bans.insert(key, until);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rules::{
        AFFINE_FOLD_RULE_NAMES, MULTISTREAM_ZIPPER_RULE_NAMES, RULE_NAMES, SDPA_HEAD_RULE_NAMES,
    };

    #[test]
    fn rule_tier_classifies_all_standard_and_sdpa_rules() {
        assert_eq!(RuleTier::Tier1.rank(), 0);
        assert_eq!(RuleTier::Tier2.rank(), 1);
        assert_eq!(RuleTier::Tier1.as_str(), "tier1");
        assert_eq!(RuleTier::Tier2.as_str(), "tier2");

        let mut tier1_count = 0usize;
        let mut tier2_count = 0usize;
        for name in RULE_NAMES {
            match classify_rule_tier(name) {
                RuleTier::Tier1 => tier1_count += 1,
                RuleTier::Tier2 => tier2_count += 1,
            }
        }
        assert_eq!(tier1_count, 34);
        assert_eq!(tier2_count, 48);

        for name in SDPA_HEAD_RULE_NAMES {
            assert_eq!(classify_rule_tier(name), RuleTier::Tier2);
        }
        for name in AFFINE_FOLD_RULE_NAMES {
            assert_eq!(classify_rule_tier(name), RuleTier::Tier1);
        }
        for name in MULTISTREAM_ZIPPER_RULE_NAMES {
            assert_eq!(classify_rule_tier(name), RuleTier::Tier2);
        }
        assert_eq!(classify_rule_tier("unknown_rule"), RuleTier::Tier2);
        assert_eq!(classify_rule_tier(""), RuleTier::Tier2);
    }

    #[test]
    fn partition_rules_preserves_order_and_duplicates() {
        let input = vec![
            "matmul_assoc_right".to_string(),
            "double_neg".to_string(),
            "transpose_matmul_duality".to_string(),
            "sub_zero".to_string(),
            "double_neg".to_string(),
        ];
        let (t1, t2) = partition_rules_by_tier(&input);
        assert_eq!(t1, vec!["double_neg", "sub_zero", "double_neg"]);
        assert_eq!(t2, vec!["matmul_assoc_right", "transpose_matmul_duality"]);
    }
}
