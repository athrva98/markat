//! Equality-saturation driver.
//!
//! The control flow is the reference engine's `EGraph.saturate` loop, kept
//! deliberately literal:
//!
//! 1. stop before an iteration when the node budget is already exhausted;
//! 2. for each rule in the caller's order, e-match and apply every match,
//!    collecting pending `(class, class, rule)` merges without performing them;
//! 3. stop as soon as the node budget would be exceeded;
//! 4. if nothing was pending the graph is saturated;
//! 5. otherwise merge every still-distinct pending pair, rebuild, and stop when
//!    no pair actually merged.
//!
//! Collecting before merging is what makes a single iteration's rewrites
//! independent of the order in which the rules run. Non-pressured iterations
//! match semi-naively (`ematch_delta` over per-rule epochs, MKT-1384): a rule
//! is re-matched only against classes changed since its last completed scan,
//! which yields the same matches in the same order as full matching.
//!
//! ## CERES scheduling under budget pressure (MKT-1385)
//!
//! When the remaining node budget is pressured ([`crate::scheduler::is_pressured`]),
//! the iteration instead runs the deterministic scheduled order (Shrinking,
//! Bridge, Expansive) over the same delta matches and caps each expansive
//! rule at its backoff quota of utility-top matches per iteration, banning
//! deferred `(rule, class)` pairs for `2**e` scheduled iterations (see
//! `scheduler.rs`). A rule's delta epoch advances only when the rule was
//! fully processed -- no budget interruption, no quota deferral, no banned
//! match filtered -- so deferred and banned matches stay visible to later
//! delta scans. With a generous budget the semi-naive caller order above
//! runs unchanged, so non-pressured triggered order, node insertion order,
//! and selections are byte-identical to the pre-scheduler engine;
//! `saturate` and `saturate_step` share [`pending_merges`], so stepped and
//! one-shot runs agree under pressure too.

use crate::egraph::EGraph;
use crate::ematching::{ematch_delta_with_threads, Subst};
use crate::fastmap::FastMap;
use crate::parallel::resolve_num_threads;
use crate::rules::{apply_rule, pattern_for};
use crate::scheduler::{self, RuleClass};

type PendingMerges = Vec<(usize, usize, String)>;

/// Collect the merges one saturation iteration would perform.
pub fn pending_merges(eg: &mut EGraph, names: &[String], node_limit: usize) -> PendingMerges {
    pending_merges_with_threads(eg, names, node_limit, resolve_num_threads(None))
}

/// Collect the merges one saturation iteration would perform using up to
/// `num_threads` worker threads for within-rule parallel candidate-class
/// e-matching (preserving exact intra-iteration rule semantics).
pub fn pending_merges_with_threads(
    eg: &mut EGraph,
    names: &[String],
    node_limit: usize,
    num_threads: usize,
) -> PendingMerges {
    if !scheduler::is_pressured(eg.num_nodes(), node_limit) {
        return pending_merges_delta_with_threads(eg, names, node_limit, num_threads);
    }
    eg.scheduler.begin_iteration();
    let match_epoch = eg.advance_epoch();
    let ordered = scheduler::scheduled_rule_names(names);
    let mut pending: PendingMerges = Vec::new();
    for name in &ordered {
        let Some(pattern) = pattern_for(name) else {
            continue;
        };
        let since_epoch = eg.rule_last_epoch(name);
        let (matches, _inspected) =
            ematch_delta_with_threads(eg, &pattern, since_epoch, num_threads);
        let fully_processed = if scheduler::classify_rule(name) == RuleClass::Expansive {
            collect_scheduled_expansive(eg, name, matches, node_limit, &mut pending)
        } else {
            collect_matches(eg, name, matches, node_limit, &mut pending)
        };
        if fully_processed {
            eg.set_rule_last_epoch(name, match_epoch);
        }
        if eg.num_nodes() + pending.len() >= node_limit {
            break;
        }
    }
    pending
}

/// Semi-naive delta collection in caller order (MKT-1384): each rule matches
/// its candidate classes in parallel when large enough, then applies matches
/// sequentially in exact caller order so intra-iteration semantics and rule
/// order stay bit-for-bit identical across thread counts.
fn pending_merges_delta_with_threads(
    eg: &mut EGraph,
    names: &[String],
    node_limit: usize,
    num_threads: usize,
) -> PendingMerges {
    let match_epoch = eg.advance_epoch();
    let mut pending: Vec<(usize, usize, usize)> = Vec::new();
    for (rule_idx, name) in names.iter().enumerate() {
        let Some(pattern) = pattern_for(name) else {
            continue;
        };
        let since_epoch = eg.rule_last_epoch(name);
        let (matches, _inspected) =
            ematch_delta_with_threads(eg, &pattern, since_epoch, num_threads);
        let mut hit_limit = false;
        for (cid, subst) in matches {
            let Some(new_cid) = apply_rule(eg, name, cid, &subst) else {
                continue;
            };
            if eg.find(new_cid) != eg.find(cid) {
                pending.push((cid, new_cid, rule_idx));
                if eg.num_nodes() + pending.len() >= node_limit {
                    hit_limit = true;
                    break;
                }
            }
        }
        if !hit_limit {
            eg.set_rule_last_epoch(name, match_epoch);
        }
        if eg.num_nodes() + pending.len() >= node_limit {
            break;
        }
    }
    pending
        .into_iter()
        .map(|(c1, c2, idx)| (c1, c2, names[idx].clone()))
        .collect()
}

/// Apply one rule's matches, appending distinct-class merges. Returns
/// `false` when the node budget interrupted the scan (the caller then keeps
/// the rule's delta epoch unconsumed).
fn collect_matches(
    eg: &mut EGraph,
    name: &str,
    matches: Vec<(usize, Subst)>,
    node_limit: usize,
    pending: &mut PendingMerges,
) -> bool {
    for (cid, subst) in matches {
        let Some(new_cid) = apply_rule(eg, name, cid, &subst) else {
            continue;
        };
        if eg.find(new_cid) != eg.find(cid) {
            pending.push((cid, new_cid, name.to_string()));
            if eg.num_nodes() + pending.len() >= node_limit {
                return false;
            }
        }
    }
    true
}

/// Scheduled expansive collection: score matches before applying any of
/// them, apply only the utility-top `quota` prefix, and ban the deferred
/// `(rule, class)` pairs. Scoring reads only class metadata and
/// substitutions, so no e-node is added for a match the quota defers.
/// Returns `false` when anything was left unprocessed for this rule -- a
/// quota deferral, a banned match, or a budget interruption -- so the
/// caller keeps the rule's delta epoch unconsumed and the leftovers stay
/// visible to later delta scans.
fn collect_scheduled_expansive(
    eg: &mut EGraph,
    name: &str,
    matches: Vec<(usize, Subst)>,
    node_limit: usize,
    pending: &mut PendingMerges,
) -> bool {
    // Banned pairs are filtered on the representative the matcher reported.
    let mut banned_seen = false;
    let candidates: Vec<(usize, Subst)> = matches
        .into_iter()
        .filter(|(cid, _)| {
            if eg.scheduler.is_banned(name, *cid) {
                banned_seen = true;
                false
            } else {
                true
            }
        })
        .collect();
    if candidates.is_empty() {
        return !banned_seen;
    }
    // Distinct substitution roots per candidate, for the utility features:
    // how many distinct const classes the match binds, and whether any
    // bound class is shared with a sibling candidate.
    let mut subst_roots: Vec<Vec<usize>> = Vec::with_capacity(candidates.len());
    let mut root_candidate_count: FastMap<usize, usize> = FastMap::default();
    for (_, subst) in &candidates {
        let mut roots: Vec<usize> = subst.iter().map(|(_, cid)| eg.find(*cid)).collect();
        roots.sort_unstable();
        roots.dedup();
        for &root in &roots {
            *root_candidate_count.entry(root).or_insert(0) += 1;
        }
        subst_roots.push(roots);
    }
    let class_is_const = |eg: &mut EGraph, cid: usize| {
        let root = eg.find(cid);
        eg.class(root).is_some_and(|class| class.meta.is_const)
    };
    let mut scored: Vec<(usize, usize, usize, Subst)> = Vec::with_capacity(candidates.len());
    for (sequence, ((cid, subst), roots)) in candidates.into_iter().zip(subst_roots).enumerate() {
        let shared = roots.iter().any(|root| root_candidate_count[root] > 1);
        let const_subst_count = roots
            .iter()
            .filter(|&&root| class_is_const(eg, root))
            .count();
        let utility = scheduler::match_utility(class_is_const(eg, cid), const_subst_count, shared);
        scored.push((utility, sequence, cid, subst));
    }
    // Highest utility first; the match sequence breaks ties, so the prefix
    // is a pure function of the match list.
    scored.sort_by(|left, right| right.0.cmp(&left.0).then_with(|| left.1.cmp(&right.1)));
    let quota = eg.scheduler.quota(name);
    let split = quota.min(scored.len());
    let deferred: Vec<usize> = scored[split..].iter().map(|(_, _, cid, _)| *cid).collect();
    let any_deferred = !deferred.is_empty();
    eg.scheduler.record_exceed(name, &deferred);
    for (_, _, cid, subst) in &scored[..split] {
        let Some(new_cid) = apply_rule(eg, name, *cid, subst) else {
            continue;
        };
        if eg.find(new_cid) != eg.find(*cid) {
            pending.push((*cid, new_cid, name.to_string()));
            if eg.num_nodes() + pending.len() >= node_limit {
                return false;
            }
        }
    }
    !banned_seen && !any_deferred
}

/// Merge a pending list and rebuild, returning the rules that actually merged.
fn apply_pending(eg: &mut EGraph, pending: Vec<(usize, usize, String)>) -> (bool, Vec<String>) {
    let mut any_merged = false;
    let mut triggered: Vec<String> = Vec::new();
    for (class1, class2, rule_name) in pending {
        if eg.find(class1) != eg.find(class2) {
            eg.merge(class1, class2);
            any_merged = true;
            if !triggered.contains(&rule_name) {
                triggered.push(rule_name);
            }
        }
    }
    eg.rebuild();
    (any_merged, triggered)
}

/// Run one saturation phase to a fixpoint or budget, returning
/// `(triggered_rules, entered_iterations)`.
fn saturate_phase(
    eg: &mut EGraph,
    names: &[String],
    max_iterations: usize,
    node_limit: usize,
    num_threads: usize,
) -> (Vec<String>, usize) {
    let mut triggered: Vec<String> = Vec::new();
    let mut iterations = 0usize;
    for _ in 0..max_iterations {
        if eg.num_nodes() >= node_limit {
            break;
        }
        iterations += 1;
        let pending = pending_merges_with_threads(eg, names, node_limit, num_threads);
        if pending.is_empty() {
            break;
        }
        let (any_merged, iteration_rules) = apply_pending(eg, pending);
        for rule in iteration_rules {
            if !triggered.contains(&rule) {
                triggered.push(rule);
            }
        }
        if !any_merged {
            break;
        }
    }
    (triggered, iterations)
}

/// Deterministic summary of a two-phase stratified saturation run (MKT-1802).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StratifiedReport {
    /// Rules that merged at least one pair in Tier 1, in first-trigger order.
    pub tier1_triggered: Vec<String>,
    /// Rules that merged at least one pair in Tier 2, in first-trigger order.
    pub tier2_triggered: Vec<String>,
    /// Combined triggered rules (Tier 1 then Tier 2, deduplicated).
    pub triggered: Vec<String>,
    /// Saturation iterations entered in Tier 1.
    pub tier1_iterations: usize,
    /// Saturation iterations entered in Tier 2.
    pub tier2_iterations: usize,
    /// Node count after Tier 1 finished.
    pub tier1_nodes: usize,
    /// Node count after Tier 2 finished.
    pub tier2_nodes: usize,
}

/// Run equality saturation to a fixpoint or a budget.
pub fn saturate(
    eg: &mut EGraph,
    names: &[String],
    max_iterations: usize,
    node_limit: usize,
) -> Vec<String> {
    saturate_with_threads(
        eg,
        names,
        max_iterations,
        node_limit,
        resolve_num_threads(None),
    )
}

/// Run equality saturation using up to `num_threads` worker threads for
/// read-only rule e-matching.
pub fn saturate_with_threads(
    eg: &mut EGraph,
    names: &[String],
    max_iterations: usize,
    node_limit: usize,
    num_threads: usize,
) -> Vec<String> {
    saturate_phase(eg, names, max_iterations, node_limit, num_threads).0
}

/// Run two-phase stratified equality saturation with isolated tier budgets (MKT-1802).
///
/// Phase 1 runs Tier-1 (directed collapse / shrinking) rules to fixed point
/// under `(tier1_max_iterations, tier1_node_limit)`. Phase 2 then runs Tier-2
/// (choice-preserving tactic) rules under `(tier2_max_iterations, tier2_node_limit)`.
pub fn saturate_stratified_report(
    eg: &mut EGraph,
    names: &[String],
    tier1_max_iterations: usize,
    tier1_node_limit: usize,
    tier2_max_iterations: usize,
    tier2_node_limit: usize,
) -> StratifiedReport {
    saturate_stratified_report_with_threads(
        eg,
        names,
        tier1_max_iterations,
        tier1_node_limit,
        tier2_max_iterations,
        tier2_node_limit,
        resolve_num_threads(None),
    )
}

/// Run two-phase stratified equality saturation using up to `num_threads`
/// worker threads for read-only rule e-matching.
pub fn saturate_stratified_report_with_threads(
    eg: &mut EGraph,
    names: &[String],
    tier1_max_iterations: usize,
    tier1_node_limit: usize,
    tier2_max_iterations: usize,
    tier2_node_limit: usize,
    num_threads: usize,
) -> StratifiedReport {
    let (tier1_names, tier2_names) = scheduler::partition_rules_by_tier(names);
    let (mut tier1_triggered, mut tier1_iterations) = if tier1_names.is_empty() {
        (Vec::new(), 0)
    } else {
        saturate_phase(
            eg,
            &tier1_names,
            tier1_max_iterations,
            tier1_node_limit,
            num_threads,
        )
    };
    let tier1_nodes = eg.num_nodes();
    let (tier2_triggered, tier2_iterations) = if tier2_names.is_empty() {
        (Vec::new(), 0)
    } else {
        saturate_phase(
            eg,
            &tier2_names,
            tier2_max_iterations,
            tier2_node_limit,
            num_threads,
        )
    };
    if !tier2_triggered.is_empty() && !tier1_names.is_empty() {
        let (post_t1_triggered, post_t1_iterations) = saturate_phase(
            eg,
            &tier1_names,
            tier1_max_iterations,
            tier1_node_limit,
            num_threads,
        );
        tier1_iterations += post_t1_iterations;
        for rule in post_t1_triggered {
            if !tier1_triggered.contains(&rule) {
                tier1_triggered.push(rule);
            }
        }
    }
    let tier2_nodes = eg.num_nodes();
    let mut triggered = tier1_triggered.clone();
    for rule in &tier2_triggered {
        if !triggered.contains(rule) {
            triggered.push(rule.clone());
        }
    }
    StratifiedReport {
        tier1_triggered,
        tier2_triggered,
        triggered,
        tier1_iterations,
        tier2_iterations,
        tier1_nodes,
        tier2_nodes,
    }
}

/// Run two-phase stratified equality saturation, returning triggered rule names (MKT-1802).
pub fn saturate_stratified(
    eg: &mut EGraph,
    names: &[String],
    tier1_max_iterations: usize,
    tier1_node_limit: usize,
    tier2_max_iterations: usize,
    tier2_node_limit: usize,
) -> Vec<String> {
    saturate_stratified_with_threads(
        eg,
        names,
        tier1_max_iterations,
        tier1_node_limit,
        tier2_max_iterations,
        tier2_node_limit,
        resolve_num_threads(None),
    )
}

/// Run two-phase stratified equality saturation using up to `num_threads`
/// worker threads for read-only rule e-matching.
pub fn saturate_stratified_with_threads(
    eg: &mut EGraph,
    names: &[String],
    tier1_max_iterations: usize,
    tier1_node_limit: usize,
    tier2_max_iterations: usize,
    tier2_node_limit: usize,
    num_threads: usize,
) -> Vec<String> {
    saturate_stratified_report_with_threads(
        eg,
        names,
        tier1_max_iterations,
        tier1_node_limit,
        tier2_max_iterations,
        tier2_node_limit,
        num_threads,
    )
    .triggered
}

/// Execute exactly one saturation iteration.
///
/// Returns the rules that produced a new equivalence this iteration, or `None`
/// when the loop would stop (budget exhausted, nothing pending, or every
/// pending pair was already equivalent).
pub fn saturate_step(eg: &mut EGraph, names: &[String], node_limit: usize) -> Option<Vec<String>> {
    saturate_step_with_threads(eg, names, node_limit, resolve_num_threads(None))
}

/// Execute exactly one saturation iteration using up to `num_threads` worker
/// threads for read-only rule e-matching.
pub fn saturate_step_with_threads(
    eg: &mut EGraph,
    names: &[String],
    node_limit: usize,
    num_threads: usize,
) -> Option<Vec<String>> {
    if eg.num_nodes() >= node_limit {
        return None;
    }
    let pending = pending_merges_with_threads(eg, names, node_limit, num_threads);
    if pending.is_empty() {
        return None;
    }
    let (any_merged, triggered) = apply_pending(eg, pending);
    if any_merged {
        Some(triggered)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::egraph::{Attr, ClassMeta, Dim, ENode};

    fn matmul_meta(m: i64, n: i64) -> ClassMeta {
        ClassMeta {
            shape: Some(vec![Dim::Int(m), Dim::Int(n)]),
            dtype: Some("torch.float32".to_string()),
            ..ClassMeta::default()
        }
    }

    #[test]
    fn stratified_saturation_runs_tier1_before_tier2_with_isolated_budgets() {
        let mut eg = EGraph::new();
        let a = eg.add(
            ENode::new("leaf", vec![], vec![Attr::Str("a".into())]),
            Some(matmul_meta(2, 3)),
        );
        let b = eg.add(
            ENode::new("leaf", vec![], vec![Attr::Str("b".into())]),
            Some(matmul_meta(3, 4)),
        );
        let c = eg.add(
            ENode::new("leaf", vec![], vec![Attr::Str("c".into())]),
            Some(matmul_meta(4, 5)),
        );
        let neg_a = eg.add(ENode::new("neg", vec![a], vec![]), Some(matmul_meta(2, 3)));
        let dneg_a = eg.add(
            ENode::new("neg", vec![neg_a], vec![]),
            Some(matmul_meta(2, 3)),
        );
        let ab = eg.add(
            ENode::new("matmul", vec![dneg_a, b], vec![]),
            Some(matmul_meta(2, 4)),
        );
        let _abc = eg.add(
            ENode::new("matmul", vec![ab, c], vec![]),
            Some(matmul_meta(2, 5)),
        );

        // Caller lists Tier-2 expansive rule *before* Tier-1 collapse rule.
        let rules = vec!["matmul_assoc_right".to_string(), "double_neg".to_string()];
        let report = saturate_stratified_report(&mut eg, &rules, 8, 100, 8, 100);
        assert_eq!(report.tier1_triggered, vec!["double_neg".to_string()]);
        assert_eq!(
            report.tier2_triggered,
            vec!["matmul_assoc_right".to_string()]
        );
        assert_eq!(
            report.triggered,
            vec!["double_neg".to_string(), "matmul_assoc_right".to_string()]
        );
        assert_eq!(eg.find(dneg_a), eg.find(a));
    }

    #[test]
    fn stratified_saturation_isolates_tier1_and_tier2_node_budgets() {
        let mut eg = EGraph::new();
        let a = eg.add(
            ENode::new("leaf", vec![], vec![Attr::Str("a".into())]),
            Some(matmul_meta(2, 3)),
        );
        let b = eg.add(
            ENode::new("leaf", vec![], vec![Attr::Str("b".into())]),
            Some(matmul_meta(3, 4)),
        );
        let c = eg.add(
            ENode::new("leaf", vec![], vec![Attr::Str("c".into())]),
            Some(matmul_meta(4, 5)),
        );
        let neg_a = eg.add(ENode::new("neg", vec![a], vec![]), Some(matmul_meta(2, 3)));
        let dneg_a = eg.add(
            ENode::new("neg", vec![neg_a], vec![]),
            Some(matmul_meta(2, 3)),
        );
        let ab = eg.add(
            ENode::new("matmul", vec![dneg_a, b], vec![]),
            Some(matmul_meta(2, 4)),
        );
        let _abc = eg.add(
            ENode::new("matmul", vec![ab, c], vec![]),
            Some(matmul_meta(2, 5)),
        );
        let initial_nodes = eg.num_nodes();

        let rules = vec!["matmul_assoc_right".to_string(), "double_neg".to_string()];
        // Exhaust Tier-1 node limit immediately (tier1_node_limit == initial_nodes),
        // while giving Tier-2 an isolated generous budget: Tier-2 still runs.
        let report = saturate_stratified_report(&mut eg, &rules, 8, initial_nodes, 8, 100);
        assert!(report.tier1_triggered.is_empty());
        assert_eq!(report.tier1_iterations, 0);
        assert_eq!(
            report.tier2_triggered,
            vec!["matmul_assoc_right".to_string()]
        );
        assert!(report.tier2_iterations >= 1);
    }

    #[test]
    fn stratified_saturation_skips_empty_tier1_or_tier2_and_returns_triggered() {
        let build_graph = || {
            let mut eg = EGraph::new();
            let a = eg.add(
                ENode::new("leaf", vec![], vec![Attr::Str("a".into())]),
                Some(matmul_meta(2, 3)),
            );
            let b = eg.add(
                ENode::new("leaf", vec![], vec![Attr::Str("b".into())]),
                Some(matmul_meta(3, 4)),
            );
            let c = eg.add(
                ENode::new("leaf", vec![], vec![Attr::Str("c".into())]),
                Some(matmul_meta(4, 5)),
            );
            let neg_a = eg.add(ENode::new("neg", vec![a], vec![]), Some(matmul_meta(2, 3)));
            let dneg_a = eg.add(
                ENode::new("neg", vec![neg_a], vec![]),
                Some(matmul_meta(2, 3)),
            );
            let ab = eg.add(
                ENode::new("matmul", vec![dneg_a, b], vec![]),
                Some(matmul_meta(2, 4)),
            );
            let _abc = eg.add(
                ENode::new("matmul", vec![ab, c], vec![]),
                Some(matmul_meta(2, 5)),
            );
            (eg, a, dneg_a)
        };

        // Tier-1 empty: only Tier-2 rules supplied.
        let (mut eg_t2, a2, dneg_a2) = build_graph();
        let t2_only = vec!["matmul_assoc_right".to_string()];
        let report_t2 = saturate_stratified_report(&mut eg_t2, &t2_only, 8, 100, 8, 100);
        assert!(report_t2.tier1_triggered.is_empty());
        assert_eq!(report_t2.tier1_iterations, 0);
        assert_eq!(
            report_t2.tier2_triggered,
            vec!["matmul_assoc_right".to_string()]
        );
        assert!(report_t2.tier2_iterations >= 1);
        assert_ne!(eg_t2.find(dneg_a2), eg_t2.find(a2));

        // Tier-2 empty: only Tier-1 rules supplied.
        let (mut eg_t1, a1, dneg_a1) = build_graph();
        let t1_only = vec!["double_neg".to_string()];
        let report_t1 = saturate_stratified_report(&mut eg_t1, &t1_only, 8, 100, 8, 100);
        assert_eq!(report_t1.tier1_triggered, vec!["double_neg".to_string()]);
        assert!(report_t1.tier1_iterations >= 1);
        assert!(report_t1.tier2_triggered.is_empty());
        assert_eq!(report_t1.tier2_iterations, 0);
        assert_eq!(report_t1.tier1_nodes, report_t1.tier2_nodes);
        assert_eq!(eg_t1.find(dneg_a1), eg_t1.find(a1));

        // Direct saturate_stratified wrapper with mixed rules and empty rules.
        let (mut eg_both, a3, dneg_a3) = build_graph();
        let mixed = vec!["matmul_assoc_right".to_string(), "double_neg".to_string()];
        let triggered = saturate_stratified(&mut eg_both, &mixed, 8, 100, 8, 100);
        assert_eq!(
            triggered,
            vec!["double_neg".to_string(), "matmul_assoc_right".to_string()]
        );
        assert_eq!(eg_both.find(dneg_a3), eg_both.find(a3));

        let empty_triggered = saturate_stratified(&mut eg_both, &[], 8, 100, 8, 100);
        assert!(empty_triggered.is_empty());
    }

    #[test]
    fn stratified_saturation_merges_lora_after_tier2_assoc() {
        let mut eg = EGraph::new();
        let meta_3d = |d: i64| ClassMeta {
            shape: Some(vec![Dim::Int(2), Dim::Int(32), Dim::Int(d)]),
            dtype: Some("float32".to_string()),
            is_const: false,
            ..Default::default()
        };
        let meta_2d = |r: i64, c: i64| ClassMeta {
            shape: Some(vec![Dim::Int(r), Dim::Int(c)]),
            dtype: Some("float32".to_string()),
            is_const: true,
            ..Default::default()
        };
        let x = eg.add(
            ENode::new("leaf", vec![], vec![Attr::Str("x".into())]),
            Some(meta_3d(128)),
        );
        let w0 = eg.add(
            ENode::new("leaf", vec![], vec![Attr::Str("w0".into())]),
            Some(meta_2d(128, 128)),
        );
        let b0 = eg.add(
            ENode::new("leaf", vec![], vec![Attr::Str("b0".into())]),
            Some(ClassMeta {
                shape: Some(vec![Dim::Int(128)]),
                dtype: Some("float32".to_string()),
                is_const: true,
                ..Default::default()
            }),
        );
        let wa = eg.add(
            ENode::new("leaf", vec![], vec![Attr::Str("wa".into())]),
            Some(meta_2d(128, 16)),
        );
        let wb = eg.add(
            ENode::new("leaf", vec![], vec![Attr::Str("wb".into())]),
            Some(meta_2d(16, 128)),
        );
        let mm0 = eg.add(
            ENode::new("matmul", vec![x, w0], vec![]),
            Some(meta_3d(128)),
        );
        let add0 = eg.add(ENode::new("add", vec![mm0, b0], vec![]), Some(meta_3d(128)));
        let mma = eg.add(ENode::new("matmul", vec![x, wa], vec![]), Some(meta_3d(16)));
        let mmb = eg.add(
            ENode::new("matmul", vec![mma, wb], vec![]),
            Some(meta_3d(128)),
        );
        let _root = eg.add(
            ENode::new("add", vec![add0, mmb], vec![]),
            Some(meta_3d(128)),
        );

        let rules = vec![
            "matmul_assoc_right".to_string(),
            "affine_branch_lora_merge".to_string(),
        ];
        let triggered = saturate_stratified(&mut eg, &rules, 8, 5000, 8, 5000);
        assert!(
            triggered.contains(&"affine_branch_lora_merge".to_string()),
            "triggered={triggered:?}"
        );
    }
}
