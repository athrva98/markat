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
//! independent of the order in which the rules run.
//!
//! ## CERES scheduling under budget pressure (MKT-1385)
//!
//! When the remaining node budget is pressured ([`crate::scheduler::is_pressured`]),
//! the iteration instead runs the deterministic scheduled order (Shrinking,
//! Bridge, Expansive) and caps each expansive rule at its backoff quota of
//! utility-top matches per iteration, banning deferred `(rule, class)` pairs
//! for `2**e` scheduled iterations (see `scheduler.rs`). With a generous
//! budget the legacy caller order above runs unchanged, so non-pressured
//! triggered order, node insertion order, and selections are byte-identical
//! to the pre-scheduler engine; `saturate` and `saturate_step` share
//! [`pending_merges`], so stepped and one-shot runs agree under pressure too.

use crate::egraph::EGraph;
use crate::ematching::{ematch, Pattern, Subst};
use crate::fastmap::FastMap;
use crate::rules::{apply_rule, pattern_for};
use crate::scheduler::{self, RuleClass};

type PendingMerges = Vec<(usize, usize, String)>;

/// Collect the merges one saturation iteration would perform.
pub fn pending_merges(eg: &mut EGraph, names: &[String], node_limit: usize) -> PendingMerges {
    if !scheduler::is_pressured(eg.num_nodes(), node_limit) {
        return pending_merges_legacy(eg, names, node_limit);
    }
    eg.scheduler.begin_iteration();
    let ordered = scheduler::scheduled_rule_names(names);
    let mut pending: PendingMerges = Vec::new();
    for name in &ordered {
        let Some(pattern) = pattern_for(name) else {
            continue;
        };
        if scheduler::classify_rule(name) == RuleClass::Expansive {
            collect_scheduled_expansive(eg, name, &pattern, node_limit, &mut pending);
        } else {
            collect_rule(eg, name, &pattern, node_limit, &mut pending);
        }
        if eg.num_nodes() + pending.len() >= node_limit {
            break;
        }
    }
    pending
}

/// The pre-scheduler flat loop: every rule in caller order, every match.
fn pending_merges_legacy(eg: &mut EGraph, names: &[String], node_limit: usize) -> PendingMerges {
    let mut pending: PendingMerges = Vec::new();
    for name in names {
        let Some(pattern) = pattern_for(name) else {
            continue;
        };
        collect_rule(eg, name, &pattern, node_limit, &mut pending);
        if eg.num_nodes() + pending.len() >= node_limit {
            break;
        }
    }
    pending
}

/// E-match one rule and apply every match, appending distinct-class merges.
fn collect_rule(
    eg: &mut EGraph,
    name: &str,
    pattern: &Pattern,
    node_limit: usize,
    pending: &mut PendingMerges,
) {
    for (cid, subst) in ematch(eg, pattern) {
        let Some(new_cid) = apply_rule(eg, name, cid, &subst) else {
            continue;
        };
        if eg.find(new_cid) != eg.find(cid) {
            pending.push((cid, new_cid, name.to_string()));
            if eg.num_nodes() + pending.len() >= node_limit {
                break;
            }
        }
    }
}

/// Scheduled expansive collection: score matches before applying any of
/// them, apply only the utility-top `quota` prefix, and ban the deferred
/// `(rule, class)` pairs. Scoring reads only class metadata and
/// substitutions, so no e-node is added for a match the quota defers.
fn collect_scheduled_expansive(
    eg: &mut EGraph,
    name: &str,
    pattern: &Pattern,
    node_limit: usize,
    pending: &mut PendingMerges,
) {
    // Banned pairs are filtered on the representative the matcher reported.
    let matches: Vec<(usize, Subst)> = ematch(eg, pattern)
        .into_iter()
        .filter(|(cid, _)| !eg.scheduler.is_banned(name, *cid))
        .collect();
    if matches.is_empty() {
        return;
    }
    // Distinct substitution roots per candidate, for the utility features:
    // how many distinct const classes the match binds, and whether any
    // bound class is shared with a sibling candidate.
    let mut subst_roots: Vec<Vec<usize>> = Vec::with_capacity(matches.len());
    let mut root_candidate_count: FastMap<usize, usize> = FastMap::default();
    for (_, subst) in &matches {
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
    let mut scored: Vec<(usize, usize, usize, Subst)> = Vec::with_capacity(matches.len());
    for (sequence, ((cid, subst), roots)) in matches.into_iter().zip(subst_roots).enumerate() {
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
    eg.scheduler.record_exceed(name, &deferred);
    for (_, _, cid, subst) in &scored[..split] {
        let Some(new_cid) = apply_rule(eg, name, *cid, subst) else {
            continue;
        };
        if eg.find(new_cid) != eg.find(*cid) {
            pending.push((*cid, new_cid, name.to_string()));
            if eg.num_nodes() + pending.len() >= node_limit {
                break;
            }
        }
    }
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

/// Run equality saturation to a fixpoint or a budget.
pub fn saturate(
    eg: &mut EGraph,
    names: &[String],
    max_iterations: usize,
    node_limit: usize,
) -> Vec<String> {
    let mut triggered: Vec<String> = Vec::new();
    for _ in 0..max_iterations {
        if eg.num_nodes() >= node_limit {
            break;
        }
        let pending = pending_merges(eg, names, node_limit);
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
    triggered
}

/// Execute exactly one saturation iteration.
///
/// Returns the rules that produced a new equivalence this iteration, or `None`
/// when the loop would stop (budget exhausted, nothing pending, or every
/// pending pair was already equivalent).
pub fn saturate_step(eg: &mut EGraph, names: &[String], node_limit: usize) -> Option<Vec<String>> {
    if eg.num_nodes() >= node_limit {
        return None;
    }
    let pending = pending_merges(eg, names, node_limit);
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
