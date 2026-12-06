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

use crate::egraph::EGraph;
use crate::ematching::ematch;
use crate::rules::{apply_rule, pattern_for};

/// Collect the merges one saturation iteration would perform.
pub fn pending_merges(
    eg: &mut EGraph,
    names: &[String],
    node_limit: usize,
) -> Vec<(usize, usize, String)> {
    let mut pending: Vec<(usize, usize, String)> = Vec::new();
    for name in names {
        let Some(pattern) = pattern_for(name) else {
            continue;
        };
        for (cid, subst) in ematch(eg, &pattern) {
            let Some(new_cid) = apply_rule(eg, name, cid, &subst) else {
                continue;
            };
            if eg.find(new_cid) != eg.find(cid) {
                pending.push((cid, new_cid, name.clone()));
                if eg.num_nodes() + pending.len() >= node_limit {
                    break;
                }
            }
        }
        if eg.num_nodes() + pending.len() >= node_limit {
            break;
        }
    }
    pending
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
