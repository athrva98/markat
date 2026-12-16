//! Back-binding e-matching over the e-graph.
//!
//! This is a direct port of the reference matcher: a pattern variable binds to
//! the first e-class it meets, a repeated variable only matches an equivalent
//! class, and operator patterns expand over every e-node in the candidate class.
//! Match order is ascending class id, then the class's e-node order; that order
//! is what determines the sequence in which rewrites enqueue merges.

use crate::egraph::{EClass, EGraph};
use crate::fastmap::FastSet;
use crate::unionfind::UnionFind;

/// A substitution stack from pattern variable name to e-class identifier.
///
/// A stack keeps binding and backtracking allocation-light; lookups scan the
/// (at most four) entries of the standard rules.
pub type Subst = Vec<(String, usize)>;

/// Look up a variable in a substitution stack.
pub fn subst_get(subst: &Subst, name: &str) -> Option<usize> {
    subst
        .iter()
        .rev()
        .find(|(key, _)| key == name)
        .map(|(_, value)| *value)
}

/// An e-matching pattern.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Pattern {
    /// Matches any e-class and binds the variable name to it.
    Var(String),
    /// Matches an e-node with the given operator and child patterns.
    Op(String, Vec<Pattern>),
}

impl Pattern {
    /// Convenience constructor for an operator pattern.
    pub fn op(op: impl Into<String>, args: Vec<Pattern>) -> Self {
        Pattern::Op(op.into(), args)
    }

    /// Convenience constructor for a pattern variable.
    pub fn var(name: impl Into<String>) -> Self {
        Pattern::Var(name.into())
    }
}

/// Find every `(class id, substitution)` match of `pattern`.
///
/// Only representative classes are visited. Operator patterns consult the
/// operator index so unrelated classes are never scanned; variable patterns
/// visit every root.
pub fn ematch(eg: &mut EGraph, pattern: &Pattern) -> Vec<(usize, Subst)> {
    ematch_delta(eg, pattern, 0).0
}

fn collect_op_depths<'a>(pattern: &'a Pattern, depth: usize, out: &mut Vec<(&'a str, usize)>) {
    if let Pattern::Op(op, children) = pattern {
        out.push((op.as_str(), depth));
        for child in children {
            collect_op_depths(child, depth + 1, out);
        }
    }
}

/// Find every `(class id, substitution)` match of `pattern` that involves at
/// least one e-node with `epoch > since_epoch`, returning `(matches, inspected_nodes)`.
///
/// When `since_epoch == 0`, every live node is treated as new. Candidate root
/// classes are visited in ascending class-id order and e-nodes in insertion
/// order, preserving exact determinism with full matching.
pub fn ematch_delta(
    eg: &mut EGraph,
    pattern: &Pattern,
    since_epoch: u64,
) -> (Vec<(usize, Subst)>, usize) {
    if since_epoch == 0 {
        let candidates = match pattern {
            Pattern::Op(op, _) => eg.classes_with_op(op),
            Pattern::Var(_) => eg.root_ids(),
        };
        let mut matches = Vec::new();
        let mut inspected = 0usize;
        for cid in candidates {
            let EGraph { classes, uf, .. } = eg;
            if uf.find(cid) != cid {
                continue;
            }
            if classes.get(cid).and_then(Option::as_ref).is_none() {
                continue;
            }
            let mut found: Vec<(Subst, bool)> = Vec::new();
            match_in_class_delta(
                classes,
                uf,
                pattern,
                cid,
                &Subst::new(),
                0,
                true,
                &mut inspected,
                &mut found,
            );
            for (subst, _) in found {
                matches.push((cid, subst));
            }
        }
        return (matches, inspected);
    }

    let root_op = match pattern {
        Pattern::Op(op, _) => op.as_str(),
        Pattern::Var(_) => return ematch_delta(eg, pattern, 0),
    };

    let mut op_depths = Vec::new();
    collect_op_depths(pattern, 0, &mut op_depths);

    let mut candidate_set: FastSet<usize> = FastSet::default();
    for (op, depth) in op_depths {
        let delta_cids = eg.delta_classes_for_op(op, since_epoch);
        if delta_cids.is_empty() {
            continue;
        }
        if depth == 0 {
            for cid in delta_cids {
                candidate_set.insert(cid);
            }
        } else {
            let mut frontier: Vec<usize> = delta_cids;
            for step in 0..depth {
                let is_last = step + 1 == depth;
                let mut next_frontier: FastSet<usize> = FastSet::default();
                for cid in frontier {
                    let root = eg.uf.find(cid);
                    let len = eg
                        .classes
                        .get(root)
                        .and_then(Option::as_ref)
                        .map(|c| c.parents.len())
                        .unwrap_or(0);
                    for i in 0..len {
                        let (is_match_op, p_cid) = {
                            let cls = eg.classes[root].as_ref().unwrap();
                            let (ref p_node, p_cid) = cls.parents[i];
                            (!is_last || p_node.op == root_op, p_cid)
                        };
                        if is_match_op {
                            next_frontier.insert(eg.uf.find(p_cid));
                        }
                    }
                }
                frontier = next_frontier.into_iter().collect();
                if frontier.is_empty() {
                    break;
                }
            }
            for cid in frontier {
                candidate_set.insert(cid);
            }
        }
    }

    if candidate_set.is_empty() {
        return (Vec::new(), 0);
    }

    let mut candidates: Vec<usize> = candidate_set.into_iter().collect();
    candidates.sort_unstable();

    let mut matches = Vec::new();
    let mut inspected = 0usize;
    for cid in candidates {
        let EGraph { classes, uf, .. } = eg;
        if uf.find(cid) != cid {
            continue;
        }
        if classes.get(cid).and_then(Option::as_ref).is_none() {
            continue;
        }
        let mut found: Vec<(Subst, bool)> = Vec::new();
        match_in_class_delta(
            classes,
            uf,
            pattern,
            cid,
            &Subst::new(),
            since_epoch,
            false,
            &mut inspected,
            &mut found,
        );
        for (subst, has_delta) in found {
            if has_delta {
                matches.push((cid, subst));
            }
        }
    }
    (matches, inspected)
}

/// Match `pattern` against a single class, appending each `(substitution, has_delta)`.
#[allow(clippy::too_many_arguments)]
fn match_in_class_delta(
    classes: &[Option<EClass>],
    uf: &mut UnionFind,
    pattern: &Pattern,
    cid: usize,
    subst: &Subst,
    since_epoch: u64,
    has_delta: bool,
    inspected: &mut usize,
    out: &mut Vec<(Subst, bool)>,
) {
    let cid = uf.find(cid);
    match pattern {
        Pattern::Var(name) => match subst_get(subst, name) {
            Some(bound) => {
                if uf.find(bound) == cid {
                    out.push((subst.clone(), has_delta));
                }
            }
            None => {
                let mut next = subst.clone();
                next.push((name.clone(), cid));
                out.push((next, has_delta));
            }
        },
        Pattern::Op(op, child_patterns) => {
            let Some(class) = classes.get(cid).and_then(Option::as_ref) else {
                return;
            };
            let class_delta = has_delta || class.max_epoch > since_epoch;
            for node in &class.nodes {
                if &node.op != op || node.args.len() != child_patterns.len() {
                    continue;
                }
                *inspected += 1;
                if let [only_child] = child_patterns.as_slice() {
                    match_in_class_delta(
                        classes,
                        uf,
                        only_child,
                        node.args[0],
                        subst,
                        since_epoch,
                        class_delta,
                        inspected,
                        out,
                    );
                    continue;
                }
                let mut partial: Vec<(Subst, bool)> = vec![(subst.clone(), class_delta)];
                for (child_pattern, child_cid) in child_patterns.iter().zip(node.args.iter()) {
                    let mut next_partial: Vec<(Subst, bool)> = Vec::new();
                    for (candidate, cand_delta) in &partial {
                        match_in_class_delta(
                            classes,
                            uf,
                            child_pattern,
                            *child_cid,
                            candidate,
                            since_epoch,
                            *cand_delta,
                            inspected,
                            &mut next_partial,
                        );
                    }
                    partial = next_partial;
                    if partial.is_empty() {
                        break;
                    }
                }
                out.extend(partial);
            }
        }
    }
}
