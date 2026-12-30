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

/// Minimum candidate class count before spawning worker threads within one rule.
const PAR_CANDIDATE_MIN: usize = 1024;
/// Minimum candidates assigned per worker thread to amortize thread-spawn cost.
const PAR_CANDIDATES_PER_THREAD: usize = 512;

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
    ematch_delta_with_threads(eg, pattern, since_epoch, 1)
}

/// Thread-aware variant of [`ematch_delta`] that compresses union-find links
/// and matches candidate classes in parallel when beneficial.
pub fn ematch_delta_with_threads(
    eg: &mut EGraph,
    pattern: &Pattern,
    since_epoch: u64,
    num_threads: usize,
) -> (Vec<(usize, Subst)>, usize) {
    eg.compress_uf();
    ematch_delta_ro_with_threads(eg, pattern, since_epoch, num_threads)
}

/// Read-only variant of [`ematch_delta`] suitable for parallel rule matching
/// over a shared `&EGraph` snapshot.
///
/// Call [`EGraph::compress_uf`] before spawning parallel readers so every
/// [`UnionFind::find_ro`] resolves in O(1).
pub fn ematch_delta_ro(
    eg: &EGraph,
    pattern: &Pattern,
    since_epoch: u64,
) -> (Vec<(usize, Subst)>, usize) {
    ematch_delta_ro_with_threads(eg, pattern, since_epoch, 1)
}

/// Match `candidates` against `pattern` in parallel over up to `num_threads`
/// scoped threads, returning `(matches, inspected)` in exact canonical
/// candidate index order.
fn match_candidates_ro(
    eg: &EGraph,
    pattern: &Pattern,
    candidates: &[usize],
    since_epoch: u64,
    initial_has_delta: bool,
    filter_delta: bool,
    num_threads: usize,
) -> (Vec<(usize, Subst)>, usize) {
    let eval_one = |cid: usize| -> (Vec<(usize, Subst)>, usize) {
        if eg.uf.find_ro(cid) != cid {
            return (Vec::new(), 0);
        }
        if eg.classes.get(cid).and_then(Option::as_ref).is_none() {
            return (Vec::new(), 0);
        }
        let mut found: Vec<(Subst, bool)> = Vec::new();
        let mut local_inspected = 0usize;
        match_in_class_delta(
            &eg.classes,
            &eg.uf,
            pattern,
            cid,
            &Subst::new(),
            since_epoch,
            initial_has_delta,
            &mut local_inspected,
            &mut found,
        );
        let local_matches: Vec<(usize, Subst)> = found
            .into_iter()
            .filter_map(|(subst, has_delta)| {
                if !filter_delta || has_delta {
                    Some((cid, subst))
                } else {
                    None
                }
            })
            .collect();
        (local_matches, local_inspected)
    };

    let effective_threads = if num_threads > 1 && candidates.len() >= PAR_CANDIDATE_MIN {
        num_threads
            .min(candidates.len() / PAR_CANDIDATES_PER_THREAD)
            .max(1)
    } else {
        1
    };
    if effective_threads <= 1 {
        let mut matches = Vec::new();
        let mut inspected = 0usize;
        for &cid in candidates {
            let (local_matches, local_inspected) = eval_one(cid);
            matches.extend(local_matches);
            inspected += local_inspected;
        }
        return (matches, inspected);
    }

    let chunks =
        crate::parallel::par_map_indexed(candidates, effective_threads, |_idx, &cid| eval_one(cid));
    let mut matches = Vec::new();
    let mut inspected = 0usize;
    for (local_matches, local_inspected) in chunks {
        matches.extend(local_matches);
        inspected += local_inspected;
    }
    (matches, inspected)
}

/// Parallel candidate-class variant of [`ematch_delta_ro`].
///
/// Candidate roots are collected in ascending class-id order and fanned out
/// across scoped threads when `num_threads > 1` and
/// `candidates.len() >= PAR_CANDIDATE_MIN` (`1024`), assigning at least
/// `PAR_CANDIDATES_PER_THREAD` (`512`) candidates per worker thread.
/// Results are flattened in exact candidate order, guaranteeing bit-for-bit
/// identical matches and intra-iteration rule semantics across thread counts.
pub fn ematch_delta_ro_with_threads(
    eg: &EGraph,
    pattern: &Pattern,
    since_epoch: u64,
    num_threads: usize,
) -> (Vec<(usize, Subst)>, usize) {
    if since_epoch == 0 {
        let candidates = match pattern {
            Pattern::Op(op, _) => eg.classes_with_op(op),
            Pattern::Var(_) => eg.root_ids_ro(),
        };
        return match_candidates_ro(eg, pattern, &candidates, 0, true, false, num_threads);
    }

    let root_op = match pattern {
        Pattern::Op(op, _) => op.as_str(),
        Pattern::Var(_) => return ematch_delta_ro_with_threads(eg, pattern, 0, num_threads),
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
                    let root = eg.uf.find_ro(cid);
                    if let Some(cls) = eg.classes.get(root).and_then(Option::as_ref) {
                        for (p_node, p_cid) in &cls.parents {
                            if !is_last || p_node.op == root_op {
                                next_frontier.insert(eg.uf.find_ro(*p_cid));
                            }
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
    match_candidates_ro(
        eg,
        pattern,
        &candidates,
        since_epoch,
        false,
        true,
        num_threads,
    )
}

/// Match `pattern` against a single class, appending each `(substitution, has_delta)`.
#[allow(clippy::too_many_arguments)]
fn match_in_class_delta(
    classes: &[Option<EClass>],
    uf: &UnionFind,
    pattern: &Pattern,
    cid: usize,
    subst: &Subst,
    since_epoch: u64,
    has_delta: bool,
    inspected: &mut usize,
    out: &mut Vec<(Subst, bool)>,
) {
    let cid = uf.find_ro(cid);
    match pattern {
        Pattern::Var(name) => match subst_get(subst, name) {
            Some(bound) => {
                if uf.find_ro(bound) == cid {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::egraph::ENode;

    #[test]
    fn ematch_delta_ro_matches_compressed_snapshot() {
        let mut eg = EGraph::new();
        let x = eg.add(ENode::new("x", vec![], vec![]), None);
        let y = eg.add(ENode::new("y", vec![], vec![]), None);
        let _add = eg.add(ENode::new("add", vec![x, y], vec![]), None);
        eg.compress_uf();
        let pat = Pattern::Op(
            "add".to_string(),
            vec![Pattern::Var("a".to_string()), Pattern::Var("b".to_string())],
        );
        let (matches, inspected) = ematch_delta_ro(&eg, &pat, 0);
        assert_eq!(matches.len(), 1);
        assert!(inspected >= 1);
        let (empty_matches, _) = ematch_delta_ro(&eg, &pat, u64::MAX);
        assert!(empty_matches.is_empty());
    }
}
