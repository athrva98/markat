//! Back-binding e-matching over the e-graph.
//!
//! This is a direct port of the reference matcher: a pattern variable binds to
//! the first e-class it meets, a repeated variable only matches an equivalent
//! class, and operator patterns expand over every e-node in the candidate class.
//! Match order is ascending class id, then the class's e-node order; that order
//! is what determines the sequence in which rewrites enqueue merges.

use crate::egraph::{EClass, EGraph};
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
    let candidates = match pattern {
        Pattern::Op(op, _) => eg.classes_with_op(op),
        Pattern::Var(_) => eg.root_ids(),
    };
    let mut matches = Vec::new();
    for cid in candidates {
        let EGraph { classes, uf, .. } = eg;
        if uf.find(cid) != cid {
            continue;
        }
        if classes.get(cid).and_then(Option::as_ref).is_none() {
            continue;
        }
        let mut found: Vec<Subst> = Vec::new();
        match_in_class(classes, uf, pattern, cid, &Subst::new(), &mut found);
        for subst in found {
            matches.push((cid, subst));
        }
    }
    matches
}

/// Match `pattern` against a single class, appending each full substitution.
fn match_in_class(
    classes: &[Option<EClass>],
    uf: &mut UnionFind,
    pattern: &Pattern,
    cid: usize,
    subst: &Subst,
    out: &mut Vec<Subst>,
) {
    let cid = uf.find(cid);
    match pattern {
        Pattern::Var(name) => match subst_get(subst, name) {
            Some(bound) => {
                if uf.find(bound) == cid {
                    out.push(subst.clone());
                }
            }
            None => {
                let mut next = subst.clone();
                next.push((name.clone(), cid));
                out.push(next);
            }
        },
        Pattern::Op(op, child_patterns) => {
            let Some(class) = classes.get(cid).and_then(Option::as_ref) else {
                return;
            };
            for node in &class.nodes {
                if &node.op != op || node.args.len() != child_patterns.len() {
                    continue;
                }
                let mut partial: Vec<Subst> = vec![subst.clone()];
                for (child_pattern, child_cid) in child_patterns.iter().zip(node.args.iter()) {
                    let mut next_partial: Vec<Subst> = Vec::new();
                    for candidate in &partial {
                        match_in_class(
                            classes,
                            uf,
                            child_pattern,
                            *child_cid,
                            candidate,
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
