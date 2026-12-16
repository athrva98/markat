//! Behavioral unit tests for the path-compressing union-find (MKT-1408, #419).

use markat_egraph_rs::unionfind::UnionFind;

#[test]
fn new_and_default_start_empty_and_push_allocates_sequential_ids() {
    let mut uf = UnionFind::new();
    assert!(uf.is_empty());
    assert_eq!(uf.len(), 0);

    let default_uf = UnionFind::default();
    assert!(default_uf.is_empty());
    assert_eq!(default_uf.len(), 0);

    let id0 = uf.push();
    let id1 = uf.push();
    let id2 = uf.push();

    assert_eq!((id0, id1, id2), (0, 1, 2));
    assert!(!uf.is_empty());
    assert_eq!(uf.len(), 3);
    assert_eq!(uf.find(id0), id0);
    assert_eq!(uf.find(id1), id1);
    assert_eq!(uf.find(id2), id2);
}

#[test]
fn set_parent_and_find_compress_paths_directly_to_root() {
    let mut uf = UnionFind::new();
    for _ in 0..5 {
        uf.push();
    }
    // Build chain: 4 -> 3 -> 2 -> 1 -> 0.
    uf.set_parent(1, 0);
    uf.set_parent(2, 1);
    uf.set_parent(3, 2);
    uf.set_parent(4, 3);

    assert_eq!(uf.find(4), 0);
    assert_eq!(uf.find(0), 0);

    // Path compression rewrote 4, 3, and 2 to point directly at 0, bypassing 1.
    // Re-parenting 1 to a fresh root 5 must therefore move 1 without moving 2, 3, or 4.
    let new_root = uf.push();
    uf.set_parent(1, new_root);
    assert_eq!(uf.find(1), new_root);
    assert_eq!(uf.find(2), 0);
    assert_eq!(uf.find(3), 0);
    assert_eq!(uf.find(4), 0);
}

#[test]
fn disjoint_sets_stay_isolated_until_roots_merge_and_self_parent_is_idempotent() {
    let mut uf = UnionFind::new();
    for _ in 0..6 {
        uf.push();
    }

    // Set A rooted at 0: {0, 1, 2}.
    uf.set_parent(1, 0);
    uf.set_parent(2, 1);
    // Set B rooted at 4: {3, 4, 5}.
    uf.set_parent(3, 4);
    uf.set_parent(5, 3);

    assert_eq!(uf.find(2), 0);
    assert_eq!(uf.find(5), 4);
    assert_ne!(uf.find(2), uf.find(5));

    // Self-parenting a root preserves its representative and length.
    uf.set_parent(0, 0);
    assert_eq!(uf.find(0), 0);
    assert_eq!(uf.len(), 6);

    // Merging root 4 into root 0 unifies both sets.
    uf.set_parent(4, 0);
    for id in 0..6 {
        assert_eq!(uf.find(id), 0);
    }
}

#[test]
fn clone_isolates_future_merges_from_original() {
    let mut uf = UnionFind::new();
    let a = uf.push();
    let b = uf.push();
    let c = uf.push();
    uf.set_parent(b, a);

    let mut cloned = uf.clone();
    cloned.set_parent(c, a);

    assert_eq!(uf.find(b), a);
    assert_eq!(uf.find(c), c);
    assert_eq!(cloned.find(c), a);
    assert_eq!(uf.len(), 3);
    assert_eq!(cloned.len(), 3);
    assert!(format!("{uf:?}").contains("UnionFind"));
}

#[test]
fn deep_chain_resolves_iteratively_without_stack_overflow() {
    let mut uf = UnionFind::new();
    let depth = 20_000;
    uf.push();
    for i in 1..depth {
        let id = uf.push();
        uf.set_parent(id, i - 1);
    }

    assert_eq!(uf.len(), depth);
    assert_eq!(uf.find(depth - 1), 0);
    assert_eq!(uf.find(depth / 2), 0);
}
