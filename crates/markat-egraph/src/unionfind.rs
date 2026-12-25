//! Path-compressing union-find over integer e-class identifiers.
//!
//! The parent array is the identity authority for e-class membership. Every
//! canonical class identifier is the representative returned by [`UnionFind::find`].
//! The implementation mirrors the pure-Python reference engine step for step:
//! representative pointers always point towards an existing root, and path
//! compression rewrites every visited node to that root.

/// A dense union-find structure whose elements are the contiguous integer
/// range `0..len`.
#[derive(Clone, Debug, Default)]
pub struct UnionFind {
    parents: Vec<usize>,
}

impl UnionFind {
    /// Create an empty union-find.
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of allocated e-class identifiers.
    pub fn len(&self) -> usize {
        self.parents.len()
    }

    /// Return `true` when no e-class identifier has been allocated.
    pub fn is_empty(&self) -> bool {
        self.parents.is_empty()
    }

    /// Allocate a fresh identifier that is its own representative.
    pub fn push(&mut self) -> usize {
        let id = self.parents.len();
        self.parents.push(id);
        id
    }

    /// Resolve `id` to its representative, compressing the traversed path.
    ///
    /// Iterative traversal is deliberate: the Python reference engine does the
    /// same two-pass walk, and deep e-class chains must not exhaust the stack.
    pub fn find(&mut self, id: usize) -> usize {
        let mut root = id;
        while self.parents[root] != root {
            root = self.parents[root];
        }
        let mut current = id;
        while current != root {
            let next = self.parents[current];
            self.parents[current] = root;
            current = next;
        }
        root
    }

    /// Resolve `id` to its representative without mutating parent links.
    ///
    /// Safe to share across read-only threads after [`UnionFind::compress_all`].
    pub fn find_ro(&self, id: usize) -> usize {
        let mut root = id;
        while self.parents[root] != root {
            root = self.parents[root];
        }
        root
    }

    /// Fully compress every identifier to point directly at its root.
    pub fn compress_all(&mut self) {
        for id in 0..self.parents.len() {
            self.find(id);
        }
    }

    /// Point `child` at `parent`, which must already be a representative.
    pub fn set_parent(&mut self, child: usize, parent: usize) {
        self.parents[child] = parent;
    }
}
