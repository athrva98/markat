//! E-graph core: hashconsed e-nodes, union-find closure, and upward congruence
//! rebuilding.
//!
//! The data layout follows the pure-Python reference engine in
//! `src/markat/egraph/core.py`:
//!
//! * e-class identifiers are dense and monotonically allocated;
//! * every e-node's children are canonical e-class identifiers at intern time;
//! * merging folds one class into another and queues the survivor for rebuild;
//! * [`EGraph::rebuild`] re-canonicalises every queued class, repairs its parent
//!   links, merges congruent parents, and then re-propagates constantness.
//!
//! Iteration over classes is by ascending identifier, which is exactly the
//! insertion order of the Python `dict` that holds its classes.
//!
//! Within a class, e-nodes are visited in insertion order. The reference engine
//! stores them in an insertion-ordered mapping, so matching, extraction, and
//! rebuild must see the same order: `BTreeSet` ordering is sorted, which
//! reorders matches and changes the merge sequence.

use crate::fastmap::{FastMap, FastSet};
use crate::unionfind::UnionFind;

/// A single shape dimension.
///
/// Concrete dimensions keep their integer value so broadcasting and equality
/// behave like Python's `int`. Anything else (a symbolic `SymInt`, a `sympy`
/// expression, a string axis name) is preserved by its textual form; the Python
/// engine compares such values by `==` and the textual form is the stable
/// identity available across the FFI boundary.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Dim {
    /// A concrete integer extent.
    Int(i64),
    /// A symbolic or otherwise non-integer extent.
    Other(String),
}

/// A positional e-node attribute value.
///
/// Python represents `ENode.attrs` as a tuple of hashable values. Taint-free
/// equality and hashing are required for hashconsing, so floats are stored as
/// canonicalised bit patterns and nested tuples recurse.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Attr {
    /// A string attribute (leaf names, symbolic extents).
    Str(String),
    /// An integer attribute (transpose axes, reshape extents).
    Int(i64),
    /// A float attribute stored as canonical IEEE-754 bits.
    Float(u64),
    /// A nested tuple attribute (permutation and reshape shape tuples).
    Tuple(Vec<Attr>),
    /// Any other value, preserved by its textual form.
    Other(String),
}

impl Attr {
    /// Build a float attribute with canonicalised NaN bit patterns.
    ///
    /// Zeros keep their sign bit: ``+0.0`` and ``-0.0`` are distinct e-node
    /// attributes (MKT-1306), matching the reference engine's sign-aware
    /// attribute identity. Canonicalising them together would hashcons a
    /// ``+0.0`` scalar onto a ``-0.0`` scalar class.
    pub fn float(value: f64) -> Self {
        let value = if value.is_nan() { f64::NAN } else { value };
        Attr::Float(value.to_bits())
    }

    /// Interpret this attribute as an integer when it holds one.
    pub fn as_int(&self) -> Option<i64> {
        match self {
            Attr::Int(value) => Some(*value),
            _ => None,
        }
    }

    /// Interpret this attribute as a float when it holds one.
    pub fn as_float(&self) -> Option<f64> {
        match self {
            Attr::Float(bits) => Some(f64::from_bits(*bits)),
            _ => None,
        }
    }

    /// Interpret this attribute as an integer tuple.
    pub fn as_int_tuple(&self) -> Option<Vec<i64>> {
        match self {
            Attr::Tuple(items) => items.iter().map(Attr::as_int).collect(),
            _ => None,
        }
    }
}

/// Convert a shape dimension into the attribute representation used by rule
/// expressions such as `reshape` targets.
pub fn dim_to_attr(dim: &Dim) -> Attr {
    match dim {
        Dim::Int(value) => Attr::Int(*value),
        Dim::Other(text) => Attr::Str(text.clone()),
    }
}

/// A canonical expression node whose children are canonical e-class ids.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ENode {
    /// Operator name (`add`, `matmul`, `leaf`, ...).
    pub op: String,
    /// Child e-class identifiers.
    pub args: Vec<usize>,
    /// Positional attributes.
    pub attrs: Vec<Attr>,
}

impl ENode {
    /// Construct an e-node.
    pub fn new(op: impl Into<String>, args: Vec<usize>, attrs: Vec<Attr>) -> Self {
        Self {
            op: op.into(),
            args,
            attrs,
        }
    }

    /// Return a copy whose children are canonicalised through `find`.
    ///
    /// A node without children is already canonical, matching the Python
    /// short-circuit that avoids rebuilding leaf nodes on every lookup.
    pub fn canonicalize<F>(&self, mut find: F) -> ENode
    where
        F: FnMut(usize) -> usize,
    {
        if self.args.is_empty() {
            return self.clone();
        }
        let args: Vec<usize> = self.args.iter().map(|arg| find(*arg)).collect();
        if args == self.args {
            return self.clone();
        }
        ENode {
            op: self.op.clone(),
            args,
            attrs: self.attrs.clone(),
        }
    }
}

/// Domain metadata attached to an equivalence class.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ClassMeta {
    /// Inferred shape, or `None` when unknown.
    pub shape: Option<Vec<Dim>>,
    /// Torch dtype preserved as its textual form; rules never inspect it.
    pub dtype: Option<String>,
    /// Whether every representation in the class is compile-time constant.
    pub is_const: bool,
    /// Scalar literal value, when the class denotes one.
    pub scalar_val: Option<f64>,
    /// Per-element magnitude bounds of a tensor constant (MKT-1331):
    /// `(max_abs, min_nonzero_abs, has_zero)`, with `min_nonzero_abs == inf`
    /// when no element is nonzero and `max_abs == inf` when any element is
    /// nonfinite. Mirrors `ClassMeta.const_bounds` in `core.py`.
    pub const_bounds: Option<(f64, f64, bool)>,
    /// Lattice conflict poison (MKT-1381): `None` while the class's
    /// concrete dtype/shape claims are mutually consistent, else a
    /// reason naming the first conflicting pair (for example
    /// `"dtype conflict: torch.float32 vs torch.int64"` or
    /// `"shape conflict: (2, 3) vs (4, 3)"`). Dtype poison dominates
    /// shape poison in the stored reason (MKT-1397): whenever the
    /// class's history contains a dtype conflict the stored reason is
    /// a dtype reason. Poison is monotone: once set it is never
    /// cleared within a saturation. Extraction declines only dtype
    /// conflicts; shape conflicts are recorded for audit (see
    /// `ClassMeta.conflict` in `core.py` for the measured rationale).
    /// Mirrors `ClassMeta.conflict` in `core.py`.
    pub conflict: Option<String>,
}

/// Format a shape the way Python's `str(tuple)` renders it, so conflict
/// reasons are byte-identical across engines: concrete extents print as
/// integers, symbolic extents as quoted text, a 1-tuple gains a trailing
/// comma, and the empty shape prints as `()`.
fn format_shape(shape: &[Dim]) -> String {
    let mut out = String::from("(");
    for (index, dim) in shape.iter().enumerate() {
        if index > 0 {
            out.push_str(", ");
        }
        match dim {
            Dim::Int(value) => out.push_str(&value.to_string()),
            Dim::Other(text) => {
                out.push('\'');
                out.push_str(text);
                out.push('\'');
            }
        }
    }
    if shape.len() == 1 {
        out.push(',');
    }
    out.push(')');
    out
}

/// Dtype join key: the `torch.`-stripped tag, mirroring
/// `_dtype_join_key` in `core.py` so bare and prefixed spellings of the
/// same concrete dtype join clean in both engines.
fn dtype_join_key(tag: &str) -> &str {
    tag.strip_prefix("torch.").unwrap_or(tag)
}

impl ClassMeta {
    /// Merge another class's metadata into this one.
    ///
    /// Semilattice join (MKT-1381) over the flat dtype/shape domains
    /// `{unknown} ∪ {concrete} ∪ {conflict}`, mirroring
    /// `ClassMeta.merge_from` in the reference engine operation for
    /// operation, including the check order and the reason strings:
    /// unknown adopts concrete, agreeing concrete values are unchanged,
    /// two different concrete values set `conflict` (first reason wins
    /// within a kind) while the stored value stays first-wins, and
    /// poison already carried by either side propagates and is never
    /// cleared. Dtype poison dominates shape poison in the stored
    /// reason (MKT-1397): the dtype candidate -- own dtype reason, then
    /// an inherited dtype reason, then a newly discovered concrete
    /// dtype disagreement -- is resolved first and overrides any
    /// non-dtype reason, while never replacing an earlier dtype reason;
    /// with no dtype candidate the inherited-then-shape order is the
    /// exact pre-MKT-1397 behaviour. Constantness is monotone (any
    /// constant representation makes the whole class constant).
    pub fn merge_from(&mut self, other: &ClassMeta) {
        let dtype_reason = if matches!(&self.conflict, Some(reason) if reason.starts_with("dtype conflict:"))
        {
            self.conflict.clone()
        } else if matches!(&other.conflict, Some(reason) if reason.starts_with("dtype conflict:")) {
            other.conflict.clone()
        } else if let (Some(dtype), Some(other_dtype)) = (&self.dtype, &other.dtype) {
            if dtype_join_key(dtype) != dtype_join_key(other_dtype) {
                Some(format!("dtype conflict: {dtype} vs {other_dtype}"))
            } else {
                None
            }
        } else {
            None
        };
        if dtype_reason.is_some() {
            self.conflict = dtype_reason;
        } else if self.conflict.is_none() && other.conflict.is_some() {
            self.conflict = other.conflict.clone();
        }
        if self.shape.is_none() && other.shape.is_some() {
            self.shape = other.shape.clone();
        } else if self.conflict.is_none() {
            if let (Some(shape), Some(other_shape)) = (&self.shape, &other.shape) {
                if shape != other_shape {
                    self.conflict = Some(format!(
                        "shape conflict: {} vs {}",
                        format_shape(shape),
                        format_shape(other_shape)
                    ));
                }
            }
        }
        if self.dtype.is_none() && other.dtype.is_some() {
            self.dtype = other.dtype.clone();
        }
        if other.is_const {
            self.is_const = true;
        }
        if self.scalar_val.is_none() && other.scalar_val.is_some() {
            self.scalar_val = other.scalar_val;
        }
        // Bounds describe the union of both classes' constant elements:
        // two known summaries combine conservatively, a lone one is kept.
        // Mirrors `ClassMeta.merge_from` in `core.py`.
        if let Some(other_bounds) = other.const_bounds {
            match self.const_bounds {
                None => self.const_bounds = Some(other_bounds),
                Some((max_abs, min_nonzero, has_zero)) => {
                    self.const_bounds = Some((
                        max_abs.max(other_bounds.0),
                        min_nonzero.min(other_bounds.1),
                        has_zero || other_bounds.2,
                    ));
                }
            }
        }
    }
}

/// An insertion-ordered set of e-nodes.
///
/// Membership is O(1) through a hash side-index; iteration follows insertion
/// order, matching the Python reference's ordered e-node mapping. Merging
/// appends the other class's nodes in their order and drops duplicates.
#[derive(Clone, Debug, Default)]
pub struct NodeSet {
    order: Vec<ENode>,
    index: FastSet<ENode>,
}

impl NodeSet {
    /// Create an empty set.
    pub fn new() -> Self {
        Self::default()
    }

    /// Create a set holding one node.
    pub fn singleton(node: ENode) -> Self {
        let mut set = Self::new();
        set.insert(node);
        set
    }

    /// Insert a node, keeping its position when it is already present.
    pub fn insert(&mut self, node: ENode) -> bool {
        if self.index.insert(node.clone()) {
            self.order.push(node);
            true
        } else {
            false
        }
    }

    /// Append every node of `other` that is not already present.
    pub fn extend(&mut self, other: NodeSet) {
        for node in other.order {
            self.insert(node);
        }
    }

    /// Iterate nodes in insertion order.
    pub fn iter(&self) -> std::slice::Iter<'_, ENode> {
        self.order.iter()
    }

    /// Number of distinct nodes.
    pub fn len(&self) -> usize {
        self.order.len()
    }

    /// Return `true` when the set holds no nodes.
    pub fn is_empty(&self) -> bool {
        self.order.is_empty()
    }
}

impl<'a> IntoIterator for &'a NodeSet {
    type Item = &'a ENode;
    type IntoIter = std::slice::Iter<'a, ENode>;

    fn into_iter(self) -> Self::IntoIter {
        self.order.iter()
    }
}

/// An equivalence class: a set of e-nodes plus their parent links.
#[derive(Clone, Debug)]
pub struct EClass {
    /// The class identifier; always the current representative while present.
    pub id: usize,
    /// Distinct e-nodes in this class, in insertion order.
    pub nodes: NodeSet,
    /// `(parent e-node, parent class id)` pairs for congruence rebuilding.
    pub parents: Vec<(ENode, usize)>,
    /// Domain metadata.
    pub meta: ClassMeta,
}

/// Compact equality-saturation graph with congruence closure.
pub struct EGraph {
    pub(crate) uf: UnionFind,
    pub(crate) classes: Vec<Option<EClass>>,
    pub(crate) hashcons: FastMap<ENode, usize>,
    pub(crate) worklist: Vec<usize>,
    /// Operator-to-class index used to avoid scanning unrelated classes when a
    /// pattern's root operator is known.
    ///
    /// A merge can briefly leave the absorbed identifier in the index before
    /// the next [`EGraph::rebuild`] prunes it. Pruning keeps the index bounded
    /// by live classes; matching still checks candidates against the live
    /// representative so a caller that merges without rebuilding is safe.
    op_index: FastMap<String, FastSet<usize>>,
    /// CERES scheduler backoff state (MKT-1385): scheduled-iteration count
    /// plus per-(rule, class) bans and per-rule quota exponents. Consulted
    /// only by pressured saturation iterations (see `scheduler.rs`); lives
    /// on the graph so `saturate_step` and the one-shot loop share it.
    pub(crate) scheduler: crate::scheduler::SchedulerState,
}

impl Default for EGraph {
    fn default() -> Self {
        Self::new()
    }
}

impl EGraph {
    /// Create an empty e-graph.
    pub fn new() -> Self {
        Self {
            uf: UnionFind::new(),
            classes: Vec::new(),
            hashcons: FastMap::default(),
            worklist: Vec::new(),
            op_index: FastMap::default(),
            scheduler: crate::scheduler::SchedulerState::new(),
        }
    }

    /// Number of hashconsed e-nodes.
    pub fn num_nodes(&self) -> usize {
        self.hashcons.len()
    }

    /// Number of allocated e-class identifiers, including merged-away ones.
    pub fn num_ids(&self) -> usize {
        self.uf.len()
    }

    /// Number of live equivalence classes.
    pub fn num_classes(&self) -> usize {
        self.classes.iter().filter(|entry| entry.is_some()).count()
    }

    /// Resolve an e-class identifier to its representative.
    pub fn find(&mut self, id: usize) -> usize {
        self.uf.find(id)
    }

    /// Borrow a live class, or `None` when the identifier was merged away.
    pub fn class(&self, id: usize) -> Option<&EClass> {
        self.classes.get(id).and_then(Option::as_ref)
    }

    /// Mutably borrow a live class.
    pub fn class_mut(&mut self, id: usize) -> Option<&mut EClass> {
        self.classes.get_mut(id).and_then(Option::as_mut)
    }

    /// Metadata of the representative class for `id`.
    pub fn meta(&mut self, id: usize) -> &ClassMeta {
        let root = self.find(id);
        &self.classes[root]
            .as_ref()
            .expect("representative class must exist")
            .meta
    }

    /// Insert an e-node, hashconsing it against existing canonical nodes.
    ///
    /// Mirrors `EGraph.add` in the reference engine, including bottom-up
    /// constant propagation for pure operators with constant children.
    pub fn add(&mut self, node: ENode, meta: Option<ClassMeta>) -> usize {
        let canonical = node.canonicalize(|arg| self.uf.find(arg));
        // Element-preserving ops inherit the operand's magnitude bounds
        // (MKT-1331). Mirrors `EGraph.add` in the reference engine.
        let mut meta = meta;
        if let Some(meta_ref) = meta.as_mut() {
            if meta_ref.const_bounds.is_none()
                && canonical.args.len() == 1
                && matches!(
                    canonical.op.as_str(),
                    "reshape"
                        | "permute"
                        | "transpose"
                        | "flatten"
                        | "unflatten"
                        | "unsqueeze"
                        | "squeeze"
                        | "layout"
                        | "contiguous"
                        | "neg"
                )
            {
                let child_root = self.uf.find(canonical.args[0]);
                if let Some(child) = self.classes[child_root].as_ref() {
                    meta_ref.const_bounds = match child.meta.scalar_val {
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
                        None => child.meta.const_bounds,
                    };
                }
            }
        }
        if let Some(&existing) = self.hashcons.get(&canonical) {
            let cid = self.uf.find(existing);
            if let Some(meta) = meta {
                if let Some(class) = self.classes[cid].as_mut() {
                    class.meta.merge_from(&meta);
                }
            }
            self.op_index
                .entry(canonical.op.clone())
                .or_default()
                .insert(cid);
            return cid;
        }

        let cid = self.uf.push();
        let mut class = EClass {
            id: cid,
            nodes: NodeSet::singleton(canonical.clone()),
            parents: Vec::new(),
            meta: meta.unwrap_or_default(),
        };
        if !canonical.args.is_empty() && canonical.op != "var" {
            let all_const = canonical.args.iter().all(|arg| {
                let root = self.uf.find(*arg);
                self.classes[root]
                    .as_ref()
                    .map(|child| child.meta.is_const)
                    .unwrap_or(false)
            });
            if all_const {
                class.meta.is_const = true;
            }
        }

        for child in &canonical.args {
            let root = self.uf.find(*child);
            if let Some(parent) = self.classes[root].as_mut() {
                parent.parents.push((canonical.clone(), cid));
            }
        }

        if self.classes.len() == cid {
            self.classes.push(Some(class));
        } else {
            self.classes[cid] = Some(class);
        }
        self.op_index
            .entry(canonical.op.clone())
            .or_default()
            .insert(cid);
        self.hashcons.insert(canonical, cid);
        cid
    }

    /// Merge two e-classes and return the surviving representative.
    ///
    /// The representative with more parent links wins, matching the reference
    /// engine's "richer metadata" heuristic. The merge queues the survivor for
    /// the next [`EGraph::rebuild`].
    pub fn merge(&mut self, id1: usize, id2: usize) -> usize {
        let mut r1 = self.uf.find(id1);
        let mut r2 = self.uf.find(id2);
        if r1 == r2 {
            return r1;
        }
        let parents1 = self.classes[r1]
            .as_ref()
            .map(|class| class.parents.len())
            .unwrap_or(0);
        let parents2 = self.classes[r2]
            .as_ref()
            .map(|class| class.parents.len())
            .unwrap_or(0);
        if parents1 < parents2 {
            std::mem::swap(&mut r1, &mut r2);
        }

        self.uf.set_parent(r2, r1);
        let mut ec2 = match self.classes[r2].take() {
            Some(class) => class,
            None => return r1,
        };
        let ec1 = self.classes[r1]
            .as_mut()
            .expect("representative class must exist");
        ec1.nodes.extend(ec2.nodes);
        ec1.parents.append(&mut ec2.parents);
        ec1.meta.merge_from(&ec2.meta);
        for node in &ec1.nodes {
            self.op_index.entry(node.op.clone()).or_default().insert(r1);
        }
        self.worklist.push(r1);
        r1
    }

    /// Restore hashcons invariants and upward congruence closure to a fixpoint.
    ///
    /// The two phases mirror the Python engine exactly: first repair every class
    /// reachable from the merge worklist, then re-propagate constantness until no
    /// class changes.
    pub fn rebuild(&mut self) {
        while !self.worklist.is_empty() {
            let mut seen: FastSet<usize> = FastSet::default();
            let mut todo: Vec<usize> = Vec::new();
            for queued in &self.worklist {
                let root = self.uf.find(*queued);
                if seen.insert(root) {
                    todo.push(root);
                }
            }
            self.worklist.clear();

            for cid in todo {
                if self.classes.get(cid).and_then(Option::as_ref).is_none() {
                    continue;
                }

                let old_nodes = match self.classes[cid].as_mut() {
                    Some(class) => std::mem::take(&mut class.nodes),
                    None => NodeSet::new(),
                };

                let mut new_nodes = NodeSet::new();
                for node in &old_nodes {
                    self.hashcons.remove(node);
                    let canonical = node.canonicalize(|arg| self.uf.find(arg));
                    new_nodes.insert(canonical);
                }
                for node in &new_nodes {
                    self.hashcons.insert(node.clone(), cid);
                }
                if let Some(class) = self.classes[cid].as_mut() {
                    class.nodes = new_nodes;
                }

                // Repair parent links from the live list, exactly like the
                // reference engine: a merge that keeps this class appends the
                // other class's links, and they are repaired in this pass. If
                // this class loses the merge, it disappears and the survivor
                // (already queued) owns the remaining links.
                let mut unique: Vec<(ENode, usize)> = Vec::new();
                let mut positions: FastMap<ENode, usize> = FastMap::default();
                let mut index = 0usize;
                // Two exit conditions (class merged away, parents exhausted)
                // plus interior mutation of `self` in the body, so the
                // clippy::while_let_loop rewrite cannot hold the borrow.
                #[allow(clippy::while_let_loop)]
                loop {
                    let Some(class) = self.classes[cid].as_ref() else {
                        break;
                    };
                    let Some((parent_node, parent_cid)) = class.parents.get(index).cloned() else {
                        break;
                    };
                    index += 1;
                    self.hashcons.remove(&parent_node);
                    let canonical = parent_node.canonicalize(|arg| self.uf.find(arg));
                    let canonical_parent = self.uf.find(parent_cid);
                    if let Some(&existing) = self.hashcons.get(&canonical) {
                        self.merge(canonical_parent, existing);
                    }
                    let root = self.uf.find(canonical_parent);
                    self.hashcons.insert(canonical.clone(), root);
                    if let Some(&position) = positions.get(&canonical) {
                        unique[position].1 = root;
                    } else {
                        positions.insert(canonical.clone(), unique.len());
                        unique.push((canonical, root));
                    }
                }
                if let Some(class) = self.classes[cid].as_mut() {
                    class.parents = unique;
                }
            }
        }

        // `add` and `merge` register every operator of every surviving class,
        // and rebuild preserves each class's operator set (canonicalisation
        // changes child ids, not ops), so no re-indexing is needed. Absorbed
        // identifiers do linger from the merges just processed; dropping them
        // here keeps the index bounded by live classes instead of growing with
        // every merge.
        self.prune_op_index();

        loop {
            let mut changed = false;
            for index in 0..self.classes.len() {
                let Some(class) = self.classes[index].as_ref() else {
                    continue;
                };
                if class.meta.is_const {
                    continue;
                }
                let mut became_const = false;
                for node in &class.nodes {
                    if node.op == "var" || node.args.is_empty() {
                        continue;
                    }
                    let all_const = node.args.iter().all(|arg| {
                        let root = self.uf.find(*arg);
                        self.classes[root]
                            .as_ref()
                            .map(|child| child.meta.is_const)
                            .unwrap_or(false)
                    });
                    if all_const {
                        became_const = true;
                        break;
                    }
                }
                if became_const {
                    if let Some(class) = self.classes[index].as_mut() {
                        class.meta.is_const = true;
                    }
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
    }

    /// Drop absorbed identifiers from the operator index.
    ///
    /// The survivor is indexed for every operator it holds (see
    /// [`EGraph::merge`]), so removing a candidate whose identifier is no longer
    /// its own representative cannot lose a match: the live representative is
    /// already in the same operator set.
    fn prune_op_index(&mut self) {
        let uf = &mut self.uf;
        let classes = &self.classes;
        self.op_index.retain(|_, ids| {
            ids.retain(|id| {
                classes.get(*id).and_then(Option::as_ref).is_some() && uf.find(*id) == *id
            });
            !ids.is_empty()
        });
    }

    /// Root class identifiers in ascending allocation order.
    pub fn root_ids(&mut self) -> Vec<usize> {
        let mut roots = Vec::new();
        for index in 0..self.classes.len() {
            if self.classes[index].is_some() && self.uf.find(index) == index {
                roots.push(index);
            }
        }
        roots
    }

    /// Class ids that contain at least one e-node with `op`, ascending.
    ///
    /// The index may retain merged-away identifiers; callers must check that a
    /// candidate is still a live representative.
    pub fn classes_with_op(&self, op: &str) -> Vec<usize> {
        let mut candidates: Vec<usize> = self
            .op_index
            .get(op)
            .map(|ids| ids.iter().copied().collect())
            .unwrap_or_default();
        candidates.sort_unstable();
        candidates
    }

    /// Look up the class owning an e-node, if present in the hashcons.
    pub fn lookup(&self, node: &ENode) -> Option<usize> {
        self.hashcons.get(node).copied()
    }
}
