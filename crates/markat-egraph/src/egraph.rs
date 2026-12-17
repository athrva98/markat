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
    /// Value-range interval `(lo, hi)` over all elements of this class
    /// (MKT-1504). `None` means no interval has been measured; `(NaN, NaN)`
    /// or `(-inf, +inf)` represents an unbounded/non-finite top element.
    /// Mirrors `ClassMeta.interval` in `core.py`.
    pub interval: Option<(f64, f64)>,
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

/// NaN/Inf-safe semilattice join of two intervals (MKT-1504).
///
/// `None` is bottom (unknown) and adopts the other side; any `NaN` or
/// inverted endpoint `lo > hi` propagates `(NaN, NaN)` regardless of
/// argument order; finite or infinite valid intervals widen to
/// `(min(lo), max(hi))`. Mirrors `interval_join` in `core.py`.
pub fn interval_join(first: Option<(f64, f64)>, second: Option<(f64, f64)>) -> Option<(f64, f64)> {
    match (first, second) {
        (None, other) | (other, None) => other,
        (Some((a_lo, a_hi)), Some((b_lo, b_hi))) => {
            if a_lo.is_nan()
                || a_hi.is_nan()
                || b_lo.is_nan()
                || b_hi.is_nan()
                || a_lo > a_hi
                || b_lo > b_hi
            {
                Some((f64::NAN, f64::NAN))
            } else {
                Some((a_lo.min(b_lo), a_hi.max(b_hi)))
            }
        }
    }
}

/// Negate an interval `[lo, hi] -> [-hi, -lo]` (NaN-safe).
/// Mirrors `interval_neg` in `core.py`.
pub fn interval_neg(iv: Option<(f64, f64)>) -> Option<(f64, f64)> {
    iv.map(|(lo, hi)| {
        if lo.is_nan() || hi.is_nan() || lo > hi {
            (f64::NAN, f64::NAN)
        } else {
            (-hi, -lo)
        }
    })
}

/// Interval of a class: explicit `interval`, else scalar- or const_bounds-derived.
/// Mirrors `derived_interval` in `core.py`.
pub fn derived_interval(meta: &ClassMeta) -> Option<(f64, f64)> {
    if let Some(iv) = meta.interval {
        return Some(iv);
    }
    if let Some(val) = meta.scalar_val {
        if val.is_nan() {
            return Some((f64::NAN, f64::NAN));
        }
        return Some((val, val));
    }
    if let Some((max_abs, _, _)) = meta.const_bounds {
        if max_abs.is_nan() {
            return Some((f64::NAN, f64::NAN));
        }
        return Some((-max_abs, max_abs));
    }
    None
}

impl ClassMeta {
    /// Whether this class carries a dtype lattice conflict (MKT-1381).
    pub fn dtype_conflict(&self) -> bool {
        matches!(&self.conflict, Some(reason) if reason.starts_with("dtype conflict:"))
    }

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
        match (self.scalar_val, other.scalar_val) {
            (None, Some(v)) => self.scalar_val = Some(v),
            (Some(a), Some(b)) if a.to_bits() != b.to_bits() => {
                // Conflicting scalar constants drop to unknown rather than
                // keeping a stale first-wins literal (MKT-1501 / #331).
                self.scalar_val = None;
            }
            _ => {}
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
        if other.interval.is_some() {
            self.interval = interval_join(self.interval, other.interval);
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
    /// Highest epoch at which any node or metadata in this class changed.
    pub max_epoch: u64,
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
    /// Monotonic epoch counter for semi-naive delta matching.
    epoch: u64,
    /// Last matched epoch per rule name.
    rule_epochs: FastMap<String, u64>,
    /// Whether `add` performs aegraph-style eager intern-time simplification.
    eager_simplify: bool,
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
            epoch: 1,
            rule_epochs: FastMap::default(),
            eager_simplify: false,
        }
    }

    /// Configure eager intern-time simplification (`aegraph`-style).
    pub fn with_eager_simplify(mut self, enabled: bool) -> Self {
        self.eager_simplify = enabled;
        self
    }

    /// Enable or disable eager intern-time simplification.
    pub fn set_eager_simplify(&mut self, enabled: bool) {
        self.eager_simplify = enabled;
    }

    /// Current monotonic epoch.
    pub fn current_epoch(&self) -> u64 {
        self.epoch
    }

    /// Advance the epoch counter and return the previous epoch.
    pub fn advance_epoch(&mut self) -> u64 {
        let prev = self.epoch;
        self.epoch += 1;
        prev
    }

    /// Last epoch at which `rule_name` was matched, or `0` if never matched.
    pub fn rule_last_epoch(&self, rule_name: &str) -> u64 {
        self.rule_epochs.get(rule_name).copied().unwrap_or(0)
    }

    /// Record the epoch at which `rule_name` was matched.
    pub fn set_rule_last_epoch(&mut self, rule_name: &str, epoch: u64) {
        self.rule_epochs.insert(rule_name.to_string(), epoch);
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
        static EMPTY_META: ClassMeta = ClassMeta {
            shape: None,
            dtype: None,
            is_const: false,
            scalar_val: None,
            const_bounds: None,
            conflict: None,
            interval: None,
        };
        let root = self.find(id);
        self.classes[root]
            .as_ref()
            .map_or(&EMPTY_META, |cls| &cls.meta)
    }

    /// Insert an e-node with eager intern-time simplification enabled for this call.
    pub fn add_eager(&mut self, node: ENode, meta: Option<ClassMeta>) -> usize {
        let prev = self.eager_simplify;
        self.eager_simplify = true;
        let cid = self.add(node, meta);
        self.eager_simplify = prev;
        cid
    }

    fn eager_dtype_tag(dtype: &Option<String>) -> &str {
        dtype
            .as_deref()
            .map(|d| d.strip_prefix("torch.").unwrap_or(d))
            .unwrap_or("")
    }

    fn is_signed_int_tag(tag: &str) -> bool {
        matches!(tag, "int8" | "int16" | "int32" | "int64")
    }

    fn is_unsigned_int_tag(tag: &str) -> bool {
        matches!(tag, "uint8" | "uint16" | "uint32" | "uint64")
    }

    fn scalar_int_in_class(&self, root: usize) -> Option<(i64, bool)> {
        let cls = self.classes.get(root).and_then(Option::as_ref)?;
        for node in &cls.nodes.order {
            if node.op == "scalar" && node.args.is_empty() {
                if let Some(Attr::Int(v)) = node.attrs.first() {
                    return Some((*v, true));
                }
            }
        }
        let v = cls.meta.scalar_val?;
        if v.is_finite()
            && v.fract() == 0.0
            && (-9_223_372_036_854_775_808.0_f64..9_223_372_036_854_775_808.0_f64).contains(&v)
        {
            return Some((v as i64, false));
        }
        None
    }

    fn eager_identity_ok(&mut self, out_meta: Option<&ClassMeta>, x: usize) -> bool {
        let Some(out) = out_meta else {
            return false;
        };
        let x_root = self.uf.find(x);
        let Some(x_class) = self.classes.get(x_root).and_then(Option::as_ref) else {
            return false;
        };
        let out_tag = Self::eager_dtype_tag(&out.dtype);
        let x_tag = Self::eager_dtype_tag(&x_class.meta.dtype);
        if out_tag.is_empty() || out_tag != x_tag || matches!(x_tag, "complex64" | "complex128") {
            return false;
        }
        out.shape.is_some() && out.shape == x_class.meta.shape
    }

    fn try_eager_fold(&mut self, canonical: &ENode, meta: Option<&ClassMeta>) -> Option<usize> {
        if meta.is_some_and(ClassMeta::dtype_conflict) {
            return None;
        }
        match (canonical.op.as_str(), canonical.args.as_slice()) {
            ("neg", &[inner]) => {
                let inner_root = self.uf.find(inner);
                let (scalar_val, inner_dtype, inner_shape, inner_conflict, neg_child) = {
                    let cls = self.classes.get(inner_root).and_then(Option::as_ref)?;
                    let neg_child = cls
                        .nodes
                        .iter()
                        .find(|n| n.op == "neg" && n.args.len() == 1)
                        .map(|n| self.uf.find(n.args[0]));
                    (
                        cls.meta.scalar_val,
                        cls.meta.dtype.clone(),
                        cls.meta.shape.clone(),
                        cls.meta.dtype_conflict(),
                        neg_child,
                    )
                };
                if inner_conflict {
                    return None;
                }
                if let Some(x) = neg_child {
                    if meta.is_none() || self.eager_identity_ok(meta, x) {
                        return Some(x);
                    }
                }
                if let (Some(v), Some(sh)) = (scalar_val, inner_shape) {
                    if sh.is_empty() && (-v).is_finite() {
                        let out_dtype = meta.and_then(|m| m.dtype.clone()).or(inner_dtype);
                        let out_tag = Self::eager_dtype_tag(&out_dtype);
                        if Self::is_unsigned_int_tag(out_tag) {
                            return None;
                        }
                        let int_info = self.scalar_int_in_class(inner_root);
                        if Self::is_signed_int_tag(out_tag)
                            || (out_tag.is_empty() && matches!(int_info, Some((_, true))))
                        {
                            let neg_iv = int_info.and_then(|(iv, _)| iv.checked_neg())?;
                            return Some(self.add_raw(
                                ENode::new("scalar", Vec::new(), vec![Attr::Int(neg_iv)]),
                                Some(ClassMeta {
                                    conflict: None,
                                    shape: Some(Vec::new()),
                                    dtype: out_dtype,
                                    is_const: true,
                                    scalar_val: Some(neg_iv as f64),
                                    const_bounds: None,
                                    interval: None,
                                }),
                            ));
                        }
                        return Some(self.add_raw(
                            ENode::new("scalar", Vec::new(), vec![Attr::float(-v)]),
                            Some(ClassMeta {
                                conflict: None,
                                shape: Some(Vec::new()),
                                dtype: out_dtype,
                                is_const: true,
                                scalar_val: Some(-v),
                                const_bounds: None,
                                interval: None,
                            }),
                        ));
                    }
                }
                None
            }
            ("reshape", &[x]) => {
                let target_attr = canonical.attrs.first()?;
                let Attr::Tuple(dims) = target_attr else {
                    return None;
                };
                let target_dims: Option<Vec<Dim>> = dims
                    .iter()
                    .map(|a| match a {
                        Attr::Int(v) => Some(Dim::Int(*v)),
                        Attr::Str(s) => Some(Dim::Other(s.clone())),
                        _ => None,
                    })
                    .collect();
                let target_dims = target_dims?;
                let x_root = self.uf.find(x);
                let x_cls = self.classes.get(x_root).and_then(Option::as_ref)?;
                if x_cls.meta.shape.as_ref() == Some(&target_dims)
                    && (meta.is_none() || self.eager_identity_ok(meta, x_root))
                {
                    return Some(x_root);
                }
                None
            }
            (op @ ("add" | "sub" | "mul" | "div"), &[lhs, rhs]) => {
                let l_root = self.uf.find(lhs);
                let r_root = self.uf.find(rhs);
                let (l_val, l_shape, l_dtype, l_conflict) = {
                    let c = self.classes.get(l_root).and_then(Option::as_ref)?;
                    (
                        c.meta.scalar_val,
                        c.meta.shape.clone(),
                        c.meta.dtype.clone(),
                        c.meta.dtype_conflict(),
                    )
                };
                let (r_val, r_shape, r_dtype, r_conflict) = {
                    let c = self.classes.get(r_root).and_then(Option::as_ref)?;
                    (
                        c.meta.scalar_val,
                        c.meta.shape.clone(),
                        c.meta.dtype.clone(),
                        c.meta.dtype_conflict(),
                    )
                };
                if l_conflict || r_conflict {
                    return None;
                }
                // Scalar literal arithmetic when both operands are scalar literals.
                if let (Some(a), Some(b)) = (l_val, r_val) {
                    if l_shape.as_deref() == Some(&[] as &[Dim])
                        && r_shape.as_deref() == Some(&[] as &[Dim])
                    {
                        let l_tag = Self::eager_dtype_tag(&l_dtype);
                        let r_tag = Self::eager_dtype_tag(&r_dtype);
                        let l_int = self.scalar_int_in_class(l_root);
                        let r_int = self.scalar_int_in_class(r_root);
                        if op != "div"
                            && ((Self::is_signed_int_tag(l_tag) && l_tag == r_tag)
                                || (l_tag.is_empty()
                                    && r_tag.is_empty()
                                    && matches!(
                                        (l_int, r_int),
                                        (Some((_, true)), Some((_, true)))
                                    )))
                        {
                            if let (Some((ia, _)), Some((ib, _))) = (l_int, r_int) {
                                let res = match op {
                                    "add" => ia.checked_add(ib),
                                    "sub" => ia.checked_sub(ib),
                                    "mul" => ia.checked_mul(ib),
                                    _ => None,
                                };
                                if let Some(val) = res {
                                    let out_dtype =
                                        meta.and_then(|m| m.dtype.clone()).or(l_dtype.clone());
                                    return Some(self.add_raw(
                                        ENode::new("scalar", Vec::new(), vec![Attr::Int(val)]),
                                        Some(ClassMeta {
                                            conflict: None,
                                            shape: Some(Vec::new()),
                                            dtype: out_dtype,
                                            is_const: true,
                                            scalar_val: Some(val as f64),
                                            const_bounds: None,
                                            interval: None,
                                        }),
                                    ));
                                }
                            }
                        } else if !l_tag.is_empty() && l_tag == r_tag {
                            let res = match op {
                                "add" => Some(a + b),
                                "sub" => Some(a - b),
                                "mul" => Some(a * b),
                                "div" if b != 0.0 => Some(a / b),
                                _ => None,
                            };
                            if let Some(val) = res.filter(|v| v.is_finite()) {
                                let is_int_div = op == "div"
                                    && (Self::is_signed_int_tag(l_tag)
                                        || Self::is_unsigned_int_tag(l_tag));
                                let out_dtype = if is_int_div {
                                    meta.and_then(|m| m.dtype.clone())
                                } else {
                                    meta.and_then(|m| m.dtype.clone()).or(l_dtype)
                                };
                                return Some(self.add_raw(
                                    ENode::new("scalar", Vec::new(), vec![Attr::float(val)]),
                                    Some(ClassMeta {
                                        conflict: None,
                                        shape: Some(Vec::new()),
                                        dtype: out_dtype,
                                        is_const: true,
                                        scalar_val: Some(val),
                                        const_bounds: None,
                                        interval: None,
                                    }),
                                ));
                            }
                        }
                    }
                }
                match op {
                    "add" => {
                        if matches!(r_val, Some(v) if v == 0.0 && v.is_sign_negative())
                            && self.eager_identity_ok(meta, l_root)
                        {
                            return Some(l_root);
                        }
                        if matches!(l_val, Some(v) if v == 0.0 && v.is_sign_negative())
                            && self.eager_identity_ok(meta, r_root)
                        {
                            return Some(r_root);
                        }
                    }
                    "sub" => {
                        if matches!(r_val, Some(v) if v == 0.0 && !v.is_sign_negative())
                            && self.eager_identity_ok(meta, l_root)
                        {
                            return Some(l_root);
                        }
                    }
                    "mul" => {
                        if matches!(r_val, Some(v) if (v - 1.0).abs() <= 1e-9)
                            && self.eager_identity_ok(meta, l_root)
                        {
                            return Some(l_root);
                        }
                        if matches!(l_val, Some(v) if (v - 1.0).abs() <= 1e-9)
                            && self.eager_identity_ok(meta, r_root)
                        {
                            return Some(r_root);
                        }
                    }
                    "div" => {
                        if matches!(r_val, Some(v) if (v - 1.0).abs() <= 1e-9)
                            && self.eager_identity_ok(meta, l_root)
                        {
                            return Some(l_root);
                        }
                    }
                    _ => {}
                }
                None
            }
            _ => None,
        }
    }

    /// Insert an e-node, hashconsing it against existing canonical nodes.
    ///
    /// Mirrors `EGraph.add` in the reference engine, including bottom-up
    /// constant propagation for pure operators with constant children.
    pub fn add(&mut self, node: ENode, meta: Option<ClassMeta>) -> usize {
        let canonical = node.canonicalize(|arg| self.uf.find(arg));
        if self.eager_simplify {
            if let Some(folded) = self.try_eager_fold(&canonical, meta.as_ref()) {
                return folded;
            }
        }
        self.add_raw(canonical, meta)
    }

    fn add_raw(&mut self, canonical: ENode, meta: Option<ClassMeta>) -> usize {
        // Element-preserving ops inherit the operand's magnitude bounds
        // (MKT-1331). Mirrors `EGraph.add` in the reference engine.
        let mut meta = meta;
        if let Some(meta_ref) = meta.as_mut() {
            if canonical.args.len() == 1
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
                    if meta_ref.const_bounds.is_none() {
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
                    if meta_ref.interval.is_none() && child.meta.interval.is_some() {
                        meta_ref.interval = if canonical.op == "neg" {
                            interval_neg(child.meta.interval)
                        } else {
                            child.meta.interval
                        };
                    }
                }
            }
        }
        if let Some(&existing) = self.hashcons.get(&canonical) {
            let cid = self.uf.find(existing);
            let mut meta_changed = false;
            if let Some(meta) = meta {
                if let Some(class) = self.classes[cid].as_mut() {
                    let before = class.meta.clone();
                    class.meta.merge_from(&meta);
                    meta_changed = class.meta != before;
                }
            }
            if meta_changed {
                let epoch = self.epoch;
                let parents: Vec<usize> = if let Some(class) = self.classes[cid].as_mut() {
                    class.max_epoch = class.max_epoch.max(epoch);
                    class.parents.iter().map(|(_, p)| *p).collect()
                } else {
                    Vec::new()
                };
                for parent_cid in parents {
                    let p_root = self.uf.find(parent_cid);
                    if let Some(p_class) = self.classes[p_root].as_mut() {
                        p_class.max_epoch = p_class.max_epoch.max(epoch);
                    }
                }
            }
            self.op_index
                .entry(canonical.op.clone())
                .or_default()
                .insert(cid);
            return cid;
        }

        let cid = self.uf.push();
        let epoch = self.epoch;
        let mut class = EClass {
            id: cid,
            nodes: NodeSet::singleton(canonical.clone()),
            parents: Vec::new(),
            meta: meta.unwrap_or_default(),
            max_epoch: epoch,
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
        let epoch = self.epoch;
        for node in &ec2.nodes {
            if let Some(set) = self.op_index.get_mut(&node.op) {
                set.insert(r1);
            } else {
                let mut set = FastSet::default();
                set.insert(r1);
                self.op_index.insert(node.op.clone(), set);
            }
        }
        if let Some(ec1) = self.classes[r1].as_mut() {
            ec1.nodes.extend(ec2.nodes);
            ec1.max_epoch = ec1.max_epoch.max(epoch);
            ec1.parents.append(&mut ec2.parents);
            ec1.meta.merge_from(&ec2.meta);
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

                let epoch = self.epoch;
                let mut new_nodes = NodeSet::new();
                for node in &old_nodes {
                    if node.args.is_empty() {
                        new_nodes.insert(node.clone());
                        continue;
                    }
                    let canonical = node.canonicalize(|arg| self.uf.find(arg));
                    if canonical != *node {
                        self.hashcons.remove(node);
                        self.hashcons.insert(canonical.clone(), cid);
                    } else if let Some(slot) = self.hashcons.get_mut(&canonical) {
                        *slot = cid;
                    }
                    new_nodes.insert(canonical);
                }
                if let Some(class) = self.classes[cid].as_mut() {
                    class.nodes = new_nodes;
                    class.max_epoch = class.max_epoch.max(epoch);
                }

                // Repair parent links from the live list, exactly like the
                // reference engine: a merge that keeps this class appends the
                // other class's links, and they are repaired in this pass. If
                // this class loses the merge, it disappears and the survivor
                // (already queued) owns the remaining links.
                let parents_len = self.classes[cid]
                    .as_ref()
                    .map(|c| c.parents.len())
                    .unwrap_or(0);
                let mut unique: Vec<(ENode, usize)> = Vec::with_capacity(parents_len);
                let mut positions: FastMap<ENode, usize> = if parents_len > 1 {
                    FastMap::default()
                } else {
                    FastMap::with_capacity_and_hasher(0, Default::default())
                };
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
                    if let Some(parent_class) = self.classes[root].as_mut() {
                        parent_class.max_epoch = parent_class.max_epoch.max(epoch);
                    }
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

        // Only classes reachable upward from `is_const` classes can newly
        // become constant; scanning the whole class table is O(|V|) per rebuild.
        let mut const_queue: Vec<usize> = Vec::new();
        for index in 0..self.classes.len() {
            if let Some(class) = self.classes[index].as_ref() {
                if class.meta.is_const {
                    const_queue.push(index);
                }
            }
        }
        let mut cursor = 0usize;
        while cursor < const_queue.len() {
            let cid = self.uf.find(const_queue[cursor]);
            cursor += 1;
            let parents: Vec<usize> = match self.classes.get(cid).and_then(Option::as_ref) {
                Some(class) if class.meta.is_const => {
                    class.parents.iter().map(|(_, p)| *p).collect()
                }
                _ => continue,
            };
            for parent_cid in parents {
                let p_root = self.uf.find(parent_cid);
                let became_const = match self.classes.get(p_root).and_then(Option::as_ref) {
                    Some(p_class) if !p_class.meta.is_const => p_class.nodes.iter().any(|node| {
                        node.op != "var"
                            && !node.args.is_empty()
                            && node.args.iter().all(|arg| {
                                let root = self.uf.find(*arg);
                                self.classes[root]
                                    .as_ref()
                                    .map(|child| child.meta.is_const)
                                    .unwrap_or(false)
                            })
                    }),
                    _ => false,
                };
                if became_const {
                    let epoch = self.epoch;
                    let p_parents: Vec<usize> = if let Some(p_class) = self.classes[p_root].as_mut()
                    {
                        p_class.meta.is_const = true;
                        p_class.max_epoch = p_class.max_epoch.max(epoch);
                        p_class.parents.iter().map(|(_, p)| *p).collect()
                    } else {
                        Vec::new()
                    };
                    for gp_cid in p_parents {
                        let gp_root = self.uf.find(gp_cid);
                        if let Some(gp_class) = self.classes[gp_root].as_mut() {
                            gp_class.max_epoch = gp_class.max_epoch.max(epoch);
                        }
                    }
                    const_queue.push(p_root);
                }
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
        let classes = &self.classes;
        self.op_index.retain(|_, ids| {
            ids.retain(|id| classes.get(*id).and_then(Option::as_ref).is_some());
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

    /// Live class ids containing `op` whose `max_epoch > since_epoch`, ascending.
    pub fn delta_classes_for_op(&self, op: &str, since_epoch: u64) -> Vec<usize> {
        let Some(ids) = self.op_index.get(op) else {
            return Vec::new();
        };
        let mut candidates: Vec<usize> = ids
            .iter()
            .copied()
            .filter(|&cid| {
                self.classes
                    .get(cid)
                    .and_then(Option::as_ref)
                    .map(|cls| cls.max_epoch > since_epoch)
                    .unwrap_or(false)
            })
            .collect();
        candidates.sort_unstable();
        candidates
    }

    /// Look up the class owning an e-node, if present in the hashcons.
    pub fn lookup(&self, node: &ENode) -> Option<usize> {
        self.hashcons.get(node).copied()
    }
}
