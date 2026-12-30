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
    /// A boolean attribute (distinct from integer 0/1).
    Bool(bool),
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
    /// Stride/contiguity semilattice (MKT-1503 / #331): `None` (unknown),
    /// `"contiguous"`, `"non_contiguous"`, or `"mixed"` (Top).
    pub contiguity: Option<String>,
    /// Live parent-use count (fanout) updated across `add`, `merge`, and
    /// `rebuild` (MKT-1503 / #331).
    pub fanout: usize,
    /// Approximation error bound for symbolic weight expressions (MKT-1801).
    pub error_bound: Option<f64>,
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
        if other.interval.is_some() {
            self.interval = interval_join(self.interval, other.interval);
        }
        match (&self.contiguity, &other.contiguity) {
            (None, Some(c)) => self.contiguity = Some(c.clone()),
            (Some(a), Some(b)) if a != b && a != "mixed" => {
                self.contiguity = Some("mixed".to_string());
            }
            _ => {}
        }
        self.fanout = self.fanout.max(other.fanout);
        if let Some(other_err) = other.error_bound {
            self.error_bound = Some(match self.error_bound {
                Some(cur) if cur.is_nan() || other_err.is_nan() => f64::NAN,
                Some(cur) => cur.max(other_err),
                None => other_err,
            });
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
    /// Precision-lock protection patterns (case-insensitive substring match, MKT-230).
    protected_patterns: Vec<String>,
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
            protected_patterns: Vec::new(),
        }
    }

    /// Configure protected-module name patterns (MKT-230).
    pub fn set_protected_patterns(&mut self, patterns: Vec<String>) {
        self.protected_patterns = patterns;
    }

    /// Active protected-module name patterns.
    pub fn protected_patterns(&self) -> &[String] {
        &self.protected_patterns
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

    /// Resolve an e-class identifier to its representative without mutation.
    pub fn find_ro(&self, id: usize) -> usize {
        self.uf.find_ro(id)
    }

    /// Fully compress union-find parent pointers before a read-only parallel phase.
    pub fn compress_uf(&mut self) {
        self.uf.compress_all();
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
            contiguity: None,
            fanout: 0,
            error_bound: None,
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

    fn is_integral_dtype_tag(tag: &str) -> bool {
        matches!(
            tag,
            "int8" | "uint8" | "int16" | "uint16" | "int32" | "uint32" | "int64" | "uint64"
        )
    }

    fn eager_int_in_range(val: i128, tag: &str) -> Option<i64> {
        let in_range = match tag {
            "int8" => (i128::from(i8::MIN)..=i128::from(i8::MAX)).contains(&val),
            "uint8" => (0..=i128::from(u8::MAX)).contains(&val),
            "int16" => (i128::from(i16::MIN)..=i128::from(i16::MAX)).contains(&val),
            "uint16" => (0..=i128::from(u16::MAX)).contains(&val),
            "int32" => (i128::from(i32::MIN)..=i128::from(i32::MAX)).contains(&val),
            "uint32" => (0..=i128::from(u32::MAX)).contains(&val),
            "int64" => (i128::from(i64::MIN)..=i128::from(i64::MAX)).contains(&val),
            // Attr::Int stores signed i64; refuse uint64 results above i64::MAX.
            "uint64" => (0..=i128::from(i64::MAX)).contains(&val),
            _ => false,
        };
        if in_range {
            i64::try_from(val).ok()
        } else {
            None
        }
    }

    fn eager_int_attr(cls: &EClass) -> Option<i128> {
        cls.nodes.iter().find_map(|n| {
            if n.op == "scalar" {
                match n.attrs.as_slice() {
                    [Attr::Int(v)] => Some(i128::from(*v)),
                    _ => None,
                }
            } else {
                None
            }
        })
    }

    fn eager_scalar_result_ok(val: f64, tag: &str) -> bool {
        if !val.is_finite() {
            return false;
        }
        crate::rules::float_extremes(tag).is_some_and(|(max_finite, _, _)| val.abs() <= max_finite)
    }

    fn try_eager_fold(&mut self, canonical: &ENode, meta: Option<&ClassMeta>) -> Option<usize> {
        match (canonical.op.as_str(), canonical.args.as_slice()) {
            ("neg", &[inner]) => {
                let inner_root = self.uf.find(inner);
                let (scalar_val, int_val, inner_dtype, inner_shape, neg_child) = {
                    let cls = self.classes.get(inner_root).and_then(Option::as_ref)?;
                    let neg_child = cls
                        .nodes
                        .iter()
                        .find(|n| n.op == "neg" && n.args.len() == 1)
                        .map(|n| self.uf.find(n.args[0]));
                    (
                        cls.meta.scalar_val,
                        Self::eager_int_attr(cls),
                        cls.meta.dtype.clone(),
                        cls.meta.shape.clone(),
                        neg_child,
                    )
                };
                if let Some(x) = neg_child {
                    if meta.is_none() || self.eager_identity_ok(meta, x) {
                        return Some(x);
                    }
                }
                if let Some(sh) = inner_shape {
                    if sh.is_empty() {
                        let out_dtype = meta.and_then(|m| m.dtype.clone()).or(inner_dtype);
                        let tag = Self::eager_dtype_tag(&out_dtype);
                        if Self::is_integral_dtype_tag(tag) {
                            let iv = int_val?;
                            let negated = iv.checked_neg()?;
                            let val_i64 = Self::eager_int_in_range(negated, tag)?;
                            let exact_f64 =
                                (negated.unsigned_abs() <= (1u128 << 53)).then_some(val_i64 as f64);
                            return Some(self.add_raw(
                                ENode::new("scalar", Vec::new(), vec![Attr::Int(val_i64)]),
                                Some(ClassMeta {
                                    conflict: None,
                                    shape: Some(Vec::new()),
                                    dtype: out_dtype,
                                    is_const: true,
                                    scalar_val: exact_f64,
                                    const_bounds: None,
                                    interval: None,
                                    contiguity: None,
                                    fanout: 0,
                                    error_bound: None,
                                }),
                            ));
                        }
                        if let Some(v) = scalar_val {
                            let ok = if tag.is_empty() {
                                (-v).is_finite()
                            } else {
                                Self::eager_scalar_result_ok(-v, tag)
                            };
                            if ok {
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
                                        contiguity: None,
                                        fanout: 0,
                                        error_bound: None,
                                    }),
                                ));
                            }
                        }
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
                let (l_val, l_int, l_shape, l_dtype) = {
                    let c = self.classes.get(l_root).and_then(Option::as_ref)?;
                    (
                        c.meta.scalar_val,
                        Self::eager_int_attr(c),
                        c.meta.shape.clone(),
                        c.meta.dtype.clone(),
                    )
                };
                let (r_val, r_int, r_shape, r_dtype) = {
                    let c = self.classes.get(r_root).and_then(Option::as_ref)?;
                    (
                        c.meta.scalar_val,
                        Self::eager_int_attr(c),
                        c.meta.shape.clone(),
                        c.meta.dtype.clone(),
                    )
                };
                // Scalar literal arithmetic when both operands are scalar literals.
                if l_shape.as_deref() == Some(&[] as &[Dim])
                    && r_shape.as_deref() == Some(&[] as &[Dim])
                {
                    let l_tag = Self::eager_dtype_tag(&l_dtype);
                    let r_tag = Self::eager_dtype_tag(&r_dtype);
                    if !l_tag.is_empty() && l_tag == r_tag {
                        let out_dtype = meta.and_then(|m| m.dtype.as_ref()).or(l_dtype.as_ref());
                        let out_tag = out_dtype
                            .map(|d| d.strip_prefix("torch.").unwrap_or(d))
                            .unwrap_or("");
                        if out_tag == l_tag {
                            if Self::is_integral_dtype_tag(l_tag) {
                                if op != "div" {
                                    if let (Some(a), Some(b)) = (l_int, r_int) {
                                        let int_res = if l_tag == "uint64" {
                                            let ua = u128::try_from(a).ok();
                                            let ub = u128::try_from(b).ok();
                                            match (ua, ub, op) {
                                                (Some(x), Some(y), "add") => x
                                                    .checked_add(y)
                                                    .and_then(|r| i128::try_from(r).ok()),
                                                (Some(x), Some(y), "sub") => x
                                                    .checked_sub(y)
                                                    .and_then(|r| i128::try_from(r).ok()),
                                                (Some(x), Some(y), "mul") => x
                                                    .checked_mul(y)
                                                    .and_then(|r| i128::try_from(r).ok()),
                                                _ => None,
                                            }
                                        } else {
                                            match op {
                                                "add" => a.checked_add(b),
                                                "sub" => a.checked_sub(b),
                                                "mul" => a.checked_mul(b),
                                                _ => None,
                                            }
                                        };
                                        if let Some(res_i128) = int_res {
                                            if let Some(val_i64) =
                                                Self::eager_int_in_range(res_i128, l_tag)
                                            {
                                                let exact_f64 = (res_i128.unsigned_abs()
                                                    <= (1u128 << 53))
                                                    .then_some(val_i64 as f64);
                                                return Some(self.add_raw(
                                                    ENode::new(
                                                        "scalar",
                                                        Vec::new(),
                                                        vec![Attr::Int(val_i64)],
                                                    ),
                                                    Some(ClassMeta {
                                                        conflict: None,
                                                        shape: Some(Vec::new()),
                                                        dtype: out_dtype.cloned(),
                                                        is_const: true,
                                                        scalar_val: exact_f64,
                                                        const_bounds: None,
                                                        interval: None,
                                                        contiguity: None,
                                                        fanout: 0,
                                                        error_bound: None,
                                                    }),
                                                ));
                                            }
                                        }
                                    }
                                }
                            } else if let (Some(a), Some(b)) = (l_val, r_val) {
                                let res = match op {
                                    "add" => Some(a + b),
                                    "sub" => Some(a - b),
                                    "mul" => Some(a * b),
                                    "div" if b != 0.0 => Some(a / b),
                                    _ => None,
                                };
                                if let Some(val) =
                                    res.filter(|&v| Self::eager_scalar_result_ok(v, l_tag))
                                {
                                    let out_dtype = out_dtype.cloned();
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
                                            contiguity: None,
                                            fanout: 0,
                                            error_bound: None,
                                        }),
                                    ));
                                }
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
        if crate::lazy_weights::is_symbolic_weight_op(&canonical.op) {
            let child_metas: Vec<Option<&ClassMeta>> = canonical
                .args
                .iter()
                .map(|arg| {
                    let root = self.uf.find(*arg);
                    self.classes
                        .get(root)
                        .and_then(|c| c.as_ref())
                        .map(|c| &c.meta)
                })
                .collect();
            meta = Some(crate::lazy_weights::propagate_weight_meta(
                &canonical,
                &child_metas,
                meta.as_ref(),
            ));
        }
        // Propagate approximation error_bound from children to parent ops (MKT-1805).
        let child_max_err = canonical
            .args
            .iter()
            .filter_map(|arg| {
                let root = self.uf.find(*arg);
                self.classes
                    .get(root)
                    .and_then(|c| c.as_ref())
                    .and_then(|c| c.meta.error_bound)
            })
            .fold(None::<f64>, |acc, err| {
                Some(match acc {
                    Some(cur) if cur.is_nan() || err.is_nan() => f64::NAN,
                    Some(cur) => cur.max(err),
                    None => err,
                })
            });
        if let Some(err) = child_max_err {
            match meta.as_mut() {
                Some(m) if m.error_bound.is_none() => m.error_bound = Some(err),
                Some(_) => {}
                None => {
                    meta = Some(ClassMeta {
                        error_bound: Some(err),
                        ..ClassMeta::default()
                    });
                }
            }
        }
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
        // Make hook for contiguity semilattice (MKT-1503 / #331):
        // explicit contiguous materializers produce contiguous storage.
        if class.meta.contiguity.is_none()
            && (canonical.op == "contiguous"
                || (canonical.op == "clone" && canonical.attrs.first() == Some(&Attr::Int(1))))
        {
            class.meta.contiguity = Some("contiguous".to_string());
        }

        for child in &canonical.args {
            let root = self.uf.find(*child);
            if let Some(parent) = self.classes[root].as_mut() {
                parent.parents.push((canonical.clone(), cid));
                parent.meta.fanout = parent.parents.len();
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
                    class.meta.fanout = class.parents.len();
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

    /// Read-only live representative class identifiers, ascending.
    pub fn root_ids_ro(&self) -> Vec<usize> {
        let mut roots = Vec::new();
        for index in 0..self.classes.len() {
            if self.classes[index].is_some() && self.uf.find_ro(index) == index {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eager_simplify_flags_and_num_ids_and_protected_patterns() {
        fn assert_sync<T: Sync>() {}
        assert_sync::<EGraph>();

        let mut eg = EGraph::new().with_eager_simplify(true);
        assert!(eg.eager_simplify);
        eg.set_eager_simplify(false);
        assert!(!eg.eager_simplify);
        eg.set_protected_patterns(vec!["head".to_string()]);
        assert_eq!(eg.protected_patterns(), &["head".to_string()]);
        let a = eg.add(ENode::new("leaf", vec![], vec![]), None);
        let b = eg.add(ENode::new("leaf", vec![], vec![]), None);
        assert_eq!(a, b);
        assert!(eg.num_ids() >= 1);

        let c = eg.add(
            ENode::new("leaf", vec![], vec![Attr::Str("c".into())]),
            None,
        );
        let d = eg.add(
            ENode::new("leaf", vec![], vec![Attr::Str("d".into())]),
            None,
        );
        let merged = eg.merge(c, d);
        eg.compress_uf();
        assert_eq!(eg.find_ro(c), merged);
        assert_eq!(eg.find_ro(d), merged);
        assert_eq!(eg.root_ids_ro(), eg.root_ids());
    }

    #[test]
    fn eager_integer_folding_uses_exact_checked_i128_and_emits_attr_int() {
        let mut eg = EGraph::new().with_eager_simplify(true);
        let i64_meta = |v: Option<f64>| ClassMeta {
            shape: Some(Vec::new()),
            dtype: Some("torch.int64".into()),
            is_const: true,
            scalar_val: v,
            ..ClassMeta::default()
        };
        let two_53 = 1_i64 << 53;
        let a = eg.add(
            ENode::new("scalar", vec![], vec![Attr::Int(two_53)]),
            Some(i64_meta(Some(two_53 as f64))),
        );
        let one = eg.add(
            ENode::new("scalar", vec![], vec![Attr::Int(1)]),
            Some(i64_meta(Some(1.0))),
        );
        // Exact 2^53 + 1 must NOT round back to 2^53 through f64.
        let sum = eg.add(
            ENode::new("add", vec![a, one], vec![]),
            Some(i64_meta(None)),
        );
        assert!(eg.class(sum).is_some_and(|sum_cls| {
            sum_cls
                .nodes
                .iter()
                .any(|n| n.op == "scalar" && n.attrs == vec![Attr::Int(two_53 + 1)])
                && sum_cls.meta.scalar_val.is_none()
        }));

        // Negation of exact int64 emits Attr::Int.
        let neg_sum = eg.add(ENode::new("neg", vec![sum], vec![]), Some(i64_meta(None)));
        assert!(eg.class(neg_sum).is_some_and(|cls| cls
            .nodes
            .iter()
            .any(|n| n.op == "scalar" && n.attrs == vec![Attr::Int(-(two_53 + 1))])));

        // Non-identity integer div must NOT fold.
        let two = eg.add(
            ENode::new("scalar", vec![], vec![Attr::Int(2)]),
            Some(i64_meta(Some(2.0))),
        );
        let div = eg.add(
            ENode::new("div", vec![a, two], vec![]),
            Some(i64_meta(None)),
        );
        assert!(eg
            .class(div)
            .is_some_and(|cls| cls.nodes.iter().any(|n| n.op == "div")));

        // Integer overflow must NOT fold.
        let max_i64 = eg.add(
            ENode::new("scalar", vec![], vec![Attr::Int(i64::MAX)]),
            Some(i64_meta(None)),
        );
        let ovf = eg.add(
            ENode::new("add", vec![max_i64, one], vec![]),
            Some(i64_meta(None)),
        );
        assert!(eg
            .class(ovf)
            .is_some_and(|cls| cls.nodes.iter().any(|n| n.op == "add")));

        // Negation of i64::MIN overflows and must NOT fold.
        let min_i64 = eg.add(
            ENode::new("scalar", vec![], vec![Attr::Int(i64::MIN)]),
            Some(i64_meta(None)),
        );
        let neg_min = eg.add(
            ENode::new("neg", vec![min_i64], vec![]),
            Some(i64_meta(None)),
        );
        assert!(eg
            .class(neg_min)
            .is_some_and(|cls| cls.nodes.iter().any(|n| n.op == "neg")));
    }

    #[test]
    fn eager_scalar_folding_uint64_signed_and_float_ops() {
        let mut eg = EGraph::new();
        eg.set_eager_simplify(true);
        let meta_dt = |dt: &str, sv: Option<f64>| ClassMeta {
            shape: Some(vec![]),
            dtype: Some(dt.to_string()),
            is_const: true,
            scalar_val: sv,
            ..ClassMeta::default()
        };

        // uint64 add, sub, mul, underflow, overflow, and non-folded div
        let u5 = eg.add(
            ENode::new("scalar", vec![], vec![Attr::Int(5)]),
            Some(meta_dt("torch.uint64", Some(5.0))),
        );
        let u3 = eg.add(
            ENode::new("scalar", vec![], vec![Attr::Int(3)]),
            Some(meta_dt("torch.uint64", Some(3.0))),
        );
        let u_add = eg.add(
            ENode::new("add", vec![u5, u3], vec![]),
            Some(meta_dt("torch.uint64", None)),
        );
        assert!(eg.class(u_add).is_some_and(|c| c
            .nodes
            .iter()
            .any(|n| n.op == "scalar" && n.attrs == vec![Attr::Int(8)])));
        let u_sub = eg.add(
            ENode::new("sub", vec![u5, u3], vec![]),
            Some(meta_dt("torch.uint64", None)),
        );
        assert!(eg.class(u_sub).is_some_and(|c| c
            .nodes
            .iter()
            .any(|n| n.op == "scalar" && n.attrs == vec![Attr::Int(2)])));
        let u_mul = eg.add(
            ENode::new("mul", vec![u5, u3], vec![]),
            Some(meta_dt("torch.uint64", None)),
        );
        assert!(eg.class(u_mul).is_some_and(|c| c
            .nodes
            .iter()
            .any(|n| n.op == "scalar" && n.attrs == vec![Attr::Int(15)])));
        let u_und = eg.add(
            ENode::new("sub", vec![u3, u5], vec![]),
            Some(meta_dt("torch.uint64", None)),
        );
        assert!(eg
            .class(u_und)
            .is_some_and(|c| c.nodes.iter().any(|n| n.op == "sub")));
        let u_div = eg.add(
            ENode::new("div", vec![u5, u3], vec![]),
            Some(meta_dt("torch.uint64", None)),
        );
        assert!(eg
            .class(u_div)
            .is_some_and(|c| c.nodes.iter().any(|n| n.op == "div")));

        // Signed int64 sub, mul; int8 overflow declined
        let s7 = eg.add(
            ENode::new("scalar", vec![], vec![Attr::Int(7)]),
            Some(meta_dt("torch.int64", Some(7.0))),
        );
        let s4 = eg.add(
            ENode::new("scalar", vec![], vec![Attr::Int(4)]),
            Some(meta_dt("torch.int64", Some(4.0))),
        );
        let s_sub = eg.add(
            ENode::new("sub", vec![s7, s4], vec![]),
            Some(meta_dt("torch.int64", None)),
        );
        assert!(eg.class(s_sub).is_some_and(|c| c
            .nodes
            .iter()
            .any(|n| n.op == "scalar" && n.attrs == vec![Attr::Int(3)])));
        let s_mul = eg.add(
            ENode::new("mul", vec![s7, s4], vec![]),
            Some(meta_dt("torch.int64", None)),
        );
        assert!(eg.class(s_mul).is_some_and(|c| c
            .nodes
            .iter()
            .any(|n| n.op == "scalar" && n.attrs == vec![Attr::Int(28)])));

        let i8_100 = eg.add(
            ENode::new("scalar", vec![], vec![Attr::Int(100)]),
            Some(meta_dt("torch.int8", Some(100.0))),
        );
        let i8_ovf = eg.add(
            ENode::new("add", vec![i8_100, i8_100], vec![]),
            Some(meta_dt("torch.int8", None)),
        );
        assert!(eg
            .class(i8_ovf)
            .is_some_and(|c| c.nodes.iter().any(|n| n.op == "add")));

        // float32 add, sub, mul, div, and div by zero
        let f6 = eg.add(
            ENode::new("scalar", vec![], vec![Attr::Float(6.0_f64.to_bits())]),
            Some(meta_dt("torch.float32", Some(6.0))),
        );
        let f2 = eg.add(
            ENode::new("scalar", vec![], vec![Attr::Float(2.0_f64.to_bits())]),
            Some(meta_dt("torch.float32", Some(2.0))),
        );
        let f0 = eg.add(
            ENode::new("scalar", vec![], vec![Attr::Float(0.0_f64.to_bits())]),
            Some(meta_dt("torch.float32", Some(0.0))),
        );
        let f_add = eg.add(
            ENode::new("add", vec![f6, f2], vec![]),
            Some(meta_dt("torch.float32", None)),
        );
        assert!(eg
            .class(f_add)
            .is_some_and(|c| c.meta.scalar_val == Some(8.0)));
        let f_sub = eg.add(
            ENode::new("sub", vec![f6, f2], vec![]),
            Some(meta_dt("torch.float32", None)),
        );
        assert!(eg
            .class(f_sub)
            .is_some_and(|c| c.meta.scalar_val == Some(4.0)));
        let f_mul = eg.add(
            ENode::new("mul", vec![f6, f2], vec![]),
            Some(meta_dt("torch.float32", None)),
        );
        assert!(eg
            .class(f_mul)
            .is_some_and(|c| c.meta.scalar_val == Some(12.0)));
        let f_div = eg.add(
            ENode::new("div", vec![f6, f2], vec![]),
            Some(meta_dt("torch.float32", None)),
        );
        assert!(eg
            .class(f_div)
            .is_some_and(|c| c.meta.scalar_val == Some(3.0)));
        let f_div0 = eg.add(
            ENode::new("div", vec![f6, f0], vec![]),
            Some(meta_dt("torch.float32", None)),
        );
        assert!(eg
            .class(f_div0)
            .is_some_and(|c| c.nodes.iter().any(|n| n.op == "div")));
    }
}
