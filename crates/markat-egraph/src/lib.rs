//! Rust equality-saturation engine backing `markat.egraph`.
//!
//! The Python package imports this extension as `markat._egraph_rs`. The
//! `RustEGraph` class mirrors the public surface of the
//! pure-Python `markat.egraph.core.EGraph` so the bridge in `_rs_bridge.py` can
//! select either engine without changing the pass runner.
//!
//! Module layout:
//!
//! * [`unionfind`] — path-compressing e-class union-find;
//! * [`egraph`] — hashconsing, merge semantics, and congruence rebuild;
//! * [`ematching`] — back-binding pattern matching;
//! * [`rules`] — native ports of the standard rewrite rules;
//! * [`saturation`] — the saturation worklist loop.
//!
//! The PyO3 bindings are behind the `python` feature so the core engine can be
//! built and tested without linking a Python runtime.
//!
//! # Reference semantics
//!
//! A rule application observes every [`egraph::ClassMeta`] value as of the start
//! of that application. Metadata is mutable: `EGraph::add` merges the supplied
//! metadata into an existing class when the node is already hashconsed, so a
//! rule that read metadata after calling `add` would depend on the order of its
//! own mutations. The native rules therefore read all metadata they need before
//! adding nodes, mirroring `freeze_match` in the Python reference. Within a
//! class, e-nodes are visited in insertion order.
//!
//! # Divergence from the Python reference on malformed input
//!
//! The rule ports validate attributes instead of indexing them blindly. The
//! Python reference raises on a malformed e-node — `outer.attrs[0]` on a
//! `reshape`/`permute` node without attributes is an `IndexError`, and
//! `d0, d1 = node.attrs` on a `transpose` node with the wrong arity is a
//! `ValueError`. The native rules `continue` past such a node and keep
//! saturating. A malformed graph is therefore reported differently by the two
//! engines; this crate never raises for it, so callers must not depend on an
//! exception to detect malformed attributes.
//!
//! # Textual identity of symbolic values
//!
//! Shapes, dtypes, and attributes cross the FFI boundary with non-integer values
//! preserved by their textual form ([`egraph::Dim::Other`],
//! [`egraph::Attr::Other`], and the dtype string). Two distinct symbolic objects
//! that render to the same text — for example two different `sympy` symbols with
//! identical printing, or the integer `7` versus the string `"7"` in an
//! attribute slot — collapse to one identity here. Symbolic extents must have
//! unique textual forms for the native engine to distinguish them; the
//! equivalence tests use concrete integer extents for the same reason.

pub mod cost;
pub mod egraph;
pub mod ematching;
pub mod extract_dag;
pub mod fastmap;
pub mod lazy_weights;
pub mod parallel;
pub mod rules;
pub mod saturation;
pub mod scheduler;
pub mod slots;
pub mod unionfind;

#[cfg(feature = "python")]
mod python_api {
    use std::collections::HashMap;

    use pyo3::conversion::IntoPyObjectExt;
    use pyo3::exceptions::PyValueError;
    use pyo3::prelude::*;
    use pyo3::types::{PyAny, PyBool, PyList, PyTuple};

    use crate::cost::{CostClass, CostContext, CostDim, CostNode, CostVec};
    use crate::egraph::{Attr, ClassMeta, Dim, EGraph, ENode};
    use crate::ematching::{ematch, Pattern, Subst};
    use crate::extract_dag::{Island, NodeSpec};
    use crate::rules::{
        pattern_for, rule_tier, tier1_rule_names, tier2_rule_names, AFFINE_FOLD_RULE_NAMES,
        HORIZONTAL_FUSION_RULE_NAMES, IDIOM_STRUCTURED_RULE_NAMES, MULTISTREAM_ZIPPER_RULE_NAMES,
        RULE_NAMES, SDPA_HEAD_RULE_NAMES, TRT_STRUCTURAL_RULE_NAMES, UNIFIED_PORTED_RULE_NAMES,
    };

    /// Python-facing class metadata tuple: `(shape, dtype, is_const,
    /// scalar_val, bounds_max, bounds_min_nonzero, bounds_has_zero,
    /// conflict, interval_lo, interval_hi)`.
    type PyClassMeta = (
        Option<PyObject>,
        Option<String>,
        bool,
        Option<f64>,
        Option<f64>,
        Option<f64>,
        Option<bool>,
        Option<String>,
        Option<f64>,
        Option<f64>,
    );
    /// Python-facing e-node tuple: `(op, canonical child ids, attrs)`.
    type PyNode = (String, Vec<usize>, Vec<PyObject>);
    /// Python-facing DAG-extraction result: selection, mode, exactness, cost,
    /// root bound, the greedy fallback's cost, and the expansion count.
    type PyDagSolution = (Vec<Option<usize>>, String, bool, f64, f64, f64, usize);
    /// Extended Python-facing DAG-extraction result with peak live activation
    /// memory (bytes) and feasibility flag (MKT-332).
    type PyBoundedDagSolution = (
        Vec<Option<usize>>,
        String,
        bool,
        f64,
        f64,
        f64,
        usize,
        f64,
        bool,
    );
    /// Python-facing snapshot entry: class id, metadata, bounds, conflict
    /// poison (MKT-1381), and e-nodes.
    type PyNativeSelection = Vec<(usize, f64, String, Vec<usize>, Vec<PyObject>)>;
    type PyNativeExtraction = (PyNativeSelection, String, bool, f64, f64, f64, usize);
    type PyClassSnapshot = (
        usize,
        Option<PyObject>,
        Option<String>,
        bool,
        Option<f64>,
        Option<f64>,
        Option<f64>,
        Option<bool>,
        Option<String>,
        (Option<f64>, Option<f64>),
        Vec<PyNode>,
        (Option<String>, usize),
    );

    fn subst_to_dict(subst: Subst) -> HashMap<String, usize> {
        subst.into_iter().collect()
    }

    fn attr_from_python(value: &Bound<'_, PyAny>) -> PyResult<Attr> {
        if value.is_instance_of::<PyTuple>() || value.is_instance_of::<PyList>() {
            let mut items = Vec::new();
            for item in value.try_iter()? {
                items.push(attr_from_python(&item?)?);
            }
            return Ok(Attr::Tuple(items));
        }
        if let Ok(text) = value.extract::<String>() {
            return Ok(Attr::Str(text));
        }
        if value.is_instance_of::<PyBool>() {
            return Ok(Attr::Bool(value.extract::<bool>()?));
        }
        if let Ok(int) = value.extract::<i64>() {
            return Ok(Attr::Int(int));
        }
        if let Ok(float) = value.extract::<f64>() {
            return Ok(Attr::float(float));
        }
        if value.is_none() {
            return Ok(Attr::Other(String::new()));
        }
        Ok(Attr::Other(value.str()?.to_string()))
    }

    fn dims_from_python(value: &Bound<'_, PyAny>) -> PyResult<Vec<Dim>> {
        let mut dims = Vec::new();
        for item in value.try_iter()? {
            let item = item?;
            if let Ok(int) = item.extract::<i64>() {
                dims.push(Dim::Int(int));
            } else {
                dims.push(Dim::Other(item.str()?.to_string()));
            }
        }
        Ok(dims)
    }

    fn attr_to_python(py: Python<'_>, attr: &Attr) -> PyResult<PyObject> {
        match attr {
            Attr::Str(text) => text.clone().into_py_any(py),
            Attr::Bool(value) => (*value).into_py_any(py),
            Attr::Int(value) => value.into_py_any(py),
            Attr::Float(bits) => f64::from_bits(*bits).into_py_any(py),
            Attr::Tuple(items) => {
                let mut converted = Vec::with_capacity(items.len());
                for item in items {
                    converted.push(attr_to_python(py, item)?);
                }
                let tuple = PyTuple::new(py, converted)?;
                Ok(tuple.into_any().unbind())
            }
            Attr::Other(text) => text.clone().into_py_any(py),
        }
    }

    fn shape_to_python(py: Python<'_>, shape: &Option<Vec<Dim>>) -> PyResult<Option<PyObject>> {
        let Some(dims) = shape else {
            return Ok(None);
        };
        let list = PyList::empty(py);
        for dim in dims {
            match dim {
                Dim::Int(value) => list.append(*value)?,
                Dim::Other(text) => list.append(text.clone())?,
            }
        }
        Ok(Some(list.into_any().unbind()))
    }

    fn pattern_from_python(value: &Bound<'_, PyAny>) -> PyResult<Option<Pattern>> {
        if value.hasattr("name")? {
            let name: String = value.getattr("name")?.extract()?;
            return Ok(Some(Pattern::Var(name)));
        }
        if value.hasattr("op")? {
            let op: String = value.getattr("op")?.extract()?;
            let args_object = value.getattr("args")?;
            let mut args = Vec::new();
            for item in args_object.try_iter()? {
                match pattern_from_python(&item?)? {
                    Some(pattern) => args.push(pattern),
                    None => return Ok(None),
                }
            }
            return Ok(Some(Pattern::Op(op, args)));
        }
        Ok(None)
    }

    /// A hashconsed e-graph with native rewrite rules.
    ///
    /// The class is intentionally a thin handle: all state lives in Rust and
    /// Python only passes canonical e-node descriptions across the boundary.
    #[pyclass]
    pub struct RustEGraph {
        inner: EGraph,
    }

    #[pymethods]
    impl RustEGraph {
        #[new]
        fn new() -> Self {
            Self {
                inner: EGraph::new(),
            }
        }

        /// Insert an e-node and return its canonical e-class id.
        #[allow(clippy::too_many_arguments)]
        #[pyo3(signature = (op, args, attrs, shape=None, dtype=None, is_const=false, scalar_val=None, bounds_max=None, bounds_min_nonzero=None, bounds_has_zero=None, conflict=None, interval_lo=None, interval_hi=None, contiguity=None, fanout=0, error_bound=None))]
        fn add(
            &mut self,
            op: &str,
            args: Vec<usize>,
            attrs: &Bound<'_, PyAny>,
            shape: Option<&Bound<'_, PyAny>>,
            dtype: Option<String>,
            is_const: bool,
            scalar_val: Option<f64>,
            bounds_max: Option<f64>,
            bounds_min_nonzero: Option<f64>,
            bounds_has_zero: Option<bool>,
            conflict: Option<String>,
            interval_lo: Option<f64>,
            interval_hi: Option<f64>,
            contiguity: Option<String>,
            fanout: usize,
            error_bound: Option<f64>,
        ) -> PyResult<usize> {
            let mut converted_attrs = Vec::new();
            for item in attrs.try_iter()? {
                converted_attrs.push(attr_from_python(&item?)?);
            }
            let const_bounds = match (bounds_max, bounds_min_nonzero, bounds_has_zero) {
                (Some(max_abs), Some(min_nonzero), Some(has_zero)) => {
                    Some((max_abs, min_nonzero, has_zero))
                }
                _ => None,
            };
            let interval = match (interval_lo, interval_hi) {
                (Some(lo), Some(hi)) => Some((lo, hi)),
                _ => None,
            };
            let meta = if let Some(value) = shape {
                Some(ClassMeta {
                    shape: Some(dims_from_python(value)?),
                    dtype,
                    is_const,
                    scalar_val,
                    const_bounds,
                    conflict,
                    interval,
                    contiguity,
                    fanout,
                    error_bound,
                })
            } else if dtype.is_some()
                || is_const
                || scalar_val.is_some()
                || const_bounds.is_some()
                || conflict.is_some()
                || interval.is_some()
                || contiguity.is_some()
                || fanout != 0
                || error_bound.is_some()
            {
                Some(ClassMeta {
                    shape: None,
                    dtype,
                    is_const,
                    scalar_val,
                    const_bounds,
                    conflict,
                    interval,
                    contiguity,
                    fanout,
                    error_bound,
                })
            } else {
                None
            };
            Ok(self.inner.add(ENode::new(op, args, converted_attrs), meta))
        }

        /// Resolve an e-class id to its representative.
        fn find(&mut self, cid: usize) -> PyResult<usize> {
            self.validate_id(cid)?;
            Ok(self.inner.find(cid))
        }

        /// Alias for [`RustEGraph::find`] used by the bridge.
        fn canonical(&mut self, cid: usize) -> PyResult<usize> {
            self.validate_id(cid)?;
            Ok(self.inner.find(cid))
        }

        /// Merge two e-classes and return the surviving representative.
        fn merge(&mut self, id1: usize, id2: usize) -> PyResult<usize> {
            self.validate_id(id1)?;
            self.validate_id(id2)?;
            Ok(self.inner.merge(id1, id2))
        }

        /// Restore hashcons invariants and upward congruence closure.
        fn rebuild(&mut self) {
            self.inner.rebuild();
        }

        /// Number of hashconsed e-nodes.
        #[getter]
        fn num_nodes(&self) -> usize {
            self.inner.num_nodes()
        }

        /// Number of live e-classes.
        #[getter]
        fn num_classes(&self) -> usize {
            self.inner.num_classes()
        }

        /// Representative class ids in ascending order.
        fn class_ids(&mut self) -> Vec<usize> {
            self.inner.root_ids()
        }

        /// Metadata of a class as `(shape, dtype, is_const, scalar_val,
        /// bounds_max, bounds_min_nonzero, bounds_has_zero, conflict)`.
        fn class_meta(&mut self, py: Python<'_>, cid: usize) -> PyResult<PyClassMeta> {
            self.validate_id(cid)?;
            let root = self.inner.find(cid);
            let meta = self
                .inner
                .class(root)
                .map(|class| class.meta.clone())
                .ok_or_else(|| PyValueError::new_err("unknown e-class id"))?;
            let shape = shape_to_python(py, &meta.shape)?;
            let (bounds_max, bounds_min_nonzero, bounds_has_zero) = match meta.const_bounds {
                Some((max_abs, min_nonzero, has_zero)) => {
                    (Some(max_abs), Some(min_nonzero), Some(has_zero))
                }
                None => (None, None, None),
            };
            let (interval_lo, interval_hi) = match meta.interval {
                Some((lo, hi)) => (Some(lo), Some(hi)),
                None => (None, None),
            };
            Ok((
                shape,
                meta.dtype,
                meta.is_const,
                meta.scalar_val,
                bounds_max,
                bounds_min_nonzero,
                bounds_has_zero,
                meta.conflict,
                interval_lo,
                interval_hi,
            ))
        }

        /// Approximation error bound of a class (MKT-1801).
        fn class_error_bound(&mut self, cid: usize) -> PyResult<Option<f64>> {
            self.validate_id(cid)?;
            let root = self.inner.find(cid);
            let meta = self
                .inner
                .class(root)
                .map(|class| class.meta.error_bound)
                .ok_or_else(|| PyValueError::new_err("unknown e-class id"))?;
            Ok(meta)
        }

        /// Snapshot every live class in one call.
        ///
        /// Each entry is `(class, shape, dtype, is_const, scalar_val,
        /// bounds_max, bounds_min_nonzero, bounds_has_zero, conflict,
        /// nodes)` and
        /// each node is `(op, canonical child ids, attrs)`. The bridge uses this
        /// to refresh its Python mirror without one FFI call per class.
        fn snapshot(&mut self, py: Python<'_>) -> PyResult<Vec<PyClassSnapshot>> {
            let roots = self.inner.root_ids();
            let mut result = Vec::with_capacity(roots.len());
            for cid in roots {
                let Some(class) = self.inner.class(cid) else {
                    continue;
                };
                let meta = class.meta.clone();
                let shape = shape_to_python(py, &meta.shape)?;
                let mut nodes = Vec::with_capacity(class.nodes.len());
                for node in &class.nodes {
                    let mut attrs = Vec::with_capacity(node.attrs.len());
                    for attr in &node.attrs {
                        attrs.push(attr_to_python(py, attr)?);
                    }
                    nodes.push((node.op.clone(), node.args.clone(), attrs));
                }
                let (bounds_max, bounds_min_nonzero, bounds_has_zero) = match meta.const_bounds {
                    Some((max_abs, min_nonzero, has_zero)) => {
                        (Some(max_abs), Some(min_nonzero), Some(has_zero))
                    }
                    None => (None, None, None),
                };
                let (interval_lo, interval_hi) = match meta.interval {
                    Some((lo, hi)) => (Some(lo), Some(hi)),
                    None => (None, None),
                };
                result.push((
                    cid,
                    shape,
                    meta.dtype,
                    meta.is_const,
                    meta.scalar_val,
                    bounds_max,
                    bounds_min_nonzero,
                    bounds_has_zero,
                    meta.conflict,
                    (interval_lo, interval_hi),
                    nodes,
                    (meta.contiguity, meta.fanout),
                ));
            }
            Ok(result)
        }

        /// E-nodes of a class as `(op, canonical child ids, attrs)`.
        fn class_nodes(&mut self, py: Python<'_>, cid: usize) -> PyResult<Vec<PyNode>> {
            self.validate_id(cid)?;
            let root = self.inner.find(cid);
            let nodes: Vec<ENode> = self
                .inner
                .class(root)
                .map(|class| class.nodes.iter().cloned().collect())
                .ok_or_else(|| PyValueError::new_err("unknown e-class id"))?;
            let mut result = Vec::with_capacity(nodes.len());
            for node in nodes {
                let mut attrs = Vec::with_capacity(node.attrs.len());
                for attr in &node.attrs {
                    attrs.push(attr_to_python(py, attr)?);
                }
                result.push((node.op, node.args, attrs));
            }
            Ok(result)
        }

        /// Match an arbitrary Python pattern object, returning `(class, subst)`.
        fn ematch(
            &mut self,
            pattern: &Bound<'_, PyAny>,
        ) -> PyResult<Vec<(usize, HashMap<String, usize>)>> {
            match pattern_from_python(pattern)? {
                Some(pattern) => Ok(ematch(&mut self.inner, &pattern)
                    .into_iter()
                    .map(|(cid, subst)| (cid, subst_to_dict(subst)))
                    .collect()),
                None => Ok(Vec::new()),
            }
        }

        /// Match the left-hand side of a named standard rule.
        fn ematch_rule(&mut self, name: &str) -> PyResult<Vec<(usize, HashMap<String, usize>)>> {
            match pattern_for(name) {
                Some(pattern) => Ok(ematch(&mut self.inner, &pattern)
                    .into_iter()
                    .map(|(cid, subst)| (cid, subst_to_dict(subst)))
                    .collect()),
                None => Err(PyValueError::new_err(format!("unknown rule: {name}"))),
            }
        }

        /// Run the native saturation loop over the named rules.
        #[pyo3(signature = (names, max_iterations=16, node_limit=25_000, num_threads=None))]
        fn saturate(
            &mut self,
            py: Python<'_>,
            names: Vec<String>,
            max_iterations: usize,
            node_limit: usize,
            num_threads: Option<usize>,
        ) -> Vec<String> {
            // The saturation loop never calls back into Python, so release the
            // GIL for its whole duration; a 100k-node run must not block other
            // Python threads.
            let threads = crate::parallel::resolve_num_threads(num_threads);
            py.allow_threads(|| {
                crate::saturation::saturate_with_threads(
                    &mut self.inner,
                    &names,
                    max_iterations,
                    node_limit,
                    threads,
                )
            })
        }

        /// Run exactly one native saturation iteration.
        #[pyo3(signature = (names, node_limit, num_threads=None))]
        fn saturate_step(
            &mut self,
            py: Python<'_>,
            names: Vec<String>,
            node_limit: usize,
            num_threads: Option<usize>,
        ) -> Option<Vec<String>> {
            let threads = crate::parallel::resolve_num_threads(num_threads);
            py.allow_threads(|| {
                crate::saturation::saturate_step_with_threads(
                    &mut self.inner,
                    &names,
                    node_limit,
                    threads,
                )
            })
        }

        /// Run two-phase stratified saturation with isolated tier budgets (MKT-1802).
        #[pyo3(signature = (names, tier1_max_iterations=16, tier1_node_limit=25_000, tier2_max_iterations=16, tier2_node_limit=25_000, num_threads=None))]
        #[allow(clippy::too_many_arguments)]
        fn saturate_stratified(
            &mut self,
            py: Python<'_>,
            names: Vec<String>,
            tier1_max_iterations: usize,
            tier1_node_limit: usize,
            tier2_max_iterations: usize,
            tier2_node_limit: usize,
            num_threads: Option<usize>,
        ) -> Vec<String> {
            let threads = crate::parallel::resolve_num_threads(num_threads);
            py.allow_threads(|| {
                crate::saturation::saturate_stratified_with_threads(
                    &mut self.inner,
                    &names,
                    tier1_max_iterations,
                    tier1_node_limit,
                    tier2_max_iterations,
                    tier2_node_limit,
                    threads,
                )
            })
        }

        /// Names of the natively implemented standard rules.
        #[staticmethod]
        fn standard_rule_names() -> Vec<String> {
            RULE_NAMES.iter().map(|name| (*name).to_string()).collect()
        }

        /// Stratification tier (`"tier1"` or `"tier2"`) for a rule name (MKT-1802).
        #[staticmethod]
        fn classify_rule_tier(name: &str) -> String {
            rule_tier(name).as_str().to_string()
        }

        /// Standard rule names in Tier 1 (directed collapse / shrinking) (MKT-1802).
        #[staticmethod]
        fn tier1_rule_names() -> Vec<String> {
            tier1_rule_names()
                .into_iter()
                .map(|name| name.to_string())
                .collect()
        }

        /// Standard rule names in Tier 2 (choice-preserving tactics) (MKT-1802).
        #[staticmethod]
        fn tier2_rule_names() -> Vec<String> {
            tier2_rule_names()
                .into_iter()
                .map(|name| name.to_string())
                .collect()
        }

        /// Names of the head-split/merge-aware SDPA restructuring rules (MKT-1405).
        #[staticmethod]
        fn sdpa_head_rule_names() -> Vec<String> {
            SDPA_HEAD_RULE_NAMES
                .iter()
                .map(|name| (*name).to_string())
                .collect()
        }

        /// Names of the Tier-2 horizontal sibling fusion rules (MKT-1803).
        #[staticmethod]
        fn horizontal_fusion_rule_names() -> Vec<String> {
            HORIZONTAL_FUSION_RULE_NAMES
                .iter()
                .map(|name| (*name).to_string())
                .collect()
        }

        /// Names of the opt-in Tier-2 affine/FiLM/trailing-scale folding rules (MKT-1804).
        #[staticmethod]
        fn affine_fold_rule_names() -> Vec<String> {
            AFFINE_FOLD_RULE_NAMES
                .iter()
                .map(|name| (*name).to_string())
                .collect()
        }

        /// Names of the opt-in Tier-2 idiom, attention specialization, and structured weight rules (MKT-1805).
        #[staticmethod]
        fn idiom_structured_rule_names() -> Vec<String> {
            IDIOM_STRUCTURED_RULE_NAMES
                .iter()
                .map(|name| (*name).to_string())
                .collect()
        }

        /// Names of the opt-in Tier-2 multi-stream zipper batching rules (MKT-1806).
        #[staticmethod]
        fn multistream_zipper_rule_names() -> Vec<String> {
            MULTISTREAM_ZIPPER_RULE_NAMES
                .iter()
                .map(|name| (*name).to_string())
                .collect()
        }

        /// Names of the ported external pass rules for unified e-graph mode (MKT-1826).
        #[staticmethod]
        fn unified_ported_rule_names() -> Vec<String> {
            UNIFIED_PORTED_RULE_NAMES
                .iter()
                .map(|name| (*name).to_string())
                .collect()
        }

        /// Names of the TensorRT 10 profiler-guided structural e-graph rules (EPIC 21).
        #[staticmethod]
        fn trt_structural_rule_names() -> Vec<String> {
            TRT_STRUCTURAL_RULE_NAMES
                .iter()
                .map(|name| (*name).to_string())
                .collect()
        }

        /// Configure precision-lock protection patterns (MKT-230, MKT-1803).
        fn set_protected_patterns(&mut self, patterns: Vec<String>) {
            self.inner.set_protected_patterns(patterns);
        }
        /// Canonical slot map of a class as `(root class, attrs)`.
        ///
        /// The attributes are the ``layout`` e-node encoding
        /// `(shape, base_shape, blocks, groups)`; the bridge decodes them into
        /// the reference `Layout` value.
        fn slot_map(
            &mut self,
            py: Python<'_>,
            cid: usize,
        ) -> PyResult<Option<(usize, Vec<PyObject>)>> {
            self.validate_id(cid)?;
            let Some((base, layout)) = crate::rules::class_layout(&mut self.inner, cid) else {
                return Ok(None);
            };
            let mut attrs = Vec::with_capacity(4);
            for attr in layout.to_attrs() {
                attrs.push(attr_to_python(py, &attr)?);
            }
            Ok(Some((base, attrs)))
        }

        /// Build, natively price, and extract the minimum-cost DAG without
        /// materialising a full Python `snapshot()` (MKT-1602).
        ///
        /// Returns `None` when the native pricer declines (for example,
        /// symbolic shape expressions or unsupported ops) so the caller falls
        /// back to Python pricing cleanly.
        #[pyo3(signature = (roots, bindings, work_scale, op_tiebreak, const_op_cost, known_dtypes, epilogue_producers=None, epilogue_consumers=None, epilogue_rebate_copies=None, reformat_producers=None, reformat_consumers=None, reformat_edge_copies=None, max_exact_nodes=500, max_expansions=8192))]
        #[allow(clippy::too_many_arguments)]
        fn extract_best_native(
            &mut self,
            py: Python<'_>,
            roots: Option<Vec<usize>>,
            bindings: Vec<(String, i64)>,
            work_scale: f64,
            op_tiebreak: f64,
            const_op_cost: f64,
            known_dtypes: Vec<String>,
            epilogue_producers: Option<Vec<String>>,
            epilogue_consumers: Option<Vec<String>>,
            epilogue_rebate_copies: Option<f64>,
            reformat_producers: Option<Vec<String>>,
            reformat_consumers: Option<Vec<String>>,
            reformat_edge_copies: Option<f64>,
            max_exact_nodes: usize,
            max_expansions: usize,
        ) -> PyResult<Option<PyNativeExtraction>> {
            if let Some(ref req_roots) = roots {
                for &cid in req_roots {
                    self.validate_id(cid)?;
                }
            }
            let live = self.inner.root_ids();
            if live.is_empty() {
                return Ok(Some((
                    Vec::new(),
                    "tree".to_string(),
                    true,
                    0.0,
                    0.0,
                    0.0,
                    0,
                )));
            }
            let index_of: HashMap<usize, usize> =
                live.iter().enumerate().map(|(i, &cid)| (cid, i)).collect();

            struct RawNode {
                owner: usize,
                children: Vec<usize>,
                op: String,
                canonical_args: Vec<usize>,
                attrs: Vec<Attr>,
            }

            let mut raw: Vec<RawNode> = Vec::new();
            let mut cand_ops: Vec<std::collections::BTreeSet<String>> =
                vec![std::collections::BTreeSet::new(); live.len()];
            let mut consumer_owners: Vec<std::collections::HashSet<usize>> =
                vec![std::collections::HashSet::new(); live.len()];

            for (owner, &cid) in live.iter().enumerate() {
                let Some(nodes) = self
                    .inner
                    .class(cid)
                    .map(|class| class.nodes.iter().cloned().collect::<Vec<_>>())
                else {
                    continue;
                };
                for node in nodes {
                    cand_ops[owner].insert(node.op.clone());
                    let canonical_args: Vec<usize> =
                        node.args.iter().map(|&arg| self.inner.find(arg)).collect();
                    for &root in &canonical_args {
                        if let Some(&target_idx) = index_of.get(&root) {
                            consumer_owners[target_idx].insert(owner);
                        }
                    }
                    if canonical_args.contains(&cid) {
                        continue;
                    }
                    let mut child_indices = Vec::with_capacity(canonical_args.len());
                    let mut all_live = true;
                    for &arg in &canonical_args {
                        if let Some(&idx) = index_of.get(&arg) {
                            child_indices.push(idx);
                        } else {
                            all_live = false;
                            break;
                        }
                    }
                    if !all_live {
                        continue;
                    }
                    raw.push(RawNode {
                        owner,
                        children: child_indices,
                        op: node.op.clone(),
                        canonical_args,
                        attrs: node.attrs.clone(),
                    });
                }
            }

            let mut nodes_by_owner: Vec<Vec<usize>> = vec![Vec::new(); live.len()];
            let mut parents_of: Vec<Vec<(usize, usize)>> = vec![Vec::new(); live.len()];
            let mut unresolved: Vec<usize> = Vec::with_capacity(raw.len());
            for (node_id, entry) in raw.iter().enumerate() {
                nodes_by_owner[entry.owner].push(node_id);
                let mut distinct: Vec<usize> = Vec::with_capacity(entry.children.len());
                for &ch in &entry.children {
                    if !distinct.contains(&ch) {
                        distinct.push(ch);
                    }
                }
                unresolved.push(distinct.len());
                for ch in distinct {
                    parents_of[ch].push((node_id, entry.owner));
                }
            }

            let mut resolvable = vec![false; live.len()];
            let mut rank = vec![-1isize; live.len()];
            let mut queue = std::collections::VecDeque::new();
            for (owner, entries) in nodes_by_owner.iter().enumerate() {
                if entries.iter().any(|&nid| unresolved[nid] == 0) {
                    queue.push_back(owner);
                }
            }
            while let Some(owner) = queue.pop_front() {
                if resolvable[owner] {
                    continue;
                }
                if let Some(resolving) = nodes_by_owner[owner]
                    .iter()
                    .copied()
                    .find(|&nid| unresolved[nid] == 0)
                {
                    resolvable[owner] = true;
                    rank[owner] = 1 + raw[resolving]
                        .children
                        .iter()
                        .map(|&ch| rank[ch])
                        .max()
                        .unwrap_or(0);
                    for &(nid, parent_owner) in &parents_of[owner] {
                        unresolved[nid] -= 1;
                        if unresolved[nid] == 0 && !resolvable[parent_owner] {
                            queue.push_back(parent_owner);
                        }
                    }
                }
            }

            let resolvable_index: Vec<usize> = (0..live.len()).filter(|&i| resolvable[i]).collect();
            let root_set: Vec<usize> = match roots {
                None => {
                    let mut has_rank_dec = vec![false; live.len()];
                    for entry in &raw {
                        if !resolvable[entry.owner] {
                            continue;
                        }
                        for &ch in &entry.children {
                            if rank[entry.owner] > rank[ch] {
                                has_rank_dec[ch] = true;
                            }
                        }
                    }
                    resolvable_index
                        .iter()
                        .copied()
                        .filter(|&idx| !has_rank_dec[idx])
                        .collect()
                }
                Some(req_roots) => {
                    let mut seen = std::collections::HashSet::new();
                    let mut out = Vec::new();
                    for cid in req_roots {
                        let root = self.inner.find(cid);
                        if let Some(&idx) = index_of.get(&root) {
                            if resolvable[idx] && seen.insert(idx) {
                                out.push(idx);
                            }
                        }
                    }
                    out
                }
            };

            let mut remap: Vec<Option<usize>> = vec![None; live.len()];
            let mut island_class_ids: Vec<usize> = Vec::with_capacity(resolvable_index.len());
            for (new_idx, &orig_idx) in resolvable_index.iter().enumerate() {
                remap[orig_idx] = Some(new_idx);
                island_class_ids.push(live[orig_idx]);
            }

            let mut island_nodes: Vec<NodeSpec> = Vec::new();
            let mut cost_nodes: Vec<CostNode> = Vec::new();
            let mut raw_indices: Vec<usize> = Vec::new();
            for &orig_owner in &resolvable_index {
                if let Some(new_owner) = remap[orig_owner] {
                    for &raw_id in &nodes_by_owner[orig_owner] {
                        let entry = &raw[raw_id];
                        if !entry.children.iter().all(|&ch| resolvable[ch]) {
                            continue;
                        }
                        if let Some(refs) = entry
                            .children
                            .iter()
                            .map(|&ch| remap[ch])
                            .collect::<Option<Vec<usize>>>()
                        {
                            let mut children = refs.clone();
                            children.sort_unstable();
                            children.dedup();
                            island_nodes.push(NodeSpec {
                                class: new_owner,
                                cost: 0.0,
                                children,
                                refs,
                            });
                            cost_nodes.push(CostNode {
                                op: entry.op.clone(),
                                args: entry.children.clone(),
                                attrs: entry.attrs.clone(),
                            });
                            raw_indices.push(raw_id);
                        }
                    }
                }
            }

            if island_nodes.is_empty() {
                return Ok(Some((
                    Vec::new(),
                    "tree".to_string(),
                    true,
                    0.0,
                    0.0,
                    0.0,
                    0,
                )));
            }

            let known_set: std::collections::HashSet<String> = known_dtypes.into_iter().collect();
            let mut cost_classes: Vec<CostClass> = Vec::with_capacity(live.len());
            for (idx, &cid) in live.iter().enumerate() {
                let meta = &self
                    .inner
                    .class(cid)
                    .ok_or_else(|| PyValueError::new_err(format!("unknown e-class id: {cid}")))?
                    .meta;
                let shape = match &meta.shape {
                    None => None,
                    Some(dims) => {
                        let mut out = Vec::with_capacity(dims.len());
                        for dim in dims {
                            match dim {
                                Dim::Int(v) => out.push(CostDim::Int(*v)),
                                Dim::Other(_) => return Ok(None),
                            }
                        }
                        Some(out)
                    }
                };
                let dtype_known = meta
                    .dtype
                    .as_ref()
                    .is_some_and(|tag| known_set.contains(tag));
                cost_classes.push(CostClass {
                    shape,
                    dtype_tag: meta.dtype.clone(),
                    dtype_known,
                    is_const: meta.is_const,
                    candidate_ops: cand_ops[idx].iter().cloned().collect(),
                    consumer_owners: consumer_owners[idx].len(),
                });
            }

            let island_roots: Vec<usize> = root_set.iter().filter_map(|&idx| remap[idx]).collect();
            let context = CostContext::new(bindings, work_scale, op_tiebreak, const_op_cost)
                .with_fusion(
                    epilogue_producers.unwrap_or_default(),
                    epilogue_consumers.unwrap_or_default(),
                    epilogue_rebate_copies.unwrap_or(0.0),
                    reformat_producers.unwrap_or_default(),
                    reformat_consumers.unwrap_or_default(),
                    reformat_edge_copies.unwrap_or(0.0),
                );
            let num_island_classes = island_class_ids.len();

            let solved = py.allow_threads(move || {
                let costs = crate::cost::price_nodes(&cost_nodes, &cost_classes, &context).ok()?;
                for (node, cost) in island_nodes.iter_mut().zip(costs.into_iter()) {
                    node.cost = cost;
                }
                let island = Island::new(num_island_classes, island_nodes, island_roots);
                let solution =
                    crate::extract_dag::solve_island(&island, max_exact_nodes, max_expansions);
                Some((island, solution))
            });

            let Some((island, solution)) = solved else {
                return Ok(None);
            };
            let mut result: PyNativeSelection = Vec::new();
            for (local_cls, opt_node_idx) in solution.selection.iter().enumerate() {
                let Some(node_idx) = opt_node_idx else {
                    continue;
                };
                let entry = &raw[raw_indices[*node_idx]];
                let mut py_attrs = Vec::with_capacity(entry.attrs.len());
                for attr in &entry.attrs {
                    py_attrs.push(attr_to_python(py, attr)?);
                }
                result.push((
                    island_class_ids[local_cls],
                    island.nodes[*node_idx].cost,
                    entry.op.clone(),
                    entry.canonical_args.clone(),
                    py_attrs,
                ));
            }
            Ok(Some((
                result,
                solution.mode.name().to_string(),
                solution.exact,
                solution.total,
                solution.bound,
                solution.greedy_total,
                solution.expansions,
            )))
        }
    }

    impl RustEGraph {
        /// Reject an e-class id that was never allocated.
        ///
        /// `UnionFind::find` indexes a dense vector, so an unchecked id would
        /// abort the interpreter with a Rust panic (a `PanicException`, which is
        /// a `BaseException` and therefore not caught by `except Exception`).
        /// Every id crossing the Python boundary is validated first.
        fn validate_id(&self, cid: usize) -> PyResult<()> {
            if cid >= self.inner.num_ids() {
                return Err(PyValueError::new_err(format!("unknown e-class id: {cid}")));
            }
            Ok(())
        }
    }

    /// Minimum-cost acyclic (single-payment) DAG extraction over an island.
    ///
    /// The island is the exact input the pure-Python reference builds in
    /// `markat.egraph.extract.build_island`: dense e-class indices, one entry
    /// per candidate e-node with its work cost, distinct children, children in
    /// reference order, and the root e-class indices. Returning the selection
    /// (one e-node index per materialised class, `None` otherwise) together
    /// with the search provenance makes the two engines directly comparable.
    fn build_island_from_py(
        num_classes: usize,
        node_classes: &[usize],
        node_costs: &[f64],
        node_children: &[Vec<usize>],
        node_refs: &[Vec<usize>],
        roots: &[usize],
        class_bytes: Option<Vec<f64>>,
    ) -> PyResult<Island> {
        let count = node_classes.len();
        if node_costs.len() != count || node_children.len() != count || node_refs.len() != count {
            return Err(PyValueError::new_err(
                "extract_dag island arrays must have equal length",
            ));
        }
        if let Some(ref cb) = class_bytes {
            if cb.len() != num_classes {
                return Err(PyValueError::new_err(format!(
                    "extract_dag class_bytes length {} does not match num_classes {}",
                    cb.len(),
                    num_classes
                )));
            }
            if cb.iter().any(|&b| !b.is_finite() || b < 0.0) {
                return Err(PyValueError::new_err(
                    "extract_dag class_bytes entries must be finite and non-negative",
                ));
            }
        }
        let mut nodes = Vec::with_capacity(count);
        for index in 0..count {
            let class = node_classes[index];
            if class >= num_classes {
                return Err(PyValueError::new_err(format!(
                    "e-node {index} belongs to unknown e-class {class}"
                )));
            }
            for &child in node_children[index].iter().chain(node_refs[index].iter()) {
                if child >= num_classes {
                    return Err(PyValueError::new_err(format!(
                        "e-node {index} references unknown e-class {child}"
                    )));
                }
            }
            nodes.push(NodeSpec {
                class,
                cost: node_costs[index],
                children: node_children[index].clone(),
                refs: node_refs[index].clone(),
            });
        }
        for &root in roots {
            if root >= num_classes {
                return Err(PyValueError::new_err(format!(
                    "root references unknown e-class {root}"
                )));
            }
        }
        let mut island = Island::new(num_classes, nodes, roots.to_vec());
        if let Some(cb) = class_bytes {
            island = island.with_class_bytes(cb);
        }
        Ok(island)
    }

    #[allow(clippy::too_many_arguments)]
    fn solve_dag_py(
        py: Python<'_>,
        num_classes: usize,
        node_classes: Vec<usize>,
        node_costs: Vec<f64>,
        node_children: Vec<Vec<usize>>,
        node_refs: Vec<Vec<usize>>,
        roots: Vec<usize>,
        max_exact_nodes: usize,
        max_expansions: usize,
        class_bytes: Option<Vec<f64>>,
        max_peak_memory_bytes: Option<f64>,
    ) -> PyResult<crate::extract_dag::Solution> {
        if let Some(budget) = max_peak_memory_bytes {
            if !budget.is_finite() || budget < 0.0 {
                return Err(PyValueError::new_err(
                    "extract_dag max_peak_memory_bytes must be finite and non-negative",
                ));
            }
        }
        let island = build_island_from_py(
            num_classes,
            &node_classes,
            &node_costs,
            &node_children,
            &node_refs,
            &roots,
            class_bytes,
        )?;
        // The search never calls back into Python, so release the GIL for its
        // whole duration.
        Ok(py.allow_threads(move || {
            crate::extract_dag::solve_island_with_memory_budget(
                &island,
                max_exact_nodes,
                max_expansions,
                max_peak_memory_bytes,
            )
        }))
    }

    #[pyfunction]
    #[pyo3(signature = (num_classes, node_classes, node_costs, node_children, node_refs, roots, max_exact_nodes, max_expansions, class_bytes=None, max_peak_memory_bytes=None))]
    #[allow(clippy::too_many_arguments)]
    fn extract_dag(
        py: Python<'_>,
        num_classes: usize,
        node_classes: Vec<usize>,
        node_costs: Vec<f64>,
        node_children: Vec<Vec<usize>>,
        node_refs: Vec<Vec<usize>>,
        roots: Vec<usize>,
        max_exact_nodes: usize,
        max_expansions: usize,
        class_bytes: Option<Vec<f64>>,
        max_peak_memory_bytes: Option<f64>,
    ) -> PyResult<PyDagSolution> {
        let solution = solve_dag_py(
            py,
            num_classes,
            node_classes,
            node_costs,
            node_children,
            node_refs,
            roots,
            max_exact_nodes,
            max_expansions,
            class_bytes,
            max_peak_memory_bytes,
        )?;
        Ok((
            solution.selection,
            solution.mode.name().to_string(),
            solution.exact,
            solution.total,
            solution.bound,
            solution.greedy_total,
            solution.expansions,
        ))
    }

    /// Solve a single-payment DAG extraction problem with optional peak live
    /// activation memory bounding, also returning `(peak_memory_bytes, feasible)`.
    #[pyfunction]
    #[pyo3(signature = (num_classes, node_classes, node_costs, node_children, node_refs, roots, max_exact_nodes, max_expansions, class_bytes=None, max_peak_memory_bytes=None))]
    #[allow(clippy::too_many_arguments)]
    fn extract_dag_bounded(
        py: Python<'_>,
        num_classes: usize,
        node_classes: Vec<usize>,
        node_costs: Vec<f64>,
        node_children: Vec<Vec<usize>>,
        node_refs: Vec<Vec<usize>>,
        roots: Vec<usize>,
        max_exact_nodes: usize,
        max_expansions: usize,
        class_bytes: Option<Vec<f64>>,
        max_peak_memory_bytes: Option<f64>,
    ) -> PyResult<PyBoundedDagSolution> {
        let solution = solve_dag_py(
            py,
            num_classes,
            node_classes,
            node_costs,
            node_children,
            node_refs,
            roots,
            max_exact_nodes,
            max_expansions,
            class_bytes,
            max_peak_memory_bytes,
        )?;
        Ok((
            solution.selection,
            solution.mode.name().to_string(),
            solution.exact,
            solution.total,
            solution.bound,
            solution.greedy_total,
            solution.expansions,
            solution.peak_memory_bytes,
            solution.feasible,
        ))
    }

    /// Message prefix marking a pricing decline: the bridge catches exactly
    /// this prefix and re-prices the island with the Python cost function.
    /// Descriptor-shape errors use a different message and propagate.
    const PRICING_FALLBACK_PREFIX: &str = "native pricing fallback: ";

    fn cost_dim_from_python(value: &Bound<'_, PyAny>) -> PyResult<CostDim> {
        let tuple = value.downcast::<PyTuple>().map_err(|_| {
            PyValueError::new_err("price_enodes dimension descriptor must be a tuple")
        })?;
        let tag: i64 = tuple.get_item(0)?.extract()?;
        match tag {
            0 => Ok(CostDim::Int(tuple.get_item(1)?.extract()?)),
            1 => Ok(CostDim::Symbol(tuple.get_item(1)?.extract()?)),
            2 => Ok(CostDim::Mono {
                coeff: tuple.get_item(1)?.extract()?,
                factors: tuple.get_item(2)?.extract()?,
            }),
            3 => Ok(CostDim::Default),
            other => Err(PyValueError::new_err(format!(
                "price_enodes unknown dimension tag {other}"
            ))),
        }
    }

    fn cost_attr_from_python(value: &Bound<'_, PyAny>) -> PyResult<Attr> {
        let tuple = value.downcast::<PyTuple>().map_err(|_| {
            PyValueError::new_err("price_enodes attribute descriptor must be a tuple")
        })?;
        let tag: i64 = tuple.get_item(0)?.extract()?;
        match tag {
            0 => Ok(Attr::Int(tuple.get_item(1)?.extract()?)),
            1 => Ok(Attr::Str(tuple.get_item(1)?.extract()?)),
            2 => Ok(Attr::float(tuple.get_item(1)?.extract()?)),
            3 => {
                let mut items = Vec::new();
                for item in tuple.get_item(1)?.try_iter()? {
                    items.push(cost_attr_from_python(&item?)?);
                }
                Ok(Attr::Tuple(items))
            }
            4 => Ok(Attr::Other(tuple.get_item(1)?.extract()?)),
            other => Err(PyValueError::new_err(format!(
                "price_enodes unknown attribute tag {other}"
            ))),
        }
    }

    fn cost_class_from_python(value: &Bound<'_, PyAny>) -> PyResult<CostClass> {
        let tuple = value
            .downcast::<PyTuple>()
            .map_err(|_| PyValueError::new_err("price_enodes class descriptor must be a tuple"))?;
        let shape_value = tuple.get_item(0)?;
        let shape = if shape_value.is_none() {
            None
        } else {
            let mut dims = Vec::new();
            for item in shape_value.try_iter()? {
                dims.push(cost_dim_from_python(&item?)?);
            }
            Some(dims)
        };
        let dtype_value = tuple.get_item(1)?;
        // MKT-1382 summary fields ride at positions 4/5; legacy descriptors
        // stop at position 3 and price with no epilogue eligibility.
        let candidate_ops: Vec<String> = if tuple.len() > 4 {
            tuple.get_item(4)?.extract()?
        } else {
            Vec::new()
        };
        let consumer_owners: usize = if tuple.len() > 5 {
            tuple.get_item(5)?.extract()?
        } else {
            0
        };
        Ok(CostClass {
            shape,
            dtype_tag: if dtype_value.is_none() {
                None
            } else {
                Some(dtype_value.extract()?)
            },
            dtype_known: tuple.get_item(2)?.extract()?,
            is_const: tuple.get_item(3)?.extract()?,
            candidate_ops,
            consumer_owners,
        })
    }

    /// Price candidate e-nodes with the native standard cost model.
    ///
    /// Descriptors are the bridge's tagged encodings (see `cost.rs`):
    /// `classes` holds `(shape, dtype_tag, dtype_known, is_const)` tuples,
    /// `nodes` holds `(op, arg class indices, attrs)` tuples, and
    /// `bindings` holds `(name, value)` symbol pairs. Any input the native
    /// pricing declines raises `ValueError` with the
    /// [`PRICING_FALLBACK_PREFIX`] so the bridge re-prices in Python.
    #[allow(clippy::too_many_arguments)]
    fn decode_cost_inputs(
        classes: &Bound<'_, PyAny>,
        nodes: &Bound<'_, PyAny>,
        bindings: &Bound<'_, PyAny>,
        work_scale: f64,
        op_tiebreak: f64,
        const_op_cost: f64,
        epilogue_producers: Option<Vec<String>>,
        epilogue_consumers: Option<Vec<String>>,
        epilogue_rebate_copies: Option<f64>,
        reformat_producers: Option<Vec<String>>,
        reformat_consumers: Option<Vec<String>>,
        reformat_edge_copies: Option<f64>,
    ) -> PyResult<(Vec<CostClass>, Vec<CostNode>, CostContext)> {
        let mut decoded_classes = Vec::new();
        for item in classes.try_iter()? {
            decoded_classes.push(cost_class_from_python(&item?)?);
        }
        let mut decoded_nodes = Vec::new();
        for item in nodes.try_iter()? {
            let item = item?;
            let tuple = item.downcast::<PyTuple>().map_err(|_| {
                PyValueError::new_err("price_enodes node descriptor must be a tuple")
            })?;
            let op: String = tuple.get_item(0)?.extract()?;
            let args: Vec<usize> = tuple.get_item(1)?.extract()?;
            let mut attrs = Vec::new();
            for attr in tuple.get_item(2)?.try_iter()? {
                attrs.push(cost_attr_from_python(&attr?)?);
            }
            decoded_nodes.push(CostNode { op, args, attrs });
        }
        let decoded_bindings: Vec<(String, i64)> = bindings.extract()?;
        let context = CostContext::new(decoded_bindings, work_scale, op_tiebreak, const_op_cost)
            .with_fusion(
                epilogue_producers.unwrap_or_default(),
                epilogue_consumers.unwrap_or_default(),
                epilogue_rebate_copies.unwrap_or(0.0),
                reformat_producers.unwrap_or_default(),
                reformat_consumers.unwrap_or_default(),
                reformat_edge_copies.unwrap_or(0.0),
            );
        Ok((decoded_classes, decoded_nodes, context))
    }

    #[pyfunction]
    #[pyo3(signature = (classes, nodes, bindings, work_scale, op_tiebreak, const_op_cost, epilogue_producers=None, epilogue_consumers=None, epilogue_rebate_copies=None, reformat_producers=None, reformat_consumers=None, reformat_edge_copies=None))]
    #[allow(clippy::too_many_arguments)]
    fn price_enodes(
        py: Python<'_>,
        classes: &Bound<'_, PyAny>,
        nodes: &Bound<'_, PyAny>,
        bindings: &Bound<'_, PyAny>,
        work_scale: f64,
        op_tiebreak: f64,
        const_op_cost: f64,
        epilogue_producers: Option<Vec<String>>,
        epilogue_consumers: Option<Vec<String>>,
        epilogue_rebate_copies: Option<f64>,
        reformat_producers: Option<Vec<String>>,
        reformat_consumers: Option<Vec<String>>,
        reformat_edge_copies: Option<f64>,
    ) -> PyResult<Vec<f64>> {
        let (decoded_classes, decoded_nodes, context) = decode_cost_inputs(
            classes,
            nodes,
            bindings,
            work_scale,
            op_tiebreak,
            const_op_cost,
            epilogue_producers,
            epilogue_consumers,
            epilogue_rebate_copies,
            reformat_producers,
            reformat_consumers,
            reformat_edge_copies,
        )?;
        // Pricing never calls back into Python, so release the GIL.
        let priced = py.allow_threads(move || {
            crate::cost::price_nodes(&decoded_nodes, &decoded_classes, &context)
        });
        priced.map_err(|reason| PyValueError::new_err(format!("{PRICING_FALLBACK_PREFIX}{reason}")))
    }

    /// 5-axis Python cost vector tuple (MKT-1807).
    type PyCostVec = (f64, f64, f64, f64, f64);

    /// Price candidate e-nodes onto 5-axis CostVec tuples (MKT-1807).
    #[pyfunction]
    #[pyo3(signature = (classes, nodes, bindings, work_scale, op_tiebreak, const_op_cost, epilogue_producers=None, epilogue_consumers=None, epilogue_rebate_copies=None, reformat_producers=None, reformat_consumers=None, reformat_edge_copies=None))]
    #[allow(clippy::too_many_arguments)]
    fn price_enodes_vec(
        py: Python<'_>,
        classes: &Bound<'_, PyAny>,
        nodes: &Bound<'_, PyAny>,
        bindings: &Bound<'_, PyAny>,
        work_scale: f64,
        op_tiebreak: f64,
        const_op_cost: f64,
        epilogue_producers: Option<Vec<String>>,
        epilogue_consumers: Option<Vec<String>>,
        epilogue_rebate_copies: Option<f64>,
        reformat_producers: Option<Vec<String>>,
        reformat_consumers: Option<Vec<String>>,
        reformat_edge_copies: Option<f64>,
    ) -> PyResult<Vec<PyCostVec>> {
        let (decoded_classes, decoded_nodes, context) = decode_cost_inputs(
            classes,
            nodes,
            bindings,
            work_scale,
            op_tiebreak,
            const_op_cost,
            epilogue_producers,
            epilogue_consumers,
            epilogue_rebate_copies,
            reformat_producers,
            reformat_consumers,
            reformat_edge_copies,
        )?;
        let priced = py.allow_threads(move || {
            crate::cost::price_nodes_vec(&decoded_nodes, &decoded_classes, &context)
        });
        priced
            .map(|vecs| {
                vecs.into_iter()
                    .map(|v| {
                        (
                            v.flops,
                            v.mem_bytes,
                            v.op_launches,
                            v.layout_copies,
                            v.peak_live_bytes,
                        )
                    })
                    .collect()
            })
            .map_err(|reason| PyValueError::new_err(format!("{PRICING_FALLBACK_PREFIX}{reason}")))
    }

    /// Python-facing Pareto candidate: `(selection, cost_vec, exact, expansions)`.
    type PyParetoCandidate = (Vec<Option<usize>>, PyCostVec, bool, usize);
    type NodeOpAttrs = (String, Vec<Attr>);

    fn decode_node_ops(
        node_ops: Option<&Bound<'_, PyAny>>,
        expected_len: usize,
    ) -> PyResult<Option<Vec<NodeOpAttrs>>> {
        let Some(raw_ops) = node_ops else {
            return Ok(None);
        };
        let mut decoded = Vec::with_capacity(expected_len);
        for item in raw_ops.try_iter()? {
            let item = item?;
            let (op, raw_attrs): (String, Bound<'_, PyAny>) = item.extract()?;
            let mut attrs = Vec::new();
            for a in raw_attrs.try_iter()? {
                attrs.push(attr_from_python(&a?)?);
            }
            decoded.push((op, attrs));
        }
        if decoded.len() != expected_len {
            return Err(PyValueError::new_err(
                "node_ops length must match node_classes length",
            ));
        }
        Ok(Some(decoded))
    }

    fn validate_baseline_selection(
        baseline_selection: Option<&[Option<usize>]>,
        num_classes: usize,
        node_classes: &[usize],
        arg_name: &str,
    ) -> PyResult<()> {
        let Some(base) = baseline_selection else {
            return Ok(());
        };
        if base.len() != num_classes {
            return Err(PyValueError::new_err(format!(
                "{arg_name} length must match num_classes"
            )));
        }
        for (c, opt) in base.iter().enumerate() {
            if let Some(idx) = *opt {
                if idx >= node_classes.len() || node_classes[idx] != c {
                    return Err(PyValueError::new_err(format!(
                        "{arg_name} contains invalid node index"
                    )));
                }
            }
        }
        Ok(())
    }

    /// Compute canonical structural hash of a selected DAG (MKT-1809).
    #[pyfunction]
    #[pyo3(signature = (num_classes, node_classes, node_children, node_refs, roots, selection, node_ops=None))]
    fn canonical_dag_hash(
        num_classes: usize,
        node_classes: Vec<usize>,
        node_children: Vec<Vec<usize>>,
        node_refs: Vec<Vec<usize>>,
        roots: Vec<usize>,
        selection: Vec<Option<usize>>,
        node_ops: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<u64> {
        let count = node_classes.len();
        validate_baseline_selection(Some(&selection), num_classes, &node_classes, "selection")?;
        let zero_costs = vec![0.0_f64; count];
        let island = build_island_from_py(
            num_classes,
            &node_classes,
            &zero_costs,
            &node_children,
            &node_refs,
            &roots,
            None,
        )?;
        let decoded_ops = decode_node_ops(node_ops, count)?;
        Ok(crate::extract_dag::canonical_dag_hash(
            &island,
            &selection,
            decoded_ops.as_deref(),
        ))
    }

    /// Extract up to `max_k` Pareto-undominated acyclic DAGs under 5-axis CostVec (MKT-1808, MKT-1809).
    #[pyfunction]
    #[pyo3(signature = (num_classes, node_classes, node_costs, node_children, node_refs, roots, max_k, max_expansions, class_bytes=None, baseline_selection=None, node_ops=None, num_threads=None))]
    #[allow(clippy::too_many_arguments)]
    fn extract_pareto_k(
        py: Python<'_>,
        num_classes: usize,
        node_classes: Vec<usize>,
        node_costs: Vec<PyCostVec>,
        node_children: Vec<Vec<usize>>,
        node_refs: Vec<Vec<usize>>,
        roots: Vec<usize>,
        max_k: usize,
        max_expansions: usize,
        class_bytes: Option<Vec<f64>>,
        baseline_selection: Option<Vec<Option<usize>>>,
        node_ops: Option<&Bound<'_, PyAny>>,
        num_threads: Option<usize>,
    ) -> PyResult<Vec<PyParetoCandidate>> {
        let count = node_classes.len();
        if node_costs.len() != count {
            return Err(PyValueError::new_err(
                "extract_pareto_k island arrays must have equal length",
            ));
        }
        validate_baseline_selection(
            baseline_selection.as_deref(),
            num_classes,
            &node_classes,
            "baseline_selection",
        )?;
        let decoded_ops = decode_node_ops(node_ops, count)?;
        let zero_costs = vec![0.0_f64; count];
        let island = build_island_from_py(
            num_classes,
            &node_classes,
            &zero_costs,
            &node_children,
            &node_refs,
            &roots,
            class_bytes,
        )?;
        let mut cost_vecs: Vec<CostVec> = Vec::with_capacity(node_costs.len());
        for (flops, mem_bytes, op_launches, layout_copies, peak_live_bytes) in node_costs {
            if [
                flops,
                mem_bytes,
                op_launches,
                layout_copies,
                peak_live_bytes,
            ]
            .into_iter()
            .any(|v| v.is_nan() || v < 0.0)
            {
                return Err(PyValueError::new_err(
                    "node_costs entries must be non-NaN and non-negative",
                ));
            }
            cost_vecs.push(CostVec::new(
                flops,
                mem_bytes,
                op_launches,
                layout_copies,
                peak_live_bytes,
            ));
        }
        let threads = crate::parallel::resolve_num_threads(num_threads);
        let frontier = py.allow_threads(move || {
            crate::extract_dag::extract_pareto_k_with_threads(
                &island,
                &cost_vecs,
                max_k,
                max_expansions,
                baseline_selection.as_deref(),
                decoded_ops.as_deref(),
                threads,
            )
        });
        Ok(frontier
            .into_iter()
            .map(|cand| {
                (
                    cand.selection,
                    (
                        cand.cost_vec.flops,
                        cand.cost_vec.mem_bytes,
                        cand.cost_vec.op_launches,
                        cand.cost_vec.layout_copies,
                        cand.cost_vec.peak_live_bytes,
                    ),
                    cand.exact,
                    cand.expansions,
                )
            })
            .collect())
    }

    /// Return the default worker thread count for parallel Rust e-graph phases.
    #[pyfunction]
    fn default_num_threads() -> usize {
        crate::parallel::resolve_num_threads(None)
    }

    /// Python extension module entry point.
    #[pymodule]
    fn _egraph_rs(module: &Bound<'_, PyModule>) -> PyResult<()> {
        module.add_class::<RustEGraph>()?;
        module.add_function(wrap_pyfunction!(extract_dag, module)?)?;
        module.add_function(wrap_pyfunction!(extract_dag_bounded, module)?)?;
        module.add_function(wrap_pyfunction!(extract_pareto_k, module)?)?;
        module.add_function(wrap_pyfunction!(canonical_dag_hash, module)?)?;
        module.add_function(wrap_pyfunction!(price_enodes, module)?)?;
        module.add_function(wrap_pyfunction!(price_enodes_vec, module)?)?;
        module.add_function(wrap_pyfunction!(default_num_threads, module)?)?;
        module.add("__version__", env!("CARGO_PKG_VERSION"))?;
        Ok(())
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use pyo3::types::{PyDict, PyList, PyModule, PyNone, PyTuple};
        use std::ffi::CString;

        fn with_py<F, R>(f: F) -> R
        where
            F: FnOnce(Python<'_>) -> R,
        {
            pyo3::prepare_freethreaded_python();
            Python::with_gil(f)
        }

        #[test]
        fn attr_and_dim_roundtrips_cover_all_variants() {
            with_py(|py| {
                let list = PyList::new(
                    py,
                    [
                        "hello".into_py_any(py).unwrap(),
                        42i64.into_py_any(py).unwrap(),
                        3.5f64.into_py_any(py).unwrap(),
                        PyNone::get(py).into_py_any(py).unwrap(),
                        PyDict::new(py).into_py_any(py).unwrap(),
                    ],
                )
                .unwrap();
                let tuple = PyTuple::new(
                    py,
                    [
                        "nested".into_py_any(py).unwrap(),
                        list.into_py_any(py).unwrap(),
                    ],
                )
                .unwrap();

                let converted = attr_from_python(tuple.as_any()).unwrap();
                assert_eq!(
                    converted,
                    Attr::Tuple(vec![
                        Attr::Str("nested".to_string()),
                        Attr::Tuple(vec![
                            Attr::Str("hello".to_string()),
                            Attr::Int(42),
                            Attr::float(3.5),
                            Attr::Other(String::new()),
                            Attr::Other("{}".to_string()),
                        ]),
                    ])
                );

                let py_obj = attr_to_python(py, &converted).unwrap();
                let bound = py_obj.bind(py);
                let back_tuple = bound.downcast::<PyTuple>().unwrap();
                assert_eq!(back_tuple.len(), 2);
                assert_eq!(
                    back_tuple.get_item(0).unwrap().extract::<String>().unwrap(),
                    "nested"
                );
                let inner_item = back_tuple.get_item(1).unwrap();
                let inner = inner_item.downcast::<PyTuple>().unwrap();
                assert_eq!(
                    inner.get_item(0).unwrap().extract::<String>().unwrap(),
                    "hello"
                );
                assert_eq!(inner.get_item(1).unwrap().extract::<i64>().unwrap(), 42);
                assert_eq!(inner.get_item(2).unwrap().extract::<f64>().unwrap(), 3.5);
                assert_eq!(inner.get_item(3).unwrap().extract::<String>().unwrap(), "");
                assert_eq!(
                    inner.get_item(4).unwrap().extract::<String>().unwrap(),
                    "{}"
                );

                let dims_py = PyList::new(
                    py,
                    [8i64.into_py_any(py).unwrap(), "B".into_py_any(py).unwrap()],
                )
                .unwrap();
                let dims = dims_from_python(dims_py.as_any()).unwrap();
                assert_eq!(dims, vec![Dim::Int(8), Dim::Other("B".to_string())]);

                assert!(shape_to_python(py, &None).unwrap().is_none());
                let shape_obj = shape_to_python(py, &Some(dims)).unwrap().unwrap();
                let shape_list = shape_obj.bind(py).downcast::<PyList>().unwrap();
                assert_eq!(shape_list.get_item(0).unwrap().extract::<i64>().unwrap(), 8);
                assert_eq!(
                    shape_list.get_item(1).unwrap().extract::<String>().unwrap(),
                    "B"
                );
            });
        }

        #[test]
        fn rust_egraph_core_methods_and_validation() {
            with_py(|py| {
                let mut eg = RustEGraph::new();
                let empty_attrs = PyTuple::empty(py);
                let shape = PyList::new(py, [2i64, 4i64]).unwrap();

                let x = eg
                    .add(
                        "input",
                        vec![],
                        empty_attrs.as_any(),
                        Some(shape.as_any()),
                        Some("float32".to_string()),
                        false,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        0,
                        None,
                    )
                    .unwrap();

                let c_attrs = PyTuple::new(py, ["tag"]).unwrap();
                let c = eg
                    .add(
                        "const",
                        vec![],
                        c_attrs.as_any(),
                        None,
                        Some("float32".to_string()),
                        true,
                        Some(1.0),
                        Some(1.0),
                        Some(1.0),
                        Some(false),
                        Some("conflict_a".to_string()),
                        Some(-1.0),
                        Some(1.0),
                        None,
                        0,
                        None,
                    )
                    .unwrap();

                let bare = eg
                    .add(
                        "neg",
                        vec![x],
                        empty_attrs.as_any(),
                        None,
                        None,
                        false,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        0,
                        None,
                    )
                    .unwrap();

                assert_eq!(eg.find(x).unwrap(), x);
                assert_eq!(eg.canonical(c).unwrap(), c);
                assert!(eg.find(999).is_err());
                assert!(eg.canonical(999).is_err());
                assert!(eg.merge(999, x).is_err());
                assert!(eg.merge(x, 999).is_err());

                let merged = eg.merge(x, bare).unwrap();
                assert_eq!(eg.find(x).unwrap(), merged);
                eg.rebuild();

                assert_eq!(eg.num_nodes(), 3);
                assert_eq!(eg.num_classes(), 2);
                assert_eq!(eg.class_ids().len(), 2);

                let (m_shape, m_dtype, m_const, m_val, b_max, b_min, b_zero, m_conf, iv_lo, iv_hi) =
                    eg.class_meta(py, c).unwrap();
                assert!(m_shape.is_none());
                assert_eq!(m_dtype.as_deref(), Some("float32"));
                assert!(m_const);
                assert_eq!(m_val, Some(1.0));
                assert_eq!(b_max, Some(1.0));
                assert_eq!(b_min, Some(1.0));
                assert_eq!(b_zero, Some(false));
                assert_eq!(m_conf.as_deref(), Some("conflict_a"));
                assert_eq!((iv_lo, iv_hi), (Some(-1.0), Some(1.0)));

                let (_, _, _, _, b_max2, b_min2, b_zero2, _, _, _) = eg.class_meta(py, x).unwrap();
                assert_eq!((b_max2, b_min2, b_zero2), (None, None, None));
                assert!(eg.class_meta(py, 999).is_err());

                let snap = eg.snapshot(py).unwrap();
                assert_eq!(snap.len(), 2);

                let nodes = eg.class_nodes(py, c).unwrap();
                assert_eq!(nodes.len(), 1);
                assert_eq!(nodes[0].0, "const");
                assert!(eg.class_nodes(py, 999).is_err());

                // slot_map: None when no layout/shape, Some when layout node exists.
                let no_shape = eg
                    .add(
                        "opaque",
                        vec![],
                        empty_attrs.as_any(),
                        None,
                        None,
                        false,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        0,
                        None,
                    )
                    .unwrap();
                assert!(eg.slot_map(py, no_shape).unwrap().is_none());
                assert!(eg.slot_map(py, 999).is_err());
                let sm = eg.slot_map(py, x).unwrap();
                assert!(sm.is_some());
                let (base_cid, sm_attrs) = sm.unwrap();
                assert_eq!(base_cid, eg.find(x).unwrap());
                assert_eq!(sm_attrs.len(), 4);
            });
        }

        #[test]
        fn rust_egraph_ematch_saturate_and_rule_names() {
            with_py(|py| {
                let mut eg = RustEGraph::new();
                let empty_attrs = PyTuple::empty(py);
                let x = eg
                    .add(
                        "input",
                        vec![],
                        empty_attrs.as_any(),
                        None,
                        None,
                        false,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        0,
                        None,
                    )
                    .unwrap();
                let neg = eg
                    .add(
                        "neg",
                        vec![x],
                        empty_attrs.as_any(),
                        None,
                        None,
                        false,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        0,
                        None,
                    )
                    .unwrap();
                let dneg = eg
                    .add(
                        "neg",
                        vec![neg],
                        empty_attrs.as_any(),
                        None,
                        None,
                        false,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        0,
                        None,
                    )
                    .unwrap();
                let contig = eg
                    .add(
                        "contiguous",
                        vec![x],
                        empty_attrs.as_any(),
                        None,
                        None,
                        false,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        0,
                        None,
                    )
                    .unwrap();

                let code = CString::new(
                    "class Var:\n    def __init__(self, name): self.name = name\nclass Op:\n    def __init__(self, op, args): self.op = op; self.args = args\npat_ok = Op('neg', [Var('x')])\npat_bad = Op('neg', [object()])\npat_none = object()\n",
                )
                .unwrap();
                let module = PyModule::from_code(py, &code, c"pat_mod.py", c"pat_mod").unwrap();
                let pat_ok = module.getattr("pat_ok").unwrap();
                let pat_bad = module.getattr("pat_bad").unwrap();
                let pat_none = module.getattr("pat_none").unwrap();

                let matches = eg.ematch(&pat_ok).unwrap();
                assert_eq!(matches.len(), 2);
                assert!(matches
                    .iter()
                    .any(|(cid, s)| *cid == neg && s.get("x") == Some(&x)));

                assert!(eg.ematch(&pat_bad).unwrap().is_empty());
                assert!(eg.ematch(&pat_none).unwrap().is_empty());

                assert!(eg.ematch_rule("unknown_rule_xyz").is_err());
                let rule_names = RustEGraph::standard_rule_names();
                assert!(rule_names.contains(&"double_neg".to_string()));
                let dneg_matches = eg.ematch_rule("double_neg").unwrap();
                assert_eq!(dneg_matches.len(), 1);
                assert_eq!(dneg_matches[0].0, dneg);
                assert_eq!(dneg_matches[0].1.get("x"), Some(&x));

                let sdpa_names = RustEGraph::sdpa_head_rule_names();
                assert!(!sdpa_names.is_empty());

                let step_fired = eg.saturate_step(py, vec!["double_neg".to_string()], 1000, None);
                assert_eq!(step_fired, Some(vec!["double_neg".to_string()]));
                assert_eq!(eg.find(dneg).unwrap(), eg.find(x).unwrap());

                let fired =
                    eg.saturate(py, vec!["redundant_contiguous".to_string()], 4, 1000, None);
                assert_eq!(fired, vec!["redundant_contiguous".to_string()]);
                assert_eq!(eg.find(contig).unwrap(), eg.find(x).unwrap());

                assert_eq!(RustEGraph::classify_rule_tier("double_neg"), "tier1");
                assert_eq!(
                    RustEGraph::classify_rule_tier("matmul_assoc_right"),
                    "tier2"
                );
                let t1 = RustEGraph::tier1_rule_names();
                let t2 = RustEGraph::tier2_rule_names();
                assert_eq!(t1.len() + t2.len(), rule_names.len());
                assert!(t1.contains(&"double_neg".to_string()));
                assert!(t2.contains(&"matmul_assoc_right".to_string()));

                let mut strat_eg = RustEGraph::new();
                let sx_attrs = PyTuple::new(py, ["sx"]).unwrap();
                let sx = strat_eg
                    .add(
                        "leaf",
                        vec![],
                        sx_attrs.as_any(),
                        None,
                        None,
                        false,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        0,
                        None,
                    )
                    .unwrap();
                let sneg = strat_eg
                    .add(
                        "neg",
                        vec![sx],
                        empty_attrs.as_any(),
                        None,
                        None,
                        false,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        0,
                        None,
                    )
                    .unwrap();
                let sdneg = strat_eg
                    .add(
                        "neg",
                        vec![sneg],
                        empty_attrs.as_any(),
                        None,
                        None,
                        false,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        0,
                        None,
                    )
                    .unwrap();
                let strat_fired = strat_eg.saturate_stratified(
                    py,
                    vec![
                        "transpose_matmul_duality".to_string(),
                        "double_neg".to_string(),
                    ],
                    4,
                    1000,
                    4,
                    1000,
                    None,
                );
                assert_eq!(strat_fired, vec!["double_neg".to_string()]);
                assert_eq!(strat_eg.find(sdneg).unwrap(), strat_eg.find(sx).unwrap());
            });
        }

        #[test]
        fn extract_dag_validation_and_solution() {
            with_py(|py| {
                // Valid 2-node island.
                let (sel, mode, exact, total, _bound, _greedy, _exp) = extract_dag(
                    py,
                    2,
                    vec![0, 1],
                    vec![1.0, 2.0],
                    vec![vec![], vec![0]],
                    vec![vec![], vec![0]],
                    vec![1],
                    64,
                    1000,
                    None,
                    None,
                )
                .unwrap();
                assert_eq!(sel, vec![Some(0), Some(1)]);
                assert!(!mode.is_empty());
                assert!(exact);
                assert!((total - 3.0).abs() < 1e-9);

                // Mismatched lengths.
                assert!(extract_dag(
                    py,
                    1,
                    vec![0],
                    vec![],
                    vec![vec![]],
                    vec![vec![]],
                    vec![0],
                    10,
                    10,
                    None,
                    None,
                )
                .is_err());

                // Out-of-range node class.
                assert!(extract_dag(
                    py,
                    1,
                    vec![2],
                    vec![1.0],
                    vec![vec![]],
                    vec![vec![]],
                    vec![0],
                    10,
                    10,
                    None,
                    None,
                )
                .is_err());

                // Out-of-range child.
                assert!(extract_dag(
                    py,
                    1,
                    vec![0],
                    vec![1.0],
                    vec![vec![5]],
                    vec![vec![5]],
                    vec![0],
                    10,
                    10,
                    None,
                    None,
                )
                .is_err());

                // Out-of-range root.
                assert!(extract_dag(
                    py,
                    1,
                    vec![0],
                    vec![1.0],
                    vec![vec![]],
                    vec![vec![]],
                    vec![3],
                    10,
                    10,
                    None,
                    None,
                )
                .is_err());
            });
        }

        #[test]
        fn price_enodes_decoders_and_fallback() {
            with_py(|py| {
                // Direct decoder error coverage.
                assert!(cost_dim_from_python(py.None().bind(py)).is_err());
                let bad_dim = PyTuple::new(py, [99i64]).unwrap();
                assert!(cost_dim_from_python(bad_dim.as_any()).is_err());

                assert!(cost_attr_from_python(py.None().bind(py)).is_err());
                let bad_attr = PyTuple::new(py, [99i64]).unwrap();
                assert!(cost_attr_from_python(bad_attr.as_any()).is_err());

                assert!(cost_class_from_python(py.None().bind(py)).is_err());

                // Build classes covering all dim tags (0=Int, 1=Symbol, 2=Mono, 3=Default)
                // and both legacy 4-tuple and extended 6-tuple.
                let dim_int = PyTuple::new(py, [0i64, 4i64]).unwrap();
                let dim_sym = PyTuple::new(
                    py,
                    [1i64.into_py_any(py).unwrap(), "N".into_py_any(py).unwrap()],
                )
                .unwrap();
                let dim_mono = PyTuple::new(
                    py,
                    [
                        2i64.into_py_any(py).unwrap(),
                        1i64.into_py_any(py).unwrap(),
                        PyList::new(
                            py,
                            [PyTuple::new(
                                py,
                                ["B".into_py_any(py).unwrap(), 1i64.into_py_any(py).unwrap()],
                            )
                            .unwrap()],
                        )
                        .unwrap()
                        .into_py_any(py)
                        .unwrap(),
                    ],
                )
                .unwrap();
                let dim_def = PyTuple::new(py, [3i64]).unwrap();

                // Verify direct cost_dim_from_python on all 4 tags.
                assert!(matches!(
                    cost_dim_from_python(dim_int.as_any()).unwrap(),
                    CostDim::Int(4)
                ));
                assert!(matches!(
                    cost_dim_from_python(dim_sym.as_any()).unwrap(),
                    CostDim::Symbol(_)
                ));
                assert!(matches!(
                    cost_dim_from_python(dim_mono.as_any()).unwrap(),
                    CostDim::Mono { .. }
                ));
                assert!(matches!(
                    cost_dim_from_python(dim_def.as_any()).unwrap(),
                    CostDim::Default
                ));

                // Verify direct cost_attr_from_python on all 5 tags (0..=4).
                let a0 = PyTuple::new(py, [0i64, 1i64]).unwrap();
                let a1 = PyTuple::new(
                    py,
                    [1i64.into_py_any(py).unwrap(), "s".into_py_any(py).unwrap()],
                )
                .unwrap();
                let a2 = PyTuple::new(
                    py,
                    [
                        2i64.into_py_any(py).unwrap(),
                        1.5f64.into_py_any(py).unwrap(),
                    ],
                )
                .unwrap();
                let a3 = PyTuple::new(
                    py,
                    [
                        3i64.into_py_any(py).unwrap(),
                        PyList::new(py, [&a0]).unwrap().into_py_any(py).unwrap(),
                    ],
                )
                .unwrap();
                let a4 = PyTuple::new(
                    py,
                    [
                        4i64.into_py_any(py).unwrap(),
                        "other".into_py_any(py).unwrap(),
                    ],
                )
                .unwrap();
                assert_eq!(cost_attr_from_python(a0.as_any()).unwrap(), Attr::Int(1));
                assert_eq!(
                    cost_attr_from_python(a1.as_any()).unwrap(),
                    Attr::Str("s".to_string())
                );
                assert_eq!(
                    cost_attr_from_python(a2.as_any()).unwrap(),
                    Attr::float(1.5)
                );
                assert_eq!(
                    cost_attr_from_python(a3.as_any()).unwrap(),
                    Attr::Tuple(vec![Attr::Int(1)])
                );
                assert_eq!(
                    cost_attr_from_python(a4.as_any()).unwrap(),
                    Attr::Other("other".to_string())
                );

                // Classes: 0 is 6-tuple with concrete shape & dtype; 1 is 4-tuple with None shape/dtype.
                let shape0 = PyList::new(py, [&dim_int, &dim_int]).unwrap();
                let cls0 = PyTuple::new(
                    py,
                    [
                        shape0.into_py_any(py).unwrap(),
                        "float32".into_py_any(py).unwrap(),
                        true.into_py_any(py).unwrap(),
                        false.into_py_any(py).unwrap(),
                        PyList::new(py, ["input"]).unwrap().into_py_any(py).unwrap(),
                        1usize.into_py_any(py).unwrap(),
                    ],
                )
                .unwrap();
                let cls1 = PyTuple::new(
                    py,
                    [
                        py.None(),
                        py.None(),
                        false.into_py_any(py).unwrap(),
                        false.into_py_any(py).unwrap(),
                    ],
                )
                .unwrap();
                let classes = PyList::new(py, [&cls0, &cls1]).unwrap();

                let node0 = PyTuple::new(
                    py,
                    [
                        "input".into_py_any(py).unwrap(),
                        PyList::empty(py).into_py_any(py).unwrap(),
                        PyList::new(py, [&a0]).unwrap().into_py_any(py).unwrap(),
                    ],
                )
                .unwrap();
                let nodes = PyList::new(py, [&node0]).unwrap();
                let bindings = PyList::new(
                    py,
                    [PyTuple::new(
                        py,
                        ["N".into_py_any(py).unwrap(), 4i64.into_py_any(py).unwrap()],
                    )
                    .unwrap()],
                )
                .unwrap();

                let costs = price_enodes(
                    py,
                    classes.as_any(),
                    nodes.as_any(),
                    bindings.as_any(),
                    1.0,
                    0.0,
                    0.0,
                    Some(vec![]),
                    Some(vec![]),
                    Some(0.0),
                    Some(vec![]),
                    Some(vec![]),
                    Some(0.0),
                )
                .unwrap();
                assert_eq!(costs.len(), 1);

                // Non-tuple node descriptor triggers error.
                let bad_nodes = PyList::new(py, [py.None()]).unwrap();
                assert!(price_enodes(
                    py,
                    classes.as_any(),
                    bad_nodes.as_any(),
                    bindings.as_any(),
                    1.0,
                    0.0,
                    0.0,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                )
                .is_err());

                // Arity-mismatched matmul triggers native pricing fallback prefix.
                let fallback_node = PyTuple::new(
                    py,
                    [
                        "matmul".into_py_any(py).unwrap(),
                        PyList::new(py, [0usize]).unwrap().into_py_any(py).unwrap(),
                        PyList::empty(py).into_py_any(py).unwrap(),
                    ],
                )
                .unwrap();
                let fallback_nodes = PyList::new(py, [&fallback_node]).unwrap();
                let err = price_enodes(
                    py,
                    classes.as_any(),
                    fallback_nodes.as_any(),
                    bindings.as_any(),
                    1.0,
                    0.0,
                    0.0,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                )
                .unwrap_err();
                assert!(err.to_string().contains(PRICING_FALLBACK_PREFIX));
            });
        }

        #[test]
        fn pymodule_registers_expected_symbols() {
            with_py(|py| {
                let module = PyModule::new(py, "_egraph_rs").unwrap();
                _egraph_rs(&module).unwrap();
                assert!(module.hasattr("RustEGraph").unwrap());
                assert!(module.hasattr("extract_dag").unwrap());
                assert!(module.hasattr("price_enodes").unwrap());
                assert_eq!(
                    module
                        .getattr("__version__")
                        .unwrap()
                        .extract::<String>()
                        .unwrap(),
                    env!("CARGO_PKG_VERSION")
                );
            });
        }

        #[test]
        fn extract_best_native_avoids_snapshot_and_declines_symbolic_shapes() {
            with_py(|py| {
                let mut eg = RustEGraph::new();
                // Empty graph returns Some([]) cleanly.
                let empty = eg
                    .extract_best_native(
                        py,
                        None,
                        vec![],
                        1.0,
                        0.0,
                        0.0,
                        vec!["torch.float32".to_string()],
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        500,
                        8192,
                    )
                    .unwrap();
                assert!(empty.unwrap().0.is_empty());

                // Build x -> neg(x) -> neg(neg(x)), saturate double_neg, then extract natively.
                let shape_x = PyTuple::new(py, [4i64, 8i64]).unwrap();
                let x_attrs = PyTuple::new(py, ["x"]).unwrap();
                let x = eg
                    .add(
                        "leaf",
                        vec![],
                        x_attrs.as_any(),
                        Some(shape_x.as_any()),
                        Some("torch.float32".to_string()),
                        false,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        0,
                        None,
                    )
                    .unwrap();
                let empty_attrs = PyTuple::empty(py);
                let n1 = eg
                    .add(
                        "neg",
                        vec![x],
                        empty_attrs.as_any(),
                        Some(shape_x.as_any()),
                        Some("torch.float32".to_string()),
                        false,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        0,
                        None,
                    )
                    .unwrap();
                let n2 = eg
                    .add(
                        "neg",
                        vec![n1],
                        empty_attrs.as_any(),
                        Some(shape_x.as_any()),
                        Some("torch.float32".to_string()),
                        false,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        0,
                        None,
                    )
                    .unwrap();
                eg.saturate(py, vec!["double_neg".to_string()], 4, 1000, None);

                // Invalid root raises ValueError.
                assert!(eg
                    .extract_best_native(
                        py,
                        Some(vec![9999]),
                        vec![],
                        1.0,
                        0.0,
                        0.0,
                        vec!["torch.float32".to_string()],
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        500,
                        8192,
                    )
                    .is_err());

                let (native, mode, exact, _total, _bound, _greedy, _expansions) = eg
                    .extract_best_native(
                        py,
                        Some(vec![n2]),
                        vec![],
                        1.0,
                        0.0,
                        0.0,
                        vec!["torch.float32".to_string()],
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        500,
                        8192,
                    )
                    .unwrap()
                    .expect("concrete shapes should extract natively");
                assert_eq!(native.len(), 1);
                assert_eq!(native[0].0, eg.find(x).unwrap());
                assert_eq!(native[0].2, "leaf");
                assert_eq!(mode, "tree");
                assert!(exact);

                // Symbolic Dim::Other declines to Python (returns None).
                let sym_shape = PyTuple::new(py, ["B", "8"]).unwrap();
                let s_attrs = PyTuple::new(py, ["s"]).unwrap();
                let s = eg
                    .add(
                        "leaf",
                        vec![],
                        s_attrs.as_any(),
                        Some(sym_shape.as_any()),
                        Some("torch.float32".to_string()),
                        false,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        0,
                        None,
                    )
                    .unwrap();
                let declined = eg
                    .extract_best_native(
                        py,
                        Some(vec![s]),
                        vec![],
                        1.0,
                        0.0,
                        0.0,
                        vec!["torch.float32".to_string()],
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        500,
                        8192,
                    )
                    .unwrap();
                assert!(declined.is_none());
            });
        }
    }
}
