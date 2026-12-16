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
    use pyo3::types::{PyAny, PyList, PyTuple};

    use crate::cost::{CostClass, CostContext, CostDim, CostNode};
    use crate::egraph::{Attr, ClassMeta, Dim, EGraph, ENode};
    use crate::ematching::{ematch, Pattern, Subst};
    use crate::extract_dag::{Island, NodeSpec};
    use crate::rules::{pattern_for, RULE_NAMES, SDPA_HEAD_RULE_NAMES};
    use crate::saturation::{saturate, saturate_step};

    /// Python-facing class metadata tuple: `(shape, dtype, is_const,
    /// scalar_val, bounds_max, bounds_min_nonzero, bounds_has_zero,
    /// conflict)`.
    type PyClassMeta = (
        Option<PyObject>,
        Option<String>,
        bool,
        Option<f64>,
        Option<f64>,
        Option<f64>,
        Option<bool>,
        Option<String>,
    );
    /// Python-facing e-node tuple: `(op, canonical child ids, attrs)`.
    type PyNode = (String, Vec<usize>, Vec<PyObject>);
    /// Python-facing DAG-extraction result: selection, mode, exactness, cost,
    /// root bound, the greedy fallback's cost, and the expansion count.
    type PyDagSolution = (Vec<Option<usize>>, String, bool, f64, f64, f64, usize);
    /// Python-facing snapshot entry: class id, metadata, bounds, conflict
    /// poison (MKT-1381), and e-nodes.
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
        Vec<PyNode>,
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
        #[pyo3(signature = (op, args, attrs, shape=None, dtype=None, is_const=false, scalar_val=None, bounds_max=None, bounds_min_nonzero=None, bounds_has_zero=None, conflict=None))]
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
            let meta = if let Some(value) = shape {
                Some(ClassMeta {
                    shape: Some(dims_from_python(value)?),
                    dtype,
                    is_const,
                    scalar_val,
                    const_bounds,
                    conflict,
                })
            } else if dtype.is_some()
                || is_const
                || scalar_val.is_some()
                || const_bounds.is_some()
                || conflict.is_some()
            {
                Some(ClassMeta {
                    shape: None,
                    dtype,
                    is_const,
                    scalar_val,
                    const_bounds,
                    conflict,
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
            Ok((
                shape,
                meta.dtype,
                meta.is_const,
                meta.scalar_val,
                bounds_max,
                bounds_min_nonzero,
                bounds_has_zero,
                meta.conflict,
            ))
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
                    nodes,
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
        #[pyo3(signature = (names, max_iterations=16, node_limit=25_000))]
        fn saturate(
            &mut self,
            py: Python<'_>,
            names: Vec<String>,
            max_iterations: usize,
            node_limit: usize,
        ) -> Vec<String> {
            // The saturation loop never calls back into Python, so release the
            // GIL for its whole duration; a 100k-node run must not block other
            // Python threads.
            py.allow_threads(|| saturate(&mut self.inner, &names, max_iterations, node_limit))
        }

        /// Run exactly one native saturation iteration.
        fn saturate_step(
            &mut self,
            py: Python<'_>,
            names: Vec<String>,
            node_limit: usize,
        ) -> Option<Vec<String>> {
            py.allow_threads(|| saturate_step(&mut self.inner, &names, node_limit))
        }

        /// Names of the natively implemented standard rules.
        #[staticmethod]
        fn standard_rule_names() -> Vec<String> {
            RULE_NAMES.iter().map(|name| (*name).to_string()).collect()
        }

        /// Names of the head-split/merge-aware SDPA restructuring rules (MKT-1405).
        #[staticmethod]
        fn sdpa_head_rule_names() -> Vec<String> {
            SDPA_HEAD_RULE_NAMES
                .iter()
                .map(|name| (*name).to_string())
                .collect()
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
    #[pyfunction]
    #[pyo3(signature = (num_classes, node_classes, node_costs, node_children, node_refs, roots, max_exact_nodes, max_expansions))]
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
    ) -> PyResult<PyDagSolution> {
        let count = node_classes.len();
        if node_costs.len() != count || node_children.len() != count || node_refs.len() != count {
            return Err(PyValueError::new_err(
                "extract_dag island arrays must have equal length",
            ));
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
        for &root in &roots {
            if root >= num_classes {
                return Err(PyValueError::new_err(format!(
                    "root references unknown e-class {root}"
                )));
            }
        }
        let island = Island::new(num_classes, nodes, roots);
        // The search never calls back into Python, so release the GIL for its
        // whole duration.
        let solution = py.allow_threads(move || {
            crate::extract_dag::solve_island(&island, max_exact_nodes, max_expansions)
        });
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
        // Pricing never calls back into Python, so release the GIL.
        let priced = py.allow_threads(move || {
            crate::cost::price_nodes(&decoded_nodes, &decoded_classes, &context)
        });
        priced.map_err(|reason| PyValueError::new_err(format!("{PRICING_FALLBACK_PREFIX}{reason}")))
    }

    /// Python extension module entry point.
    #[pymodule]
    fn _egraph_rs(module: &Bound<'_, PyModule>) -> PyResult<()> {
        module.add_class::<RustEGraph>()?;
        module.add_function(wrap_pyfunction!(extract_dag, module)?)?;
        module.add_function(wrap_pyfunction!(price_enodes, module)?)?;
        module.add("__version__", env!("CARGO_PKG_VERSION"))?;
        Ok(())
    }
}
