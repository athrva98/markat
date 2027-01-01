//! Native standard-cost pricing for extraction (MKT-1380 slice 1).
//!
//! This module is the Rust twin of the Python `_make_enode_cost_fn` closure
//! in `src/markat/egraph/pass_runner.py`: given each candidate e-node's op,
//! argument classes (shape/dtype/const metadata), and attributes, plus the
//! symbol bindings and the three scalar parameters the closure captures
//! (work scale, per-op tiebreak, const-op cost), it returns the exact same
//! work-unit cost the Python oracle computes, branch for branch. The bridge
//! (`EGraphEngine.extract_best`) prices a whole island with one batch call
//! here instead of invoking the Python closure once per e-node; the Python
//! closure stays as the parity oracle in tests and as the explicit fallback
//! for custom cost functions and for the inputs this module declines.
//!
//! # Declines (explicit fallback, never approximation)
//!
//! [`price_nodes`] returns `Err(reason)` — and the caller must price in
//! Python — for every input whose Python cost is not reproduced exactly:
//!
//! * an attribute an op branch reads via Python `int(...)` that is neither
//!   an integer, a finite in-range float, nor a decimal string (bools ride
//!   in attrs as the bridge's "other" encoding, tuples, symbolic text);
//! * an op whose Python branch indexes an operand the e-node does not have
//!   (the oracle raises `IndexError`/`ZeroDivisionError` there, and the
//!   fallback reproduces that raise);
//! * an axis/length the oracle would index out of range;
//! * an integer intermediate that overflows the exact `i128` accumulators
//!   (the oracle's arbitrary-precision ints have no bound), or a conv
//!   stride of zero (the oracle raises `ZeroDivisionError`);
//! * a layout whose materialisation steps cannot be mirrored (the oracle
//!   raises while listing them).
//!
//! Dimension resolution mirrors `cost_model._resolve_dim_value` exactly for
//! the encodings the bridge produces: concrete ints clamp at 1, named
//! symbols resolve through the bindings (else the 64 default), monomial
//! expressions (`12*B*S`, `B**2`) evaluate when every factor is bound
//! (else 64), and the bridge encodes everything else — `SymDim` objects,
//! unbound or non-monomial symbolic extents, opaque objects — either as the
//! 64 default (when the oracle provably returns it) or as a whole-batch
//! fallback signal (bound non-monomial expressions such as `floor(B/2)`,
//! whose `sympy.simplify` evaluation this module does not reproduce).
//!
//! The `matmul_flops` formula is the parameter-free branch of
//! `RooflineCostModel.matmul_flops`; the bridge only marks a cost function
//! as standard when the model class is exactly `RooflineCostModel`, so a
//! subclass overriding `matmul_flops` keeps Python pricing.
//!
//! MKT-1382 epilogue terms: when the context carries a target profile's
//! declarations, a consumer e-node is rebated the declared intermediate
//! copies for each child class whose candidate ops are all declared
//! producers and which has exactly one consumer owner, and a contraction
//! is charged the declared reformat copies for each child class whose
//! candidates are all layout materialisers. Eligibility is a class-edge
//! property folded into the consumer cost, exactly like the Python twin.

use std::collections::HashMap;

use crate::egraph::Attr;
use crate::slots::{Layout, SymDim};

/// One shape dimension as encoded by the Python bridge.
///
/// The variants mirror the dispatch in `cost_model._resolve_dim_value`:
/// plain ints, named symbols, monomial expressions, and the conservative
/// 64 default for everything the oracle resolves to `default_sym`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CostDim {
    /// A concrete integer extent (clamped to at least 1 on resolution).
    Int(i64),
    /// A named symbol, resolved through the bindings when present.
    Symbol(String),
    /// A monomial `coeff * prod(symbol ** exp)` (e.g. `12*B*S`).
    Mono {
        /// Positive integer coefficient as written (may be any i64 the
        /// bridge could encode; evaluation is exact or declines).
        coeff: i64,
        /// `(symbol, exponent)` factors.
        factors: Vec<(String, u32)>,
    },
    /// The oracle's conservative default extent (64).
    Default,
}

/// Per-class metadata the pricing branches read: shape, dtype, constness.
#[derive(Clone, Debug)]
pub struct CostClass {
    /// Inferred shape, or `None` when unknown (the oracle prices a missing
    /// shape as `(64, 64)`).
    pub shape: Option<Vec<CostDim>>,
    /// Torch dtype tag (`"torch.float32"`), when the class carries one.
    pub dtype_tag: Option<String>,
    /// Whether the Python mirror held an actual `torch.dtype` object.
    ///
    /// `_dtype_bytes` keys its table on `torch.dtype` objects, so a mirror
    /// string spelling prices at the 4-byte default even when it names
    /// `torch.float64`; the bridge encodes that distinction here.
    pub dtype_known: bool,
    /// Whether every representation in the class is compile-time constant.
    pub is_const: bool,
    /// Sorted candidate op names of this class (MKT-1382 epilogue
    /// eligibility). Empty when the descriptor predates the summary fields,
    /// which disables every epilogue/reformat term for the edge.
    pub candidate_ops: Vec<String>,
    /// Number of distinct consumer owner classes referencing this class in
    /// the graph (MKT-1382): the epilogue rebate requires exactly one, so
    /// the intermediate is never shared with another materialised consumer.
    pub consumer_owners: usize,
}

/// One candidate e-node to price: op, argument class indices, attributes.
/// 5-axis deterministic structural cost vector (MKT-1807).
///
/// Captures compute (`flops`), memory traffic (`mem_bytes`), kernel launch count
/// (`op_launches`), materializing layout copies (`layout_copies`), and peak live
/// activation memory (`peak_live_bytes`) without assuming a fixed hardware ridge
/// point.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CostVec {
    /// Floating-point operations.
    pub flops: f64,
    /// Memory traffic in bytes.
    pub mem_bytes: f64,
    /// Number of runtime kernel launches (0 for metadata-only views/constants).
    pub op_launches: f64,
    /// Number of materializing layout copy/reformat operations.
    pub layout_copies: f64,
    /// Peak live activation buffer size in bytes.
    pub peak_live_bytes: f64,
}

impl CostVec {
    /// Construct a 5-axis cost vector.
    pub const fn new(
        flops: f64,
        mem_bytes: f64,
        op_launches: f64,
        layout_copies: f64,
        peak_live_bytes: f64,
    ) -> Self {
        Self {
            flops,
            mem_bytes,
            op_launches,
            layout_copies,
            peak_live_bytes,
        }
    }

    /// Zero cost across all five axes.
    pub const fn zero() -> Self {
        Self::new(0.0, 0.0, 0.0, 0.0, 0.0)
    }

    /// Return `true` iff `self` Pareto-dominates `other`: every axis is `<=`
    /// and at least one axis is strictly `<` (returns `false` on any `NaN`).
    pub fn dominates(&self, other: &Self) -> bool {
        let a = [
            self.flops,
            self.mem_bytes,
            self.op_launches,
            self.layout_copies,
            self.peak_live_bytes,
        ];
        let b = [
            other.flops,
            other.mem_bytes,
            other.op_launches,
            other.layout_copies,
            other.peak_live_bytes,
        ];
        if a.iter().any(|v| v.is_nan()) || b.iter().any(|v| v.is_nan()) {
            return false;
        }
        let mut strictly_better = false;
        for (x, y) in a.iter().zip(b.iter()) {
            if x > y {
                return false;
            }
            if x < y {
                strictly_better = true;
            }
        }
        strictly_better
    }

    /// Accumulate a node's cost into a DAG-level cost vector (`peak_live_bytes`
    /// takes the element-wise maximum; all other axes sum).
    pub fn combine_dag(&self, node: &Self) -> Self {
        Self {
            flops: self.flops + node.flops,
            mem_bytes: self.mem_bytes + node.mem_bytes,
            op_launches: self.op_launches + node.op_launches,
            layout_copies: self.layout_copies + node.layout_copies,
            peak_live_bytes: self.peak_live_bytes.max(node.peak_live_bytes),
        }
    }

    /// Project to the legacy scalar work-unit cost.
    pub fn to_scalar(&self, work_scale: f64, op_tiebreak: f64) -> f64 {
        (self.flops + self.mem_bytes) * work_scale + op_tiebreak
    }

    /// Estimate hardware latency in milliseconds using a calibrated roofline
    /// model with explicit ridge point, kernel-launch overhead, and layout-copy
    /// penalty.
    pub fn to_roofline_ms(
        &self,
        peak_flops_per_ms: f64,
        mem_bytes_per_ms: f64,
        launch_overhead_ms: f64,
        layout_copy_penalty_ms: f64,
    ) -> f64 {
        let compute_ms = if peak_flops_per_ms > 0.0 {
            self.flops / peak_flops_per_ms
        } else {
            0.0
        };
        let mem_ms = if mem_bytes_per_ms > 0.0 {
            self.mem_bytes / mem_bytes_per_ms
        } else {
            0.0
        };
        compute_ms.max(mem_ms)
            + self.op_launches * launch_overhead_ms.max(0.0)
            + self.layout_copies * layout_copy_penalty_ms.max(0.0)
    }
}

#[derive(Clone, Debug)]
pub struct CostNode {
    /// Operator name.
    pub op: String,
    /// Indices into the `classes` slice passed to [`price_nodes`].
    pub args: Vec<usize>,
    /// Positional attributes in the bridge's tagged encoding.
    pub attrs: Vec<Attr>,
}

/// The scalar parameters the Python closure captures, passed once per batch.
#[derive(Clone, Debug)]
pub struct CostContext {
    /// Symbol bindings for dynamic extents (`str(name) -> int(value)`).
    pub bindings: HashMap<String, i64>,
    /// Scale applied to `(flops + mem_bytes)` (1e-9 in the oracle).
    pub work_scale: f64,
    /// Fixed per-op tiebreak added to every priced op (1e-5).
    pub op_tiebreak: f64,
    /// Cost of an op whose arguments are all compile-time constants (1e-7).
    pub const_op_cost: f64,
    /// Producer ops the target fuses into an epilogue (MKT-1382).
    pub epilogue_producers: Vec<String>,
    /// Consumer ops that can absorb a declared producer (MKT-1382).
    pub epilogue_consumers: Vec<String>,
    /// Intermediate-tensor copies rebated per eligible epilogue edge.
    pub epilogue_rebate_copies: f64,
    /// Layout-materialiser ops forcing a reformat copy (MKT-1382).
    pub reformat_producers: Vec<String>,
    /// Contraction ops charged per reformat edge (MKT-1382).
    pub reformat_consumers: Vec<String>,
    /// Tensor copies charged per eligible reformat edge.
    pub reformat_edge_copies: f64,
    /// Per-class calibration-distortion penalty for folding `ortho_mul` into a weight (MKT-1387).
    pub ortho_distortion: HashMap<usize, f64>,
}

impl CostContext {
    /// Build a context from `(name, value)` binding pairs. The epilogue /
    /// reformat terms start disabled; [`CostContext::with_fusion`] enables
    /// them from a target profile's declarations.
    pub fn new(
        bindings: Vec<(String, i64)>,
        work_scale: f64,
        op_tiebreak: f64,
        const_op_cost: f64,
    ) -> Self {
        Self {
            bindings: bindings.into_iter().collect(),
            work_scale,
            op_tiebreak,
            const_op_cost,
            epilogue_producers: Vec::new(),
            epilogue_consumers: Vec::new(),
            epilogue_rebate_copies: 0.0,
            reformat_producers: Vec::new(),
            reformat_consumers: Vec::new(),
            reformat_edge_copies: 0.0,
            ortho_distortion: HashMap::new(),
        }
    }

    /// Attach the MKT-1382 epilogue/reformat declarations from a target
    /// profile (see `TargetBackendProfile` in `backends/profiles.py`).
    #[allow(clippy::too_many_arguments)]
    pub fn with_fusion(
        mut self,
        epilogue_producers: Vec<String>,
        epilogue_consumers: Vec<String>,
        epilogue_rebate_copies: f64,
        reformat_producers: Vec<String>,
        reformat_consumers: Vec<String>,
        reformat_edge_copies: f64,
    ) -> Self {
        self.epilogue_producers = epilogue_producers;
        self.epilogue_consumers = epilogue_consumers;
        self.epilogue_rebate_copies = epilogue_rebate_copies;
        self.reformat_producers = reformat_producers;
        self.reformat_consumers = reformat_consumers;
        self.reformat_edge_copies = reformat_edge_copies;
        self
    }

    /// Attach per-class calibration-distortion penalties for equational QuaRot extraction.
    pub fn with_ortho_distortion(mut self, penalties: HashMap<usize, f64>) -> Self {
        self.ortho_distortion = penalties;
        self
    }
}

/// Bytes per element for a dtype tag, mirroring `cost_model._dtype_bytes`.
///
/// Only an actual `torch.dtype` mirror value (`known`) hits the table;
/// `None`, mirror strings, and unknown spellings price at the 4-byte
/// default, exactly like the oracle's `mapping.get(dtype, 4)`.
pub fn dtype_bytes(tag: Option<&str>, known: bool) -> i64 {
    if !known {
        return 4;
    }
    match tag.map(|tag| tag.strip_prefix("torch.").unwrap_or(tag)) {
        Some("float64") | Some("int64") => 8,
        Some("float32") | Some("int32") => 4,
        Some("float16") | Some("bfloat16") | Some("int16") => 2,
        Some("int8")
        | Some("uint8")
        | Some("bool")
        | Some("float8_e4m3fn")
        | Some("float8_e5m2") => 1,
        Some("complex64") => 8,
        Some("complex128") => 16,
        _ => 4,
    }
}

/// Resolve one encoded dimension exactly like `_resolve_dim_value` does for
/// the object the bridge encoded it from (see the module docs).
fn resolve_dim(dim: &CostDim, ctx: &CostContext) -> Result<i64, String> {
    match dim {
        CostDim::Int(value) => Ok((*value).max(1)),
        CostDim::Default => Ok(64),
        CostDim::Symbol(name) => Ok(match ctx.bindings.get(name) {
            Some(value) => (*value).max(1),
            None => 64,
        }),
        CostDim::Mono { coeff, factors } => {
            let mut total: i128 = i128::from(*coeff);
            for (name, exponent) in factors {
                let Some(value) = ctx.bindings.get(name) else {
                    return Ok(64);
                };
                let power = i128::from(*value)
                    .checked_pow(*exponent)
                    .ok_or_else(|| "monomial overflow".to_string())?;
                total = total
                    .checked_mul(power)
                    .ok_or_else(|| "monomial overflow".to_string())?;
            }
            let clamped = total.max(1);
            i64::try_from(clamped).map_err(|_| "monomial overflow".to_string())
        }
    }
}

/// Element count of a resolved shape, re-resolving derived extents through
/// the oracle's clamp (`_numel_from_shape` maps every dim through
/// `_resolve_dim_value`, so a derived 0 or negative extent counts as 1).
fn numel(shape: &[i64]) -> Result<i128, String> {
    let mut total: i128 = 1;
    for &dim in shape {
        total = total
            .checked_mul(i128::from(dim.max(1)))
            .ok_or_else(|| "numel overflow".to_string())?;
    }
    Ok(total)
}

fn sum_numel(shapes: &[Vec<i64>]) -> Result<i128, String> {
    let mut total: i128 = 0;
    for shape in shapes {
        total = total
            .checked_add(numel(shape)?)
            .ok_or_else(|| "numel overflow".to_string())?;
    }
    Ok(total)
}

fn checked_product(values: &[i128]) -> Result<i128, String> {
    let mut total: i128 = 1;
    for &value in values {
        total = total
            .checked_mul(value)
            .ok_or_else(|| "product overflow".to_string())?;
    }
    Ok(total)
}

/// Exact port of `RooflineCostModel.matmul_flops` over resolved shapes.
fn matmul_flops(a: &[i64], b: &[i64]) -> Result<f64, String> {
    if a.is_empty() || b.is_empty() {
        return Ok(0.0);
    }
    if a.len() == 1 && b.len() == 1 {
        return Ok(2.0 * a[0] as f64);
    }
    if b.len() == 1 {
        let k = i128::from(b[0]);
        let m = if a.len() > 1 {
            checked_product(
                &a[..a.len() - 1]
                    .iter()
                    .map(|&d| i128::from(d))
                    .collect::<Vec<_>>(),
            )?
        } else {
            1
        };
        // The oracle computes `2.0 * m * k` stepwise (float(m) rounds
        // first, then the float multiply by float(k)), which differs by
        // ulps from rounding the exact product once when m >= 2^53.
        // Mirror the oracle's operation order exactly.
        return Ok(2.0 * m as f64 * k as f64);
    }
    let k = i128::from(a[a.len() - 1]);
    let m = if a.len() >= 2 {
        i128::from(a[a.len() - 2])
    } else {
        1
    };
    let n = i128::from(b[b.len() - 1]);
    let prefix_a = &a[..a.len().saturating_sub(2)];
    let prefix_b = &b[..b.len().saturating_sub(2)];
    let mut batch: i128 = 1;
    for (da, db) in prefix_a.iter().rev().zip(prefix_b.iter().rev()) {
        batch = batch
            .checked_mul(i128::from((*da).max(*db)))
            .ok_or_else(|| "matmul batch overflow".to_string())?;
    }
    if prefix_a.len() > prefix_b.len() {
        for &d in &prefix_a[..prefix_a.len() - prefix_b.len()] {
            batch = batch
                .checked_mul(i128::from(d))
                .ok_or_else(|| "matmul batch overflow".to_string())?;
        }
    } else if prefix_b.len() > prefix_a.len() {
        for &d in &prefix_b[..prefix_b.len() - prefix_a.len()] {
            batch = batch
                .checked_mul(i128::from(d))
                .ok_or_else(|| "matmul batch overflow".to_string())?;
        }
    }
    let flops = 2i128
        .checked_mul(batch)
        .and_then(|value| value.checked_mul(m))
        .and_then(|value| value.checked_mul(n))
        .and_then(|value| value.checked_mul(k))
        .ok_or_else(|| "matmul flops overflow".to_string())?;
    Ok(flops as f64)
}

/// Right-aligned broadcast of batch shapes (`_broadcast_batch_extents`).
fn broadcast_batch_extents(shapes: &[&[i64]]) -> Option<Vec<i64>> {
    let rank = shapes.iter().map(|shape| shape.len()).max().unwrap_or(0);
    let mut result = Vec::with_capacity(rank);
    for column in 0..rank {
        let mut extent: i64 = 1;
        for shape in shapes {
            let offset = rank - shape.len();
            let dim = if column < offset {
                1
            } else {
                shape[column - offset]
            };
            if dim > extent {
                extent = dim;
            }
        }
        for shape in shapes {
            let offset = rank - shape.len();
            let dim = if column < offset {
                1
            } else {
                shape[column - offset]
            };
            if dim != 1 && dim != extent {
                return None;
            }
        }
        result.push(extent);
    }
    Some(result)
}

/// Normalise a Python-style axis (negative wraps) or decline.
fn norm_axis(axis: i64, len: usize) -> Result<usize, String> {
    let normalized = if axis < 0 { axis + len as i64 } else { axis };
    if normalized < 0 || normalized >= len as i64 {
        return Err(format!("axis {axis} out of range for rank {len}"));
    }
    Ok(normalized as usize)
}

/// Python `int(attr)` for the bridge's tagged encodings, or decline.
///
/// Ints pass through, finite in-range floats truncate toward zero (Python
/// `int()` semantics), and decimal strings parse (surrounding whitespace
/// and digit-group underscores included, matching Python `int(str)`).
/// Everything else declines to the Python fallback.
fn int_value(attr: &Attr) -> Result<i64, String> {
    match attr {
        Attr::Bool(_) => Err("boolean attribute is not an integer".to_string()),
        Attr::Int(value) => Ok(*value),
        Attr::Float(bits) => {
            let value = f64::from_bits(*bits);
            if !value.is_finite()
                || !(-9_223_372_036_854_775_808.0..9_223_372_036_854_775_808.0).contains(&value)
            {
                return Err("non-finite or out-of-range float attribute".to_string());
            }
            Ok(value as i64)
        }
        Attr::Str(text) => {
            let cleaned: String = text.trim().chars().filter(|c| *c != '_').collect();
            cleaned
                .parse::<i64>()
                .map_err(|_| format!("attribute {text:?} is not an integer"))
        }
        Attr::Tuple(_) => Err("tuple attribute is not an integer".to_string()),
        Attr::Other(_) => Err("opaque attribute is not an integer".to_string()),
    }
}

fn int_attr(attrs: &[Attr], index: usize) -> Result<i64, String> {
    match attrs.get(index) {
        Some(attr) => int_value(attr),
        None => Err(format!("missing attribute {index}")),
    }
}

fn first_ints(attrs: &[Attr], count: usize) -> Result<Vec<i64>, String> {
    if attrs.len() < count {
        return Err(format!(
            "expected at least {count} attributes, got {}",
            attrs.len()
        ));
    }
    attrs[..count].iter().map(int_value).collect()
}

/// Floor division matching Python `//` for possibly negative operands.
fn floor_div(a: i128, b: i128) -> i128 {
    let quotient = a / b;
    let remainder = a % b;
    if remainder != 0 && ((remainder < 0) != (b < 0)) {
        quotient - 1
    } else {
        quotient
    }
}

/// One materialisation step of a layout (`_layout_steps` output rows). Only
/// reshape payloads are inspected (for symbolic extents); permute steps
/// carry no extents, so they are recorded by kind alone.
enum Step {
    Reshape(Vec<SymDim>),
    Permute,
}

/// Exact port of `pass_runner._layout_steps`: the concrete
/// reshape/permute steps that materialise `layout`.
/// Whether every symbolic reshape extent in `steps` can be isolated from
/// `layout.base_shape` at runtime (`_can_materialize_layout` twin).
fn can_materialize_layout(layout: &Layout, steps: &[Step]) -> bool {
    let mut isolable: std::collections::HashSet<&str> = std::collections::HashSet::new();
    for dim in &layout.base_shape {
        if let SymDim::Mono { factors, .. } = dim {
            if factors.len() == 1 && factors[0].1 == 1 {
                isolable.insert(factors[0].0.as_str());
            }
        }
    }
    for step in steps {
        if let Step::Reshape(dims) = step {
            for dim in dims {
                if let SymDim::Mono { factors, .. } = dim {
                    if factors
                        .iter()
                        .any(|(name, _)| !isolable.contains(name.as_str()))
                    {
                        return false;
                    }
                }
            }
        }
    }
    true
}

fn layout_steps(layout: &Layout) -> Result<Vec<Step>, String> {
    let blocks = &layout.blocks;
    let mut base_entries: Vec<Option<usize>> = Vec::new();
    for base in 0..layout.base_shape.len() {
        let indices: Vec<usize> = blocks
            .iter()
            .enumerate()
            .filter(|(_, block)| block.base == base)
            .map(|(index, _)| index)
            .collect();
        if indices.is_empty() {
            base_entries.push(None);
        } else {
            base_entries.extend(indices.into_iter().map(Some));
        }
    }
    let base_sizes: Vec<SymDim> = base_entries
        .iter()
        .map(|entry| match entry {
            None => SymDim::Int(1),
            Some(index) => blocks[*index].extent.clone(),
        })
        .collect();

    let mut iteration_entries: Vec<Option<usize>> = Vec::new();
    let mut position = 0usize;
    for &count in &layout.groups {
        if count == 0 {
            iteration_entries.push(None);
        } else {
            for _ in 0..count {
                iteration_entries.push(Some(position));
                position += 1;
            }
        }
    }
    let iteration_sizes: Vec<SymDim> = iteration_entries
        .iter()
        .map(|entry| match entry {
            None => SymDim::Int(1),
            Some(index) => blocks[*index].extent.clone(),
        })
        .collect();

    let mut steps: Vec<Step> = Vec::new();
    if iteration_entries.len() == base_entries.len() {
        let mut current: Vec<SymDim> = layout.base_shape.clone();
        if base_sizes != layout.base_shape {
            steps.push(Step::Reshape(base_sizes.clone()));
            current = base_sizes;
        }
        let units: Vec<usize> = base_entries
            .iter()
            .enumerate()
            .filter(|(_, entry)| entry.is_none())
            .map(|(index, _)| index)
            .collect();
        let mut filled: Vec<usize> = Vec::with_capacity(iteration_entries.len());
        let mut unit_cursor = 0usize;
        for entry in &iteration_entries {
            match entry {
                None => {
                    let unit = units
                        .get(unit_cursor)
                        .ok_or_else(|| "layout unit cursor out of range".to_string())?;
                    filled.push(*unit);
                    unit_cursor += 1;
                }
                Some(index) => {
                    let found = base_entries
                        .iter()
                        .position(|candidate| candidate == &Some(*index))
                        .ok_or_else(|| "layout block missing from base entries".to_string())?;
                    filled.push(found);
                }
            }
        }
        let identity: Vec<usize> = (0..filled.len()).collect();
        if filled != identity {
            steps.push(Step::Permute);
            current = iteration_sizes;
        }
        if layout.shape != current {
            steps.push(Step::Reshape(layout.shape.clone()));
        }
    } else {
        let mut base_order: Vec<usize> = (0..blocks.len()).collect();
        base_order.sort_by_key(|&index| (blocks[index].base, index));
        let block_base_sizes: Vec<SymDim> = base_order
            .iter()
            .map(|&index| blocks[index].extent.clone())
            .collect();
        let mut position_of = vec![0usize; blocks.len()];
        for (rank, &index) in base_order.iter().enumerate() {
            position_of[index] = rank;
        }
        let permutation: Vec<usize> = (0..blocks.len()).map(|index| position_of[index]).collect();
        let mut current: Vec<SymDim> = layout.base_shape.clone();
        if block_base_sizes != current {
            steps.push(Step::Reshape(block_base_sizes.clone()));
            current = block_base_sizes;
        }
        let identity: Vec<usize> = (0..permutation.len()).collect();
        if permutation != identity {
            steps.push(Step::Permute);
            current = blocks.iter().map(|block| block.extent.clone()).collect();
        }
        if layout.shape != current {
            steps.push(Step::Reshape(layout.shape.clone()));
        }
    }
    Ok(steps)
}

fn price_one_inner(
    node: &CostNode,
    classes: &[CostClass],
    ctx: &CostContext,
) -> Result<(CostVec, Option<f64>), String> {
    if node.op == "leaf" || node.op == "scalar" {
        return Ok((CostVec::zero(), Some(0.0)));
    }
    let mut arg_classes: Vec<&CostClass> = Vec::with_capacity(node.args.len());
    for &index in &node.args {
        let class = classes
            .get(index)
            .ok_or_else(|| format!("argument class {index} out of range"))?;
        arg_classes.push(class);
    }
    if node.op == "ortho_mul_in" || node.op == "ortho_mul_out" {
        let penalty = node
            .args
            .first()
            .and_then(|cid| ctx.ortho_distortion.get(cid))
            .copied()
            .unwrap_or(0.0);
        return Ok((
            CostVec::zero(),
            Some((ctx.const_op_cost + penalty).max(0.0)),
        ));
    }
    if matches!(
        node.op.as_str(),
        "decomposed_rms"
            | "decomposed_attn"
            | "decomposed_rope"
            | "sinusoidal_pe_loop"
            | "block_sparse_attn"
            | "block_diag_linear"
            | "whole_block"
            | "unbind"
    ) {
        return Ok((
            CostVec::new(
                f64::INFINITY,
                f64::INFINITY,
                f64::INFINITY,
                f64::INFINITY,
                f64::INFINITY,
            ),
            Some(f64::INFINITY),
        ));
    }
    if node.op == "const" || crate::lazy_weights::is_symbolic_weight_op(&node.op) {
        return Ok((CostVec::zero(), Some(0.0)));
    }
    if !arg_classes.is_empty() && arg_classes.iter().all(|class| class.is_const) {
        return Ok((CostVec::zero(), Some(ctx.const_op_cost)));
    }
    let mut arg_shapes: Vec<Vec<i64>> = Vec::with_capacity(arg_classes.len());
    for class in &arg_classes {
        match &class.shape {
            Some(dims) => {
                let mut resolved = Vec::with_capacity(dims.len());
                for dim in dims {
                    resolved.push(resolve_dim(dim, ctx)?);
                }
                arg_shapes.push(resolved);
            }
            None => arg_shapes.push(vec![64, 64]),
        }
    }
    let dt_bytes = match arg_classes.first() {
        Some(class) => dtype_bytes(class.dtype_tag.as_deref(), class.dtype_known),
        None => dtype_bytes(Some("torch.float32"), true),
    };
    let dt = dt_bytes as f64;
    let shape_at = |index: usize| -> Result<&Vec<i64>, String> {
        arg_shapes
            .get(index)
            .ok_or_else(|| format!("missing operand shape {index}"))
    };

    let mut flops = 0.0f64;
    let mut mem_bytes = 0.0f64;
    let mut conv2d_out_bytes: Option<f64> = None;

    match node.op.as_str() {
        "matmul" => {
            let s0 = shape_at(0)?.clone();
            let s1 = shape_at(1)?.clone();
            flops = matmul_flops(&s0, &s1)?;
            let last = *s1
                .last()
                .ok_or_else(|| "matmul second operand has empty shape".to_string())?;
            let mut out_s: Vec<i64> = s0[..s0.len().saturating_sub(1)].to_vec();
            out_s.push(last);
            let mut total = numel(&s0)?;
            total = total
                .checked_add(numel(&s1)?)
                .ok_or_else(|| "matmul traffic overflow".to_string())?;
            total = total
                .checked_add(numel(&out_s)?)
                .ok_or_else(|| "matmul traffic overflow".to_string())?;
            mem_bytes = total as f64 * dt;
        }
        "linear" => {
            let s0 = shape_at(0)?.clone();
            let s1 = shape_at(1)?.clone();
            if s0.is_empty() || s1.len() != 2 {
                flops = 0.0;
                mem_bytes = 0.0;
            } else {
                let batch_n = numel(&s0[..s0.len() - 1])?;
                let in_f = i128::from(s1[1]);
                let out_f = i128::from(s1[0]);
                flops = checked_product(&[2, batch_n, in_f, out_f])? as f64;
                let mut out_s = s0[..s0.len() - 1].to_vec();
                out_s.push(s1[0]);
                let total = sum_numel(&arg_shapes)?
                    .checked_add(numel(&out_s)?)
                    .ok_or_else(|| "linear traffic overflow".to_string())?;
                mem_bytes = total as f64 * dt;
            }
        }
        "cat" => {
            let axis = int_attr(&node.attrs, 0)?;
            let first = shape_at(0)?.clone();
            let base_axis = norm_axis(axis, first.len())?;
            let mut axis_sum: i128 = 0;
            for shape in &arg_shapes {
                let at = norm_axis(axis, shape.len())?;
                axis_sum = axis_sum
                    .checked_add(i128::from(shape[at]))
                    .ok_or_else(|| "cat axis sum overflow".to_string())?;
            }
            let mut base = first;
            base[base_axis] =
                i64::try_from(axis_sum).map_err(|_| "cat axis overflow".to_string())?;
            let out_n = numel(&base)?;
            flops = out_n as f64;
            let total = sum_numel(&arg_shapes)?
                .checked_add(out_n)
                .ok_or_else(|| "cat traffic overflow".to_string())?;
            mem_bytes = total as f64 * dt;
        }
        "slice" => {
            let values = first_ints(&node.attrs, 3)?;
            let (axis, start, end) = (values[0], values[1], values[2]);
            let mut source = shape_at(0)?.clone();
            let at = norm_axis(axis, source.len())?;
            source[at] = end
                .checked_sub(start)
                .ok_or_else(|| "slice extent overflow".to_string())?;
            let out_n = numel(&source)?;
            mem_bytes = out_n as f64 * dt * 0.15;
        }
        "select" => {
            let in_shape = shape_at(0)?.clone();
            let dim = if node.attrs.is_empty() {
                -1
            } else {
                int_attr(&node.attrs, 0)?
            };
            let out_shape: Vec<i64> = if dim >= 0 && (dim as usize) < in_shape.len() {
                let at = dim as usize;
                let mut out = in_shape[..at].to_vec();
                out.extend_from_slice(&in_shape[at + 1..]);
                out
            } else {
                in_shape
            };
            let out_n = numel(&out_shape)?;
            mem_bytes = out_n as f64 * dt * 0.15;
        }
        "conv1d" => {
            let values = first_ints(&node.attrs, 4)?;
            let in_s = shape_at(0)?.clone();
            let weight_s = shape_at(1)?.clone();
            if in_s.len() != 3 || weight_s.len() != 3 {
                flops = 0.0;
                mem_bytes = 0.0;
            } else {
                let (stride, pad, dil, groups) = (
                    i128::from(values[0]),
                    i128::from(values[1]),
                    i128::from(values[2]),
                    i128::from(values[3]),
                );
                if stride == 0 {
                    return Err("conv1d stride is zero".to_string());
                }
                let (batch, channels) = (i128::from(in_s[0]), i128::from(in_s[1]));
                let (out_channels, kernel_l) = (i128::from(weight_s[0]), i128::from(weight_s[2]));
                let out_l_raw = floor_div(
                    i128::from(in_s[2]) + 2 * pad - dil * (kernel_l - 1) - 1,
                    stride,
                ) + 1;
                let out_l = out_l_raw.max(0);
                let grouped_channels = channels / groups.max(1);
                flops =
                    checked_product(&[2, batch, out_channels, out_l, grouped_channels, kernel_l])?
                        as f64;
                let out_s: Vec<i64> = vec![
                    in_s[0],
                    weight_s[0],
                    i64::try_from(out_l).map_err(|_| "conv1d output overflow".to_string())?,
                ];
                let total = sum_numel(&arg_shapes)?
                    .checked_add(numel(&out_s)?)
                    .ok_or_else(|| "conv1d traffic overflow".to_string())?;
                mem_bytes = total as f64 * dt;
            }
        }
        "conv3d" => {
            let values = first_ints(&node.attrs, 10)?;
            let in_s = shape_at(0)?.clone();
            let weight_s = shape_at(1)?.clone();
            if in_s.len() != 5 || weight_s.len() != 5 {
                flops = 0.0;
                mem_bytes = 0.0;
            } else {
                let (sd, sh, sw, pd, ph, pw, dd, dh, dw, groups) = (
                    i128::from(values[0]),
                    i128::from(values[1]),
                    i128::from(values[2]),
                    i128::from(values[3]),
                    i128::from(values[4]),
                    i128::from(values[5]),
                    i128::from(values[6]),
                    i128::from(values[7]),
                    i128::from(values[8]),
                    i128::from(values[9]),
                );
                if sd == 0 || sh == 0 || sw == 0 {
                    return Err("conv3d stride is zero".to_string());
                }
                let (batch, channels) = (i128::from(in_s[0]), i128::from(in_s[1]));
                let (out_channels, kd, kh, kw) = (
                    i128::from(weight_s[0]),
                    i128::from(weight_s[2]),
                    i128::from(weight_s[3]),
                    i128::from(weight_s[4]),
                );
                let out_d =
                    (floor_div(i128::from(in_s[2]) + 2 * pd - dd * (kd - 1) - 1, sd) + 1).max(0);
                let out_h =
                    (floor_div(i128::from(in_s[3]) + 2 * ph - dh * (kh - 1) - 1, sh) + 1).max(0);
                let out_w =
                    (floor_div(i128::from(in_s[4]) + 2 * pw - dw * (kw - 1) - 1, sw) + 1).max(0);
                let grouped_channels = channels / groups.max(1);
                flops = checked_product(&[
                    2,
                    batch,
                    out_channels,
                    out_d,
                    out_h,
                    out_w,
                    grouped_channels,
                    kd,
                    kh,
                    kw,
                ])? as f64;
                let out_s: Vec<i64> = vec![
                    in_s[0],
                    weight_s[0],
                    i64::try_from(out_d).map_err(|_| "conv3d output overflow".to_string())?,
                    i64::try_from(out_h).map_err(|_| "conv3d output overflow".to_string())?,
                    i64::try_from(out_w).map_err(|_| "conv3d output overflow".to_string())?,
                ];
                let total = sum_numel(&arg_shapes)?
                    .checked_add(numel(&out_s)?)
                    .ok_or_else(|| "conv3d traffic overflow".to_string())?;
                mem_bytes = total as f64 * dt;
            }
        }
        "conv_transpose2d" => {
            let values = first_ints(&node.attrs, 9)?;
            let in_s = shape_at(0)?.clone();
            let weight_s = shape_at(1)?.clone();
            if in_s.len() != 4 || weight_s.len() != 4 {
                flops = 0.0;
                mem_bytes = 0.0;
            } else {
                let (sh, sw, ph, pw, oph, opw, groups, dh, dw) = (
                    i128::from(values[0]),
                    i128::from(values[1]),
                    i128::from(values[2]),
                    i128::from(values[3]),
                    i128::from(values[4]),
                    i128::from(values[5]),
                    i128::from(values[6]),
                    i128::from(values[7]),
                    i128::from(values[8]),
                );
                if sh <= 0 || sw <= 0 {
                    return Err("conv_transpose2d stride is non-positive".to_string());
                }
                let (batch, channels) = (i128::from(in_s[0]), i128::from(in_s[1]));
                let out_channels = i128::from(weight_s[1]) * groups.max(1);
                let (kh, kw) = (i128::from(weight_s[2]), i128::from(weight_s[3]));
                let out_h =
                    ((i128::from(in_s[2]) - 1) * sh - 2 * ph + dh * (kh - 1) + oph + 1).max(0);
                let out_w =
                    ((i128::from(in_s[3]) - 1) * sw - 2 * pw + dw * (kw - 1) + opw + 1).max(0);
                let grouped_channels = channels / groups.max(1);
                flops = checked_product(&[
                    2,
                    batch,
                    out_channels,
                    out_h,
                    out_w,
                    grouped_channels,
                    kh,
                    kw,
                ])? as f64;
                let out_s: Vec<i64> = vec![
                    in_s[0],
                    i64::try_from(out_channels)
                        .map_err(|_| "conv_transpose2d output overflow".to_string())?,
                    i64::try_from(out_h)
                        .map_err(|_| "conv_transpose2d output overflow".to_string())?,
                    i64::try_from(out_w)
                        .map_err(|_| "conv_transpose2d output overflow".to_string())?,
                ];
                let total = sum_numel(&arg_shapes)?
                    .checked_add(numel(&out_s)?)
                    .ok_or_else(|| "conv_transpose2d traffic overflow".to_string())?;
                mem_bytes = total as f64 * dt;
            }
        }
        "conv2d" => {
            let values = first_ints(&node.attrs, 7)?;
            let in_s = shape_at(0)?.clone();
            let weight_s = shape_at(1)?.clone();
            if in_s.len() != 4 || weight_s.len() != 4 {
                flops = 0.0;
                mem_bytes = 0.0;
            } else {
                let (stride_h, stride_w, pad_h, pad_w, dil_h, dil_w, groups) = (
                    i128::from(values[0]),
                    i128::from(values[1]),
                    i128::from(values[2]),
                    i128::from(values[3]),
                    i128::from(values[4]),
                    i128::from(values[5]),
                    i128::from(values[6]),
                );
                if stride_h == 0 || stride_w == 0 {
                    return Err("conv2d stride is zero".to_string());
                }
                let (batch, channels) = (i128::from(in_s[0]), i128::from(in_s[1]));
                let (out_channels, kernel_h, kernel_w) = (
                    i128::from(weight_s[0]),
                    i128::from(weight_s[2]),
                    i128::from(weight_s[3]),
                );
                let out_h_raw = floor_div(
                    i128::from(in_s[2]) + 2 * pad_h - dil_h * (kernel_h - 1) - 1,
                    stride_h,
                ) + 1;
                let out_w_raw = floor_div(
                    i128::from(in_s[3]) + 2 * pad_w - dil_w * (kernel_w - 1) - 1,
                    stride_w,
                ) + 1;
                let out_h = out_h_raw.max(0);
                let out_w = out_w_raw.max(0);
                let grouped_channels = channels / groups.max(1);
                flops = checked_product(&[
                    2,
                    batch,
                    out_channels,
                    out_h,
                    out_w,
                    grouped_channels,
                    kernel_h,
                    kernel_w,
                ])? as f64;
                let out_s: Vec<i64> = vec![
                    in_s[0],
                    weight_s[0],
                    i64::try_from(out_h).map_err(|_| "conv output overflow".to_string())?,
                    i64::try_from(out_w).map_err(|_| "conv output overflow".to_string())?,
                ];
                let out_n = numel(&out_s)?;
                conv2d_out_bytes = Some(out_n as f64 * dt);
                let total = sum_numel(&arg_shapes)?
                    .checked_add(out_n)
                    .ok_or_else(|| "conv traffic overflow".to_string())?;
                mem_bytes = total as f64 * dt;
            }
        }
        "add" | "sub" | "mul" | "div" | "neg" => {
            let mut out_n: i128 = 64;
            let mut seen = false;
            for shape in &arg_shapes {
                let n = numel(shape)?;
                if !seen || n > out_n {
                    out_n = n;
                }
                seen = true;
            }
            flops = out_n as f64;
            let total = sum_numel(&arg_shapes)?
                .checked_add(out_n)
                .ok_or_else(|| "elementwise traffic overflow".to_string())?;
            mem_bytes = total as f64 * dt;
        }
        "sdpa" => {
            let q_shape = shape_at(0)?.clone();
            let k_shape = shape_at(1)?.clone();
            let v_shape = shape_at(2)?.clone();
            if q_shape.len() >= 2 && k_shape.len() >= 2 && v_shape.len() >= 2 {
                let batch = broadcast_batch_extents(&[
                    &q_shape[..q_shape.len() - 2],
                    &k_shape[..k_shape.len() - 2],
                    &v_shape[..v_shape.len() - 2],
                ]);
                let mut batch_n: i128 = 1;
                if let Some(extents) = &batch {
                    for &extent in extents {
                        batch_n = batch_n
                            .checked_mul(i128::from(extent))
                            .ok_or_else(|| "sdpa batch overflow".to_string())?;
                    }
                }
                let scores = batch_n
                    .checked_mul(i128::from(q_shape[q_shape.len() - 2]))
                    .and_then(|value| value.checked_mul(i128::from(k_shape[k_shape.len() - 2])))
                    .ok_or_else(|| "sdpa scores overflow".to_string())?;
                flops = scores as f64
                    * (2.0 * q_shape[q_shape.len() - 1] as f64
                        + 5.0
                        + 2.0 * v_shape[v_shape.len() - 1] as f64);
                let mut out_shape: Vec<i64> = batch.clone().unwrap_or_default();
                out_shape.push(q_shape[q_shape.len() - 2]);
                out_shape.push(v_shape[v_shape.len() - 1]);
                let total = sum_numel(&arg_shapes)?
                    .checked_add(numel(&out_shape)?)
                    .ok_or_else(|| "sdpa traffic overflow".to_string())?;
                mem_bytes = total as f64 * dt;
            } else {
                flops = 0.0;
                mem_bytes = 0.0;
            }
        }
        "sdpa_bshd" => {
            let q_shape = shape_at(0)?.clone();
            let k_shape = shape_at(1)?.clone();
            let v_shape = shape_at(2)?.clone();
            if q_shape.len() == 4 && k_shape.len() == 4 && v_shape.len() == 4 {
                let batch_n = i128::from(q_shape[0])
                    .checked_mul(i128::from(q_shape[2]))
                    .ok_or_else(|| "sdpa_bshd batch overflow".to_string())?;
                let scores = batch_n
                    .checked_mul(i128::from(q_shape[1]))
                    .and_then(|value| value.checked_mul(i128::from(k_shape[1])))
                    .ok_or_else(|| "sdpa_bshd scores overflow".to_string())?;
                flops = scores as f64 * (2.0 * q_shape[3] as f64 + 5.0 + 2.0 * v_shape[3] as f64);
                let out_shape = vec![q_shape[0], q_shape[1], q_shape[2], v_shape[3]];
                let total = sum_numel(&arg_shapes)?
                    .checked_add(numel(&out_shape)?)
                    .ok_or_else(|| "sdpa_bshd traffic overflow".to_string())?;
                mem_bytes = total as f64 * dt;
            } else {
                flops = 0.0;
                mem_bytes = 0.0;
            }
        }
        "layer_norm" | "rms_norm" | "batch_norm" | "group_norm" => {
            let out_n = numel(shape_at(0)?)?;
            flops = 5.0 * out_n as f64;
            let total = sum_numel(&arg_shapes)?
                .checked_add(out_n)
                .ok_or_else(|| "layer_norm traffic overflow".to_string())?;
            mem_bytes = total as f64 * dt;
        }
        "ortho_mul" => {
            let out_s = shape_at(0)?;
            let out_n = numel(out_s)?;
            let dim = out_s.last().copied().unwrap_or(1).max(1) as f64;
            flops = 2.0 * out_n as f64 * dim;
            mem_bytes = 2.0 * out_n as f64 * dt;
        }
        "ortho_mul_in" | "ortho_mul_out" => {
            let penalty = node
                .args
                .first()
                .and_then(|cid| ctx.ortho_distortion.get(cid))
                .copied()
                .unwrap_or(0.0);
            return Ok((
                CostVec::zero(),
                Some((ctx.const_op_cost + penalty).max(0.0)),
            ));
        }
        "relu" | "gelu" | "gelu_tanh" | "silu" | "sigmoid" => {
            let out_n = numel(shape_at(0)?)?;
            flops = out_n as f64;
            mem_bytes = 2.0 * out_n as f64 * dt;
        }
        "layout" => {
            let Some(layout) = Layout::from_attrs(&node.attrs) else {
                return Ok((CostVec::zero(), Some(ctx.op_tiebreak)));
            };
            let steps = layout_steps(&layout)?;
            if !can_materialize_layout(&layout, &steps) {
                let inf_vec = CostVec::new(
                    f64::INFINITY,
                    f64::INFINITY,
                    f64::INFINITY,
                    f64::INFINITY,
                    f64::INFINITY,
                );
                return Ok((inf_vec, Some(f64::INFINITY)));
            }
            let out_n = numel(shape_at(0)?)?;
            let step_count = steps.len() as f64;
            let mem = step_count * out_n as f64 * dt * 0.15;
            let has_copy = steps.iter().any(|s| matches!(s, Step::Permute));
            let vec = CostVec::new(
                0.0,
                mem,
                if steps.is_empty() { 0.0 } else { 1.0 },
                if has_copy { 1.0 } else { 0.0 },
                if has_copy { out_n as f64 * dt } else { 0.0 },
            );
            return Ok((
                vec,
                Some(mem * ctx.work_scale + step_count * ctx.op_tiebreak),
            ));
        }
        "expand" => {
            let in_shape = shape_at(0)?.clone();
            let sizes: Vec<Attr> = match node.attrs.first() {
                Some(Attr::Tuple(items)) => items.clone(),
                _ => Vec::new(),
            };
            let mut out_shape = in_shape.clone();
            let sizes_are_ints = !sizes.is_empty()
                && sizes
                    .iter()
                    .all(|item| matches!(item, Attr::Int(value) if *value >= -1));
            if sizes_are_ints {
                let size_values: Vec<i64> = sizes
                    .iter()
                    .map(|item| match item {
                        Attr::Int(value) => *value,
                        _ => unreachable!("checked above"),
                    })
                    .collect();
                let (lead, aligned): (Vec<i64>, Vec<i64>) = if size_values.len() < in_shape.len() {
                    let split = in_shape.len() - size_values.len();
                    (in_shape[..split].to_vec(), in_shape[split..].to_vec())
                } else {
                    let mut aligned = vec![1i64; size_values.len() - in_shape.len()];
                    aligned.extend_from_slice(&in_shape);
                    (Vec::new(), aligned)
                };
                let target: Vec<i64> = size_values
                    .iter()
                    .enumerate()
                    .map(|(index, size)| if *size == -1 { aligned[index] } else { *size })
                    .collect();
                if target.iter().all(|dim| *dim >= 0) {
                    out_shape = lead;
                    out_shape.extend_from_slice(&target);
                }
            }
            let out_n = numel(&out_shape)?;
            mem_bytes = out_n as f64 * dt * 0.15;
        }
        "flatten" | "unsqueeze" | "squeeze" | "unflatten" | "transpose" | "permute" | "reshape" => {
            let out_n = numel(shape_at(0)?)?;
            mem_bytes = out_n as f64 * dt * 0.15;
        }
        "contiguous" | "clone" => {
            let out_n = numel(shape_at(0)?)?;
            let total = numel(shape_at(0)?)?
                .checked_add(out_n)
                .ok_or_else(|| "copy traffic overflow".to_string())?;
            mem_bytes = total as f64 * dt;
        }
        _ => {}
    }

    // MKT-1382 pairwise epilogue terms, folded into this consumer's cost
    // per distinct child class (see the module docs and the Python twin in
    // `pass_runner._make_enode_cost_fn`). Arithmetic order mirrors the
    // oracle: copies * numel * dtype bytes, distinct arguments in order.
    let want_rebate =
        ctx.epilogue_rebate_copies != 0.0 && ctx.epilogue_consumers.iter().any(|op| op == &node.op);
    let want_reformat =
        ctx.reformat_edge_copies != 0.0 && ctx.reformat_consumers.iter().any(|op| op == &node.op);
    if want_rebate || want_reformat {
        let mut seen: Vec<usize> = Vec::new();
        for (position, &class_index) in node.args.iter().enumerate() {
            if seen.contains(&class_index) {
                continue;
            }
            seen.push(class_index);
            let child = arg_classes[position];
            if child.candidate_ops.is_empty() {
                continue;
            }
            let child_numel = numel(&arg_shapes[position])? as f64;
            if want_rebate
                && child.consumer_owners == 1
                && child
                    .candidate_ops
                    .iter()
                    .all(|op| ctx.epilogue_producers.contains(op))
            {
                mem_bytes -= ctx.epilogue_rebate_copies * child_numel * dt;
            }
            if want_reformat
                && child
                    .candidate_ops
                    .iter()
                    .all(|op| ctx.reformat_producers.contains(op))
            {
                mem_bytes += ctx.reformat_edge_copies * child_numel * dt;
            }
        }
    }

    let (op_launches, layout_copies, peak_live_bytes) = match node.op.as_str() {
        "flatten" | "unsqueeze" | "squeeze" | "unflatten" | "transpose" | "permute" | "reshape" => {
            (0.0, 0.0, 0.0)
        }
        "contiguous" | "clone" => {
            let out_bytes = numel(shape_at(0)?)? as f64 * dt;
            (1.0, 1.0, out_bytes)
        }
        "gelu" => {
            let out_bytes = numel(shape_at(0)?)? as f64 * dt;
            (1.0, 1.0, out_bytes)
        }
        "gelu_tanh" => {
            let out_bytes = numel(shape_at(0)?)? as f64 * dt;
            (1.0, 0.0, out_bytes)
        }
        "conv2d" => {
            let out_bytes = conv2d_out_bytes.unwrap_or_else(|| {
                arg_shapes
                    .first()
                    .and_then(|s| numel(s).ok())
                    .map_or(0.0, |n| n as f64 * dt)
            });
            let mut launches = 1.0;
            let mut copies = 0.0;
            if let (Some(weight_s), Ok(vals)) = (arg_shapes.get(1), first_ints(&node.attrs, 7)) {
                let groups = i128::from(vals[6]);
                if weight_s.len() == 4 && groups >= 16 {
                    let out_c = i128::from(weight_s[0]);
                    let in_c_per_g = i128::from(weight_s[1]);
                    if in_c_per_g == 1
                        && out_c > groups
                        && out_c % groups == 0
                        && (out_c / groups) <= 8
                    {
                        launches = groups as f64;
                        copies = 1.0;
                    }
                }
            }
            (launches, copies, out_bytes)
        }
        _ => {
            let out_bytes = arg_shapes
                .first()
                .and_then(|s| numel(s).ok())
                .map_or(0.0, |n| n as f64 * dt);
            (1.0, 0.0, out_bytes)
        }
    };

    let vec = CostVec::new(
        flops,
        mem_bytes,
        op_launches,
        layout_copies,
        peak_live_bytes,
    );
    Ok((vec, None))
}

fn price_one(node: &CostNode, classes: &[CostClass], ctx: &CostContext) -> Result<f64, String> {
    let (vec, override_scalar) = price_one_inner(node, classes, ctx)?;
    Ok(override_scalar.unwrap_or_else(|| vec.to_scalar(ctx.work_scale, ctx.op_tiebreak)))
}

/// Price a single e-node onto the 5-axis [`CostVec`].
pub fn price_one_vec(
    node: &CostNode,
    classes: &[CostClass],
    ctx: &CostContext,
) -> Result<CostVec, String> {
    let (vec, _) = price_one_inner(node, classes, ctx)?;
    Ok(vec)
}

/// Price every node onto a 5-axis [`CostVec`], or decline the batch with the first reason.
pub fn price_nodes_vec(
    nodes: &[CostNode],
    classes: &[CostClass],
    ctx: &CostContext,
) -> Result<Vec<CostVec>, String> {
    let mut prices = Vec::with_capacity(nodes.len());
    for node in nodes {
        prices.push(price_one_vec(node, classes, ctx)?);
    }
    Ok(prices)
}

/// Compute the 5-axis [`CostVec`] for an extracted DAG selection, reusing
/// [`crate::extract_dag::peak_live_memory`] for `peak_live_bytes`.
pub fn dag_cost_vec(
    island: &crate::extract_dag::Island,
    selection: &[Option<usize>],
    node_costs: &[CostVec],
) -> CostVec {
    let mut acc = CostVec::zero();
    for chosen in selection.iter().flatten() {
        if let Some(nc) = node_costs.get(*chosen) {
            acc.flops += nc.flops;
            acc.mem_bytes += nc.mem_bytes;
            acc.op_launches += nc.op_launches;
            acc.layout_copies += nc.layout_copies;
        }
    }
    acc.peak_live_bytes = crate::extract_dag::peak_live_memory(island, selection);
    acc
}

/// Price every node, or decline the whole batch with the first reason.
///
/// The batch is all-or-nothing mirroring the oracle: the bridge either
/// prices the entire island natively or re-prices it in Python, so a single
/// declined node never mixes two pricings inside one extraction.
pub fn price_nodes(
    nodes: &[CostNode],
    classes: &[CostClass],
    ctx: &CostContext,
) -> Result<Vec<f64>, String> {
    let mut prices = Vec::with_capacity(nodes.len());
    for node in nodes {
        prices.push(price_one(node, classes, ctx)?);
    }
    Ok(prices)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ctx() -> CostContext {
        CostContext::new(
            vec![("B".to_string(), 3), ("S".to_string(), 5)],
            1e-9,
            1e-5,
            1e-7,
        )
    }

    fn class(shape: Option<Vec<CostDim>>, dtype: Option<&str>, is_const: bool) -> CostClass {
        CostClass {
            shape,
            dtype_tag: dtype.map(str::to_string),
            dtype_known: dtype.is_some(),
            is_const,
            candidate_ops: Vec::new(),
            consumer_owners: 0,
        }
    }

    fn fusion_ctx() -> CostContext {
        ctx().with_fusion(
            vec!["matmul".to_string(), "conv2d".to_string()],
            vec![
                "add".to_string(),
                "relu".to_string(),
                "gelu".to_string(),
                "silu".to_string(),
                "sigmoid".to_string(),
                "sub".to_string(),
            ],
            2.0,
            vec![
                "layout".to_string(),
                "permute".to_string(),
                "transpose".to_string(),
                "contiguous".to_string(),
                "clone".to_string(),
            ],
            vec![
                "matmul".to_string(),
                "conv2d".to_string(),
                "sdpa".to_string(),
            ],
            2.0,
        )
    }

    fn summary_class(shape: &[i64], candidate_ops: &[&str], consumer_owners: usize) -> CostClass {
        CostClass {
            shape: Some(shape.iter().map(|v| CostDim::Int(*v)).collect()),
            dtype_tag: Some("torch.float32".to_string()),
            dtype_known: true,
            is_const: false,
            candidate_ops: candidate_ops.iter().map(|op| op.to_string()).collect(),
            consumer_owners,
        }
    }

    fn ints(values: &[i64]) -> Option<Vec<CostDim>> {
        Some(values.iter().map(|value| CostDim::Int(*value)).collect())
    }

    fn node(op: &str, args: &[usize], attrs: Vec<Attr>) -> CostNode {
        CostNode {
            op: op.to_string(),
            args: args.to_vec(),
            attrs,
        }
    }

    #[test]
    fn dtype_table_matches_oracle() {
        assert_eq!(dtype_bytes(Some("torch.float64"), true), 8);
        assert_eq!(dtype_bytes(Some("torch.float32"), true), 4);
        assert_eq!(dtype_bytes(Some("float16"), true), 2);
        assert_eq!(dtype_bytes(Some("torch.bfloat16"), true), 2);
        assert_eq!(dtype_bytes(Some("torch.int64"), true), 8);
        assert_eq!(dtype_bytes(Some("torch.bool"), true), 1);
        assert_eq!(dtype_bytes(Some("torch.float8_e4m3fn"), true), 1);
        assert_eq!(dtype_bytes(Some("torch.float8_e5m2"), true), 1);
        assert_eq!(dtype_bytes(Some("torch.complex64"), true), 8);
        assert_eq!(dtype_bytes(Some("torch.complex128"), true), 16);
        assert_eq!(dtype_bytes(Some("torch.unknown_dtype"), true), 4);
        // Mirror strings never hit the table in the oracle.
        assert_eq!(dtype_bytes(Some("torch.float64"), false), 4);
        assert_eq!(dtype_bytes(None, true), 4);
        assert_eq!(dtype_bytes(None, false), 4);
    }

    #[test]
    fn resolve_dim_matches_oracle() {
        let context = ctx();
        assert_eq!(resolve_dim(&CostDim::Int(0), &context).unwrap(), 1);
        assert_eq!(resolve_dim(&CostDim::Int(-3), &context).unwrap(), 1);
        assert_eq!(resolve_dim(&CostDim::Int(7), &context).unwrap(), 7);
        assert_eq!(
            resolve_dim(&CostDim::Symbol("B".to_string()), &context).unwrap(),
            3
        );
        assert_eq!(
            resolve_dim(&CostDim::Symbol("unbound".to_string()), &context).unwrap(),
            64
        );
        assert_eq!(
            resolve_dim(
                &CostDim::Mono {
                    coeff: 2,
                    factors: vec![("B".to_string(), 1), ("S".to_string(), 1)],
                },
                &context
            )
            .unwrap(),
            30
        );
        assert_eq!(
            resolve_dim(
                &CostDim::Mono {
                    coeff: 2,
                    factors: vec![("B".to_string(), 1), ("unbound".to_string(), 1)],
                },
                &context
            )
            .unwrap(),
            64
        );
        assert_eq!(resolve_dim(&CostDim::Default, &context).unwrap(), 64);
    }

    #[test]
    fn matmul_flops_port_matches_oracle() {
        assert_eq!(matmul_flops(&[], &[1]).unwrap(), 0.0);
        assert_eq!(matmul_flops(&[8], &[8]).unwrap(), 16.0);
        assert_eq!(matmul_flops(&[4, 8], &[8]).unwrap(), 2.0 * 4.0 * 8.0);
        // Batched: batch 2x3 broadcast, m=4, n=16, k=8.
        assert_eq!(
            matmul_flops(&[2, 1, 4, 8], &[3, 8, 16]).unwrap(),
            2.0 * 6.0 * 4.0 * 16.0 * 8.0
        );
        assert_eq!(
            matmul_flops(&[4, 8], &[8, 16]).unwrap(),
            2.0 * 4.0 * 16.0 * 8.0
        );
        // Vector branch (len(b) == 1): the oracle's stepwise `2.0 * m * k`
        // rounds float(m) first. For m = 2^53 + 1 and k = 3 that lands one
        // ulp below the exact product's single rounding — pin the stepwise
        // value (and that it is not the exact-product value).
        let huge = 9_007_199_254_740_993i64; // 2^53 + 1
        let stepwise = matmul_flops(&[huge, 8], &[3]).unwrap();
        assert_eq!(stepwise, 54_043_195_528_445_952.0f64);
        assert_ne!(stepwise, (2 * i128::from(huge) * 3) as f64);
    }

    #[test]
    fn leaf_scalar_and_const_short_circuits() {
        let context = ctx();
        let classes = vec![
            class(ints(&[4]), Some("torch.float32"), true),
            class(ints(&[4]), Some("torch.float32"), false),
        ];
        assert_eq!(
            price_nodes(&[node("leaf", &[], vec![])], &classes, &context).unwrap(),
            vec![0.0]
        );
        assert_eq!(
            price_nodes(
                &[node("scalar", &[], vec![Attr::Float(1.5f64.to_bits())])],
                &classes,
                &context
            )
            .unwrap(),
            vec![0.0]
        );
        // All-constant args fold to the const-op cost, even for unknown ops.
        assert_eq!(
            price_nodes(&[node("matmul", &[0, 0], vec![])], &classes, &context).unwrap(),
            vec![1e-7]
        );
        // One non-const arg prices normally.
        let priced = price_nodes(&[node("neg", &[1], vec![])], &classes, &context).unwrap();
        assert_eq!(priced, vec![(4.0 + 8.0 * 4.0) * 1e-9 + 1e-5]);
    }

    #[test]
    fn representative_branch_prices() {
        let context = ctx();
        let classes = vec![
            class(ints(&[4, 8]), Some("torch.float32"), false), // 0: a
            class(ints(&[8, 16]), Some("torch.float64"), false), // 1: b (dt from arg0)
            class(ints(&[16]), Some("torch.float16"), false),   // 2: c
            class(None, None, false),                           // 3: unknown shape
        ];
        let tie = 1e-5;
        let cases: Vec<(CostNode, f64)> = vec![
            // matmul (4,8)x(8,16): flops 2*4*16*8=1024; mem (32+128+64)*4=896
            (
                node("matmul", &[0, 1], vec![]),
                (1024.0 + 896.0) * 1e-9 + tie,
            ),
            // cat axis1: out (4,16)=64 flops; mem (32+32+64)*4=512
            (
                node("cat", &[0, 0], vec![Attr::Int(1)]),
                (64.0 + 512.0) * 1e-9 + tie,
            ),
            // slice (1,0,2): source (4,2)=8; mem 8*4*0.15
            (
                node(
                    "slice",
                    &[0],
                    vec![Attr::Int(1), Attr::Int(0), Attr::Int(2)],
                ),
                8.0 * 4.0 * 0.15 * 1e-9 + tie,
            ),
            // select axis 9 out of range: full input at view rate
            (
                node("select", &[0], vec![Attr::Int(9)]),
                32.0 * 4.0 * 0.15 * 1e-9 + tie,
            ),
            // unknown-shape operand: (64,64) default in elementwise traffic
            (
                node("add", &[3, 0], vec![]),
                (4096.0 + (4096.0 + 32.0 + 4096.0) * 4.0) * 1e-9 + tie,
            ),
            // flatten family at view rate on arg0 numel
            (
                node("reshape", &[0], vec![Attr::Tuple(vec![Attr::Int(8)])]),
                32.0 * 4.0 * 0.15 * 1e-9 + tie,
            ),
            // contiguous: in+out copy
            (node("clone", &[0], vec![]), (64.0 * 4.0) * 1e-9 + tie),
            // unknown op: tiebreak only
            (node("frobnicate", &[0], vec![]), tie),
            // add with no args: default extent 64
            (node("add", &[], vec![]), (64.0 + 64.0 * 4.0) * 1e-9 + tie),
        ];
        for (case, want) in cases {
            let got = price_nodes(std::slice::from_ref(&case), &classes, &context).unwrap();
            assert_eq!(got, vec![want], "op {}", case.op);
        }
    }

    #[test]
    fn conv_and_sdpa_and_layer_norm_prices() {
        let context = ctx();
        let classes = vec![
            class(ints(&[2, 3, 8, 8]), Some("torch.float32"), false), // img
            class(ints(&[16, 3, 3, 3]), Some("torch.float32"), false), // weight
            class(ints(&[16]), Some("torch.float32"), false),         // bias
            class(ints(&[2, 4, 8, 16]), Some("torch.float32"), false), // q
            class(ints(&[2, 4, 8, 16]), Some("torch.float32"), false), // k
            class(ints(&[2, 4, 8, 8]), Some("torch.float32"), false), // v
            class(ints(&[8]), Some("torch.float32"), false),          // lnw
            class(ints(&[16]), Some("torch.float32"), false),         // rank1
        ];
        let tie = 1e-5;
        // conv 1x1/s1/p1: out (2,16,8,8); flops 2*2*16*64*3*9; mem in+out.
        let conv_attrs: Vec<Attr> = vec![1, 1, 1, 1, 1, 1, 1]
            .into_iter()
            .map(Attr::Int)
            .collect();
        let conv = node("conv2d", &[0, 1, 2], conv_attrs);
        let want_flops = 2.0 * 2.0 * 16.0 * 64.0 * 3.0 * 9.0;
        let want_mem = (384.0 + 432.0 + 16.0 + 2048.0) * 4.0;
        assert_eq!(
            price_nodes(std::slice::from_ref(&conv), &classes, &context).unwrap(),
            vec![(want_flops + want_mem) * 1e-9 + tie]
        );
        // Rank-mismatched conv: zero work + tiebreak.
        let bad = node("conv2d", &[7, 7], (0..7).map(Attr::Int).collect());
        assert_eq!(
            price_nodes(std::slice::from_ref(&bad), &classes, &context).unwrap(),
            vec![tie]
        );
        // sdpa: batch 2*4=8, scores 8*8*8=512; flops 512*(32+5+16)
        let sdpa = node("sdpa", &[3, 4, 5], vec![]);
        let sdpa_flops = 512.0 * (2.0 * 16.0 + 5.0 + 2.0 * 8.0);
        let sdpa_mem = (1024.0 + 1024.0 + 512.0 + 512.0) * 4.0;
        assert_eq!(
            price_nodes(std::slice::from_ref(&sdpa), &classes, &context).unwrap(),
            vec![(sdpa_flops + sdpa_mem) * 1e-9 + tie]
        );
        // Rank-1 sdpa: zero work fallback.
        let sdpa1 = node("sdpa", &[7, 7, 7], vec![]);
        assert_eq!(
            price_nodes(std::slice::from_ref(&sdpa1), &classes, &context).unwrap(),
            vec![tie]
        );
        // layer_norm over (2,4,8,16) with weight: 5*1024 flops.
        let ln = node("layer_norm", &[3, 6, 6], vec![]);
        let ln_flops = 5.0 * 1024.0;
        let ln_mem = (1024.0 + 8.0 + 8.0 + 1024.0) * 4.0;
        assert_eq!(
            price_nodes(std::slice::from_ref(&ln), &classes, &context).unwrap(),
            vec![(ln_flops + ln_mem) * 1e-9 + tie]
        );
        // group_norm over (2,4,8,16) with weight and bias: 5*1024 flops.
        let gn = node("group_norm", &[3, 6, 6], vec![]);
        assert_eq!(
            price_nodes(std::slice::from_ref(&gn), &classes, &context).unwrap(),
            vec![(ln_flops + ln_mem) * 1e-9 + tie]
        );
        // batch_norm shares the norm rate.
        let bn = node("batch_norm", &[3, 6, 6], vec![]);
        assert_eq!(
            price_nodes(std::slice::from_ref(&bn), &classes, &context).unwrap(),
            vec![(ln_flops + ln_mem) * 1e-9 + tie]
        );
        // conv1d: in (2, 3, 8), w (16, 3, 3), stride=2, pad=1, dil=1, groups=1 => out_l=4
        let c1_classes = vec![
            class(ints(&[2, 3, 8]), Some("torch.float32"), false),
            class(ints(&[16, 3, 3]), Some("torch.float32"), true),
            class(ints(&[16]), Some("torch.float32"), true),
            class(ints(&[8]), Some("torch.float32"), false),
        ];
        let c1_attrs = vec![Attr::Int(2), Attr::Int(1), Attr::Int(1), Attr::Int(1)];
        let c1 = node("conv1d", &[0, 1, 2], c1_attrs);
        let c1_flops = 2.0 * 2.0 * 16.0 * 4.0 * 3.0 * 3.0;
        let c1_mem = (48.0 + 144.0 + 16.0 + 128.0) * 4.0;
        assert_eq!(
            price_nodes(std::slice::from_ref(&c1), &c1_classes, &context).unwrap(),
            vec![(c1_flops + c1_mem) * 1e-9 + tie]
        );
        let c1_bad = node("conv1d", &[3, 3], vec![Attr::Int(1); 4]);
        assert_eq!(
            price_nodes(std::slice::from_ref(&c1_bad), &c1_classes, &context).unwrap(),
            vec![tie]
        );
        // conv_transpose2d: in (2, 3, 8, 8), w (3, 16, 3, 3), stride=(1,1), pad=(0,0), out_pad=(0,0), groups=1, dil=(1,1) => out=(2,16,10,10)
        let tc_classes = vec![
            class(ints(&[2, 3, 8, 8]), Some("torch.float32"), false),
            class(ints(&[3, 16, 3, 3]), Some("torch.float32"), true),
        ];
        let tconv = node(
            "conv_transpose2d",
            &[0, 1],
            vec![
                Attr::Int(1),
                Attr::Int(1),
                Attr::Int(0),
                Attr::Int(0),
                Attr::Int(0),
                Attr::Int(0),
                Attr::Int(1),
                Attr::Int(1),
                Attr::Int(1),
            ],
        );
        let tconv_flops = 2.0 * 2.0 * 16.0 * 10.0 * 10.0 * 3.0 * 3.0 * 3.0;
        let tconv_mem = (384.0 + 432.0 + 3200.0) * 4.0;
        assert_eq!(
            price_nodes(std::slice::from_ref(&tconv), &tc_classes, &context).unwrap(),
            vec![(tconv_flops + tconv_mem) * 1e-9 + tie]
        );
        let tconv_bad = node("conv_transpose2d", &[7, 7], vec![Attr::Int(1); 9]);
        assert_eq!(
            price_nodes(std::slice::from_ref(&tconv_bad), &classes, &context).unwrap(),
            vec![tie]
        );
        // conv3d: in (1, 2, 4, 4, 4), w (4, 2, 3, 3, 3), stride=1, pad=1, dil=1, groups=1 => out=(1,4,4,4,4)
        let c3_classes = vec![
            class(ints(&[1, 2, 4, 4, 4]), Some("torch.float32"), false),
            class(ints(&[4, 2, 3, 3, 3]), Some("torch.float32"), true),
            class(ints(&[4]), Some("torch.float32"), false),
        ];
        let c3 = node(
            "conv3d",
            &[0, 1],
            vec![
                Attr::Int(1),
                Attr::Int(1),
                Attr::Int(1),
                Attr::Int(1),
                Attr::Int(1),
                Attr::Int(1),
                Attr::Int(1),
                Attr::Int(1),
                Attr::Int(1),
                Attr::Int(1),
            ],
        );
        let c3_flops = 2.0 * 1.0 * 4.0 * 4.0 * 4.0 * 4.0 * 2.0 * 3.0 * 3.0 * 3.0;
        let c3_mem = (128.0 + 216.0 + 256.0) * 4.0;
        assert_eq!(
            price_nodes(std::slice::from_ref(&c3), &c3_classes, &context).unwrap(),
            vec![(c3_flops + c3_mem) * 1e-9 + tie]
        );
        let c3_bad = node("conv3d", &[2, 2], vec![Attr::Int(1); 10]);
        assert_eq!(
            price_nodes(std::slice::from_ref(&c3_bad), &c3_classes, &context).unwrap(),
            vec![tie]
        );
    }

    #[test]
    fn expand_prices() {
        let context = ctx();
        let classes = vec![class(ints(&[4, 8]), Some("torch.float32"), false)];
        let tie = 1e-5;
        // Tuple sizes (4,16): output extent 64 at view rate.
        let wide = node(
            "expand",
            &[0],
            vec![Attr::Tuple(vec![Attr::Int(4), Attr::Int(16)])],
        );
        assert_eq!(
            price_nodes(std::slice::from_ref(&wide), &classes, &context).unwrap(),
            vec![64.0 * 4.0 * 0.15 * 1e-9 + tie]
        );
        // -1 keeps the input extent.
        let inferred = node(
            "expand",
            &[0],
            vec![Attr::Tuple(vec![Attr::Int(-1), Attr::Int(8)])],
        );
        assert_eq!(
            price_nodes(std::slice::from_ref(&inferred), &classes, &context).unwrap(),
            vec![32.0 * 4.0 * 0.15 * 1e-9 + tie]
        );
        // Symbolic size: condition fails, input extent priced.
        let symbolic = node(
            "expand",
            &[0],
            vec![Attr::Tuple(vec![Attr::Str("B".to_string()), Attr::Int(8)])],
        );
        assert_eq!(
            price_nodes(std::slice::from_ref(&symbolic), &classes, &context).unwrap(),
            vec![32.0 * 4.0 * 0.15 * 1e-9 + tie]
        );
        // Flat (non-tuple) sizes: oracle reads no sizes, input priced.
        let flat = node("expand", &[0], vec![Attr::Int(4), Attr::Int(16)]);
        assert_eq!(
            price_nodes(std::slice::from_ref(&flat), &classes, &context).unwrap(),
            vec![32.0 * 4.0 * 0.15 * 1e-9 + tie]
        );
    }

    #[test]
    fn layout_prices_and_declines() {
        let context = ctx();
        let classes = vec![class(ints(&[4, 8]), Some("torch.float32"), false)];
        let identity = Layout::identity(&[SymDim::Int(4), SymDim::Int(8)]).unwrap();
        let priced = price_nodes(
            &[node("layout", &[0], identity.to_attrs())],
            &classes,
            &context,
        )
        .unwrap();
        // Identity layout materialises zero steps: tiebreak-free zero.
        assert_eq!(priced, vec![0.0]);

        let permuted = identity.permute(&[1, 0]).unwrap();
        let priced = price_nodes(
            &[node("layout", &[0], permuted.to_attrs())],
            &classes,
            &context,
        )
        .unwrap();
        // One permute step at the view rate.
        assert_eq!(priced, vec![1.0 * 32.0 * 4.0 * 0.15 * 1e-9 + 1.0 * 1e-5]);

        // Malformed attrs decode to no layout: bare tiebreak.
        let priced = price_nodes(
            &[node("layout", &[0], vec![Attr::Int(1), Attr::Int(2)])],
            &classes,
            &context,
        )
        .unwrap();
        assert_eq!(priced, vec![1e-5]);

        // Symbolic isolable reshape step: prices finitely; entangled B*S declines to inf.
        let sym = Layout::identity(&[
            SymDim::Mono {
                coeff: 1,
                factors: vec![("B".to_string(), 1)],
            },
            SymDim::Int(8),
        ])
        .unwrap();
        let flat = sym.flatten(0, 1).unwrap();
        let priced =
            price_nodes(&[node("layout", &[0], flat.to_attrs())], &classes, &context).unwrap();
        assert!(priced[0].is_finite());

        let entangled = Layout::identity(&[
            SymDim::Mono {
                coeff: 1,
                factors: vec![("B".to_string(), 1), ("S".to_string(), 1)],
            },
            SymDim::Int(768),
        ])
        .unwrap()
        .unflatten(
            0,
            &[
                SymDim::Mono {
                    coeff: 1,
                    factors: vec![("B".to_string(), 1)],
                },
                SymDim::Mono {
                    coeff: 1,
                    factors: vec![("S".to_string(), 1)],
                },
            ],
        )
        .unwrap();
        let ent_priced = price_nodes(
            &[node("layout", &[0], entangled.to_attrs())],
            &classes,
            &context,
        )
        .unwrap();
        assert_eq!(ent_priced, vec![f64::INFINITY]);
    }

    #[test]
    fn declines_are_explicit() {
        let context = ctx();
        let classes = vec![
            class(ints(&[4, 8]), Some("torch.float32"), false),
            class(ints(&[16]), Some("torch.float32"), false),
            class(ints(&[2, 3, 8, 8]), Some("torch.float32"), false),
            class(ints(&[16, 3, 3, 3]), Some("torch.float32"), false),
            class(ints(&[2, 3, 8]), Some("torch.float32"), false),
            class(ints(&[1, 2, 4, 4, 4]), Some("torch.float32"), false),
        ];
        let stride_zero = vec![
            Attr::Int(0),
            Attr::Int(1),
            Attr::Int(1),
            Attr::Int(1),
            Attr::Int(1),
            Attr::Int(1),
            Attr::Int(1),
        ];
        let declined: Vec<CostNode> = vec![
            node("matmul", &[0], vec![]),
            node("relu", &[], vec![]),
            node("cat", &[0, 1], vec![Attr::Int(1)]),
            node(
                "slice",
                &[0],
                vec![Attr::Int(7), Attr::Int(0), Attr::Int(1)],
            ),
            node("slice", &[0], vec![Attr::Int(0)]),
            node(
                "conv1d",
                &[4, 4],
                vec![Attr::Int(0), Attr::Int(0), Attr::Int(1), Attr::Int(1)],
            ),
            node("conv2d", &[2, 3], stride_zero),
            node("conv3d", &[5, 5], vec![Attr::Int(0); 10]),
            node("conv_transpose2d", &[2, 3], vec![Attr::Int(0); 9]),
            node("sdpa", &[0, 0], vec![]),
        ];
        for case in &declined {
            assert!(
                price_nodes(std::slice::from_ref(case), &classes, &context).is_err(),
                "op {} must decline",
                case.op
            );
        }
        // Batch decline is all-or-nothing.
        assert!(price_nodes(&declined, &classes, &context).is_err());
    }

    #[test]
    fn int_attribute_decoding() {
        assert_eq!(int_value(&Attr::Int(-2)).unwrap(), -2);
        assert_eq!(int_value(&Attr::Float(3.7f64.to_bits())).unwrap(), 3);
        assert_eq!(int_value(&Attr::Float((-2.9f64).to_bits())).unwrap(), -2);
        assert_eq!(int_value(&Attr::Str(" 42 ".to_string())).unwrap(), 42);
        assert_eq!(int_value(&Attr::Str("1_0".to_string())).unwrap(), 10);
        assert!(int_value(&Attr::Str("B".to_string())).is_err());
        assert!(int_value(&Attr::Tuple(vec![])).is_err());
        assert!(int_value(&Attr::Other("True".to_string())).is_err());
        assert!(int_value(&Attr::Float(f64::INFINITY.to_bits())).is_err());
    }

    #[test]
    fn epilogue_rebate_on_eligible_and_ineligible_edges() {
        let context = fusion_ctx();
        // Producer class (4,16) with a single matmul candidate and one
        // consumer owner: relu is rebated 2 copies of the intermediate.
        let eligible = vec![
            summary_class(&[4, 16], &["matmul"], 1),
            class(ints(&[16]), Some("torch.float32"), false),
        ];
        let relu = node("relu", &[0], vec![]);
        let legacy = price_nodes(std::slice::from_ref(&relu), &eligible, &ctx()).unwrap();
        let rebated = price_nodes(std::slice::from_ref(&relu), &eligible, &context).unwrap();
        assert_eq!(legacy, vec![(64.0 + 512.0) * 1e-9 + 1e-5]);
        assert_eq!(
            rebated,
            vec![(64.0 + (512.0 - 2.0 * 64.0 * 4.0)) * 1e-9 + 1e-5]
        );

        // Mixed producer candidates: no rebate.
        let mixed = vec![summary_class(&[4, 16], &["matmul", "neg"], 1)];
        assert_eq!(
            price_nodes(std::slice::from_ref(&relu), &mixed, &context).unwrap(),
            legacy
        );
        // Two consumer owners: the intermediate materialises, no rebate.
        let shared = vec![summary_class(&[4, 16], &["matmul"], 2)];
        assert_eq!(
            price_nodes(std::slice::from_ref(&relu), &shared, &context).unwrap(),
            legacy
        );
        // A non-epilogue consumer never rebates.
        let mul = node("mul", &[0, 1], vec![]);
        let mul_legacy = price_nodes(std::slice::from_ref(&mul), &eligible, &ctx()).unwrap();
        assert_eq!(
            price_nodes(std::slice::from_ref(&mul), &eligible, &context).unwrap(),
            mul_legacy
        );
        // Add with the producer as its first operand rebates once per
        // distinct child class even when the operand repeats.
        let add = node("add", &[0, 0], vec![]);
        let add_priced = price_nodes(std::slice::from_ref(&add), &eligible, &context).unwrap();
        // add: flops 64, mem (64 + 64 + 64) * 4 = 768, rebate 512.
        assert_eq!(add_priced, vec![(64.0 + (768.0 - 512.0)) * 1e-9 + 1e-5]);
    }

    #[test]
    fn reformat_charge_on_materialiser_edges() {
        let context = fusion_ctx();
        // Contraction reading a transpose-materialised (8,1024) child.
        let classes = vec![
            summary_class(&[8, 1024], &["transpose"], 1),
            class(ints(&[1024, 8]), Some("torch.float32"), false),
        ];
        let matmul = node("matmul", &[0, 1], vec![]);
        let legacy = price_nodes(std::slice::from_ref(&matmul), &classes, &ctx()).unwrap();
        let charged = price_nodes(std::slice::from_ref(&matmul), &classes, &context).unwrap();
        // matmul: flops 2*8*8*1024 = 131072; mem (8192+8192+64)*4 = 65792.
        assert_eq!(legacy, vec![(131072.0 + 65792.0) * 1e-9 + 1e-5]);
        assert_eq!(
            charged,
            vec![(131072.0 + (65792.0 + 2.0 * 8192.0 * 4.0)) * 1e-9 + 1e-5]
        );

        // Mixed child candidates (transpose or leaf): no charge.
        let mixed = vec![
            summary_class(&[8, 1024], &["leaf", "transpose"], 1),
            class(ints(&[1024, 8]), Some("torch.float32"), false),
        ];
        assert_eq!(
            price_nodes(std::slice::from_ref(&matmul), &mixed, &context).unwrap(),
            legacy
        );
        // No summary fields (legacy descriptors): no charge.
        let bare = vec![
            class(ints(&[8, 1024]), Some("torch.float32"), false),
            class(ints(&[1024, 8]), Some("torch.float32"), false),
        ];
        assert_eq!(
            price_nodes(std::slice::from_ref(&matmul), &bare, &context).unwrap(),
            legacy
        );
    }

    #[test]
    fn ortho_mul_and_distortion_cost_decide_rotation() {
        let classes = vec![
            class(ints(&[4, 32]), Some("torch.float32"), false),
            class(ints(&[32, 32]), Some("torch.float32"), true),
            class(ints(&[32, 32]), Some("torch.float32"), true),
        ];
        let mut penalties = HashMap::new();
        penalties.insert(1usize, 5.0);
        let context = ctx().with_ortho_distortion(penalties);
        let runtime_ortho = node("ortho_mul", &[0, 2], vec![]);
        let folded_weight = node("ortho_mul_in", &[1, 2], vec![]);
        let prices = price_nodes(&[runtime_ortho, folded_weight], &classes, &context).unwrap();
        assert!(prices[0] > 0.0);
        assert!(prices[1] >= 5.0);
    }

    #[test]
    fn cost_vec_dominance_combine_and_dag_peak_memory() {
        let a = CostVec::new(100.0, 200.0, 1.0, 0.0, 64.0);
        let b = CostVec::new(100.0, 250.0, 1.0, 0.0, 64.0);
        let c = CostVec::new(80.0, 300.0, 2.0, 1.0, 128.0);
        assert!(a.dominates(&b));
        assert!(!b.dominates(&a));
        assert!(!a.dominates(&a));
        assert!(!a.dominates(&c));
        assert!(!c.dominates(&a));
        assert!(!CostVec::new(f64::NAN, 0.0, 0.0, 0.0, 0.0).dominates(&a));

        assert_eq!(
            a.combine_dag(&c),
            CostVec::new(180.0, 500.0, 3.0, 1.0, 128.0)
        );
        assert_eq!(a.to_scalar(1e-9, 1e-5), 300.0 * 1e-9 + 1e-5);

        let classes = vec![
            class(ints(&[4, 16]), Some("torch.float32"), false),
            class(ints(&[16, 32]), Some("torch.float32"), true),
        ];
        let nodes = vec![
            node("leaf", &[], vec![]),
            node("matmul", &[0, 1], vec![]),
            node("contiguous", &[0], vec![]),
            node("reshape", &[0], vec![]),
        ];
        let vecs = price_nodes_vec(&nodes, &classes, &ctx()).unwrap();
        assert_eq!(vecs[0], CostVec::zero());
        assert_eq!(vecs[1].op_launches, 1.0);
        assert_eq!(vecs[1].layout_copies, 0.0);
        assert_eq!(vecs[2].op_launches, 1.0);
        assert_eq!(vecs[2].layout_copies, 1.0);
        assert_eq!(vecs[3].op_launches, 0.0);

        let island = crate::extract_dag::Island {
            num_classes: 2,
            nodes: vec![
                crate::extract_dag::NodeSpec {
                    class: 0,
                    cost: 0.0,
                    children: vec![],
                    refs: vec![],
                },
                crate::extract_dag::NodeSpec {
                    class: 1,
                    cost: 1.0,
                    children: vec![0],
                    refs: vec![0],
                },
            ],
            roots: vec![1],
            class_bytes: vec![256.0, 512.0],
        };
        let dcv = dag_cost_vec(&island, &[Some(0), Some(1)], &[vecs[0], vecs[1]]);
        assert_eq!(dcv.op_launches, 1.0);
        assert!(dcv.peak_live_bytes >= 512.0);
        let roof_vec = CostVec::new(10.0, 100.0, 2.0, 1.0, 512.0);
        let roof = roof_vec.to_roofline_ms(1000.0, 100.0, 0.02, 0.03);
        assert!((roof - 1.07).abs() < 1e-12);
        assert_eq!(roof_vec.to_roofline_ms(0.0, 0.0, 0.02, 0.03), 0.07);
    }

    #[test]
    fn linear_prices_and_invalid_shape_fallback() {
        let classes = vec![
            class(
                Some(vec![CostDim::Int(2), CostDim::Int(8)]),
                Some("torch.float32"),
                false,
            ),
            class(
                Some(vec![CostDim::Int(4), CostDim::Int(8)]),
                Some("torch.float32"),
                true,
            ),
            class(Some(vec![CostDim::Int(4)]), Some("torch.float32"), true),
            class(Some(vec![]), Some("torch.float32"), false),
        ];
        let context = ctx();
        let lin = node("linear", &[0, 1, 2], vec![]);
        let got = price_nodes(std::slice::from_ref(&lin), &classes, &context).unwrap();
        // flops = 2 * 2 * 8 * 4 = 128; mem = (16 + 32 + 4 + 8) * 4 = 240
        assert!(
            (got[0] - ((128.0 + 240.0) * context.work_scale + context.op_tiebreak)).abs() < 1e-12
        );

        let bad_w = node("linear", &[0, 2], vec![]);
        let bad_x = node("linear", &[3, 1], vec![]);
        let bad_got = price_nodes(&[bad_w, bad_x], &classes, &context).unwrap();
        assert!((bad_got[0] - context.op_tiebreak).abs() < 1e-12);
        assert!((bad_got[1] - context.op_tiebreak).abs() < 1e-12);

        let w_scale = node("w_scale", &[1, 2], vec![]);
        let dec = node("decomposed_rms", &[0, 2], vec![]);
        let sp_got = price_nodes(&[w_scale, dec], &classes, &context).unwrap();
        assert_eq!(sp_got[0], 0.0);
        assert!(sp_got[1].is_infinite());
    }

    #[test]
    fn sdpa_bshd_and_ortho_and_activation_prices() {
        let classes = vec![
            class(
                Some(vec![
                    CostDim::Int(2),
                    CostDim::Int(4),
                    CostDim::Int(3),
                    CostDim::Int(8),
                ]),
                Some("torch.float32"),
                false,
            ),
            class(
                Some(vec![CostDim::Int(2), CostDim::Int(4), CostDim::Int(8)]),
                Some("torch.float32"),
                false,
            ),
            class(
                Some(vec![CostDim::Int(8), CostDim::Int(8)]),
                Some("torch.float32"),
                true,
            ),
        ];
        let context = ctx();
        let sdpa_ok = node("sdpa_bshd", &[0, 0, 0], vec![]);
        let sdpa_bad = node("sdpa_bshd", &[1, 1, 1], vec![]);
        let om = node("ortho_mul", &[1, 2], vec![]);
        let om_in = node("ortho_mul_in", &[1, 2], vec![]);
        let om_out = node("ortho_mul_out", &[2, 2], vec![]);
        let act_r = node("relu", &[1], vec![]);
        let act_g = node("gelu", &[1], vec![]);
        let act_s = node("silu", &[1], vec![]);
        let act_sig = node("sigmoid", &[1], vec![]);
        let got = price_nodes(
            &[
                sdpa_ok, sdpa_bad, om, om_in, om_out, act_r, act_g, act_s, act_sig,
            ],
            &classes,
            &context,
        )
        .unwrap();
        assert!(got[0] > context.op_tiebreak);
        assert!((got[1] - context.op_tiebreak).abs() < 1e-12);
        assert!(got[2] > context.op_tiebreak);
        assert!(got[3] >= 0.0);
        assert!(got[4] >= 0.0);
        assert_eq!(got[5], got[6]);
        assert_eq!(got[6], got[7]);
        assert_eq!(got[7], got[8]);
    }

    #[test]
    fn conv1d_conv3d_conv_transpose2d_and_decline_prices() {
        let classes = vec![
            class(
                Some(vec![CostDim::Int(2), CostDim::Int(4), CostDim::Int(8)]),
                Some("torch.float32"),
                false,
            ), // 0: 1d in
            class(
                Some(vec![CostDim::Int(6), CostDim::Int(4), CostDim::Int(3)]),
                Some("torch.float32"),
                true,
            ), // 1: 1d w
            class(
                Some(vec![
                    CostDim::Int(1),
                    CostDim::Int(2),
                    CostDim::Int(4),
                    CostDim::Int(4),
                    CostDim::Int(4),
                ]),
                Some("torch.float32"),
                false,
            ), // 2: 3d in
            class(
                Some(vec![
                    CostDim::Int(3),
                    CostDim::Int(2),
                    CostDim::Int(3),
                    CostDim::Int(3),
                    CostDim::Int(3),
                ]),
                Some("torch.float32"),
                true,
            ), // 3: 3d w
            class(
                Some(vec![
                    CostDim::Int(1),
                    CostDim::Int(4),
                    CostDim::Int(4),
                    CostDim::Int(4),
                ]),
                Some("torch.float32"),
                false,
            ), // 4: 2d in
            class(
                Some(vec![
                    CostDim::Int(4),
                    CostDim::Int(2),
                    CostDim::Int(3),
                    CostDim::Int(3),
                ]),
                Some("torch.float32"),
                true,
            ), // 5: 2d w
            class(Some(vec![CostDim::Int(4)]), Some("torch.float32"), false), // 6: bad rank
        ];
        let context = ctx();
        let c1_ok = node(
            "conv1d",
            &[0, 1],
            vec![Attr::Int(1), Attr::Int(1), Attr::Int(1), Attr::Int(1)],
        );
        let c1_bad = node(
            "conv1d",
            &[6, 1],
            vec![Attr::Int(1), Attr::Int(0), Attr::Int(1), Attr::Int(1)],
        );
        let c3_ok = node(
            "conv3d",
            &[2, 3],
            vec![
                Attr::Int(1),
                Attr::Int(1),
                Attr::Int(1),
                Attr::Int(1),
                Attr::Int(1),
                Attr::Int(1),
                Attr::Int(1),
                Attr::Int(1),
                Attr::Int(1),
                Attr::Int(1),
            ],
        );
        let c3_bad = node(
            "conv3d",
            &[6, 3],
            vec![
                Attr::Int(1),
                Attr::Int(1),
                Attr::Int(1),
                Attr::Int(0),
                Attr::Int(0),
                Attr::Int(0),
                Attr::Int(1),
                Attr::Int(1),
                Attr::Int(1),
                Attr::Int(1),
            ],
        );
        let ct_ok = node(
            "conv_transpose2d",
            &[4, 5],
            vec![
                Attr::Int(2),
                Attr::Int(2),
                Attr::Int(1),
                Attr::Int(1),
                Attr::Int(1),
                Attr::Int(1),
                Attr::Int(1),
                Attr::Int(1),
                Attr::Int(1),
            ],
        );
        let ct_bad = node(
            "conv_transpose2d",
            &[6, 5],
            vec![
                Attr::Int(1),
                Attr::Int(1),
                Attr::Int(0),
                Attr::Int(0),
                Attr::Int(0),
                Attr::Int(0),
                Attr::Int(1),
                Attr::Int(1),
                Attr::Int(1),
            ],
        );
        let got = price_nodes(
            &[c1_ok, c1_bad, c3_ok, c3_bad, ct_ok, ct_bad],
            &classes,
            &context,
        )
        .unwrap();
        assert!(got[0] > context.op_tiebreak);
        assert!((got[1] - context.op_tiebreak).abs() < 1e-12);
        assert!(got[2] > context.op_tiebreak);
        assert!((got[3] - context.op_tiebreak).abs() < 1e-12);
        assert!(got[4] > context.op_tiebreak);
        assert!((got[5] - context.op_tiebreak).abs() < 1e-12);

        // Zero-stride errors
        let c1_z = node(
            "conv1d",
            &[0, 1],
            vec![Attr::Int(0), Attr::Int(0), Attr::Int(1), Attr::Int(1)],
        );
        assert!(price_nodes(&[c1_z], &classes, &context).is_err());
        let c3_z = node(
            "conv3d",
            &[2, 3],
            vec![
                Attr::Int(0),
                Attr::Int(1),
                Attr::Int(1),
                Attr::Int(0),
                Attr::Int(0),
                Attr::Int(0),
                Attr::Int(1),
                Attr::Int(1),
                Attr::Int(1),
                Attr::Int(1),
            ],
        );
        assert!(price_nodes(&[c3_z], &classes, &context).is_err());
        let ct_z = node(
            "conv_transpose2d",
            &[4, 5],
            vec![
                Attr::Int(0),
                Attr::Int(1),
                Attr::Int(0),
                Attr::Int(0),
                Attr::Int(0),
                Attr::Int(0),
                Attr::Int(1),
                Attr::Int(1),
                Attr::Int(1),
            ],
        );
        assert!(price_nodes(&[ct_z], &classes, &context).is_err());
    }

    #[test]
    fn conv3d_ct2d_sdpa_bshd_and_ortho_happy_paths() {
        let cls = |dims: &[i64], dt: &str, is_c: bool| {
            class(
                Some(dims.iter().copied().map(CostDim::Int).collect()),
                Some(dt),
                is_c,
            )
        };
        let classes = vec![
            cls(&[1, 3, 4, 8, 8], "torch.float32", false), // 0: conv3d in
            cls(&[4, 3, 3, 3, 3], "torch.float32", true),  // 1: conv3d w
            cls(&[1, 4, 6, 6], "torch.float32", false),    // 2: ct2d in
            cls(&[4, 2, 3, 3], "torch.float32", true),     // 3: ct2d w
            cls(&[2, 8, 4, 16], "torch.float32", false),   // 4: sdpa_bshd q/k/v
            cls(&[2, 8], "torch.float32", false),          // 5: wrong rank for sdpa_bshd
        ];
        let mut context = ctx();
        context.ortho_distortion.insert(4, 0.25);

        let c3 = node(
            "conv3d",
            &[0, 1],
            vec![
                Attr::Int(1),
                Attr::Int(1),
                Attr::Int(1),
                Attr::Int(1),
                Attr::Int(1),
                Attr::Int(1),
                Attr::Int(1),
                Attr::Int(1),
                Attr::Int(1),
                Attr::Int(1),
            ],
        );
        let ct = node(
            "conv_transpose2d",
            &[2, 3],
            vec![
                Attr::Int(2),
                Attr::Int(2),
                Attr::Int(1),
                Attr::Int(1),
                Attr::Int(0),
                Attr::Int(0),
                Attr::Int(1),
                Attr::Int(1),
                Attr::Int(1),
            ],
        );
        let sb_ok = node("sdpa_bshd", &[4, 4, 4], vec![]);
        let sb_bad = node("sdpa_bshd", &[5, 5, 5], vec![]);
        let o_in = node("ortho_mul_in", &[4], vec![]);
        let o_out = node("ortho_mul_out", &[5], vec![]);
        let act_relu = node("relu", &[4], vec![]);
        let act_silu = node("silu", &[4], vec![]);
        let res = price_nodes(
            &[c3, ct, sb_ok, sb_bad, o_in, o_out, act_relu, act_silu],
            &classes,
            &context,
        )
        .expect("all happy/fallback prices succeed");
        assert!(res[0] > 0.0);
        assert!(res[1] > 0.0);
        assert!(res[2] > 0.0);
        assert!(res[3] >= 0.0);
        assert!(res[4] >= 0.25);
        assert!(res[5] >= 0.0);
        assert!(res[6] > 0.0);
        assert!(res[7] > 0.0);
    }

    #[test]
    fn ortho_mul_price_one_inner_covers_distortion_and_default() {
        let mut context = CostContext::new(vec![], 1.0, 1e-6, 0.5);
        context.ortho_distortion.insert(0, 1.5);
        let c0 = CostClass {
            shape: Some(vec![CostDim::Int(4)]),
            dtype_tag: Some("torch.float32".into()),
            dtype_known: true,
            is_const: false,
            candidate_ops: vec![],
            consumer_owners: 0,
        };
        let classes = vec![c0.clone(), c0];
        let o_in = node("ortho_mul_in", &[0], vec![]);
        let o_out = node("ortho_mul_out", &[1], vec![]);
        let (v_in, s_in) = price_one_inner(&o_in, &classes, &context).expect("ortho_mul_in priced");
        let (v_out, s_out) =
            price_one_inner(&o_out, &classes, &context).expect("ortho_mul_out priced");
        assert_eq!(v_in, CostVec::zero());
        assert_eq!(v_out, CostVec::zero());
        assert!((s_in.unwrap() - 2.0).abs() < 1e-12);
        assert!((s_out.unwrap() - 0.5).abs() < 1e-12);
    }

    #[test]
    fn conv2d_peak_live_bytes_uses_output_shape() {
        let context = CostContext::new(vec![], 1.0, 1e-6, 0.5);
        let mk = |dims: &[i64]| CostClass {
            shape: Some(dims.iter().copied().map(CostDim::Int).collect()),
            dtype_tag: Some("torch.float32".into()),
            dtype_known: true,
            is_const: false,
            candidate_ops: vec![],
            consumer_owners: 0,
        };
        let classes = vec![mk(&[1, 4, 8, 8]), mk(&[32, 4, 3, 3])];
        let conv = node(
            "conv2d",
            &[0, 1],
            vec![
                Attr::Int(2),
                Attr::Int(2),
                Attr::Int(1),
                Attr::Int(1),
                Attr::Int(1),
                Attr::Int(1),
                Attr::Int(1),
            ],
        );
        let (vec, _) = price_one_inner(&conv, &classes, &context).expect("conv2d priced");
        // True output shape is [1, 32, 4, 4] = 512 fp32 elements = 2048.0 bytes (input is 1024.0 bytes).
        assert!((vec.peak_live_bytes - 2048.0).abs() < 1e-6);
    }

    #[test]
    fn gelu_tanh_and_grouped_depthwise_multiplier_cost() {
        let context = CostContext::new(vec![], 1.0, 1e-6, 0.5);
        let mk = |dims: &[i64]| CostClass {
            shape: Some(dims.iter().copied().map(CostDim::Int).collect()),
            dtype_tag: Some("torch.float32".into()),
            dtype_known: true,
            is_const: false,
            candidate_ops: vec![],
            consumer_owners: 0,
        };
        let classes = vec![
            mk(&[1, 4, 8, 8]),
            mk(&[1, 16, 8, 8]),
            mk(&[32, 1, 3, 3]),
            mk(&[1, 16]),
        ];

        let (v_gelu, _) =
            price_one_inner(&node("gelu", &[0], vec![]), &classes, &context).expect("gelu priced");
        let (v_gelu_t, _) = price_one_inner(&node("gelu_tanh", &[0], vec![]), &classes, &context)
            .expect("gelu_tanh priced");
        assert!((v_gelu.layout_copies - 1.0).abs() < 1e-12);
        assert!((v_gelu_t.layout_copies - 0.0).abs() < 1e-12);
        assert!((v_gelu_t.peak_live_bytes - 1024.0).abs() < 1e-6);

        let dw_mult = node(
            "conv2d",
            &[1, 2],
            vec![
                Attr::Int(1),
                Attr::Int(1),
                Attr::Int(1),
                Attr::Int(1),
                Attr::Int(1),
                Attr::Int(1),
                Attr::Int(16),
            ],
        );
        let (v_dw, _) = price_one_inner(&dw_mult, &classes, &context).expect("dw_mult priced");
        assert!((v_dw.op_launches - 16.0).abs() < 1e-12);
        assert!((v_dw.layout_copies - 1.0).abs() < 1e-12);

        let non_4d = node(
            "conv2d",
            &[3, 2],
            vec![
                Attr::Int(1),
                Attr::Int(1),
                Attr::Int(1),
                Attr::Int(1),
                Attr::Int(1),
                Attr::Int(1),
                Attr::Int(1),
            ],
        );
        let (v_fb, _) = price_one_inner(&non_4d, &classes, &context).expect("non_4d priced");
        assert!((v_fb.peak_live_bytes - 64.0).abs() < 1e-6);
    }
}
