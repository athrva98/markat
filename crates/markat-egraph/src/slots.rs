//! Canonical slot algebra for tensor axis layouts (ticket MKT-202).
//!
//! A [`Layout`] is the canonical description of one logical axis layout of a
//! tensor relative to the axes of a fixed root tensor. Layout rewrite rules
//! that work on this representation always compose to the same value for op
//! sequences with the same effect, so the e-graph hashconses them onto one
//! e-node instead of enumerating permutations.
//!
//! # Representation
//!
//! A layout stores four things:
//!
//! * `shape` — extents of the current logical axes, left to right;
//! * `base_shape` — extents of the root tensor's axes, the immutable "slot"
//!   identities this layout is relative to;
//! * `blocks` — the flat *digit* sequence in output iteration order. Every
//!   [`Block`] names one root axis and a radix: consecutive output elements
//!   cycle that axis's coordinate by one per least-significant digit, like a
//!   mixed-radix numeral system; and
//! * `groups` — per current axis, how many consecutive blocks it owns.
//!
//! The flat sequence plus `shape` fully determines the mapping from an output
//! multi-index to a root element. Block weights are the suffix products of that
//! root axis's block extents, so the whole map is a nested-loop traversal of
//! the root axes in a permuted order.
//!
//! # Canonical form
//!
//! [`Layout::build`] normalises the value before validating it: adjacent blocks
//! of the same root axis inside one group are merged, and radix-1 blocks are
//! dropped. Both steps preserve the index map exactly, and the result is
//! unique: the flat element sequence fixes the root-axis order and the current
//! shape fixes the group boundaries.
//!
//! # Modelled class (scope)
//!
//! The algebra is total on the class in which every root axis's blocks keep
//! their relative order in the flat sequence ([`Layout::permute`] enforces
//! this by comparing original flat indices) and multiply to that root axis's
//! extent (`build` enforces this per root axis). A root axis's blocks may
//! *straddle* other root axes' blocks — the MHA head-split
//! `[B, S, D=H*Dh] -> reshape(B, S, H, Dh) -> transpose(1, 2)` pattern, whose
//! flat blocks are `[B, H, S, Dh]`, is representable — as long as the split
//! parts of one axis are never reordered relative to each other. The class
//! contains every `unsqueeze`/`squeeze`, every non-empty `flatten`, the
//! `unflatten`/`reshape` operations whose boundaries align with whole blocks
//! or split a single block, and a `permute`/`transpose` only when the new flat
//! order keeps every root axis's own blocks in their original relative order.
//!
//! That last restriction is a soundness requirement. A split base axis owns
//! several blocks; permuting them apart changes the index map, but when the
//! split produced equal extents the serialised value stays identical to the
//! unpermuted layout, so the e-graph would merge the two classes and emit the
//! wrong graph. [`Layout::permute`] therefore compares each block's original
//! flat index in the new order and returns `None` unless every root axis's
//! blocks are increasing.
//!
//! An operation that would leave the modelled class — permuting apart the
//! parts of a split base axis, a regrouping boundary that cuts through a
//! block it cannot split exactly, or a `flatten` whose `start_dim` is after
//! its `end_dim` (PyTorch raises there) — returns `None`; the rewrite engines
//! then keep the un-composed e-node for that step.
//! [`Layout::decline_diagnostic`] reports the exact reason validation declined
//! a candidate value.
//!
//! # Symbolic extents (MKT-1383 slice 1)
//!
//! Extents are *monomials*: a concrete positive integer ([`SymDim::Int`]) or
//! [`SymDim::Mono`] `coeff * prod(symbol ** exp)` over named symbols.
//! Concrete extents stay plain integers everywhere (serialised attrs are
//! byte-identical to the pre-symbolic form). Non-monomial extents (adds,
//! floor divisions, rationals) are not representable and decline. Every
//! equality the algebra needs — group radix products, per-root-axis products,
//! `-1` reshape inference, split boundaries — is decided by exact monomial
//! equality or exact monomial division ([`SymDim::exact_divide`]). A split
//! records its factorisation by construction: splitting a root extent `D`
//! into blocks `H` and `Dh` is accepted exactly when `H * Dh == D` as
//! monomials. When the facts do not prove an equality the operation returns
//! `None` instead of guessing.
//!
//! See `src/markat/egraph/slots.py` for the reasoning; the two implementations
//! are line-for-line equivalent.

use crate::egraph::{Attr, Dim};
use std::fmt;

/// A single extent: a concrete integer or a symbolic monomial
/// `coeff * prod(symbol ** exp)`.
///
/// Canonical instances have `coeff >= 1`, factors sorted by symbol name with
/// exponents `>= 1`, and at least one factor; a factor-free monomial
/// canonicalises to [`SymDim::Int`], so a stored layout extent is either an
/// [`SymDim::Int`] or a factor-bearing [`SymDim::Mono`].
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum SymDim {
    /// A concrete integer extent.
    Int(i64),
    /// A symbolic monomial extent.
    Mono {
        /// Positive integer coefficient.
        coeff: i64,
        /// `(symbol, exponent)` factors sorted by symbol, exponents `>= 1`.
        factors: Vec<(String, u32)>,
    },
}

fn valid_symbol_name(name: &str) -> bool {
    let mut chars = name.chars();
    match chars.next() {
        Some(first) if first.is_ascii_alphabetic() || first == '_' => {}
        _ => return false,
    }
    chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

impl SymDim {
    /// Build a canonical extent from a coefficient and `(symbol, exp)` factors.
    ///
    /// Returns `None` for a non-positive coefficient or an invalid symbol.
    pub fn from_mono(coeff: i64, factors: Vec<(String, u32)>) -> Option<Self> {
        if coeff <= 0 {
            return None;
        }
        let mut merged: Vec<(String, u32)> = Vec::new();
        for (name, exponent) in factors {
            if !valid_symbol_name(&name) {
                return None;
            }
            if exponent == 0 {
                continue;
            }
            match merged.iter_mut().find(|(n, _)| *n == name) {
                Some((_, exp)) => *exp += exponent,
                None => merged.push((name, exponent)),
            }
        }
        merged.sort_by(|a, b| a.0.cmp(&b.0));
        if merged.is_empty() {
            Some(SymDim::Int(coeff))
        } else {
            Some(SymDim::Mono {
                coeff,
                factors: merged,
            })
        }
    }

    /// Parse monomial text (`"B"`, `"12*B*S"`, `"B**2"`) into a canonical extent.
    pub fn parse(text: &str) -> Option<Self> {
        let cleaned: String = text
            .trim()
            .replace("**", "^")
            .chars()
            .filter(|c| *c != ' ')
            .collect();
        if cleaned.is_empty() {
            return None;
        }
        let mut coeff: i64 = 1;
        let mut factors: Vec<(String, u32)> = Vec::new();
        for token in cleaned.split('*') {
            if token.is_empty() {
                return None;
            }
            if let Some((name, exponent_text)) = token.split_once('^') {
                if !valid_symbol_name(name)
                    || exponent_text.is_empty()
                    || !exponent_text.chars().all(|c| c.is_ascii_digit())
                {
                    return None;
                }
                let exponent: u32 = exponent_text.parse().ok()?;
                if exponent > 0 {
                    factors.push((name.to_string(), exponent));
                }
            } else if token.chars().all(|c| c.is_ascii_digit()) {
                let value: i64 = token.parse().ok()?;
                coeff = coeff.checked_mul(value)?;
            } else if valid_symbol_name(token) {
                factors.push((token.to_string(), 1));
            } else {
                return None;
            }
        }
        SymDim::from_mono(coeff, factors)
    }

    /// The `egraph::Dim` spelling of this extent.
    pub fn to_dim(&self) -> Dim {
        match self {
            SymDim::Int(value) => Dim::Int(*value),
            SymDim::Mono { .. } => Dim::Other(self.to_string()),
        }
    }

    /// The `egraph::Dim` spelling, when this extent is a symbolic monomial.
    pub fn from_dim(dim: &Dim) -> Option<Self> {
        match dim {
            Dim::Int(value) => Some(SymDim::Int(*value)),
            Dim::Other(text) => SymDim::parse(text),
        }
    }

    /// The concrete integer value, when this extent is concrete.
    pub fn concrete(&self) -> Option<i64> {
        match self {
            SymDim::Int(value) => Some(*value),
            SymDim::Mono { .. } => None,
        }
    }

    /// Whether this extent is provably the unit extent one.
    pub fn is_unit(&self) -> bool {
        matches!(self, SymDim::Int(1))
            || matches!(self, SymDim::Mono { coeff: 1, factors } if factors.is_empty())
    }

    fn coeff_factors(&self) -> (i64, &[(String, u32)]) {
        match self {
            SymDim::Int(value) => (*value, &[]),
            SymDim::Mono { coeff, factors } => (*coeff, factors),
        }
    }

    /// Exact monomial product, or `None` on overflow / a negative factor.
    pub fn mul(&self, other: &Self) -> Option<Self> {
        let (coeff_a, factors_a) = self.coeff_factors();
        let (coeff_b, factors_b) = other.coeff_factors();
        if coeff_a < 0 || coeff_b < 0 {
            return None;
        }
        if coeff_a == 0 || coeff_b == 0 {
            return Some(SymDim::Int(0));
        }
        let coeff = coeff_a.checked_mul(coeff_b)?;
        let mut factors: Vec<(String, u32)> = factors_a.to_vec();
        for (name, exponent) in factors_b {
            match factors.iter_mut().find(|(n, _)| n == name) {
                Some((_, exp)) => *exp += *exponent,
                None => factors.push((name.clone(), *exponent)),
            }
        }
        SymDim::from_mono(coeff, factors)
    }

    /// Exact monomial quotient `self / denominator`, or `None` when unprovable.
    pub fn exact_divide(&self, denominator: &Self) -> Option<Self> {
        let (num_coeff, num_factors) = self.coeff_factors();
        let (den_coeff, den_factors) = denominator.coeff_factors();
        if den_coeff <= 0 || num_coeff < 0 || num_coeff % den_coeff != 0 {
            return None;
        }
        let mut remaining: Vec<(String, u32)> = num_factors.to_vec();
        for (name, exponent) in den_factors {
            match remaining.iter_mut().find(|(n, _)| n == name) {
                Some((_, exp)) if *exp >= *exponent => *exp -= *exponent,
                _ => return None,
            }
        }
        SymDim::from_mono(num_coeff / den_coeff, remaining)
    }
}

impl fmt::Display for SymDim {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SymDim::Int(value) => write!(f, "{value}"),
            SymDim::Mono { coeff, factors } => {
                let mut parts: Vec<String> = Vec::new();
                if *coeff != 1 || factors.is_empty() {
                    parts.push(coeff.to_string());
                }
                for (name, exponent) in factors {
                    if *exponent == 1 {
                        parts.push(name.clone());
                    } else {
                        parts.push(format!("{name}**{exponent}"));
                    }
                }
                write!(f, "{}", parts.join("*"))
            }
        }
    }
}

impl From<i64> for SymDim {
    fn from(value: i64) -> Self {
        SymDim::Int(value)
    }
}

/// Exact monomial product of extents; `None` when any is unusable or overflows.
///
/// A zero factor makes the product zero (mirroring the reference), a negative
/// factor declines.
pub fn dim_product(dims: &[SymDim]) -> Option<SymDim> {
    let mut total = SymDim::Int(1);
    let mut seen_zero = false;
    for dim in dims {
        match dim {
            SymDim::Int(value) if *value < 0 => return None,
            SymDim::Mono { coeff, .. } if *coeff < 0 => return None,
            SymDim::Int(0) => seen_zero = true,
            _ => {}
        }
        if matches!(dim, SymDim::Mono { coeff: 0, .. }) {
            seen_zero = true;
            continue;
        }
        if seen_zero {
            continue;
        }
        total = total.mul(dim)?;
    }
    if seen_zero {
        Some(SymDim::Int(0))
    } else {
        Some(total)
    }
}

/// One mixed-radix digit block of a root axis.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Block {
    /// Root axis this block belongs to.
    pub base: usize,
    /// Radix (number of distinct coordinates) of the block.
    pub extent: SymDim,
}

/// Canonical axis layout relative to the root tensor's axes.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Layout {
    /// Extents of the current logical axes.
    pub shape: Vec<SymDim>,
    /// Extents of the root tensor's axes.
    pub base_shape: Vec<SymDim>,
    /// Flat digit sequence in output iteration order.
    pub blocks: Vec<Block>,
    /// Number of consecutive blocks owned by each current axis.
    pub groups: Vec<usize>,
}

/// Return the concrete integer extents of `shape`, or `None` when symbolic.
pub fn concrete_shape(shape: &Option<Vec<Dim>>) -> Option<Vec<i64>> {
    let dims = shape.as_ref()?;
    let mut out = Vec::with_capacity(dims.len());
    for dim in dims {
        match dim {
            Dim::Int(value) => out.push(*value),
            Dim::Other(_) => return None,
        }
    }
    Some(out)
}

/// Return `shape` as canonical monomial extents, or `None` when any extent is
/// not a representable monomial.
pub fn symbolic_shape(shape: &Option<Vec<Dim>>) -> Option<Vec<SymDim>> {
    let dims = shape.as_ref()?;
    dims.iter().map(SymDim::from_dim).collect()
}

fn dim_to_attr(dim: &SymDim) -> Attr {
    match dim {
        SymDim::Int(value) => Attr::Int(*value),
        SymDim::Mono { .. } => Attr::Str(dim.to_string()),
    }
}

fn attr_to_dim(attr: &Attr) -> Option<SymDim> {
    match attr {
        Attr::Int(value) => Some(SymDim::Int(*value)),
        Attr::Str(text) => SymDim::parse(text),
        _ => None,
    }
}

impl Layout {
    /// Identity layout of a root tensor with monomial `shape`.
    pub fn identity(shape: &[SymDim]) -> Option<Self> {
        if shape
            .iter()
            .any(|dim| matches!(dim, SymDim::Int(value) if *value <= 0))
        {
            return None;
        }
        let mut blocks = Vec::new();
        let mut groups = Vec::with_capacity(shape.len());
        for (index, dim) in shape.iter().enumerate() {
            if !dim.is_unit() {
                blocks.push(Block {
                    base: index,
                    extent: dim.clone(),
                });
                groups.push(1);
            } else {
                groups.push(0);
            }
        }
        Some(Self {
            shape: shape.to_vec(),
            base_shape: shape.to_vec(),
            blocks,
            groups,
        })
    }

    fn build_checked(
        shape: Vec<SymDim>,
        base_shape: Vec<SymDim>,
        blocks: Vec<Block>,
        groups: Vec<usize>,
    ) -> (Option<Self>, Option<String>) {
        if shape
            .iter()
            .any(|dim| matches!(dim, SymDim::Int(value) if *value < 0))
        {
            return (None, Some("negative shape extent".to_string()));
        }
        if shape.iter().any(|dim| matches!(dim, SymDim::Int(0))) {
            return (
                None,
                Some("zero shape extent is not representable".to_string()),
            );
        }
        if base_shape
            .iter()
            .any(|dim| matches!(dim, SymDim::Int(value) if *value <= 0))
        {
            return (None, Some("non-positive base extent".to_string()));
        }
        if groups.len() != shape.len() {
            return (
                None,
                Some(format!(
                    "group count {} does not match rank {}",
                    groups.len(),
                    shape.len()
                )),
            );
        }
        if groups.iter().sum::<usize>() != blocks.len() {
            return (
                None,
                Some(format!(
                    "groups sum to {} blocks, got {}",
                    groups.iter().sum::<usize>(),
                    blocks.len()
                )),
            );
        }

        // Canonicalise: merge adjacent same-base blocks inside each group, then
        // drop radix-1 blocks. Both steps preserve the index map exactly.
        let mut merged_blocks: Vec<Block> = Vec::with_capacity(blocks.len());
        let mut merged_groups: Vec<usize> = Vec::with_capacity(groups.len());
        let mut position = 0usize;
        for count in &groups {
            let mut group: Vec<Block> = Vec::new();
            for block in &blocks[position..position + count] {
                if matches!(block.extent, SymDim::Int(value) if value <= 0)
                    || matches!(block.extent, SymDim::Mono { coeff, .. } if coeff <= 0)
                {
                    return (
                        None,
                        Some(format!("non-positive block extent {}", block.extent)),
                    );
                }
                match group.last_mut() {
                    Some(last) if last.base == block.base => {
                        let Some(merged) = last.extent.mul(&block.extent) else {
                            return (None, Some("block extent product overflow".to_string()));
                        };
                        last.extent = merged;
                    }
                    _ => group.push(block.clone()),
                }
            }
            position += count;
            group.retain(|block| !block.extent.is_unit());
            merged_groups.push(group.len());
            merged_blocks.extend(group);
        }

        // Each group's radix product must equal the current axis extent.
        position = 0;
        for (extent, count) in shape.iter().zip(merged_groups.iter()) {
            let group = &merged_blocks[position..position + count];
            let extents: Vec<SymDim> = group.iter().map(|block| block.extent.clone()).collect();
            let product = dim_product(&extents);
            if product.as_ref() != Some(extent) {
                return (
                    None,
                    Some(format!(
                        "group radix product {} does not equal extent {}",
                        product
                            .as_ref()
                            .map(|dim| dim.to_string())
                            .unwrap_or_else(|| "None".to_string()),
                        extent
                    )),
                );
            }
            position += count;
        }

        // Every root axis's blocks must multiply to its extent. Blocks of one
        // root axis may straddle other root axes (the head-split pattern), so
        // contiguity is NOT required; the per-axis product is the provable
        // factorisation fact. Relative order inside one axis is a producer
        // invariant enforced by Layout::permute's origin check.
        for (base, extent) in base_shape.iter().enumerate() {
            let extents: Vec<SymDim> = merged_blocks
                .iter()
                .filter(|block| block.base == base)
                .map(|block| block.extent.clone())
                .collect();
            let product = dim_product(&extents);
            if product.as_ref() != Some(extent) {
                return (
                    None,
                    Some(format!(
                        "root axis {base} blocks multiply to {}, not its extent {extent}",
                        product
                            .as_ref()
                            .map(|dim| dim.to_string())
                            .unwrap_or_else(|| "None".to_string())
                    )),
                );
            }
        }
        if let Some(bad) = merged_blocks
            .iter()
            .find(|block| block.base >= base_shape.len())
        {
            return (
                None,
                Some(format!(
                    "block base {} out of range for rank {}",
                    bad.base,
                    base_shape.len()
                )),
            );
        }
        (
            Some(Self {
                shape,
                base_shape,
                blocks: merged_blocks,
                groups: merged_groups,
            }),
            None,
        )
    }

    /// Normalise and validate a layout, returning `None` when invalid.
    pub fn build(
        shape: Vec<SymDim>,
        base_shape: Vec<SymDim>,
        blocks: Vec<Block>,
        groups: Vec<usize>,
    ) -> Option<Self> {
        Layout::build_checked(shape, base_shape, blocks, groups).0
    }

    /// Why [`Layout::build`] declines this value, or `None` when it accepts.
    pub fn decline_diagnostic(
        shape: Vec<SymDim>,
        base_shape: Vec<SymDim>,
        blocks: Vec<Block>,
        groups: Vec<usize>,
    ) -> Option<String> {
        Layout::build_checked(shape, base_shape, blocks, groups).1
    }

    /// Whether this layout leaves the root tensor's axes and order intact.
    pub fn is_identity(&self) -> bool {
        match Layout::identity(&self.base_shape) {
            Some(identity) => {
                self.shape == identity.shape
                    && self.blocks == identity.blocks
                    && self.groups == identity.groups
            }
            None => false,
        }
    }

    /// Return the axis permutation when this layout is a pure reordering.
    ///
    /// The returned tuple maps output axis `i` to root axis
    /// `permutation()[i]`. A layout with unit root axes, a merge, a split, or a
    /// rank change returns `None`.
    pub fn permutation(&self) -> Option<Vec<i64>> {
        if self
            .base_shape
            .iter()
            .any(|dim| matches!(dim, SymDim::Int(value) if *value <= 1))
        {
            return None;
        }
        if self.blocks.len() != self.base_shape.len() || self.groups.len() != self.shape.len() {
            return None;
        }
        let mut permutation = Vec::with_capacity(self.groups.len());
        for (position, count) in self.groups.iter().enumerate() {
            if *count != 1 || position >= self.blocks.len() {
                return None;
            }
            let block = &self.blocks[position];
            if block.base >= self.base_shape.len() || block.extent != self.base_shape[block.base] {
                return None;
            }
            permutation.push(block.base as i64);
        }
        let mut sorted = permutation.clone();
        sorted.sort_unstable();
        let expected: Vec<i64> = (0..self.base_shape.len() as i64).collect();
        if sorted != expected {
            return None;
        }
        Some(permutation)
    }

    fn group_starts(&self) -> Vec<usize> {
        let mut starts = Vec::with_capacity(self.groups.len());
        let mut position = 0usize;
        for count in &self.groups {
            starts.push(position);
            position += count;
        }
        starts
    }

    /// Reorder axes by `dims` (PyTorch `permute` semantics).
    ///
    /// Returns `None` when the reordering would move one root axis's own
    /// blocks relative to each other (for example a reshape that split the
    /// axis and a later transpose of the resulting halves): the block
    /// extents alone cannot distinguish that map from the unpermuted one.
    /// Moving a whole split axis across other axes — straddling them with
    /// its parts in their original relative order — is representable.
    pub fn permute(&self, dims: &[i64]) -> Option<Self> {
        let rank = self.shape.len();
        if dims.len() != rank {
            return None;
        }
        let mut positions = Vec::with_capacity(rank);
        for dim in dims {
            let value = *dim;
            if value < -(rank as i64) || value >= rank as i64 {
                return None;
            }
            positions.push(value.rem_euclid(rank as i64) as usize);
        }
        let mut sorted = positions.clone();
        sorted.sort_unstable();
        if sorted != (0..rank).collect::<Vec<usize>>() {
            return None;
        }
        let starts = self.group_starts();
        let mut blocks = Vec::with_capacity(self.blocks.len());
        let mut origin: Vec<usize> = Vec::with_capacity(self.blocks.len());
        let mut groups = Vec::with_capacity(rank);
        let mut shape = Vec::with_capacity(rank);
        for position in positions {
            let start = starts[position];
            for offset in 0..self.groups[position] {
                blocks.push(self.blocks[start + offset].clone());
                origin.push(start + offset);
            }
            groups.push(self.groups[position]);
            shape.push(self.shape[position].clone());
        }
        // Reordering groups must not reorder one root axis's own blocks: that
        // would silently change the mapping instead of composing the layout.
        // Extents are not enough to detect it: an equal split has identical
        // per-block extents, so compare each block's original flat index.
        let mut last_origin: Vec<Option<usize>> = vec![None; self.base_shape.len()];
        for (old_index, block) in origin.iter().zip(blocks.iter()) {
            if block.base >= self.base_shape.len() {
                return None;
            }
            if let Some(previous) = last_origin[block.base] {
                if *old_index <= previous {
                    return None;
                }
            }
            last_origin[block.base] = Some(*old_index);
        }
        Layout::build(shape, self.base_shape.clone(), blocks, groups)
    }

    /// Swap two axes (PyTorch `transpose` semantics).
    pub fn transpose(&self, dim0: i64, dim1: i64) -> Option<Self> {
        let rank = self.shape.len() as i64;
        if dim0 < -rank || dim0 >= rank || dim1 < -rank || dim1 >= rank {
            return None;
        }
        let mut positions: Vec<i64> = (0..rank).collect();
        let a = dim0.rem_euclid(rank) as usize;
        let b = dim1.rem_euclid(rank) as usize;
        positions.swap(a, b);
        self.permute(&positions)
    }

    /// Insert a unit axis at `dim` (PyTorch `unsqueeze` semantics).
    pub fn unsqueeze(&self, dim: i64) -> Option<Self> {
        let rank = self.shape.len() as i64;
        if dim < -(rank + 1) || dim > rank {
            return None;
        }
        let position = if dim >= 0 {
            dim as usize
        } else {
            (rank + 1 + dim) as usize
        };
        let mut shape = self.shape.clone();
        shape.insert(position, SymDim::Int(1));
        let mut groups = self.groups.clone();
        groups.insert(position, 0);
        Layout::build(shape, self.base_shape.clone(), self.blocks.clone(), groups)
    }

    /// Remove a unit axis (PyTorch `squeeze` semantics).
    ///
    /// `None` removes every unit axis. A named dimension that is not a provable
    /// unit is a no-op in PyTorch, so it returns the unchanged layout rather
    /// than `None`; an out-of-range dimension is rejected. A symbolic extent
    /// is never a provable unit, so it is kept.
    pub fn squeeze(&self, dim: Option<i64>) -> Option<Self> {
        let keep: Vec<usize> = match dim {
            None => (0..self.shape.len())
                .filter(|index| !self.shape[*index].is_unit())
                .collect(),
            Some(value) => {
                let rank = self.shape.len() as i64;
                if value < -rank || value >= rank {
                    return None;
                }
                let position = value.rem_euclid(rank) as usize;
                if !self.shape[position].is_unit() {
                    return Some(self.clone());
                }
                (0..self.shape.len())
                    .filter(|index| *index != position)
                    .collect()
            }
        };
        let shape = keep
            .iter()
            .map(|index| self.shape[*index].clone())
            .collect();
        let groups = keep.iter().map(|index| self.groups[*index]).collect();
        Layout::build(shape, self.base_shape.clone(), self.blocks.clone(), groups)
    }

    /// Merge the axis range `[start_dim, end_dim]` (PyTorch `flatten`).
    ///
    /// PyTorch raises when `start_dim` is after `end_dim`, so that call is not
    /// representable: it returns `None` and stays a barrier instead of being
    /// dropped as a no-op.
    pub fn flatten(&self, start_dim: i64, end_dim: i64) -> Option<Self> {
        let rank = self.shape.len() as i64;
        if start_dim < -rank || start_dim >= rank || end_dim < -rank || end_dim >= rank {
            return None;
        }
        let start = start_dim.rem_euclid(rank) as usize;
        let end = end_dim.rem_euclid(rank) as usize;
        if start > end {
            return None;
        }
        let merged = dim_product(&self.shape[start..=end])?;
        let mut shape = self.shape[..start].to_vec();
        shape.push(merged);
        shape.extend_from_slice(&self.shape[end + 1..]);
        let mut groups = self.groups[..start].to_vec();
        groups.push(self.groups[start..=end].iter().sum());
        groups.extend_from_slice(&self.groups[end + 1..]);
        Layout::build(shape, self.base_shape.clone(), self.blocks.clone(), groups)
    }

    /// Split one axis into `sizes` (PyTorch `unflatten` semantics).
    pub fn unflatten(&self, dim: i64, sizes: &[SymDim]) -> Option<Self> {
        let rank = self.shape.len() as i64;
        if dim < -rank || dim >= rank {
            return None;
        }
        if sizes
            .iter()
            .any(|size| matches!(size, SymDim::Int(value) if *value <= 0))
        {
            return None;
        }
        let position = dim.rem_euclid(rank) as usize;
        if dim_product(sizes).as_ref() != Some(&self.shape[position]) {
            return None;
        }
        let starts = self.group_starts();
        let start = starts[position];
        let count = self.groups[position];
        let mut blocks = self.blocks.clone();
        let mut pieces: Vec<usize> = Vec::with_capacity(sizes.len());
        if count == 0 {
            if sizes.iter().any(|size| !size.is_unit()) {
                return None;
            }
            pieces = vec![0; sizes.len()];
        } else {
            // Factor refinement (MKT-1383): walk the group's blocks once,
            // splitting a block exactly when a piece boundary falls inside
            // it. Every split is an exact monomial division, so the pieces
            // record their factorisation of each block. A piece that neither
            // divides nor is divided by the remaining block tail declines.
            let end = start + count;
            let mut index = start;
            let mut remaining = self.blocks[index].extent.clone();
            let mut refined: Vec<Block> = Vec::new();
            for size in sizes {
                if size.is_unit() {
                    pieces.push(0);
                    continue;
                }
                let mut need = size.clone();
                let mut piece_blocks = 0usize;
                while !need.is_unit() {
                    if index >= end {
                        return None;
                    }
                    if let Some(whole) = need.exact_divide(&remaining) {
                        refined.push(Block {
                            base: self.blocks[index].base,
                            extent: remaining.clone(),
                        });
                        piece_blocks += 1;
                        need = whole;
                        index += 1;
                        if index < end {
                            remaining = self.blocks[index].extent.clone();
                        } else {
                            remaining = SymDim::Int(1);
                        }
                        continue;
                    }
                    let rest = remaining.exact_divide(&need)?;
                    refined.push(Block {
                        base: self.blocks[index].base,
                        extent: need.clone(),
                    });
                    piece_blocks += 1;
                    remaining = rest;
                    need = SymDim::Int(1);
                }
                pieces.push(piece_blocks);
            }
            if index != end || !remaining.is_unit() {
                return None;
            }
            blocks.splice(start..end, refined);
        }
        let mut shape = self.shape[..position].to_vec();
        shape.extend_from_slice(sizes);
        shape.extend_from_slice(&self.shape[position + 1..]);
        let mut groups = self.groups[..position].to_vec();
        groups.extend(pieces);
        groups.extend_from_slice(&self.groups[position + 1..]);
        Layout::build(shape, self.base_shape.clone(), blocks, groups)
    }

    /// Regroup axes row-major into `target` (PyTorch `reshape` semantics).
    pub fn reshape(&self, target: &[SymDim]) -> Option<Self> {
        let total = dim_product(&self.shape)?;
        let mut resolved: Vec<SymDim> = Vec::with_capacity(target.len());
        let mut inferred: Option<usize> = None;
        let mut known_dims: Vec<SymDim> = Vec::new();
        for dim in target {
            if matches!(dim, SymDim::Int(-1)) {
                if inferred.is_some() {
                    return None;
                }
                inferred = Some(resolved.len());
                resolved.push(SymDim::Int(-1));
                continue;
            }
            if matches!(dim, SymDim::Int(value) if *value < 0) {
                return None;
            }
            known_dims.push(dim.clone());
            resolved.push(dim.clone());
        }
        let known = dim_product(&known_dims)?;
        match inferred {
            None => {
                if known != total {
                    return None;
                }
            }
            Some(index) => {
                resolved[index] = total.exact_divide(&known)?;
            }
        }
        if self.shape.is_empty() {
            let groups = vec![0usize; resolved.len()];
            return Layout::build(
                resolved,
                self.base_shape.clone(),
                self.blocks.clone(),
                groups,
            );
        }
        let flattened = self.flatten(0, self.shape.len() as i64 - 1)?;
        flattened.unflatten(0, &resolved)
    }

    /// Encode as e-node attributes (hashable and FFI-stable).
    pub fn to_attrs(&self) -> Vec<Attr> {
        let dims = |values: &[SymDim]| Attr::Tuple(values.iter().map(dim_to_attr).collect());
        let blocks = self
            .blocks
            .iter()
            .map(|block| {
                Attr::Tuple(vec![
                    Attr::Int(block.base as i64),
                    dim_to_attr(&block.extent),
                ])
            })
            .collect();
        let groups = self
            .groups
            .iter()
            .map(|count| Attr::Int(*count as i64))
            .collect();
        vec![
            dims(&self.shape),
            dims(&self.base_shape),
            Attr::Tuple(blocks),
            Attr::Tuple(groups),
        ]
    }

    /// Decode [`Layout::to_attrs`] output, returning `None` when malformed.
    pub fn from_attrs(attrs: &[Attr]) -> Option<Self> {
        if attrs.len() != 4 {
            return None;
        }
        let shape = match &attrs[0] {
            Attr::Tuple(items) => items.iter().map(attr_to_dim).collect::<Option<Vec<_>>>()?,
            _ => return None,
        };
        let base_shape = match &attrs[1] {
            Attr::Tuple(items) => items.iter().map(attr_to_dim).collect::<Option<Vec<_>>>()?,
            _ => return None,
        };
        let raw_blocks = match &attrs[2] {
            Attr::Tuple(items) => items,
            _ => return None,
        };
        let raw_groups = attrs[3].as_int_tuple()?;
        if raw_groups.iter().any(|value| *value < 0) {
            return None;
        }
        let mut blocks = Vec::with_capacity(raw_blocks.len());
        for entry in raw_blocks {
            let values = match entry {
                Attr::Tuple(items) if items.len() == 2 => items,
                _ => return None,
            };
            let base = values[0].as_int()?;
            if base < 0 {
                return None;
            }
            blocks.push(Block {
                base: base as usize,
                extent: attr_to_dim(&values[1])?,
            });
        }
        let groups = raw_groups.iter().map(|value| *value as usize).collect();
        Layout::build(shape, base_shape, blocks, groups)
    }
}
