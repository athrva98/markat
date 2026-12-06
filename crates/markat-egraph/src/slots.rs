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
//! The algebra is total on the class `C` in which every root axis's blocks are
//! contiguous in the flat sequence and keep their relative order under a
//! reordering. `C` contains every `unsqueeze`/`squeeze`, every non-empty
//! `flatten`, the `unflatten`/`reshape` operations whose boundaries align with
//! whole blocks or split a single block, and a `permute`/`transpose` only when
//! the new flat order keeps every root axis's own blocks in their original
//! relative order.
//!
//! That last restriction is a soundness requirement. A split base axis owns
//! several blocks; permuting them apart changes the index map, but when the
//! split produced equal extents the serialised value stays identical to the
//! unpermuted layout, so the e-graph would merge the two classes and emit the
//! wrong graph. [`Layout::permute`] therefore compares each block's original
//! flat index in the new order and returns `None` unless every root axis's
//! blocks are increasing.
//!
//! An operation that would leave `C` — permuting apart the parts of a split
//! base axis, crossing two base axes' digits, or a `flatten` whose `start_dim`
//! is after its `end_dim` (PyTorch raises there) — returns `None`; the rewrite
//! engines then keep the un-composed e-node for that step. See
//! `src/markat/egraph/slots.py` for the reasoning; the two implementations are
//! line-for-line equivalent.

use crate::egraph::{Attr, Dim};

/// One mixed-radix digit block of a root axis.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Block {
    /// Root axis this block belongs to.
    pub base: usize,
    /// Radix (number of distinct coordinates) of the block.
    pub extent: i64,
}

/// Canonical axis layout relative to the root tensor's axes.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Layout {
    /// Extents of the current logical axes.
    pub shape: Vec<i64>,
    /// Extents of the root tensor's axes.
    pub base_shape: Vec<i64>,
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

fn product(values: &[i64]) -> i64 {
    let mut total: i64 = 1;
    for value in values {
        total *= *value;
    }
    total
}

impl Layout {
    /// Identity layout of a root tensor with concrete `shape`.
    pub fn identity(shape: &[i64]) -> Option<Self> {
        if shape.iter().any(|dim| *dim <= 0) {
            return None;
        }
        let mut blocks = Vec::new();
        let mut groups = Vec::with_capacity(shape.len());
        for (index, dim) in shape.iter().enumerate() {
            if *dim > 1 {
                blocks.push(Block {
                    base: index,
                    extent: *dim,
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

    /// Normalise and validate a layout, returning `None` when invalid.
    pub fn build(
        shape: Vec<i64>,
        base_shape: Vec<i64>,
        blocks: Vec<Block>,
        groups: Vec<usize>,
    ) -> Option<Self> {
        if shape.iter().any(|dim| *dim < 0) || base_shape.iter().any(|dim| *dim <= 0) {
            return None;
        }
        if groups.len() != shape.len() {
            return None;
        }
        if groups.iter().sum::<usize>() != blocks.len() {
            return None;
        }

        // Canonicalise: merge adjacent same-base blocks inside each group, then
        // drop radix-1 blocks. Both steps preserve the index map exactly.
        let mut merged_blocks: Vec<Block> = Vec::with_capacity(blocks.len());
        let mut merged_groups: Vec<usize> = Vec::with_capacity(groups.len());
        let mut position = 0usize;
        for count in &groups {
            let mut group: Vec<Block> = Vec::new();
            for block in &blocks[position..position + count] {
                if block.extent <= 0 {
                    return None;
                }
                match group.last_mut() {
                    Some(last) if last.base == block.base => {
                        last.extent *= block.extent;
                    }
                    _ => group.push(block.clone()),
                }
            }
            position += count;
            group.retain(|block| block.extent != 1);
            merged_groups.push(group.len());
            merged_blocks.extend(group);
        }

        // Each group's radix product must equal the current axis extent.
        position = 0;
        for (extent, count) in shape.iter().zip(merged_groups.iter()) {
            let group = &merged_blocks[position..position + count];
            let radix: Vec<i64> = group.iter().map(|block| block.extent).collect();
            if product(&radix) != *extent {
                return None;
            }
            position += count;
        }

        // Every root axis's blocks must be contiguous, in root order, and their
        // radixes must multiply to its extent. Unit root axes own no blocks.
        let mut seen = vec![false; base_shape.len()];
        let mut index = 0usize;
        while index < merged_blocks.len() {
            let base = merged_blocks[index].base;
            if base >= base_shape.len() || seen[base] || base_shape[base] <= 1 {
                return None;
            }
            let mut run = 1usize;
            let mut radix = merged_blocks[index].extent;
            while index + run < merged_blocks.len() && merged_blocks[index + run].base == base {
                radix *= merged_blocks[index + run].extent;
                run += 1;
            }
            if radix != base_shape[base] {
                return None;
            }
            seen[base] = true;
            index += run;
        }
        for (base, extent) in base_shape.iter().enumerate() {
            if (*extent > 1) != seen[base] {
                return None;
            }
        }
        Some(Self {
            shape,
            base_shape,
            blocks: merged_blocks,
            groups: merged_groups,
        })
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
        if self.base_shape.iter().any(|extent| *extent <= 1) {
            return None;
        }
        if self.blocks.len() != self.base_shape.len() || self.groups.len() != self.shape.len() {
            return None;
        }
        let mut permutation = Vec::with_capacity(self.groups.len());
        for (position, count) in self.groups.iter().enumerate() {
            if *count != 1 {
                return None;
            }
            let block = &self.blocks[position];
            if block.extent != self.base_shape[block.base] {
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
            shape.push(self.shape[position]);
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
        shape.insert(position, 1);
        let mut groups = self.groups.clone();
        groups.insert(position, 0);
        Layout::build(shape, self.base_shape.clone(), self.blocks.clone(), groups)
    }

    /// Remove a unit axis (PyTorch `squeeze` semantics).
    ///
    /// `None` removes every unit axis. A named dimension that is not a unit is
    /// a no-op in PyTorch, so it returns the unchanged layout rather than
    /// `None`; an out-of-range dimension is rejected.
    pub fn squeeze(&self, dim: Option<i64>) -> Option<Self> {
        let keep: Vec<usize> = match dim {
            None => (0..self.shape.len())
                .filter(|index| self.shape[*index] != 1)
                .collect(),
            Some(value) => {
                let rank = self.shape.len() as i64;
                if value < -rank || value >= rank {
                    return None;
                }
                let position = value.rem_euclid(rank) as usize;
                if self.shape[position] != 1 {
                    return Some(self.clone());
                }
                (0..self.shape.len())
                    .filter(|index| *index != position)
                    .collect()
            }
        };
        let shape = keep.iter().map(|index| self.shape[*index]).collect();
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
        let merged = product(&self.shape[start..=end]);
        let mut shape = self.shape[..start].to_vec();
        shape.push(merged);
        shape.extend_from_slice(&self.shape[end + 1..]);
        let mut groups = self.groups[..start].to_vec();
        groups.push(self.groups[start..=end].iter().sum());
        groups.extend_from_slice(&self.groups[end + 1..]);
        Layout::build(shape, self.base_shape.clone(), self.blocks.clone(), groups)
    }

    /// Split one axis into `sizes` (PyTorch `unflatten` semantics).
    pub fn unflatten(&self, dim: i64, sizes: &[i64]) -> Option<Self> {
        let rank = self.shape.len() as i64;
        if dim < -rank || dim >= rank || sizes.iter().any(|size| *size < 0) {
            return None;
        }
        let position = dim.rem_euclid(rank) as usize;
        if product(sizes) != self.shape[position] {
            return None;
        }
        let starts = self.group_starts();
        let start = starts[position];
        let count = self.groups[position];
        let mut blocks = self.blocks.clone();
        let mut pieces: Vec<usize> = Vec::with_capacity(sizes.len());
        if count <= 1 {
            if count == 0 {
                if sizes.iter().any(|size| *size != 1) {
                    return None;
                }
                pieces = vec![0; sizes.len()];
            } else {
                let block = self.blocks[start].clone();
                let replacement: Vec<Block> = sizes
                    .iter()
                    .filter(|size| **size > 1)
                    .map(|size| Block {
                        base: block.base,
                        extent: *size,
                    })
                    .collect();
                blocks.splice(start..start + 1, replacement);
                pieces = sizes
                    .iter()
                    .map(|size| if *size > 1 { 1 } else { 0 })
                    .collect();
            }
        } else {
            let mut index = start;
            let end = start + count;
            for size in sizes {
                if *size == 1 {
                    pieces.push(0);
                    continue;
                }
                let piece_start = index;
                let mut radix: i64 = 1;
                while index < end && radix < *size {
                    radix *= self.blocks[index].extent;
                    index += 1;
                }
                if radix != *size {
                    return None;
                }
                pieces.push(index - piece_start);
            }
            if index != end {
                return None;
            }
        }
        let mut shape = self.shape[..position].to_vec();
        shape.extend_from_slice(sizes);
        shape.extend_from_slice(&self.shape[position + 1..]);
        let mut groups = self.groups[..position].to_vec();
        groups.extend(pieces);
        groups.extend_from_slice(&self.groups[position + 1..]);
        Layout::build(shape, self.base_shape.clone(), blocks, groups)
    }

    /// Regroup axes row-major into `target` (PyTorch `reshape`).
    pub fn reshape(&self, target: &[i64]) -> Option<Self> {
        let total = product(&self.shape);
        let mut resolved: Vec<i64> = Vec::with_capacity(target.len());
        let mut inferred: Option<usize> = None;
        let mut known: i64 = 1;
        for dim in target {
            if *dim == -1 {
                if inferred.is_some() {
                    return None;
                }
                inferred = Some(resolved.len());
                resolved.push(-1);
                continue;
            }
            if *dim < 0 {
                return None;
            }
            known *= *dim;
            resolved.push(*dim);
        }
        match inferred {
            None => {
                if known != total {
                    return None;
                }
            }
            Some(index) => {
                if known == 0 || total % known != 0 {
                    return None;
                }
                resolved[index] = total / known;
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
        let ints =
            |values: &[i64]| Attr::Tuple(values.iter().map(|value| Attr::Int(*value)).collect());
        let blocks = self
            .blocks
            .iter()
            .map(|block| Attr::Tuple(vec![Attr::Int(block.base as i64), Attr::Int(block.extent)]))
            .collect();
        let groups = self
            .groups
            .iter()
            .map(|count| Attr::Int(*count as i64))
            .collect();
        vec![
            ints(&self.shape),
            ints(&self.base_shape),
            Attr::Tuple(blocks),
            Attr::Tuple(groups),
        ]
    }

    /// Decode [`Layout::to_attrs`] output, returning `None` when malformed.
    pub fn from_attrs(attrs: &[Attr]) -> Option<Self> {
        if attrs.len() != 4 {
            return None;
        }
        let shape = attrs[0].as_int_tuple()?;
        let base_shape = attrs[1].as_int_tuple()?;
        let raw_blocks = match &attrs[2] {
            Attr::Tuple(items) => items,
            _ => return None,
        };
        let raw_groups = attrs[3].as_int_tuple()?;
        let mut blocks = Vec::with_capacity(raw_blocks.len());
        for entry in raw_blocks {
            let values = entry.as_int_tuple()?;
            if values.len() != 2 || values[0] < 0 {
                return None;
            }
            blocks.push(Block {
                base: values[0] as usize,
                extent: values[1],
            });
        }
        let mut groups = Vec::with_capacity(raw_groups.len());
        for value in raw_groups {
            if value < 0 {
                return None;
            }
            groups.push(value as usize);
        }
        Layout::build(shape, base_shape, blocks, groups)
    }
}
