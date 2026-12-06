# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Canonical slot algebra for tensor axis layouts (ticket MKT-202).

A :class:`Layout` is the *canonical* description of one logical axis layout of
a tensor relative to the axes of a fixed root tensor. Layout rewrite rules that
work on this representation always compose to the same value for op sequences
with the same effect, so the e-graph hashconses them onto one e-node instead of
enumerating permutations.

Representation
--------------

A layout stores four things:

* ``shape`` -- the extents of the current logical axes, left to right;
* ``base_shape`` -- the extents of the root tensor's axes, the immutable
  "slot" identities this layout is relative to;
* ``blocks`` -- the flat *digit* sequence in output iteration order. Every
  :class:`Block` names one root axis and a radix: consecutive output elements
  cycle that axis's coordinate by ``1`` per least-significant digit, exactly
  like a mixed-radix numeral system; and
* ``groups`` -- per current axis, how many consecutive blocks it owns.

The flat sequence plus ``shape`` fully determines the mapping from an output
multi-index to a root element: decompose the output index row-major over the
group radixes, split each group's flat digits over its blocks, and reassemble
every root coordinate from the digits that belong to that root axis. Block
weights are the suffix products of that root axis's block extents, so the
whole map is a nested-loop traversal of the root axes in a permuted order.

Canonical form
--------------

:meth:`Layout.build` normalises the value before validating it:

* adjacent blocks of the same root axis *inside one group* are merged (their
  digits are the high and low halves of one mixed-radix number, so the merge
  preserves the map exactly); and
* unit-extent blocks are dropped, because a radix-1 digit contributes nothing.

The result is unique: for a representable layout the flat element sequence
fixes the root-axis order and the current shape fixes the group boundaries, so
two different op sequences with the same effect produce equal values.

Modelled class (scope)
----------------------

The algebra is total on the class ``C`` in which every root axis's blocks are
contiguous in the flat sequence and keep their relative order under a
reordering. ``C`` contains:

* every ``unsqueeze``/``squeeze`` (unit output axes own zero blocks);
* every ``flatten`` whose range is non-empty (it only removes a group
  boundary);
* ``unflatten``/``reshape`` whose boundaries either align with whole blocks, or
  split a *single* block (a base axis) into the requested extents. The latter
  covers ``x.reshape(2, 3)`` on a ``(6,)`` tensor; and
* a ``permute``/``transpose`` of a representable layout only when the new flat
  order keeps every root axis's own blocks in their original relative order.

The last restriction is a soundness requirement, not an omission. A split base
axis owns several blocks; permuting them apart changes the index map, but the
blocks' extents (and therefore the serialised slot value when the blocks were
split into equal extents) can stay identical. Accepting such a permutation would
hash-cons the permuted node onto the unpermuted class and materialise the wrong
graph. Block identity, not extent, decides composition: :meth:`Layout.permute`
compares the original flat index of every block in the new order and refuses
when a root axis's blocks are not increasing. A split is therefore reordered as
one unit at most.

An operation that would leave ``C`` -- reordering the parts of a base axis that
an earlier reshape split, regrouping so that a base axis's digits straddle
another base axis's digits, or a ``flatten`` whose ``start_dim`` is after its
``end_dim`` (PyTorch raises for that call, so it must stay a barrier) -- returns
``None``. ``None`` means "the slot map cannot represent this sequence"; the
rewrite engines then keep the original e-node for that step instead of composing
it. This is the one documented simplification: it is impossible to represent
arbitrary reshape/permute interleavings in bounded space (a reshape can produce
a non-separable index map such as ``a = (4*i + j) // 3``), so the algebra is
closed on ``C`` and honest about the boundary.

The algebra is defined for tensors whose extents are positive concrete
integers. Symbolic or zero extents are treated as layout roots. The mirror
lives in ``crates/markat-egraph/src/slots.rs``; the two are line-for-line
equivalent and the cross-engine suite replays the same scripts through both.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Sequence


def _is_dim(value: Any) -> bool:
    """Return whether ``value`` is a concrete integer extent."""
    return isinstance(value, int) and not isinstance(value, bool)


def concrete_shape(shape: Sequence[Any] | None) -> tuple[int, ...] | None:
    """Return ``shape`` as concrete integers, or ``None`` when not concrete."""
    if shape is None:
        return None
    out: list[int] = []
    for dim in shape:
        if not _is_dim(dim):
            return None
        out.append(int(dim))
    return tuple(out)


def _product(values: Iterable[int]) -> int:
    total = 1
    for value in values:
        total *= value
    return total


@dataclass(frozen=True)
class Block:
    """One mixed-radix digit block of a root axis."""

    base: int
    extent: int


@dataclass(frozen=True)
class Layout:
    """Canonical axis layout relative to the root tensor's axes."""

    shape: tuple[int, ...]
    base_shape: tuple[int, ...]
    blocks: tuple[Block, ...]
    groups: tuple[int, ...]

    # -- construction -------------------------------------------------------

    @classmethod
    def identity(cls, shape: Sequence[int]) -> "Layout | None":
        """Identity layout of a root tensor with concrete ``shape``."""
        base = tuple(int(dim) for dim in shape)
        if any(dim <= 0 for dim in base):
            return None
        blocks: list[Block] = []
        groups: list[int] = []
        for index, dim in enumerate(base):
            if dim > 1:
                blocks.append(Block(index, dim))
                groups.append(1)
            else:
                groups.append(0)
        return cls(base, base, tuple(blocks), tuple(groups))

    @classmethod
    def build(
        cls,
        shape: Sequence[int],
        base_shape: Sequence[int],
        blocks: Iterable[Block],
        groups: Sequence[int],
    ) -> "Layout | None":
        """Normalise and validate a layout, returning ``None`` when invalid."""
        shape_t = tuple(int(dim) for dim in shape)
        base_t = tuple(int(dim) for dim in base_shape)
        blocks_l = list(blocks)
        if any(dim < 0 for dim in shape_t):
            return None
        if any(dim <= 0 for dim in base_t):
            return None
        groups_t = tuple(int(count) for count in groups)
        if len(groups_t) != len(shape_t) or any(count < 0 for count in groups_t):
            return None
        if sum(groups_t) != len(blocks_l):
            return None

        # Canonicalise: merge adjacent same-base blocks inside each group, then
        # drop radix-1 blocks. Both steps preserve the index map exactly.
        merged_blocks: list[Block] = []
        merged_groups: list[int] = []
        position = 0
        for count in groups_t:
            group: list[Block] = []
            for block in blocks_l[position : position + count]:
                if not _is_dim(block.base) or not _is_dim(block.extent) or block.extent <= 0:
                    return None
                if group and group[-1].base == block.base:
                    group[-1] = Block(block.base, group[-1].extent * block.extent)
                else:
                    group.append(block)
            position += count
            group = [block for block in group if block.extent != 1]
            merged_groups.append(len(group))
            merged_blocks.extend(group)
        if sum(merged_groups) != len(merged_blocks):  # pragma: no cover - by construction
            return None

        # Each group's radix product must equal the current axis extent.
        position = 0
        for extent, count in zip(shape_t, merged_groups):
            if _product(block.extent for block in merged_blocks[position : position + count]) != extent:
                return None
            position += count

        # Every root axis's blocks must be contiguous, in root order, and their
        # radixes must multiply to its extent. Unit root axes own no blocks.
        seen: set[int] = set()
        index = 0
        while index < len(merged_blocks):
            base = merged_blocks[index].base
            if base < 0 or base >= len(base_t) or base in seen:
                return None
            run = 1
            product = merged_blocks[index].extent
            while index + run < len(merged_blocks) and merged_blocks[index + run].base == base:
                product *= merged_blocks[index + run].extent
                run += 1
            if product != base_t[base]:
                return None
            seen.add(base)
            index += run
        for base, extent in enumerate(base_t):
            if (extent > 1) != (base in seen):
                return None
        return cls(shape_t, base_t, tuple(merged_blocks), tuple(merged_groups))

    # -- queries ------------------------------------------------------------

    def is_identity(self) -> bool:
        """Whether this layout leaves the root tensor's axes and order intact."""
        identity = Layout.identity(self.base_shape)
        return (
            identity is not None
            and self.shape == identity.shape
            and self.blocks == identity.blocks
            and self.groups == identity.groups
        )

    def permutation(self) -> tuple[int, ...] | None:
        """Return the axis permutation when this layout is a pure reordering.

        The returned tuple maps output axis ``i`` to root axis
        ``permutation()[i]``. A layout with unit root axes, a merge, a split, or
        a rank change returns ``None``.
        """
        if any(extent <= 1 for extent in self.base_shape):
            return None
        if len(self.blocks) != len(self.base_shape) or len(self.groups) != len(self.shape):
            return None
        position = 0
        permutation: list[int] = []
        for count in self.groups:
            if count != 1:
                return None
            block = self.blocks[position]
            if block.extent != self.base_shape[block.base]:
                return None
            permutation.append(block.base)
            position += 1
        if sorted(permutation) != list(range(len(self.base_shape))):
            return None
        return tuple(permutation)

    # -- layout operations --------------------------------------------------

    def _group_starts(self) -> list[int]:
        starts: list[int] = []
        position = 0
        for count in self.groups:
            starts.append(position)
            position += count
        return starts

    def permute(self, dims: Sequence[Any]) -> "Layout | None":
        """Reorder axes by ``dims`` (PyTorch ``permute`` semantics).

        Returns ``None`` when the reordering would move one root axis's own
        blocks relative to each other (for example a reshape that split the
        axis and a later transpose of the resulting halves): the block
        extents alone cannot distinguish that map from the unpermuted one.
        """
        rank = len(self.shape)
        if len(dims) != rank:
            return None
        positions: list[int] = []
        for dim in dims:
            if not _is_dim(dim):
                return None
            value = int(dim)
            if value < -rank or value >= rank:
                return None
            positions.append(value % rank)
        if sorted(positions) != list(range(rank)):
            return None
        starts = self._group_starts()
        blocks: list[Block] = []
        origin: list[int] = []
        groups: list[int] = []
        shape: list[int] = []
        for position in positions:
            start = starts[position]
            blocks.extend(self.blocks[start : start + self.groups[position]])
            origin.extend(range(start, start + self.groups[position]))
            groups.append(self.groups[position])
            shape.append(self.shape[position])
        # Reordering groups must not reorder one root axis's own blocks: that
        # would silently change the mapping instead of composing the layout.
        # Extents are not enough to detect it: an equal split has identical
        # per-block extents, so compare each block's original flat index.
        seen_origin: dict[int, list[int]] = {}
        for old_index, block in zip(origin, blocks):
            seen_origin.setdefault(block.base, []).append(old_index)
        for indices in seen_origin.values():
            if any(first >= second for first, second in zip(indices, indices[1:])):
                return None
        return Layout.build(shape, self.base_shape, blocks, groups)

    def transpose(self, dim0: Any, dim1: Any) -> "Layout | None":
        """Swap two axes (PyTorch ``transpose`` semantics)."""
        rank = len(self.shape)
        if not _is_dim(dim0) or not _is_dim(dim1):
            return None
        first, second = int(dim0), int(dim1)
        if first < -rank or first >= rank or second < -rank or second >= rank:
            return None
        positions = list(range(rank))
        a, b = first % rank, second % rank
        positions[a], positions[b] = positions[b], positions[a]
        return self.permute(positions)

    def unsqueeze(self, dim: Any) -> "Layout | None":
        """Insert a unit axis at ``dim`` (PyTorch ``unsqueeze`` semantics)."""
        rank = len(self.shape)
        if not _is_dim(dim):
            return None
        value = int(dim)
        if value < -(rank + 1) or value > rank:
            return None
        position = value if value >= 0 else rank + 1 + value
        shape = self.shape[:position] + (1,) + self.shape[position:]
        groups = self.groups[:position] + (0,) + self.groups[position:]
        return Layout.build(shape, self.base_shape, self.blocks, groups)

    def squeeze(self, dim: Any = None) -> "Layout | None":
        """Remove a unit axis (PyTorch ``squeeze`` semantics).

        ``dim=None`` removes every unit axis. A named dimension that is not a
        unit is a no-op in PyTorch, so it returns the unchanged layout rather
        than ``None``; an out-of-range dimension is rejected.
        """
        rank = len(self.shape)
        if dim is None:
            keep = [index for index, extent in enumerate(self.shape) if extent != 1]
        else:
            if not _is_dim(dim):
                return None
            value = int(dim)
            if value < -rank or value >= rank:
                return None
            position = value % rank
            if self.shape[position] != 1:
                return self
            keep = [index for index in range(rank) if index != position]
        shape = tuple(self.shape[index] for index in keep)
        groups = tuple(self.groups[index] for index in keep)
        return Layout.build(shape, self.base_shape, self.blocks, groups)

    def flatten(self, start_dim: Any = 0, end_dim: Any = -1) -> "Layout | None":
        """Merge the axis range ``[start_dim, end_dim]`` (PyTorch ``flatten``).

        PyTorch raises when ``start_dim`` is after ``end_dim``, so that call is
        not representable: it returns ``None`` and stays a barrier instead of
        being dropped as a no-op.
        """
        rank = len(self.shape)
        if not _is_dim(start_dim) or not _is_dim(end_dim):
            return None
        start, end = int(start_dim), int(end_dim)
        if start < -rank or start >= rank or end < -rank or end >= rank:
            return None
        start %= rank
        end %= rank
        if start > end:
            return None
        merged = _product(self.shape[start : end + 1])
        shape = self.shape[:start] + (merged,) + self.shape[end + 1 :]
        groups = (
            self.groups[:start]
            + (sum(self.groups[start : end + 1]),)
            + self.groups[end + 1 :]
        )
        return Layout.build(shape, self.base_shape, self.blocks, groups)

    def unflatten(self, dim: Any, sizes: Sequence[Any]) -> "Layout | None":
        """Split one axis into ``sizes`` (PyTorch ``unflatten`` semantics)."""
        rank = len(self.shape)
        if not _is_dim(dim):
            return None
        value = int(dim)
        if value < -rank or value >= rank:
            return None
        position = value % rank
        resolved: list[int] = []
        for size in sizes:
            if not _is_dim(size) or int(size) < 0:
                return None
            resolved.append(int(size))
        if _product(resolved) != self.shape[position]:
            return None
        starts = self._group_starts()
        start = starts[position]
        count = self.groups[position]
        blocks = list(self.blocks)
        pieces: list[int] = []
        if count <= 1:
            if count == 0:
                # A zero-block (unit) group's extents multiply to one, so every
                # requested size is already one; kept as a defensive guard.
                if any(size != 1 for size in resolved):  # pragma: no cover
                    return None
                pieces = [0] * len(resolved)
            else:
                block = self.blocks[start]
                replacement = [Block(block.base, size) for size in resolved if size > 1]
                blocks[start : start + 1] = replacement
                pieces = [1 if size > 1 else 0 for size in resolved]
        else:
            index = start
            end = start + count
            for size in resolved:
                if size == 1:
                    pieces.append(0)
                    continue
                piece_start = index
                product = 1
                while index < end and product < size:
                    product *= self.blocks[index].extent
                    index += 1
                if product != size:
                    return None
                pieces.append(index - piece_start)
            if index != end:  # pragma: no cover - sizes multiply to the extent
                return None
        groups = self.groups[:position] + tuple(pieces) + self.groups[position + 1 :]
        return Layout.build(
            self.shape[:position] + tuple(resolved) + self.shape[position + 1 :],
            self.base_shape,
            blocks,
            groups,
        )

    def reshape(self, target: Sequence[Any]) -> "Layout | None":
        """Regroup axes row-major into ``target`` (PyTorch ``reshape``)."""
        total = _product(self.shape)
        resolved: list[int] = []
        inferred: int | None = None
        known = 1
        for dim in target:
            if not _is_dim(dim):
                return None
            value = int(dim)
            if value == -1:
                if inferred is not None:
                    return None
                inferred = len(resolved)
                resolved.append(-1)
                continue
            if value < 0:
                return None
            known *= value
            resolved.append(value)
        if inferred is None:
            if known != total:
                return None
        else:
            if known == 0 or total % known != 0:
                return None
            resolved[inferred] = total // known
        if not self.shape:
            groups = (0,) * len(resolved)
            return Layout.build(resolved, self.base_shape, self.blocks, groups)
        flattened = self.flatten(0, len(self.shape) - 1)
        if flattened is None:  # pragma: no cover - flatten always succeeds on C
            return None
        return flattened.unflatten(0, resolved)

    # -- serialisation ------------------------------------------------------

    def to_attrs(self) -> tuple[Any, ...]:
        """Encode as an e-node attribute tuple (hashable, FFI-stable)."""
        return (
            tuple(self.shape),
            tuple(self.base_shape),
            tuple((block.base, block.extent) for block in self.blocks),
            tuple(self.groups),
        )

    @classmethod
    def from_attrs(cls, attrs: Any) -> "Layout | None":
        """Decode :meth:`to_attrs` output, returning ``None`` when malformed."""
        if not isinstance(attrs, (tuple, list)) or len(attrs) != 4:
            return None
        raw_shape, raw_base, raw_blocks, raw_groups = attrs
        if not isinstance(raw_shape, (tuple, list)) or not isinstance(raw_base, (tuple, list)):
            return None
        if not isinstance(raw_blocks, (tuple, list)) or not isinstance(raw_groups, (tuple, list)):
            return None
        shape: list[int] = []
        base: list[int] = []
        blocks: list[Block] = []
        groups: list[int] = []
        for value in raw_shape:
            if not _is_dim(value):
                return None
            shape.append(int(value))
        for value in raw_base:
            if not _is_dim(value):
                return None
            base.append(int(value))
        for entry in raw_blocks:
            if not isinstance(entry, (tuple, list)) or len(entry) != 2:
                return None
            if not all(_is_dim(value) for value in entry):
                return None
            blocks.append(Block(int(entry[0]), int(entry[1])))
        for value in raw_groups:
            if not _is_dim(value):
                return None
            groups.append(int(value))
        return cls.build(shape, base, blocks, groups)


__all__ = ["Block", "Layout", "concrete_shape"]
