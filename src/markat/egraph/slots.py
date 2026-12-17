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

The algebra is total on the class in which every root axis's blocks keep
their relative order in the flat sequence (``permute`` enforces this by
comparing original flat indices) and multiply to that root axis's extent
(``build`` enforces this per root axis). A root axis's blocks may *straddle*
other root axes' blocks -- the MHA head-split
``[B, S, D=H*Dh] -> reshape(B, S, H, Dh) -> transpose(1, 2)`` pattern, whose
flat blocks are ``[B, H, S, Dh]``, is representable -- as long as the split
parts of one axis are never reordered relative to each other. The class
contains:

* every ``unsqueeze``/``squeeze`` (unit output axes own zero blocks);
* every ``flatten`` whose range is non-empty (it only removes a group
  boundary);
* ``unflatten``/``reshape`` whose piece boundaries align with whole blocks
  or split a block exactly (an exact monomial division of the block's
  remaining tail). The latter covers ``x.reshape(2, 3)`` on a ``(6,)`` tensor,
  the head splits above, and reshapes like ``(B, S, 768) -> (-1, 12, 64)``
  whose first piece spans whole blocks while a later boundary splits the
  ``768`` block into ``12 * 64``; and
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
one unit at most, and its parts may straddle other axes only as whole digits of
the flat sequence, never swapped among themselves.

An operation that would leave the modelled class -- reordering the parts of a
base axis that an earlier reshape split, a regrouping whose boundary cuts
through the middle of a block it cannot split exactly, or a ``flatten`` whose
``start_dim`` is after its ``end_dim`` (PyTorch raises for that call, so it
must stay a barrier) -- returns ``None``. ``None`` means "the slot map cannot
represent this sequence"; the rewrite engines then keep the original e-node
for that step instead of composing it. This is the one documented
simplification: it is impossible to represent arbitrary reshape/permute
interleavings in bounded space (a reshape can produce a non-separable index
map such as ``a = (4*i + j) // 3``), so the algebra is closed on its class and
honest about the boundary. :meth:`Layout.decline_diagnostic` reports, for a
candidate ``build`` value, the exact reason validation declined it.

Symbolic extents (MKT-1383 slice 1)
-----------------------------------

Extents are *monomials*: a concrete positive integer, or a :class:`SymDim`
``coeff * prod(symbol ** exp)`` over named symbols. Concrete extents stay
plain ``int`` values everywhere (serialised attrs are byte-identical to the
pre-symbolic form). :func:`canonical_dim` accepts ints, ``SymDim`` values,
monomial strings (``"B"``, ``"12*B*S"``, ``"B**2"``), ``sympy`` monomial
expressions and torch ``SymInt`` values, and declines everything else.
Non-monomial extents (adds, floor divisions, rationals) are not representable
and decline with a diagnostic from :func:`dim_decline_reason`; they are never
approximated.

Every equality the algebra needs -- group radix products, per-root-axis
products, ``-1`` reshape inference, split boundaries -- is decided by exact
monomial equality or exact monomial division (:func:`exact_divide`). A split
records its factorisation by construction: splitting a root extent ``D`` into
blocks ``H`` and ``Dh`` is accepted exactly when ``H * Dh == D`` as monomials,
which is the provable divisibility fact the straddle validation then relies
on. When the facts do not prove an equality the operation returns ``None``
instead of guessing.

The mirror lives in ``crates/markat-egraph/src/slots.rs``; the two are
line-for-line equivalent and the cross-engine suite replays the same scripts
through both.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Iterable, Sequence

if TYPE_CHECKING:
    from markat.egraph.core import ENode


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


_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


@dataclass(frozen=True)
class SymDim:
    """A symbolic monomial extent: ``coeff * prod(symbol ** exp)``.

    Canonical instances have ``coeff >= 1``, factors sorted by symbol name
    with exponents ``>= 1``, and at least one factor; a factor-free monomial
    canonicalises to a plain ``int`` (see :func:`canonical_dim`), so a stored
    layout extent is either an ``int`` or a factor-bearing ``SymDim``.
    """

    coeff: int = 1
    factors: tuple[tuple[str, int], ...] = ()

    def __post_init__(self) -> None:
        merged: dict[str, int] = {}
        for name, exponent in self.factors:
            if exponent:
                merged[name] = merged.get(name, 0) + int(exponent)
        object.__setattr__(
            self,
            "factors",
            tuple(sorted((name, exp) for name, exp in merged.items() if exp > 0)),
        )

    def __str__(self) -> str:
        parts: list[str] = []
        if self.coeff != 1 or not self.factors:
            parts.append(str(self.coeff))
        for name, exponent in self.factors:
            parts.append(name if exponent == 1 else f"{name}**{exponent}")
        return "*".join(parts)


def _parse_monomial_text(text: str) -> tuple[int, tuple[tuple[str, int], ...]] | None:
    """Parse ``coeff * prod(symbol ** exp)`` text, or ``None`` when not a monomial."""
    cleaned = text.strip().replace("**", "^").replace(" ", "")
    if not cleaned:
        return None
    coeff = 1
    factors: dict[str, int] = {}
    for token in cleaned.split("*"):
        if not token:
            return None
        if "^" in token:
            name, _, exponent_text = token.partition("^")
            if not _NAME_RE.fullmatch(name) or not exponent_text.isdigit():
                return None
            exponent = int(exponent_text)
            if exponent:
                factors[name] = factors.get(name, 0) + exponent
        elif token.isdigit():
            coeff *= int(token)
        elif _NAME_RE.fullmatch(token):
            factors[token] = factors.get(token, 0) + 1
        else:
            return None
    if coeff <= 0:
        return None
    return coeff, tuple(sorted(factors.items()))


def canonical_dim(value: Any) -> int | SymDim | None:
    """Canonicalise one extent to ``int`` or :class:`SymDim`, or ``None``.

    Accepts concrete ints, ``SymDim`` values, monomial strings, ``sympy``
    monomial expressions (``Symbol``, ``Mul``, ``Pow``, ``Integer``) and
    torch ``SymInt`` values -- the spellings a dynamic-shape export carries.
    Everything else (bools, floats, non-monomial expressions, malformed
    text) declines; see :func:`dim_decline_reason`.
    """
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return int(value)
    if isinstance(value, SymDim):
        if value.coeff <= 0:
            return None
        for name, exponent in value.factors:
            if exponent < 1 or not _NAME_RE.fullmatch(name):
                return None
        if not value.factors:
            return int(value.coeff)
        return value
    if isinstance(value, str):
        parsed = _parse_monomial_text(value)
        if parsed is None:
            return None
        coeff, factors = parsed
        return coeff if not factors else SymDim(coeff, factors)
    module = type(value).__module__
    if module.startswith("sympy") or (
        module == "torch" and type(value).__name__ == "SymInt"
    ):
        parsed = _parse_monomial_text(str(value))
        if parsed is None:
            return None
        coeff, factors = parsed
        return coeff if not factors else SymDim(coeff, factors)
    return None


def dim_decline_reason(value: Any) -> str | None:
    """Why ``value`` is not a representable extent, or ``None`` when it is."""
    if canonical_dim(value) is not None:
        return None
    if isinstance(value, bool):
        return "boolean extents are not dimensions"
    if isinstance(value, float):
        return f"non-integer extent {value!r} is not a monomial dimension"
    if isinstance(value, str):
        return (
            f"extent {value!r} is not a monomial "
            "(coeff * prod(symbol ** exp))"
        )
    module = type(value).__module__
    if module.startswith("sympy") or (
        module == "torch" and type(value).__name__ == "SymInt"
    ):
        return f"extent {value!r} is not a monomial dimension"
    return f"unsupported dimension type {type(value).__name__}"


def _mono(dim: Any) -> tuple[int, tuple[tuple[str, int], ...]] | None:
    """The ``(coeff, factors)`` monomial of a canonicalisable extent."""
    canonical = canonical_dim(dim)
    if canonical is None:
        return None
    if isinstance(canonical, int):
        return canonical, ()
    return canonical.coeff, canonical.factors


def _from_mono(coeff: int, factors: Iterable[tuple[str, int]]) -> int | SymDim:
    items = tuple(sorted((name, exp) for name, exp in factors if exp > 0))
    if not items:
        return int(coeff)
    return SymDim(int(coeff), items)


def _is_unit(dim: Any) -> bool:
    """Whether ``dim`` is provably the unit extent one."""
    return _mono(dim) == (1, ())


def dim_product(dims: Iterable[Any]) -> int | SymDim | None:
    """Exact monomial product of extents, or ``None`` when any is unusable."""
    coeff = 1
    factors: dict[str, int] = {}
    seen_zero = False
    for dim in dims:
        mono = _mono(dim)
        if mono is None:
            return None
        part_coeff, part_factors = mono
        if part_coeff == 0:
            seen_zero = True
            continue
        if part_coeff < 0:
            return None
        coeff *= part_coeff
        for name, exponent in part_factors:
            factors[name] = factors.get(name, 0) + exponent
    if seen_zero:
        return 0
    return _from_mono(coeff, factors.items())


def exact_divide(numerator: Any, denominator: Any) -> int | SymDim | None:
    """Exact monomial quotient ``numerator / denominator``, or ``None``.

    ``None`` means the division is not provable from the monomials alone:
    a zero divisor, a non-divisible coefficient, or a factor the numerator
    does not carry with sufficient exponent. Callers decline on ``None``
    rather than guessing an extent.
    """
    num = _mono(numerator)
    den = _mono(denominator)
    if num is None or den is None:
        return None
    num_coeff, num_factors = num
    den_coeff, den_factors = den
    if den_coeff == 0 or den_coeff < 0 or num_coeff < 0:
        return None
    if num_coeff % den_coeff != 0:
        return None
    remaining = dict(num_factors)
    for name, exponent in den_factors:
        if remaining.get(name, 0) < exponent:
            return None
        remaining[name] -= exponent
    return _from_mono(num_coeff // den_coeff, remaining.items())


def symbolic_shape(shape: Sequence[Any] | None) -> tuple[int | SymDim, ...] | None:
    """Return ``shape`` as canonical monomial extents, or ``None``.

    ``None`` when the shape is missing or any extent is not a representable
    monomial (see :func:`canonical_dim`).
    """
    if shape is None:
        return None
    out: list[int | SymDim] = []
    for dim in shape:
        canonical = canonical_dim(dim)
        if canonical is None:
            return None
        out.append(canonical)
    return tuple(out)


def slot_algebra_enabled() -> bool:
    """Whether the slot-algebra rule set is active (``MARKAT_SLOT_ALGEBRA=0`` off).

    The switch exists so the linear-growth test can measure the pre-slot rule
    set on the identical graphs. It only gates the names returned by
    :func:`markat.egraph._rs_bridge.standard_rule_names`; the native engine
    runs whatever rule names the caller supplies.
    """
    value = os.environ.get("MARKAT_SLOT_ALGEBRA", "1").strip().lower()
    return value not in ("0", "false", "no", "off")


#: ``slice`` e-node guard value: 1 marks a slice whose base is a single-use
#: matmul, so rewriting it to a weight-column matmul cannot duplicate work.
PRUNABLE_SLICE = 1
#: ``slice`` e-node guard value: 0 marks any other static slice.
PLAIN_SLICE = 0


def _int_attrs(node: ENode) -> tuple[int, ...] | None:
    """Positional integer attributes of an e-node, or ``None`` if any is not an int."""
    out: list[int] = []
    for value in node.attrs:
        if isinstance(value, bool) or not isinstance(value, int):
            return None
        out.append(int(value))
    return tuple(out)


def _slice_bounds(
    shape: tuple[int | SymDim, ...], index: Any
) -> tuple[int, int, int] | None:
    """Shared single-axis slice normalisation over a validated shape tuple.

    The sliced axis must have a concrete positive-integer extent so
    ``start < size`` and ``stop <= size`` are provable; non-sliced axes
    may carry symbolic extents.
    """
    if isinstance(index, slice):
        index = (index,)
    if not isinstance(index, tuple) or not index:
        return None
    if sum(1 for item in index if item is Ellipsis) > 1:
        return None
    expanded: list[Any] = []
    for item in index:
        if item is Ellipsis:
            others = len(index) - 1
            expanded.extend([slice(None)] * max(len(shape) - others, 0))
        else:
            expanded.append(item)
    if len(expanded) > len(shape):
        return None
    full = slice(None, None, None)
    axis: int | None = None
    bounds: tuple[int, int] | None = None
    for position, item in enumerate(expanded):
        if not isinstance(item, slice):
            return None
        if item == full:
            continue
        if axis is not None:
            return None
        if item.step not in (None, 1):
            return None
        for bound in (item.start, item.stop):
            if bound is not None and (
                isinstance(bound, bool) or not isinstance(bound, int) or bound < 0
            ):
                return None
        size = shape[position]
        if isinstance(size, bool) or not isinstance(size, int):
            return None
        start = 0 if item.start is None else item.start
        stop = size if item.stop is None else item.stop
        if start >= size or stop > size or start >= stop:
            return None
        axis, bounds = position, (start, stop)
    if axis is None or bounds is None:
        return None
    return (axis, bounds[0], bounds[1])


def static_slice_bounds(
    shape: tuple[Any, ...] | None, index: Any
) -> tuple[int, int, int] | None:
    """Normalise a static single-axis slice to ``(axis, start, end)``.

    Accepted form: a tuple index (or one bare ``slice``) with at most one
    non-full entry, which must be a ``slice`` with ``step`` of ``None``/``1``
    and non-negative integer bounds that keep the result non-empty inside the
    concrete input shape. ``Ellipsis`` expands to full slices. Everything else
    -- integer indexing (which drops an axis), advanced/boolean/tensor
    indexing, ``None`` new axes, negative bounds, any other step, symbolic
    bounds, unknown shapes, or a full slice (which is not a selection at all)
    -- returns ``None``.
    """
    if not isinstance(shape, tuple) or not shape:
        return None
    concrete = concrete_shape(shape)
    if concrete is None:
        return None
    return _slice_bounds(concrete, index)


def symbolic_slice_bounds(
    shape: tuple[Any, ...] | None, index: Any
) -> tuple[int, int, int] | None:
    """Normalise a static single-axis slice on a possibly symbolic ``shape``.

    Non-sliced axes may carry monomial :class:`SymDim` extents; the sliced
    axis itself must have a concrete integer extent so ``0 <= start < stop <= size``
    is provable. Returns ``None`` when the sliced axis is symbolic or any
    bound/index rule fails.
    """
    if not isinstance(shape, tuple) or not shape:
        return None
    sym = symbolic_shape(shape)
    if sym is None:
        return None
    return _slice_bounds(sym, index)


def _dim_to_attr(dim: Any) -> int | str:
    """Serialise one canonical extent: ints stay ints, monomials become text."""
    if isinstance(dim, SymDim):
        return str(dim)
    return int(dim)  # type: ignore[arg-type]


@dataclass(frozen=True)
class Block:
    """One mixed-radix digit block of a root axis."""

    base: int
    extent: int | SymDim


@dataclass(frozen=True)
class Layout:
    """Canonical axis layout relative to the root tensor's axes."""

    shape: tuple[int | SymDim, ...]
    base_shape: tuple[int | SymDim, ...]
    blocks: tuple[Block, ...]
    groups: tuple[int, ...]

    # -- construction -------------------------------------------------------

    @classmethod
    def identity(cls, shape: Sequence[Any]) -> "Layout | None":
        """Identity layout of a root tensor with monomial ``shape``."""
        base_list: list[int | SymDim] = []
        for dim in shape:
            canonical = canonical_dim(dim)
            if canonical is None:
                return None
            base_list.append(canonical)
        base = tuple(base_list)
        if any(isinstance(dim, int) and dim <= 0 for dim in base):
            return None
        blocks: list[Block] = []
        groups: list[int] = []
        for index, dim in enumerate(base):
            if not _is_unit(dim):
                blocks.append(Block(index, dim))
                groups.append(1)
            else:
                groups.append(0)
        return cls(base, base, tuple(blocks), tuple(groups))

    @classmethod
    def _build_checked(
        cls,
        shape: Sequence[Any],
        base_shape: Sequence[Any],
        blocks: Iterable[Block],
        groups: Sequence[Any],
    ) -> tuple["Layout | None", str | None]:
        """Normalise and validate, returning ``(layout, None)`` or ``(None, reason)``."""
        try:
            raw_shape = list(shape)
            raw_base = list(base_shape)
            blocks_l = list(blocks)
            raw_groups = list(groups)
        except TypeError:
            return None, "shape, base_shape, blocks and groups must be sequences"
        shape_t: list[int | SymDim] = []
        for dim in raw_shape:
            canonical = canonical_dim(dim)
            if canonical is None:
                return None, f"shape extent declined: {dim_decline_reason(dim)}"
            if isinstance(canonical, int) and canonical < 0:
                return None, f"negative shape extent {canonical}"
            if isinstance(canonical, int) and canonical == 0:
                return None, "zero shape extent is not representable"
            shape_t.append(canonical)
        base_t: list[int | SymDim] = []
        for dim in raw_base:
            canonical = canonical_dim(dim)
            if canonical is None:
                return None, f"base extent declined: {dim_decline_reason(dim)}"
            if isinstance(canonical, int) and canonical <= 0:
                return None, f"non-positive base extent {canonical}"
            base_t.append(canonical)
        groups_t: list[int] = []
        for count in raw_groups:
            if not _is_dim(count) or int(count) < 0:
                return None, f"invalid group count {count!r}"
            groups_t.append(int(count))
        if len(groups_t) != len(shape_t):
            return None, (
                f"group count {len(groups_t)} does not match rank {len(shape_t)}"
            )
        if sum(groups_t) != len(blocks_l):
            return None, (
                f"groups sum to {sum(groups_t)} blocks, got {len(blocks_l)}"
            )

        # Canonicalise: merge adjacent same-base blocks inside each group, then
        # drop radix-1 blocks. Both steps preserve the index map exactly.
        merged_blocks: list[Block] = []
        merged_groups: list[int] = []
        position = 0
        for count in groups_t:
            group: list[Block] = []
            for block in blocks_l[position : position + count]:
                base_index = getattr(block, "base", None)
                raw_extent = getattr(block, "extent", None)
                if not _is_dim(base_index) or int(base_index) < 0:
                    return None, f"block base {base_index!r} is not a root axis index"
                extent = canonical_dim(raw_extent)
                if extent is None:
                    return None, (
                        f"block extent declined: {dim_decline_reason(raw_extent)}"
                    )
                if isinstance(extent, int) and extent <= 0:
                    return None, f"non-positive block extent {extent}"
                if group and group[-1].base == int(base_index):
                    merged_extent = dim_product([group[-1].extent, extent])
                    # Both extents canonicalised above, so the product exists.
                    assert merged_extent is not None
                    group[-1] = Block(int(base_index), merged_extent)
                else:
                    group.append(Block(int(base_index), extent))
            position += count
            group = [block for block in group if not _is_unit(block.extent)]
            merged_groups.append(len(group))
            merged_blocks.extend(group)

        # Each group's radix product must equal the current axis extent.
        position = 0
        for extent, count in zip(shape_t, merged_groups):
            product = dim_product(
                block.extent for block in merged_blocks[position : position + count]
            )
            if product is None or _mono(product) != _mono(extent):
                return None, (
                    f"group radix product {product} does not equal extent {extent}"
                )
            position += count

        # Every root axis's blocks must multiply to its extent. Blocks of one
        # root axis may straddle other root axes (the head-split pattern), so
        # contiguity is NOT required; the per-axis product is the provable
        # factorisation fact. Relative order inside one axis is a producer
        # invariant enforced by Layout.permute's origin check, not decidable
        # from extents alone. Unit root axes own no blocks (their product,
        # the empty product 1, must equal the unit extent).
        for base, extent in enumerate(base_t):
            product = dim_product(
                block.extent for block in merged_blocks if block.base == base
            )
            if product is None or _mono(product) != _mono(extent):
                return None, (
                    f"root axis {base} blocks multiply to {product}, "
                    f"not its extent {extent}"
                )
        if any(block.base >= len(base_t) for block in merged_blocks):
            bad = next(block for block in merged_blocks if block.base >= len(base_t))
            return None, f"block base {bad.base} out of range for rank {len(base_t)}"
        layout = cls(
            tuple(shape_t), tuple(base_t), tuple(merged_blocks), tuple(merged_groups)
        )
        return layout, None

    @classmethod
    def build(
        cls,
        shape: Sequence[Any],
        base_shape: Sequence[Any],
        blocks: Iterable[Block],
        groups: Sequence[Any],
    ) -> "Layout | None":
        """Normalise and validate a layout, returning ``None`` when invalid."""
        layout, _reason = cls._build_checked(shape, base_shape, blocks, groups)
        return layout

    @classmethod
    def decline_diagnostic(
        cls,
        shape: Sequence[Any],
        base_shape: Sequence[Any],
        blocks: Iterable[Block],
        groups: Sequence[Any],
    ) -> str | None:
        """Why :meth:`build` declines this value, or ``None`` when it accepts."""
        _layout, reason = cls._build_checked(shape, base_shape, blocks, groups)
        return reason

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
        if any(isinstance(dim, int) and dim <= 1 for dim in self.base_shape):
            return None
        if len(self.blocks) != len(self.base_shape) or len(self.groups) != len(self.shape):
            return None
        position = 0
        permutation: list[int] = []
        for count in self.groups:
            if count != 1 or position >= len(self.blocks):
                return None
            block = self.blocks[position]
            if not _is_dim(block.base) or block.base >= len(self.base_shape):
                return None
            if _mono(block.extent) != _mono(self.base_shape[block.base]):
                return None
            permutation.append(int(block.base))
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
        Moving a whole split axis across other axes -- straddling them with
        its parts in their original relative order -- is representable.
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
        shape: list[Any] = []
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
        provable unit is a no-op in PyTorch, so it returns the unchanged layout
        rather than ``None``; an out-of-range dimension is rejected. A symbolic
        extent is never a provable unit, so it is kept.
        """
        rank = len(self.shape)
        if dim is None:
            keep = [index for index, extent in enumerate(self.shape) if not _is_unit(extent)]
        else:
            if not _is_dim(dim):
                return None
            value = int(dim)
            if value < -rank or value >= rank:
                return None
            position = value % rank
            if not _is_unit(self.shape[position]):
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
        merged = dim_product(self.shape[start : end + 1])
        if merged is None:
            return None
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
        resolved: list[int | SymDim] = []
        for size in sizes:
            canonical = canonical_dim(size)
            if canonical is None or (isinstance(canonical, int) and canonical <= 0):
                return None
            resolved.append(canonical)
        if _mono(dim_product(resolved)) != _mono(self.shape[position]):
            return None
        starts = self._group_starts()
        start = starts[position]
        count = self.groups[position]
        blocks = list(self.blocks)
        pieces: list[int] = []
        if count == 0:
            # A zero-block (unit) group's extents multiply to one, so every
            # requested size is already one; kept as a defensive guard.
            if any(not _is_unit(size) for size in resolved):
                return None
            pieces = [0] * len(resolved)
        else:
            # Factor refinement (MKT-1383): walk the group's blocks once,
            # splitting a block exactly when a piece boundary falls inside
            # it. Every split is an exact monomial division, so the pieces
            # record their factorisation of each block (``768 = 12 * 64``
            # inside a multi-block group, ``B*S`` spanning two blocks, ...).
            # A piece that neither divides nor is divided by the remaining
            # block tail is unprovable and declines.
            end = start + count
            index = start
            remaining = canonical_dim(self.blocks[index].extent)
            if remaining is None:
                return None
            refined: list[Block] = []
            for size in resolved:
                if _is_unit(size):
                    pieces.append(0)
                    continue
                need: int | SymDim = size
                piece_blocks = 0
                while not _is_unit(need):
                    if index >= end:
                        return None
                    whole = exact_divide(need, remaining)
                    if whole is not None:
                        refined.append(Block(self.blocks[index].base, remaining))
                        piece_blocks += 1
                        need = whole
                        index += 1
                        if index < end:
                            next_remaining = canonical_dim(self.blocks[index].extent)
                            if next_remaining is None:
                                return None
                            remaining = next_remaining
                        else:
                            remaining = 1
                        continue
                    rest = exact_divide(remaining, need)
                    if rest is None:
                        return None
                    refined.append(Block(self.blocks[index].base, need))
                    piece_blocks += 1
                    remaining = rest
                    need = 1
                pieces.append(piece_blocks)
            if index != end or not _is_unit(remaining):
                return None
            blocks[start:end] = refined
        groups = self.groups[:position] + tuple(pieces) + self.groups[position + 1 :]
        return Layout.build(
            self.shape[:position] + tuple(resolved) + self.shape[position + 1 :],
            self.base_shape,
            blocks,
            groups,
        )

    def reshape(self, target: Sequence[Any]) -> "Layout | None":
        """Regroup axes row-major into ``target`` (PyTorch ``reshape``)."""
        total = dim_product(self.shape)
        if total is None:
            return None
        resolved: list[int | SymDim] = []
        inferred: int | None = None
        known_dims: list[int | SymDim] = []
        for dim in target:
            if _is_dim(dim) and int(dim) == -1:
                if inferred is not None:
                    return None
                inferred = len(resolved)
                resolved.append(-1)
                continue
            canonical = canonical_dim(dim)
            if canonical is None or (isinstance(canonical, int) and canonical < 0):
                return None
            known_dims.append(canonical)
            resolved.append(canonical)
        known = dim_product(known_dims)
        if known is None:
            return None
        if inferred is None:
            if _mono(known) != _mono(total):
                return None
        else:
            quotient = exact_divide(total, known)
            if quotient is None:
                return None
            resolved[inferred] = quotient
        if not self.shape:
            groups = (0,) * len(resolved)
            return Layout.build(resolved, self.base_shape, self.blocks, groups)
        flattened = self.flatten(0, len(self.shape) - 1)
        if flattened is None:
            return None
        return flattened.unflatten(0, resolved)

    # -- serialisation ------------------------------------------------------

    def to_attrs(self) -> tuple[Any, ...]:
        """Encode as an e-node attribute tuple (hashable, FFI-stable)."""
        return (
            tuple(_dim_to_attr(dim) for dim in self.shape),
            tuple(_dim_to_attr(dim) for dim in self.base_shape),
            tuple((block.base, _dim_to_attr(block.extent)) for block in self.blocks),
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
        if not isinstance(raw_blocks, (tuple, list)):
            return None
        blocks: list[Block] = []
        for entry in raw_blocks:
            if not isinstance(entry, (tuple, list)) or len(entry) != 2:
                return None
            base_value, extent_value = entry
            if not _is_dim(base_value):
                return None
            extent = canonical_dim(extent_value)
            if extent is None:
                return None
            blocks.append(Block(int(base_value), extent))
        return cls.build(raw_shape, raw_base, blocks, raw_groups)


__all__ = [
    "Block",
    "Layout",
    "PLAIN_SLICE",
    "PRUNABLE_SLICE",
    "SymDim",
    "canonical_dim",
    "concrete_shape",
    "dim_decline_reason",
    "dim_product",
    "exact_divide",
    "slot_algebra_enabled",
    "static_slice_bounds",
    "symbolic_shape",
    "symbolic_slice_bounds",
]
