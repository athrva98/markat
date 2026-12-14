# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""E-graph data types shared by the Rust engine adapter and its callers.

The saturation engine itself lives in Rust (``markat._egraph_rs``, reached
through :mod:`markat.egraph._rs_bridge`); this module keeps only the Python
mirror types: :class:`ENode`, :class:`ClassMeta`, and the const-bounds
vocabulary the bridge and the pass runner share with it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable


def _attr_key(value: Any) -> Any:
    """Hash/eq key for an e-node attribute, distinguishing ``-0.0``/``+0.0``.

    Plain float equality conflates the two zero spellings (``-0.0 == 0.0``
    and their hashes agree), which would hashcons a ``+0.0`` scalar onto a
    ``-0.0`` scalar class and let a signed-zero rule read the wrong sign
    (MKT-1306). Zero floats therefore key on their sign bit; every other
    value keeps its plain Python equality/hash.
    """
    # Numeric kinds are tagged (MKT-1368): Python ``32 == 32.0`` and the
    # hashes agree, so an untagged key hashconses an int scalar onto a float
    # scalar class, while the native engine keeps ``Attr::Int`` and
    # ``Attr::Float`` distinct -- the two engines would then diverge, and
    # extraction could emit a float literal where the graph carried an int
    # literal (flipping tensor promotion on integral operands). Bool is
    # checked before int because ``bool`` subclasses it.
    if isinstance(value, bool):
        return ("_bool_", value)
    if isinstance(value, int):
        return ("_int_", value)
    if isinstance(value, float):
        if value == 0.0:
            return ("_float_zero_", math.copysign(1.0, value))
        return ("_float_", value)
    if isinstance(value, tuple):
        return tuple(_attr_key(item) for item in value)
    return value


@dataclass(frozen=True, eq=False)
class ENode:
    """Canonical expression node whose children are canonical e-class IDs.

    Equality and hashing are hand-written (``eq=False``) so attribute
    comparison goes through :func:`_attr_key`: two nodes whose float
    attributes differ only in the sign of a zero are *different* nodes.
    """

    op: str
    args: tuple[int, ...] = ()
    attrs: tuple[Any, ...] = ()

    def __eq__(self, other: Any) -> bool:
        if self is other:
            return True
        if not isinstance(other, ENode):
            return NotImplemented
        return (
            self.op == other.op
            and self.args == other.args
            and _attr_key(self.attrs) == _attr_key(other.attrs)
        )

    def __hash__(self) -> int:
        return hash((self.op, self.args, _attr_key(self.attrs)))

    def canonicalize(self, find_fn: Callable[[int], int]) -> ENode:
        if not self.args:
            return self
        new_args = tuple(find_fn(a) for a in self.args)
        if new_args == self.args:
            return self
        return ENode(self.op, new_args, self.attrs)


def _dtype_join_key(dtype: Any) -> str:
    """Join key for the dtype lattice (MKT-1381): the ``torch.``-stripped
    textual dtype. ``torch.float32``, ``"torch.float32"`` and ``"float32"``
    are the same concrete lattice element across the Python/Rust mirror
    spellings; only their keys are compared, the stored value is kept
    first-wins by :meth:`ClassMeta.merge_from`."""
    return str(dtype).removeprefix("torch.")


@dataclass
class ClassMeta:
    """Domain metadata attached to an equivalence class."""

    shape: tuple[Any, ...] | None = None
    dtype: Any = None
    is_const: bool = False
    scalar_val: float | int | None = None
    #: Lattice conflict poison (MKT-1381): ``None`` while the class's
    #: concrete dtype/shape claims are mutually consistent, else a
    #: human-readable reason naming the first conflicting pair (for
    #: example ``"dtype conflict: torch.float32 vs torch.int64"`` or
    #: ``"shape conflict: (2, 3) vs (4, 3)"``). Dtype poison dominates
    #: shape poison in the stored reason (MKT-1397): whenever the
    #: class's history contains a dtype conflict the stored reason is
    #: a dtype reason, so :attr:`dtype_conflict` reads True exactly
    #: when any dtype conflict was ever seen. Poison is monotone:
    #: once set it is never cleared within a saturation, and every
    #: later merge keeps it. Extraction declines any sink whose
    #: extracted subtree contains a *dtype*-conflicted class
    #: (:attr:`dtype_conflict`, composing with the MKT-1368 splice
    #: guard in the pass runner); shape conflicts are recorded for
    #: audit but do not decline, because shape stamps at the current
    #: producers are provenance-inconsistent (measured on the corpus:
    #: the template-run lift stamps a conv class with its input's
    #: shape), so a shape conflict does not imply the extracted form
    #: breaks the graph's dtype contract the way a dtype conflict
    #: does.
    conflict: str | None = None
    #: Per-element magnitude bounds of a tensor constant (MKT-1331):
    #: ``(max_abs, min_nonzero_abs, has_zero)`` over every element, with
    #: ``min_nonzero_abs == inf`` when no element is nonzero and
    #: ``max_abs == inf`` when any element is nonfinite. ``None`` means the
    #: elements are unknown to the rule context (a non-constant class, a
    #: synthetic constant whose tensor the lifter did not summarise, or a
    #: constant combination whose bounds cannot be derived soundly).
    const_bounds: tuple[float, float, bool] | None = None

    @property
    def dtype_conflict(self) -> bool:
        """Whether this class carries a dtype lattice conflict (MKT-1381)."""
        return self.conflict is not None and self.conflict.startswith("dtype conflict:")

    def merge_from(self, other: ClassMeta) -> None:
        # Semilattice join (MKT-1381) over the flat dtype/shape domains
        # {unknown} ∪ {concrete} ∪ {conflict}. Unknown adopts concrete in
        # either direction and agreeing concrete values are unchanged --
        # exactly the pre-lattice first-wins behaviour; two *different*
        # concrete values instead of silently discarding one side set
        # ``conflict`` (first reason wins within a kind) and keep the
        # stored value first-wins so downstream rules observe the same
        # metadata they always have. Poison already carried by either
        # side propagates and is never cleared: once poisoned, always
        # poisoned within the saturation. MKT-1397: dtype poison
        # dominates shape poison in the stored reason, so the dtype
        # candidate is resolved first -- own dtype reason, then an
        # inherited dtype reason, then a newly discovered concrete
        # dtype disagreement -- and it overrides any non-dtype reason
        # (own or inherited shape poison, or a shape disagreement in
        # this same merge) while never replacing an earlier dtype
        # reason. With no dtype candidate the inherited-then-shape
        # order below is the exact pre-MKT-1397 behaviour, so
        # single-kind reasons are byte-identical. This order of checks
        # is mirrored operation-for-operation in
        # `ClassMeta::merge_from` in `egraph.rs`, including the reason
        # strings.
        dtype_reason: str | None = None
        if self.conflict is not None and self.conflict.startswith("dtype conflict:"):
            dtype_reason = self.conflict
        elif other.conflict is not None and other.conflict.startswith("dtype conflict:"):
            dtype_reason = other.conflict
        elif (
            self.dtype is not None
            and other.dtype is not None
            and _dtype_join_key(self.dtype) != _dtype_join_key(other.dtype)
        ):
            dtype_reason = f"dtype conflict: {self.dtype} vs {other.dtype}"
        if dtype_reason is not None:
            self.conflict = dtype_reason
        elif self.conflict is None and other.conflict is not None:
            self.conflict = other.conflict
        if self.shape is None and other.shape is not None:
            self.shape = other.shape
        elif (
            self.conflict is None
            and self.shape is not None
            and other.shape is not None
            and self.shape != other.shape
        ):
            self.conflict = f"shape conflict: {self.shape} vs {other.shape}"
        if self.dtype is None and other.dtype is not None:
            self.dtype = other.dtype
        # If ANY representation in the equivalence class is constant, the value is constant!
        if other.is_const:
            self.is_const = True
        if self.scalar_val is None and other.scalar_val is not None:
            self.scalar_val = other.scalar_val
        # Bounds describe the union of both classes' constant elements, so
        # two known summaries combine conservatively (widest max, smallest
        # nonzero, zero-presence OR); a lone known summary is kept, exactly
        # like ``scalar_val`` above.
        if other.const_bounds is not None:
            if self.const_bounds is None:
                self.const_bounds = other.const_bounds
            else:
                self.const_bounds = (
                    max(self.const_bounds[0], other.const_bounds[0]),
                    min(self.const_bounds[1], other.const_bounds[1]),
                    self.const_bounds[2] or other.const_bounds[2],
                )


#: Operators that preserve the element multiset of a single operand (layout
#: moves plus negation), so a constant operand's magnitude bounds carry to
#: the result class unchanged (MKT-1331).
ELEMENT_PRESERVING_OPS: frozenset[str] = frozenset(
    {
        "reshape",
        "permute",
        "transpose",
        "flatten",
        "unflatten",
        "unsqueeze",
        "squeeze",
        "layout",
        "contiguous",
        "neg",
    }
)


def derived_const_bounds(meta: ClassMeta) -> tuple[float, float, bool] | None:
    """Element bounds of a class: scalar-derived when the class denotes a
    scalar literal, else its lifter-supplied ``const_bounds``."""
    if meta.scalar_val is not None:
        magnitude = abs(float(meta.scalar_val))
        return (magnitude, magnitude if magnitude > 0.0 else float("inf"), magnitude == 0.0)
    return meta.const_bounds

