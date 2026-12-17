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
import sys
from dataclasses import dataclass
from typing import Any, Callable, Sequence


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


def _scalar_join_key(value: float | int) -> tuple[Any, ...]:
    """Exact provenance key for scalar constants (MKT-1501 / #331).

    Distinguishes ``bool``, ``int``, and ``float`` (including ``+0.0`` vs
    ``-0.0``) so ``int(2)`` and ``float(2.0)`` never compare equal in the
    scalar-constant semilattice.
    """
    if isinstance(value, bool):
        return ("_bool_", value)
    if isinstance(value, int):
        return ("_int_", value)
    if value == 0.0:
        return ("_float_zero_", math.copysign(1.0, value))
    return ("_float_", value)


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
    #: Scalar constant lattice poison (MKT-1501 / #331): ``True`` when two
    #: distinct scalar constant values (or kinds, e.g. ``int`` vs ``float``)
    #: were merged; monotone so ``scalar_val`` stays ``None`` (Top).
    scalar_conflict: bool = False
    #: Per-element magnitude bounds of a tensor constant (MKT-1331):
    #: ``(max_abs, min_nonzero_abs, has_zero)`` over every element, with
    #: ``min_nonzero_abs == inf`` when no element is nonzero and
    #: ``max_abs == inf`` when any element is nonfinite. ``None`` means the
    #: elements are unknown to the rule context (a non-constant class, a
    #: synthetic constant whose tensor the lifter did not summarise, or a
    #: constant combination whose bounds cannot be derived soundly).
    const_bounds: tuple[float, float, bool] | None = None
    #: Value-range interval ``(lo, hi)`` over all elements of this class
    #: (MKT-1504). ``None`` means no interval has been measured; ``(nan, nan)``
    #: or ``(-inf, +inf)`` represents an unbounded/non-finite top element.
    interval: tuple[float, float] | None = None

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
        if self.scalar_conflict or other.scalar_conflict:
            self.scalar_conflict = True
            self.scalar_val = None
        elif self.scalar_val is None and other.scalar_val is not None:
            self.scalar_val = other.scalar_val
        elif (
            self.scalar_val is not None
            and other.scalar_val is not None
            and _scalar_join_key(self.scalar_val) != _scalar_join_key(other.scalar_val)
        ):
            self.scalar_conflict = True
            self.scalar_val = None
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
        if other.interval is not None:
            self.interval = interval_join(self.interval, other.interval)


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


def _interval_has_nan(iv: tuple[float, float]) -> bool:
    return math.isnan(iv[0]) or math.isnan(iv[1])


def _interval_is_finite_valid(iv: tuple[float, float]) -> bool:
    lo, hi = iv
    return math.isfinite(lo) and math.isfinite(hi) and lo <= hi


def interval_join(
    first: tuple[float, float] | None,
    second: tuple[float, float] | None,
) -> tuple[float, float] | None:
    """NaN/Inf-safe semilattice join of two intervals (MKT-1504).

    ``None`` is bottom (unknown) and adopts the other side; any ``NaN`` or
    inverted endpoint ``lo > hi`` propagates ``(nan, nan)`` regardless of
    argument order; finite or infinite valid intervals widen to
    ``(min(lo), max(hi))``.
    """
    if first is None:
        return second
    if second is None:
        return first
    if (
        _interval_has_nan(first)
        or _interval_has_nan(second)
        or first[0] > first[1]
        or second[0] > second[1]
    ):
        return (math.nan, math.nan)
    return (min(first[0], second[0]), max(first[1], second[1]))


def interval_neg(iv: tuple[float, float] | None) -> tuple[float, float] | None:
    """Negate an interval ``[lo, hi] -> [-hi, -lo]`` (NaN-safe)."""
    if iv is None:
        return None
    if _interval_has_nan(iv) or iv[0] > iv[1]:
        return (math.nan, math.nan)
    return (-iv[1], -iv[0])


def derived_interval(meta: ClassMeta) -> tuple[float, float] | None:
    """Interval of a class: explicit ``interval``, else scalar- or const_bounds-derived."""
    if meta.interval is not None:
        return meta.interval
    if meta.scalar_val is not None:
        val = float(meta.scalar_val)
        if math.isnan(val):
            return (math.nan, math.nan)
        return (val, val)
    if meta.const_bounds is not None:
        max_abs = meta.const_bounds[0]
        if math.isnan(max_abs):
            return (math.nan, math.nan)
        return (-max_abs, max_abs)
    return None


def interval_add(
    first: tuple[float, float],
    second: tuple[float, float],
) -> tuple[float, float]:
    """NaN/Inf-safe interval addition."""
    if _interval_has_nan(first) or _interval_has_nan(second) or first[0] > first[1] or second[0] > second[1]:
        return (math.nan, math.nan)
    lo = first[0] + second[0]
    hi = first[1] + second[1]
    if math.isnan(lo) or math.isnan(hi):
        return (math.nan, math.nan)
    return (lo, hi)


def interval_mul(
    first: tuple[float, float],
    second: tuple[float, float],
) -> tuple[float, float]:
    """NaN/Inf-safe interval multiplication (``0 * inf`` yields ``NaN``)."""
    if _interval_has_nan(first) or _interval_has_nan(second) or first[0] > first[1] or second[0] > second[1]:
        return (math.nan, math.nan)
    products = (
        first[0] * second[0],
        first[0] * second[1],
        first[1] * second[0],
        first[1] * second[1],
    )
    if any(math.isnan(p) for p in products):
        return (math.nan, math.nan)
    return (min(products), max(products))


def interval_matmul(
    first: tuple[float, float],
    second: tuple[float, float],
    contraction_k: int,
) -> tuple[float, float]:
    """Sound interval bound for a matmul with contraction extent ``contraction_k``."""
    if contraction_k <= 0:
        return (0.0, 0.0) if contraction_k == 0 else (math.nan, math.nan)
    prod = interval_mul(first, second)
    if _interval_has_nan(prod):
        return (math.nan, math.nan)
    scale = float(contraction_k)
    lo = scale * prod[0]
    hi = scale * prod[1]
    if math.isnan(lo) or math.isnan(hi):
        return (math.nan, math.nan)
    return (lo, hi)


_FLOAT_EXTREMES: dict[str, tuple[float, float, float]] = {
    "float16": (65504.0, 5.960464477539063e-08, 6.103515625e-05),
    "bfloat16": (3.3895313892515355e38, 9.183549615799121e-41, 1.1754943508222875e-38),
    "float32": (3.4028234663852886e38, 1.401298464324817e-45, 1.1754943508222875e-38),
    "float64": (sys.float_info.max, 5e-324, 2.2250738585072014e-308),
    "float8_e4m3fn": (448.0, 0.001953125, 0.015625),
    "float8_e5m2": (57344.0, 1.52587890625e-05, 6.103515625e-05),
}

_FLOAT_UNIT_ROUNDOFF: dict[str, float] = {
    "float16": 2.0**-11,
    "bfloat16": 2.0**-8,
    "float32": 2.0**-24,
    "float64": 2.0**-53,
    "float8_e4m3fn": 2.0**-4,
    "float8_e5m2": 2.0**-3,
}


def _iv_max_abs(iv: tuple[float, float]) -> float:
    return max(abs(iv[0]), abs(iv[1]))


def _iv_min_nonzero_abs(iv: tuple[float, float]) -> float | None:
    lo, hi = iv
    if lo > 0.0:
        return lo
    if hi < 0.0:
        return -hi
    return None


@dataclass(frozen=True)
class IntervalGuardResult:
    """Outcome of an interval-based FP reassociation safety check (MKT-1504)."""

    safe: bool
    reason: str | None = None


def check_fp_reassoc(
    op: str,
    intervals: Sequence[tuple[float, float] | None],
    dtype: Any = None,
    contraction_k: int = 1,
    contraction_k2: int | None = None,
) -> IntervalGuardResult:
    """Verify overflow and cancellation safety for ``(a op b) op c <-> a op (b op c)``.

    Mirrors ``interval_reassoc_check`` in ``crates/markat-egraph/src/rules.rs``.
    """
    if len(intervals) != 3:
        return IntervalGuardResult(False, f"invalid arity: expected 3 intervals, got {len(intervals)}")
    resolved: list[tuple[float, float]] = []
    for idx, iv in enumerate(intervals):
        if iv is None:
            return IntervalGuardResult(False, f"unbounded: operand {idx} has no measured interval")
        if _interval_has_nan(iv):
            return IntervalGuardResult(False, f"nonfinite: operand {idx} interval contains NaN")
        if not _interval_is_finite_valid(iv):
            return IntervalGuardResult(False, f"unbounded: operand {idx} interval {iv} is infinite or inverted")
        resolved.append(iv)

    ia, ib, ic = resolved
    tag = _dtype_join_key(dtype) if dtype is not None else ""
    extremes = _FLOAT_EXTREMES.get(tag)
    max_finite = extremes[0] if extremes is not None else sys.float_info.max
    min_normal = extremes[2] if extremes is not None else None
    unit_roundoff = _FLOAT_UNIT_ROUNDOFF.get(tag, 2.0**-53)

    for idx, iv in enumerate(resolved):
        if _iv_max_abs(iv) > max_finite:
            return IntervalGuardResult(False, f"overflow: operand {idx} interval exceeds {tag or 'float64'} max")

    if op == "add":
        ab = interval_add(ia, ib)
        bc = interval_add(ib, ic)
        abc_l = interval_add(ab, ic)
        abc_r = interval_add(ia, bc)
        for stage in (ab, bc, abc_l, abc_r):
            if not _interval_is_finite_valid(stage) or _iv_max_abs(stage) > max_finite:
                return IntervalGuardResult(False, "overflow: addition intermediate or result exceeds dtype max")
        all_nonneg = all(iv[0] >= 0.0 for iv in resolved)
        all_nonpos = all(iv[1] <= 0.0 for iv in resolved)
        if not (all_nonneg or all_nonpos):
            sum_mag = _iv_max_abs(ia) + _iv_max_abs(ib) + _iv_max_abs(ic)
            err_bound = 2.0 * unit_roundoff * sum_mag
            res_mag = max(_iv_max_abs(abc_l), _iv_max_abs(abc_r))
            if (res_mag > 0.0 and err_bound / res_mag > 0.05) or (res_mag == 0.0 and err_bound > 0.05):
                return IntervalGuardResult(False, "cancellation: opposing-sign addition exceeds precision margin")
        return IntervalGuardResult(True, None)

    if op == "mul":
        ab = interval_mul(ia, ib)
        bc = interval_mul(ib, ic)
        abc_l = interval_mul(ab, ic)
        abc_r = interval_mul(ia, bc)
        for stage in (ab, bc, abc_l, abc_r):
            if not _interval_is_finite_valid(stage) or _iv_max_abs(stage) > max_finite:
                return IntervalGuardResult(False, "overflow: multiplication intermediate or result exceeds dtype max")
            if min_normal is not None:
                min_nz = _iv_min_nonzero_abs(stage)
                if min_nz is not None and min_nz < min_normal:
                    return IntervalGuardResult(
                        False, "underflow: multiplication intermediate or result enters subnormal range"
                    )
        return IntervalGuardResult(True, None)

    if op == "matmul":
        k1 = contraction_k
        k2 = contraction_k if contraction_k2 is None else contraction_k2
        ab = interval_matmul(ia, ib, k1)
        bc = interval_matmul(ib, ic, k2)
        abc_l = interval_matmul(ab, ic, k2)
        abc_r = interval_matmul(ia, bc, k1)
        for stage in (ab, bc, abc_l, abc_r):
            if not _interval_is_finite_valid(stage) or _iv_max_abs(stage) > max_finite:
                return IntervalGuardResult(False, "overflow: matmul intermediate or result exceeds dtype max")
        all_nonneg = all(iv[0] >= 0.0 for iv in resolved)
        all_nonpos = all(iv[1] <= 0.0 for iv in resolved)
        if not (all_nonneg or all_nonpos):
            sum_mag = float(max(k1, 1) * max(k2, 1)) * _iv_max_abs(ia) * _iv_max_abs(ib) * _iv_max_abs(ic)
            err_bound = float(max(k1, 1) + max(k2, 1)) * unit_roundoff * sum_mag
            res_mag = max(_iv_max_abs(abc_l), _iv_max_abs(abc_r))
            if (res_mag > 0.0 and err_bound / res_mag > 0.05) or (res_mag == 0.0 and err_bound > 0.05):
                return IntervalGuardResult(False, "cancellation: opposing-sign matmul exceeds precision margin")
        return IntervalGuardResult(True, None)

    return IntervalGuardResult(False, f"unsupported op for FP reassociation guard: {op!r}")


def fp_reassoc_safe(
    op: str,
    intervals: Sequence[tuple[float, float] | None],
    dtype: Any = None,
    contraction_k: int = 1,
    contraction_k2: int | None = None,
) -> bool:
    """Boolean convenience wrapper around :func:`check_fp_reassoc`."""
    return check_fp_reassoc(
        op, intervals, dtype=dtype, contraction_k=contraction_k, contraction_k2=contraction_k2
    ).safe

