# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""The Rust-backed e-graph engine and its Python adapter.

:func:`make_egraph` always returns the Rust-backed adapter; there is no
environment-based engine selection any more. ``MARKAT_EGRAPH=python`` is
deprecated: it warns once per process and is ignored (the Rust engine runs).
A value other than ``""``/``"python"``/``"rust"`` is a ``ValueError``.
``MARKAT_REQUIRE_RS`` no longer selects an engine either; the
:func:`require_rust_extension` predicate remains only so the test/CI harness
can fail loudly when the extension is missing under its gate.

When ``markat._egraph_rs`` is not installed, constructing the adapter
(:func:`make_egraph` / :class:`EGraphEngine`) raises ``RuntimeError``; the
pass runner converts that at its boundary into a decline diagnostic (the
graph is left unchanged) instead of letting it bubble out of ``simplify()``.

The extension is optional at install time: a source install of ``markat`` never
imports it eagerly through the package ``__init__``, so a missing extension can
never break ``import markat``.

The adapter below is defined unconditionally so the coverage job — which does
not install the compiled extension — measures it anyway:
``tests/test_egraph_rs_bridge.py`` injects a structural stand-in for the native
module and exercises every adapter path against it, while the wheels CI job runs
the same adapter against the real ``markat._egraph_rs``.
"""

from __future__ import annotations

import copy
import math
import os
from typing import Any

from markat.egraph.core import (
    ELEMENT_PRESERVING_OPS,
    ClassMeta,
    ENode,
    derived_const_bounds,
    interval_neg,
)
from markat.egraph.lazy_weights import is_symbolic_weight_op, propagate_weight_meta
from markat.egraph.slots import Layout, SymDim, canonical_dim, slot_algebra_enabled

try:  # optional compiled acceleration
    from markat import _egraph_rs as _rs
except ImportError:
    _rs = None

_TRUTHY = {"1", "true", "yes", "on"}


def rust_extension_available() -> bool:
    """Return whether the compiled Rust extension was imported."""
    return _rs is not None


def default_egraph_threads(backend: Any = None) -> int:
    """Return the default worker thread count reported by the Rust extension."""
    module = _require_rs_module(backend)
    fn = getattr(module, "default_num_threads", None)
    if not callable(fn):
        raise RuntimeError(
            "markat._egraph_rs is missing required 'default_num_threads' entry point; "
            "rebuild it with `maturin develop --release`"
        )
    return max(1, int(fn()))


# Name prefixes of the slot-algebra rule families (section 10 of the standard
# rule set: seven ``layout_canonical_*`` rules and eighteen
# ``layout_pushdown_*`` rules). ``MARKAT_SLOT_ALGEBRA=0`` excludes exactly
# these 25 names from :func:`standard_rule_names`.
_SLOT_ALGEBRA_RULE_PREFIXES = ("layout_canonical_", "layout_pushdown_")


def standard_rule_names(backend: Any = None) -> list[str]:
    """Names of the native standard rules, filtered by ``MARKAT_SLOT_ALGEBRA``.

    The names come from ``RustEGraph.standard_rule_names``; when the slot
    algebra is disabled the 25 layout canonicalisation/pushdown names are
    excluded.
    """
    module = _rs if backend is None else backend
    if module is None:
        raise RuntimeError(
            "markat._egraph_rs is not installed; build it with "
            "`maturin develop --release` to use the e-graph engine"
        )
    names = list(module.RustEGraph.standard_rule_names())
    if slot_algebra_enabled():
        return names
    return [name for name in names if not name.startswith(_SLOT_ALGEBRA_RULE_PREFIXES)]


def _require_rs_module(backend: Any) -> Any:
    module = _rs if backend is None else backend
    if module is None:
        raise RuntimeError(
            "markat._egraph_rs is not installed; build it with "
            "`maturin develop --release` to use the e-graph engine"
        )
    return module


def sdpa_head_rule_names(backend: Any = None) -> list[str]:
    """Names of the head-split/merge-aware SDPA restructuring rules (MKT-1405)."""
    return list(_require_rs_module(backend).RustEGraph.sdpa_head_rule_names())


def horizontal_fusion_rule_names(backend: Any = None) -> list[str]:
    """Names of the Tier-2 horizontal sibling fusion rules (MKT-1803)."""
    return list(_require_rs_module(backend).RustEGraph.horizontal_fusion_rule_names())


def affine_fold_rule_names(backend: Any = None) -> list[str]:
    """Names of the opt-in Tier-2 affine/FiLM/trailing-scale folding rules (MKT-1804)."""
    return list(_require_rs_module(backend).RustEGraph.affine_fold_rule_names())


def idiom_structured_rule_names(backend: Any = None) -> list[str]:
    """Names of the opt-in Tier-2 idiom, attention specialization, and structured weight rules (MKT-1805)."""
    return list(_require_rs_module(backend).RustEGraph.idiom_structured_rule_names())


def multistream_zipper_rule_names(backend: Any = None) -> list[str]:
    """Names of the opt-in Tier-2 multi-stream zipper batching rules (MKT-1806)."""
    return list(_require_rs_module(backend).RustEGraph.multistream_zipper_rule_names())


def unified_ported_rule_names(backend: Any = None) -> list[str]:
    """Names of the ported external pass rules for unified e-graph mode (MKT-1826)."""
    return list(_require_rs_module(backend).RustEGraph.unified_ported_rule_names())


def trt_structural_rule_names(backend: Any = None) -> list[str]:
    """Names of the TensorRT 10 profiler-guided structural e-graph rules (EPIC 21)."""
    return list(_require_rs_module(backend).RustEGraph.trt_structural_rule_names())


def classify_rule_tier(name: str, backend: Any = None) -> str:
    """Return ``'tier1'`` or ``'tier2'`` for a rule name via Rust (MKT-1802)."""
    if not isinstance(name, str):
        raise TypeError(f"rule name must be a string, got {type(name).__name__}")
    tier = str(_require_rs_module(backend).RustEGraph.classify_rule_tier(name))
    if tier not in ("tier1", "tier2"):
        raise ValueError(
            f"invalid rule tier {tier!r} returned for rule {name!r}; expected 'tier1' or 'tier2'"
        )
    return tier


def partition_rules_by_tier(
    rules: Any, backend: Any = None
) -> tuple[list[str], list[str]]:
    """Split rule names into ``(tier1, tier2)`` using Rust as single source of truth."""
    tier1: list[str] = []
    tier2: list[str] = []
    for name in rules:
        if classify_rule_tier(name, backend=backend) == "tier1":
            tier1.append(name)
        else:
            tier2.append(name)
    return tier1, tier2


def _filtered_tier_names(raw_names: Any) -> list[str]:
    names = list(raw_names)
    if slot_algebra_enabled():
        return names
    return [name for name in names if not name.startswith(_SLOT_ALGEBRA_RULE_PREFIXES)]


def tier1_rule_names(backend: Any = None) -> list[str]:
    """Tier-1 standard rule names, filtered by ``MARKAT_SLOT_ALGEBRA`` (MKT-1802)."""
    return _filtered_tier_names(_require_rs_module(backend).RustEGraph.tier1_rule_names())


def tier2_rule_names(backend: Any = None) -> list[str]:
    """Tier-2 standard rule names, filtered by ``MARKAT_SLOT_ALGEBRA`` (MKT-1802)."""
    return _filtered_tier_names(_require_rs_module(backend).RustEGraph.tier2_rule_names())


def require_rust_extension() -> bool:
    """Return whether the test/CI harness requires the extension.

    Harness predicate only (``MARKAT_REQUIRE_RS=1`` in the CI rust gate and
    the wheels job): engine selection no longer consults it. Test guards
    combine it with :func:`rust_extension_available` to fail loudly instead
    of silently measuring nothing when the extension is missing.
    """
    return os.environ.get("MARKAT_REQUIRE_RS", "").strip().lower() in _TRUTHY


def _rule_names(rules: list[Any]) -> list[str]:
    """Rule-name strings for the native saturation loop.

    Saturation is name-driven only: the Rust loop is the sole rule
    registry, so a list of rule objects (the deleted custom-rule API) is
    rejected rather than silently dropped or driven through Python.
    """
    if all(isinstance(rule, str) for rule in rules):
        return list(rules)
    raise TypeError("rules must be rule-name strings")


class _NativePricingFallback(Exception):
    """Signal that native standard pricing declines this batch.

    Raised by the descriptor encoders below for inputs whose Python cost
    the Rust twin does not reproduce exactly (see ``cost.rs``); the bridge
    catches it and prices the island with the Python cost function. It
    never escapes :meth:`EGraphEngine._price_standard_batch`.
    """


_I64_MIN = -(2**63)
_I64_MAX = 2**63 - 1

#: Lazily imported sympy module (the bridge otherwise stays sympy-free):
#: the dimension encoder mirrors ``cost_model._resolve_dim_value``'s
#: sympy dispatch, which needs the real classes for ``isinstance`` checks.
_sympy_module: Any = None


def _sympy() -> Any:
    global _sympy_module
    if _sympy_module is None:
        import sympy

        _sympy_module = sympy
    return _sympy_module


def _encode_cost_dim(dim: Any, bindings: dict[str, int]) -> tuple:
    """Encode one mirror shape dimension for the native pricer.

    Tags: ``(0, value)`` concrete int, ``(1, name)`` symbol, ``(2, coeff,
    factors)`` monomial, ``(3,)`` the oracle's 64 default. The dispatch
    mirrors ``_resolve_dim_value`` branch for branch; inputs it cannot
    encode exactly (bound non-monomial sympy expressions, bool extents,
    out-of-i64 integers) raise :class:`_NativePricingFallback`.
    """
    if isinstance(dim, bool):
        # The oracle returns the bool itself from its int branch, which
        # leaks into its sdpa int-check; no i64 encoding reproduces both
        # effects, so bool extents decline the batch (malformed input).
        raise _NativePricingFallback("bool shape extent")
    if isinstance(dim, int):
        if not _I64_MIN <= dim <= _I64_MAX:
            raise _NativePricingFallback("shape extent outside i64")
        return (0, int(dim))
    if isinstance(dim, SymDim):
        # _resolve_dim_value declines SymDim objects to the 64 default.
        return (3,)
    sympy = _sympy()
    if isinstance(dim, sympy.Symbol):
        return (1, dim.name)
    if isinstance(dim, sympy.Expr):
        free_names = {symbol.name for symbol in dim.free_symbols}
        if not free_names:
            try:
                value = int(dim)
            except (TypeError, ValueError):
                return (3,)
            if not _I64_MIN <= value <= _I64_MAX:
                raise _NativePricingFallback("shape extent outside i64")
            return (0, value)
        canonical = canonical_dim(str(dim))
        if isinstance(canonical, SymDim):
            if not _I64_MIN <= canonical.coeff <= _I64_MAX:
                raise _NativePricingFallback("monomial coefficient outside i64")
            return (2, canonical.coeff, canonical.factors)
        # Non-monomial text (a factor-free canonical form cannot occur
        # here: a constant str carries no free symbols and took the
        # int path above): unbound symbols price at the oracle's 64
        # default; fully bound ones need sympy evaluation the native
        # twin does not reproduce, so the batch declines to Python.
        if free_names <= bindings.keys():
            raise _NativePricingFallback("bound non-monomial symbolic extent")
        return (3,)
    try:
        value = int(dim)
    except (TypeError, ValueError):
        return (3,)
    if not _I64_MIN <= value <= _I64_MAX:
        raise _NativePricingFallback("shape extent outside i64")
    return (0, value)


def _encode_cost_attr(value: Any) -> tuple:
    """Encode one e-node attribute for the native pricer.

    Tags: ``(0, int)``, ``(1, str)``, ``(2, float)``, ``(3, [attrs])`` for
    nested tuples/lists, ``(4, str)`` for opaque values (bools included:
    their Python-int and bool-exclusion semantics differ per branch, so
    the native int decoding declines them to the Python fallback).
    """
    if isinstance(value, bool):
        return (4, str(value))
    if isinstance(value, int):
        if not _I64_MIN <= value <= _I64_MAX:
            raise _NativePricingFallback("attribute outside i64")
        return (0, int(value))
    if isinstance(value, float):
        return (2, float(value))
    if isinstance(value, str):
        return (1, value)
    if isinstance(value, SymDim):
        return (1, str(value))
    if isinstance(value, (tuple, list)):
        return (3, [_encode_cost_attr(item) for item in value])
    return (4, str(value))


def _encode_cost_shape(
    shape: tuple[Any, ...], bindings: dict[str, int], cache: dict[tuple, tuple]
) -> tuple:
    """Encode a class shape, caching all-concrete-int shapes per batch.

    The cache is keyed on the shape tuple and populated only after every
    extent is verified ``type(dim) is int`` (bools excluded), so a bool
    extent can never alias an int shape's cached encoding.
    """
    if all(type(dim) is int for dim in shape):
        cached = cache.get(shape)
        if cached is not None:
            return cached
        encoded_list: list[tuple] = []
        for dim in shape:
            if not _I64_MIN <= dim <= _I64_MAX:
                raise _NativePricingFallback("shape extent outside i64")
            encoded_list.append((0, int(dim)))
        encoded = tuple(encoded_list)
        cache[shape] = encoded
        return encoded
    return tuple(_encode_cost_dim(dim, bindings) for dim in shape)


def _encode_cost_class(
    meta: ClassMeta, bindings: dict[str, int], shape_cache: dict[tuple, tuple]
) -> tuple:
    """Encode one class meta as ``(shape, dtype_tag, dtype_known, is_const)``.

    ``dtype_known`` records whether the mirror held a real ``torch.dtype``
    (the only values ``_dtype_bytes``'s table matches); it is recognised
    structurally so the bridge does not need to import torch.
    """
    shape = (
        None
        if meta.shape is None
        else _encode_cost_shape(tuple(meta.shape), bindings, shape_cache)
    )
    dtype = meta.dtype
    dtype_type = type(dtype) if dtype is not None else None
    known = (
        dtype_type is not None
        and dtype_type.__module__ == "torch"
        and dtype_type.__name__ == "dtype"
    )
    return (shape, None if dtype is None else str(dtype), known, bool(meta.is_const))


class _ClassView:
    """Python mirror of one Rust e-class."""

    __slots__ = ("meta", "nodes")

    def __init__(self, meta: ClassMeta, nodes: dict[ENode, None]) -> None:
        self.meta = meta
        self.nodes = nodes


class EGraphEngine:
    """Adapter exposing the reference ``EGraph`` surface over ``RustEGraph``.

    The adapter keeps a Python mirror of class metadata, class membership, and
    dtypes so that the pass runner's metadata reads and the extraction cost
    function stay in Python objects without a round-trip per access. Union-find
    queries, hashconsing, congruence rebuilding, matching, and saturation all
    execute in Rust.
    """

    def __init__(self, module: Any = None) -> None:
        backend = _rs if module is None else module
        if backend is None:
            raise RuntimeError(
                "markat._egraph_rs is not installed; build it with "
                "`maturin develop --release` to use the e-graph engine"
            )
        self._rs = backend
        self._graph = backend.RustEGraph()
        self._classes: dict[int, _ClassView] = {}
        self._identity = True
        self._stale = False
        #: Saturation passes performed by :meth:`saturate` (MKT-1341), counted
        #: per step pass entered after the node-limit check.
        self.saturation_iterations: int = 0
        self._dtypes: dict[str, Any] = {}
        self._dims: dict[str, Any] = {}

    # -- metadata translation -------------------------------------------------

    def _dtype_tag(self, dtype: Any) -> str:
        tag = str(dtype)
        self._dtypes[tag] = dtype
        return tag

    def _dim_tag(self, dim: Any) -> Any:
        if isinstance(dim, int) and not isinstance(dim, bool):
            return int(dim)
        tag = str(dim)
        self._dims[tag] = dim
        return tag

    def _shape_tags(self, shape: tuple[Any, ...] | None) -> list[Any] | None:
        if shape is None:
            return None
        return [self._dim_tag(dim) for dim in shape]

    def _shape_from_tags(self, shape: list[Any] | None) -> tuple[Any, ...] | None:
        if shape is None:
            return None
        return tuple(
            dim if isinstance(dim, int) else self._dims.get(str(dim), dim)
            for dim in shape
        )

    def _sync_from_rust(self) -> None:
        """Rebuild the complete Python mirror from the Rust graph."""
        classes: dict[int, _ClassView] = {}
        for entry in self._graph.snapshot():
            cid, shape, dtype_tag, is_const, scalar_val = entry[:5]
            bounds_max, bounds_min_nonzero, bounds_has_zero, conflict = entry[5:9]
            if len(entry) >= 12 and isinstance(entry[9], tuple):
                (interval_lo, interval_hi), raw_nodes, (contiguity, fanout) = entry[9:12]
            else:
                interval_lo, interval_hi = (None, None)
                raw_nodes = entry[-1]
                contiguity, fanout = (None, 0)
            meta = ClassMeta(
                shape=self._shape_from_tags(shape),
                dtype=None if dtype_tag is None else self._dtypes.get(dtype_tag, dtype_tag),
                is_const=is_const,
                scalar_val=scalar_val,
                const_bounds=None
                if bounds_max is None
                else (bounds_max, bounds_min_nonzero, bounds_has_zero),
                interval=None
                if interval_lo is None or interval_hi is None
                else (interval_lo, interval_hi),
                conflict=conflict,
                contiguity=contiguity,
                fanout=fanout,
            )
            nodes: dict[ENode, None] = {}
            for op, args, attrs in raw_nodes:
                nodes[ENode(op, tuple(args), tuple(attrs))] = None
            classes[cid] = _ClassView(meta, nodes)
        self._classes = classes
        self._identity = False
        self._stale = False

    def _ensure_synced(self) -> None:
        if self._stale:
            self._sync_from_rust()

    # -- reference-EGraph surface --------------------------------------------

    @property
    def classes(self) -> dict[int, _ClassView]:
        self._ensure_synced()
        return self._classes

    @property
    def num_nodes(self) -> int:
        return self._graph.num_nodes

    def find(self, eclass_id: int) -> int:
        if self._identity:
            return eclass_id
        return self._graph.find(eclass_id)

    def slot_map(self, cid: int) -> tuple[int, Layout] | None:
        """Canonical ``(root class, slot layout)`` of ``cid`` (see MKT-202)."""
        self._ensure_synced()
        result = self._graph.slot_map(cid)
        if result is None:
            return None
        base, attrs = result
        layout = Layout.from_attrs(tuple(attrs))
        if layout is None:  # pragma: no cover - native nodes are always decodable
            return None
        return base, layout

    def add(self, node: ENode, meta: ClassMeta | None = None) -> int:
        self._ensure_synced()
        if self._identity:
            canonical_args = node.args
        else:
            canonical_args = tuple(self._graph.find(arg) for arg in node.args)
        shape = self._shape_tags(meta.shape) if meta is not None else None
        dtype = (
            self._dtype_tag(meta.dtype)
            if meta is not None and meta.dtype is not None
            else None
        )
        bounds = meta.const_bounds if meta is not None else None
        interval = meta.interval if meta is not None else None
        if (
            meta is not None
            and node.op in ELEMENT_PRESERVING_OPS
            and len(node.args) == 1
        ):
            # Mirror the Rust engine's `add` (MKT-1331, MKT-1504): an
            # element-preserving op inherits its operand's magnitude bounds
            # and value interval (negated for `neg`).
            child = self._classes.get(self.find(node.args[0]))
            if child is not None:
                if bounds is None:
                    bounds = derived_const_bounds(child.meta)
                if interval is None and child.meta.interval is not None:
                    interval = (
                        interval_neg(child.meta.interval)
                        if node.op == "neg"
                        else child.meta.interval
                    )
        extra = (
            (meta.contiguity, int(meta.fanout), meta.error_bound)
            if meta is not None
            and (
                meta.contiguity is not None
                or meta.fanout != 0
                or meta.error_bound is not None
            )
            else ()
        )
        cid = self._graph.add(
            node.op,
            list(node.args),
            node.attrs,
            shape,
            dtype,
            bool(meta.is_const) if meta is not None else False,
            meta.scalar_val if meta is not None else None,
            bounds[0] if bounds is not None else None,
            bounds[1] if bounds is not None else None,
            bounds[2] if bounds is not None else None,
            meta.conflict if meta is not None else None,
            interval[0] if interval is not None else None,
            interval[1] if interval is not None else None,
            *extra,
        )
        canonical = ENode(node.op, canonical_args, node.attrs)
        local_meta = meta
        if is_symbolic_weight_op(canonical.op):
            child_metas = [
                self._classes[self.find(arg)].meta if self.find(arg) in self._classes else None
                for arg in canonical.args
            ]
            local_meta = propagate_weight_meta(canonical, child_metas, meta)
        existing = self._classes.get(cid)
        if existing is not None:
            if local_meta is not None:
                if (bounds is not None and local_meta.const_bounds is None) or (
                    interval is not None and local_meta.interval is None
                ):
                    merged = copy.copy(local_meta)
                    merged.const_bounds = bounds
                    merged.interval = interval
                    existing.meta.merge_from(merged)
                else:
                    existing.meta.merge_from(local_meta)
            existing.nodes[canonical] = None
            return cid

        class_meta = ClassMeta(
            shape=local_meta.shape if local_meta is not None else None,
            dtype=local_meta.dtype if local_meta is not None else None,
            is_const=local_meta.is_const if local_meta is not None else False,
            scalar_val=local_meta.scalar_val if local_meta is not None else None,
            const_bounds=bounds,
            interval=interval,
            conflict=local_meta.conflict if local_meta is not None else None,
            contiguity=local_meta.contiguity if local_meta is not None else None,
            fanout=int(local_meta.fanout) if local_meta is not None else 0,
            error_bound=local_meta.error_bound if local_meta is not None else None,
        )
        if canonical.args and canonical.op != "var":
            if all(self._classes[self.find(arg)].meta.is_const for arg in canonical.args):
                class_meta.is_const = True
        if class_meta.error_bound is None and canonical.args:
            child_errs = [
                self._classes[self.find(arg)].meta.error_bound
                for arg in canonical.args
                if self.find(arg) in self._classes
                and self._classes[self.find(arg)].meta.error_bound is not None
            ]
            if child_errs:
                if any(math.isnan(e) for e in child_errs if e is not None):
                    class_meta.error_bound = float("nan")
                else:
                    class_meta.error_bound = max(e for e in child_errs if e is not None)
        self._classes[cid] = _ClassView(class_meta, {canonical: None})
        return cid

    def merge(self, id1: int, id2: int) -> int:
        self._ensure_synced()
        root1 = self.find(id1)
        root2 = self.find(id2)
        if root1 == root2:
            return root1
        survivor = self._graph.merge(id1, id2)
        self._identity = False
        removed = root2 if survivor == root1 else root1
        # Invariant: the mirror holds exactly the live roots, so both the
        # removed class and the survivor's view are present.
        merged = self._classes.pop(removed)
        survivor_view = self._classes[survivor]
        for node in merged.nodes:
            survivor_view.nodes[node] = None
        survivor_view.meta.merge_from(merged.meta)
        return survivor

    def class_error_bound(self, cid: int) -> float | None:
        """Return the approximation error bound for e-class ``cid``."""
        fn = getattr(self._graph, "class_error_bound", None)
        if not callable(fn):
            raise RuntimeError(
                "markat._egraph_rs.RustEGraph is missing required 'class_error_bound' method; "
                "rebuild it with `maturin develop --release`"
            )
        return fn(cid)

    def set_protected_patterns(self, patterns: Any) -> None:
        """Configure precision-lock protection patterns (MKT-230, MKT-1803)."""
        pattern_list = list(patterns)
        if not all(isinstance(pat, str) for pat in pattern_list):
            raise TypeError("protected patterns must be strings")
        self._graph.set_protected_patterns(pattern_list)

    def rebuild(self) -> None:
        self._graph.rebuild()
        self._sync_from_rust()

    def saturate(
        self,
        rules: list[Any],
        max_iterations: int = 16,
        node_limit: int = 25_000,
        *,
        num_threads: int | None = None,
    ) -> list[str]:
        names = _rule_names(rules)
        # Drive saturation one native step at a time so the iteration
        # count is exact. ``saturate_step`` is the Rust ``saturate``
        # loop body verbatim (see ``crates/markat-egraph/src/
        # saturation.rs``): same node-limit stop, same pending-merge
        # collection, same merge/rebuild, so stepping to exhaustion
        # yields the identical triggered-rule order the one-shot call
        # returned, while counting each entered pass.
        triggered: list[str] = []
        for _ in range(max_iterations):
            if self.num_nodes >= node_limit:
                break
            self.saturation_iterations += 1
            step_rules = (
                self._graph.saturate_step(names, node_limit)
                if num_threads is None
                else self._graph.saturate_step(names, node_limit, max(1, int(num_threads)))
            )
            if step_rules is None:
                break
            for rule_name in step_rules:
                if rule_name not in triggered:
                    triggered.append(rule_name)
        self._identity = False
        self._stale = True
        return triggered

    def saturate_step(
        self,
        rules: list[Any],
        node_limit: int = 25_000,
        *,
        num_threads: int | None = None,
    ) -> list[str] | None:
        names = _rule_names(rules)
        triggered = (
            self._graph.saturate_step(names, node_limit)
            if num_threads is None
            else self._graph.saturate_step(names, node_limit, max(1, int(num_threads)))
        )
        self._identity = False
        self._stale = True
        return triggered

    def saturate_stratified(
        self,
        rules: list[Any],
        tier1_max_iterations: int = 16,
        tier1_node_limit: int = 25_000,
        tier2_max_iterations: int = 16,
        tier2_node_limit: int = 25_000,
        *,
        num_threads: int | None = None,
    ) -> list[str]:
        """Run two-phase stratified saturation with isolated tier budgets (MKT-1802)."""
        names = _rule_names(rules)
        tier1_names, tier2_names = partition_rules_by_tier(names)
        triggered: list[str] = []

        def _run_phase(phase_names: list[str], max_iters: int, limit: int) -> bool:
            if not phase_names:
                return False
            phase_triggered = False
            for _ in range(max_iters):
                if self.num_nodes >= limit:
                    break
                self.saturation_iterations += 1
                step_rules = (
                    self._graph.saturate_step(phase_names, limit)
                    if num_threads is None
                    else self._graph.saturate_step(phase_names, limit, max(1, int(num_threads)))
                )
                if step_rules is None:
                    break
                phase_triggered = True
                for rule_name in step_rules:
                    if rule_name not in triggered:
                        triggered.append(rule_name)
            return phase_triggered

        _run_phase(tier1_names, tier1_max_iterations, tier1_node_limit)
        if _run_phase(tier2_names, tier2_max_iterations, tier2_node_limit) and tier1_names:
            _run_phase(tier1_names, tier1_max_iterations, tier1_node_limit)
        self._identity = False
        self._stale = True
        return triggered

    def _standard_cost_descriptors(
        self, enodes: list[ENode], bindings: dict[str, int]
    ) -> tuple[list[tuple], list[tuple]]:
        """Encode ``enodes`` and their argument classes for ``price_enodes``.

        Class descriptors are built once per referenced argument class (in
        first-reference order); node descriptors reference them by index.
        Raises :class:`_NativePricingFallback` for unencodable inputs.
        """
        self._ensure_synced()
        class_index: dict[int, int] = {}
        classes: list[tuple] = []
        shape_cache: dict[tuple, tuple] = {}
        mirror = self._classes
        find = self.find
        # MKT-1382 class summaries for the native epilogue terms: candidate
        # ops per class and distinct consumer owner classes per class,
        # computed in one pass over the mirror -- the same summaries the
        # Python cost function derives from ``eg.classes`` so both pricing
        # paths agree edge for edge.
        cand_ops: dict[int, set[str]] = {}
        consumer_owners: dict[int, set[int]] = {}
        for owner_id, view in mirror.items():
            ops = cand_ops.setdefault(owner_id, set())
            for node in view.nodes:
                ops.add(node.op)
                for arg in node.args:
                    try:
                        root = find(arg)
                    except Exception:  # corrupt mirror entry: skip edge
                        continue
                    consumer_owners.setdefault(root, set()).add(owner_id)
        nodes: list[tuple] = []
        for enode in enodes:
            args: list[int] = []
            for arg in enode.args:
                # Island e-nodes already carry canonical (root) argument
                # ids, and the mirror holds exactly the live roots, so a
                # mirror hit needs no FFI find round-trip; anything else
                # resolves through the graph union-find.
                root = arg if arg in mirror else find(arg)
                position = class_index.get(root)
                if position is None:
                    position = len(classes)
                    class_index[root] = position
                    classes.append(
                        (
                            *_encode_cost_class(
                                mirror[root].meta, bindings, shape_cache
                            ),
                            tuple(sorted(cand_ops.get(root, ()))),
                            len(consumer_owners.get(root, ())),
                        )
                    )
                args.append(position)
            nodes.append(
                (
                    enode.op,
                    args,
                    [_encode_cost_attr(attr) for attr in enode.attrs],
                )
            )
        return classes, nodes

    def _price_standard_batch(
        self, enodes: list[ENode], params: dict[str, Any]
    ) -> list[float] | None:
        """Price ``enodes`` with the native standard cost model, or decline.

        ``params`` is the ``_markat_cost_params`` marker the standard
        ``_make_enode_cost_fn`` closure carries. Returns ``None`` — the
        caller's signal to price in Python — when the backend has no
        ``price_enodes`` entry point (older extension or a test stand-in),
        when a binding falls outside i64, when the descriptors decline, or
        when the native pricer declines the batch. Any other backend error
        propagates: it is a programming error, not a pricing decline.
        """
        backend = getattr(self._rs, "price_enodes", None)
        if backend is None:
            return None
        bindings: dict[str, int] = params["bindings"]
        if any(not _I64_MIN <= value <= _I64_MAX for value in bindings.values()):
            return None
        try:
            classes, nodes = self._standard_cost_descriptors(enodes, bindings)
        except _NativePricingFallback:
            return None
        fusion = params.get("fusion")
        try:
            if fusion:
                # MKT-1382: epilogue/reformat declarations ride the batch.
                # An older extension (or stand-in) without the extended
                # signature declines to Python pricing via the TypeError
                # path below -- correct selections, just slower.
                priced = backend(
                    classes,
                    nodes,
                    list(bindings.items()),
                    params["work_scale"],
                    params["op_tiebreak"],
                    params["const_op_cost"],
                    fusion["epilogue_producers"],
                    fusion["epilogue_consumers"],
                    fusion["epilogue_rebate_copies"],
                    fusion["reformat_producers"],
                    fusion["reformat_consumers"],
                    fusion["reformat_edge_copies"],
                )
            else:
                priced = backend(
                    classes,
                    nodes,
                    list(bindings.items()),
                    params["work_scale"],
                    params["op_tiebreak"],
                    params["const_op_cost"],
                )
        except TypeError:
            if fusion:
                return None
            raise
        except ValueError as exc:
            if str(exc).startswith("native pricing fallback:"):
                return None
            raise
        return [float(cost) for cost in priced]

    def extract_best(
        self,
        node_cost_fn: Any,
        roots: Any = None,
        max_expansions: int | None = None,
        *,
        max_peak_memory_bytes: float | None = None,
        class_bytes: Any = None,
        bindings: Any = None,
    ) -> dict[int, tuple[float, ENode]]:
        """Extract the minimum-cost acyclic DAG (MKT-203)."""
        selection, _solution = self.extract_best_with_stats(
            node_cost_fn,
            roots,
            max_expansions=max_expansions,
            max_peak_memory_bytes=max_peak_memory_bytes,
            class_bytes=class_bytes,
            bindings=bindings,
        )
        return selection

    def extract_best_with_stats(
        self,
        node_cost_fn: Any,
        roots: Any = None,
        max_expansions: int | None = None,
        *,
        max_peak_memory_bytes: float | None = None,
        class_bytes: Any = None,
        bindings: Any = None,
    ) -> tuple[dict[int, tuple[float, ENode]], Any]:
        """Extract the minimum-cost acyclic DAG and return solver provenance (MKT-203)."""
        from markat.egraph.extract import (
            MAX_EXACT_EXPANSIONS,
            MAX_EXACT_NODES,
            Solution,
            class_activation_bytes,
            extract_best_with_stats,
        )

        params = getattr(node_cost_fn, "_markat_cost_params", None)
        if (
            params is not None
            and max_peak_memory_bytes is None
            and class_bytes is None
            and hasattr(self._graph, "extract_best_native")
        ):
            bindings_map: dict[str, int] = params["bindings"]
            if all(_I64_MIN <= value <= _I64_MAX for value in bindings_map.values()):
                fusion = params.get("fusion") or {}
                known_dtypes = [
                    tag
                    for tag, dtype_obj in self._dtypes.items()
                    if not isinstance(dtype_obj, str)
                ]
                native_out = self._graph.extract_best_native(
                    None if roots is None else list(roots),
                    list(bindings_map.items()),
                    params["work_scale"],
                    params["op_tiebreak"],
                    params["const_op_cost"],
                    known_dtypes,
                    fusion.get("epilogue_producers"),
                    fusion.get("epilogue_consumers"),
                    fusion.get("epilogue_rebate_copies"),
                    fusion.get("reformat_producers"),
                    fusion.get("reformat_consumers"),
                    fusion.get("reformat_edge_copies"),
                    MAX_EXACT_NODES,
                    MAX_EXACT_EXPANSIONS if max_expansions is None else max_expansions,
                )
                if native_out is not None:
                    native_result, mode, exact, total, bound, greedy_total, expansions = native_out
                    selection = {
                        cid: (float(cost), ENode(op, tuple(args), tuple(attrs)))
                        for cid, cost, op, args, attrs in native_result
                    }
                    solution = Solution(
                        (),
                        mode,
                        bool(exact),
                        float(total),
                        float(bound),
                        float(greedy_total),
                        int(expansions),
                    )
                    return selection, solution

        self._ensure_synced()

        def solver(island: Any, max_exact_nodes: int, expansions_cap: int) -> Solution:
            if max_peak_memory_bytes is None:
                (
                    selection,
                    mode,
                    exact,
                    total,
                    bound,
                    greedy_total,
                    expansions,
                ) = self._rs.extract_dag(
                    island.num_classes,
                    [node.owner for node in island.nodes],
                    [node.cost for node in island.nodes],
                    [list(node.children) for node in island.nodes],
                    [list(node.refs) for node in island.nodes],
                    list(island.roots),
                    max_exact_nodes,
                    expansions_cap,
                )
                return Solution(
                    tuple(selection), mode, bool(exact), total, bound, greedy_total,
                    int(expansions),
                )
            resolved_bytes = (
                list(class_bytes)
                if class_bytes is not None
                else class_activation_bytes(self, island.class_ids, bindings=bindings)
            )
            (
                selection,
                mode,
                exact,
                total,
                bound,
                greedy_total,
                expansions,
                peak_memory_bytes,
                feasible,
            ) = self._rs.extract_dag_bounded(
                island.num_classes,
                [node.owner for node in island.nodes],
                [node.cost for node in island.nodes],
                [list(node.children) for node in island.nodes],
                [list(node.refs) for node in island.nodes],
                list(island.roots),
                max_exact_nodes,
                expansions_cap,
                resolved_bytes,
                float(max_peak_memory_bytes),
            )
            return Solution(
                tuple(selection),
                mode,
                bool(exact),
                total,
                bound,
                greedy_total,
                int(expansions),
                float(peak_memory_bytes),
                bool(feasible),
            )

        params = getattr(node_cost_fn, "_markat_cost_params", None)
        pricing = (
            None
            if params is None
            else lambda enodes: self._price_standard_batch(enodes, params)
        )
        return extract_best_with_stats(
            self,
            node_cost_fn,
            roots,
            solver=solver,
            max_expansions=MAX_EXACT_EXPANSIONS if max_expansions is None else max_expansions,
            pricing=pricing,
        )


def make_egraph() -> EGraphEngine:
    """Return the Rust-backed engine, unconditionally.

    ``MARKAT_EGRAPH=rust`` and an unset variable behave identically; any other
    value raises ``ValueError``. When the extension is not installed this
    raises ``RuntimeError`` from :class:`EGraphEngine` construction.
    """
    requested = os.environ.get("MARKAT_EGRAPH", "").strip().lower()
    if requested not in ("", "rust"):
        raise ValueError(
            f"MARKAT_EGRAPH={requested!r} is not a supported engine; use 'rust'"
        )
    return EGraphEngine(_rs)


__all__ = [
    "EGraphEngine",
    "classify_rule_tier",
    "partition_rules_by_tier",
    "make_egraph",
    "require_rust_extension",
    "rust_extension_available",
    "affine_fold_rule_names",
    "idiom_structured_rule_names",
    "multistream_zipper_rule_names",
    "trt_structural_rule_names",
    "unified_ported_rule_names",
    "sdpa_head_rule_names",
    "standard_rule_names",
    "tier1_rule_names",
    "tier2_rule_names",
]
