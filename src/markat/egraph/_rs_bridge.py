# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Engine selection between the optional Rust extension and the Python reference.

The pure-Python :class:`markat.egraph.core.EGraph` is the reference
implementation and always remains available. When the compiled extension
``markat._egraph_rs`` is installed, :func:`make_egraph` returns the Rust-backed
adapter instead. Setting ``MARKAT_EGRAPH=python`` forces the reference engine and
``MARKAT_EGRAPH=rust`` requires the extension; ``MARKAT_REQUIRE_RS=1`` makes the
extension mandatory without changing which engine is selected when present.
Because requiring the extension and forcing the Python reference contradict
each other, ``MARKAT_REQUIRE_RS=1`` together with ``MARKAT_EGRAPH=python`` is a
selection error rather than a silent downgrade.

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
import os
from typing import Any

from markat.egraph.core import (
    ELEMENT_PRESERVING_OPS,
    ClassMeta,
    EGraph,
    ENode,
    PatOp,
    PatVar,
    Pattern,
    derived_const_bounds,
)
from markat.egraph.rules import build_standard_rules, is_standard_rule_apply_fn
from markat.egraph.slots import Layout, slot_algebra_enabled

try:  # optional compiled acceleration
    from markat import _egraph_rs as _rs
except ImportError:
    _rs = None

# Pattern identities of the reference rule set. A rule is eligible for the
# native loop only when both its name and its left-hand-side pattern match the
# canonical rule; a caller that monkeypatches a rule with the same name but a
# different pattern keeps the generic Python-driven path.
_STANDARD_PATTERNS: dict[str, Pattern] = {
    rule.name: rule.lhs for rule in build_standard_rules()
}

_TRUTHY = {"1", "true", "yes", "on"}


def rust_extension_available() -> bool:
    """Return whether the compiled Rust extension was imported."""
    return _rs is not None


# Name prefixes of the slot-algebra rule families (section 10 of the standard
# rule set: seven ``layout_canonical_*`` rules and eighteen
# ``layout_pushdown_*`` rules). ``MARKAT_SLOT_ALGEBRA=0`` excludes exactly
# these 25 names from :func:`standard_rule_names`.
_SLOT_ALGEBRA_RULE_PREFIXES = ("layout_canonical_", "layout_pushdown_")


def standard_rule_names(backend: Any = None) -> list[str]:
    """Names of the native standard rules, filtered by ``MARKAT_SLOT_ALGEBRA``.

    The names come from ``RustEGraph.standard_rule_names``; when the slot
    algebra is disabled the 25 layout canonicalisation/pushdown names are
    excluded, reproducing exactly the set :func:`build_standard_rules`
    returns under the same environment.
    """
    module = _rs if backend is None else backend
    if module is None:
        raise RuntimeError(
            "markat._egraph_rs is not installed; import markat.egraph.core "
            "for the pure-Python reference engine"
        )
    names = list(module.RustEGraph.standard_rule_names())
    if slot_algebra_enabled():
        return names
    return [name for name in names if not name.startswith(_SLOT_ALGEBRA_RULE_PREFIXES)]


def require_rust_extension() -> bool:
    """Return whether the environment makes the extension mandatory."""
    return os.environ.get("MARKAT_REQUIRE_RS", "").strip().lower() in _TRUTHY


def requested_engine() -> str:
    """Return the engine requested through ``MARKAT_EGRAPH`` (``""`` when unset)."""
    return os.environ.get("MARKAT_EGRAPH", "").strip().lower()


def _miss(requested: str) -> RuntimeError:
    if requested == "rust":
        trigger = "MARKAT_EGRAPH=rust requested the compiled e-graph engine"
        remedy = "unset MARKAT_EGRAPH"
    else:
        trigger = "MARKAT_REQUIRE_RS requires the compiled e-graph engine"
        remedy = "unset MARKAT_REQUIRE_RS"
    return RuntimeError(
        f"{trigger}, but markat._egraph_rs is not installed. Build it with "
        f"`maturin develop --release` or {remedy} to use the Python reference "
        "engine."
    )


def _native_rule_names(rules: list[Any]) -> list[str] | None:
    """Return native rule names when every rule is a canonical standard rule.

    Eligibility requires the canonical name, left-hand-side pattern, and
    ``apply_fn``. Checking only the first two would let a caller replace a
    standard rule's behaviour while keeping its name and pattern, and the
    native loop would silently run the built-in rule instead of the caller's.
    Such a rule stays on the Python-driven loop, where its own ``apply_fn`` is
    executed.
    """
    names: list[str] = []
    for rule in rules:
        expected = _STANDARD_PATTERNS.get(rule.name)
        if (
            expected is None
            or rule.lhs != expected
            or not is_standard_rule_apply_fn(rule.apply_fn)
        ):
            return None
        names.append(rule.name)
    return names


def _rule_names(rules: list[Any]) -> list[str] | None:
    """Native rule names for a rule-object list or a rule-name list.

    A list of strings drives the native loop directly by name. A mixed list
    is rejected rather than silently dropping either kind.
    """
    if all(isinstance(rule, str) for rule in rules):
        return list(rules)
    if any(isinstance(rule, str) for rule in rules):
        raise TypeError("rules must be all rule objects or all rule-name strings")
    return _native_rule_names(rules)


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
                "markat._egraph_rs is not installed; import markat.egraph.core "
                "for the pure-Python reference engine"
            )
        self._rs = backend
        self._graph = backend.RustEGraph()
        self._classes: dict[int, _ClassView] = {}
        self._identity = True
        self._stale = False
        #: Saturation passes performed by :meth:`saturate` (MKT-1341), counted
        #: per step pass entered after the node-limit check -- the same
        #: definition as the reference engine in ``core.py``.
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
            (
                bounds_max,
                bounds_min_nonzero,
                bounds_has_zero,
                conflict,
                raw_nodes,
            ) = entry[5:]
            meta = ClassMeta(
                shape=self._shape_from_tags(shape),
                dtype=None if dtype_tag is None else self._dtypes.get(dtype_tag, dtype_tag),
                is_const=is_const,
                scalar_val=scalar_val,
                const_bounds=None
                if bounds_max is None
                else (bounds_max, bounds_min_nonzero, bounds_has_zero),
                conflict=conflict,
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
        if (
            bounds is None
            and meta is not None
            and node.op in ELEMENT_PRESERVING_OPS
            and len(node.args) == 1
        ):
            # Mirror `EGraph.add` in the reference engine (MKT-1331): an
            # element-preserving op inherits its operand's magnitude bounds.
            child = self._classes.get(self.find(node.args[0]))
            if child is not None:
                bounds = derived_const_bounds(child.meta)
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
        )
        canonical = ENode(node.op, canonical_args, node.attrs)
        existing = self._classes.get(cid)
        if existing is not None:
            if meta is not None:
                if bounds is not None and meta.const_bounds is None:
                    merged = copy.copy(meta)
                    merged.const_bounds = bounds
                    existing.meta.merge_from(merged)
                else:
                    existing.meta.merge_from(meta)
            existing.nodes[canonical] = None
            return cid

        class_meta = ClassMeta(
            shape=meta.shape if meta is not None else None,
            dtype=meta.dtype if meta is not None else None,
            is_const=meta.is_const if meta is not None else False,
            scalar_val=meta.scalar_val if meta is not None else None,
            const_bounds=bounds,
            conflict=meta.conflict if meta is not None else None,
        )
        if canonical.args and canonical.op != "var":
            if all(self._classes[self.find(arg)].meta.is_const for arg in canonical.args):
                class_meta.is_const = True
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

    def rebuild(self) -> None:
        self._graph.rebuild()
        self._sync_from_rust()

    def ematch(self, pat: Pattern) -> list[tuple[int, dict[str, int]]]:
        self._ensure_synced()
        matches: list[tuple[int, dict[str, int]]] = []
        for cid in list(self._classes.keys()):
            root = self.find(cid)
            if root != cid:  # pragma: no cover - the mirror holds only live roots
                continue
            for subst in self._match_pattern_in_class(pat, root, {}):
                matches.append((root, subst))
        return matches

    def _match_pattern_in_class(
        self, pat: Pattern, cid: int, subst: dict[str, int]
    ) -> list[dict[str, int]]:
        cid = self.find(cid)
        if isinstance(pat, PatVar):
            bound = subst.get(pat.name)
            if bound is not None:
                return [subst] if self.find(bound) == cid else []
            new_subst = dict(subst)
            new_subst[pat.name] = cid
            return [new_subst]
        if isinstance(pat, PatOp):
            view = self._classes[cid]
            results: list[dict[str, int]] = []
            for enode in view.nodes:
                if enode.op != pat.op or len(enode.args) != len(pat.args):
                    continue
                partial: list[dict[str, int]] = [subst]
                for child_pat, child_cid in zip(pat.args, enode.args):
                    next_partial: list[dict[str, int]] = []
                    for candidate in partial:
                        next_partial.extend(
                            self._match_pattern_in_class(child_pat, child_cid, candidate)
                        )
                    partial = next_partial
                    if not partial:
                        break
                results.extend(partial)
            return results
        return []

    def saturate(
        self,
        rules: list[Any],
        max_iterations: int = 8,
        node_limit: int = 2500,
    ) -> list[str]:
        names = _rule_names(rules)
        if names is not None:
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
                step_rules = self._graph.saturate_step(names, node_limit)
                if step_rules is None:
                    break
                for rule_name in step_rules:
                    if rule_name not in triggered:
                        triggered.append(rule_name)
            self._identity = False
            self._stale = True
            return triggered
        return self._saturate_generic(rules, max_iterations, node_limit)

    def saturate_step(
        self,
        rules: list[Any],
        node_limit: int = 2500,
    ) -> list[str] | None:
        names = _rule_names(rules)
        if names is not None:
            triggered = self._graph.saturate_step(names, node_limit)
            self._identity = False
            self._stale = True
            return triggered
        pending = self._pending_generic(rules, node_limit)
        if pending is None:
            return None
        any_merged = False
        triggered_generic: list[str] = []
        for class1, class2, rule_name in pending:
            if self.find(class1) != self.find(class2):
                self.merge(class1, class2)
                any_merged = True
                if rule_name not in triggered_generic:
                    triggered_generic.append(rule_name)
        self.rebuild()
        return triggered_generic if any_merged else None

    def _pending_generic(
        self, rules: list[Any], node_limit: int
    ) -> list[tuple[int, int, str]] | None:
        if self.num_nodes >= node_limit:
            return None
        pending: list[tuple[int, int, str]] = []
        for rule in rules:
            for cid, subst in self.ematch(rule.lhs):
                new_cid = rule.apply_fn(self, cid, subst)
                if new_cid is not None and self.find(new_cid) != self.find(cid):
                    pending.append((cid, new_cid, rule.name))
                    if self.num_nodes + len(pending) >= node_limit:
                        break
            if self.num_nodes + len(pending) >= node_limit:
                break
        return pending

    def _saturate_generic(
        self,
        rules: list[Any],
        max_iterations: int,
        node_limit: int,
    ) -> list[str]:
        triggered: list[str] = []
        for _ in range(max_iterations):
            pending = self._pending_generic(rules, node_limit)
            if pending is None:
                break
            self.saturation_iterations += 1
            if not pending:
                break
            any_merged = False
            for class1, class2, rule_name in pending:
                if self.find(class1) != self.find(class2):
                    self.merge(class1, class2)
                    any_merged = True
                    if rule_name not in triggered:
                        triggered.append(rule_name)
            self.rebuild()
            if not any_merged:
                break
        return triggered

    def extract_best(
        self,
        node_cost_fn: Any,
        roots: Any = None,
        max_expansions: int | None = None,
    ) -> dict[int, tuple[float, ENode]]:
        """Extract the minimum-cost acyclic DAG (MKT-203).

        The island is built in Python from the mirror (candidate e-nodes, their
        costs through ``node_cost_fn``, children, and roots) and the selection
        is computed by the native single-payment solver, which is authoritative
        when the extension is active. Annotation is shared with the reference
        engine and the tree fast path is mirrored; both engines run the same
        deterministic algorithm over the same island under the same work-unit
        budget (MKT-1393), so exact searches and budget fallbacks select the
        same e-nodes in both engines. ``max_expansions=None`` keeps the
        product default; the fallback switch counts expansions, never time,
        so host load cannot starve the exact search into the greedy fallback.
        """
        from markat.egraph.extract import MAX_EXACT_EXPANSIONS, Solution, extract_best

        self._ensure_synced()

        def solver(island: Any, max_exact_nodes: int, expansions_cap: int) -> Solution:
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

        return extract_best(
            self,
            node_cost_fn,
            roots,
            solver=solver,
            max_expansions=MAX_EXACT_EXPANSIONS if max_expansions is None else max_expansions,
        )


def make_egraph() -> EGraph | EGraphEngine:
    """Return the configured engine: Rust when installed, Python otherwise.

    ``MARKAT_EGRAPH=python`` forces the reference engine, ``MARKAT_EGRAPH=rust``
    requires the extension, and ``MARKAT_REQUIRE_RS=1`` requires it regardless
    of ``MARKAT_EGRAPH``. Requiring the extension without it installed raises
    instead of silently selecting the reference engine, and combining
    ``MARKAT_REQUIRE_RS=1`` with ``MARKAT_EGRAPH=python`` raises because the two
    requests contradict each other.
    """
    requested = requested_engine()
    if requested not in ("", "python", "rust"):
        raise ValueError(
            f"MARKAT_EGRAPH={requested!r} is not a supported engine; use 'python' or 'rust'"
        )
    required = require_rust_extension()
    if requested == "python":
        if required:
            raise RuntimeError(
                "MARKAT_REQUIRE_RS requires the compiled e-graph engine, but "
                "MARKAT_EGRAPH=python forces the Python reference engine; unset "
                "one of them"
            )
        return EGraph()
    if requested == "rust" or required:
        if _rs is None:
            raise _miss(requested)
        return EGraphEngine(_rs)
    if _rs is None:
        return EGraph()
    return EGraphEngine(_rs)


__all__ = [
    "EGraphEngine",
    "make_egraph",
    "requested_engine",
    "require_rust_extension",
    "rust_extension_available",
    "standard_rule_names",
]
