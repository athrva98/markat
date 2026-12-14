# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Self-contained Equality Saturation (E-Graph) engine for tensor algebra."""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable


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


class Pattern:
    """Base class for e-matching patterns."""


@dataclass(frozen=True)
class PatVar(Pattern):
    """Pattern variable matching any e-class."""

    name: str


@dataclass(frozen=True)
class PatOp(Pattern):
    """Operator pattern matching an ENode with a given op and child patterns."""

    op: str
    args: tuple[Pattern, ...] = ()


@dataclass
class RewriteRule:
    """Algebraic rewrite rule mapping a pattern match to an equivalent e-class."""

    name: str
    lhs: Pattern
    apply_fn: Callable[[EGraph, int, dict[str, int]], int | None]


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


@dataclass
class EClass:
    """Equivalence class of ENodes."""

    id: int
    # Insertion-ordered so that matching, extraction, and congruence rebuilding
    # visit e-nodes in the order the engine created them. Python's ``set`` is
    # hash-ordered, which made the reference engine depend on hash stability
    # instead of on the graph it was given; a dict keeps the set semantics while
    # preserving insertion order.
    nodes: dict[ENode, None] = field(default_factory=dict)
    parents: list[tuple[ENode, int]] = field(default_factory=list)
    meta: ClassMeta = field(default_factory=ClassMeta)


class _FrozenClass:
    """One class seen through a rule-entry metadata snapshot."""

    __slots__ = ("_live", "meta")

    def __init__(self, live: EClass, meta: ClassMeta) -> None:
        self._live = live
        self.meta = meta

    @property
    def nodes(self) -> dict[ENode, None]:
        return self._live.nodes


class _FrozenClasses:
    """Mapping view over the classes of an :class:`EGraph` frozen at rule entry.

    Only the represented identifiers are frozen; identifiers outside the
    snapshot resolve live. The rule-entry snapshot always contains the matched
    class and every class in the substitution, so the standard rules never read
    outside it.
    """

    __slots__ = ("_graph", "_metas")

    def __init__(self, graph: EGraph, metas: dict[int, ClassMeta]) -> None:
        self._graph = graph
        self._metas = metas

    def __getitem__(self, cid: int) -> _FrozenClass | EClass:
        root = self._graph.find(cid)
        frozen = self._metas.get(root)
        if frozen is None:  # pragma: no cover - the snapshot closes over every read
            return self._graph.classes[root]
        return _FrozenClass(self._graph.classes[root], frozen)


class FrozenMatch:
    """An e-graph view whose class metadata is fixed at rule-entry time.

    A rewrite rule must observe the graph as it was when the match was produced:
    ``ClassMeta`` is mutable, and ``add`` merges metadata into existing classes.
    Reading live metadata after an ``add`` therefore made a rule's decision
    depend on the order of its own mutations. This view snapshots the classes
    the rule can mutate before the mutation happens, so all reads a rule
    performs see the value that class had at rule entry.

    Snapshotting is lazy and therefore O(1) per ``add``: a class that the rule
    never mutates stays live, and because metadata only changes through
    ``add``, its live value is exactly its entry value. Only the class an
    ``add`` is about to merge metadata into is copied, on that first mutation.
    """

    __slots__ = ("_graph", "_metas")

    def __init__(self, graph: EGraph, metas: dict[int, ClassMeta]) -> None:
        self._graph = graph
        self._metas = metas

    @property
    def classes(self) -> _FrozenClasses:
        return _FrozenClasses(self._graph, self._metas)

    def find(self, eclass_id: int) -> int:
        return self._graph.find(eclass_id)

    def add(self, node: ENode, meta: ClassMeta | None = None) -> int:
        # `EGraph.add` mutates class metadata only when it hashconses the node
        # onto an existing class and merges ``meta`` into it. Copy that class's
        # metadata first so the rule keeps observing its rule-entry value. A
        # newly created class did not exist at entry and needs no snapshot.
        canonical = node.canonicalize(self._graph.find)
        existing = self._graph.hashcons.get(canonical)
        if existing is not None:
            root = self._graph.find(existing)
            if root not in self._metas:
                self._metas[root] = copy.copy(self._graph.classes[root].meta)
        return self._graph.add(node, meta)


def freeze_match(graph: EGraph, cid: int, subst: dict[str, int]) -> FrozenMatch:
    """Snapshot class metadata for one rule application.

    The matched class and every class bound in ``subst`` are copied eagerly
    (there are at most a handful of them). Any other class is copied lazily by
    :meth:`FrozenMatch.add` before the first mutation, which keeps a deep chain
    of rule applications linear instead of walking the whole e-node closure for
    every match.
    """
    roots = {graph.find(cid)}
    roots.update(graph.find(value) for value in subst.values())
    metas = {root: copy.copy(graph.classes[root].meta) for root in roots}
    return FrozenMatch(graph, metas)


class EGraph:
    """Compact equality saturation data structure with congruence closure and DP extraction."""

    def __init__(self) -> None:
        self._uf: list[int] = []
        self.classes: dict[int, EClass] = {}
        self.hashcons: dict[ENode, int] = {}
        self._worklist: list[int] = []
        #: Saturation passes performed by :meth:`saturate` (MKT-1341): one per
        #: loop pass entered after the node-limit check, including the final
        #: pass that finds no pending merges.
        self.saturation_iterations: int = 0

    @property
    def num_nodes(self) -> int:
        return len(self.hashcons)

    def find(self, eclass_id: int) -> int:
        root = eclass_id
        while self._uf[root] != root:
            root = self._uf[root]
        curr = eclass_id
        while curr != root:
            nxt = self._uf[curr]
            self._uf[curr] = root
            curr = nxt
        return root

    def add(self, node: ENode, meta: ClassMeta | None = None) -> int:
        cnode = node.canonicalize(self.find)
        # Element-preserving ops inherit the operand's magnitude bounds
        # (MKT-1331): a layout view or negation of a tensor constant is
        # summarised exactly like its base, so downstream tensor guards
        # can judge it. The caller's metadata is never mutated.
        if (
            meta is not None
            and meta.const_bounds is None
            and cnode.op in ELEMENT_PRESERVING_OPS
            and len(cnode.args) == 1
        ):
            child_bounds = derived_const_bounds(
                self.classes[self.find(cnode.args[0])].meta
            )
            if child_bounds is not None:
                meta = copy.copy(meta)
                meta.const_bounds = child_bounds
        existing = self.hashcons.get(cnode)
        if existing is not None:
            cid = self.find(existing)
            if meta is not None:
                self.classes[cid].meta.merge_from(meta)
            return cid

        cid = len(self._uf)
        self._uf.append(cid)
        # Copy the caller's metadata: an equivalence class owns its metadata, and
        # rules pass the metadata of an existing class when adding a node. Storing
        # the caller's object would alias the two classes' metadata from then on.
        ec = EClass(id=cid, nodes={cnode: None}, meta=copy.copy(meta) if meta is not None else ClassMeta())
        # Propagate bottom-up constness if all child classes are constant and op is pure
        if cnode.args and cnode.op not in ("var",):
            if all(self.classes[self.find(a)].meta.is_const for a in cnode.args):
                ec.meta.is_const = True

        self.classes[cid] = ec
        self.hashcons[cnode] = cid
        for child_id in cnode.args:
            self.classes[self.find(child_id)].parents.append((cnode, cid))
        return cid

    def merge(self, id1: int, id2: int) -> int:
        r1, r2 = self.find(id1), self.find(id2)
        if r1 == r2:
            return r1
        # Keep the one with richer metadata or smaller ID as canonical representative
        if len(self.classes[r1].parents) < len(self.classes[r2].parents):
            r1, r2 = r2, r1

        self._uf[r2] = r1
        ec1 = self.classes[r1]
        ec2 = self.classes.pop(r2)
        ec1.nodes.update(ec2.nodes)
        ec1.parents.extend(ec2.parents)
        ec1.meta.merge_from(ec2.meta)
        self._worklist.append(r1)
        return r1

    def rebuild(self) -> None:
        """Restore hashcons invariants and upward congruence closure."""
        while self._worklist:
            # Deduplicate in worklist order (never in hash order) so rebuild is
            # a function of the merge sequence alone.
            todo = dict.fromkeys(self.find(cid) for cid in self._worklist)
            self._worklist.clear()
            for cid in todo:
                ec = self.classes.get(cid)
                if ec is None:
                    continue
                new_nodes: dict[ENode, None] = {}
                for n in ec.nodes:
                    self.hashcons.pop(n, None)
                    cn = n.canonicalize(self.find)
                    new_nodes[cn] = None
                    self.hashcons[cn] = cid
                ec.nodes = new_nodes

                # Repair parents for congruence. The parent list is live: a merge
                # that keeps this class as the survivor appends the merged
                # class's links, and those links must be repaired in this pass
                # too. If this class loses the merge it is gone from `classes`;
                # the survivor already owns the remaining links and was queued
                # by `merge` for the next pass.
                unique_parents: dict[ENode, int] = {}
                index = 0
                while True:
                    current = self.classes.get(cid)
                    if current is None or index >= len(current.parents):
                        break
                    p_node, p_cid = current.parents[index]
                    index += 1
                    self.hashcons.pop(p_node, None)
                    cp_node = p_node.canonicalize(self.find)
                    cp_cid = self.find(p_cid)
                    if cp_node in self.hashcons:
                        self.merge(cp_cid, self.hashcons[cp_node])
                    self.hashcons[cp_node] = self.find(cp_cid)
                    unique_parents[cp_node] = self.find(cp_cid)

                # Assign on the object captured when the class was dequeued. If
                # a congruence merge removed the class during the pass, this
                # writes to the detached object and the survivor already owns
                # the remaining links; that is what the reference does.
                ec.parents = list(unique_parents.items())

        # Refresh upward const propagation after merges
        changed = True
        while changed:
            changed = False
            for cid, ec in list(self.classes.items()):
                if ec.meta.is_const:
                    continue
                for n in ec.nodes:
                    if n.op not in ("var",) and n.args and all(
                        self.classes[self.find(a)].meta.is_const for a in n.args
                    ):
                        ec.meta.is_const = True
                        changed = True
                        break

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
            ec = self.classes[cid]
            results: list[dict[str, int]] = []
            for enode in ec.nodes:
                if enode.op != pat.op or len(enode.args) != len(pat.args):
                    continue
                partial = [subst]
                for child_pat, child_cid in zip(pat.args, enode.args):
                    next_partial: list[dict[str, int]] = []
                    for s in partial:
                        next_partial.extend(self._match_pattern_in_class(child_pat, child_cid, s))
                    partial = next_partial
                    if not partial:
                        break
                results.extend(partial)
            return results
        return []

    def ematch(self, pat: Pattern) -> list[tuple[int, dict[str, int]]]:
        matches: list[tuple[int, dict[str, int]]] = []
        for cid in list(self.classes.keys()):
            rcid = self.find(cid)
            if rcid != cid:
                continue
            for subst in self._match_pattern_in_class(pat, rcid, {}):
                matches.append((rcid, subst))
        return matches

    def saturate(
        self,
        rules: list[RewriteRule],
        max_iterations: int = 8,
        node_limit: int = 2500,
    ) -> list[str]:
        """Run equality saturation and return names of rules that produced new equivalences.

        Every rule application observes class metadata as of the start of that
        application (see :func:`freeze_match`), so a rule's decision cannot
        depend on the metadata its own ``add`` calls merge. The reference
        semantics is therefore deterministic: nodes are visited in insertion
        order, classes in allocation order, and metadata at rule entry.
        """
        triggered: list[str] = []
        for _ in range(max_iterations):
            if self.num_nodes >= node_limit:
                break
            self.saturation_iterations += 1
            pending_merges: list[tuple[int, int, str]] = []
            for rule in rules:
                for cid, subst in self.ematch(rule.lhs):
                    # Standard rules are wrapped by the rules module and freeze
                    # their own metadata view at entry; custom rules see the
                    # live engine, exactly as the public contract states.
                    new_cid = rule.apply_fn(self, cid, subst)
                    if new_cid is not None and self.find(new_cid) != self.find(cid):
                        pending_merges.append((cid, new_cid, rule.name))
                        if self.num_nodes + len(pending_merges) >= node_limit:
                            break
                if self.num_nodes + len(pending_merges) >= node_limit:
                    break

            if not pending_merges:
                break

            any_merged = False
            for c1, c2, rname in pending_merges:
                if self.find(c1) != self.find(c2):
                    self.merge(c1, c2)
                    any_merged = True
                    if rname not in triggered:
                        triggered.append(rname)

            self.rebuild()
            if not any_merged:
                break
        return triggered

    def slot_map(self, cid: int) -> Any:
        """Absolute ``(root class, slot layout)`` of ``cid`` (see MKT-202).

        The slot map is the canonical axis layout of the class relative to the
        root e-class its layout nodes bottom out in. It is ``None`` when the
        class has an unknown/symbolic shape or a cyclic layout reference.
        """
        from markat.egraph.rules import class_layout

        return class_layout(self, cid)

    def extract_best(
        self,
        node_cost_fn: Callable[[ENode, EGraph], float],
        roots: Iterable[int] | None = None,
        max_expansions: int | None = None,
    ) -> dict[int, tuple[float, ENode]]:
        """Extract the minimum-cost acyclic DAG for ``roots``.

        Uses the single-payment DAG objective (MKT-203): a shared e-class's
        e-node cost is paid once regardless of fanout, and the selected
        dependency graph is acyclic. Islands without a shared e-class keep the
        exact tree relaxation, so tree extraction is unchanged. See
        :mod:`markat.egraph.extract` for the island model, the routing, and the
        exact/greedy solver documentation. ``max_expansions=None`` keeps the
        product work-unit budget (MKT-1393): the exact/greedy switch counts
        expansions, never time, so host load cannot starve the exact search
        into the greedy fallback.
        """
        from markat.egraph.extract import MAX_EXACT_EXPANSIONS, extract_best as _extract_best

        return _extract_best(
            self,
            node_cost_fn,
            roots,
            max_expansions=MAX_EXACT_EXPANSIONS if max_expansions is None else max_expansions,
        )
