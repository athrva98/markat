# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Self-contained Equality Saturation (E-Graph) engine for tensor algebra."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass(frozen=True)
class ENode:
    """Canonical expression node whose children are canonical e-class IDs."""

    op: str
    args: tuple[int, ...] = ()
    attrs: tuple[Any, ...] = ()

    def canonicalize(self, find_fn: Callable[[int], int]) -> ENode:
        if not self.args:
            return self
        new_args = tuple(find_fn(a) for a in self.args)
        if new_args == self.args:
            return self
        return ENode(self.op, new_args, self.attrs)


@dataclass
class ClassMeta:
    """Domain metadata attached to an equivalence class."""

    shape: tuple[Any, ...] | None = None
    dtype: Any = None
    is_const: bool = False
    scalar_val: float | int | None = None

    def merge_from(self, other: ClassMeta) -> None:
        if self.shape is None and other.shape is not None:
            self.shape = other.shape
        if self.dtype is None and other.dtype is not None:
            self.dtype = other.dtype
        # If ANY representation in the equivalence class is constant, the value is constant!
        if other.is_const:
            self.is_const = True
        if self.scalar_val is None and other.scalar_val is not None:
            self.scalar_val = other.scalar_val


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


@dataclass
class EClass:
    """Equivalence class of ENodes."""

    id: int
    nodes: set[ENode] = field(default_factory=set)
    parents: list[tuple[ENode, int]] = field(default_factory=list)
    meta: ClassMeta = field(default_factory=ClassMeta)


class EGraph:
    """Compact equality saturation data structure with congruence closure and DP extraction."""

    def __init__(self) -> None:
        self._uf: list[int] = []
        self.classes: dict[int, EClass] = {}
        self.hashcons: dict[ENode, int] = {}
        self._worklist: list[int] = []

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
        existing = self.hashcons.get(cnode)
        if existing is not None:
            cid = self.find(existing)
            if meta is not None:
                self.classes[cid].meta.merge_from(meta)
            return cid

        cid = len(self._uf)
        self._uf.append(cid)
        ec = EClass(id=cid, nodes={cnode}, meta=meta or ClassMeta())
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
            todo = {self.find(cid) for cid in self._worklist}
            self._worklist.clear()
            for cid in todo:
                ec = self.classes.get(cid)
                if ec is None:
                    continue
                new_nodes: set[ENode] = set()
                for n in ec.nodes:
                    self.hashcons.pop(n, None)
                    cn = n.canonicalize(self.find)
                    new_nodes.add(cn)
                    self.hashcons[cn] = cid
                ec.nodes = new_nodes

                # Repair parents for congruence
                unique_parents: dict[ENode, int] = {}
                for p_node, p_cid in ec.parents:
                    self.hashcons.pop(p_node, None)
                    cp_node = p_node.canonicalize(self.find)
                    cp_cid = self.find(p_cid)
                    if cp_node in self.hashcons:
                        self.merge(cp_cid, self.hashcons[cp_node])
                    self.hashcons[cp_node] = self.find(cp_cid)
                    unique_parents[cp_node] = self.find(cp_cid)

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
        """Run equality saturation and return names of rules that produced new equivalences."""
        triggered: list[str] = []
        for _ in range(max_iterations):
            if self.num_nodes >= node_limit:
                break
            pending_merges: list[tuple[int, int, str]] = []
            for rule in rules:
                for cid, subst in self.ematch(rule.lhs):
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

    def extract_best(
        self,
        node_cost_fn: Callable[[ENode, EGraph], float],
    ) -> dict[int, tuple[float, ENode]]:
        """Compute minimum-cost acyclic ENode per e-class via bottom-up relaxation."""
        best: dict[int, tuple[float, ENode]] = {}
        changed = True
        while changed:
            changed = False
            for cid, ec in self.classes.items():
                rcid = self.find(cid)
                if rcid != cid:
                    continue
                for enode in ec.nodes:
                    cnode = enode.canonicalize(self.find)
                    # Prevent self-loops
                    if rcid in cnode.args:
                        continue
                    if any(self.find(a) not in best for a in cnode.args):
                        continue
                    children_cost = sum(best[self.find(a)][0] for a in cnode.args)
                    total_cost = node_cost_fn(cnode, self) + children_cost
                    curr = best.get(rcid)
                    if curr is None or total_cost < curr[0] - 1e-12:
                        best[rcid] = (total_cost, cnode)
                        changed = True
        return best
