# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""One-pass op-type/target presence index over an FX graph (MKT-1354).

The index is an immutable snapshot of node ``op``/``target`` structure taken
from a single iteration over the graph's nodes.  Gate predicates in the
entry passes (canonicalize, multistream, structural attention/idioms) query
it to prove a whole-graph scan would find zero candidates, and skip the
scan only on that proof; every predicate is conservative -- doubt means
"candidates may exist", i.e. the pass runs exactly as before.

Invalidation contract: the snapshot describes the graph at build time only.
Callers must discard it after any graph-structure mutation (node inserted,
erased, re-targeted, or reordered by a pass that actually ran) and rebuild
lazily at the next phase boundary that needs a gate decision.  The
simplifier does exactly that and counts every build in the phase counters
(``op_index_builds`` / ``op_index_nodes_scanned``), so a stale index can
never skip a scan over an op type a rewrite introduced later.  Metadata-only
changes (shape/dtype propagation) and forward execution do not alter node
op/target structure and do not affect the snapshot's soundness for its
node-target queries.

MKT-1358 extends the snapshot with per-node dependency structure
(``node_structure``: node, op, call target, and the call node's input
nodes, in build order).  The fold-constants gate
(``passes.folding.fold_constants_has_candidates``) reads only that frozen
record -- never the live graph -- to decide whether any node could enter
the folder's compile-time environment.  The same invalidation contract
covers it: an args/target mutation after the build makes the snapshot
stale for every predicate, fold included, which is why the simplifier
invalidates after every pass invocation.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from typing import Any

import torch.fx as fx


class OpTypeIndex:
    """Bucket counts for one graph snapshot: op kinds, call targets, names.

    ``untrusted`` is set when any call node's target cannot be bucketed by
    identity (unhashable target, or a ``__name__`` that is not a string), in
    which case every gate predicate must answer "candidates may exist".
    """

    def __init__(self, nodes: Iterable[fx.Node]) -> None:
        self.total_nodes = 0
        self.untrusted = False
        self._op_counts: Counter[str] = Counter()
        self._target_counts: dict[tuple[str, Any], int] = {}
        self._method_counts: Counter[str] = Counter()
        self._idiom_name_counts: Counter[str] = Counter()
        self._function_name_counts: Counter[str] = Counter()
        str_target_counts: Counter[tuple[str, str]] = Counter()
        structure: list[tuple[Any, str, Any, tuple[Any, ...]]] = []
        for node in nodes:
            self.total_nodes += 1
            self._op_counts[node.op] += 1
            if node.op not in ("call_function", "call_method", "call_module"):
                structure.append((node, node.op, None, ()))
                continue
            try:
                inputs = tuple(node.all_input_nodes)
            except Exception:
                # A call node whose input structure cannot even be read
                # (foreign/fake node objects) stays untrusted: every gate
                # then keeps its scan, exactly as the folder would have
                # kept (and possibly raised in) its own pass.
                self.untrusted = True
                inputs = ()
            structure.append((node, node.op, node.target, inputs))
            str_target_counts[(node.op, str(node.target))] += 1
            try:
                hash(node.target)
            except Exception:
                self.untrusted = True
            else:
                key = (node.op, node.target)
                self._target_counts[key] = self._target_counts.get(key, 0) + 1
            if node.op == "call_method":
                self._method_counts[str(node.target)] += 1
                self._idiom_name_counts[str(node.target)] += 1
            elif node.op == "call_function":
                raw_name = getattr(node.target, "__name__", None)
                if isinstance(raw_name, str):
                    self._function_name_counts[raw_name] += 1
                    base_name = raw_name.split(".", 1)[0]
                else:
                    if raw_name is not None:
                        # A non-string ``__name__`` makes the passes' own
                        # substring checks ill-defined; stay conservative.
                        self.untrusted = True
                    fallback = str(node.target)
                    self._function_name_counts[fallback] += 1
                    base_name = fallback.split(".", 1)[0]
                if base_name:
                    self._idiom_name_counts[base_name] += 1
        #: Largest bucket of nodes sharing ``(op, str(target))`` -- the
        #: coarsest grouping every repeated-target pass refines.
        self.max_str_target_bucket = max(str_target_counts.values(), default=0)
        self._structure = tuple(structure)

    @property
    def node_structure(self) -> tuple[tuple[Any, str, Any, tuple[Any, ...]], ...]:
        """Frozen per-node snapshot in build order (MKT-1358).

        Each entry is ``(node, op, target, input_nodes)``: for call nodes
        ``target`` is the node target captured at build time and
        ``input_nodes`` is ``tuple(node.all_input_nodes)`` captured then
        (deduplicated, in FX's input order; literal arguments contribute
        no entries, so a zero-input call -- a literal-only op or a factory
        such as ``torch.full`` -- has an empty tuple).  Non-call entries
        carry ``target is None`` and empty inputs; predicates must not
        read a target there.  Node/target/input references are the
        build-time objects: discarding the index after any graph mutation
        (the invalidation contract above) is part of using this snapshot.
        """
        return self._structure

    @classmethod
    def from_graph(cls, gm: fx.GraphModule) -> OpTypeIndex:
        """Snapshot ``gm``'s graph nodes (one iteration)."""
        return cls(list(gm.graph.nodes))

    def op_count(self, op: str) -> int:
        """Nodes with FX op kind ``op`` (``call_function``, ``get_attr``...)."""
        return self._op_counts.get(op, 0)

    def method_count(self, name: str) -> int:
        """``call_method`` nodes whose target string is ``name``."""
        return self._method_counts.get(name, 0)

    def target_count(self, op: str, target: Any) -> int:
        """Nodes of kind ``op`` whose target is exactly ``target`` (identity)."""
        try:
            return self._target_counts.get((op, target), 0)
        except TypeError:
            return 0

    def idiom_name_count(self, name: str) -> int:
        """Call nodes whose idiom base name is ``name``.

        The base name mirrors ``specializer._idiom_op_name`` exactly: the
        target string for ``call_method``, and for ``call_function`` the
        ``__name__`` (or stringified target) before the first ``.`` -- so
        ``aten.rsqrt.default``, ``torch.rsqrt`` and the ``rsqrt`` method all
        count as ``rsqrt``.
        """
        return self._idiom_name_counts.get(name, 0)

    def has_function_name_containing(self, text: str) -> bool:
        """True when some ``call_function`` target's raw name contains ``text``."""
        return any(text in name for name in self._function_name_counts)
