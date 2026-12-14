"""Adapter coverage for the optional Rust e-graph bridge.

The compiled extension is not installed in a pure-Python coverage run, so
this file exercises :class:`markat.egraph._rs_bridge.EGraphEngine` against a
structural stand-in for the native module. The stand-in implements exactly
the native surface the adapter calls (``RustEGraph.add/find/merge/rebuild/
num_nodes/snapshot/saturate_step/slot_map``) with its own small union-find /
hashcons store and tiny native-style implementations of the few standard
rules the adapter tests drive by name (``double_neg``, ``sub_zero``,
``div_const_to_mul_recip``), so every adapter path \u2014 metadata tagging,
mirror maintenance, name-driven saturation, and extraction \u2014 is measured
without the extension. The wheels CI job runs the same adapter against the
real extension, and the full rule guards are pinned there and in the
Rust-backed suites.
"""

from __future__ import annotations

import copy
import types
import warnings
from typing import Any

import pytest
import torch

from markat.egraph import _rs_bridge
from markat.egraph._rs_bridge import EGraphEngine
from markat.egraph.core import ClassMeta, ENode
from markat.egraph.slots import Layout, symbolic_shape

#: The fake native registry: the three rules its ``saturate_step`` applies
#: plus two layout names so the slot-algebra filter has something to exclude.
FAKE_RULE_NAMES = [
    "double_neg",
    "sub_zero",
    "div_const_to_mul_recip",
    "layout_canonical_permute",
    "layout_pushdown_transpose_relu",
]

_LAYOUT_OPS = ("permute", "transpose", "reshape", "flatten", "unflatten", "unsqueeze", "squeeze")


class _FakeClass:
    __slots__ = ("nodes", "parents", "meta")

    def __init__(self, node: ENode, meta: ClassMeta) -> None:
        self.nodes: dict[ENode, None] = {node: None}
        self.parents: list[tuple[ENode, int]] = []
        self.meta = meta


def _fake_apply_layout_node(layout: Layout, node: ENode) -> Layout | None:
    """Compose one layout node, skipping malformed attrs like the native engine."""
    try:
        if node.op == "permute":
            return layout.permute(node.attrs[0])
        if node.op == "transpose":
            return layout.transpose(node.attrs[0], node.attrs[1])
        if node.op == "reshape":
            return layout.reshape(node.attrs[0])
        if node.op == "flatten":
            if len(node.attrs) >= 2:
                return layout.flatten(node.attrs[0], node.attrs[1])
            if len(node.attrs) == 1:
                return layout.flatten(node.attrs[0], -1)
            return layout.flatten()
        if node.op == "unflatten":
            return layout.unflatten(node.attrs[0], node.attrs[1])
        if node.op == "unsqueeze":
            return layout.unsqueeze(node.attrs[0])
        if node.op == "squeeze":
            return layout.squeeze(node.attrs[0] if node.attrs else None)
    except (IndexError, TypeError, ValueError):
        return None
    return None


class _FakeRustEGraph:
    """Python stand-in with the exact method surface of the PyO3 class."""

    def __init__(self) -> None:
        self._uf: list[int] = []
        self.classes: dict[int, _FakeClass] = {}
        self.hashcons: dict[ENode, int] = {}
        self._worklist: list[int] = []

    @property
    def num_nodes(self) -> int:
        return len(self.hashcons)

    def find(self, cid: int) -> int:
        root = cid
        while self._uf[root] != root:
            root = self._uf[root]
        curr = cid
        while curr != root:
            nxt = self._uf[curr]
            self._uf[curr] = root
            curr = nxt
        return root

    def _meta_of(self, cid: int) -> ClassMeta:
        return self.classes[self.find(cid)].meta

    def add(
        self,
        op: str,
        args: list[int],
        attrs: tuple,
        shape: list | None,
        dtype: str | None,
        is_const: bool,
        scalar_val: float | None,
        bounds_max: float | None = None,
        bounds_min_nonzero: float | None = None,
        bounds_has_zero: bool | None = None,
        conflict: str | None = None,
    ) -> int:
        const_bounds = None
        if bounds_max is not None and bounds_min_nonzero is not None and bounds_has_zero is not None:
            const_bounds = (bounds_max, bounds_min_nonzero, bounds_has_zero)
        if (
            shape is None
            and dtype is None
            and not is_const
            and scalar_val is None
            and const_bounds is None
            and conflict is None
        ):
            meta = None
        else:
            meta = ClassMeta(
                shape=None if shape is None else tuple(shape),
                dtype=dtype,
                is_const=is_const,
                scalar_val=scalar_val,
                const_bounds=const_bounds,
                conflict=conflict,
            )
        node = ENode(op, tuple(args), tuple(attrs))
        cnode = node.canonicalize(self.find)
        existing = self.hashcons.get(cnode)
        if existing is not None:
            cid = self.find(existing)
            if meta is not None:
                self.classes[cid].meta.merge_from(meta)
            return cid
        cid = len(self._uf)
        self._uf.append(cid)
        ec = _FakeClass(cnode, copy.copy(meta) if meta is not None else ClassMeta())
        if cnode.args and cnode.op != "var":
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
        while True:
            merged_any = False
            owner: dict[ENode, int] = {}
            for cid in list(self.classes):
                ec = self.classes.get(cid)
                if ec is None:
                    continue
                new_nodes: dict[ENode, None] = {}
                for n in ec.nodes:
                    cn = n.canonicalize(self.find)
                    new_nodes[cn] = None
                    if cn in owner and owner[cn] != cid:
                        self.merge(cid, owner[cn])
                        merged_any = True
                    else:
                        owner[cn] = self.find(cid)
                ec.nodes = new_nodes
            self.hashcons = dict(owner)
            changed = True
            while changed:
                changed = False
                for ec in self.classes.values():
                    if ec.meta.is_const:
                        continue
                    for n in ec.nodes:
                        if n.op not in ("var",) and n.args and all(
                            self.classes[self.find(a)].meta.is_const for a in n.args
                        ):
                            ec.meta.is_const = True
                            changed = True
                            break
            self._worklist.clear()
            if not merged_any:
                break

    def slot_map(self, cid: int):
        def rec(target: int, visiting: set[int]):
            root = self.find(target)
            if root in visiting:
                return None
            shape = symbolic_shape(self.classes[root].meta.shape)
            if shape is None:
                return None
            visiting.add(root)
            try:
                class_nodes = list(self.classes[root].nodes)
                for node in class_nodes:
                    if node.op != "layout" or not node.args:
                        continue
                    layout = Layout.from_attrs(node.attrs)
                    if layout is None or layout.shape != shape:
                        continue
                    base = self.find(node.args[0])
                    if symbolic_shape(self.classes[base].meta.shape) != layout.base_shape:
                        continue
                    return (base, layout.to_attrs())
                for node in class_nodes:
                    if node.op not in _LAYOUT_OPS or not node.args:
                        continue
                    child = rec(node.args[0], visiting)
                    if child is None:
                        continue
                    child_layout = Layout.from_attrs(child[1])
                    if child_layout is None:
                        continue
                    composed = _fake_apply_layout_node(child_layout, node)
                    if composed is not None:
                        return (child[0], composed.to_attrs())
            finally:
                visiting.discard(root)
            identity = Layout.identity(shape)
            return (root, identity.to_attrs()) if identity is not None else None

        return rec(cid, set())

    def snapshot(self) -> list[tuple]:
        result = []
        for cid in self.classes:
            root = self.find(cid)
            if root != cid:
                continue
            ec = self.classes[root]
            shape = None if ec.meta.shape is None else list(ec.meta.shape)
            nodes = [(n.op, list(n.args), list(n.attrs)) for n in ec.nodes]
            bounds = ec.meta.const_bounds
            result.append(
                (
                    cid,
                    shape,
                    ec.meta.dtype,
                    ec.meta.is_const,
                    ec.meta.scalar_val,
                    bounds[0] if bounds is not None else None,
                    bounds[1] if bounds is not None else None,
                    bounds[2] if bounds is not None else None,
                    ec.meta.conflict,
                    nodes,
                )
            )
        return result

    @staticmethod
    def standard_rule_names() -> list[str]:
        return list(FAKE_RULE_NAMES)

    def _roots(self) -> list[int]:
        return [cid for cid in self.classes if self.find(cid) == cid]

    def _scalar_val(self, cid: int) -> float | None:
        meta = self._meta_of(cid)
        if meta.scalar_val is not None:
            return meta.scalar_val
        for node in self.classes[self.find(cid)].nodes:
            if node.op == "scalar" and node.attrs:
                return node.attrs[0]
        return None

    def _fake_rule_matches(self, name: str) -> list[tuple[int, int]]:
        """(matched cid, new cid) pairs for the fake's tiny rule set."""
        pairs: list[tuple[int, int]] = []
        if name == "double_neg":
            for cid in self._roots():
                for node in list(self.classes[cid].nodes):
                    if node.op != "neg" or len(node.args) != 1:
                        continue
                    for inner in list(self.classes[self.find(node.args[0])].nodes):
                        if inner.op == "neg" and len(inner.args) == 1:
                            pairs.append((cid, self.find(inner.args[0])))
        elif name == "sub_zero":
            for cid in self._roots():
                for node in list(self.classes[cid].nodes):
                    if node.op == "sub" and len(node.args) == 2 and self._scalar_val(node.args[1]) == 0.0:
                        pairs.append((cid, self.find(node.args[0])))
        elif name == "div_const_to_mul_recip":
            for cid in list(self._roots()):
                for node in list(self.classes[cid].nodes):
                    if node.op != "div" or len(node.args) != 2:
                        continue
                    value = self._scalar_val(node.args[1])
                    if value is None or value == 0.0:
                        continue
                    cid_meta = self._meta_of(cid)
                    one = self.add("scalar", [], (1.0,), [], None, True, 1.0)
                    recip_meta = self._meta_of(node.args[1])
                    recip = self.add(
                        "div", [one, node.args[1]], (), None, recip_meta.dtype, True, 1.0 / float(value)
                    )
                    new_cid = self.add("mul", [node.args[0], recip], (), None, cid_meta.dtype, False, None)
                    pairs.append((cid, new_cid))
        return pairs

    def saturate_step(self, names: list[str], node_limit: int) -> list[str] | None:
        if self.num_nodes >= node_limit:
            return None
        pending: list[tuple[int, int, str]] = []
        for name in names:
            for cid, new_cid in self._fake_rule_matches(name):
                if self.find(new_cid) != self.find(cid):
                    pending.append((cid, new_cid, name))
                    if self.num_nodes + len(pending) >= node_limit:
                        break
            if self.num_nodes + len(pending) >= node_limit:
                break
        if not pending:
            return None
        any_merged = False
        triggered: list[str] = []
        for class1, class2, rule_name in pending:
            if self.find(class1) != self.find(class2):
                self.merge(class1, class2)
                any_merged = True
                if rule_name not in triggered:
                    triggered.append(rule_name)
        self.rebuild()
        return triggered if any_merged else None

    def saturate(self, names: list[str], max_iterations: int, node_limit: int) -> list[str]:
        triggered: list[str] = []
        for _ in range(max_iterations):
            step = self.saturate_step(names, node_limit)
            if step is None:
                break
            for name in step:
                if name not in triggered:
                    triggered.append(name)
        return triggered


def _fake_extract_dag(
    num_classes: int,
    node_classes: list[int],
    node_costs: list[float],
    node_children: list[list[int]],
    node_refs: list[list[int]],
    roots: list[int],
    max_exact_nodes: int,
    max_expansions: int,
) -> tuple:
    """Native ``extract_dag`` stand-in: exhaustive search over tiny islands.

    The real extension runs the single-payment solver in Rust; this
    brute-force stand-in keeps the adapter test able to exercise its
    marshalling without the compiled module. It enumerates every closed,
    acyclic selection and returns the cheapest (ties broken by the
    lexicographically smallest selection), reporting one expansion. The
    wheel job runs the adapter against the real extension.
    """
    import itertools

    _ = (max_exact_nodes, max_expansions)  # the stand-in always closes exactly
    nodes_of = [
        [index for index, owner in enumerate(node_classes) if owner == cls]
        for cls in range(num_classes)
    ]
    best: tuple[float, tuple] | None = None
    for combination in itertools.product(
        *[entries + [None] for entries in nodes_of]
    ):
        selection = list(combination)
        if any(selection[root] is None for root in roots):
            continue
        total = 0.0
        valid = True
        for owner, node_index in enumerate(selection):
            if node_index is None:
                continue
            total += float(node_costs[node_index])
            if any(selection[child] is None for child in node_children[node_index]):
                valid = False
                break
        if not valid:
            continue
        # Acyclicity of the selected graph, checked independently.
        state = [0] * num_classes

        def _visit(start: int) -> bool:
            stack = [(start, 0)]
            state[start] = 1
            while stack:
                owner, cursor = stack[-1]
                node_index = selection[owner]
                if node_index is None:
                    state[owner] = 2
                    stack.pop()
                    continue
                children = node_children[node_index]
                if cursor >= len(children):
                    state[owner] = 2
                    stack.pop()
                    continue
                stack[-1] = (owner, cursor + 1)
                child = children[cursor]
                if state[child] == 1:
                    return False
                if state[child] == 0:
                    state[child] = 1
                    stack.append((child, 0))
            return True

        if any(
            selection[owner] is not None and state[owner] == 0 and not _visit(owner)
            for owner in range(num_classes)
        ):
            continue
        key = tuple(-1 if chosen is None else chosen for chosen in selection)
        if best is None or (total, key) < best:
            best = (total, tuple(selection))
    assert best is not None
    total, selection = best
    return (list(selection), "exact", True, total, total, total, 1)


def _fake_module() -> types.SimpleNamespace:
    return types.SimpleNamespace(RustEGraph=_FakeRustEGraph, extract_dag=_fake_extract_dag)


def _engine() -> EGraphEngine:
    return EGraphEngine(_fake_module())


def _leaf(engine: EGraphEngine, name: str, shape, const: bool = False) -> int:
    return engine.add(
        ENode("leaf", (), (name,)),
        ClassMeta(shape=shape, dtype=torch.float32, is_const=const),
    )


def _scalar(engine: EGraphEngine, value: float) -> int:
    return engine.add(
        ENode("scalar", (), (value,)),
        ClassMeta(shape=(), dtype=torch.float32, is_const=True, scalar_val=value),
    )


def test_adapter_requires_a_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_rs_bridge, "_rs", None)
    with pytest.raises(RuntimeError, match="is not installed"):
        EGraphEngine()


def test_adapter_metadata_tag_round_trip() -> None:
    engine = _engine()
    symbolic = ("B", 4)
    leaf = _leaf(engine, "x", symbolic)
    meta = engine.classes[leaf].meta
    assert meta.shape == symbolic
    assert meta.dtype is torch.float32

    no_meta = engine.add(ENode("raw", ()))
    assert engine.classes[no_meta].meta.shape is None
    dtype_only = engine.add(ENode("dt", ()), ClassMeta(dtype=torch.float16))
    assert engine.classes[dtype_only].meta.dtype is torch.float16
    assert engine.classes[dtype_only].meta.shape is None

    # Adding an existing node merges metadata into the owning class.
    first = engine.add(ENode("leaf", (), ("x",)), ClassMeta(shape=symbolic))
    assert first == leaf
    engine.add(
        ENode("leaf", (), ("x",)),
        ClassMeta(shape=symbolic, dtype=torch.float32, is_const=True),
    )
    assert engine.classes[leaf].meta.is_const is True

    # A node added after a merge canonicalises through the current representative.
    other = _leaf(engine, "y", (4,))
    engine.merge(leaf, other)
    assert engine.find(other) == engine.find(leaf)
    add_after_merge = engine.add(ENode("neg", (other,)), ClassMeta(shape=symbolic))
    assert engine.find(add_after_merge) == add_after_merge
    engine.rebuild()
    assert engine.classes[engine.find(leaf)].meta.shape == symbolic


def test_adapter_slot_map_round_trip() -> None:
    """The bridge exposes the native slot map in reference ``Layout`` form."""
    engine = _engine()
    x = _leaf(engine, "x", (2, 3, 4))
    permuted = engine.add(
        ENode("permute", (x,), ((2, 0, 1),)),
        ClassMeta(shape=(4, 2, 3), dtype=torch.float32),
    )
    base, layout = engine.slot_map(permuted)
    assert base == engine.find(x)
    assert layout.permutation() == (2, 0, 1)
    # Monomial symbolic shapes are representable on both engines (MKT-1383);
    # non-monomial shapes still decline.
    symbolic_map = engine.slot_map(_leaf(engine, "s", ("B", 3)))
    assert symbolic_map is not None
    assert symbolic_map[1].is_identity()
    assert engine.slot_map(_leaf(engine, "nm", ("B+C", 3))) is None


def test_adapter_const_propagation_in_mirror() -> None:
    engine = _engine()
    left = _leaf(engine, "c1", (4,), const=True)
    right = _leaf(engine, "c2", (4,), const=True)
    summed = engine.add(ENode("add", (left, right)), ClassMeta(shape=(4,)))
    assert engine.classes[summed].meta.is_const is True
    dynamic = _leaf(engine, "d", (4,))
    mixed = engine.add(ENode("add", (left, dynamic)), ClassMeta(shape=(4,)))
    assert engine.classes[mixed].meta.is_const is False


def test_adapter_merge_identity_and_mirror() -> None:
    engine = _engine()
    first = _leaf(engine, "a", (2, 2))
    second = _leaf(engine, "b", (2, 2))
    assert engine.merge(first, first) == first
    survivor = engine.merge(first, second)
    assert engine.find(second) == survivor
    assert any(node.op == "leaf" for node in engine.classes[survivor].nodes)


def test_adapter_native_saturation_by_name() -> None:
    engine = _engine()
    x = _leaf(engine, "x", (4, 8))
    two = _scalar(engine, 2.0)
    div = engine.add(ENode("div", (x, two)), ClassMeta(shape=(4, 8), dtype=torch.float32))
    assert engine.saturate(["div_const_to_mul_recip"], max_iterations=8, node_limit=2500) == [
        "div_const_to_mul_recip"
    ]
    ops = {node.op for node in engine.classes[engine.find(div)].nodes}
    assert "mul" in ops and "div" in ops


def test_adapter_native_step_and_budget() -> None:
    engine = _engine()
    x = _leaf(engine, "x", (4,))
    inner = engine.add(ENode("neg", (x,)), ClassMeta(shape=(4,), dtype=torch.float32))
    engine.add(ENode("neg", (inner,)), ClassMeta(shape=(4,), dtype=torch.float32))
    assert engine.saturate_step(["double_neg"], node_limit=2500) == ["double_neg"]
    assert engine.saturate_step(["double_neg"], node_limit=2500) is None
    assert engine.saturate_step(["double_neg"], node_limit=1) is None


def test_adapter_saturate_accepts_rule_names() -> None:
    """A rule-name list drives the native loop (the only accepted form)."""

    def build(engine) -> None:
        x = _leaf(engine, "x", (4,))
        inner = engine.add(ENode("neg", (x,)), ClassMeta(shape=(4,), dtype=torch.float32))
        engine.add(ENode("neg", (inner,)), ClassMeta(shape=(4,), dtype=torch.float32))

    names = ["double_neg"]
    by_name = _engine()
    build(by_name)
    assert by_name.saturate(names, max_iterations=3) == ["double_neg"]

    stepping = _engine()
    build(stepping)
    assert stepping.saturate_step(names, node_limit=2500) == ["double_neg"]
    assert stepping.saturate_step(names, node_limit=2500) is None
    assert stepping.saturate_step(names, node_limit=1) is None


def test_adapter_saturate_names_multi_rule_triggered_order() -> None:
    """Several names in one call: triggered order follows the name order."""

    def build(engine):
        x = _leaf(engine, "x", (4,))
        zero = _scalar(engine, 0.0)
        inner = engine.add(ENode("neg", (x,)), ClassMeta(shape=(4,), dtype=torch.float32))
        engine.add(ENode("neg", (inner,)), ClassMeta(shape=(4,), dtype=torch.float32))
        engine.add(ENode("sub", (x, zero)), ClassMeta(shape=(4,), dtype=torch.float32))
        return x

    engine = _engine()
    x = build(engine)
    assert engine.saturate(["double_neg", "sub_zero"], max_iterations=3) == [
        "double_neg",
        "sub_zero",
    ]
    assert engine.find(x) is not None


def test_adapter_saturate_unknown_rule_name_is_inert() -> None:
    """An unknown native name matches nothing, as in the Rust loop."""
    engine = _engine()
    x = _leaf(engine, "x", (4,))
    engine.add(ENode("neg", (x,)), ClassMeta(shape=(4,), dtype=torch.float32))
    assert engine.saturate(["no_such_rule"], max_iterations=3) == []
    assert engine.saturate_step(["no_such_rule"], node_limit=2500) is None


def test_adapter_saturate_rejects_non_string_rule_lists() -> None:
    engine = _engine()
    _leaf(engine, "x", (4,))
    for bad in (["double_neg", object()], [object()], [None]):
        with pytest.raises(TypeError, match="rule-name strings"):
            engine.saturate(bad, max_iterations=3)
        with pytest.raises(TypeError, match="rule-name strings"):
            engine.saturate_step(bad, node_limit=2500)


def test_standard_rule_names_filters_slot_algebra_under_both_envs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("MARKAT_SLOT_ALGEBRA", raising=False)
    enabled = _rs_bridge.standard_rule_names(backend=_fake_module())
    assert enabled == FAKE_RULE_NAMES

    monkeypatch.setenv("MARKAT_SLOT_ALGEBRA", "0")
    disabled = _rs_bridge.standard_rule_names(backend=_fake_module())
    assert disabled == ["double_neg", "sub_zero", "div_const_to_mul_recip"]
    assert len(enabled) - len(disabled) == 2
    assert all(
        name.startswith(("layout_canonical_", "layout_pushdown_"))
        for name in enabled
        if name not in disabled
    )


def test_standard_rule_names_requires_extension(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_rs_bridge, "_rs", None)
    with pytest.raises(RuntimeError, match="not installed"):
        _rs_bridge.standard_rule_names()


def test_adapter_extract_best_reports_real_expansions(monkeypatch: pytest.MonkeyPatch) -> None:
    """The bridge Solution carries the native expansion count, not a 0."""
    import markat.egraph.extract as extract_mod

    engine = _engine()
    leaf = _leaf(engine, "post_leaf", (4,))
    cheap = engine.add(ENode("cheap", (leaf,)), ClassMeta(shape=(4,)))
    expensive = engine.add(ENode("expensive", (leaf,)), ClassMeta(shape=(4,)))
    root = engine.merge(cheap, expensive)
    engine.rebuild()

    def cost(enode: ENode, graph) -> float:
        return {"cheap": 1.0, "expensive": 10.0}.get(enode.op, 0.0)

    captured: list[Any] = []
    real_extract = extract_mod.extract_best

    def capturing(graph, node_cost_fn, roots=None, **kwargs):
        selection, solution = extract_mod.extract_best_with_stats(
            graph, node_cost_fn, roots, **kwargs
        )
        captured.append(solution)
        return selection

    extract_mod.extract_best = capturing
    try:
        best = engine.extract_best(cost)
    finally:
        extract_mod.extract_best = real_extract
    assert best[engine.find(root)][1].op == "cheap"
    assert [solution.expansions for solution in captured] == [1]


def test_adapter_saturate_node_limit_counts_no_iterations() -> None:
    """MKT-1341: a budget-exhausted ``saturate`` enters zero counted passes."""
    engine = _engine()
    x = _leaf(engine, "x", (4,))
    inner = engine.add(ENode("neg", (x,)), ClassMeta(shape=(4,)))
    engine.add(ENode("neg", (inner,)), ClassMeta(shape=(4,)))
    assert engine.saturate(["double_neg"], max_iterations=8, node_limit=1) == []
    assert engine.saturation_iterations == 0


def test_adapter_extract_best() -> None:
    engine = _engine()
    leaf = _leaf(engine, "post_leaf", (4,))
    cheap = engine.add(ENode("cheap", (leaf,)), ClassMeta(shape=(4,)))
    expensive = engine.add(ENode("expensive", (leaf,)), ClassMeta(shape=(4,)))
    loop = engine.add(ENode("loop", (leaf,)), ClassMeta(shape=(4,)))
    root = engine.merge(cheap, expensive)
    engine.merge(root, loop)
    engine.rebuild()

    def cost(enode: ENode, graph) -> float:
        return {"cheap": 1.0, "expensive": 10.0, "loop": 100.0}.get(enode.op, 0.0)

    best = engine.extract_best(cost, )
    assert best[engine.find(root)][1].op == "cheap"
    assert best[engine.find(root)][0] == 1.0


def test_make_egraph_uses_injected_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_rs_bridge, "_rs", _fake_module())
    monkeypatch.delenv("MARKAT_EGRAPH", raising=False)
    monkeypatch.delenv("MARKAT_REQUIRE_RS", raising=False)
    assert isinstance(_rs_bridge.make_egraph(), EGraphEngine)


def test_make_egraph_require_rs_no_longer_selects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`MARKAT_REQUIRE_RS` is a harness predicate only, not selection."""
    monkeypatch.setattr(_rs_bridge, "_rs", _fake_module())
    monkeypatch.setenv("MARKAT_REQUIRE_RS", "yes")
    monkeypatch.delenv("MARKAT_EGRAPH", raising=False)
    assert _rs_bridge.require_rust_extension() is True
    assert isinstance(_rs_bridge.make_egraph(), EGraphEngine)

    monkeypatch.setattr(_rs_bridge, "_rs", None)
    with pytest.raises(RuntimeError, match="markat._egraph_rs is not installed"):
        _rs_bridge.make_egraph()


def test_make_egraph_python_env_warns_once_and_runs_rust(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`MARKAT_EGRAPH=python` warns once per process and is ignored."""
    monkeypatch.setattr(_rs_bridge, "_rs", _fake_module())
    monkeypatch.setattr(_rs_bridge, "_python_engine_warned", False)
    monkeypatch.setenv("MARKAT_EGRAPH", "python")
    monkeypatch.delenv("MARKAT_REQUIRE_RS", raising=False)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        first = _rs_bridge.make_egraph()
        second = _rs_bridge.make_egraph()
    assert isinstance(first, EGraphEngine)
    assert isinstance(second, EGraphEngine)
    assert len(caught) == 1
    assert issubclass(caught[0].category, RuntimeWarning)
    assert "MARKAT_EGRAPH=python is deprecated and ignored" in str(caught[0].message)


def test_make_egraph_python_env_with_require_rs_runs_rust(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The old python/REQUIRE_RS contradiction is gone: warn + Rust."""
    monkeypatch.setattr(_rs_bridge, "_rs", _fake_module())
    monkeypatch.setattr(_rs_bridge, "_python_engine_warned", False)
    monkeypatch.setenv("MARKAT_EGRAPH", "python")
    monkeypatch.setenv("MARKAT_REQUIRE_RS", "1")
    with pytest.warns(RuntimeWarning, match="MARKAT_EGRAPH=python is deprecated"):
        assert isinstance(_rs_bridge.make_egraph(), EGraphEngine)


def test_make_egraph_rejects_unknown_engine(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_rs_bridge, "_rs", _fake_module())
    monkeypatch.setenv("MARKAT_EGRAPH", "nope")
    with pytest.raises(ValueError, match="not a supported engine"):
        _rs_bridge.make_egraph()


def test_make_egraph_missing_backend_raises_regardless_of_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No extension: every env spelling raises the same missing-install error
    (the pass runner converts this into its decline diagnostic)."""
    monkeypatch.setattr(_rs_bridge, "_rs", None)
    monkeypatch.setattr(_rs_bridge, "_python_engine_warned", True)
    for egraph_env, require_env in ((None, None), ("rust", None), (None, "1")):
        if egraph_env is None:
            monkeypatch.delenv("MARKAT_EGRAPH", raising=False)
        else:
            monkeypatch.setenv("MARKAT_EGRAPH", egraph_env)
        if require_env is None:
            monkeypatch.delenv("MARKAT_REQUIRE_RS", raising=False)
        else:
            monkeypatch.setenv("MARKAT_REQUIRE_RS", require_env)
        with pytest.raises(RuntimeError, match="markat._egraph_rs is not installed"):
            _rs_bridge.make_egraph()


def test_adapter_add_existing_node_without_meta() -> None:
    engine = _engine()
    first = engine.add(ENode("raw", ()))
    second = engine.add(ENode("raw", ()))
    assert second == first
    assert engine.num_nodes == 1


def test_adapter_extract_best_skips_self_loops_and_unresolved_children() -> None:
    engine = _engine()
    x = _leaf(engine, "x", (4,))
    self_loop = engine.add(ENode("f", (x,)), ClassMeta(shape=(4,)))
    engine.merge(x, self_loop)
    engine.rebuild()
    root = engine.find(x)
    # The class now contains `f(root)`, which is skipped as a self-loop.
    best = engine.extract_best(lambda enode, graph: 1.0, )
    assert best[root][1].op == "leaf"

    # A parent whose child root sorts after it is visited before its child is
    # resolved in the first relaxation pass.
    y = _leaf(engine, "y", (4,))
    parent = engine.add(ENode("g", (y,)), ClassMeta(shape=(4,)))
    child = engine.add(ENode("h", (y,)), ClassMeta(shape=(4,)))
    engine.add(ENode("i", (child,)), ClassMeta(shape=(4,)))
    engine.add(ENode("j", (child,)), ClassMeta(shape=(4,)))
    engine.add(ENode("k", (child,)), ClassMeta(shape=(4,)))
    survivor = engine.merge(y, child)
    assert survivor == child and survivor > parent
    engine.rebuild()
    # The parent is visited before its (higher-id) child root, so the first
    # relaxation pass skips it and a later pass resolves both.
    best = engine.extract_best(lambda enode, graph: 1.0, )
    assert best[engine.find(survivor)][1].op == "leaf"
    assert best[engine.find(parent)][0] == 2.0


def test_make_egraph_without_backend_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_rs_bridge, "_rs", None)
    monkeypatch.delenv("MARKAT_EGRAPH", raising=False)
    monkeypatch.delenv("MARKAT_REQUIRE_RS", raising=False)
    with pytest.raises(RuntimeError, match="markat._egraph_rs is not installed"):
        _rs_bridge.make_egraph()
