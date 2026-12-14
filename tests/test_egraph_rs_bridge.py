"""Adapter coverage for the optional Rust e-graph bridge.

The compiled extension is not installed in the coverage job, so this file
exercises :class:`markat.egraph._rs_bridge.EGraphEngine` against a structural
stand-in for the native module. The stand-in implements exactly the native
surface the adapter calls (``RustEGraph.add/find/merge/rebuild/num_nodes/
snapshot/saturate/saturate_step``) and delegates the algebra to the Python
reference engine, so every adapter path — metadata tagging, mirror maintenance,
native and generic saturation, and extraction — is measured without the
extension. The wheels CI job runs the same adapter against the real extension.
"""

from __future__ import annotations

import types
import warnings
from typing import Any

import pytest
import torch

from markat.egraph import _rs_bridge
from markat.egraph._rs_bridge import EGraphEngine
from markat.egraph.core import ClassMeta, EGraph, ENode, PatOp, PatVar, Pattern, RewriteRule
from markat.egraph.rules import build_standard_rules

RULES = build_standard_rules()
RULES_BY_NAME = {rule.name: rule for rule in RULES}


class _FakeRustEGraph:
    """Python stand-in with the exact method surface of the PyO3 class."""

    def __init__(self) -> None:
        self._graph = EGraph()

    @property
    def num_nodes(self) -> int:
        return self._graph.num_nodes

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
        return self._graph.add(ENode(op, tuple(args), tuple(attrs)), meta)

    def find(self, cid: int) -> int:
        return self._graph.find(cid)

    def slot_map(self, cid: int):
        result = self._graph.slot_map(cid)
        if result is None:
            return None
        base, layout = result
        return (base, layout.to_attrs())

    def merge(self, id1: int, id2: int) -> int:
        return self._graph.merge(id1, id2)

    def rebuild(self) -> None:
        self._graph.rebuild()

    def snapshot(self) -> list[tuple]:
        result = []
        for cid in self._graph.classes:
            root = self._graph.find(cid)
            if root != cid:
                continue
            ec = self._graph.classes[root]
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
        return [rule.name for rule in RULES]

    def saturate(self, names: list[str], max_iterations: int, node_limit: int) -> list[str]:
        return self._graph.saturate(
            [RULES_BY_NAME[name] for name in names if name in RULES_BY_NAME],
            max_iterations,
            node_limit,
        )

    def saturate_step(self, names: list[str], node_limit: int) -> list[str] | None:
        engine = self._graph
        rules = [RULES_BY_NAME[name] for name in names if name in RULES_BY_NAME]
        if engine.num_nodes >= node_limit:
            return None
        pending: list[tuple[int, int, str]] = []
        for rule in rules:
            for cid, subst in engine.ematch(rule.lhs):
                new_cid = rule.apply_fn(engine, cid, subst)
                if new_cid is not None and engine.find(new_cid) != engine.find(cid):
                    pending.append((cid, new_cid, rule.name))
                    if engine.num_nodes + len(pending) >= node_limit:
                        break
            if engine.num_nodes + len(pending) >= node_limit:
                break
        if not pending:
            return None
        any_merged = False
        triggered: list[str] = []
        for class1, class2, rule_name in pending:
            if engine.find(class1) != engine.find(class2):
                engine.merge(class1, class2)
                any_merged = True
                if rule_name not in triggered:
                    triggered.append(rule_name)
        engine.rebuild()
        return triggered if any_merged else None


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
    """Native ``extract_dag`` stand-in backed by the Python reference solver.

    The real extension runs the same algorithm in Rust; delegating to the
    reference here keeps the adapter test able to exercise its marshalling
    without the compiled module. The wheel job runs the adapter against the
    real extension.
    """
    from markat.egraph.extract import Island, Solution, _Node, solve_island

    nodes = tuple(
        _Node(
            owner=node_classes[index],
            cost=float(node_costs[index]),
            refs=tuple(node_refs[index]),
            children=tuple(node_children[index]),
            enode=ENode("fake", ()),
        )
        for index in range(len(node_classes))
    )
    nodes_of = tuple(
        tuple(index for index, node in enumerate(nodes) if node.owner == owner)
        for owner in range(num_classes)
    )
    indegree = [0] * num_classes
    for node in nodes:
        for child in node.refs:
            indegree[child] += 1
    island = Island(
        class_ids=tuple(range(num_classes)),
        nodes=nodes,
        nodes_of=nodes_of,
        roots=tuple(roots),
        shared=any(count > 1 for count in indegree),
    )
    solution: Solution = solve_island(island, max_exact_nodes, max_expansions)
    return (
        list(solution.selection),
        solution.mode,
        solution.exact,
        solution.total,
        solution.bound,
        solution.greedy_total,
        solution.expansions,
    )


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


def _state(engine) -> tuple:
    roots = sorted(cid for cid in engine.classes if engine.find(cid) == cid)
    return tuple(
        (
            cid,
            repr(engine.classes[cid].meta.shape),
            engine.classes[cid].meta.dtype,
            engine.classes[cid].meta.is_const,
            engine.classes[cid].meta.scalar_val,
            tuple(
                (node.op, repr(node.attrs), tuple(engine.find(arg) for arg in node.args))
                for node in engine.classes[cid].nodes
            ),
        )
        for cid in roots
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


def test_adapter_native_saturation_matches_reference() -> None:
    def build(engine) -> None:
        x = _leaf(engine, "x", (4, 8))
        two = _scalar(engine, 2.0)
        engine.add(ENode("div", (x, two)), ClassMeta(shape=(4, 8), dtype=torch.float32))

    reference = EGraph()
    build(reference)
    adapter = _engine()
    build(adapter)
    assert adapter.saturate(RULES, max_iterations=8, node_limit=2500) == reference.saturate(
        RULES, max_iterations=8, node_limit=2500
    )
    assert _state(adapter) == _state(reference)


def test_adapter_native_step_and_budget() -> None:
    engine = _engine()
    x = _leaf(engine, "x", (4,))
    inner = engine.add(ENode("neg", (x,)), ClassMeta(shape=(4,), dtype=torch.float32))
    engine.add(ENode("neg", (inner,)), ClassMeta(shape=(4,), dtype=torch.float32))
    assert engine.saturate_step(RULES, node_limit=2500) == ["double_neg"]
    assert engine.saturate_step(RULES, node_limit=2500) is None
    assert engine.saturate_step(RULES, node_limit=1) is None


def test_adapter_saturate_accepts_rule_names() -> None:
    """A rule-name list drives the native loop exactly like the objects."""

    def build(engine) -> None:
        x = _leaf(engine, "x", (4,))
        inner = engine.add(ENode("neg", (x,)), ClassMeta(shape=(4,), dtype=torch.float32))
        engine.add(ENode("neg", (inner,)), ClassMeta(shape=(4,), dtype=torch.float32))

    names = ["double_neg"]
    by_name = _engine()
    build(by_name)
    assert by_name.saturate(names, max_iterations=3) == ["double_neg"]
    by_object = _engine()
    build(by_object)
    assert by_object.saturate([RULES_BY_NAME["double_neg"]], max_iterations=3) == ["double_neg"]
    assert _state(by_name) == _state(by_object)

    stepping = _engine()
    build(stepping)
    assert stepping.saturate_step(names, node_limit=2500) == ["double_neg"]
    assert stepping.saturate_step(names, node_limit=2500) is None
    assert stepping.saturate_step(names, node_limit=1) is None


def test_adapter_saturate_names_match_objects_multi_rule() -> None:
    """Names vs objects over several rules: identical triggered order + state.

    Pins the production pass-runner contract (``standard_rule_names()`` into
    ``saturate``) against the object list it replaced, on a graph where
    ``double_neg`` and ``sub_zero`` both fire.
    """

    def build(engine) -> None:
        x = _leaf(engine, "x", (4,))
        zero = _scalar(engine, 0.0)
        inner = engine.add(ENode("neg", (x,)), ClassMeta(shape=(4,), dtype=torch.float32))
        engine.add(ENode("neg", (inner,)), ClassMeta(shape=(4,), dtype=torch.float32))
        engine.add(ENode("sub", (x, zero)), ClassMeta(shape=(4,), dtype=torch.float32))

    names = ["double_neg", "sub_zero"]
    by_name = _engine()
    build(by_name)
    by_object = _engine()
    build(by_object)
    assert by_name.saturate(names, max_iterations=3) == by_object.saturate(
        [RULES_BY_NAME[name] for name in names], max_iterations=3
    ) == ["double_neg", "sub_zero"]
    assert _state(by_name) == _state(by_object)


def test_adapter_saturate_unknown_rule_name_is_inert() -> None:
    """An unknown native name matches nothing, as in the Rust loop."""
    engine = _engine()
    x = _leaf(engine, "x", (4,))
    engine.add(ENode("neg", (x,)), ClassMeta(shape=(4,), dtype=torch.float32))
    assert engine.saturate(["no_such_rule"], max_iterations=3) == []
    assert engine.saturate_step(["no_such_rule"], node_limit=2500) is None


def test_adapter_saturate_rejects_mixed_rule_lists() -> None:
    engine = _engine()
    _leaf(engine, "x", (4,))
    mixed = ["double_neg", RULES_BY_NAME["double_neg"]]
    with pytest.raises(TypeError, match="all rule objects or all rule-name strings"):
        engine.saturate(mixed, max_iterations=3)
    with pytest.raises(TypeError, match="all rule objects or all rule-name strings"):
        engine.saturate_step(mixed, node_limit=2500)


def test_standard_rule_names_matches_python_names_under_both_envs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("MARKAT_SLOT_ALGEBRA", raising=False)
    enabled = _rs_bridge.standard_rule_names(backend=_fake_module())
    assert enabled == [rule.name for rule in build_standard_rules()]
    assert len(enabled) == 70

    monkeypatch.setenv("MARKAT_SLOT_ALGEBRA", "0")
    disabled = _rs_bridge.standard_rule_names(backend=_fake_module())
    assert disabled == [rule.name for rule in build_standard_rules()]
    assert len(enabled) - len(disabled) == 25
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


def test_adapter_generic_rule_path_matches_reference() -> None:
    def build(engine) -> None:
        x = _leaf(engine, "x", (4, 8))
        engine.add(ENode("neg", (x,)), ClassMeta(shape=(4, 8), dtype=torch.float32))

    def apply(graph, cid: int, subst: dict[str, int]) -> int:
        return graph.add(ENode("mystery", ()), graph.classes[cid].meta)

    rule = RewriteRule("mystery_rule", PatOp("neg", (PatVar("x"),)), apply)
    reference = EGraph()
    build(reference)
    adapter = _engine()
    build(adapter)
    assert adapter.saturate([rule], max_iterations=3) == reference.saturate(
        [rule], max_iterations=3
    )
    assert _state(adapter) == _state(reference)

    stepping = _engine()
    build(stepping)
    assert stepping.saturate_step([rule], node_limit=2500) == ["mystery_rule"]
    assert stepping.saturate_step([rule], node_limit=2500) is None
    assert stepping.saturate_step([rule], node_limit=1) is None


def test_adapter_generic_rule_without_pending_merges() -> None:
    """A rule that returns the matched class itself enqueues nothing."""

    def apply(graph, cid: int, subst: dict[str, int]) -> int:
        return cid

    rule = RewriteRule("noop_rule", PatOp("neg", (PatVar("x"),)), apply)
    engine = _engine()
    x = _leaf(engine, "x", (4,))
    engine.add(ENode("neg", (x,)), ClassMeta(shape=(4,)))
    assert engine.saturate([rule], max_iterations=3) == []
    assert engine.saturate_step([rule], node_limit=2500) is None


def test_adapter_saturate_node_limit_counts_no_iterations() -> None:
    """MKT-1341: a budget-exhausted ``saturate`` enters zero counted passes."""
    engine = _engine()
    x = _leaf(engine, "x", (4,))
    engine.add(ENode("neg", (x,)), ClassMeta(shape=(4,)))
    assert engine.saturate(RULES, max_iterations=8, node_limit=1) == []
    assert engine.saturation_iterations == 0

    def apply(graph, cid: int, subst: dict[str, int]) -> int:
        return graph.add(ENode("mystery", ()), graph.classes[cid].meta)

    rule = RewriteRule("mystery_rule", PatOp("neg", (PatVar("x"),)), apply)
    generic = _engine()
    gx = _leaf(generic, "x", (4,))
    generic.add(ENode("neg", (gx,)), ClassMeta(shape=(4,)))
    assert generic.saturate([rule], max_iterations=3, node_limit=1) == []
    assert generic.saturation_iterations == 0


def test_adapter_ematch_shapes() -> None:
    engine = _engine()
    x = _leaf(engine, "x", (4,))
    neg = engine.add(ENode("neg", (x,)), ClassMeta(shape=(4,)))
    matches = engine.ematch(PatOp("neg", (PatVar("x"),)))
    assert any(cid == engine.find(neg) and subst["x"] == engine.find(x) for cid, subst in matches)
    assert engine.ematch(PatVar("x"))
    assert engine.ematch(Pattern()) == []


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


def test_adapter_ematch_backbinding_and_failed_child() -> None:
    engine = _engine()
    a = _leaf(engine, "a", (4,))
    b = _leaf(engine, "b", (4,))
    engine.add(ENode("add", (a, b)), ClassMeta(shape=(4,)))
    # Repeated variable: x is bound to `a` and cannot match `b`.
    assert engine.ematch(PatOp("add", (PatVar("x"), PatVar("x")))) == []
    # The first child of the matmul is a leaf, so the nested mul child fails.
    engine.add(ENode("matmul", (b, a)), ClassMeta(shape=(4,)))
    nested = PatOp("matmul", (PatOp("mul", (PatVar("x"), PatVar("y"))), PatVar("z")))
    assert engine.ematch(nested) == []


def test_adapter_generic_budget_breaks_pending_collection() -> None:
    def grow(graph, cid: int, subst: dict[str, int]) -> int:
        return graph.add(ENode("mystery", ()), None)

    rule = RewriteRule("grow", PatOp("neg", (PatVar("x"),)), grow)
    engine = _engine()
    x = _leaf(engine, "x", (4,))
    engine.add(ENode("neg", (x,)), ClassMeta(shape=(4,)))
    assert engine.num_nodes == 2
    # 2 nodes + 1 pending reaches the limit during collection.
    assert engine.saturate_step([rule], node_limit=3) == ["grow"]
    assert engine.saturate([rule], max_iterations=0) == []


def test_adapter_generic_repeated_pending_pairs() -> None:
    """A duplicate pending pair merges once and is a no-op afterwards."""
    rule = RewriteRule(
        "pick_x", PatOp("add", (PatVar("x"), PatVar("y"))), lambda graph, cid, subst: subst["x"]
    )
    engine = _engine()
    a = _leaf(engine, "a", (4,))
    b = _leaf(engine, "b", (4,))
    c = _leaf(engine, "c", (4,))
    first = engine.add(ENode("add", (a, b)), ClassMeta(shape=(4,)))
    second = engine.add(ENode("add", (a, c)), ClassMeta(shape=(4,)))
    engine.merge(first, second)
    engine.rebuild()
    assert engine.saturate([rule], max_iterations=3) == ["pick_x"]


def test_adapter_generic_all_pending_pairs_become_noops() -> None:
    """A rule that pre-merges its own pending pair leaves nothing to merge."""
    engine = _engine()
    a = _leaf(engine, "a", (4,))
    b = _leaf(engine, "b", (4,))
    c = _leaf(engine, "c", (4,))
    first = engine.add(ENode("add", (a, b)), ClassMeta(shape=(4,)))
    engine.add(ENode("add", (b, c)), ClassMeta(shape=(4,)))
    merged: dict[str, tuple[int, int]] = {}

    def apply(graph, cid: int, subst: dict[str, int]) -> int:
        if "pair" not in merged:
            merged["pair"] = (cid, subst["x"])
            return subst["x"]
        graph.merge(*merged["pair"])
        return cid

    rule = RewriteRule(
        "side_effect", PatOp("add", (PatVar("x"), PatVar("y"))), apply
    )
    assert engine.saturate([rule], max_iterations=3) == []
    assert engine.find(merged["pair"][0]) == engine.find(a)
    assert engine.saturate_step([rule], node_limit=2500) is None


def test_adapter_generic_rule_with_changed_standard_pattern() -> None:
    """A same-name rule with a different pattern stays on the generic path."""
    engine = _engine()
    x = _leaf(engine, "x", (4,))
    neg = engine.add(ENode("neg", (x,)), ClassMeta(shape=(4,)))
    rule = RewriteRule(
        "double_neg",
        PatOp("neg", (PatVar("x"),)),
        lambda graph, cid, subst: graph.add(ENode("mystery", ()), graph.classes[cid].meta),
    )
    assert engine.saturate([rule], max_iterations=3) == ["double_neg"]
    assert any(node.op == "mystery" for node in engine.classes[engine.find(neg)].nodes)


def test_adapter_custom_apply_fn_under_a_standard_name_uses_the_python_loop() -> None:
    """Eligibility must include ``apply_fn``, not just name and pattern.

    A caller can reuse a standard rule's name and left-hand side while supplying
    a different implementation. The native loop would silently run the built-in
    rule, so such a rule must take the Python-driven path and execute its own
    ``apply_fn``.
    """
    engine = _engine()
    x = _leaf(engine, "x", (4,))
    inner = engine.add(ENode("neg", (x,)), ClassMeta(shape=(4,)))
    outer = engine.add(ENode("neg", (inner,)), ClassMeta(shape=(4,)))
    called: list[int] = []

    def apply(graph, cid: int, subst: dict[str, int]) -> int:
        called.append(cid)
        return graph.add(ENode("mystery", ()), graph.classes[cid].meta)

    rule = RewriteRule("double_neg", RULES_BY_NAME["double_neg"].lhs, apply)
    assert engine.saturate([rule], max_iterations=3) == ["double_neg"]
    assert called
    assert any(node.op == "mystery" for node in engine.classes[engine.find(outer)].nodes)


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


def test_adapter_generic_multiple_pairs_same_rule() -> None:
    """Two distinct pairs from one rule both merge; the rule is recorded once."""
    rule = RewriteRule(
        "pick_x", PatOp("add", (PatVar("x"), PatVar("y"))), lambda graph, cid, subst: subst["x"]
    )
    engine = _engine()
    a = _leaf(engine, "a", (4,))
    b = _leaf(engine, "b", (4,))
    c = _leaf(engine, "c", (4,))
    d = _leaf(engine, "d", (4,))
    first = engine.add(ENode("add", (a, b)), ClassMeta(shape=(4,)))
    second = engine.add(ENode("add", (c, d)), ClassMeta(shape=(4,)))
    assert engine.saturate([rule], max_iterations=3) == ["pick_x"]
    assert engine.find(first) == engine.find(a)
    assert engine.find(second) == engine.find(c)

    stepping = _engine()
    sa = _leaf(stepping, "a", (4,))
    sb = _leaf(stepping, "b", (4,))
    sc = _leaf(stepping, "c", (4,))
    sd = _leaf(stepping, "d", (4,))
    stepping.add(ENode("add", (sa, sb)), ClassMeta(shape=(4,)))
    stepping.add(ENode("add", (sc, sd)), ClassMeta(shape=(4,)))
    assert stepping.saturate_step([rule], node_limit=2500) == ["pick_x"]
