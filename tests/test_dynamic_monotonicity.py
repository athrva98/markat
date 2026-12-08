"""Interval-aware e-graph rewrite acceptance for declared dynamic axes."""

from __future__ import annotations

import torch
import torch.fx as fx
import torch.nn as nn
from torch.export import Dim

from markat.config import AlgebraicConfig, HardwareProfile
from markat.egraph.core import ClassMeta, EGraph, ENode
from markat.egraph.pass_runner import (
    _binding_key,
    _collect_dim_bounds,
    _fixed_selection_cost,
    _rewrite_is_cost_monotone,
    _sample_binding_keys,
    _sample_bindings,
    run_egraph_simplification,
)


def _bound_costs(values: dict[int, float]) -> dict[tuple[tuple[str, int], ...], float]:
    return {_binding_key({"batch": size}): cost for size, cost in values.items()}


def test_monotone_gate_rejects_improvement_at_typical_but_regression_at_max() -> None:
    bounds = {"batch": (1, 4, 8)}
    pre = _bound_costs({1: 100.0, 4: 100.0, 8: 200.0})
    post = _bound_costs({1: 90.0, 4: 90.0, 8: 210.0})

    assert _rewrite_is_cost_monotone(pre, post, bounds) is False


def test_monotone_gate_rejects_regression_at_min() -> None:
    bounds = {"batch": (1, 4, 8)}
    pre = _bound_costs({1: 100.0, 4: 100.0, 8: 200.0})
    post = _bound_costs({1: 110.0, 4: 90.0, 8: 180.0})

    assert _rewrite_is_cost_monotone(pre, post, bounds) is False


def test_monotone_gate_accepts_improvement_at_every_sample() -> None:
    bounds = {"batch": (1, 4, 8)}
    pre = _bound_costs({1: 100.0, 4: 100.0, 8: 200.0})
    post = _bound_costs({1: 90.0, 4: 90.0, 8: 180.0})

    assert _rewrite_is_cost_monotone(pre, post, bounds) is True


def test_monotone_gate_requires_strict_typical_improvement() -> None:
    bounds = {"batch": (1, 4, 8)}
    pre = _bound_costs({1: 100.0, 4: 100.0, 8: 200.0})
    post = _bound_costs({1: 90.0, 4: 100.0, 8: 180.0})

    assert _rewrite_is_cost_monotone(pre, post, bounds) is False


def test_monotone_gate_handles_empty_bounds_and_missing_typical() -> None:
    assert _rewrite_is_cost_monotone({(): 10.0}, {(): 9.0}, {}) is True
    assert _rewrite_is_cost_monotone({(): 10.0}, {(): 10.0}, {}) is False
    # Missing the typical sample is a rejection, never an accidental accept.
    assert (
        _rewrite_is_cost_monotone(
            _bound_costs({1: 10.0}),
            _bound_costs({1: 9.0}),
            {"batch": (1, 4, 8)},
        )
        is False
    )


def test_fixed_selection_cost_prices_the_spliced_artifact_at_endpoints() -> None:
    eg = EGraph()
    post_leaf = eg.add(
        ENode("leaf", (), ("post_leaf",)),
        ClassMeta(shape=(4,), dtype=torch.float32),
    )
    cheap_typical = eg.add(
        ENode("cheap_typical", (post_leaf,)),
        ClassMeta(shape=(4,), dtype=torch.float32),
    )
    cheap_endpoint = eg.add(
        ENode("cheap_endpoint", (post_leaf,)),
        ClassMeta(shape=(4,), dtype=torch.float32),
    )
    post_root = eg.merge(cheap_typical, cheap_endpoint)

    pre_leaf = eg.add(
        ENode("leaf", (), ("pre_leaf",)),
        ClassMeta(shape=(4,), dtype=torch.float32),
    )
    pre_root = eg.add(
        ENode("pre", (pre_leaf,)),
        ClassMeta(shape=(4,), dtype=torch.float32),
    )
    uniform_root = eg.add(
        ENode("uniform", (pre_leaf,)),
        ClassMeta(shape=(4,), dtype=torch.float32),
    )
    left = eg.add(
        ENode("left", (post_leaf,)),
        ClassMeta(shape=(4,), dtype=torch.float32),
    )
    right = eg.add(
        ENode("right", (post_leaf,)),
        ClassMeta(shape=(4,), dtype=torch.float32),
    )
    diamond_root = eg.add(
        ENode("diamond", (left, right)),
        ClassMeta(shape=(4,), dtype=torch.float32),
    )

    costs_by_binding = {
        1: {
            "cheap_typical": 1.0,
            "cheap_endpoint": 10.0,
            "pre": 50.0,
            "uniform": 10.0,
            "left": 2.0,
            "right": 3.0,
            "diamond": 0.0,
        },
        4: {
            "cheap_typical": 1.0,
            "cheap_endpoint": 10.0,
            "pre": 50.0,
            "uniform": 10.0,
            "left": 2.0,
            "right": 3.0,
            "diamond": 0.0,
        },
        8: {
            "cheap_typical": 100.0,
            "cheap_endpoint": 10.0,
            "pre": 50.0,
            "uniform": 10.0,
            "left": 2.0,
            "right": 3.0,
            "diamond": 0.0,
        },
    }

    def cost_at(binding: int):
        costs = costs_by_binding[binding]

        def cost_fn(enode: ENode, graph: EGraph) -> float:
            return costs.get(enode.op, 0.0)

        return cost_fn

    # The typical-optimal and endpoint-optimal selections differ.
    typical_selection = eg.extract_best(cost_at(4), budget_seconds=1.0)
    endpoint_selection = eg.extract_best(cost_at(8), budget_seconds=1.0)
    assert typical_selection[eg.find(post_root)][1].op == "cheap_typical"
    assert endpoint_selection[eg.find(post_root)][1].op == "cheap_endpoint"

    pre_costs = {
        _binding_key({"batch": size}): _fixed_selection_cost(
            typical_selection, [pre_root], cost_at(size), eg
        )
        for size in (1, 4, 8)
    }
    # Price the artifact that would actually be spliced: cheap_typical.
    post_costs = {
        _binding_key({"batch": size}): _fixed_selection_cost(
            typical_selection, [post_root], cost_at(size), eg
        )
        for size in (1, 4, 8)
    }
    assert post_costs[_binding_key({"batch": 4})] == 1.0
    assert post_costs[_binding_key({"batch": 8})] == 100.0

    # A shared child is priced once (memoized), and a class missing from the
    # selection contributes nothing.
    assert (
        _fixed_selection_cost(typical_selection, [diamond_root], cost_at(4), eg)
        == 5.0
    )
    assert _fixed_selection_cost({}, [post_root], cost_at(4), eg) == 0.0

    # Per-sample-optimal selection would choose cheap_endpoint at max (10) and
    # accept; the fixed spliced artifact regresses and the gate must reject.
    assert (
        _rewrite_is_cost_monotone(
            pre_costs, post_costs, {"batch": (1, 4, 8)}
        )
        is False
    )

    # A typical selection with no endpoint regression is accepted by the same
    # fixed-selection gate.
    uniform_costs = {
        _binding_key({"batch": size}): _fixed_selection_cost(
            typical_selection, [uniform_root], cost_at(size), eg
        )
        for size in (1, 4, 8)
    }
    assert uniform_costs[_binding_key({"batch": 8})] == 10.0
    assert (
        _rewrite_is_cost_monotone(
            pre_costs, uniform_costs, {"batch": (1, 4, 8)}
        )
        is True
    )


def test_collect_dim_bounds_ignores_missing_metadata_sources() -> None:
    class _FakeNode:
        meta = None

    class _FakeGraph:
        nodes = [_FakeNode()]

    class _FakeGM:
        meta = None
        graph = _FakeGraph()

    assert _collect_dim_bounds(_FakeGM()) == {}


def test_sample_bindings_handles_unbounded_endpoints() -> None:
    samples = _sample_bindings({"seq": (4, 6, None)})
    assert [sample["seq"] for _, sample in samples] == [6, 4]


def test_sample_bindings_full_product_under_cap() -> None:
    samples = _sample_bindings({"a": (1, 2, 4), "b": (2, 4, 6)}, cap=64)
    assert len(samples) == 9
    assert _binding_key({"a": 2, "b": 4}) in [key for key, _ in samples]


def test_sample_bindings_falls_back_to_one_symbol_endpoints_beyond_cap() -> None:
    bounds = {f"s{index}": (1, 4, 8) for index in range(7)}
    samples = _sample_bindings(bounds)
    keys = [key for key, _ in samples]

    assert len(samples) == 1 + 2 * len(bounds)
    assert keys[0] == _binding_key({name: 4 for name in bounds})
    assert len(keys) == len(set(keys))
    assert _binding_key({"s0": 1, **{name: 4 for name in bounds if name != "s0"}}) in keys
    assert _binding_key({"s0": 8, **{name: 4 for name in bounds if name != "s0"}}) in keys


def test_collect_dim_bounds_merges_graph_and_node_metadata() -> None:
    gm = fx.symbolic_trace(_Branch().eval())
    gm.meta["markat_dim_bounds"] = {"a": (1, 2, 4)}
    placeholder = next(node for node in gm.graph.nodes if node.op == "placeholder")
    placeholder.meta["markat_dim_bounds"] = {"b": (2, 3, 8)}
    functional = [node for node in gm.graph.nodes if node.op == "call_function"]
    functional[0].meta["markat_dim_bounds"] = {"a": (0, 5, 6)}

    bounds = _collect_dim_bounds(gm)
    assert bounds["a"] == (0, 2, 6)
    assert bounds["b"] == (2, 3, 8)


class _Branch(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("w1", torch.randn(8, 16))
        self.register_buffer("w2", torch.randn(8, 16))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.matmul(self.w1) + x.mm(self.w2)


def test_dynamic_egraph_rewrite_applies_and_preserves_bounds() -> None:
    torch.manual_seed(140)
    model = _Branch().eval()
    example = torch.randn(4, 8)
    gm = fx.symbolic_trace(model)

    events = run_egraph_simplification(
        gm,
        config=AlgebraicConfig(enabled=True),
        hardware=HardwareProfile(),
        example_inputs=(example,),
        dynamic_shapes={"x": {0: Dim("batch", min=1, max=8)}},
    )

    assert events
    assert sum(1 for module in gm.modules() if type(module) is nn.Linear) == 1
    assert gm.meta["markat_dim_bounds"] == {"batch": (1, 4, 8)}
    placeholder = next(node for node in gm.graph.nodes if node.op == "placeholder")
    assert placeholder.meta["markat_shape"][0].name == "batch"

    with torch.no_grad():
        for batch_size in (1, 4, 8):
            x = torch.randn(batch_size, 8)
            assert torch.allclose(gm(x), model(x), atol=1e-5)


def test_dynamic_egraph_rejects_when_gate_regresses(monkeypatch) -> None:
    import markat.egraph.pass_runner as pass_runner

    model = _Branch().eval()
    example = torch.randn(4, 8)
    gm = fx.symbolic_trace(model)
    monkeypatch.setattr(
        pass_runner, "_rewrite_is_cost_monotone", lambda *_args, **_kwargs: False
    )

    events = run_egraph_simplification(
        gm,
        config=AlgebraicConfig(enabled=True),
        hardware=HardwareProfile(),
        example_inputs=(example,),
        dynamic_shapes={"x": {0: Dim("batch", min=1, max=8)}},
    )

    assert events == []
    assert any(
        node.op == "call_method" and node.target in ("matmul", "mm")
        for node in gm.graph.nodes
    )
