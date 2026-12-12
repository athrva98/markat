"""Tests for E-graph lifting, cost estimation, extraction, and Linear resynthesis."""

from __future__ import annotations

import operator
from typing import Any

import pytest
import torch
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F

import markat.egraph.pass_runner as pass_runner_module
from markat.config import AlgebraicConfig, HardwareProfile
from markat.cost_model import RooflineCostModel
from markat.egraph.core import ClassMeta, EGraph, ENode, PatOp, PatVar, RewriteRule
from markat.egraph.pass_runner import (
    _cleanup_unused_submodules_and_buffers,
    _layout_steps,
    _make_enode_cost_fn,
    _rewrite_is_cost_monotone,
    resynthesize_linear_modules,
    run_egraph_simplification,
)
from markat.egraph.slots import Layout
from markat.frontend.metadata import propagate_metadata


@torch.fx.wrap
def matmul(a: Any, b: Any) -> Any:
    """Free helper kept as a ``call_function`` target by ``torch.fx.wrap``.

    Its name deliberately collides with the registered ``matmul`` method: the
    lift path must match call_function targets by identity, never by name.
    """
    return a @ b


@torch.fx.wrap
def view(x: Any, shape: Any) -> Any:
    """Same as :func:`matmul`, colliding with the registered ``view`` method."""
    return x.reshape(shape)


class _AlgebraicOps(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.w = nn.Parameter(torch.randn(8, 16))
        self.register_buffer("wt", torch.randn(16, 8))
        self.bias = nn.Parameter(torch.randn(16))

    def forward(
        self, x: torch.Tensor, y: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        a = x + y
        s = x - y
        m = x * 2.0
        d = x / 4.0
        n = -x
        mm = torch.matmul(x, self.w)
        mm3 = torch.mm(x, self.w)
        lin2 = F.linear(x, self.wt)
        lin3 = F.linear(x, self.wt, self.bias)
        t1 = x.t()
        t2 = x.transpose(0, 1)
        p = x.permute(1, 0)
        r = x.reshape(8, 4)
        c = x.contiguous()
        b3 = torch.bmm(x.reshape(1, 2, 16), x.reshape(1, 2, 16).transpose(1, 2))
        # Dynamic shape argument cannot be lifted and must become an opaque leaf.
        v = torch.reshape(x, (x.size(0), -1))
        return a, s, m, d, n, mm, mm3, lin2, lin3, t1, t2, p, r, c, b3, v


def test_egraph_lifting_covers_all_algebraic_ops() -> None:
    torch.manual_seed(90)
    model = _AlgebraicOps().eval()
    x = torch.randn(4, 8)
    y = torch.randn(4, 8)
    gm = fx.symbolic_trace(model)
    with torch.no_grad():
        ref = gm(x, y)

    events = run_egraph_simplification(
        gm,
        config=AlgebraicConfig(enabled=True),
        hardware=HardwareProfile(),
        example_inputs=(x, y),
    )
    assert isinstance(events, list)
    with torch.no_grad():
        out = gm(x, y)
    assert isinstance(out, tuple) and len(out) == len(ref)
    for ref_t, out_t in zip(ref, out):
        assert torch.allclose(ref_t, out_t, atol=1e-5)


def test_egraph_disabled_is_a_noop() -> None:
    model = nn.Linear(8, 8).eval()
    gm = fx.symbolic_trace(model)
    assert (
        run_egraph_simplification(
            gm,
            config=AlgebraicConfig(enabled=False),
            hardware=HardwareProfile(),
        )
        == []
    )


class _MethodSpellings(nn.Module):
    """One lifted island per registered ``call_method`` spelling under test."""

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("w1", torch.randn(8, 16))
        self.register_buffer("w2", torch.randn(8, 16))
        self.register_buffer("wb", torch.randn(2, 8, 16))

    def forward(
        self, x: torch.Tensor, x3: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        # x.matmul/x.mm lift as "matmul" e-classes and merge into x @ (w1 + w2).
        merged = x.matmul(self.w1) + x.mm(self.w2)
        # x.bmm lifts as "matmul" too and must be re-emitted as torch.matmul.
        batched = x3.bmm(self.wb)
        # x.view lifts as "reshape" in both spellings; the chain collapses to x.
        view_chain = x.view((2, 16)).view(4, 8)
        # A non-collapsing view survives as a canonical torch.reshape node.
        flattened = x3.view(4, 16)
        return merged, batched, view_chain, flattened


def test_method_spellings_lift_and_rewrite() -> None:
    torch.manual_seed(94)
    model = _MethodSpellings().eval()
    x = torch.randn(4, 8)
    x3 = torch.randn(2, 4, 8)
    gm = fx.symbolic_trace(model)
    with torch.no_grad():
        ref = gm(x, x3)

    events = run_egraph_simplification(
        gm,
        config=AlgebraicConfig(enabled=True),
        hardware=HardwareProfile(),
        example_inputs=(x, x3),
    )
    # The rewrite only happens because every method node was lifted.
    assert isinstance(events, list) and events
    method_targets = {"matmul", "mm", "bmm", "view"}
    assert not any(
        n.op == "call_method" and n.target in method_targets for n in gm.graph.nodes
    )
    # The lifted x.bmm came back in canonical torch.matmul call_function form...
    canonical_mm = [
        n for n in gm.graph.nodes if n.op == "call_function" and n.target is torch.matmul
    ]
    assert len(canonical_mm) == 1
    # ...and the lifted x.view in canonical torch.reshape form.
    canonical_reshape = [
        n
        for n in gm.graph.nodes
        if n.op == "call_function" and n.target is torch.reshape
    ]
    assert len(canonical_reshape) == 1
    # The merged x.matmul + x.mm pair resynthesized into one nn.Linear.
    assert sum(1 for mod in gm.modules() if type(mod) is nn.Linear) == 1

    with torch.no_grad():
        out = gm(x, x3)
    assert isinstance(out, tuple) and len(out) == len(ref)
    for ref_t, out_t in zip(ref, out):
        assert torch.allclose(ref_t, out_t, atol=1e-5)


class _CollisionIsland(nn.Module):
    """A liftable island that splices, next to name-colliding free functions."""

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("w1", torch.randn(8, 16))
        self.register_buffer("w2", torch.randn(8, 16))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        merged = x.matmul(self.w1) + x.mm(self.w2)
        return merged, matmul(x, self.w1), view(x, (2, 16))


def test_wrapped_free_function_collisions_stay_opaque() -> None:
    torch.manual_seed(95)
    model = _CollisionIsland().eval()
    x = torch.randn(4, 8)
    gm = fx.symbolic_trace(model)
    with torch.no_grad():
        ref = gm(x)

    events = run_egraph_simplification(
        gm,
        config=AlgebraicConfig(enabled=True),
        hardware=HardwareProfile(),
        example_inputs=(x,),
    )
    # The island (x.matmul + x.mm) was lifted and rewritten...
    assert isinstance(events, list) and events
    assert not any(
        n.op == "call_method" and n.target in ("matmul", "mm") for n in gm.graph.nodes
    )
    # ...while the fx-wrapped free functions stayed untouched call_function
    # nodes bound to their original targets: the registry matches call_function
    # targets by identity, so a colliding __name__ must never lift them.
    function_targets = [n.target for n in gm.graph.nodes if n.op == "call_function"]
    assert any(t is matmul for t in function_targets)
    assert any(t is view for t in function_targets)

    with torch.no_grad():
        out = gm(x)
    assert isinstance(out, tuple) and len(out) == len(ref)
    for ref_t, out_t in zip(ref, out):
        assert torch.allclose(ref_t, out_t, atol=1e-5)


class _BoundaryOps(nn.Module):
    """Registered method spellings that must stay opaque at the guard boundaries."""

    def forward(
        self, x: torch.Tensor, y: torch.Tensor, sq: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        trigger = -(-x)  # lifts and splices, so opacity is tested under rewriting
        dyn = y.view(y.size(0), -1)  # symbolic dim argument: not an int
        tdim = sq.transpose(0, sq.size(0))  # symbolic dim argument: not an int
        return trigger, dyn, tdim


def test_boundary_method_calls_stay_opaque_under_splicing() -> None:
    torch.manual_seed(96)
    x = torch.randn(4, 8)
    y = torch.randn(2, 16)
    sq = torch.randn(1, 1)
    gm = fx.symbolic_trace(_BoundaryOps())
    with torch.no_grad():
        ref = gm(x, y, sq)

    events = run_egraph_simplification(
        gm,
        config=AlgebraicConfig(enabled=True),
        hardware=HardwareProfile(),
        example_inputs=(x, y, sq),
    )
    # double_neg rewrote the island, so the lift path definitely ran...
    assert isinstance(events, list) and events
    # ...yet the boundary calls stayed opaque in their original traced form.
    boundary = [
        n
        for n in gm.graph.nodes
        if n.op == "call_method" and n.target in ("view", "transpose")
    ]
    assert sorted((n.target, len(n.args)) for n in boundary) == [
        ("transpose", 3),
        ("view", 3),
    ]

    with torch.no_grad():
        out = gm(x, y, sq)
    assert isinstance(out, tuple) and len(out) == len(ref)
    for ref_t, out_t in zip(ref, out):
        assert torch.allclose(ref_t, out_t, atol=1e-5)


class _CostOnlyIsland(nn.Module):
    """Cost-only registered ops (clone/getitem) next to a liftable island."""

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        trigger = -(-x)  # lifts and splices, so opacity is tested under rewriting
        cloned = x.clone()  # cost-only descriptor: must stay opaque
        item = cloned[0]  # operator.getitem: cost-only descriptor
        return trigger, cloned, item


def test_cost_only_registered_ops_stay_opaque_under_splicing() -> None:
    torch.manual_seed(97)
    x = torch.randn(4, 8)
    gm = fx.symbolic_trace(_CostOnlyIsland())
    with torch.no_grad():
        ref = gm(x)

    events = run_egraph_simplification(
        gm,
        config=AlgebraicConfig(enabled=True),
        hardware=HardwareProfile(),
        example_inputs=(x,),
    )
    # The -(-x) island lifted and spliced, so the lift path definitely ran...
    assert isinstance(events, list) and events
    # ...yet the cost-only registered ops kept their original call forms:
    # liftable=False descriptors must never enter the e-graph.
    assert any(n.op == "call_method" and n.target == "clone" for n in gm.graph.nodes)
    assert any(
        n.op == "call_function" and n.target is operator.getitem
        for n in gm.graph.nodes
    )

    with torch.no_grad():
        out = gm(x)
    assert isinstance(out, tuple) and len(out) == len(ref)
    for ref_t, out_t in zip(ref, out):
        assert torch.allclose(ref_t, out_t, atol=1e-5)


def test_enode_cost_function_branches() -> None:
    cost_fn = _make_enode_cost_fn(RooflineCostModel())
    eg = EGraph()

    def leaf(shape: tuple[int, ...], const: bool = False) -> int:
        return eg.add(
            ENode("leaf", (), (f"l{len(eg.classes)}",)),
            ClassMeta(shape=shape, dtype=torch.float32, is_const=const),
        )

    x = leaf((4, 8))
    w = leaf((8, 16), const=True)
    bias = leaf((16,), const=True)

    assert cost_fn(ENode("leaf", (), ("x",)), eg) == 0.0
    assert cost_fn(ENode("scalar", (), (1.0,)), eg) == 0.0
    # Constant-only ops are folded at compile time.
    const_mm = ENode("matmul", (w, w))
    assert cost_fn(const_mm, eg) == 1e-7

    assert cost_fn(ENode("matmul", (x, w)), eg) > 0.0
    assert cost_fn(ENode("add", (x, bias)), eg) > 0.0  # bias-add is a real op
    assert cost_fn(ENode("add", (x, x)), eg) > 0.0
    assert cost_fn(ENode("sub", (x, x)), eg) > 0.0
    assert cost_fn(ENode("neg", (x,)), eg) > 0.0
    assert cost_fn(ENode("transpose", (x,), (0, 1)), eg) > 0.0
    assert cost_fn(ENode("contiguous", (x,)), eg) > 0.0
    assert cost_fn(ENode("unknown", (x,)), eg) > 0.0


def test_enode_cost_is_hardware_independent_work_units() -> None:
    slow = _make_enode_cost_fn(
        RooflineCostModel(
            HardwareProfile(
                name="slow",
                peak_tflops_fp32=0.01,
                memory_bandwidth_gbps=1.0,
                kernel_launch_overhead_us=500.0,
            )
        )
    )
    fast = _make_enode_cost_fn(
        RooflineCostModel(
            HardwareProfile(
                name="fast",
                peak_tflops_fp32=1000.0,
                memory_bandwidth_gbps=5000.0,
                kernel_launch_overhead_us=0.01,
            )
        )
    )

    eg = EGraph()

    def leaf(shape: tuple[int, ...]) -> int:
        return eg.add(
            ENode("leaf", (), (f"l{len(eg.classes)}",)),
            ClassMeta(shape=shape, dtype=torch.float32),
        )

    x = leaf((4, 8))
    w = leaf((8, 16))
    matmul = ENode("matmul", (x, w))
    transpose = ENode("transpose", (x,), (0, 1))

    assert slow(matmul, eg) == fast(matmul, eg)
    assert slow(transpose, eg) == fast(transpose, eg)
    # Work units scale with the contraction: a real matmul costs more than a
    # metadata-only layout op on the same input.
    assert slow(matmul, eg) > slow(transpose, eg)


def test_layout_enode_cost_is_priced_by_its_realised_steps() -> None:
    """A ``layout`` node is realised as reshape/permute steps; price all of them.

    The splice gate compares the pre and post selection cost, so a layout node
    priced at ``len(steps) * tiebreak`` could approve a rewrite that emits more
    work than the raw ops it replaces. Every step must cost what the raw op
    e-node it materialises costs.
    """
    cost_fn = _make_enode_cost_fn(RooflineCostModel())
    eg = EGraph()
    x = eg.add(
        ENode("leaf", (), ("x",)),
        ClassMeta(shape=(4, 3), dtype=torch.float32),
    )
    split = Layout.identity((4, 3)).unflatten(0, (2, 2))
    assert split is not None
    shifted = split.permute((2, 0, 1))
    assert shifted is not None
    layout = shifted.unsqueeze(0)
    assert layout is not None
    assert layout.shape == (1, 3, 2, 2)
    steps = _layout_steps(layout)
    assert len(steps) == 3

    layout_node = ENode("layout", (x,), layout.to_attrs())
    raw_permute = ENode("permute", (x,), ((2, 0, 1),))
    per_step = cost_fn(raw_permute, eg)
    assert cost_fn(layout_node, eg) == pytest.approx(len(steps) * per_step)
    assert cost_fn(layout_node, eg) > per_step

    # Replacing one permute with three realised steps is not monotone.
    assert not _rewrite_is_cost_monotone({(): per_step}, {(): cost_fn(layout_node, eg)}, {})


class _Root(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("w", torch.randn(8, 16))
        self.register_buffer("w2", torch.randn(8, 16))
        self.register_buffer("b", torch.randn(16))
        self.register_buffer("bad_b", torch.randn(3))
        self.register_buffer("w3d", torch.randn(2, 8, 16))


def _matmul_graph(
    bias: bool = True,
    user: str = "add",
    w_key: str = "w",
    const_x: bool = False,
    extra_arg: bool = False,
    orig_name: str | None = None,
) -> fx.GraphModule:
    root = _Root()
    graph = fx.Graph()
    x = graph.placeholder("x")
    x.meta["is_static_const"] = const_x
    w = graph.get_attr(w_key)
    args = (x, w, 1) if extra_arg else (x, w)
    mm = graph.call_function(torch.matmul, args)
    if orig_name is not None:
        mm.meta["orig_module_name"] = orig_name
    if user == "add":
        b = graph.get_attr("b" if bias else "bad_b")
        out = graph.call_function(operator.add, (mm, b))
    elif user == "relu":
        out = graph.call_function(torch.relu, (mm,))
    else:
        out = mm
    graph.output(out)
    return fx.GraphModule(root, graph)


def test_resynthesize_linear_with_bias() -> None:
    torch.manual_seed(91)
    gm = _matmul_graph(bias=True)
    propagate_metadata(gm, (torch.randn(4, 8),))
    x = torch.randn(4, 8)
    with torch.no_grad():
        ref = gm(x)
    assert resynthesize_linear_modules(gm) == 1
    linears = [mod for mod in gm.modules() if type(mod) is nn.Linear]
    assert len(linears) == 1 and linears[0].bias is not None
    with torch.no_grad():
        assert torch.allclose(ref, gm(x), atol=1e-6)
    # Calling again is a no-op because the pattern is now a call_module.
    assert resynthesize_linear_modules(gm) == 0


def test_resynthesize_linear_rejects_non_bias_adds_and_shapes() -> None:
    torch.manual_seed(92)
    x = torch.randn(4, 8)

    # Add whose other operand is not a matching 1-D bias.
    gm = _matmul_graph(bias=False)
    propagate_metadata(gm, (x,))
    assert resynthesize_linear_modules(gm) == 1
    linear = next(mod for mod in gm.modules() if type(mod) is nn.Linear)
    assert linear.bias is None

    # Non-add consumer.
    gm = _matmul_graph(user="relu")
    propagate_metadata(gm, (x,))
    assert resynthesize_linear_modules(gm) == 1

    # Non-2D weight.
    gm = _matmul_graph(w_key="w3d")
    propagate_metadata(gm, (x,))
    assert resynthesize_linear_modules(gm) == 0

    # Extra matmul argument.
    gm = _matmul_graph(extra_arg=True)
    propagate_metadata(gm, (x,))
    assert resynthesize_linear_modules(gm) == 0

    # Constant left operand is not a data-dependent matmul.
    gm = _matmul_graph(const_x=True)
    propagate_metadata(gm, (x,))
    for node in gm.graph.nodes:
        if node.op == "placeholder":
            node.meta["is_static_const"] = True
    assert resynthesize_linear_modules(gm) == 0


def test_resynthesize_linear_uses_fresh_name_on_collision() -> None:
    torch.manual_seed(93)
    root = _Root()
    graph = fx.Graph()
    x = graph.placeholder("x")
    mm1 = graph.call_function(torch.matmul, (x, graph.get_attr("w")))
    mm1.meta["orig_module_name"] = "dup"
    mm2 = graph.call_function(torch.matmul, (x, graph.get_attr("w2")))
    mm2.meta["orig_module_name"] = "dup"
    graph.output((mm1, mm2))
    gm = fx.GraphModule(root, graph)
    propagate_metadata(gm, (torch.randn(4, 8),))

    assert resynthesize_linear_modules(gm) == 2
    assert hasattr(gm, "dup")
    assert hasattr(gm, "dup_0")


def test_resynthesize_linear_skips_non_node_matmul_operands() -> None:
    """A matmul whose constant operand is not an FX node cannot become Linear."""
    root = nn.Module()
    graph = fx.Graph()
    x = graph.placeholder("x")
    mm = graph.call_function(operator.matmul, (x, 2.0))
    graph.output(mm)
    gm = fx.GraphModule(root, graph)
    propagate_metadata(gm, (torch.randn(2, 2),))

    assert resynthesize_linear_modules(gm) == 0


class _ProtectedLinearHead(nn.Module):
    """A safety-critical module name plus an independent rewritable island."""

    def __init__(self) -> None:
        super().__init__()
        self.action_head = nn.Linear(8, 4)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.action_head(x), -(-x)


def test_resynthesized_linear_keeps_the_protected_module_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The rebuilt Linear must re-own ``action_head`` after the splice."""
    monkeypatch.delenv("MARKAT_REQUIRE_RS", raising=False)
    monkeypatch.setenv("MARKAT_EGRAPH", "python")
    torch.manual_seed(96)
    sample = torch.randn(4, 8)
    gm = fx.symbolic_trace(_ProtectedLinearHead().eval())
    with torch.no_grad():
        reference = gm(sample)
    events = run_egraph_simplification(
        gm,
        config=AlgebraicConfig(enabled=True),
        hardware=HardwareProfile(),
        example_inputs=(sample,),
    )
    assert events
    assert isinstance(gm.action_head, nn.Linear)
    assert "action_head" in {
        str(node.target) for node in gm.graph.nodes if node.op == "call_module"
    }
    with torch.no_grad():
        output = gm(sample)
    assert torch.allclose(output[0], reference[0], atol=1e-6)
    assert torch.allclose(output[1], reference[1], atol=1e-6)


def test_resynthesize_linear_uses_fresh_name_when_name_is_still_called() -> None:
    """A live ``call_module`` under the prefix forbids reusing that name."""
    torch.manual_seed(97)
    root = _Root()
    root.action_head = nn.Linear(8, 3)
    graph = fx.Graph()
    x = graph.placeholder("x")
    live = graph.call_module("action_head", (x,))
    mm = graph.call_function(torch.matmul, (x, graph.get_attr("w")))
    mm.meta["orig_module_name"] = "action_head"
    graph.output((mm, live))
    gm = fx.GraphModule(root, graph)
    sample = torch.randn(4, 8)
    propagate_metadata(gm, (sample,))
    with torch.no_grad():
        reference = gm(sample)

    assert resynthesize_linear_modules(gm) == 1
    targets = [str(node.target) for node in gm.graph.nodes if node.op == "call_module"]
    assert "action_head" in targets  # the original call is still live
    assert "action_head_0" in targets  # the rebuilt Linear took a fresh name
    with torch.no_grad():
        output = gm(sample)
    assert torch.allclose(output[0], reference[0], atol=1e-6)
    assert torch.allclose(output[1], reference[1], atol=1e-6)


def test_resynthesize_linear_does_not_rebind_a_live_get_attr_under_the_prefix() -> None:
    """Overwriting ``gm.a`` would rebind a live ``a.weight`` to the new weight."""
    torch.manual_seed(98)

    class _AttrRoot(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.a = nn.Module()
            self.a.weight = nn.Parameter(torch.randn(8, 16))
            self.w2 = nn.Parameter(torch.randn(8, 16))

    root = _AttrRoot()
    graph = fx.Graph()
    x = graph.placeholder("x")
    live_weight = graph.get_attr("a.weight")
    live = graph.call_function(torch.sum, (live_weight,))
    mm = graph.call_function(torch.matmul, (x, graph.get_attr("w2")))
    mm.meta["orig_module_name"] = "a"
    graph.output(graph.call_function(operator.add, (mm, live)))
    gm = fx.GraphModule(root, graph)
    sample = torch.randn(4, 8)
    propagate_metadata(gm, (sample,))
    with torch.no_grad():
        reference = gm(sample)
    original = gm.a.weight.detach().clone()

    assert resynthesize_linear_modules(gm) == 1
    targets = [str(node.target) for node in gm.graph.nodes if node.op == "call_module"]
    assert "a_0" in targets
    assert hasattr(gm, "a")
    assert torch.equal(gm.a.weight, original)
    with torch.no_grad():
        output = gm(sample)
    assert torch.allclose(output, reference, atol=1e-6)


def test_cleanup_removes_an_unreferenced_nested_subtree() -> None:
    root = nn.Module()
    root.parent = nn.Module()
    root.parent.dead = nn.Linear(2, 2)
    graph = fx.Graph()
    x = graph.placeholder("x")
    graph.output(graph.call_function(operator.neg, (x,)))
    gm = fx.GraphModule(root, graph)

    _cleanup_unused_submodules_and_buffers(gm)
    assert not hasattr(gm, "parent")


def test_cleanup_keeps_a_referenced_module_subtree_and_prunes_siblings() -> None:
    root = nn.Module()
    root.parent = nn.Module()
    root.parent.live = nn.Linear(2, 2)
    root.parent.dead = nn.Linear(2, 2)
    graph = fx.Graph()
    x = graph.placeholder("x")
    graph.output(graph.call_module("parent.live", (x,)))
    gm = fx.GraphModule(root, graph)

    _cleanup_unused_submodules_and_buffers(gm)
    assert hasattr(gm, "parent")
    assert hasattr(gm.parent, "live")
    assert not hasattr(gm.parent, "dead")


def test_cleanup_keeps_the_children_of_a_referenced_module() -> None:
    """A live custom module may call its own children outside the FX graph."""
    root = nn.Module()
    root.parent = nn.Module()
    root.parent.child = nn.Linear(2, 2)
    root.orphan = nn.Linear(2, 2)
    graph = fx.Graph()
    x = graph.placeholder("x")
    graph.output(graph.call_module("parent", (x,)))
    gm = fx.GraphModule(root, graph)

    _cleanup_unused_submodules_and_buffers(gm)
    assert hasattr(gm, "parent")
    assert hasattr(gm.parent, "child")
    assert not hasattr(gm, "orphan")


def test_cleanup_keeps_a_module_with_a_live_get_attr_buffer() -> None:
    root = nn.Module()
    root.holder = nn.Module()
    root.holder.register_buffer("scale", torch.ones(3))
    graph = fx.Graph()
    x = graph.placeholder("x")
    scale = graph.get_attr("holder.scale")
    graph.output(graph.call_function(operator.mul, (x, scale)))
    gm = fx.GraphModule(root, graph)
    gm.register_buffer("_eg_unused", torch.ones(2))

    _cleanup_unused_submodules_and_buffers(gm)
    assert hasattr(gm, "holder")
    assert "scale" in gm.holder._buffers
    assert "_eg_unused" not in gm._buffers


def test_egraph_disable_flag_is_a_noop() -> None:
    """``enable_egraph=False`` must short-circuit before any lifting."""
    gm = fx.symbolic_trace(nn.Linear(4, 4).eval())
    config = AlgebraicConfig(enabled=True, enable_egraph=False)
    assert (
        run_egraph_simplification(
            gm,
            config=config,
            hardware=HardwareProfile(),
            example_inputs=(torch.randn(2, 4),),
        )
        == []
    )


def test_egraph_lifted_op_with_unliftable_operand_stays_opaque() -> None:
    """An algebraic target fed a non-node, non-scalar argument becomes a leaf."""
    root = nn.Module()
    graph = fx.Graph()
    x = graph.placeholder("x")
    add = graph.call_function(operator.add, (x, [1, 2]))
    graph.output(add)
    gm = fx.GraphModule(root, graph)

    events = run_egraph_simplification(
        gm,
        config=AlgebraicConfig(enabled=True),
        hardware=HardwareProfile(),
        example_inputs=(torch.randn(2, 2),),
    )
    # No algebraic island was lifted, so saturation never runs.
    assert events == []
    assert any(
        node.op == "call_function" and node.target is operator.add
        for node in gm.graph.nodes
    )


def test_egraph_singleton_get_attr_records_scalar_provenance() -> None:
    """A one-element tensor attribute is lifted as a constant scalar leaf."""
    root = nn.Module()
    root.register_buffer("scale", torch.tensor(1.5))
    graph = fx.Graph()
    scale = graph.get_attr("scale")
    graph.output(scale)
    gm = fx.GraphModule(root, graph)

    assert (
        run_egraph_simplification(
            gm,
            config=AlgebraicConfig(enabled=True),
            hardware=HardwareProfile(),
            example_inputs=(),
        )
        == []
    )
    # The buffer is retained because it is the graph output.
    assert any(name == "scale" for name, _ in gm.named_buffers())


def test_egraph_scalar_sink_is_materialized_as_a_buffer() -> None:
    """A scalar-valued algebraic sink is wrapped in a registered tensor buffer.

    ``sub_self`` folds ``a - a`` with scalar metadata to a scalar e-class. The
    extractor prefers that zero-cost scalar over the tensor op, so emission must
    materialize it as a ``get_attr`` leaf for the original tensor consumer.
    """
    root = nn.Module()
    root.register_buffer("value", torch.tensor(2.0))
    graph = fx.Graph()
    a = graph.get_attr("value")
    sub = graph.call_function(operator.sub, (a, a))
    graph.output(sub)
    gm = fx.GraphModule(root, graph)

    events = run_egraph_simplification(
        gm,
        config=AlgebraicConfig(enabled=True),
        hardware=HardwareProfile(),
        example_inputs=(),
    )
    assert events and "sub_self" in events[0].rule_name
    assert any(name.startswith("_eg_scalar_out_") for name, _ in gm.named_buffers())
    with torch.no_grad():
        out = gm()
    assert out.shape == () and float(out) == 0.0


def test_egraph_reemits_surviving_contiguous_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A contiguous e-node that no rule eliminates is spliced back as a method.

    The standard rule set folds every ``contiguous`` into its input, so this
    emitter branch can only be reached by a pluggable rule set that keeps it.
    The contiguous feeds a registry-known consumer: since MKT-210 a contiguous
    with an opaque consumer never reaches the e-graph at all.
    """
    rules = [
        rule
        for rule in pass_runner_module.build_standard_rules()
        if rule.name != "redundant_contiguous"
    ]
    monkeypatch.setattr(pass_runner_module, "build_standard_rules", lambda: rules)

    root = nn.Module()
    graph = fx.Graph()
    x = graph.placeholder("x")
    contiguous = graph.call_method("contiguous", (x,))
    neg_of_contiguous = graph.call_function(operator.neg, (contiguous,))
    neg = graph.call_function(operator.neg, (x,))
    double_neg = graph.call_function(operator.neg, (neg,))
    graph.output((neg_of_contiguous, double_neg))
    gm = fx.GraphModule(root, graph)
    sample = torch.randn(4, 8)
    with torch.no_grad():
        ref = gm(sample)

    events = run_egraph_simplification(
        gm,
        config=AlgebraicConfig(enabled=True),
        hardware=HardwareProfile(),
        example_inputs=(sample,),
    )
    assert events and "double_neg" in events[0].rule_name
    assert any(
        node.op == "call_method" and node.target == "contiguous"
        for node in gm.graph.nodes
    )
    with torch.no_grad():
        out = gm(sample)
    for ref_t, out_t in zip(ref, out):
        assert torch.allclose(ref_t, out_t, atol=1e-6)


def test_egraph_emission_rejects_unknown_enode_op(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An extraction result outside the canonical op set fails loudly.

    A rule set that introduces an op the emitter does not know must never be
    silently dropped or mis-emitted.
    """

    def _custom_rules() -> list[RewriteRule]:
        def _apply(eg: EGraph, cid: int, subst: dict[str, int]) -> int:
            return eg.add(ENode("mystery", ()), eg.classes[cid].meta)

        return [RewriteRule("mystery_rule", PatOp("neg", (PatVar("x"),)), _apply)]

    monkeypatch.setattr(pass_runner_module, "build_standard_rules", _custom_rules)

    root = nn.Module()
    graph = fx.Graph()
    x = graph.placeholder("x")
    neg = graph.call_function(operator.neg, (x,))
    graph.output(neg)
    gm = fx.GraphModule(root, graph)

    with pytest.raises(RuntimeError, match="Unknown ENode op"):
        run_egraph_simplification(
            gm,
            config=AlgebraicConfig(enabled=True),
            hardware=HardwareProfile(),
            example_inputs=(torch.randn(64, 64),),
        )


def test_resynthesize_linear_handles_aten_and_functional_linear_preserving_names() -> None:
    """``F.linear`` and ``aten.linear.default`` with static weights become ``nn.Linear``."""
    torch.manual_seed(111)

    class _FuncLinearNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.action_head = nn.Linear(8, 4, bias=True)
            self.no_bias = nn.Linear(8, 6, bias=False)
            self.register_buffer("w_kw", torch.randn(5, 8))
            self.register_buffer("b_kw", torch.randn(5))

        def forward(self, x: torch.Tensor):
            a = torch.ops.aten.linear.default(x, self.action_head.weight, self.action_head.bias)
            b = torch.ops.aten.linear.default(x, self.no_bias.weight, None)
            c = F.linear(x, self.w_kw, bias=self.b_kw)
            return a, b, c

    model = _FuncLinearNet().eval()
    x = torch.randn(3, 8)
    gm = fx.symbolic_trace(model)
    with torch.no_grad():
        ref = model(x)

    assert resynthesize_linear_modules(gm) == 3
    call_mods = {str(n.target) for n in gm.graph.nodes if n.op == "call_module"}
    assert "action_head" in call_mods
    assert "no_bias" in call_mods
    assert any(name.startswith("simplified_linear") for name in call_mods)
    assert isinstance(gm.get_submodule("action_head"), nn.Linear)
    assert gm.get_submodule("no_bias").bias is None
    with torch.no_grad():
        out = gm(x)
    for r, o in zip(ref, out):
        assert torch.allclose(r, o, atol=1e-6)

    # Guard checks: non-static weight, non-static bias, bad bias shape, extra kwargs, meta weight.
    g = fx.Graph()
    px = g.placeholder("x")
    pw = g.placeholder("w")
    pb = g.placeholder("b")
    root = nn.Module()
    root.register_buffer("good_w", torch.randn(4, 8))
    root.register_buffer("bad_b", torch.randn(3))
    root.register_buffer("meta_w", torch.empty((4, 8), device="meta"))
    g.call_function(F.linear, args=(px, pw))
    g.call_function(F.linear, args=(px, g.get_attr("good_w"), pb))
    g.call_function(F.linear, args=(px, g.get_attr("good_w"), g.get_attr("bad_b")))
    g.call_function(F.linear, args=(px, g.get_attr("good_w")), kwargs={"unexpected": 1})
    g.call_function(F.linear, args=(px, g.get_attr("meta_w")))
    g.output(px)
    gm_guards = fx.GraphModule(root, g)
    assert resynthesize_linear_modules(gm_guards) == 0


def test_simplify_export_frontend_reaches_horizontal_fusion_and_quantization() -> None:
    """``frontend='export'`` reaches horizontal fusion and quantization without e-graph rewrites."""
    import markat
    from markat.config import (
        QuantizationConfig,
        QuantScheme,
        SimplificationConfig,
        StructuralConfig,
    )

    class _ExportMLP(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.q = nn.Linear(32, 32)
            self.k = nn.Linear(32, 32)
            self.v = nn.Linear(32, 32)
            self.fc = nn.Linear(32, 32, bias=False)
            self.bn = nn.BatchNorm1d(32)
            self.action_head = nn.Linear(32, 16)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = torch.relu(self.q(x) + self.k(x) + self.v(x))
            h = torch.relu(self.bn(self.fc(h)))
            return self.action_head(h)

    torch.manual_seed(112)
    model = _ExportMLP().eval()
    x = torch.randn(4, 32)
    cal = [(torch.randn(4, 32),) for _ in range(4)]

    quant_cfg = QuantizationConfig(
        enabled=True,
        candidate_schemes=[QuantScheme.FP32, QuantScheme.INT8_WEIGHT_ONLY],
        min_sqnr_db=10.0,
        max_relative_l2_error=0.5,
        enable_smoothquant=False,
        enable_hadamard_rotation=False,
    )
    cfg = SimplificationConfig(
        frontend="export",
        algebraic=AlgebraicConfig(enabled=True, enable_egraph=True, enable_horizontal_fusion=True),
        structural=StructuralConfig(enabled=False),
        quantization=quant_cfg,
        verify_numerics=False,
    )
    _, report = markat.simplify(
        model,
        example_inputs=(x,),
        calibration_data=cal,
        config=cfg,
    )
    rules = {e.rule_name for e in report.rewrites}
    assert "linear_bn_fusion" in rules
    assert "sibling_linear_fusion" in rules
    assert any(
        decision.scheme == QuantScheme.INT8_WEIGHT_ONLY
        for name, decision in report.quantization_map.items()
        if "action_head" not in name
    )
    assert any(
        "action_head" in name and decision.scheme == QuantScheme.FP32
        for name, decision in report.quantization_map.items()
    )

    # Also verify export frontend with algebraic=False still quantizes static-weight linears.
    cfg_no_alg = SimplificationConfig(
        frontend="export",
        algebraic=AlgebraicConfig(enabled=False),
        structural=StructuralConfig(enabled=False),
        quantization=quant_cfg,
        verify_numerics=False,
    )
    _, report_no_alg = markat.simplify(
        model,
        example_inputs=(x,),
        calibration_data=cal,
        config=cfg_no_alg,
    )
    assert any(
        decision.scheme == QuantScheme.INT8_WEIGHT_ONLY
        for name, decision in report_no_alg.quantization_map.items()
        if "action_head" not in name
    )
