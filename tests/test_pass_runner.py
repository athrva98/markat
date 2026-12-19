"""Tests for E-graph lifting, cost estimation, extraction, and Linear resynthesis."""

from __future__ import annotations

import copy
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
from markat.egraph._rs_bridge import make_egraph
from markat.egraph.core import ClassMeta, ENode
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
        # x.bmm lifts as "matmul" too; standalone it is an equal-cost,
        # equal-size island and declines unchanged (MKT-1376).
        batched = x3.bmm(self.wb)
        # x.view lifts as "reshape" in both spellings; the chain collapses to x.
        view_chain = x.view((2, 16)).view(4, 8)
        # A non-collapsing view fires no rule and survives verbatim.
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
    # The rewrite only happens because the method nodes were lifted.
    assert isinstance(events, list) and events
    # MKT-1376 per-island acceptance: the merged matmul/mm island and the
    # collapsing view chain rewrite, while the standalone bmm island (equal
    # work cost and size -- its lifted matmul form is the pre form) and the
    # non-collapsing flattened view (no rule fires) decline independently
    # instead of piggybacking on the whole-graph gate.
    assert not any(
        n.op == "call_method" and n.target in ("matmul", "mm")
        for n in gm.graph.nodes
    )
    assert any(
        n.op == "call_method" and n.target == "bmm" for n in gm.graph.nodes
    )
    assert [
        n.target for n in gm.graph.nodes if n.op == "call_method" and n.target == "view"
    ] == ["view"]
    assert not any(
        n.op == "call_function" and n.target is torch.matmul
        for n in gm.graph.nodes
    )
    assert not any(
        n.op == "call_function" and n.target is torch.reshape
        for n in gm.graph.nodes
    )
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
    """Boundary method spellings under splicing (MKT-1351/MKT-1356/MKT-1357).

    ``dyn`` carries a ``size()`` dim argument that resolves from concrete
    propagated shapes and therefore lifts; ``opaque_dyn`` carries a
    non-``size`` node argument (``dim()``) that the resolver declines and
    stays opaque; ``tdim`` carries a ``size()`` dim argument to
    ``transpose``, which resolves under the same concrete contract since
    MKT-1357 and therefore lifts.
    """

    def forward(
        self, x: torch.Tensor, y: torch.Tensor, sq: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        trigger = -(-x)  # lifts and splices, so behaviour is tested under rewriting
        dyn = y.view(y.size(0), -1)  # concrete size() arg: resolves and lifts
        opaque_dyn = y.view(y.dim(), -1)  # dim() arg: resolver declines, opaque
        tdim = sq.transpose(0, sq.size(0))  # concrete size() arg: resolves and lifts
        return trigger, dyn, opaque_dyn, tdim


def test_boundary_method_calls_lift_only_when_dims_resolve_under_splicing() -> None:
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
    # ...and the lift gate admitted only the resolvable boundary calls: the
    # size()-arg view resolved to dims (2, -1) on the concrete (2, 16) input,
    # lifted as a reshape e-node, and folded by reshape_identity back to the
    # ``y`` placeholder itself -- so neither it nor its size() producer
    # survives, and no canonical torch.reshape is emitted for it either.
    # The precise post-splice call_method multiset is therefore exactly the
    # one genuinely opaque call with its still-live producer.
    #
    # MKT-1357 deliberate pin flip (measured, both engines): the census
    # showed transpose size()-arg nodes passed the lifting gate yet 0/6
    # spellings lifted pre-fix (method, function, and aten forms all
    # survived verbatim), because transpose lowering accepted only literal
    # int dims. ``tdim``'s ``sq.size(0)`` is 1 on the concrete (1, 1)
    # input, so dims (0, 1) satisfy the same concrete+consistent contract
    # as the view case and the transpose now lifts; on a (1, 1) shape the
    # (0, 1) swap is a layout identity, so extraction folds it back to the
    # ``sq`` placeholder (measured post-splice graph: placeholders, the
    # dim()/view pair, output -- no transpose or size node at all). The
    # genuinely opaque remainder is the dim()-arg view alone.
    assert sorted(
        (n.target, len(n.args)) for n in gm.graph.nodes if n.op == "call_method"
    ) == [
        ("dim", 1),
        ("view", 3),
    ]
    assert not any(
        n.op == "call_method" and n.target == "transpose" for n in gm.graph.nodes
    )
    assert not any(
        n.op == "call_method" and n.target == "size" for n in gm.graph.nodes
    )
    assert not any(
        n.op == "call_function" and n.target is torch.reshape for n in gm.graph.nodes
    )

    placeholders = {n.target: n for n in gm.graph.nodes if n.op == "placeholder"}
    # The still-opaque dim()-arg view survives verbatim.
    (opaque_view,) = [
        n for n in gm.graph.nodes if n.op == "call_method" and n.target == "view"
    ]
    assert opaque_view.args[0] is placeholders["y"]
    assert opaque_view.args[2] == -1
    dim_node = opaque_view.args[1]
    assert isinstance(dim_node, fx.Node)
    assert dim_node.op == "call_method" and dim_node.target == "dim"
    assert len(dim_node.args) == 1 and dim_node.args[0] is placeholders["y"]
    # The resolvable transpose folded to the ``sq`` placeholder itself: its
    # size() producer is gone with it (asserted above), and no canonical
    # torch.transpose is emitted for an identity layout on a (1, 1) shape.
    assert not any(
        n.op == "call_function" and n.target is torch.transpose
        for n in gm.graph.nodes
    )
    # Splice wiring: the trigger folded to ``x`` (double_neg), the resolvable
    # view folded to ``y`` (reshape_identity), the resolvable transpose
    # folded to ``sq``, and the opaque view passed through verbatim.
    output_node = next(n for n in gm.graph.nodes if n.op == "output")
    out_args = output_node.args[0]
    assert out_args[0] is placeholders["x"]
    assert out_args[1] is placeholders["y"]
    assert out_args[2] is opaque_view
    assert out_args[3] is placeholders["sq"]

    with torch.no_grad():
        out = gm(x, y, sq)
    assert isinstance(out, tuple) and len(out) == len(ref)
    for ref_t, out_t in zip(ref, out):
        assert torch.equal(ref_t, out_t)


class _UnresolvableTranspose(nn.Module):
    """Transpose with a non-``size()`` node dim argument under splicing.

    ``x.shape[0]`` is a getitem node, not a ``size()`` node, so the
    MKT-1357 resolver declines it exactly as the MKT-1351 reshape resolver
    declines non-size node arguments: the transpose must stay opaque
    verbatim even though the neighbouring trigger island lifts and
    splices around it.
    """

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        trigger = -(-x)  # lifts and splices, so behaviour is tested under rewriting
        tdim = x.transpose(0, x.shape[0])  # shape-getitem arg: resolver declines
        return trigger, tdim


def test_transpose_with_unresolvable_dim_arg_stays_opaque_under_splicing() -> None:
    torch.manual_seed(1357)
    x = torch.randn(1, 3)
    gm = fx.symbolic_trace(_UnresolvableTranspose())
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
    # ...yet the transpose survived verbatim with its shape-getitem producer:
    # no canonical torch.transpose is emitted for it.
    (transpose,) = [
        n for n in gm.graph.nodes if n.op == "call_method" and n.target == "transpose"
    ]
    placeholders = {n.target: n for n in gm.graph.nodes if n.op == "placeholder"}
    assert transpose.args[0] is placeholders["x"]
    assert transpose.args[1] == 0
    dim_arg = transpose.args[2]
    assert isinstance(dim_arg, fx.Node)
    assert dim_arg.op == "call_function" and dim_arg.target is operator.getitem
    assert not any(
        n.op == "call_function" and n.target is torch.transpose
        for n in gm.graph.nodes
    )
    output_node = next(n for n in gm.graph.nodes if n.op == "output")
    out_args = output_node.args[0]
    assert out_args[0] is placeholders["x"]
    assert out_args[1] is transpose

    with torch.no_grad():
        out = gm(x)
    assert isinstance(out, tuple) and len(out) == len(ref)
    for ref_t, out_t in zip(ref, out):
        assert torch.equal(ref_t, out_t)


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
    eg = make_egraph()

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

    eg = make_egraph()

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
    eg = make_egraph()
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


def test_missing_extension_declines_pass_and_leaves_graph_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No ``markat._egraph_rs``: decline diagnostic, no raise, same graph."""
    from markat.egraph import _rs_bridge as bridge_module

    monkeypatch.setattr(bridge_module, "_rs", None)
    torch.manual_seed(97)
    sample = torch.randn(4, 8)
    gm = fx.symbolic_trace(nn.Sequential(nn.Linear(8, 4), nn.ReLU()).eval())
    with torch.no_grad():
        reference = gm(sample)
    nodes_before = [(node.name, node.op, str(node.target)) for node in gm.graph.nodes]

    events = run_egraph_simplification(
        gm,
        config=AlgebraicConfig(enabled=True),
        hardware=HardwareProfile(),
        example_inputs=(sample,),
    )

    assert len(events) == 1
    event = events[0]
    assert event.phase == "algebraic_egraph"
    assert event.rule_name == "egraph_declined_missing_extension"
    assert "markat._egraph_rs is not installed" in event.description
    assert "graph left unchanged" in event.description
    assert event.rewrite_id
    assert [(node.name, node.op, str(node.target)) for node in gm.graph.nodes] == nodes_before
    with torch.no_grad():
        output = gm(sample)
    assert torch.equal(output, reference)


def test_unrelated_engine_construction_error_still_bubbles(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only the missing-extension error declines; other errors propagate."""
    def boom() -> None:
        raise RuntimeError("unrelated engine boom")

    monkeypatch.setattr(pass_runner_module, "make_egraph", boom)
    gm = fx.symbolic_trace(nn.Sequential(nn.Linear(8, 4)).eval())
    with pytest.raises(RuntimeError, match="unrelated engine boom"):
        run_egraph_simplification(
            gm,
            config=AlgebraicConfig(enabled=True),
            hardware=HardwareProfile(),
            example_inputs=(torch.randn(4, 8),),
        )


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


def _addmm_sibling_graph(*, permute_dims: Any = (1, 0)) -> fx.GraphModule:
    """Export-decomposed SwiGLU spelling: ``addmm(bias, x, permute(w))`` siblings."""
    root = nn.Module()
    root.gate = nn.Linear(8, 16)
    root.up = nn.Linear(8, 16)
    graph = fx.Graph()
    x = graph.placeholder("x")
    gate_w = graph.get_attr("gate.weight")
    gate_t = graph.call_function(torch.ops.aten.permute.default, (gate_w, permute_dims))
    gate = graph.call_function(
        torch.ops.aten.addmm.default, (graph.get_attr("gate.bias"), x, gate_t)
    )
    up_w = graph.get_attr("up.weight")
    up_t = graph.call_function(torch.ops.aten.permute.default, (up_w, permute_dims))
    up = graph.call_function(
        torch.ops.aten.addmm.default, (graph.get_attr("up.bias"), x, up_t)
    )
    graph.output(graph.call_function(operator.mul, (gate, up)))
    return fx.GraphModule(root, graph)


def test_resynthesize_addmm_permute_siblings_export_spelling() -> None:
    # MKT-1330: torch.export run_decompositions emits
    # aten.addmm.default(bias, x, aten.permute.default(weight, [1, 0])).
    # Resynthesis materializes each as a call_module nn.Linear (keeping the
    # owning Linear's name), so horizontal fusion can then group them.
    torch.manual_seed(1330)
    gm = _addmm_sibling_graph()
    gate_weight = gm.gate.weight.detach().clone()
    gate_bias = gm.gate.bias.detach().clone()
    x = torch.randn(4, 8)
    with torch.no_grad():
        ref = gm(x)

    assert resynthesize_linear_modules(gm) == 2
    targets = [str(n.target) for n in gm.graph.nodes if n.op == "call_module"]
    assert targets == ["gate", "up"]
    assert isinstance(gm.gate, nn.Linear) and isinstance(gm.up, nn.Linear)
    assert torch.equal(gm.gate.weight.detach(), gate_weight)
    assert torch.equal(gm.gate.bias.detach(), gate_bias)
    assert "gate.weight" in gm.state_dict() and "up.bias" in gm.state_dict()
    with torch.no_grad():
        actual = gm(x)
    assert float((actual - ref).abs().max()) <= 1e-6
    assert resynthesize_linear_modules(gm) == 0


def test_resynthesize_addmm_direct_and_t_weights() -> None:
    torch.manual_seed(1331)
    root = nn.Module()
    root.wg_t = nn.Parameter(torch.randn(8, 16))
    root.wu = nn.Parameter(torch.randn(16, 8))
    root.bg = nn.Parameter(torch.randn(16))
    root.bu = nn.Parameter(torch.randn(16))
    graph = fx.Graph()
    x = graph.placeholder("x")
    gate = graph.call_function(
        torch.ops.aten.addmm.default, (graph.get_attr("bg"), x, graph.get_attr("wg_t"))
    )
    up_t = graph.call_function(torch.ops.aten.t.default, (graph.get_attr("wu"),))
    up = graph.call_function(torch.ops.aten.addmm.default, (graph.get_attr("bu"), x, up_t))
    graph.output(graph.call_function(operator.mul, (gate, up)))
    gm = fx.GraphModule(root, graph)
    sample = torch.randn(4, 8)
    with torch.no_grad():
        ref = gm(sample)

    assert resynthesize_linear_modules(gm) == 2
    linears = [mod for mod in gm.modules() if type(mod) is nn.Linear]
    assert len(linears) == 2
    assert torch.equal(linears[0].weight.detach(), root.wg_t.detach().t().contiguous())
    assert torch.equal(linears[1].weight.detach(), root.wu.detach().contiguous())
    with torch.no_grad():
        actual = gm(sample)
    assert float((actual - ref).abs().max()) <= 1e-6


def test_resynthesize_mm_t_and_permute_weights_with_and_without_bias() -> None:
    # Bias-free decompositions emit aten.mm(x, t(w)); with a bias the mm is
    # followed by a sole-user aten.add.Tensor.
    torch.manual_seed(1332)
    root = nn.Module()
    root.wg = nn.Parameter(torch.randn(16, 8))
    root.wu = nn.Parameter(torch.randn(16, 8))
    root.bg = nn.Parameter(torch.randn(16))
    graph = fx.Graph()
    x = graph.placeholder("x")
    gate_t = graph.call_function(torch.ops.aten.t.default, (graph.get_attr("wg"),))
    gate_mm = graph.call_function(torch.ops.aten.mm.default, (x, gate_t))
    gate = graph.call_function(
        torch.ops.aten.add.Tensor, (gate_mm, graph.get_attr("bg"))
    )
    up_t = graph.call_function(torch.ops.aten.permute.default, (graph.get_attr("wu"), [1, 0]))
    up = graph.call_function(torch.ops.aten.mm.default, (x, up_t))
    graph.output(graph.call_function(operator.mul, (gate, up)))
    gm = fx.GraphModule(root, graph)
    sample = torch.randn(4, 8)
    with torch.no_grad():
        ref = gm(sample)

    assert resynthesize_linear_modules(gm) == 2
    linears = [mod for mod in gm.modules() if type(mod) is nn.Linear]
    assert len(linears) == 2
    assert linears[0].bias is not None
    assert torch.equal(linears[0].bias.detach(), root.bg.detach())
    assert linears[1].bias is None
    with torch.no_grad():
        actual = gm(sample)
    assert float((actual - ref).abs().max()) <= 1e-6


def test_resynthesize_torch_addmm_and_method_spellings() -> None:
    # TorchScript-ingest spelling (torch.addmm + torch.t, beta/alpha kwargs)
    # and the symbolic-trace method spellings (call_method addmm/t).
    torch.manual_seed(1333)
    root = nn.Module()
    root.wg = nn.Parameter(torch.randn(16, 8))
    root.wu = nn.Parameter(torch.randn(16, 8))
    root.bg = nn.Parameter(torch.randn(16))
    root.bu = nn.Parameter(torch.randn(16))
    graph = fx.Graph()
    x = graph.placeholder("x")
    gate_t = graph.call_function(torch.t, (graph.get_attr("wg"),))
    gate = graph.create_node(
        "call_function",
        torch.addmm,
        (graph.get_attr("bg"), x, gate_t),
        {"beta": 1.0, "alpha": 1.0},
    )
    up_t = graph.call_method("t", (graph.get_attr("wu"),))
    up = graph.call_method("addmm", (graph.get_attr("bu"), x, up_t))
    graph.output(graph.call_function(operator.mul, (gate, up)))
    gm = fx.GraphModule(root, graph)
    sample = torch.randn(4, 8)
    with torch.no_grad():
        ref = gm(sample)

    assert resynthesize_linear_modules(gm) == 2
    with torch.no_grad():
        actual = gm(sample)
    assert float((actual - ref).abs().max()) <= 1e-6


def test_resynthesize_aten_matmul_t_weight_and_permute_kwargs_dims() -> None:
    torch.manual_seed(1334)
    root = nn.Module()
    root.wg = nn.Parameter(torch.randn(16, 8))
    root.wu = nn.Parameter(torch.randn(16, 8))
    root.bg = nn.Parameter(torch.randn(16))
    root.bu = nn.Parameter(torch.randn(16))
    graph = fx.Graph()
    x = graph.placeholder("x")
    gate_t = graph.call_function(torch.ops.aten.t.default, (graph.get_attr("wg"),))
    gate_mm = graph.call_function(torch.ops.aten.matmul.default, (x, gate_t))
    gate = graph.call_function(torch.ops.aten.add.Tensor, (gate_mm, graph.get_attr("bg")))
    up_t = graph.create_node(
        "call_function",
        torch.ops.aten.permute.default,
        (graph.get_attr("wu"),),
        {"dims": (1, 0)},
    )
    up_mm = graph.call_function(torch.ops.aten.mm.default, (x, up_t))
    up = graph.call_function(torch.add, (up_mm, graph.get_attr("bu")))
    graph.output(graph.call_function(operator.mul, (gate, up)))
    gm = fx.GraphModule(root, graph)
    sample = torch.randn(4, 8)
    with torch.no_grad():
        ref = gm(sample)

    assert resynthesize_linear_modules(gm) == 2
    with torch.no_grad():
        actual = gm(sample)
    assert float((actual - ref).abs().max()) <= 1e-6


def test_resynthesize_mm_add_alpha_one_consumed_alpha_two_left_alone() -> None:
    def _alpha_graph(alpha: float) -> fx.GraphModule:
        root = nn.Module()
        root.wt = nn.Parameter(torch.randn(8, 16))
        root.bg = nn.Parameter(torch.randn(16))
        graph = fx.Graph()
        x = graph.placeholder("x")
        mm = graph.call_function(torch.ops.aten.mm.default, (x, graph.get_attr("wt")))
        out = graph.create_node(
            "call_function", torch.ops.aten.add.Tensor, (mm, graph.get_attr("bg")), {"alpha": alpha}
        )
        graph.output(out)
        return fx.GraphModule(root, graph)

    torch.manual_seed(1335)
    sample = torch.randn(4, 8)
    gm = _alpha_graph(1.0)
    with torch.no_grad():
        ref = gm(sample)
    assert resynthesize_linear_modules(gm) == 1
    linear = next(mod for mod in gm.modules() if type(mod) is nn.Linear)
    assert linear.bias is not None
    with torch.no_grad():
        assert float((gm(sample) - ref).abs().max()) <= 1e-6

    gm = _alpha_graph(2.0)
    with torch.no_grad():
        ref = gm(sample)
    assert resynthesize_linear_modules(gm) == 1
    linear = next(mod for mod in gm.modules() if type(mod) is nn.Linear)
    assert linear.bias is None
    # The alpha=2 add stays in the graph and still applies after the Linear.
    assert any(
        n.op == "call_function" and n.target == torch.ops.aten.add.Tensor
        for n in gm.graph.nodes
    )
    with torch.no_grad():
        assert float((gm(sample) - ref).abs().max()) <= 1e-6


def test_resynthesize_new_class_names_come_after_legacy_names() -> None:
    # Slice-2 ordering: legacy matmul forms keep their historical generated
    # names even when an addmm form precedes them in graph order.
    torch.manual_seed(1336)
    root = nn.Module()
    root.wa = nn.Parameter(torch.randn(8, 16))
    root.ba = nn.Parameter(torch.randn(16))
    root.wm = nn.Parameter(torch.randn(8, 16))
    root.bm = nn.Parameter(torch.randn(16))
    graph = fx.Graph()
    x = graph.placeholder("x")
    addmm_out = graph.call_function(
        torch.ops.aten.addmm.default, (graph.get_attr("ba"), x, graph.get_attr("wa"))
    )
    mm = graph.call_function(torch.matmul, (x, graph.get_attr("wm")))
    mm_out = graph.call_function(operator.add, (mm, graph.get_attr("bm")))
    graph.output((addmm_out, mm_out))
    gm = fx.GraphModule(root, graph)
    sample = torch.randn(4, 8)
    with torch.no_grad():
        ref_a, ref_m = gm(sample)

    assert resynthesize_linear_modules(gm) == 2
    targets = [str(n.target) for n in gm.graph.nodes if n.op == "call_module"]
    # The legacy matmul (second in graph order) takes the bare prefix name;
    # the new-class addmm (first in graph order) takes the next fresh name.
    assert targets == ["simplified_linear_0", "simplified_linear"]
    with torch.no_grad():
        out_a, out_m = gm(sample)
    assert float((out_a - ref_a).abs().max()) <= 1e-6
    assert float((out_m - ref_m).abs().max()) <= 1e-6


def _single_addmm_gm(
    *,
    weight_form: str = "permute",
    beta: Any = 1,
    alpha: Any = 1,
    extra_kwargs: dict[str, Any] | None = None,
    positional_beta_alpha: bool = False,
    four_args: bool = False,
    duplicate_kwargs: bool = False,
    bias: str = "get_attr",
    static_x: bool = False,
    input_literal: bool = False,
) -> fx.GraphModule:
    root = nn.Module()
    root.wg = nn.Parameter(torch.randn(16, 8))
    root.bg = nn.Parameter(torch.randn(16))
    graph = fx.Graph()
    x = graph.placeholder("x")
    if static_x:
        x.meta["is_static_const"] = True
    if weight_form == "permute":
        w_node: fx.Node = graph.call_function(
            torch.ops.aten.permute.default, (graph.get_attr("wg"), (1, 0))
        )
    elif weight_form == "t_placeholder":
        w_node = graph.call_function(
            torch.ops.aten.t.default, (graph.placeholder("w_ph"),)
        )
    elif weight_form == "permute_bad_dims":
        w_node = graph.call_function(
            torch.ops.aten.permute.default, (graph.get_attr("wg"), (0, 1))
        )
    elif weight_form == "permute_extra_kwarg":
        w_node = graph.create_node(
            "call_function",
            torch.ops.aten.permute.default,
            (graph.get_attr("wg"), (1, 0)),
            {"foo": 1},
        )
    elif weight_form == "missing_get_attr":
        # GraphModule copies get_attr targets at construction, so point the
        # node at a missing path only after the module exists (below).
        w_node = graph.call_function(
            torch.ops.aten.t.default, (graph.get_attr("wg"),)
        )
    elif weight_form == "literal":
        w_node = 2.0  # not a node at all
    elif weight_form == "computed":
        w_node = graph.call_function(
            torch.ops.aten.mul.Tensor, (graph.get_attr("wg"), 2.0)
        )
    elif weight_form == "t_malformed":
        w_node = graph.call_function(
            torch.ops.aten.t.default, (graph.get_attr("wg"), 1)
        )
    elif weight_form == "non_tensor_weight":
        root.not_tensor_w = "text"
        w_node = graph.call_function(
            torch.ops.aten.t.default, (graph.get_attr("not_tensor_w"),)
        )
    elif weight_form == "contiguous_t":
        w_node = graph.call_function(
            torch.ops.aten.contiguous.default,
            (
                graph.call_function(
                    torch.ops.aten.t.default, (graph.get_attr("wg"),)
                ),
            ),
        )
    elif weight_form == "clone_permute":
        w_node = graph.call_function(
            torch.ops.aten.clone.default,
            (
                graph.call_function(
                    torch.ops.aten.permute.default, (graph.get_attr("wg"), (1, 0))
                ),
            ),
            {"memory_format": torch.contiguous_format},
        )
    elif weight_form == "contiguous_bad_format":
        w_node = graph.create_node(
            "call_function",
            torch.ops.aten.contiguous.default,
            (
                graph.call_function(
                    torch.ops.aten.t.default, (graph.get_attr("wg"),)
                ),
            ),
            {"memory_format": torch.preserve_format},
        )
    elif weight_form == "contiguous_dup_format":
        w_node = graph.create_node(
            "call_function",
            torch.ops.aten.contiguous.default,
            (
                graph.call_function(
                    torch.ops.aten.t.default, (graph.get_attr("wg"),)
                ),
                torch.contiguous_format,
            ),
            {"memory_format": torch.contiguous_format},
        )
    elif weight_form == "contiguous_extra_arg":
        w_node = graph.call_function(
            torch.ops.aten.contiguous.default,
            (
                graph.call_function(
                    torch.ops.aten.t.default, (graph.get_attr("wg"),)
                ),
                torch.contiguous_format,
                1,
            ),
        )
    elif weight_form == "method_permute_varargs":
        w_node = graph.call_method("permute", (graph.get_attr("wg"), 1, 0))
    elif weight_form == "method_permute_tuple":
        w_node = graph.call_method("permute", (graph.get_attr("wg"), (1, 0)))
    else:
        w_node = graph.get_attr("wg")
    if bias == "get_attr":
        bias_node: fx.Node = graph.get_attr("bg")
    elif bias == "placeholder":
        bias_node = graph.placeholder("b_ph")
    elif bias == "bad_shape":
        root.bad_b = nn.Parameter(torch.randn(8))
        bias_node = graph.get_attr("bad_b")
    elif bias == "bad_dtype":
        root.bad_b64 = nn.Parameter(torch.randn(16, dtype=torch.float64))
        bias_node = graph.get_attr("bad_b64")
    elif bias == "non_tensor":
        root.not_tensor = "text"
        bias_node = graph.get_attr("not_tensor")
    elif bias == "missing":
        bias_node = graph.get_attr("bg")
    elif bias == "meta":
        root.register_buffer("bad_meta", torch.empty(16, device="meta"))
        bias_node = graph.get_attr("bad_meta")
    elif bias == "sparse":
        root.register_buffer("bad_sparse", torch.randn(16).to_sparse())
        bias_node = graph.get_attr("bad_sparse")
    else:
        bias_node = graph.get_attr("bg")
    x_arg: Any = 2.0 if input_literal else x
    kwargs: dict[str, Any] = {"beta": beta, "alpha": alpha}
    if extra_kwargs:
        kwargs.update(extra_kwargs)
    if positional_beta_alpha:
        pos_args: tuple[Any, ...] = (
            (bias_node, x_arg, w_node, beta)
            if four_args
            else (bias_node, x_arg, w_node, beta, alpha)
        )
        if duplicate_kwargs:
            out = graph.create_node(
                "call_function",
                torch.ops.aten.addmm.default,
                pos_args,
                {"beta": beta, "alpha": alpha},
            )
        else:
            out = graph.call_function(torch.ops.aten.addmm.default, pos_args)
    else:
        out = graph.create_node(
            "call_function", torch.ops.aten.addmm.default, (bias_node, x_arg, w_node), kwargs
        )
    graph.output(out)
    gm = fx.GraphModule(root, graph)
    if weight_form == "missing_get_attr":
        w_node.args[0].target = "missing.weight"
    if bias == "missing":
        bias_node.target = "missing.bias"
    return gm


def test_resynthesize_addmm_declines_record_reasons() -> None:
    cases: list[tuple[fx.GraphModule, str]] = [
        (_single_addmm_gm(alpha=2), "alpha"),
        (_single_addmm_gm(beta=0.0), "beta"),
        (_single_addmm_gm(beta=True), "beta"),
        (_single_addmm_gm(extra_kwargs={"foo": 2}), "unsupported kwargs"),
        # MKT-1337: positional beta/alpha convert when both are 1 (positive
        # test below); every non-1 positional spelling declines like kwargs.
        (_single_addmm_gm(positional_beta_alpha=True, beta=0.0), "beta"),
        (_single_addmm_gm(positional_beta_alpha=True, alpha=2), "alpha"),
        (_single_addmm_gm(positional_beta_alpha=True, beta=True), "beta"),
        (_single_addmm_gm(positional_beta_alpha=True, four_args=True), "argument count"),
        (
            _single_addmm_gm(positional_beta_alpha=True, duplicate_kwargs=True),
            "both positionally",
        ),
        (_single_addmm_gm(beta="one"), "beta"),
        (_single_addmm_gm(beta=torch.tensor(2.0)), "beta"),
        # Fix round 1: a complex tensor scale declines recorded, never crashes .item().
        (_single_addmm_gm(beta=torch.tensor(1 + 0j)), "beta"),
        (_single_addmm_gm(beta=torch.tensor([1.0, 1.0])), "beta"),
        (_single_addmm_gm(beta=torch.tensor(True)), "beta"),
        (_single_addmm_gm(alpha=torch.empty((), device="meta")), "alpha"),
        (_single_addmm_gm(bias="placeholder"), "bias"),
        (_single_addmm_gm(bias="bad_shape"), "bias shape"),
        (_single_addmm_gm(bias="bad_dtype"), "dtype"),
        (_single_addmm_gm(bias="non_tensor"), "bias"),
        (_single_addmm_gm(weight_form="t_placeholder"), "weight"),
        (_single_addmm_gm(weight_form="permute_bad_dims"), "permute"),
        (_single_addmm_gm(weight_form="permute_extra_kwarg"), "permute"),
        (_single_addmm_gm(weight_form="missing_get_attr"), "weight"),
        (_single_addmm_gm(weight_form="literal"), "weight"),
        (_single_addmm_gm(weight_form="computed"), "weight"),
        (_single_addmm_gm(weight_form="t_malformed"), "weight"),
        (_single_addmm_gm(weight_form="non_tensor_weight"), "weight"),
        (_single_addmm_gm(weight_form="contiguous_bad_format"), "weight"),
        (_single_addmm_gm(weight_form="contiguous_dup_format"), "weight"),
        (_single_addmm_gm(weight_form="contiguous_extra_arg"), "weight"),
        (_single_addmm_gm(bias="missing"), "bias"),
        (_single_addmm_gm(bias="meta"), "meta"),
        (_single_addmm_gm(bias="sparse"), "sparse"),
        (_single_addmm_gm(static_x=True), "static"),
        (_single_addmm_gm(input_literal=True), "input"),
    ]
    for gm, needle in cases:
        nodes_before = [(n.op, str(n.target)) for n in gm.graph.nodes]
        declines: list[Any] = []
        assert resynthesize_linear_modules(gm, declines=declines) == 0
        assert [(n.op, str(n.target)) for n in gm.graph.nodes] == nodes_before
        assert len(declines) == 1
        assert declines[0].rule_name == "linear_resynthesis_declined"
        assert needle in declines[0].description


def test_resynthesize_addmm_declines_sparse_meta_and_degenerate_weights() -> None:
    def _gm_with_weight(weight: torch.Tensor) -> fx.GraphModule:
        root = nn.Module()
        root.register_buffer("wg", weight)
        root.bg = nn.Parameter(torch.randn(16))
        graph = fx.Graph()
        x = graph.placeholder("x")
        w_node = graph.call_function(torch.ops.aten.t.default, (graph.get_attr("wg"),))
        out = graph.call_function(
            torch.ops.aten.addmm.default, (graph.get_attr("bg"), x, w_node)
        )
        graph.output(out)
        return fx.GraphModule(root, graph)

    cases = [
        (torch.randn(16, 8).to_sparse(), "sparse"),
        (torch.empty(16, 8, device="meta"), "meta"),
        (torch.randn(16, 0), "degenerate"),
        (torch.randn(16, 8, 1), "2D"),
    ]
    for weight, needle in cases:
        declines: list[Any] = []
        assert resynthesize_linear_modules(_gm_with_weight(weight), declines=declines) == 0
        assert len(declines) == 1
        assert needle in declines[0].description


def test_resynthesize_mm_transformed_weight_decline_is_recorded() -> None:
    root = nn.Module()
    root.wg = nn.Parameter(torch.randn(16, 8))
    graph = fx.Graph()
    x = graph.placeholder("x")
    w_node = graph.call_function(
        torch.ops.aten.permute.default, (graph.get_attr("wg"), (0, 1))
    )
    out = graph.call_function(torch.ops.aten.mm.default, (x, w_node))
    graph.output(out)
    gm = fx.GraphModule(root, graph)

    declines: list[Any] = []
    assert resynthesize_linear_modules(gm, declines=declines) == 0
    assert len(declines) == 1
    assert "permute" in declines[0].description
    # An mm whose weight is a computed (non-transform) node is not a linear
    # candidate at all: no conversion and no decline noise.
    graph2 = fx.Graph()
    x2 = graph2.placeholder("x")
    root2 = nn.Module()
    root2.wg = nn.Parameter(torch.randn(16, 8))
    scaled = graph2.call_function(torch.ops.aten.mul.Tensor, (graph2.get_attr("wg"), 2.0))
    graph2.output(graph2.call_function(torch.ops.aten.mm.default, (x2, scaled)))
    gm2 = fx.GraphModule(root2, graph2)
    declines2: list[Any] = []
    assert resynthesize_linear_modules(gm2, declines=declines2) == 0
    assert declines2 == []

    def _mm_decline_gm(kind: str) -> fx.GraphModule:
        root_mm = nn.Module()
        root_mm.wg = nn.Parameter(torch.randn(16, 8))
        graph_mm = fx.Graph()
        x_mm = graph_mm.placeholder("x")
        if kind == "static":
            x_mm.meta["is_static_const"] = True
        t_mm = graph_mm.call_function(
            torch.ops.aten.t.default, (graph_mm.get_attr("wg"),)
        )
        if kind == "extra_arg":
            out_mm = graph_mm.call_function(torch.ops.aten.mm.default, (x_mm, t_mm, 1))
        elif kind == "literal_x":
            out_mm = graph_mm.call_function(torch.ops.aten.mm.default, (2.0, t_mm))
        elif kind == "kwargs":
            out_mm = graph_mm.create_node(
                "call_function", torch.ops.aten.mm.default, (x_mm, t_mm), {"foo": 1}
            )
        else:
            out_mm = graph_mm.call_function(torch.ops.aten.mm.default, (x_mm, t_mm))
            out_mm.args[0].meta["is_static_const"] = kind == "static"
        graph_mm.output(out_mm)
        return fx.GraphModule(root_mm, graph_mm)

    for kind, needle in [
        ("extra_arg", "argument count"),
        ("kwargs", "unsupported kwargs"),
        ("literal_x", "input"),
        ("static", "static"),
    ]:
        mm_declines: list[Any] = []
        assert resynthesize_linear_modules(_mm_decline_gm(kind), declines=mm_declines) == 0
        assert len(mm_declines) == 1
        assert needle in mm_declines[0].description


def test_resynthesize_mm_unresolvable_bias_add_declines() -> None:
    # A sole-user bias add whose get_attr cannot resolve declines the whole
    # candidate: converting bias-free would leave the graph referencing the
    # missing attribute through the surviving add.
    root = nn.Module()
    root.wg = nn.Parameter(torch.randn(16, 8))
    root.bg = nn.Parameter(torch.randn(16))
    graph = fx.Graph()
    x = graph.placeholder("x")
    t_node = graph.call_function(torch.ops.aten.t.default, (graph.get_attr("wg"),))
    mm = graph.call_function(torch.ops.aten.mm.default, (x, t_node))
    bias_node = graph.get_attr("bg")
    graph.output(graph.call_function(torch.ops.aten.add.Tensor, (mm, bias_node)))
    gm = fx.GraphModule(root, graph)
    bias_node.target = "missing.bias"

    declines: list[Any] = []
    assert resynthesize_linear_modules(gm, declines=declines) == 0
    assert len(declines) == 1
    assert "unresolvable bias get_attr" in declines[0].description
    assert not any(type(mod) is nn.Linear for mod in gm.modules())
    assert any(
        n.op == "call_function" and n.target == torch.ops.aten.add.Tensor
        for n in gm.graph.nodes
    )


def test_resynthesize_addmm_result_survives_deepcopy_and_state_dict_roundtrip() -> None:
    torch.manual_seed(1337)
    gm = _addmm_sibling_graph()
    x = torch.randn(4, 8)
    with torch.no_grad():
        ref = gm(x)
    assert resynthesize_linear_modules(gm) == 2

    twin = copy.deepcopy(gm)
    twin.load_state_dict(gm.state_dict())
    with torch.no_grad():
        out = twin(x)
    assert float((out - ref).abs().max()) <= 1e-6
    gm.graph.lint()


def test_resynthesize_addmm_shared_transform_does_not_rebind_owner() -> None:
    # MKT-1330 fix round 1: a t()/permute() node shared with a non-linear
    # user keeps the base gate.weight get_attr live, so the owning module
    # must not be rebound — the rebuilt Linear takes a fresh name instead.
    torch.manual_seed(1342)
    root = nn.Module()
    root.gate = nn.Linear(8, 16)
    graph = fx.Graph()
    x = graph.placeholder("x")
    w_node = graph.get_attr("gate.weight")
    t_node = graph.call_function(torch.ops.aten.t.default, (w_node,))
    addmm_out = graph.call_function(
        torch.ops.aten.addmm.default, (graph.get_attr("gate.bias"), x, t_node)
    )
    sum_out = graph.call_function(torch.sum, (t_node,))
    graph.output((addmm_out, sum_out))
    gm = fx.GraphModule(root, graph)
    original_gate = gm.gate
    original_weight = gm.gate.weight.detach().clone()
    sample = torch.randn(4, 8)
    with torch.no_grad():
        ref_addmm, ref_sum = gm(sample)

    assert resynthesize_linear_modules(gm) == 1

    # The owning module object and its parameter identity are preserved.
    assert gm.get_submodule("gate") is original_gate
    assert torch.equal(gm.gate.weight.detach(), original_weight)
    assert "gate.weight" in gm.state_dict()
    # The rebuilt Linear took the fresh name, never rebinding "gate".
    targets = [str(n.target) for n in gm.graph.nodes if n.op == "call_module"]
    assert targets == ["gate_0"]
    assert "gate_0.weight" in gm.state_dict()
    gm.graph.lint()
    with torch.no_grad():
        out_addmm, out_sum = gm(sample)
    assert float((out_addmm - ref_addmm).abs().max()) <= 1e-6
    assert float((out_sum - ref_sum).abs().max()) <= 1e-6


def test_resynthesize_mm_transform_of_computed_stays_silent() -> None:
    # An attention-spelling mm over a transformed computed tensor
    # (mm(q, t(computed_k))) is not a linear candidate: no conversion and
    # no decline event, for both aten and legacy mm targets.
    for target in (torch.ops.aten.mm.default, torch.mm):
        root = nn.Module()
        root.wg = nn.Parameter(torch.randn(16, 8))
        graph = fx.Graph()
        q = graph.placeholder("q")
        computed_k = graph.call_function(
            torch.ops.aten.unsqueeze.default, (graph.placeholder("k"), 0)
        )
        t_node = graph.call_function(torch.ops.aten.t.default, (computed_k,))
        graph.output(graph.call_function(target, (q, t_node)))
        gm = fx.GraphModule(root, graph)

        declines: list[Any] = []
        assert resynthesize_linear_modules(gm, declines=declines) == 0
        assert declines == []

    # A malformed transform node with no operand is likewise silent.
    root = nn.Module()
    graph = fx.Graph()
    q = graph.placeholder("q")
    empty_t = graph.call_function(torch.ops.aten.t.default, ())
    graph.output(graph.call_function(torch.ops.aten.mm.default, (q, empty_t)))
    gm = fx.GraphModule(root, graph)
    declines = []
    assert resynthesize_linear_modules(gm, declines=declines) == 0
    assert declines == []

    # A malformed contiguous wrapper with no operand is likewise silent.
    graph = fx.Graph()
    q = graph.placeholder("q")
    empty_c = graph.call_function(torch.ops.aten.contiguous.default, ())
    graph.output(graph.call_function(torch.ops.aten.mm.default, (q, empty_c)))
    gm = fx.GraphModule(nn.Module(), graph)
    declines = []
    assert resynthesize_linear_modules(gm, declines=declines) == 0
    assert declines == []


def test_resynthesize_addmm_positional_and_tensor_scale_forms_convert() -> None:
    # MKT-1337: full-schema positional beta/alpha and literal tensor
    # beta/alpha equal to 1 resynthesize exactly like the kwargs floats.
    # The pre-conversion graphs cannot execute (keyword-only ATen schema,
    # tensor literals in FX codegen), so references are eager-computed
    # from the same tensors.
    torch.manual_seed(1401)
    variants = [
        _single_addmm_gm(positional_beta_alpha=True),
        _single_addmm_gm(beta=torch.tensor(1.0), alpha=torch.tensor(1)),
    ]
    for gm in variants:
        x = torch.randn(4, 8)
        with torch.no_grad():
            ref = x @ gm.wg.detach().t() + gm.bg.detach()
        assert resynthesize_linear_modules(gm) == 1
        (lin,) = [mod for mod in gm.modules() if type(mod) is nn.Linear]
        assert torch.equal(lin.weight.detach(), gm.wg.detach().contiguous())
        assert torch.equal(lin.bias.detach(), gm.bg.detach())
        assert "simplified_linear.weight" in gm.state_dict()
        assert "simplified_linear.bias" in gm.state_dict()
        with torch.no_grad():
            assert float((gm(x) - ref).abs().max()) <= 1e-6
        twin = copy.deepcopy(gm)
        twin.load_state_dict(gm.state_dict())
        with torch.no_grad():
            assert float((twin(x) - ref).abs().max()) <= 1e-6
        gm.graph.lint()


def test_resynthesize_contiguous_clone_and_method_permute_weights() -> None:
    # MKT-1337 census forms: aten contiguous(t(w)), the decomposed
    # clone(permute(w), memory_format=contiguous), method
    # contiguous(t(w)) on an aten mm with a sole-user bias add, method
    # permute varargs, and contiguous of a direct [in, out] get_attr.
    torch.manual_seed(1402)
    root = nn.Module()
    root.wg = nn.Parameter(torch.randn(16, 8))
    root.bg = nn.Parameter(torch.randn(16))
    root.wu = nn.Parameter(torch.randn(16, 8))
    root.bu = nn.Parameter(torch.randn(16))
    root.wd = nn.Parameter(torch.randn(16, 8))
    root.bd = nn.Parameter(torch.randn(16))
    root.wp = nn.Parameter(torch.randn(16, 8))
    root.bp = nn.Parameter(torch.randn(16))
    root.wt = nn.Parameter(torch.randn(8, 16))
    root.bt = nn.Parameter(torch.randn(16))
    root.wc = nn.Parameter(torch.randn(16, 8))
    root.bc = nn.Parameter(torch.randn(16))
    graph = fx.Graph()
    x = graph.placeholder("x")
    gate_t = graph.call_function(torch.ops.aten.t.default, (graph.get_attr("wg"),))
    gate_c = graph.call_function(torch.ops.aten.contiguous.default, (gate_t,))
    gate = graph.call_function(
        torch.ops.aten.addmm.default, (graph.get_attr("bg"), x, gate_c)
    )
    up_p = graph.call_function(
        torch.ops.aten.permute.default, (graph.get_attr("wu"), [1, 0])
    )
    up_c = graph.call_function(
        torch.ops.aten.clone.default,
        (up_p,),
        {"memory_format": torch.contiguous_format},
    )
    up = graph.call_function(
        torch.ops.aten.addmm.default, (graph.get_attr("bu"), x, up_c)
    )
    down_t = graph.call_method("t", (graph.get_attr("wd"),))
    down_c = graph.call_method("contiguous", (down_t,))
    down_mm = graph.call_function(torch.ops.aten.mm.default, (x, down_c))
    down = graph.call_function(
        torch.ops.aten.add.Tensor, (down_mm, graph.get_attr("bd"))
    )
    mp = graph.call_method("permute", (graph.get_attr("wp"), 1, 0))
    mp_out = graph.call_function(
        torch.ops.aten.addmm.default, (graph.get_attr("bp"), x, mp)
    )
    direct_c = graph.call_function(
        torch.ops.aten.contiguous.default, (graph.get_attr("wt"),)
    )
    direct_out = graph.call_function(
        torch.ops.aten.addmm.default, (graph.get_attr("bt"), x, direct_c)
    )
    clone_t = graph.call_method("t", (graph.get_attr("wc"),))
    clone_m = graph.call_method(
        "clone", (clone_t,), {"memory_format": torch.contiguous_format}
    )
    clone_out = graph.call_function(
        torch.ops.aten.addmm.default, (graph.get_attr("bc"), x, clone_m)
    )
    total = gate
    for part in (up, down, mp_out, direct_out, clone_out):
        total = graph.call_function(operator.add, (total, part))
    graph.output(total)
    gm = fx.GraphModule(root, graph)
    sample = torch.randn(4, 8)
    with torch.no_grad():
        ref = gm(sample)

    assert resynthesize_linear_modules(gm) == 6
    linears = [mod for mod in gm.modules() if type(mod) is nn.Linear]
    assert len(linears) == 6
    weight_keys = {k for k in gm.state_dict() if k.endswith(".weight")}
    assert len(weight_keys) == 6
    with torch.no_grad():
        assert float((gm(sample) - ref).abs().max()) <= 1e-6
    twin = copy.deepcopy(gm)
    twin.load_state_dict(gm.state_dict())
    with torch.no_grad():
        assert float((twin(sample) - ref).abs().max()) <= 1e-6
    gm.graph.lint()


def test_resynthesize_clone_positional_memory_format() -> None:
    # Positional memory_format spelling of the clone wrapper (hand-built
    # FX; the ATen schema is keyword-only so the graph cannot execute
    # before conversion -- reference computed eagerly from the tensors).
    torch.manual_seed(1408)
    root = nn.Module()
    root.wg = nn.Parameter(torch.randn(16, 8))
    root.bg = nn.Parameter(torch.randn(16))
    graph = fx.Graph()
    x = graph.placeholder("x")
    t_node = graph.call_function(torch.ops.aten.t.default, (graph.get_attr("wg"),))
    clone_node = graph.call_function(
        torch.ops.aten.clone.default, (t_node, torch.contiguous_format)
    )
    graph.output(
        graph.call_function(
            torch.ops.aten.addmm.default, (graph.get_attr("bg"), x, clone_node)
        )
    )
    gm = fx.GraphModule(root, graph)
    sample = torch.randn(4, 8)
    with torch.no_grad():
        ref = sample @ root.wg.detach().t() + root.bg.detach()
    assert resynthesize_linear_modules(gm) == 1
    with torch.no_grad():
        assert float((gm(sample) - ref).abs().max()) <= 1e-6
    gm.graph.lint()


def test_resynthesize_shared_contiguous_wrapper_does_not_rebind_owner() -> None:
    # MKT-1337: the MKT-1330 sole-user closure covers the wrapper too --
    # a contiguous node shared with a non-linear user keeps gate.weight
    # live, so the rebuilt Linear takes a fresh name.
    torch.manual_seed(1403)
    root = nn.Module()
    root.gate = nn.Linear(8, 16)
    graph = fx.Graph()
    x = graph.placeholder("x")
    t_node = graph.call_function(
        torch.ops.aten.t.default, (graph.get_attr("gate.weight"),)
    )
    c_node = graph.call_function(torch.ops.aten.contiguous.default, (t_node,))
    addmm_out = graph.call_function(
        torch.ops.aten.addmm.default, (graph.get_attr("gate.bias"), x, c_node)
    )
    sum_out = graph.call_function(torch.sum, (c_node,))
    graph.output((addmm_out, sum_out))
    gm = fx.GraphModule(root, graph)
    original_gate = gm.gate
    sample = torch.randn(4, 8)
    with torch.no_grad():
        ref_addmm, ref_sum = gm(sample)

    assert resynthesize_linear_modules(gm) == 1
    assert gm.get_submodule("gate") is original_gate
    targets = [str(n.target) for n in gm.graph.nodes if n.op == "call_module"]
    assert targets == ["gate_0"]
    assert "gate.weight" in gm.state_dict()
    assert "gate_0.weight" in gm.state_dict()
    gm.graph.lint()
    with torch.no_grad():
        out_addmm, out_sum = gm(sample)
    assert float((out_addmm - ref_addmm).abs().max()) <= 1e-6
    assert float((out_sum - ref_sum).abs().max()) <= 1e-6


def test_resynthesize_direct_tensor_weights_identity_gate() -> None:
    # MKT-1337: a direct tensor initializer weight materializes only
    # under owning-module identity (orig meta, nn_module_stack meta, or
    # a *.bias get_attr path); identity-less direct weights decline.
    torch.manual_seed(1404)

    def _direct_graph(
        *,
        weight: torch.Tensor,
        bias: torch.Tensor,
        meta: dict[str, Any] | None = None,
        weight_form: str = "direct",
        bias_get_attr: bool = False,
    ) -> tuple[fx.GraphModule, torch.Tensor, torch.Tensor]:
        root = nn.Module()
        bias_ref = bias
        if bias_get_attr:
            root.gate = nn.Linear(8, 16)
            bias_ref = root.gate.bias.detach().clone()
        graph = fx.Graph()
        x = graph.placeholder("x")
        bias_arg: Any = graph.get_attr("gate.bias") if bias_get_attr else bias
        w_arg: Any = weight
        if weight_form == "t":
            w_arg = graph.call_function(torch.ops.aten.t.default, (weight,))
        elif weight_form == "contiguous":
            w_arg = graph.call_function(torch.ops.aten.contiguous.default, (weight,))
        out = graph.call_function(torch.ops.aten.addmm.default, (bias_arg, x, w_arg))
        if meta:
            out.meta.update(meta)
        graph.output(out)
        return fx.GraphModule(root, graph), weight, bias_ref

    sample = torch.randn(4, 8)

    # orig_module_name identity (also carries a direct tensor bias).
    w_in_out = torch.randn(8, 16)
    b_lit = torch.randn(16)
    gm, _, _ = _direct_graph(
        weight=w_in_out, bias=b_lit, meta={"orig_module_name": "gate_head"}
    )
    with torch.no_grad():
        ref = sample @ w_in_out + b_lit
    assert resynthesize_linear_modules(gm) == 1
    assert tuple(gm.get_submodule("gate_head").weight.shape) == (16, 8)
    assert torch.equal(gm.gate_head.weight.detach(), w_in_out.t().contiguous())
    assert torch.equal(gm.gate_head.bias.detach(), b_lit)
    assert "gate_head.weight" in gm.state_dict()
    with torch.no_grad():
        assert float((gm(sample) - ref).abs().max()) <= 1e-6
    twin = copy.deepcopy(gm)
    twin.load_state_dict(gm.state_dict())
    with torch.no_grad():
        assert float((twin(sample) - ref).abs().max()) <= 1e-6
    gm.graph.lint()

    # nn_module_stack identity, dict / list / str spellings.
    stack_cases: list[tuple[Any, str]] = [
        (
            {"L__self__": ("", "DirectM"), "7": ("gate", "torch.nn.modules.linear.Linear")},
            "gate",
        ),
        ([123, ("up", "X")], "up"),
        ("down", "down"),
    ]
    for stack, expected_name in stack_cases:
        gm_s, w_s, b_s = _direct_graph(
            weight=w_in_out, bias=b_lit, meta={"nn_module_stack": stack}
        )
        with torch.no_grad():
            ref_s = sample @ w_s + b_s
        assert resynthesize_linear_modules(gm_s) == 1
        assert hasattr(gm_s, expected_name)
        with torch.no_grad():
            assert float((gm_s(sample) - ref_s).abs().max()) <= 1e-6
        gm_s.graph.lint()

    # *.bias get_attr identity names (and rebinds) the owning module.
    gm_b, w_b, b_b = _direct_graph(weight=w_in_out, bias=b_lit, bias_get_attr=True)
    with torch.no_grad():
        ref_b = sample @ w_b + b_b
    assert resynthesize_linear_modules(gm_b) == 1
    targets_b = [str(n.target) for n in gm_b.graph.nodes if n.op == "call_module"]
    assert targets_b == ["gate"]
    assert torch.equal(gm_b.gate.weight.detach(), w_b.t().contiguous())
    assert torch.equal(gm_b.gate.bias.detach(), b_b)
    with torch.no_grad():
        assert float((gm_b(sample) - ref_b).abs().max()) <= 1e-6

    # Identity-less direct weight: recorded decline, graph unchanged.
    gm_n, _, _ = _direct_graph(weight=w_in_out, bias=b_lit)
    nodes_before = [(n.op, str(n.target)) for n in gm_n.graph.nodes]
    declines: list[Any] = []
    assert resynthesize_linear_modules(gm_n, declines=declines) == 0
    assert [(n.op, str(n.target)) for n in gm_n.graph.nodes] == nodes_before
    assert len(declines) == 1
    assert "identity" in declines[0].description
    assert not any(type(mod) is nn.Linear for mod in gm_n.modules())

    # t()/contiguous() of a direct tensor under identity.
    w_out_in = torch.randn(16, 8)
    gm_t, _, _ = _direct_graph(
        weight=w_out_in,
        bias=b_lit,
        meta={"orig_module_name": "tp"},
        weight_form="t",
    )
    with torch.no_grad():
        ref_t = sample @ w_out_in.t() + b_lit
    assert resynthesize_linear_modules(gm_t) == 1
    assert torch.equal(gm_t.tp.weight.detach(), w_out_in.contiguous())
    with torch.no_grad():
        assert float((gm_t(sample) - ref_t).abs().max()) <= 1e-6

    gm_c, _, _ = _direct_graph(
        weight=w_in_out,
        bias=b_lit,
        meta={"orig_module_name": "cp"},
        weight_form="contiguous",
    )
    with torch.no_grad():
        ref_c = sample @ w_in_out + b_lit
    assert resynthesize_linear_modules(gm_c) == 1
    assert torch.equal(gm_c.cp.weight.detach(), w_in_out.t().contiguous())
    with torch.no_grad():
        assert float((gm_c(sample) - ref_c).abs().max()) <= 1e-6

    # Direct tensor bias with a get_attr weight needs no extra identity.
    root_d = nn.Module()
    root_d.wt = nn.Parameter(torch.randn(8, 16))
    graph_d = fx.Graph()
    x_d = graph_d.placeholder("x")
    out_d = graph_d.call_function(
        torch.ops.aten.addmm.default, (b_lit, x_d, graph_d.get_attr("wt"))
    )
    graph_d.output(out_d)
    gm_d = fx.GraphModule(root_d, graph_d)
    with torch.no_grad():
        ref_d = sample @ root_d.wt.detach() + b_lit
    assert resynthesize_linear_modules(gm_d) == 1
    (lin_d,) = [mod for mod in gm_d.modules() if type(mod) is nn.Linear]
    assert torch.equal(lin_d.bias.detach(), b_lit)
    with torch.no_grad():
        assert float((gm_d(sample) - ref_d).abs().max()) <= 1e-6

    # Direct tensor mm weight: converts under identity, declines without.
    for meta, expected in [
        ({"orig_module_name": "proj"}, 1),
        (None, 0),
    ]:
        graph_m = fx.Graph()
        x_m = graph_m.placeholder("x")
        mm_node = graph_m.call_function(torch.ops.aten.mm.default, (x_m, w_in_out))
        if meta:
            mm_node.meta.update(meta)
        graph_m.output(mm_node)
        gm_m = fx.GraphModule(nn.Module(), graph_m)
        declines_m: list[Any] = []
        assert resynthesize_linear_modules(gm_m, declines=declines_m) == expected
        if expected == 0:
            assert len(declines_m) == 1
            assert "identity" in declines_m[0].description
        else:
            with torch.no_grad():
                assert float((gm_m(sample) - (sample @ w_in_out)).abs().max()) <= 1e-6

    # Identity on the mm node, bias-add target carries none and the bias
    # is a loose get_attr (not *.bias): fix round 1 pins that naming reads
    # the conversion (mm) node's identity -- the gate's source -- so the
    # module keeps the protection-visible name "projb" instead of a
    # generated simplified_linear, and the call meta carries it too.
    root_mb = nn.Module()
    root_mb.bd = nn.Parameter(torch.randn(16))
    graph_mb = fx.Graph()
    x_mb = graph_mb.placeholder("x")
    mm_mb = graph_mb.call_function(torch.ops.aten.mm.default, (x_mb, w_in_out))
    mm_mb.meta.update({"orig_module_name": "projb"})
    out_mb = graph_mb.call_function(
        torch.ops.aten.add.Tensor, (mm_mb, graph_mb.get_attr("bd"))
    )
    graph_mb.output(out_mb)
    gm_mb = fx.GraphModule(root_mb, graph_mb)
    with torch.no_grad():
        ref_mb = sample @ w_in_out + root_mb.bd.detach()
    assert resynthesize_linear_modules(gm_mb) == 1
    targets_mb = [str(n.target) for n in gm_mb.graph.nodes if n.op == "call_module"]
    assert targets_mb == ["projb"]
    lin_mb = gm_mb.get_submodule("projb")
    assert type(lin_mb) is nn.Linear and lin_mb.bias is not None
    assert torch.equal(lin_mb.weight.detach(), w_in_out.t().contiguous())
    assert torch.equal(lin_mb.bias.detach(), root_mb.bd.detach())
    assert "projb.weight" in gm_mb.state_dict()
    assert "projb.bias" in gm_mb.state_dict()
    (call_mb,) = [n for n in gm_mb.graph.nodes if n.op == "call_module"]
    assert call_mb.meta.get("orig_module_name") == "projb"
    with torch.no_grad():
        assert float((gm_mb(sample) - ref_mb).abs().max()) <= 1e-6
    gm_mb.graph.lint()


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
    emitter branch can only be reached by a rule set that keeps it (the
    names seam: every standard name except ``redundant_contiguous``).
    The contiguous feeds a registry-known consumer: since MKT-210 a contiguous
    with an opaque consumer never reaches the e-graph at all.
    """
    from markat.egraph import _rs_bridge as bridge_module

    names = [
        name
        for name in bridge_module.standard_rule_names()
        if name != "redundant_contiguous"
    ]
    monkeypatch.setattr(pass_runner_module, "standard_rule_names", lambda: names)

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
    silently dropped or mis-emitted. The names-driven pass cannot inject a
    custom rule any more, so the seam is an engine whose ``saturate``
    merges a ``mystery`` node into the neg class (the old custom rule's
    exact effect) and reports it as triggered.
    """
    from markat.egraph._rs_bridge import EGraphEngine

    class _MysteryEngine(EGraphEngine):
        def saturate(self, rules, max_iterations=8, node_limit=2500):
            triggered = super().saturate(
                rules, max_iterations=max_iterations, node_limit=node_limit
            )
            for cid, view in list(self.classes.items()):
                if any(node.op == "neg" for node in view.nodes):
                    mystery = self.add(ENode("mystery", ()), view.meta)
                    self.merge(cid, mystery)
                    self.rebuild()
                    break
            return [*triggered, "mystery_rule"]

    monkeypatch.setattr(pass_runner_module, "make_egraph", _MysteryEngine)

    root = nn.Module()
    graph = fx.Graph()
    x = graph.placeholder("x")
    neg = graph.call_function(operator.neg, (x,))
    graph.output(neg)
    gm = fx.GraphModule(root, graph)

    with pytest.raises(RuntimeError, match="Unknown ENode op"):
        run_egraph_simplification(
            gm,
            config=AlgebraicConfig(enabled=True, unified_egraph_mode=False),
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


def test_resynthesis_names_folded_weight_linear_from_bias_path() -> None:
    """MKT-1342: a folded-constant weight keeps its owner's name via the bias.

    After an e-graph splice the weight operand is a ``_folded_const_N``
    buffer with no ``*.weight`` path; naming the rebuilt Linear from the
    ``*.bias`` get_attr path preserves name-based precision protection
    (the default protected patterns include ``action_head``).
    """
    torch.manual_seed(113)
    root = nn.Module()
    root.action_head = nn.Linear(8, 16)
    root.register_buffer("_folded_const_0", torch.randn(8, 16))
    g = fx.Graph()
    x = g.placeholder("x")
    w = g.get_attr("_folded_const_0")
    b = g.get_attr("action_head.bias")
    mm = g.call_function(torch.matmul, (x, w))
    out = g.call_function(operator.add, (mm, b))
    g.output(out)
    gm = fx.GraphModule(root, g)
    folded = root._folded_const_0.clone()
    bias = root.action_head.bias.detach().clone()
    assert resynthesize_linear_modules(gm) == 1
    rebuilt = gm.action_head
    assert isinstance(rebuilt, nn.Linear)
    assert rebuilt.in_features == 8 and rebuilt.out_features == 16
    assert torch.allclose(rebuilt.weight.detach(), folded.t().contiguous())
    assert torch.allclose(rebuilt.bias.detach(), bias)
    sample = torch.randn(3, 8)
    with torch.no_grad():
        assert torch.allclose(gm(sample), sample @ folded + bias, atol=1e-6)


def test_simplify_export_frontend_reaches_horizontal_fusion_and_quantization() -> None:
    """``frontend='export'`` reaches fusion and quantization.

    MKT-1342: the ATen elementwise lift lets the e-graph fire
    ``double_affine_branch_merge`` on the exported sibling linears
    (``q(x) + k(x) + v(x)``), subsuming the sibling-linear horizontal
    fusion that previously only fired because the e-graph could not see
    the ATen adds. The BN fusion and quantization pins are unchanged.
    """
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
        unified_egraph_mode=False,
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
    # The sibling merge now happens inside the e-graph (MKT-1342); the
    # horizontal pass then correctly finds nothing left to fuse.
    assert any("double_affine_branch_merge" in rule for rule in rules), rules
    assert "sibling_linear_fusion" not in rules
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
