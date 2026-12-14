"""Rewrite tests for the MKT-205 tensor-contraction algebra.

Every new rule's positive and negative paths, plus both cost-model outcomes of
the concat/matmul fuse-fission pair.
"""

from __future__ import annotations

import pytest
import torch
import torch.fx as fx

from markat.config import HardwareProfile
from markat.cost_model import RooflineCostModel
from markat.egraph import _rs_bridge
from markat.egraph.core import ClassMeta, ENode
from markat.egraph.extract import MAX_EXACT_EXPANSIONS, extract_best_with_stats
from markat.egraph.pass_runner import _make_enode_cost_fn, _split_component_bounds

HAVE_RS = _rs_bridge.rust_extension_available()
ENGINES = ["rust"] if HAVE_RS else []

def _engine(name: str = "rust"):
    if not HAVE_RS:  # pragma: no cover - parametrization skips it
        raise RuntimeError("the Rust engine was requested but is not installed")
    return _rs_bridge.EGraphEngine()


def _leaf(eg, name: str, shape, const: bool = False) -> int:
    return eg.add(
        ENode("leaf", (), (name,)),
        ClassMeta(shape=shape, dtype=torch.float32, is_const=const),
    )


def _considered_ops(eg, cost_fn, roots) -> list[str]:
    # Pin the exact solver's work-unit budget (MKT-1393) so the choice
    # assertion can never flake into the greedy fallback under host load.
    best, solution = extract_best_with_stats(
        eg, cost_fn, roots, max_exact_nodes=10_000, max_expansions=MAX_EXACT_EXPANSIONS
    )
    assert solution.exact
    return [best[cid][1].op for cid in best if cid in best]


# -- conv2d ------------------------------------------------------------------


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("biased", [True, False])
def test_conv2d_1x1_rule_adds_the_matmul_representation(engine, biased) -> None:
    eg = _engine(engine)
    x = _leaf(eg, "x", (2, 4, 3, 5))
    w = _leaf(eg, "w", (6, 4, 1, 1), const=True)
    args = (x, w) if not biased else (x, w, _leaf(eg, "b", (6,), const=True))
    conv = eg.add(
        ENode("conv2d", args, (1, 1, 0, 0, 1, 1, 1)),
        ClassMeta(shape=(2, 6, 3, 5), dtype=torch.float32),
    )
    rule_name = "conv2d_1x1_bias_to_matmul" if biased else "conv2d_1x1_to_matmul"
    triggered = eg.saturate([rule_name], max_iterations=3)
    assert triggered == [rule_name]
    ops = {node.op for node in eg.classes[eg.find(conv)].nodes}
    assert "conv2d" in ops and "permute" in ops
    matmul_classes = [
        ec for ec in eg.classes.values() if any(node.op == "matmul" for node in ec.nodes)
    ]
    assert matmul_classes
    assert eg.classes[eg.find(conv)].meta.shape == (2, 6, 3, 5)


def test_repeated_matmul_slice_is_not_pruned_by_a_shared_consumer() -> None:
    """The guard attribute marks only single-consumer matmul slices as prunable."""

    for engine in ENGINES:
        eg = _engine(engine)
        x = _leaf(eg, "x", (4, 16))
        w = _leaf(eg, "w", (16, 64), const=True)
        mm = eg.add(ENode("matmul", (x, w)), ClassMeta(shape=(4, 64)))
        sliced = eg.add(
            ENode("slice", (mm,), (1, 0, 8, 0)), ClassMeta(shape=(4, 8))
        )
        eg.saturate(["slice_matmul"], max_iterations=3)
        assert eg.find(sliced) != eg.find(mm)


# -- cost-model-driven fuse vs split ----------------------------------------


def _concat_matmul_graph(eg, shared_cat: bool):
    x = _leaf(eg, "x", (64, 512))
    y = _leaf(eg, "y", (64, 512))
    wx = _leaf(eg, "wx", (512, 64), const=True)
    wy = _leaf(eg, "wy", (512, 64), const=True)
    cat_x = eg.add(
        ENode("cat", (x, y), (1,)), ClassMeta(shape=(64, 1024), dtype=torch.float32)
    )
    cat_w = eg.add(
        ENode("cat", (wx, wy), (0,)),
        ClassMeta(shape=(1024, 64), dtype=torch.float32),
    )
    mm = eg.add(
        ENode("matmul", (cat_x, cat_w)),
        ClassMeta(shape=(64, 64), dtype=torch.float32),
    )
    roots = [mm]
    if shared_cat:
        roots.append(cat_x)
    return roots


@pytest.mark.parametrize("engine", ENGINES)
def test_cost_model_prefers_split_when_the_concat_is_not_shared(engine) -> None:
    eg = _engine(engine)
    roots = _concat_matmul_graph(eg, shared_cat=False)
    eg.saturate(
        ["concat_matmul_fuse", "concat_matmul_split"],
        max_iterations=3,
    )
    cost = _make_enode_cost_fn(RooflineCostModel(HardwareProfile()))
    ops = _considered_ops(eg, cost, roots)
    assert ops.count("matmul") == 2
    assert "add" in ops
    assert "cat" not in ops


@pytest.mark.parametrize("engine", ENGINES)
def test_cost_model_prefers_fusion_when_the_concat_is_shared(engine) -> None:
    eg = _engine(engine)
    roots = _concat_matmul_graph(eg, shared_cat=True)
    eg.saturate(
        ["concat_matmul_fuse", "concat_matmul_split"],
        max_iterations=3,
    )
    cost = _make_enode_cost_fn(RooflineCostModel(HardwareProfile()))
    ops = _considered_ops(eg, cost, roots)
    assert ops.count("matmul") == 1
    assert "add" not in ops
    # The shared input concat and the constant weight concat both ship.
    assert ops.count("cat") == 2


# -- rule guard paths --------------------------------------------------------


def _class_shapes(eg, cid):
    return eg.classes[eg.find(cid)].meta.shape


def test_concat_rules_reject_wrong_shapes_and_axes() -> None:
    for engine in ENGINES:
        eg = _engine(engine)
        x = _leaf(eg, "x", (4, 8))
        y = _leaf(eg, "y", (4, 8))
        wx = _leaf(eg, "wx", (8, 16), const=True)
        wy = _leaf(eg, "wy", (8, 16), const=True)
        cat_x = eg.add(ENode("cat", (x, y), (0,)), ClassMeta(shape=(8, 8)))
        cat_w = eg.add(ENode("cat", (wx, wy), (0,)), ClassMeta(shape=(16, 16)))
        mm = eg.add(ENode("matmul", (cat_x, cat_w)), ClassMeta(shape=(8, 16)))
        eg.saturate(["concat_matmul_fuse"], max_iterations=2)
        assert _class_shapes(eg, mm) == (8, 16)
        assert len(eg.classes[eg.find(mm)].nodes) == 1

        # A cat node of the wrong arity/attrs is skipped, not raised on.
        eg2 = _engine(engine)
        a = _leaf(eg2, "a", (4, 8))
        b = _leaf(eg2, "b", (4, 8))
        w = _leaf(eg2, "w", (8, 16), const=True)
        cat_a = eg2.add(
            ENode("cat", (a, b), (1, "x")), ClassMeta(shape=(4, 16))
        )
        eg2.add(ENode("matmul", (cat_a, w)), ClassMeta(shape=(4, 16)))
        eg2.saturate(["concat_matmul_fuse"], max_iterations=2)

    # The valid graph fires by rule name (saturate form of the deleted
    # direct ``apply_fn`` probe; a wrong-class probe is pattern-level now).
    eg = _engine()
    x = _leaf(eg, "x", (4, 8))
    y = _leaf(eg, "y", (4, 8))
    wx = _leaf(eg, "wx", (8, 16), const=True)
    wy = _leaf(eg, "wy", (8, 16), const=True)
    cat_x = eg.add(ENode("cat", (x, y), (1,)), ClassMeta(shape=(4, 16)))
    cat_w = eg.add(ENode("cat", (wx, wy), (0,)), ClassMeta(shape=(16, 16)))
    eg.add(ENode("matmul", (cat_x, cat_w)), ClassMeta(shape=(4, 16)))
    assert eg.saturate(["concat_matmul_fuse"], max_iterations=2) == ["concat_matmul_fuse"]


def test_matmul_concat_fuse_guard_paths() -> None:
    rule = "matmul_concat_fuse"
    eg = _engine()
    x = _leaf(eg, "x", (4, 8))
    w1 = _leaf(eg, "w1", (8, 16), const=True)
    w2 = _leaf(eg, "w2", (8, 16), const=True)
    m1 = eg.add(ENode("matmul", (x, w1)), ClassMeta(shape=(4, 16)))
    m2 = eg.add(ENode("matmul", (x, w2)), ClassMeta(shape=(4, 16)))
    eg.add(ENode("cat", (m1, m2), (0,)), ClassMeta(shape=(8, 16)))
    assert eg.saturate([rule], max_iterations=3) == []
    eg.add(ENode("cat", (m1, m2), (1,)), ClassMeta(shape=(4, 32)))
    assert eg.saturate([rule], max_iterations=3) == [rule]
    # Unknown weight extents decline.
    u1 = eg.add(ENode("leaf", (), ("u1",)), ClassMeta(shape=None))
    u2 = eg.add(ENode("leaf", (), ("u2",)), ClassMeta(shape=None))
    um1 = eg.add(ENode("matmul", (x, u1)), ClassMeta(shape=None))
    um2 = eg.add(ENode("matmul", (x, u2)), ClassMeta(shape=None))
    eg.add(ENode("cat", (um1, um2), (1,)), ClassMeta(shape=None))
    assert eg.saturate([rule], max_iterations=3) == []


def test_slice_matmul_guard_paths() -> None:
    rule = "slice_matmul"
    eg = _engine()
    x = _leaf(eg, "x", (4, 128))
    w = _leaf(eg, "w", (128, 256), const=True)
    mm = eg.add(ENode("matmul", (x, w)), ClassMeta(shape=(4, 256)))
    eg.add(ENode("slice", (mm,), (1, 0, 32, 1)), ClassMeta(shape=(4, 32)))
    assert eg.saturate([rule], max_iterations=3) == [rule]
    # A wrong-axis slice and a malformed attribute list decline.
    eg.add(ENode("slice", (mm,), (0, 0, 2, 1)), ClassMeta(shape=(2, 256)))
    assert eg.saturate([rule], max_iterations=3) == []
    eg.add(ENode("slice", (mm,), ("1", 0, 2, 1)), ClassMeta(shape=(4, 2)))
    assert eg.saturate([rule], max_iterations=3) == []
    eg.add(ENode("slice", (mm,), (1, 0, 2)), ClassMeta(shape=(4, 2)))
    assert eg.saturate([rule], max_iterations=3) == []
    # A slice of a non-matmul class declines.
    other = _leaf(eg, "o", (4, 256))
    eg.add(ENode("slice", (other,), (1, 0, 32, 1)), ClassMeta(shape=(4, 32)))
    assert eg.saturate([rule], max_iterations=3) == []
    # A non-2-D weight declines.
    flat = _leaf(eg, "f", (256,), const=True)
    mm_flat = eg.add(ENode("matmul", (x, flat)), ClassMeta(shape=(4,)))
    eg.add(ENode("slice", (mm_flat,), (1, 0, 32, 1)), ClassMeta(shape=(4,)))
    assert eg.saturate([rule], max_iterations=3) == []


def test_conv_rule_rejects_unlike_metadata_and_wrong_attributes() -> None:
    rule = "conv2d_1x1_to_matmul"
    eg = _engine()
    x = _leaf(eg, "x", (2, 8, 5, 7))
    w = _leaf(eg, "w", (8, 8, 1, 1), const=True)
    eg.add(
        ENode("conv2d", (x, w), (1, 1, 0, 0, 1, 1, 1)),
        ClassMeta(shape=(2, 8, 5, 7)),
    )
    assert eg.saturate([rule], max_iterations=3) == [rule]
    # Malformed attributes (wrong count or non-integers) decline.
    eg.add(ENode("conv2d", (x, w), (1, 1, 0)), ClassMeta(shape=(2, 8, 5, 7)))
    assert eg.saturate([rule], max_iterations=3) == []
    eg.add(ENode("conv2d", (x, w), ("1", 1, 0, 0, 1, 1, 1)), ClassMeta(shape=(2, 8, 5, 7)))
    assert eg.saturate([rule], max_iterations=3) == []
    # A rank-3 operand declines.
    x3 = _leaf(eg, "x3", (2, 8, 7))
    eg.add(ENode("conv2d", (x3, w), (1, 1, 0, 0, 1, 1, 1)), ClassMeta(shape=None))
    assert eg.saturate([rule], max_iterations=3) == []


# -- remaining guard paths ---------------------------------------------------


def test_concat_rule_guard_matrix() -> None:
    """Every ``_concat_matmul_*`` guard rejects its own malformed input."""
    fuse = "concat_matmul_fuse"
    split = "concat_matmul_split"

    def _graph(x_shape, y_shape, wx_shape, wy_shape, cat_dim=1):
        eg = _engine()
        x = _leaf(eg, "x", x_shape)
        y = _leaf(eg, "y", y_shape)
        wx = _leaf(eg, "wx", wx_shape, const=True)
        wy = _leaf(eg, "wy", wy_shape, const=True)
        cat_x = eg.add(ENode("cat", (x, y), (cat_dim,)), ClassMeta(shape=None))
        cat_w = eg.add(ENode("cat", (wx, wy), (0,)), ClassMeta(shape=None))
        mm = eg.add(ENode("matmul", (cat_x, cat_w)), ClassMeta(shape=None))
        return eg, mm, {"x": x, "y": y, "wx": wx, "wy": wy}

    # Unknown operand shapes.
    eg, mm, subst = _graph(None, (4, 8), (8, 16), (8, 16))
    assert eg.saturate([fuse], max_iterations=2) == []
    assert eg.saturate([split], max_iterations=2) == []
    # Mismatched batch extents.
    eg, mm, subst = _graph((4, 8), (5, 8), (8, 16), (8, 16))
    assert eg.saturate([fuse], max_iterations=2) == []
    assert eg.saturate([split], max_iterations=2) == []
    # Mismatched contraction extents.
    eg, mm, subst = _graph((4, 8), (4, 8), (8, 16), (9, 16))
    assert eg.saturate([fuse], max_iterations=2) == []
    assert eg.saturate([split], max_iterations=2) == []
    # Mismatched output widths.
    eg, mm, subst = _graph((4, 8), (4, 8), (8, 16), (8, 17))
    assert eg.saturate([fuse], max_iterations=2) == []
    # Rank-1 operands and 3-D weights are not the 2-D form.
    eg, mm, subst = _graph((8,), (8,), (8, 16), (8, 16))
    assert eg.saturate([fuse], max_iterations=2) == []
    assert eg.saturate([split], max_iterations=2) == []
    eg, mm, subst = _graph((4, 8), (4, 8), (8, 4, 4), (8, 16))
    assert eg.saturate([fuse], max_iterations=2) == []
    assert eg.saturate([split], max_iterations=2) == []
    # A cat node with a non-integer dim attribute is not usable (fresh
    # graph: the shared _graph above is itself a valid fuse instance).
    eg = _engine()
    x = _leaf(eg, "x", (4, 8))
    y = _leaf(eg, "y", (4, 8))
    wx = _leaf(eg, "wx", (8, 16), const=True)
    wy = _leaf(eg, "wy", (8, 16), const=True)
    weird = eg.add(ENode("cat", (x, y), ("1",)), ClassMeta(shape=(4, 16)))
    weird_w = eg.add(ENode("cat", (wx, wy), ("0",)), ClassMeta(shape=(16, 16)))
    eg.add(ENode("matmul", (weird, weird_w)), ClassMeta(shape=(4, 16)))
    assert eg.saturate([fuse], max_iterations=2) == []


def test_matmul_concat_guard_matrix() -> None:
    rule = "matmul_concat_fuse"
    # Unknown shapes.
    eg = _engine()
    x = _leaf(eg, "x", None)
    w1 = _leaf(eg, "w1", None, const=True)
    w2 = _leaf(eg, "w2", None, const=True)
    m1 = eg.add(ENode("matmul", (x, w1)), ClassMeta(shape=None))
    m2 = eg.add(ENode("matmul", (x, w2)), ClassMeta(shape=None))
    cat = eg.add(ENode("cat", (m1, m2), (1,)), ClassMeta(shape=None))
    assert eg.saturate([rule], max_iterations=3) == []
    # Mismatched contraction extents.
    eg = _engine()
    x = _leaf(eg, "x", (4, 8))
    w1 = _leaf(eg, "w1", (8, 16), const=True)
    w2 = _leaf(eg, "w2", (9, 16), const=True)
    m1 = eg.add(ENode("matmul", (x, w1)), ClassMeta(shape=(4, 16)))
    m2 = eg.add(ENode("matmul", (x, w2)), ClassMeta(shape=(4, 16)))
    eg.add(ENode("cat", (m1, m2), (1,)), ClassMeta(shape=(4, 32)))
    assert eg.saturate([rule], max_iterations=3) == []
    # A cat whose branch does not use this x declines.
    other = _leaf(eg, "other", (4, 8))
    m2b = eg.add(ENode("matmul", (other, w2)), ClassMeta(shape=(4, 16)))
    eg.add(ENode("cat", (m1, m2b), (1,)), ClassMeta(shape=(4, 32)))
    assert eg.saturate([rule], max_iterations=3) == []
    # A 3-D weight is not a matrix.
    eg3 = _engine()
    x3 = _leaf(eg3, "x3", (4, 8))
    t1 = _leaf(eg3, "t1", (8, 4, 4), const=True)
    t2 = _leaf(eg3, "t2", (8, 16), const=True)
    m4 = eg3.add(ENode("matmul", (x3, t1)), ClassMeta(shape=(4, 4, 4)))
    m5 = eg3.add(ENode("matmul", (x3, t2)), ClassMeta(shape=(4, 16)))
    eg3.add(ENode("cat", (m4, m5), (1,)), ClassMeta(shape=(4, 20)))
    assert eg3.saturate([rule], max_iterations=3) == []
    # A cat whose first branch does not use this x declines.
    first_other = _leaf(eg3, "first_other", (4, 8))
    m6 = eg3.add(ENode("matmul", (first_other, t2)), ClassMeta(shape=(4, 16)))
    m7 = eg3.add(ENode("matmul", (x3, t2)), ClassMeta(shape=(4, 16)))
    eg3.add(ENode("cat", (m6, m7), (1,)), ClassMeta(shape=(4, 32)))
    assert eg3.saturate([rule], max_iterations=3) == []
    eg3.add(ENode("cat", (m7, m6), (1,)), ClassMeta(shape=(4, 32)))
    assert eg3.saturate([rule], max_iterations=3) == []
    # Unknown output widths decline.
    v1 = _leaf(eg, "v1", None, const=True)
    m3 = eg.add(ENode("matmul", (x, v1)), ClassMeta(shape=(4, 16)))
    eg.add(ENode("cat", (m1, m3), (1,)), ClassMeta(shape=(4, 32)))
    assert eg.saturate([rule], max_iterations=3) == []


def test_slice_rule_rejects_unknown_shapes() -> None:
    rule = "slice_matmul"
    eg = _engine()
    x = _leaf(eg, "x", None)
    w = _leaf(eg, "w", None, const=True)
    mm = eg.add(ENode("matmul", (x, w)), ClassMeta(shape=None))
    eg.add(ENode("slice", (mm,), (1, 0, 2, 1)), ClassMeta(shape=None))
    assert eg.saturate([rule], max_iterations=3) == []
    # A class holding only a matmul node has no slice attribute to read.
    eg_known = _engine()
    kx = _leaf(eg_known, "kx", (4, 8))
    kw = _leaf(eg_known, "kw", (8, 16), const=True)
    eg_known.add(ENode("matmul", (kx, kw)), ClassMeta(shape=(4, 16)))
    assert eg_known.saturate([rule], max_iterations=3) == []


def test_conv_node_lookup_rejects_wrong_arity_and_arguments() -> None:
    # Saturate-by-name form of the deleted ``_conv_node`` helper probes:
    # the two-argument rule does not match a three-argument conv node or a
    # class with no conv node, and a short attribute list declines.
    eg = _engine()
    x = _leaf(eg, "x", (2, 4, 3, 5))
    w = _leaf(eg, "w", (6, 4, 1, 1), const=True)
    b = _leaf(eg, "b", (6,), const=True)
    eg.add(
        ENode("conv2d", (x, w, b), (1, 1, 0, 0, 1, 1, 1)),
        ClassMeta(shape=(2, 6, 3, 5)),
    )
    assert eg.saturate(["conv2d_1x1_to_matmul"], max_iterations=3) == []
    eg.add(ENode("neg", (x,)), ClassMeta(shape=(2, 4, 3, 5)))
    assert eg.saturate(["conv2d_1x1_to_matmul"], max_iterations=3) == []

    eg2 = _engine()
    x2 = _leaf(eg2, "x", (2, 4, 3, 5))
    w2 = _leaf(eg2, "w", (6, 4, 1, 1), const=True)
    eg2.add(ENode("conv2d", (x2, w2), (1, 1, 0)), ClassMeta(shape=None))
    assert eg2.saturate(["conv2d_1x1_to_matmul"], max_iterations=3) == []


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("split_kind", ["split", "chunk"])
def test_split_projection_bounds_enable_slice_pruning(engine, split_kind) -> None:
    """``_split_component_bounds`` feeds the prunable slice the rule expects."""
    if split_kind == "split":
        split_node = fx.Graph().call_function(torch.split, (0, 32, -1))
    else:
        split_node = fx.Graph().call_function(torch.chunk, (0, 2, -1))
    bounds = _split_component_bounds((3, 64), split_node, 0)
    assert bounds == (1, 0, 32)
    eg = _engine(engine)
    x = _leaf(eg, "x", (3, 16))
    w = _leaf(eg, "w", (16, 64), const=True)
    mm = eg.add(ENode("matmul", (x, w)), ClassMeta(shape=(3, 64)))
    sliced = eg.add(
        ENode("slice", (mm,), (*bounds, 1)), ClassMeta(shape=(3, 32))
    )
    assert eg.saturate(["slice_matmul"], max_iterations=3) == ["slice_matmul"]
    ops = {node.op for node in eg.classes[eg.find(sliced)].nodes}
    assert "matmul" in ops
    weight_slices = [
        node for node in eg.classes[eg.find(sliced)].nodes if node.op == "matmul"
    ]
    assert weight_slices[0].args != (x, w)


def test_egraph_emission_coalesces_nary_cat_back_into_single_call() -> None:
    """Splicing an island with an N-ary cat must not expand it into N-1 binary cats."""
    import torch.nn as nn

    from markat.config import AlgebraicConfig
    from markat.egraph.pass_runner import run_egraph_simplification
    from markat.frontend.ingest import ingest_model
    from markat.frontend.metadata import propagate_metadata

    class _FourWayCatWithNoopFlatten(nn.Module):
        def forward(
            self,
            a: torch.Tensor,
            b: torch.Tensor,
            c: torch.Tensor,
            d: torch.Tensor,
        ) -> torch.Tensor:
            # No-op flatten on a 2D tensor triggers layout_canonical_flatten in the
            # same algebraic island as the 4-way cat, forcing the island to be spliced.
            return torch.cat([a, b, c, d], dim=1).flatten(1)

    inputs = (
        torch.randn(8, 16),
        torch.randn(8, 32),
        torch.randn(8, 24),
        torch.randn(8, 8),
    )
    model = _FourWayCatWithNoopFlatten().eval()
    gm = ingest_model(model, inputs, frontend="export")
    propagate_metadata(gm, inputs)
    events = run_egraph_simplification(gm, AlgebraicConfig(), HardwareProfile(), inputs)
    assert events, "expected layout_canonical_flatten to trigger an e-graph rewrite"

    cat_nodes = [
        n
        for n in gm.graph.nodes
        if n.op == "call_function"
        and n.target in (torch.cat, torch.ops.aten.cat.default)
    ]
    assert len(cat_nodes) == 1, f"expected 1 coalesced 4-way cat, got {len(cat_nodes)}"
    assert len(cat_nodes[0].args[0]) == 4
    with torch.no_grad():
        assert torch.allclose(model(*inputs), gm(*inputs), atol=1e-6)


def test_egraph_emission_preserves_shared_intermediate_cat() -> None:
    """A binary cat that is itself a sink is shared, not duplicated into its parent."""
    import torch.nn as nn

    from markat.config import AlgebraicConfig
    from markat.egraph.pass_runner import run_egraph_simplification
    from markat.frontend.ingest import ingest_model
    from markat.frontend.metadata import propagate_metadata

    class _SharedCat(nn.Module):
        def forward(
            self,
            a: torch.Tensor,
            b: torch.Tensor,
            c: torch.Tensor,
            d: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            ab = torch.cat([a, b], dim=1)
            abcd = torch.cat([ab, c, d], dim=1).flatten(1)
            return ab, abcd

    inputs = (
        torch.randn(4, 8),
        torch.randn(4, 8),
        torch.randn(4, 8),
        torch.randn(4, 8),
    )
    model = _SharedCat().eval()
    gm = ingest_model(model, inputs, frontend="export")
    propagate_metadata(gm, inputs)
    run_egraph_simplification(gm, AlgebraicConfig(), HardwareProfile(), inputs)

    cat_nodes = [
        n
        for n in gm.graph.nodes
        if n.op == "call_function"
        and n.target in (torch.cat, torch.ops.aten.cat.default)
    ]
    assert len(cat_nodes) == 2
    arities = sorted(len(n.args[0]) for n in cat_nodes)
    assert arities == [2, 3]
    with torch.no_grad():
        exp_ab, exp_abcd = model(*inputs)
        got_ab, got_abcd = gm(*inputs)
        assert torch.allclose(exp_ab, got_ab, atol=1e-6)
        assert torch.allclose(exp_abcd, got_abcd, atol=1e-6)

