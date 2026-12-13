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
from markat.egraph.core import ClassMeta, EGraph, ENode
from markat.egraph.extract import MAX_EXACT_EXPANSIONS, extract_best_with_stats
from markat.egraph.pass_runner import _make_enode_cost_fn, _split_component_bounds
from markat.egraph.rules import build_standard_rules

HAVE_RS = _rs_bridge.rust_extension_available()
ENGINES = ["python"] + (["rust"] if HAVE_RS else [])

RULES = {rule.name: rule for rule in build_standard_rules()}


def _engine(name: str):
    if name == "rust":
        if not HAVE_RS:  # pragma: no cover - parametrization skips it
            raise RuntimeError("the Rust engine was requested but is not installed")
        return _rs_bridge.EGraphEngine()
    return EGraph()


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
    triggered = eg.saturate([RULES[rule_name]], max_iterations=3)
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
        eg.saturate([RULES["slice_matmul"]], max_iterations=3)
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
        [RULES["concat_matmul_fuse"], RULES["concat_matmul_split"]],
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
        [RULES["concat_matmul_fuse"], RULES["concat_matmul_split"]],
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
        eg.saturate([RULES["concat_matmul_fuse"]], max_iterations=2)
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
        eg2.saturate([RULES["concat_matmul_fuse"]], max_iterations=2)

    # Direct calls exercise the remaining guard lines.
    eg = EGraph()
    x = _leaf(eg, "x", (4, 8))
    y = _leaf(eg, "y", (4, 8))
    wx = _leaf(eg, "wx", (8, 16), const=True)
    wy = _leaf(eg, "wy", (8, 16), const=True)
    cat_x = eg.add(ENode("cat", (x, y), (1,)), ClassMeta(shape=(4, 16)))
    cat_w = eg.add(ENode("cat", (wx, wy), (0,)), ClassMeta(shape=(16, 16)))
    mm = eg.add(ENode("matmul", (cat_x, cat_w)), ClassMeta(shape=(4, 16)))
    subst = {"x": x, "y": y, "wx": wx, "wy": wy}
    # A class with no matching matmul node declines.
    assert RULES["concat_matmul_fuse"].apply_fn(eg, x, subst) is None
    assert RULES["concat_matmul_fuse"].apply_fn(eg, mm, subst) is not None
    # A cat e-node whose children disagree with the match is skipped.
    alias = _leaf(eg, "alias", (4, 8))
    cat_alias = eg.add(ENode("cat", (alias, y), (1,)), ClassMeta(shape=(4, 16)))
    mm_alias = eg.add(ENode("matmul", (cat_alias, cat_w)), ClassMeta(shape=(4, 16)))
    assert RULES["concat_matmul_fuse"].apply_fn(eg, mm_alias, subst) is None


def test_matmul_concat_fuse_guard_paths() -> None:
    rule = RULES["matmul_concat_fuse"]
    eg = EGraph()
    x = _leaf(eg, "x", (4, 8))
    w1 = _leaf(eg, "w1", (8, 16), const=True)
    w2 = _leaf(eg, "w2", (8, 16), const=True)
    m1 = eg.add(ENode("matmul", (x, w1)), ClassMeta(shape=(4, 16)))
    m2 = eg.add(ENode("matmul", (x, w2)), ClassMeta(shape=(4, 16)))
    cat = eg.add(ENode("cat", (m1, m2), (0,)), ClassMeta(shape=(8, 16)))
    subst = {"x": x, "w1": w1, "w2": w2}
    assert rule.apply_fn(eg, cat, subst) is None  # wrong axis
    cat2 = eg.add(ENode("cat", (m1, m2), (1,)), ClassMeta(shape=(4, 32)))
    assert rule.apply_fn(eg, cat2, subst) is not None
    # Unknown weight extents decline.
    u1 = eg.add(ENode("leaf", (), ("u1",)), ClassMeta(shape=None))
    u2 = eg.add(ENode("leaf", (), ("u2",)), ClassMeta(shape=None))
    um1 = eg.add(ENode("matmul", (x, u1)), ClassMeta(shape=None))
    um2 = eg.add(ENode("matmul", (x, u2)), ClassMeta(shape=None))
    ucat = eg.add(ENode("cat", (um1, um2), (1,)), ClassMeta(shape=None))
    assert rule.apply_fn(eg, ucat, {"x": x, "w1": u1, "w2": u2}) is None


def test_slice_matmul_guard_paths() -> None:
    rule = RULES["slice_matmul"]
    eg = EGraph()
    x = _leaf(eg, "x", (4, 128))
    w = _leaf(eg, "w", (128, 256), const=True)
    mm = eg.add(ENode("matmul", (x, w)), ClassMeta(shape=(4, 256)))
    good = eg.add(ENode("slice", (mm,), (1, 0, 32, 1)), ClassMeta(shape=(4, 32)))
    subst = {"x": x, "w": w}
    assert rule.apply_fn(eg, good, subst) is not None
    # A wrong-axis slice and a malformed attribute list decline.
    wrong_axis = eg.add(ENode("slice", (mm,), (0, 0, 2, 1)), ClassMeta(shape=(2, 256)))
    assert rule.apply_fn(eg, wrong_axis, subst) is None
    malformed = eg.add(ENode("slice", (mm,), ("1", 0, 2, 1)), ClassMeta(shape=(4, 2)))
    assert rule.apply_fn(eg, malformed, subst) is None
    short = eg.add(ENode("slice", (mm,), (1, 0, 2)), ClassMeta(shape=(4, 2)))
    assert rule.apply_fn(eg, short, subst) is None
    # A slice of a non-matmul class declines.
    other = _leaf(eg, "o", (4, 256))
    plain = eg.add(ENode("slice", (other,), (1, 0, 32, 1)), ClassMeta(shape=(4, 32)))
    assert rule.apply_fn(eg, plain, subst) is None
    # A non-2-D weight declines.
    flat = _leaf(eg, "f", (256,), const=True)
    mm_flat = eg.add(ENode("matmul", (x, flat)), ClassMeta(shape=(4,)))
    flat_slice = eg.add(ENode("slice", (mm_flat,), (1, 0, 32, 1)), ClassMeta(shape=(4,)))
    assert rule.apply_fn(eg, flat_slice, {"x": x, "w": flat}) is None


def test_conv_rule_rejects_unlike_metadata_and_wrong_attributes() -> None:
    rule = RULES["conv2d_1x1_to_matmul"]
    eg = EGraph()
    x = _leaf(eg, "x", (2, 8, 5, 7))
    w = _leaf(eg, "w", (8, 8, 1, 1), const=True)
    conv = eg.add(
        ENode("conv2d", (x, w), (1, 1, 0, 0, 1, 1, 1)),
        ClassMeta(shape=(2, 8, 5, 7)),
    )
    subst = {"x": x, "w": w}
    assert rule.apply_fn(eg, conv, subst) is not None
    # Malformed attributes (wrong count or non-integers) decline.
    bad = eg.add(ENode("conv2d", (x, w), (1, 1, 0)), ClassMeta(shape=(2, 8, 5, 7)))
    assert rule.apply_fn(eg, bad, subst) is None
    text = eg.add(ENode("conv2d", (x, w), ("1", 1, 0, 0, 1, 1, 1)), ClassMeta(shape=(2, 8, 5, 7)))
    assert rule.apply_fn(eg, text, subst) is None
    # A rank-3 operand declines.
    x3 = _leaf(eg, "x3", (2, 8, 7))
    conv3 = eg.add(ENode("conv2d", (x3, w), (1, 1, 0, 0, 1, 1, 1)), ClassMeta(shape=None))
    assert rule.apply_fn(eg, conv3, {"x": x3, "w": w}) is None


# -- remaining guard paths ---------------------------------------------------


def test_concat_rule_guard_matrix() -> None:
    """Every ``_concat_matmul_*`` guard rejects its own malformed input."""
    fuse = RULES["concat_matmul_fuse"]
    split = RULES["concat_matmul_split"]

    def _graph(x_shape, y_shape, wx_shape, wy_shape, cat_dim=1):
        eg = EGraph()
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
    assert fuse.apply_fn(eg, mm, subst) is None
    assert split.apply_fn(eg, mm, subst) is None
    # Mismatched batch extents.
    eg, mm, subst = _graph((4, 8), (5, 8), (8, 16), (8, 16))
    assert fuse.apply_fn(eg, mm, subst) is None
    assert split.apply_fn(eg, mm, subst) is None
    # Mismatched contraction extents.
    eg, mm, subst = _graph((4, 8), (4, 8), (8, 16), (9, 16))
    assert fuse.apply_fn(eg, mm, subst) is None
    assert split.apply_fn(eg, mm, subst) is None
    # Mismatched output widths.
    eg, mm, subst = _graph((4, 8), (4, 8), (8, 16), (8, 17))
    assert fuse.apply_fn(eg, mm, subst) is None
    # Rank-1 operands and 3-D weights are not the 2-D form.
    eg, mm, subst = _graph((8,), (8,), (8, 16), (8, 16))
    assert fuse.apply_fn(eg, mm, subst) is None
    assert split.apply_fn(eg, mm, subst) is None
    eg, mm, subst = _graph((4, 8), (4, 8), (8, 4, 4), (8, 16))
    assert fuse.apply_fn(eg, mm, subst) is None
    assert split.apply_fn(eg, mm, subst) is None
    # A cat node with a non-integer dim attribute is not usable.
    eg, mm, subst = _graph((4, 8), (4, 8), (8, 16), (8, 16))
    weird = eg.add(ENode("cat", (subst["x"], subst["y"]), ("1",)), ClassMeta(shape=(4, 16)))
    weird_w = eg.add(
        ENode("cat", (subst["wx"], subst["wy"]), ("0",)), ClassMeta(shape=(16, 16))
    )
    wmm = eg.add(ENode("matmul", (weird, weird_w)), ClassMeta(shape=(4, 16)))
    assert fuse.apply_fn(eg, wmm, subst) is None


def test_matmul_concat_guard_matrix() -> None:
    rule = RULES["matmul_concat_fuse"]
    # Unknown shapes.
    eg = EGraph()
    x = _leaf(eg, "x", None)
    w1 = _leaf(eg, "w1", None, const=True)
    w2 = _leaf(eg, "w2", None, const=True)
    m1 = eg.add(ENode("matmul", (x, w1)), ClassMeta(shape=None))
    m2 = eg.add(ENode("matmul", (x, w2)), ClassMeta(shape=None))
    cat = eg.add(ENode("cat", (m1, m2), (1,)), ClassMeta(shape=None))
    assert rule.apply_fn(eg, cat, {"x": x, "w1": w1, "w2": w2}) is None
    # Mismatched contraction extents.
    eg = EGraph()
    x = _leaf(eg, "x", (4, 8))
    w1 = _leaf(eg, "w1", (8, 16), const=True)
    w2 = _leaf(eg, "w2", (9, 16), const=True)
    m1 = eg.add(ENode("matmul", (x, w1)), ClassMeta(shape=(4, 16)))
    m2 = eg.add(ENode("matmul", (x, w2)), ClassMeta(shape=(4, 16)))
    cat = eg.add(ENode("cat", (m1, m2), (1,)), ClassMeta(shape=(4, 32)))
    assert rule.apply_fn(eg, cat, {"x": x, "w1": w1, "w2": w2}) is None
    # A cat whose branch does not use this x declines.
    other = _leaf(eg, "other", (4, 8))
    m2b = eg.add(ENode("matmul", (other, w2)), ClassMeta(shape=(4, 16)))
    cat2 = eg.add(ENode("cat", (m1, m2b), (1,)), ClassMeta(shape=(4, 32)))
    assert rule.apply_fn(eg, cat2, {"x": x, "w1": w1, "w2": w2}) is None
    # A 3-D weight is not a matrix.
    eg3 = EGraph()
    x3 = _leaf(eg3, "x3", (4, 8))
    t1 = _leaf(eg3, "t1", (8, 4, 4), const=True)
    t2 = _leaf(eg3, "t2", (8, 16), const=True)
    m4 = eg3.add(ENode("matmul", (x3, t1)), ClassMeta(shape=(4, 4, 4)))
    m5 = eg3.add(ENode("matmul", (x3, t2)), ClassMeta(shape=(4, 16)))
    cat4 = eg3.add(ENode("cat", (m4, m5), (1,)), ClassMeta(shape=(4, 20)))
    assert rule.apply_fn(eg3, cat4, {"x": x3, "w1": t1, "w2": t2}) is None
    # A cat whose first branch does not use this x declines.
    first_other = _leaf(eg3, "first_other", (4, 8))
    m6 = eg3.add(ENode("matmul", (first_other, t2)), ClassMeta(shape=(4, 16)))
    m7 = eg3.add(ENode("matmul", (x3, t2)), ClassMeta(shape=(4, 16)))
    cat5 = eg3.add(ENode("cat", (m6, m7), (1,)), ClassMeta(shape=(4, 32)))
    assert rule.apply_fn(eg3, cat5, {"x": x3, "w1": t2, "w2": t2}) is None
    cat6 = eg3.add(ENode("cat", (m7, m6), (1,)), ClassMeta(shape=(4, 32)))
    assert rule.apply_fn(eg3, cat6, {"x": x3, "w1": t2, "w2": t2}) is None
    # Unknown output widths decline.
    v1 = _leaf(eg, "v1", None, const=True)
    m3 = eg.add(ENode("matmul", (x, v1)), ClassMeta(shape=(4, 16)))
    cat3 = eg.add(ENode("cat", (m1, m3), (1,)), ClassMeta(shape=(4, 32)))
    assert rule.apply_fn(eg, cat3, {"x": x, "w1": w1, "w2": v1}) is None


def test_slice_rule_rejects_unknown_shapes() -> None:
    rule = RULES["slice_matmul"]
    eg = EGraph()
    x = _leaf(eg, "x", None)
    w = _leaf(eg, "w", None, const=True)
    mm = eg.add(ENode("matmul", (x, w)), ClassMeta(shape=None))
    sl = eg.add(ENode("slice", (mm,), (1, 0, 2, 1)), ClassMeta(shape=None))
    assert rule.apply_fn(eg, sl, {"x": x, "w": w}) is None
    # A class holding only a matmul node has no slice attribute to read.
    eg_known = EGraph()
    kx = _leaf(eg_known, "kx", (4, 8))
    kw = _leaf(eg_known, "kw", (8, 16), const=True)
    kmm = eg_known.add(ENode("matmul", (kx, kw)), ClassMeta(shape=(4, 16)))
    assert rule.apply_fn(eg_known, kmm, {"x": kx, "w": kw}) is None


def test_conv_node_lookup_rejects_wrong_arity_and_arguments() -> None:
    from markat.egraph.rules import _conv_node

    eg = EGraph()
    x = _leaf(eg, "x", (2, 4, 3, 5))
    w = _leaf(eg, "w", (6, 4, 1, 1), const=True)
    b = _leaf(eg, "b", (6,), const=True)
    # A three-argument conv node is not the two-argument form.
    conv3 = eg.add(
        ENode("conv2d", (x, w, b), (1, 1, 0, 0, 1, 1, 1)),
        ClassMeta(shape=(2, 6, 3, 5)),
    )
    assert _conv_node(eg, conv3, (x, w)) is None
    # Different children are not this match.
    other = _leaf(eg, "other", (2, 4, 3, 5))
    assert _conv_node(eg, conv3, (other, w, b)) is None
    # A class without a conv node has no attributes.
    plain = eg.add(ENode("neg", (x,)), ClassMeta(shape=(2, 4, 3, 5)))
    assert _conv_node(eg, plain, (x,)) is None
    # Fewer/more than seven attributes declines.
    short = eg.add(ENode("conv2d", (x, w), (1, 1, 0)), ClassMeta(shape=None))
    assert _conv_node(eg, short, (x, w)) is None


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
    assert eg.saturate([RULES["slice_matmul"]], max_iterations=3) == ["slice_matmul"]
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

