"""Lifting tests for the MKT-205 tensor-contraction operators.

Covers the FX lifting of ``einsum``, ``cat``, ``split``/``chunk`` projections,
static ``getitem`` slices, and functional ``conv2d``, plus their e-node
emission and pricing.
"""

from __future__ import annotations

import operator

import pytest
import torch
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F

from markat.config import AlgebraicConfig, HardwareProfile
from markat.cost_model import RooflineCostModel
from markat.egraph import _rs_bridge
from markat.egraph.core import ClassMeta, ENode
from markat.egraph.pass_runner import (
    _resolve_size_arg_reshape_dims,
    _resolve_size_arg_transpose_dims,
    _int_pairs,
    _is_algebraic_node,
    _is_load_bearing_clone,
    _is_load_bearing_contiguous,
    _lower_cat,
    _lower_einsum,
    _normalize_select_dim_index,
    _select_dim_index,
    _matmul_single_use,
    _permuted,
    _split_component_bounds,
    _einsum_terms,
    _make_enode_cost_fn,
    run_egraph_simplification,
)
from markat.egraph.slots import static_slice_bounds
from markat.ir.ops_registry import lookup_op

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


def _run(monkeypatch: pytest.MonkeyPatch, engine: str, module: nn.Module, *sample):
    monkeypatch.delenv("MARKAT_REQUIRE_RS", raising=False)
    monkeypatch.setenv("MARKAT_EGRAPH", engine)
    torch.manual_seed(11)
    gm = fx.symbolic_trace(module.eval())
    with torch.no_grad():
        reference = gm(*sample)
    events = run_egraph_simplification(
        gm,
        config=AlgebraicConfig(enabled=True),
        hardware=HardwareProfile(),
        example_inputs=tuple(sample),
    )
    with torch.no_grad():
        output = gm(*sample)
    return gm, events, reference, output


def _assert_matches(output, reference) -> None:
    if isinstance(reference, (tuple, list)):
        assert len(output) == len(reference)
        for produced, expected in zip(output, reference):
            assert produced.shape == expected.shape
            assert torch.allclose(produced, expected, atol=1e-5)
    else:
        assert output.shape == reference.shape
        assert torch.allclose(output, reference, atol=1e-5)


def test_static_slice_bounds_accepts_single_axis_unit_step() -> None:
    assert static_slice_bounds((4, 256), (slice(None), slice(None, 32))) == (1, 0, 32)
    assert static_slice_bounds((4, 256), (slice(None), slice(8, 32))) == (1, 8, 32)
    assert static_slice_bounds((4, 256), (slice(None), slice(8, 32, 1))) == (1, 8, 32)
    assert static_slice_bounds((4, 256), (Ellipsis, slice(8, 32))) == (1, 8, 32)
    assert static_slice_bounds((4, 8, 16), (Ellipsis, slice(2, 6))) == (2, 2, 6)
    assert static_slice_bounds((256,), slice(0, 32)) == (0, 0, 32)
    # A trailing bare slice carries no ellipsis and keeps the leading axes.
    assert static_slice_bounds((4, 8, 16), (slice(None), slice(0, 4))) == (1, 0, 4)
    # An open stop is the axis extent.
    assert static_slice_bounds((4, 16), (slice(None), slice(8, None))) == (1, 8, 16)


@pytest.mark.parametrize(
    "shape,index",
    [
        (None, (slice(None), slice(0, 2))),
        ((), (slice(None), slice(0, 2))),
        (("B", 8), (slice(None), slice(0, 2))),
        ((True, 8), (slice(None), slice(0, 2))),
        ((4, 8), 0),
        ((4, 8), ()),
        ((4, 8), (0, slice(0, 2))),
        ((4, 8), (slice(0, 2), slice(0, 2))),
        ((4, 8), (slice(0, 2), 0)),
        ((4, 8), (slice(None), slice(0, 2, 2))),
        ((4, 8), (slice(None), slice(-2, 4))),
        ((4, 8), (slice(None), slice(0, -1))),
        ((4, 8), (slice(None), slice(True, 4))),
        ((4, 8), (slice(None), slice(8, 8))),
        ((4, 8), (slice(None), slice(0, 9))),
        ((4, 8), (slice(None), slice(6, 4))),
        ((4, 8), (slice(None), slice(None))),
        ((4, 8), (slice(None), slice(None), slice(None))),
        ((4, 8), (Ellipsis, Ellipsis, slice(0, 2))),
        ((4, 8), (torch.tensor([0]),)),
    ],
)
def test_static_slice_bounds_rejects_every_unsupported_form(shape, index) -> None:
    assert static_slice_bounds(shape, index) is None


@pytest.mark.parametrize(
    "equation,rank_a,rank_b,expected_terms",
    [
        ("bi,io->bo", 2, 2, (["b", "i"], ["i", "o"], ["b", "o"])),
        ("ij,jk->ik", 2, 2, (["i", "j"], ["j", "k"], ["i", "k"])),
        ("bij,bjk->bik", 3, 3, (["b", "i", "j"], ["b", "j", "k"], ["b", "i", "k"])),
        (
            "...ij,...jk->...ik",
            3,
            3,
            (["...0", "i", "j"], ["...0", "j", "k"], ["...0", "i", "k"]),
        ),
        (
            "...ij,...jk->...ik",
            4,
            4,
            (
                ["...0", "...1", "i", "j"],
                ["...0", "...1", "j", "k"],
                ["...0", "...1", "i", "k"],
            ),
        ),
        ("bi,jb->ij", 2, 2, (["b", "i"], ["j", "b"], ["i", "j"])),
        (" i j , j k -> i k ", 2, 2, (["i", "j"], ["j", "k"], ["i", "k"])),
    ],
)
def test_einsum_terms_expands_supported_equations(
    equation, rank_a, rank_b, expected_terms
) -> None:
    terms = _einsum_terms(equation, rank_a, rank_b)
    assert terms == expected_terms


@pytest.mark.parametrize(
    "equation,rank_a,rank_b",
    [
        (42, 2, 2),
        ("ij,jk", 2, 2),
        ("ij->ik", 2, 2),
        ("ij,jk,jl->il", 2, 2),
        ("ij,jk,k", 2, 2),
        ("i#j,jk->ik", 2, 2),
        ("...ij,jk->...ik", 3, 2),
        ("ij,...jk->ij", 2, 3),
        ("...ij,...jk->...ik", 2, 2),
        ("...ij,...jk->...ik", 1, 1),
        ("ii,jk->ik", 2, 2),
        ("ij,jk->ikk", 2, 2),
        ("ij,jk->iz", 2, 2),
        ("ij,jk->ik", 2, 2) if False else ("ij,jkl->ik", 2, 3),
        ("ij,jk->jk", 2, 2),
        ("ij,ij->j", 2, 2),
        ("ijk,ikl->jl", 3, 3),
        ("...ij,...jk->...i...k", 3, 3),
        ("...ij,...jk->ik", 3, 3),
        ("ij,jk->...ik", 2, 2),
    ],
)
def test_einsum_terms_rejects_unsupported_equations(equation, rank_a, rank_b) -> None:
    assert _einsum_terms(equation, rank_a, rank_b) is None


class _EinsumModule(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("w", torch.randn(8, 16))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # ``+ -0.0``: the exact zero spelling that stays elidable (MKT-1306).
        return torch.einsum("bi,io->bo", x, self.w) + -0.0


class _EinsumBatched(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("w", torch.randn(2, 8, 16))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.einsum("...ij,...jk->...ik", x, self.w) + -0.0


class _EinsumPermuted(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("w", torch.randn(16, 4))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.einsum("bi,jb->ij", x, self.w) + -0.0


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize(
    "module_type,sample",
    [
        (_EinsumModule, torch.randn(4, 8)),
        (_EinsumBatched, torch.randn(2, 4, 8)),
        (_EinsumPermuted, torch.randn(4, 8)),
    ],
)
def test_einsum_lowering_matches_the_reference(
    monkeypatch: pytest.MonkeyPatch, engine, module_type, sample
) -> None:
    torch.manual_seed(5)
    gm, events, reference, output = _run(monkeypatch, engine, module_type(), sample)
    assert events, engine
    _assert_matches(output, reference)
    assert len(output) == len(reference)
    # The contraction is a matmul in the lifted graph, never an einsum call.
    assert not any(
        node.op == "call_function" and node.target is torch.einsum
        for node in gm.graph.nodes
    )


class _EinsumUnsupported(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("w", torch.randn(8, 8))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        diagonal = torch.einsum("ii->i", x)
        implicit = torch.einsum("ij,jk", x, x)
        three = torch.einsum("ij,jk,kl->il", x, x, x)
        return diagonal.sum() + implicit.sum() + three


@pytest.mark.parametrize("engine", ENGINES)
def test_unsupported_einsum_forms_stay_opaque(
    monkeypatch: pytest.MonkeyPatch, engine
) -> None:
    sample = torch.randn(8, 8)
    gm, events, reference, output = _run(monkeypatch, engine, _EinsumUnsupported(), sample)
    assert any(
        node.op == "call_function" and node.target is torch.einsum
        for node in gm.graph.nodes
    )
    _assert_matches(output, reference)
    assert len(output) == len(reference)


def test_lower_einsum_rejects_unknown_and_mismatched_extents() -> None:
    eg = _engine("rust")
    x = eg.add(ENode("leaf", (), ("x",)), ClassMeta(shape=None))
    w = _leaf(eg, "w", (8, 16), const=True)
    assert _lower_einsum(eg, "bi,io->bo", x, w, (4, 16)) is None

    eg2 = _engine("rust")
    a = _leaf(eg2, "a", (2, 4, 8))
    b = _leaf(eg2, "b", (3, 8, 16))
    # A shared batch label with different extents is not a matmul broadcast.
    assert _lower_einsum(eg2, "...ij,...jk->...ik", a, b, (2, 4, 16)) is None

    eg3 = _engine("rust")
    a3 = _leaf(eg3, "a3", (4, 8))
    b3 = _leaf(eg3, "b3", (8, 16), const=True)
    # The declared output shape must match the contraction.
    assert _lower_einsum(eg3, "bi,io->bo", a3, b3, (4, 17)) is None
    assert _lower_einsum(eg3, "bi,io->bo", a3, b3, None) is None


def test_permuted_returns_the_operand_for_an_identity_order() -> None:
    eg = _engine("rust")
    x = _leaf(eg, "x", (4, 8))
    assert _permuted(eg, x, ["a", "b"], ["a", "b"], (4, 8)) == x
    permuted = _permuted(eg, x, ["a", "b"], ["b", "a"], (8, 4))
    assert permuted != x
    assert eg.classes[permuted].meta.shape == (8, 4)


def test_lower_cat_builds_a_left_associated_chain() -> None:
    eg = _engine("rust")
    a = _leaf(eg, "a", (2, 4))
    b = _leaf(eg, "b", (2, 8))
    c = _leaf(eg, "c", (2, 16))
    cat = _lower_cat(eg, [a, b, c], -1, (2, 28))
    assert cat is not None
    node = next(iter(eg.classes[eg.find(cat)].nodes))
    assert node.op == "cat"
    assert node.attrs == (1,)
    inner = eg.classes[eg.find(node.args[0])]
    inner_node = next(iter(inner.nodes))
    assert inner_node.op == "cat" and inner_node.attrs == (1,)
    assert eg.classes[eg.find(cat)].meta.shape == (2, 28)
    assert _lower_cat(eg, [a], -1, (2, 4)) == a


def test_lower_cat_rejects_malformed_requests() -> None:
    eg = _engine("rust")
    a = _leaf(eg, "a", (2, 4))
    b = _leaf(eg, "b", (3, 4))
    assert _lower_cat(eg, [], 0, None) is None
    assert _lower_cat(eg, [a, _leaf(eg, "c", (6, 3))], 0, (8, 4)) is None
    assert _lower_cat(eg, [a, b], 2, (5, 4)) is None
    assert _lower_cat(eg, [a, b], 0, (5, 5)) is None
    assert _lower_cat(eg, [a, _leaf(eg, "d", None)], 0, None) is None
    unknown = eg.add(ENode("leaf", (), ("u",)), ClassMeta(shape=None))
    assert _lower_cat(eg, [unknown, b], 0, (5, 4)) is None
    assert _lower_cat(eg, [a, b], "0", (5, 4)) is None


class _CatThreeWays(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("w", torch.randn(8, 4))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        first, second, third = x[:, :2], x[:, 2:4], x[:, 4:8]
        return torch.cat([first, second, third], dim=-1) @ self.w


@pytest.mark.parametrize("engine", ENGINES)
def test_three_way_cat_lifts_and_preserves_values(
    monkeypatch: pytest.MonkeyPatch, engine
) -> None:
    sample = torch.randn(3, 8)
    gm, events, reference, output = _run(monkeypatch, engine, _CatThreeWays(), sample)
    _assert_matches(output, reference)
    assert len(output) == len(reference)
    assert any(
        node.op == "call_function" and node.target is torch.cat
        for node in gm.graph.nodes
    )


def test_split_component_bounds_resolves_static_components() -> None:
    split_int = fx.Graph().call_function(torch.split, (0, 4, 1))
    assert _split_component_bounds((8, 16), split_int, 0) == (1, 0, 4)
    assert _split_component_bounds((8, 16), split_int, 3) == (1, 12, 16)
    assert _split_component_bounds((8, 16), split_int, 9) is None

    split_list = fx.Graph().call_function(torch.split, (0, [4, 2, 10], 1))
    assert _split_component_bounds((8, 16), split_list, 1) == (1, 4, 6)
    assert _split_component_bounds((8, 16), split_list, 3) is None

    chunk_node = fx.Graph().call_function(torch.chunk, (0, 3, -1))
    assert _split_component_bounds((8, 5), chunk_node, 0) == (1, 0, 2)
    assert _split_component_bounds((8, 5), chunk_node, 2) == (1, 4, 5)
    assert _split_component_bounds((8, 5), chunk_node, 3) is None


def test_split_component_bounds_rejects_malformed_requests() -> None:
    assert _split_component_bounds((), fx.Graph().call_function(torch.split, (0, 4)), 0) is None
    split_node = fx.Graph().call_function(torch.split, (0, 4, 1))
    assert _split_component_bounds((8, 16), split_node, -1) is None
    assert _split_component_bounds((8, 16), split_node, True) is None
    assert _split_component_bounds((8, 16), split_node, "0") is None
    wrong_dim = fx.Graph().call_function(torch.split, (0, 4, "1"))
    assert _split_component_bounds((8, 16), wrong_dim, 0) is None
    out_of_range = fx.Graph().call_function(torch.split, (0, 4, 3))
    assert _split_component_bounds((8, 16), out_of_range, 0) is None
    zero = fx.Graph().call_function(torch.split, (0, 0, 1))
    assert _split_component_bounds((8, 16), zero, 0) is None
    bad_list = fx.Graph().call_function(torch.split, (0, [4, -2], 1))
    assert _split_component_bounds((8, 16), bad_list, 0) is None
    bad_list_type = fx.Graph().call_function(torch.split, (0, "4", 1))
    assert _split_component_bounds((8, 16), bad_list_type, 0) is None
    overflow = fx.Graph().call_function(torch.split, (0, [4, 99], 1))
    assert _split_component_bounds((8, 16), overflow, 1) is None
    bad_chunk = fx.Graph().call_function(torch.chunk, (0, 0, 1))
    assert _split_component_bounds((8, 16), bad_chunk, 0) is None
    # A node that is not a split/chunk call is rejected.
    other = fx.Graph().call_function(torch.cat, (0,))
    assert _split_component_bounds((8, 16), other, 0) is None


class _SplitPrune(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("w", torch.randn(16, 64))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        full = x @ self.w
        first, _second = torch.split(full, 32, dim=-1)
        return first


class _ChunkPrune(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("w", torch.randn(16, 64))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        full = x @ self.w
        first, _second = torch.chunk(full, 2, dim=-1)
        return first


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("module_type", [_SplitPrune, _ChunkPrune])
def test_split_and_chunk_projection_preserves_values(
    monkeypatch: pytest.MonkeyPatch, engine, module_type
) -> None:
    """The tuple-projected component stays correct under the full pass.

    The selected component is lifted as a static slice of the pre-split
    tensor. The tuple-valued node itself remains the consumer that keeps the
    full matmul materialised, so the cost model keeps both: a split projection
    never prunes work that the split still reads. The pruned form is exercised
    directly in ``test_split_projection_bounds_enable_slice_pruning``.
    """
    sample = torch.randn(3, 16)
    _gm, _events, reference, output = _run(monkeypatch, engine, module_type(), sample)
    _assert_matches(output, reference)
    assert len(output) == len(reference)


class _DynamicSlice(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("w", torch.randn(8, 16))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # A tensor index and an integer index are not static single-axis
        # slices; both stay opaque and the graph is preserved.
        rows = torch.tensor([0, 1])
        return (x[rows] @ self.w)[0]


@pytest.mark.parametrize("engine", ENGINES)
def test_unsupported_getitem_stays_opaque(
    monkeypatch: pytest.MonkeyPatch, engine
) -> None:
    sample = torch.randn(4, 8)
    gm, events, reference, output = _run(monkeypatch, engine, _DynamicSlice(), sample)
    _assert_matches(output, reference)
    assert len(output) == len(reference)
    assert events == []


def test_int_pairs_normalises_conv_parameters() -> None:
    assert _int_pairs(1, 2) == (1, 1)
    assert _int_pairs((2, 3), 2) == (2, 3)
    assert _int_pairs([2, 3], 2) == (2, 3)
    assert _int_pairs((2,), 2) is None
    assert _int_pairs((2, True), 2) is None
    assert _int_pairs((-1, 2), 2) is None
    assert _int_pairs(True, 2) is None
    assert _int_pairs("1", 2) is None


class _Conv1x1(nn.Module):
    def __init__(self, bias: bool = True) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(6, 4, 1, 1))
        self.bias = nn.Parameter(torch.randn(6)) if bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.conv2d(x, self.weight, self.bias, stride=1, padding=0)


class _Conv3x3(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(6, 4, 3, 3))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.conv2d(x, self.weight, None, stride=1, padding=1)


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("bias", [True, False])
def test_conv2d_1x1_lift_keeps_values_and_cost_order(
    monkeypatch: pytest.MonkeyPatch, engine, bias
) -> None:
    """The 1x1 conv equivalence is added, and the cheaper conv still ships."""
    sample = torch.randn(2, 4, 3, 5)
    gm, _events, reference, output = _run(monkeypatch, engine, _Conv1x1(bias), sample)
    _assert_matches(output, reference)
    assert len(output) == len(reference)
    targets = {node.target for node in gm.graph.nodes if node.op == "call_function"}
    has_conv2d = F.conv2d in targets or any(
        isinstance(mod, nn.Conv2d) for mod in gm.modules()
    )
    assert has_conv2d


@pytest.mark.parametrize("engine", ENGINES)
def test_conv2d_3x3_stays_as_a_convolution(
    monkeypatch: pytest.MonkeyPatch, engine
) -> None:
    sample = torch.randn(2, 4, 3, 5)
    gm, events, reference, output = _run(monkeypatch, engine, _Conv3x3(), sample)
    _assert_matches(output, reference)
    assert len(output) == len(reference)
    targets = {node.target for node in gm.graph.nodes if node.op == "call_function"}
    has_conv2d = F.conv2d in targets or any(
        isinstance(mod, nn.Conv2d) for mod in gm.modules()
    )
    assert has_conv2d
    assert events == []


def test_gate_accepts_only_the_documented_conv_keywords() -> None:
    graph = fx.Graph()
    x = graph.placeholder("x")
    w = graph.placeholder("w")
    ok = graph.call_function(F.conv2d, (x, w), {"stride": 1, "groups": 1})
    bad = graph.call_function(F.conv2d, (x, w), {"stride": 1, "padding_mode": "zeros"})
    assert _is_algebraic_node(ok, {}) is True
    assert _is_algebraic_node(bad, {}) is False
    # MKT-1342: ``alpha == 1`` is the plain add the e-node denotes, so the
    # keyword form lifts; any other alpha changes values and stays opaque.
    add_kw = graph.call_function(torch.add, (x, w), {"alpha": 1.0})
    assert _is_algebraic_node(add_kw, {}) is True
    add_kw2 = graph.call_function(torch.add, (x, w), {"alpha": 2.0})
    assert _is_algebraic_node(add_kw2, {}) is False


def test_matmul_single_use_requires_a_matmul_with_one_user() -> None:
    graph = fx.Graph()
    x = graph.placeholder("x")
    w = graph.placeholder("w")
    mm = graph.call_function(torch.matmul, (x, w))
    graph.output(mm)
    assert _matmul_single_use(mm) is True
    second = graph.call_function(torch.matmul, (mm, w))
    graph.output((mm, second))
    assert _matmul_single_use(mm) is False
    assert _matmul_single_use(x) is False
    assert _matmul_single_use(object()) is False


def test_cost_function_prices_the_new_e_nodes_deterministically() -> None:
    eg = _engine("rust")
    x = _leaf(eg, "x", (4, 8))
    y = _leaf(eg, "y", (4, 8))
    w = _leaf(eg, "w", (8, 16), const=True)
    cat = eg.add(ENode("cat", (x, y), (1,)), ClassMeta(shape=(4, 16)))
    sliced = eg.add(ENode("slice", (x,), (1, 0, 4, 0)), ClassMeta(shape=(4, 4)))
    image = _leaf(eg, "image", (2, 3, 4, 5))
    conv_w = _leaf(eg, "conv_w", (6, 3, 1, 1), const=True)
    conv = eg.add(
        ENode("conv2d", (image, conv_w), (1, 1, 0, 0, 1, 1, 1)),
        ClassMeta(shape=(2, 6, 4, 5)),
    )
    cost = _make_enode_cost_fn(RooflineCostModel(HardwareProfile()))
    cat_node = next(iter(eg.classes[cat].nodes))
    slice_node = next(iter(eg.classes[sliced].nodes))
    conv_node = next(iter(eg.classes[conv].nodes))
    cat_cost = cost(cat_node, eg)
    slice_cost = cost(slice_node, eg)
    assert cat_cost > slice_cost >= 0.0
    assert cost(conv_node, eg) > 0.0
    # Deterministic: the same node prices identically on a replay.
    assert cost(cat_node, eg) == cat_cost


def test_slice_enode_cost_matches_report_view_pricing() -> None:
    """A ``slice`` e-node prices exactly what the report charges its emission.

    MKT-236: the splicer emits a slice e-node as ``torch.narrow`` -- a
    metadata-only view the report prices at 15% of the output bytes with zero
    FLOPs, like the ``split``/``getitem`` chain the slice was lifted from.
    The guard priced the e-node as a full input read + output write instead,
    so a splice the guard approved (layout saving only) repriced three view
    selections from 3 x 614 B to 3 x 16,384 B in the printed report. The
    guard must evaluate the same view basis the report prints.
    """
    eg = _engine("rust")
    src = eg.add(
        ENode("leaf", (), ("qkv",)),
        ClassMeta(shape=(2, 16, 96), dtype=torch.float32),
    )
    sliced = eg.add(
        ENode("slice", (src,), (2, 32, 64, 0)),
        ClassMeta(shape=(2, 16, 32), dtype=torch.float32),
    )
    cost = _make_enode_cost_fn(RooflineCostModel(HardwareProfile()))
    slice_node = next(iter(eg.classes[sliced].nodes))
    out_bytes = 2 * 16 * 32 * 4
    assert cost(slice_node, eg) == out_bytes * 0.15 * 1e-9 + 1e-5


def test_algebraic_guard_rejects_cost_only_and_missing_keyword_entries() -> None:
    graph = fx.Graph()
    x = graph.placeholder("x")
    unknown = graph.call_function(torch.mean, (x,), {"new_kw": 1})
    assert _is_algebraic_node(unknown, {}) is False
    clone_kw = graph.call_function(torch.clone, (x,), {"memory_format": 1})
    assert _is_algebraic_node(clone_kw, {}) is False
    inplace = graph.call_function(F.relu, (x,), {"inplace": True})
    assert _is_algebraic_node(inplace, {}) is False


class _ConvWithPrunedHead(nn.Module):
    """A splice that carries both a conv2d e-node and a pruned matmul."""

    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(6, 4, 1, 1))
        self.bias = nn.Parameter(torch.randn(6))
        self.register_buffer("head", torch.randn(128, 256))

    def forward(self, x: torch.Tensor, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pruned = (x @ self.head)[:, :32]
        conv = F.conv2d(image, self.weight, self.bias, stride=1, padding=0)
        return pruned, conv + 0.0


@pytest.mark.parametrize("engine", ENGINES)
def test_conv2d_e_node_is_emitted_by_a_splice(
    monkeypatch: pytest.MonkeyPatch, engine
) -> None:
    torch.manual_seed(19)
    x = torch.randn(8, 128)
    image = torch.randn(2, 4, 3, 5)
    gm, events, reference, output = _run(
        monkeypatch, engine, _ConvWithPrunedHead(), x, image
    )
    assert events
    _assert_matches(output, reference)
    assert len(output) == len(reference)
    targets = {node.target for node in gm.graph.nodes if node.op == "call_function"}
    has_conv2d = F.conv2d in targets or any(
        isinstance(mod, nn.Conv2d) for mod in gm.modules()
    )
    assert has_conv2d


def test_lower_einsum_rejects_term_rank_mismatch() -> None:
    eg = _engine("rust")
    a = _leaf(eg, "a", (2, 4, 8))
    b = _leaf(eg, "b", (3, 8, 16), const=True)
    # The equation spells two-index terms but the operands are rank 3.
    assert _lower_einsum(eg, "ij,jk->ik", a, b, (2, 4, 16)) is None


@pytest.mark.parametrize("engine", ENGINES)
def test_chunk_projection_lift_keeps_values_and_the_full_matmul(
    monkeypatch: pytest.MonkeyPatch, engine
) -> None:
    """The chunk projection lifts to the slice rules without breaking values.

    The slice e-node exists in the island (pinned by the equivalence suite's
    slice_matmul scenario); this end-to-end pin keeps the lift from silently
    rotting through the public pipeline: the projection stays correct and the
    full matmul is retained. MKT-1376's size-aware tie acceptance splices
    the slice form (equal work cost, fewer FX nodes once the dead
    chunk/getitem outputs die), so the chunk itself no longer survives --
    but the matmul is still computed in full and merely narrowed.
    """

    class _ChunkProj(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Linear(128, 256, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            a, _b, _c, _d = (x @ self.w.weight.t()).chunk(4, dim=-1)
            return a * 2.0

    module = _ChunkProj().eval()
    sample = torch.randn(8, 128)
    monkeypatch.delenv("MARKAT_REQUIRE_RS", raising=False)
    monkeypatch.setenv("MARKAT_EGRAPH", engine)
    torch.manual_seed(13)
    gm = fx.symbolic_trace(module)
    with torch.no_grad():
        reference = gm(sample)
    events = run_egraph_simplification(
        gm,
        config=AlgebraicConfig(enabled=True),
        hardware=HardwareProfile(),
        example_inputs=(sample,),
    )
    with torch.no_grad():
        output = gm(sample)
    _assert_matches(output, reference)
    assert len(output) == len(reference)
    # The slice form spliced over the retained full matmul: no chunk node,
    # and the resynthesized Linear still carries all 256 output features
    # (the narrow, not a pruned matmul, selects the first chunk).
    assert not any(
        node.op == "call_method" and node.target == "chunk" for node in gm.graph.nodes
    )
    linears = [mod for mod in gm.modules() if type(mod) is nn.Linear]
    assert [tuple(mod.weight.shape) for mod in linears] == [(256, 128)]


def test_conv2d_cost_never_raises_on_unknown_shapes(monkeypatch) -> None:
    """The conv2d cost branch must not index unknown operand shapes.

    ``markat.simplify(model)`` with no ``example_inputs`` is the public
    default: operand classes carry the unknown-shape placeholder, and the
    conv2d cost branch used to index rank-2 placeholder tuples
    (IndexError / ValueError on the weight unpack).
    """

    class _FunctionalConv(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.randn(4, 3, 1, 1))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.nn.functional.conv2d(x, self.w) + 0.0

    module = _FunctionalConv().eval()
    monkeypatch.delenv("MARKAT_REQUIRE_RS", raising=False)
    monkeypatch.setenv("MARKAT_EGRAPH", "python")
    gm = fx.symbolic_trace(module)
    # Must not raise; returns the fired events (none needed here).
    events = run_egraph_simplification(
        gm,
        config=AlgebraicConfig(enabled=True),
        hardware=HardwareProfile(),
        example_inputs=None,
    )
    assert isinstance(events, list)


def test_conv2d_cost_never_raises_on_unknown_shapes(monkeypatch) -> None:
    """The conv2d cost branch must not index unknown operand shapes.

    ``markat.simplify(model)`` with no ``example_inputs`` is the public
    default: operand classes carry the unknown-shape placeholder, and the
    conv2d cost branch used to index rank-2 placeholder tuples
    (IndexError / ValueError on the weight unpack).
    """

    class _FunctionalConv(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.randn(4, 3, 1, 1))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.nn.functional.conv2d(x, self.w) + 0.0

    module = _FunctionalConv().eval()
    monkeypatch.delenv("MARKAT_REQUIRE_RS", raising=False)
    monkeypatch.setenv("MARKAT_EGRAPH", "python")
    gm = fx.symbolic_trace(module)
    # Must not raise; returns the fired events (none needed here).
    events = run_egraph_simplification(
        gm,
        config=AlgebraicConfig(enabled=True),
        hardware=HardwareProfile(),
        example_inputs=None,
    )
    assert isinstance(events, list)


def test_cat_and_slice_cost_guards_survive_unknown_operand_ranks(monkeypatch) -> None:
    """cat/slice cost branches must not index unknown operand shapes either.

    The unknown-shape placeholder is rank 2; a cat/slice e-node over it used
    to raise IndexError on ``shape[axis]`` in the cost function.
    """

    class _CatSlice(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.randn(8, 16))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # dim=2 / axis=2 exceed the rank-2 unknown-shape placeholder the
            # cost function sees with no example inputs; the model itself is
            # never executed in this configuration.
            a = torch.nn.functional.linear(x, self.w) + 0.0
            return torch.cat([a, a], dim=2)[:, :, 8:16] + 0.0

    module = _CatSlice().eval()
    monkeypatch.delenv("MARKAT_REQUIRE_RS", raising=False)
    monkeypatch.setenv("MARKAT_EGRAPH", "python")
    gm = fx.symbolic_trace(module)
    events = run_egraph_simplification(
        gm,
        config=AlgebraicConfig(enabled=True),
        hardware=HardwareProfile(),
        example_inputs=None,
    )
    assert isinstance(events, list)


# ---------------------------------------------------------------------------
# MKT-1342: ATen elementwise spellings lift (census category (a)/(d)).
#
# The decomposed/export census showed ``aten.add.Tensor`` / ``aten.mul.Tensor``
# / ``aten.div.Tensor`` resolving to no registry descriptor, so every
# residual add, SwiGLU mul and attention-scale div in an exported graph was
# an opaque leaf and no elementwise rule could match across it, while the
# equivalent FX-traced graph fired ``div_const_to_mul_recip`` and
# ``absorb_scale_into_matmul``. These tests pin the ATen spellings onto the
# existing liftable descriptors and prove the rules now fire end to end in
# both engines, with the alpha/rounding-mode/dtype fallbacks staying opaque.
# ---------------------------------------------------------------------------


def _run_gm(monkeypatch: pytest.MonkeyPatch, engine: str, gm: fx.GraphModule, *sample):
    monkeypatch.delenv("MARKAT_REQUIRE_RS", raising=False)
    monkeypatch.setenv("MARKAT_EGRAPH", engine)
    with torch.no_grad():
        reference = gm(*sample)
    events = run_egraph_simplification(
        gm,
        config=AlgebraicConfig(enabled=True),
        hardware=HardwareProfile(),
        example_inputs=tuple(sample),
    )
    with torch.no_grad():
        output = gm(*sample)
    return events, reference, output


def _aten_gm(build) -> fx.GraphModule:
    graph = fx.Graph()
    gm = fx.GraphModule(nn.Module(), graph)
    build(gm, graph)
    gm.graph.lint()
    gm.recompile()
    return gm


def test_aten_elementwise_spellings_resolve_and_pass_the_gate() -> None:
    graph = fx.Graph()
    x = graph.placeholder("x")
    y = graph.placeholder("y")
    cases = [
        (torch.ops.aten.add.Tensor, (x, y), {}, "add"),
        (torch.ops.aten.add.Scalar, (x, 1.5), {}, "add"),
        (torch.ops.aten.sub.Tensor, (x, y), {}, "sub"),
        (torch.ops.aten.sub.Scalar, (x, 1.5), {}, "sub"),
        (torch.ops.aten.mul.Tensor, (x, y), {}, "mul"),
        (torch.ops.aten.mul.Scalar, (x, 2.0), {}, "mul"),
        (torch.ops.aten.div.Tensor, (x, y), {}, "div"),
        (torch.ops.aten.div.Scalar, (x, 2.0), {}, "div"),
        (torch.ops.aten.neg.default, (x,), {}, "neg"),
        (torch.ops.aten.add.Tensor, (x, y), {"alpha": 1}, "add"),
        (torch.ops.aten.sub.Scalar, (x, 1.5), {"alpha": 1.0}, "sub"),
    ]
    for target, args, kwargs, expected_name in cases:
        node = graph.call_function(target, args, kwargs)
        descriptor = lookup_op(node)
        assert descriptor is not None, str(target)
        assert descriptor.name == expected_name, str(target)
        assert descriptor.liftable is True, str(target)
        assert _is_algebraic_node(node, {}) is True, str(target)
    # Value-changing spellings stay opaque: a non-unit alpha scales the
    # second operand, a rounding mode changes integer division, a bool
    # alpha is not the numeric 1, and unknown kwargs are never assumed away.
    declined = [
        graph.call_function(torch.ops.aten.add.Tensor, (x, y), {"alpha": 2}),
        graph.call_function(torch.ops.aten.add.Tensor, (x, y), {"alpha": 2.0}),
        graph.call_function(torch.ops.aten.sub.Tensor, (x, y), {"alpha": True}),
        graph.call_function(torch.ops.aten.add.Tensor, (x, y), {"alpha": y}),
        graph.call_function(
            torch.ops.aten.div.Tensor, (x, y), {"rounding_mode": "floor"}
        ),
        graph.call_function(torch.ops.aten.mul.Tensor, (x, y), {"bogus": 1}),
    ]
    for node in declined:
        assert _is_algebraic_node(node, {}) is False, node.kwargs


def _scale_matmul_gm(op_target, scalar: float) -> fx.GraphModule:
    def build(gm: fx.GraphModule, graph: fx.Graph) -> None:
        gm.register_buffer("w", torch.randn(8, 16))
        x = graph.placeholder("x")
        w = graph.get_attr("w")
        scaled = graph.call_function(op_target, (x, scalar))
        y = graph.call_function(torch.ops.aten.matmul.default, (scaled, w))
        graph.output(y)

    return _aten_gm(build)


@pytest.mark.parametrize("engine", ENGINES)
def test_aten_scale_absorption_fires_end_to_end(
    monkeypatch: pytest.MonkeyPatch, engine
) -> None:
    """``(x * 2) @ W`` in ATen spelling: absorb fires and the mul is gone."""
    torch.manual_seed(23)
    gm = _scale_matmul_gm(torch.ops.aten.mul.Tensor, 2.0)
    sample = torch.randn(4, 8)
    events, reference, output = _run_gm(monkeypatch, engine, gm, sample)
    assert events, engine
    assert "absorb_scale_into_matmul" in events[0].rule_name, engine
    _assert_matches(output, reference)
    assert len(output) == len(reference)
    # Extraction ships the absorbed form: no mul of the data operand remains.
    assert not any(
        node.op == "call_function"
        and node.target in (torch.ops.aten.mul.Tensor, torch.ops.aten.mul.Scalar)
        for node in gm.graph.nodes
    ), engine
    assert events[0].nodes_after < events[0].nodes_before, engine


@pytest.mark.parametrize("engine", ENGINES)
def test_aten_div_const_reciprocal_absorption_fires_end_to_end(
    monkeypatch: pytest.MonkeyPatch, engine
) -> None:
    """``(x / 4) @ W`` in ATen spelling: div->mul-recip then absorb fires."""
    torch.manual_seed(29)
    gm = _scale_matmul_gm(torch.ops.aten.div.Tensor, 4.0)
    sample = torch.randn(4, 8)
    events, reference, output = _run_gm(monkeypatch, engine, gm, sample)
    assert events, engine
    assert "div_const_to_mul_recip" in events[0].rule_name, engine
    assert "absorb_scale_into_matmul" in events[0].rule_name, engine
    _assert_matches(output, reference)
    assert len(output) == len(reference)
    assert not any(
        node.op == "call_function" and node.target is torch.ops.aten.div.Tensor
        for node in gm.graph.nodes
    ), engine


@pytest.mark.parametrize("engine", ENGINES)
def test_aten_swiglu_residual_chain_lifts_and_folds_identities(
    monkeypatch: pytest.MonkeyPatch, engine
) -> None:
    """SwiGLU mul + residual add lift; ``* 1`` / ``/ 1`` identities fold."""
    torch.manual_seed(31)

    def build(gm: fx.GraphModule, graph: fx.Graph) -> None:
        x = graph.placeholder("x")
        y = graph.placeholder("y")
        gate = graph.call_function(torch.ops.aten.silu.default, (x,))
        mixed = graph.call_function(torch.ops.aten.mul.Tensor, (gate, y))
        residual = graph.call_function(torch.ops.aten.add.Tensor, (mixed, x))
        scaled = graph.call_function(torch.ops.aten.mul.Scalar, (residual, 1.0))
        out = graph.call_function(torch.ops.aten.div.Tensor, (scaled, 1.0))
        graph.output(out)

    gm = _aten_gm(build)
    sample_x = torch.randn(4, 8)
    sample_y = torch.randn(4, 8)
    events, reference, output = _run_gm(monkeypatch, engine, gm, sample_x, sample_y)
    assert events, engine
    assert "mul_one_right" in events[0].rule_name, engine
    assert "div_one" in events[0].rule_name, engine
    _assert_matches(output, reference)
    assert len(output) == len(reference)
    targets = {
        str(node.target) for node in gm.graph.nodes if node.op == "call_function"
    }
    assert "aten.mul.Scalar" not in targets, engine
    assert "aten.div.Tensor" not in targets, engine
    # The SwiGLU mul and residual add survive as one mul and one add,
    # re-emitted in the operator spellings the splicer uses.
    emitted = {node.target for node in gm.graph.nodes if node.op == "call_function"}
    assert operator.mul in emitted and operator.add in emitted, engine


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("alpha,expected_events", [(2.0, False), (1.0, True)])
def test_aten_add_alpha_gate_end_to_end(
    monkeypatch: pytest.MonkeyPatch, engine, alpha, expected_events
) -> None:
    """``alpha == 2`` stays opaque (values would change); ``alpha == 1`` lifts."""

    def build(gm: fx.GraphModule, graph: fx.Graph) -> None:
        x = graph.placeholder("x")
        y = graph.placeholder("y")
        total = graph.call_function(
            torch.ops.aten.add.Tensor, (x, y), {"alpha": alpha}
        )
        out = graph.call_function(torch.ops.aten.mul.Scalar, (total, 1.0))
        graph.output(out)

    torch.manual_seed(37)
    gm = _aten_gm(build)
    sample_x = torch.randn(4, 8)
    sample_y = torch.randn(4, 8)
    events, reference, output = _run_gm(monkeypatch, engine, gm, sample_x, sample_y)
    _assert_matches(output, reference)
    assert len(output) == len(reference)
    if expected_events:
        assert events, engine
        assert "mul_one_right" in events[0].rule_name, engine
    else:
        # The add stays opaque, so the mul island has an opaque leaf input
        # only: mul_one may still fold the scalar, but the add node itself
        # must survive verbatim with its alpha.
        assert any(
            node.op == "call_function"
            and node.target is torch.ops.aten.add.Tensor
            and node.kwargs.get("alpha") == 2.0
            for node in gm.graph.nodes
        ), engine


@pytest.mark.parametrize("engine", ENGINES)
def test_aten_div_rounding_mode_stays_opaque(
    monkeypatch: pytest.MonkeyPatch, engine
) -> None:
    # ``rounding_mode`` is not in this torch build's aten.div.Tensor schema,
    # so such a node (from other FX builders) cannot execute; the pin is
    # structural: the pass must not lift it (lifting would drop the mode).
    def build(gm: fx.GraphModule, graph: fx.Graph) -> None:
        x = graph.placeholder("x")
        y = graph.placeholder("y")
        out = graph.call_function(
            torch.ops.aten.div.Tensor, (x, y), {"rounding_mode": "floor"}
        )
        graph.output(out)

    gm = _aten_gm(build)
    monkeypatch.delenv("MARKAT_REQUIRE_RS", raising=False)
    monkeypatch.setenv("MARKAT_EGRAPH", engine)
    events = run_egraph_simplification(
        gm,
        config=AlgebraicConfig(enabled=True),
        hardware=HardwareProfile(),
        example_inputs=(torch.randn(2, 2), torch.randn(2, 2)),
    )
    assert events == [], engine
    assert any(
        node.op == "call_function"
        and node.target is torch.ops.aten.div.Tensor
        and node.kwargs.get("rounding_mode") == "floor"
        for node in gm.graph.nodes
    ), engine


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize(
    "scalar,should_fold,expected_sign",
    [(-0.0, True, -1.0), (0.0, False, 1.0)],
)
def test_aten_add_scalar_signed_zero_boundary_both_engines(
    monkeypatch: pytest.MonkeyPatch, engine, scalar, should_fold, expected_sign
) -> None:
    """Only the ``-0.0`` addend is an exact identity for ATen-scalar adds."""

    def build(gm: fx.GraphModule, graph: fx.Graph) -> None:
        x = graph.placeholder("x")
        out = graph.call_function(torch.ops.aten.add.Scalar, (x, scalar))
        graph.output(out)

    gm = _aten_gm(build)
    sample = torch.tensor([[-0.0, 1.5, -2.5]])
    events, reference, output = _run_gm(monkeypatch, engine, gm, sample)
    assert torch.equal(output, reference)
    # The -0.0 lane proves exactness: folded or not, its sign is preserved
    # only by the elidable spelling, while +0.0 flips it and must stay.
    assert bool(torch.signbit(output[0, 0])) is (expected_sign < 0), engine
    has_add = any(
        node.op == "call_function" and node.target is torch.ops.aten.add.Scalar
        for node in gm.graph.nodes
    )
    assert has_add is (not should_fold), engine
    if should_fold:
        assert events and "add_zero_right" in events[0].rule_name, engine
    else:
        assert events == [], engine


@pytest.mark.parametrize("engine", ENGINES)
def test_aten_add_dtype_promotion_refuses_identity_fold(
    monkeypatch: pytest.MonkeyPatch, engine
) -> None:
    """int32 tensor + float32 ``-0.0`` tensor promotes: the fold must refuse."""

    def build(gm: fx.GraphModule, graph: fx.Graph) -> None:
        gm.register_buffer("neg_zero", torch.tensor(-0.0))
        x = graph.placeholder("x")
        c = graph.get_attr("neg_zero")
        out = graph.call_function(torch.ops.aten.add.Tensor, (x, c))
        graph.output(out)

    gm = _aten_gm(build)
    sample = torch.tensor([[1, -2], [0, 3]], dtype=torch.int32)
    events, reference, output = _run_gm(monkeypatch, engine, gm, sample)
    assert events == [], engine
    assert output.dtype == torch.float32
    assert torch.equal(output, reference)
    assert any(
        node.op == "call_function" and node.target is torch.ops.aten.add.Tensor
        for node in gm.graph.nodes
    ), engine

# ---------------------------------------------------------------------------
# MKT-1348: aten.addmm lifts as add(matmul(mat1, mat2), input) when
# beta/alpha are numeric 1. The MKT-1342 census showed
# ``absorb_scale_into_matmul`` firing on export-raw mm forms but never on
# decomposed forms, whose down-projections are ``aten.addmm`` nodes the
# gate kept opaque (cost-only). The lift is a pass-runner canonical
# expansion -- the same form ``linear`` lowers to -- so no new e-node kind
# exists and both engines share it; splice re-emits matmul+add and the
# post-splice resynthesis folds a static-weight island back into a Linear.
# ---------------------------------------------------------------------------


def test_addmm_spellings_resolve_and_pass_the_gate() -> None:
    graph = fx.Graph()
    b = graph.placeholder("b")
    x = graph.placeholder("x")
    w = graph.placeholder("w")
    accepted = [
        graph.call_function(torch.ops.aten.addmm.default, (b, x, w)),
        graph.call_function(torch.addmm, (b, x, w)),
        graph.call_function(
            torch.ops.aten.addmm.default, (b, x, w), {"beta": 1, "alpha": 1.0}
        ),
        graph.call_function(torch.addmm, (b, x, w), {"beta": 1.0, "alpha": 1}),
        graph.call_method("addmm", (b, x, w)),
        graph.create_node("call_method", "addmm", (b, x, w), {"beta": 1}),
        # Full-schema positional forms (MKT-1337 census): structural only,
        # the ATen schema is keyword-only so these nodes cannot execute
        # until a splice/resynthesis rewrites them.
        graph.call_function(torch.addmm, (b, x, w, 1, 1)),
        graph.call_function(torch.ops.aten.addmm.default, (b, x, w, 1, 1.0)),
    ]
    for node in accepted:
        descriptor = lookup_op(node)
        assert descriptor is not None and descriptor.name == "addmm", node.name
        assert descriptor.liftable is True, node.name
        assert _is_algebraic_node(node, {}) is True, (
            node.op,
            node.args[3:] if len(node.args) > 3 else node.args,
            node.kwargs,
        )
    declined = [
        graph.call_function(
            torch.ops.aten.addmm.default, (b, x, w), {"alpha": 2}
        ),
        graph.call_function(
            torch.ops.aten.addmm.default, (b, x, w), {"alpha": 0}
        ),
        graph.call_function(
            torch.ops.aten.addmm.default, (b, x, w), {"beta": 0}
        ),
        graph.call_function(
            torch.ops.aten.addmm.default, (b, x, w), {"beta": 0.0}
        ),
        graph.call_function(
            torch.ops.aten.addmm.default, (b, x, w), {"beta": True}
        ),
        graph.call_function(
            torch.ops.aten.addmm.default, (b, x, w), {"alpha": torch.tensor(1.0)}
        ),
        graph.call_function(
            torch.ops.aten.addmm.default, (b, x, w), {"alpha": 1 + 0j}
        ),
        graph.call_function(
            torch.ops.aten.addmm.default, (b, x, w), {"beta": x}
        ),
        graph.call_function(
            torch.ops.aten.addmm.default, (b, x, w), {"beta": "1"}
        ),
        graph.call_function(torch.addmm, (b, x, w, 0, 1)),
        graph.call_function(torch.addmm, (b, x, w, 1, 2.0)),
        graph.call_function(torch.addmm, (b, x, w, 1)),
        graph.call_function(torch.addmm, (b, x)),
        graph.create_node(
            "call_function",
            torch.ops.aten.addmm.default,
            (b, x, w, 1, 1),
            {"beta": 1},
        ),
        graph.call_function(
            torch.ops.aten.addmm.default, (b, x, w), {"beta": 1, "foo": 2}
        ),
        graph.call_function(
            torch.ops.aten.addmm.default, (b, x, w), {"out": x}
        ),
    ]
    for node in declined:
        assert _is_algebraic_node(node, {}) is False, (node.args, node.kwargs)


def test_addmm_gate_decides_load_bearing_contiguous() -> None:
    """A lifted addmm is a layout-transparent contiguous consumer; a scaled
    (opaque) addmm is load-bearing, so its contiguous copy must survive."""
    for kwargs, expected_gate, expected_load_bearing in (
        ({}, True, False),
        ({"alpha": 2}, False, True),
        ({"beta": 0}, False, True),
    ):
        graph = fx.Graph()
        x = graph.placeholder("x")
        contiguous = graph.call_method("contiguous", (x,))
        if kwargs:
            addmm = graph.create_node(
                "call_function",
                torch.ops.aten.addmm.default,
                (contiguous, x, x),
                kwargs,
            )
        else:
            addmm = graph.call_function(
                torch.ops.aten.addmm.default, (contiguous, x, x)
            )
        graph.output(addmm)
        assert _is_algebraic_node(addmm, {}) is expected_gate, kwargs
        assert _is_load_bearing_contiguous(contiguous, {}) is expected_load_bearing, kwargs


def _addmm_scale_gm(spelling: str, wform: str) -> fx.GraphModule:
    torch.manual_seed(1348)

    def build(gm: fx.GraphModule, graph: fx.Graph) -> None:
        if wform == "direct":
            gm.register_buffer("w", torch.randn(8, 16))
        else:
            gm.register_buffer("w", torch.randn(16, 8))
        gm.register_buffer("b", torch.randn(16))
        x = graph.placeholder("x")
        scaled = graph.call_function(torch.ops.aten.mul.Tensor, (x, 2.0))
        w = graph.get_attr("w")
        if wform == "permute":
            wt = graph.call_function(torch.ops.aten.permute.default, (w, (1, 0)))
        elif wform == "t":
            wt = graph.call_function(torch.ops.aten.t.default, (w,))
        elif wform == "contig_t":
            transposed = graph.call_function(torch.ops.aten.t.default, (w,))
            wt = graph.call_method("contiguous", (transposed,))
        else:
            wt = w
        bias = graph.get_attr("b")
        if spelling == "aten":
            out = graph.call_function(torch.ops.aten.addmm.default, (bias, scaled, wt))
        elif spelling == "aten_kw":
            out = graph.create_node(
                "call_function",
                torch.ops.aten.addmm.default,
                (bias, scaled, wt),
                {"beta": 1, "alpha": 1.0},
            )
        elif spelling == "torch_kw":
            out = graph.create_node(
                "call_function",
                torch.addmm,
                (bias, scaled, wt),
                {"beta": 1.0, "alpha": 1},
            )
        else:
            out = graph.call_method("addmm", (bias, scaled, wt))
        graph.output(out)

    return _aten_gm(build)


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("spelling", ["aten", "aten_kw", "torch_kw", "method"])
def test_addmm_scale_absorption_fires_end_to_end(
    monkeypatch: pytest.MonkeyPatch, engine, spelling
) -> None:
    """``addmm(bias, x * 2, permute(W))``: absorb fires through the lift."""
    gm = _addmm_scale_gm(spelling, "permute")
    sample = torch.randn(4, 8)
    events, reference, output = _run_gm(monkeypatch, engine, gm, sample)
    assert events, engine
    assert "absorb_scale_into_matmul" in events[0].rule_name, engine
    _assert_matches(output, reference)
    assert len(output) == len(reference)
    assert events[0].nodes_after < events[0].nodes_before, engine
    targets = {str(node.target) for node in gm.graph.nodes if node.op == "call_function"}
    assert "aten.addmm.default" not in targets and "aten.mul.Tensor" not in targets, engine
    # Splice + fold + resynthesis materializes the absorbed island as a
    # static-weight Linear (the bias argument is preserved exactly).
    assert any(node.op == "call_module" for node in gm.graph.nodes), engine


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("wform", ["permute", "t", "direct", "contig_t"])
def test_addmm_weight_transforms_absorb_end_to_end(
    monkeypatch: pytest.MonkeyPatch, engine, wform
) -> None:
    """permute/t/direct/contiguous-t weights: existing layout transparency
    lets absorb fire on the lifted matmul in both engines."""
    gm = _addmm_scale_gm("aten", wform)
    sample = torch.randn(4, 8)
    events, reference, output = _run_gm(monkeypatch, engine, gm, sample)
    assert events, engine
    assert "absorb_scale_into_matmul" in events[0].rule_name, (engine, wform)
    _assert_matches(output, reference)
    assert len(output) == len(reference)
    assert events[0].nodes_after < events[0].nodes_before, (engine, wform)


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize(
    "scale_kwargs", [{"alpha": 2}, {"alpha": 0}, {"beta": 2.0}]
)
def test_addmm_non_unit_scales_stay_opaque_end_to_end(
    monkeypatch: pytest.MonkeyPatch, engine, scale_kwargs
) -> None:
    """Non-unit scales are a different computation: the node survives
    verbatim (kwargs included) while a downstream identity may still fold."""

    def build(gm: fx.GraphModule, graph: fx.Graph) -> None:
        gm.register_buffer("w", torch.randn(8, 16))
        gm.register_buffer("b", torch.randn(16))
        x = graph.placeholder("x")
        y = graph.create_node(
            "call_function",
            torch.ops.aten.addmm.default,
            (graph.get_attr("b"), x, graph.get_attr("w")),
            scale_kwargs,
        )
        out = graph.call_function(torch.ops.aten.mul.Scalar, (y, 1.0))
        graph.output(out)

    torch.manual_seed(1350)
    gm = _aten_gm(build)
    sample = torch.randn(4, 8)
    events, reference, output = _run_gm(monkeypatch, engine, gm, sample)
    _assert_matches(output, reference)
    assert len(output) == len(reference)
    assert any(
        node.op == "call_function"
        and node.target is torch.ops.aten.addmm.default
        and node.kwargs == scale_kwargs
        for node in gm.graph.nodes
    ), (engine, scale_kwargs)


@pytest.mark.parametrize("engine", ENGINES)
def test_addmm_beta_zero_preserves_nan_dropping_semantics(
    monkeypatch: pytest.MonkeyPatch, engine
) -> None:
    """``beta == 0`` drops the bias (NaNs included) instead of computing
    ``0 * bias``: the call stays opaque, so that behaviour is preserved."""

    def build(gm: fx.GraphModule, graph: fx.Graph) -> None:
        gm.register_buffer("w", torch.randn(8, 16))
        bias = torch.randn(16)
        bias[0] = float("nan")
        gm.register_buffer("b", bias)
        x = graph.placeholder("x")
        y = graph.create_node(
            "call_function",
            torch.ops.aten.addmm.default,
            (graph.get_attr("b"), x, graph.get_attr("w")),
            {"beta": 0},
        )
        out = graph.call_function(torch.ops.aten.mul.Scalar, (y, 1.0))
        graph.output(out)

    torch.manual_seed(1351)
    gm = _aten_gm(build)
    sample = torch.randn(4, 8)
    events, reference, output = _run_gm(monkeypatch, engine, gm, sample)
    assert not bool(torch.isnan(reference).any())
    assert torch.equal(output, reference), engine
    assert any(
        node.op == "call_function"
        and node.target is torch.ops.aten.addmm.default
        and node.kwargs.get("beta") == 0
        for node in gm.graph.nodes
    ), engine


@pytest.mark.parametrize("engine", ENGINES)
def test_addmm_computed_weight_splices_as_matmul_plus_add(
    monkeypatch: pytest.MonkeyPatch, engine
) -> None:
    """A data-dependent mat2 cannot resynthesize to a Linear; the splice
    re-emits the canonical ``torch.matmul + bias`` form (as ``mm`` splices
    to ``torch.matmul``), with the bias as the add's second operand."""
    torch.manual_seed(1352)
    root = nn.Module()
    root.register_buffer("b", torch.randn(16))
    graph = fx.Graph()
    x = graph.placeholder("x")
    y = graph.placeholder("y")
    wc = graph.call_function(torch.ops.aten.mul.Scalar, (y, 1.0))
    out = graph.call_function(
        torch.ops.aten.addmm.default, (graph.get_attr("b"), x, wc)
    )
    graph.output(out)
    gm = fx.GraphModule(root, graph)
    sample_x = torch.randn(4, 8)
    sample_y = torch.randn(8, 16)
    events, reference, output = _run_gm(
        monkeypatch, engine, gm, sample_x, sample_y
    )
    assert events, engine
    assert torch.equal(output, reference), engine
    emitted = [node for node in gm.graph.nodes if node.op == "call_function"]
    assert not any(
        node.target is torch.ops.aten.addmm.default for node in emitted
    ), engine
    adds = [node for node in emitted if node.target is operator.add]
    assert len(adds) == 1, engine
    matmul_node, bias_node = adds[0].args
    assert matmul_node.target is torch.matmul, engine
    assert bias_node.op == "get_attr" and str(bias_node.target) == "b", engine
    assert matmul_node.args[0] is x and matmul_node.args[1] is y, engine


@pytest.mark.parametrize("engine", ENGINES)
def test_addmm_unknown_shapes_do_not_raise(
    monkeypatch: pytest.MonkeyPatch, engine
) -> None:
    """``simplify()`` with no example inputs: the lifted expansion prices
    through the unknown-shape cost fallbacks without raising."""
    gm = _addmm_scale_gm("aten", "permute")
    monkeypatch.delenv("MARKAT_REQUIRE_RS", raising=False)
    monkeypatch.setenv("MARKAT_EGRAPH", engine)
    events = run_egraph_simplification(
        gm,
        config=AlgebraicConfig(enabled=True),
        hardware=HardwareProfile(),
        example_inputs=None,
    )
    assert isinstance(events, list), engine


@pytest.mark.parametrize("engine", ENGINES)
def test_addmm_decomposed_census_lifts_all_18_and_absorbs(
    monkeypatch: pytest.MonkeyPatch, engine
) -> None:
    """Census (MKT-1342 ranked #1, MKT-1348): a decomposed 3-block tower
    carries 18 aten.addmm nodes. Pre-fix 0/18 passed the lifting gate and
    absorb never fired; post-fix 18/18 lift and the per-block scale muls
    feeding the o-projections absorb into their weights."""

    class _Block(nn.Module):
        def __init__(self, d: int = 32) -> None:
            super().__init__()
            self.q = nn.Linear(d, d)
            self.k = nn.Linear(d, d)
            self.o = nn.Linear(d, d)
            self.gate = nn.Linear(d, 64)
            self.up = nn.Linear(d, 64)
            self.down = nn.Linear(64, d)
            self.scale = nn.Parameter(torch.randn(d))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            a = self.o(self.q(x) * self.scale)
            b = self.down(F.silu(self.gate(a)) * self.up(a))
            return b + self.k(a)

    class _Net(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.b1 = _Block()
            self.b2 = _Block()
            self.b3 = _Block()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.b3(self.b2(self.b1(x)))

    torch.manual_seed(42)
    model = _Net().eval()
    sample = torch.randn(4, 32)
    gm = torch.export.export(model, (sample,)).run_decompositions().module()
    addmm_nodes = [
        node
        for node in gm.graph.nodes
        if node.op == "call_function"
        and node.target is torch.ops.aten.addmm.default
    ]
    assert len(addmm_nodes) == 18, engine
    lifted = sum(
        1 for node in addmm_nodes if _is_algebraic_node(node, dict(gm.named_modules()))
    )
    assert lifted == 18, engine
    events, reference, output = _run_gm(monkeypatch, engine, gm, sample)
    assert events, engine
    assert "absorb_scale_into_matmul" in events[0].rule_name, engine
    assert events[0].nodes_after < events[0].nodes_before, engine
    _assert_matches(output, reference)
    assert len(output) == len(reference)
    # Every scale mul feeding an o-projection addmm was absorbed.
    assert not any(
        node.op == "call_function"
        and node.target is torch.ops.aten.mul.Tensor
        and any(
            isinstance(arg, fx.Node)
            and arg.op == "get_attr"
            and str(arg.target).endswith(".scale")
            for arg in node.args
        )
        for node in gm.graph.nodes
    ), engine


# ---------------------------------------------------------------------------
# MKT-1350: sigmoid lift + silu recombination for decomposed SwiGLU.
#
# Census (MKT-1342 ranked #3): ``torch.export`` raw graphs carry
# ``aten.silu.default`` (already lifted), but the decomposed form
# (``run_decompositions`` / core-ATen ``make_fx``) rewrites silu as
# ``aten.mul.Tensor(x, aten.sigmoid.default(x))``, and the sigmoid node
# resolved to no descriptor, so it stayed an opaque leaf and the decomposed
# SwiGLU gate could never recombine. Auto (FX-traced) graphs spell the same
# op ``torch.sigmoid(x)`` (call_function) and ``x.sigmoid()`` (call_method),
# likewise unregistered. These tests pin the sigmoid descriptor + gate, the
# lift-time silu recombination (same operand, single-use sigmoid, matching
# floating dtypes), and its declines.
# ---------------------------------------------------------------------------


def test_sigmoid_spellings_resolve_and_pass_the_gate() -> None:
    graph = fx.Graph()
    x = graph.placeholder("x")
    cases = [
        graph.call_function(torch.ops.aten.sigmoid.default, (x,)),
        graph.call_function(torch.sigmoid, (x,)),
        graph.call_method("sigmoid", (x,)),
    ]
    for node in cases:
        descriptor = lookup_op(node)
        assert descriptor is not None, node.name
        assert descriptor.name == "sigmoid", node.name
        assert descriptor.liftable is True, node.name
        assert descriptor.batch_equivariant is True, node.name
        assert _is_algebraic_node(node, {}) is True, node.name
    # In-place and out-variant spellings are never registered, and a
    # keyword-bearing sigmoid stays opaque (no keyword is assumed away).
    declined = [
        graph.call_function(torch.ops.aten.sigmoid_.default, (x,)),
        graph.call_function(torch.ops.aten.sigmoid.out, (x,), {"out": x}),
        graph.call_function(torch.sigmoid, (x,), {"bogus": 1}),
        graph.call_function(torch.ops.aten.sigmoid.default, (x,), {"bogus": 1}),
    ]
    for node in declined:
        assert _is_algebraic_node(node, {}) is False, node.kwargs


def test_sigmoid_gate_decides_load_bearing_contiguous() -> None:
    """A lifted sigmoid is a layout-transparent contiguous consumer; an
    opaque (keyword-bearing) sigmoid is load-bearing, so its copy survives."""
    for kwargs, expected_gate, expected_load_bearing in (
        ({}, True, False),
        ({"bogus": 1}, False, True),
    ):
        graph = fx.Graph()
        x = graph.placeholder("x")
        contiguous = graph.call_function(torch.ops.aten.contiguous.default, (x,))
        sig = graph.create_node(
            "call_function", torch.ops.aten.sigmoid.default, (contiguous,), kwargs
        )
        graph.output(sig)
        assert _is_algebraic_node(sig, {}) is expected_gate, kwargs
        assert _is_load_bearing_contiguous(contiguous, {}) is expected_load_bearing, kwargs


def test_silu_recombination_operand_guards() -> None:
    """Unit pins for the lift-time recombination guard (MKT-1350)."""
    from markat.egraph.pass_runner import _silu_recombination_operand

    def build(x_dtype, sig_dtype, mul_dtype, *, order="xsig", extra_user=False):
        graph = fx.Graph()
        x = graph.placeholder("x")
        y = graph.placeholder("y")
        for node_, dt in ((x, x_dtype), (y, x_dtype)):
            if dt is not None:
                node_.meta["markat_dtype"] = dt
        sig = graph.create_node(
            "call_function", torch.ops.aten.sigmoid.default, (x,)
        )
        if sig_dtype is not None:
            sig.meta["markat_dtype"] = sig_dtype
        mul_args = (x, sig) if order == "xsig" else (sig, x)
        mul = graph.create_node(
            "call_function", torch.ops.aten.mul.Tensor, mul_args
        )
        if mul_dtype is not None:
            mul.meta["markat_dtype"] = mul_dtype
        graph.output(mul)
        if extra_user:
            other = graph.create_node(
                "call_function", torch.ops.aten.mul.Scalar, (sig, 1.0)
            )
            graph.output(other)
        return graph, x, y, sig, mul

    # Happy paths: both operand orders, fp32 -- the x node is returned.
    for order in ("xsig", "sigx"):
        _, x, _, sig, mul = build(
            torch.float32, torch.float32, torch.float32, order=order
        )
        assert _silu_recombination_operand(mul, {sig}) is x, order
    # Multi-use sigmoid declines (the other consumer would keep a copy the
    # canonical silu form does not need, and duplication is not assumed free).
    _, _, _, sig, mul = build(
        torch.float32, torch.float32, torch.float32, extra_user=True
    )
    assert _silu_recombination_operand(mul, {sig}) is None
    # Sigmoid not lifted algebraically (opaque leaf / restricted out) declines.
    _, _, _, sig, mul = build(torch.float32, torch.float32, torch.float32)
    assert _silu_recombination_operand(mul, set()) is None
    # Integer input: sigmoid promotes to the default float and fused silu
    # rejects integral tensors, so the decomposed mul must stay.
    _, _, _, sig, mul = build(torch.int32, torch.float32, torch.float32)
    assert _silu_recombination_operand(mul, {sig}) is None
    # Reduced-precision float8 declines (only the four measured dtypes
    # fp16/bf16/fp32/fp64 license recombination).
    _, _, _, sig, mul = build(
        torch.float8_e4m3fn, torch.float8_e4m3fn, torch.float8_e4m3fn
    )
    assert _silu_recombination_operand(mul, {sig}) is None
    # Complex input declines (conservative: only real floating dtypes were
    # measured; see the parity pin below).
    _, _, _, sig, mul = build(
        torch.complex64, torch.complex64, torch.complex64
    )
    assert _silu_recombination_operand(mul, {sig}) is None
    # Unknown dtype declines: no fabricated float32 tag may license the swap.
    _, _, _, sig, mul = build(None, None, None)
    assert _silu_recombination_operand(mul, {sig}) is None
    # Dtype mismatch between x and the mul result declines.
    _, _, _, sig, mul = build(torch.float16, torch.float16, torch.float32)
    assert _silu_recombination_operand(mul, {sig}) is None
    # A sigmoid of a *different* operand is not silu of either mul operand.
    graph = fx.Graph()
    x = graph.placeholder("x")
    y = graph.placeholder("y")
    for node_ in (x, y):
        node_.meta["markat_dtype"] = torch.float32
    sig = graph.create_node("call_function", torch.ops.aten.sigmoid.default, (y,))
    sig.meta["markat_dtype"] = torch.float32
    mul = graph.create_node("call_function", torch.ops.aten.mul.Tensor, (x, sig))
    mul.meta["markat_dtype"] = torch.float32
    graph.output(mul)
    assert _silu_recombination_operand(mul, {sig}) is None
    # Degenerate mul shapes (scalar operand, wrong arity) decline.
    scalar_mul = graph.create_node(
        "call_function", torch.ops.aten.mul.Tensor, (x, 2.0)
    )
    assert _silu_recombination_operand(scalar_mul, {sig}) is None
    unary_mul = graph.create_node(
        "call_function", torch.ops.aten.mul.Tensor, (x,)
    )
    assert _silu_recombination_operand(unary_mul, {sig}) is None


def test_silu_parity_measured_bounds_per_dtype() -> None:
    """Direct pin of the recombination numerics contract (MKT-1350).

    Measured on a 400k-point sweep (linspace -100..100 plus seeded normals)
    with torch CPU kernels: fused ``silu`` is NOT bitwise equal to the
    decomposed ``x * sigmoid(x)`` in any dtype (fp32 max rel diff
    2.5e-07 ~ 2 ulp, fp64 2.2e-16 = 1 ulp, bf16 max rel 2^-7, fp16 exceeds
    2 ulp only in the |output| < 2e-4 tail where the absolute diff stays
    below 2^-7). The bounds below are the measured envelopes with margin,
    following the decomposed-to-fused RMSNorm pin precedent; the e-graph
    applies the same tolerance class it already accepts for canonical
    expansions (addmm -> matmul+add, absorb-scale reassociation), while
    integral/complex dtypes decline recombination outright.
    """
    torch.manual_seed(1350)
    sweep = torch.cat(
        [
            torch.linspace(-20, 20, 100001),
            torch.randn(200000) * 5,
            torch.linspace(-100, 100, 100001),
        ]
    )
    bounds = {
        torch.float32: (1e-5, 1e-5),
        torch.float64: (1e-12, 1e-12),
        torch.float16: (2**-7, 2**-9),
        torch.bfloat16: (0.0, 2**-6),
    }
    for dtype, (atol, rtol) in bounds.items():
        x = sweep.to(dtype)
        fused = F.silu(x)
        decomposed = x * torch.sigmoid(x)
        # Operand order is exact in IEEE multiplication (commutative
        # rounding), verified bitwise here.
        assert torch.equal(decomposed, torch.sigmoid(x) * x), dtype
        assert torch.allclose(fused, decomposed, atol=atol, rtol=rtol), dtype
        # Special values agree exactly on CPU kernels (both NaN at -inf and
        # NaN input, both inf at +inf, both -0.0 at -0.0).
        specials = torch.tensor(
            [float("-inf"), float("inf"), float("nan"), -0.0, 0.0], dtype=dtype
        )
        assert torch.allclose(
            F.silu(specials),
            specials * torch.sigmoid(specials),
            rtol=0.0,
            atol=0.0,
            equal_nan=True,
        ), dtype
        assert bool(torch.signbit(F.silu(specials)[3])), dtype


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize(
    "variant",
    ["aten_xsig", "aten_sigx", "auto_xsig", "auto_method_sigx"],
)
def test_silu_recombination_fires_end_to_end(
    monkeypatch: pytest.MonkeyPatch, engine, variant
) -> None:
    """``mul(x, sigmoid(x))`` lifts as canonical ``silu(x)``; the splice
    re-emits one fused silu and the sigmoid/mul pair is gone."""

    def build(gm: fx.GraphModule, graph: fx.Graph) -> None:
        x = graph.placeholder("x")
        if variant.startswith("aten"):
            sig = graph.call_function(torch.ops.aten.sigmoid.default, (x,))
            args = (x, sig) if variant.endswith("xsig") else (sig, x)
            mixed = graph.call_function(torch.ops.aten.mul.Tensor, args)
        elif variant == "auto_xsig":
            sig = graph.call_function(torch.sigmoid, (x,))
            mixed = graph.call_function(operator.mul, (x, sig))
        else:
            sig = graph.call_method("sigmoid", (x,))
            mixed = graph.call_function(operator.mul, (sig, x))
        scaled = graph.call_function(torch.ops.aten.mul.Scalar, (mixed, 1.0))
        graph.output(scaled)

    torch.manual_seed(1350)
    gm = _aten_gm(build)
    sample = torch.randn(4, 16) * 3
    events, reference, output = _run_gm(monkeypatch, engine, gm, sample)
    assert events, engine
    assert "mul_one_right" in events[0].rule_name, engine
    _assert_matches(output, reference)
    assert len(output) == len(reference)
    silu_nodes = [
        node
        for node in gm.graph.nodes
        if node.op == "call_function" and node.target is F.silu
    ]
    assert len(silu_nodes) == 1, engine
    assert silu_nodes[0].args[0].op == "placeholder", engine
    targets = {
        str(node.target) for node in gm.graph.nodes if node.op == "call_function"
    }
    assert "aten.sigmoid.default" not in targets, engine
    assert not any(
        node.op == "call_function"
        and node.target in (torch.ops.aten.mul.Tensor, torch.sigmoid)
        for node in gm.graph.nodes
    ), engine


@pytest.mark.parametrize("engine", ENGINES)
def test_sigmoid_lifts_and_splices_without_recombination(
    monkeypatch: pytest.MonkeyPatch, engine
) -> None:
    """A standalone sigmoid lifts as a sigmoid e-node and splices back as
    ``torch.sigmoid`` (the *1.0 identity is the splice trigger)."""

    def build(gm: fx.GraphModule, graph: fx.Graph) -> None:
        x = graph.placeholder("x")
        sig = graph.call_function(torch.ops.aten.sigmoid.default, (x,))
        scaled = graph.call_function(torch.ops.aten.mul.Scalar, (sig, 1.0))
        graph.output(scaled)

    torch.manual_seed(1351)
    gm = _aten_gm(build)
    sample = torch.randn(4, 16)
    events, reference, output = _run_gm(monkeypatch, engine, gm, sample)
    assert events, engine
    assert "mul_one_right" in events[0].rule_name, engine
    _assert_matches(output, reference)
    assert len(output) == len(reference)
    emitted = [node for node in gm.graph.nodes if node.op == "call_function"]
    assert any(node.target is torch.sigmoid for node in emitted), engine
    assert not any(node.target is torch.ops.aten.sigmoid.default for node in emitted), engine


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize(
    "shape",
    ["different_operand", "multi_use", "sigmoid_squared", "int_dtype"],
)
def test_silu_recombination_declines_stay_decomposed(
    monkeypatch: pytest.MonkeyPatch, engine, shape
) -> None:
    """Guard failures keep the decomposed mul+sigmoid form (re-emitted in
    canonical operator spellings by the splice), never a fused silu."""

    def build(gm: fx.GraphModule, graph: fx.Graph) -> nn.Module:
        x = graph.placeholder("x")
        y = graph.placeholder("y")
        if shape == "different_operand":
            sig = graph.call_function(torch.ops.aten.sigmoid.default, (y,))
            mixed = graph.call_function(torch.ops.aten.mul.Tensor, (x, sig))
            graph.output(graph.call_function(torch.ops.aten.mul.Scalar, (mixed, 1.0)))
        elif shape == "multi_use":
            sig = graph.call_function(torch.ops.aten.sigmoid.default, (x,))
            mixed = graph.call_function(torch.ops.aten.mul.Tensor, (x, sig))
            scaled = graph.call_function(torch.ops.aten.mul.Scalar, (mixed, 1.0))
            other = graph.call_function(torch.ops.aten.mul.Scalar, (sig, 1.0))
            graph.output((scaled, other))
        elif shape == "sigmoid_squared":
            s1 = graph.call_function(torch.ops.aten.sigmoid.default, (x,))
            s2 = graph.call_function(torch.ops.aten.sigmoid.default, (x,))
            mixed = graph.call_function(torch.ops.aten.mul.Tensor, (s1, s2))
            graph.output(graph.call_function(torch.ops.aten.mul.Scalar, (mixed, 1.0)))
        else:  # int_dtype: x is integral; sigmoid promotes, silu would reject
            sig = graph.call_function(torch.ops.aten.sigmoid.default, (x,))
            mixed = graph.call_function(torch.ops.aten.mul.Tensor, (x, sig))
            graph.output(graph.call_function(torch.ops.aten.mul.Scalar, (mixed, 1.0)))
        return gm

    torch.manual_seed(1352)
    gm = _aten_gm(build)
    if shape == "int_dtype":
        sample_x = torch.randint(-5, 6, (4, 16), dtype=torch.int32)
        sample_y = torch.randn(4, 16)
    else:
        sample_x = torch.randn(4, 16) * 3
        sample_y = torch.randn(4, 16) * 3
    events, reference, output = _run_gm(
        monkeypatch, engine, gm, sample_x, sample_y
    )
    assert events, engine
    _assert_matches(output, reference)
    assert len(output) == len(reference)
    assert not any(
        node.op == "call_function" and node.target is F.silu
        for node in gm.graph.nodes
    ), (engine, shape)
    assert any(
        node.op == "call_function" and node.target is torch.sigmoid
        for node in gm.graph.nodes
    ), (engine, shape)
    assert any(
        node.op == "call_function" and node.target is operator.mul
        for node in gm.graph.nodes
    ), (engine, shape)


@pytest.mark.parametrize("engine", ENGINES)
def test_silu_recombination_fp16_measured_tolerance(
    monkeypatch: pytest.MonkeyPatch, engine
) -> None:
    """fp16 recombination fires and stays inside the measured envelope
    (atol 2^-7, rtol 2^-9; see the parity pin)."""

    def build(gm: fx.GraphModule, graph: fx.Graph) -> None:
        x = graph.placeholder("x")
        sig = graph.call_function(torch.ops.aten.sigmoid.default, (x,))
        mixed = graph.call_function(torch.ops.aten.mul.Tensor, (x, sig))
        scaled = graph.call_function(torch.ops.aten.mul.Scalar, (mixed, 1.0))
        graph.output(scaled)

    torch.manual_seed(1353)
    gm = _aten_gm(build)
    sample = (torch.randn(4, 16) * 3).to(torch.float16)
    events, reference, output = _run_gm(monkeypatch, engine, gm, sample)
    assert events, engine
    assert output.dtype == torch.float16, engine
    assert torch.allclose(output, reference, atol=2**-7, rtol=2**-9), engine
    assert any(
        node.op == "call_function" and node.target is F.silu
        for node in gm.graph.nodes
    ), engine


@pytest.mark.parametrize("engine", ENGINES)
def test_silu_recombination_unknown_dtype_does_not_raise(
    monkeypatch: pytest.MonkeyPatch, engine
) -> None:
    """No example inputs: dtypes stay unknown, recombination declines, and
    the pass returns without raising (mirrors the addmm unknown-shape pin)."""

    def build(gm: fx.GraphModule, graph: fx.Graph) -> None:
        x = graph.placeholder("x")
        sig = graph.call_function(torch.ops.aten.sigmoid.default, (x,))
        mixed = graph.call_function(torch.ops.aten.mul.Tensor, (x, sig))
        scaled = graph.call_function(torch.ops.aten.mul.Scalar, (mixed, 1.0))
        graph.output(scaled)

    gm = _aten_gm(build)
    monkeypatch.delenv("MARKAT_REQUIRE_RS", raising=False)
    monkeypatch.setenv("MARKAT_EGRAPH", engine)
    events = run_egraph_simplification(
        gm,
        config=AlgebraicConfig(enabled=True),
        hardware=HardwareProfile(),
        example_inputs=None,
    )
    assert isinstance(events, list), engine


@pytest.mark.parametrize("engine", ENGINES)
def test_sigmoid_decomposed_census_lifts_and_recombines(
    monkeypatch: pytest.MonkeyPatch, engine
) -> None:
    """Census (MKT-1342 ranked #3, MKT-1350): the decomposed 3-block tower's
    silu gates decompose to ``aten.sigmoid.default`` + mul. Pre-fix every
    sigmoid node failed the lifting gate (0/3) and stayed opaque; post-fix
    3/3 lift and each gate recombines to a fused silu at splice time."""

    class _Block(nn.Module):
        def __init__(self, d: int = 32) -> None:
            super().__init__()
            self.q = nn.Linear(d, d)
            self.k = nn.Linear(d, d)
            self.o = nn.Linear(d, d)
            self.gate = nn.Linear(d, 64)
            self.up = nn.Linear(d, 64)
            self.down = nn.Linear(64, d)
            self.scale = nn.Parameter(torch.randn(d))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            a = self.o(self.q(x) * self.scale)
            b = self.down(F.silu(self.gate(a)) * self.up(a))
            return b + self.k(a)

    class _Net(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.b1 = _Block()
            self.b2 = _Block()
            self.b3 = _Block()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.b3(self.b2(self.b1(x)))

    torch.manual_seed(42)
    model = _Net().eval()
    sample = torch.randn(4, 32)
    gm = torch.export.export(model, (sample,)).run_decompositions().module()
    sigmoid_nodes = [
        node
        for node in gm.graph.nodes
        if node.op == "call_function"
        and node.target is torch.ops.aten.sigmoid.default
    ]
    assert len(sigmoid_nodes) == 3, engine
    lifted = sum(
        1 for node in sigmoid_nodes if _is_algebraic_node(node, dict(gm.named_modules()))
    )
    assert lifted == 3, engine
    events, reference, output = _run_gm(monkeypatch, engine, gm, sample)
    assert events, engine
    _assert_matches(output, reference)
    assert len(output) == len(reference)
    # Every decomposed gate recombined: no aten sigmoid survives, and one
    # fused silu exists per block.
    assert not any(
        node.op == "call_function"
        and node.target is torch.ops.aten.sigmoid.default
        for node in gm.graph.nodes
    ), engine
    silu_count = sum(
        1
        for node in gm.graph.nodes
        if node.op == "call_function" and node.target is F.silu
    )
    assert silu_count == 3, engine




# ---------------------------------------------------------------------------
# MKT-1351: reshape/view nodes whose shape arguments are ``size()`` calls
# (the spelling ``torch.fx.symbolic_trace`` produces for transformer-style
# ``x.reshape(x.size(0), -1)`` code) lift from propagated metadata when the
# metadata is fully concrete. The MKT-1342 census attributed the FX-traced
# lift gap partly to this spelling: the registry gate already accepts the
# nodes, but the lowering required literal int dims, so every size()-arg
# reshape fell back to an opaque leaf and the layout rules never saw it.
# ---------------------------------------------------------------------------


class _SizeArgReshapeNet(nn.Module):
    """Six size()-arg reshape/view spellings in one chain (9 size nodes)."""

    def __init__(self) -> None:
        super().__init__()
        self.lin = nn.Linear(12, 12)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = x.reshape(x.size(0), -1)
        b = a.view(a.size(0), a.size(1), 1)
        c = b.reshape(b.size(0), -1)
        d = torch.reshape(c, (c.size(0), -1))
        e = d.view((d.size(0), d.size(-1)))
        f = e.reshape(e.size(-2), e.size(-1))
        return self.lin(f)


def _size_reshape_census(gm: fx.GraphModule) -> tuple[list[fx.Node], list[fx.Node]]:
    reshape_nodes: list[fx.Node] = []
    size_nodes: list[fx.Node] = []
    for node in gm.graph.nodes:
        if node.op == "call_method" and node.target == "size":
            size_nodes.append(node)
        descriptor = lookup_op(node)
        if descriptor is not None and descriptor.name in ("reshape", "view"):
            reshape_nodes.append(node)
    return reshape_nodes, size_nodes


def _raw_dims(node: fx.Node) -> tuple[Any, ...]:
    raw = node.args[1] if len(node.args) >= 2 else ()
    return tuple(raw) if isinstance(raw, (tuple, list)) else tuple(node.args[1:])


def _run_size_net(monkeypatch, engine, gm, sample, dynamic_shapes=None):
    monkeypatch.delenv("MARKAT_REQUIRE_RS", raising=False)
    monkeypatch.setenv("MARKAT_EGRAPH", engine)
    with torch.no_grad():
        reference = gm(sample)
    events = run_egraph_simplification(
        gm,
        config=AlgebraicConfig(enabled=True),
        hardware=HardwareProfile(),
        example_inputs=(sample,),
        dynamic_shapes=dynamic_shapes,
    )
    with torch.no_grad():
        output = gm(sample)
    return events, reference, output


@pytest.mark.parametrize("engine", ENGINES)
def test_size_arg_reshapes_census_lift_and_collapse_end_to_end(
    monkeypatch: pytest.MonkeyPatch, engine
) -> None:
    """Census (MKT-1342/MKT-1351): 6 reshape/view nodes carry 9 size() args
    and all 6 pass the lifting gate, yet pre-fix 0/6 lifted (the lowering
    required literal int dims), so ``reshape_collapse`` never fired on the
    FX spelling while the export spelling of the same module collapses.
    Post-fix all 6 resolve from concrete propagated metadata."""
    torch.manual_seed(1351)
    gm = fx.symbolic_trace(_SizeArgReshapeNet().eval())
    sample = torch.randn(2, 3, 4)
    reshape_nodes, size_nodes = _size_reshape_census(gm)
    assert len(reshape_nodes) == 6, engine
    assert len(size_nodes) == 9, engine
    assert all(any(isinstance(d, fx.Node) for d in _raw_dims(n)) for n in reshape_nodes), engine
    modules = dict(gm.named_modules())
    assert all(_is_algebraic_node(n, modules) for n in reshape_nodes), engine
    events, reference, output = _run_size_net(monkeypatch, engine, gm, sample)
    assert events, engine
    assert "reshape_collapse" in events[0].rule_name, (engine, events[0].rule_name)
    assert events[0].nodes_after < events[0].nodes_before, engine
    assert torch.equal(output, reference), engine
    remaining_reshapes, remaining_sizes = _size_reshape_census(gm)
    assert not remaining_sizes, (engine, [n.name for n in remaining_sizes])
    for node in remaining_reshapes:
        dims = _raw_dims(node)
        # The input node is args[0]; every shape argument is a literal int
        # (a preserved -1 included), never a size() node.
        assert all(isinstance(d, int) and not isinstance(d, bool) for d in dims), (
            engine,
            node.name,
            [d.name if isinstance(d, fx.Node) else d for d in dims],
        )


@pytest.mark.parametrize("engine", ENGINES)
def test_size_arg_reshapes_decline_under_declared_dynamic_shapes(
    monkeypatch: pytest.MonkeyPatch, engine
) -> None:
    """A declared dynamic axis makes the propagated shapes symbolic, so the
    size() substitution must decline exactly as before: the original
    call_method reshape/view nodes and their size() producers survive
    verbatim and the output is unchanged."""
    from torch.export import Dim

    torch.manual_seed(1351)
    gm = fx.symbolic_trace(_SizeArgReshapeNet().eval())
    sample = torch.randn(2, 3, 4)
    dynamic = {"x": {0: Dim("B", min=1, max=8)}}
    events, reference, output = _run_size_net(
        monkeypatch, engine, gm, sample, dynamic_shapes=dynamic
    )
    assert torch.equal(output, reference), engine
    assert "reshape_collapse" not in "".join(e.rule_name for e in events), (
        engine,
        [e.rule_name for e in events],
    )
    reshape_nodes, size_nodes = _size_reshape_census(gm)
    assert len(reshape_nodes) == 6, engine
    assert len(size_nodes) == 9, engine
    assert all(
        any(isinstance(d, fx.Node) for d in _raw_dims(n)) for n in reshape_nodes
    ), engine


@pytest.mark.parametrize("engine", ENGINES)
def test_size_arg_reshapes_decline_without_example_inputs(
    monkeypatch: pytest.MonkeyPatch, engine
) -> None:
    """With no example inputs the propagated shapes carry fresh symbols, so
    the substitution declines (never guesses) and does not raise."""
    torch.manual_seed(1351)
    gm = fx.symbolic_trace(_SizeArgReshapeNet().eval())
    sample = torch.randn(2, 3, 4)
    with torch.no_grad():
        reference = gm(sample)
    monkeypatch.delenv("MARKAT_REQUIRE_RS", raising=False)
    monkeypatch.setenv("MARKAT_EGRAPH", engine)
    events = run_egraph_simplification(
        gm,
        config=AlgebraicConfig(enabled=True),
        hardware=HardwareProfile(),
        example_inputs=None,
    )
    assert isinstance(events, list), engine
    with torch.no_grad():
        output = gm(sample)
    assert torch.equal(output, reference), engine
    reshape_nodes, size_nodes = _size_reshape_census(gm)
    assert len(size_nodes) == 9, engine
    assert all(
        any(isinstance(d, fx.Node) for d in _raw_dims(n)) for n in reshape_nodes
    ), engine


def _case_reshape_node(stamps: dict[str, Any], make_args) -> fx.Node:
    graph = fx.Graph()
    x = graph.placeholder("x")
    y = graph.placeholder("y")
    if "x" in stamps:
        x.meta["markat_shape"] = stamps["x"]
    if "y" in stamps:
        y.meta["markat_shape"] = stamps["y"]
    node = graph.call_method("reshape", make_args(graph, x, y))
    if "node" in stamps:
        node.meta["markat_shape"] = stamps["node"]
    return node


def _size(graph, source, index):
    return graph.call_method("size", (source, index))


def test_size_arg_resolver_accepts_concrete_spellings() -> None:
    # Positive index, varargs method spelling; -1 preserved unresolved.
    node = _case_reshape_node(
        {"x": (2, 3, 4), "y": (2, 3, 4), "node": (2, 12)},
        lambda g, x, y: (x, _size(g, y, 0), -1),
    )
    assert _resolve_size_arg_reshape_dims(node) == (2, -1)
    # Negative indices normalize against the source rank.
    node = _case_reshape_node(
        {"x": (2, 12), "y": (2, 12), "node": (2, 12)},
        lambda g, x, y: (x, _size(g, y, -2), _size(g, y, -1)),
    )
    assert _resolve_size_arg_reshape_dims(node) == (2, 12)
    # Tuple spelling (torch.reshape(x, (size, -1)) / x.view((size, -1))).
    node = _case_reshape_node(
        {"x": (2, 3, 4), "y": (2, 3, 4), "node": (2, 12)},
        lambda g, x, y: (x, (_size(g, y, 0), -1)),
    )
    assert _resolve_size_arg_reshape_dims(node) == (2, -1)
    # The size() source need not be the reshape input: its own propagated
    # shape decides the substituted extent.
    node = _case_reshape_node(
        {"x": (2, 12), "y": (2, 99), "node": (2, 12)},
        lambda g, x, y: (x, _size(g, y, 0), -1),
    )
    assert _resolve_size_arg_reshape_dims(node) == (2, -1)
    # A zero extent resolves like any other concrete dim.
    node = _case_reshape_node(
        {"x": (0, 3), "y": (0, 3), "node": (0, 3)},
        lambda g, x, y: (x, _size(g, y, 0), -1),
    )
    assert _resolve_size_arg_reshape_dims(node) == (0, -1)


def test_size_arg_resolver_declines_malformed_reshape_nodes() -> None:
    graph = fx.Graph()
    x = graph.placeholder("x")
    x.meta["markat_shape"] = (2, 3)
    # Fewer than two args, and a non-node reshape input, have no dims to
    # resolve (the call site guards arity; the helper stays total).
    assert _resolve_size_arg_reshape_dims(graph.call_method("reshape", (x,))) is None
    assert _resolve_size_arg_reshape_dims(graph.call_method("reshape", (5, -1))) is None


def test_size_arg_resolver_requires_a_size_arg() -> None:
    # The literal-only path owns all-int dims; the resolver declines them
    # so the call site keeps exactly one owner per spelling.
    node = _case_reshape_node(
        {"x": (2, 3, 4), "node": (2, 12)},
        lambda g, x, y: (x, 2, -1),
    )
    assert _resolve_size_arg_reshape_dims(node) is None


@pytest.mark.parametrize(
    "stamps,make_args",
    [
        # Symbolic source shape (declared dynamic axis).
        (
            {"x": (2, 3, 4), "y": ("B", 3, 4), "node": (2, 12)},
            lambda g, x, y: (x, _size(g, y, 0), -1),
        ),
        # Symbolic reshape-node output shape.
        (
            {"x": (2, 3, 4), "y": (2, 3, 4), "node": ("B", 12)},
            lambda g, x, y: (x, _size(g, y, 0), -1),
        ),
        # Symbolic reshape input shape.
        (
            {"x": ("B", 3, 4), "y": (2, 3, 4), "node": (2, 12)},
            lambda g, x, y: (x, _size(g, y, 0), -1),
        ),
        # Missing source metadata.
        (
            {"x": (2, 3, 4), "node": (2, 12)},
            lambda g, x, y: (x, _size(g, y, 0), -1),
        ),
        # Missing reshape-node metadata.
        (
            {"x": (2, 3, 4), "y": (2, 3, 4)},
            lambda g, x, y: (x, _size(g, y, 0), -1),
        ),
        # Missing input metadata.
        (
            {"y": (2, 3, 4), "node": (2, 12)},
            lambda g, x, y: (x, _size(g, y, 0), -1),
        ),
        # Inconsistent metadata: size(0) is 2 but the output extent is 3.
        (
            {"x": (2, 3, 4), "y": (2, 3, 4), "node": (3, 12)},
            lambda g, x, y: (x, _size(g, y, 0), -1),
        ),
        # Rank mismatch between resolved dims and the output shape.
        (
            {"x": (2, 3, 4), "y": (2, 3, 4), "node": (2, 12)},
            lambda g, x, y: (x, _size(g, y, 0), 3, -1),
        ),
        # Two inferred dims: preserved -1 semantics never guess.
        (
            {"x": (2, 3, 4), "y": (2, 3, 4), "node": (2, 12, 1)},
            lambda g, x, y: (x, _size(g, y, 0), -1, -1),
        ),
        # Index out of range, both directions.
        (
            {"x": (2, 3, 4), "y": (2, 3, 4), "node": (2, 12)},
            lambda g, x, y: (x, _size(g, y, 5), -1),
        ),
        (
            {"x": (2, 3, 4), "y": (2, 3, 4), "node": (2, 12)},
            lambda g, x, y: (x, _size(g, y, -4), -1),
        ),
        # size() with no index returns a tuple, not a dim.
        (
            {"x": (2, 3, 4), "y": (2, 3, 4), "node": (2, 12)},
            lambda g, x, y: (x, g.call_method("size", (y,)), -1),
        ),
        # Keyword spelling of the index declines.
        (
            {"x": (2, 3, 4), "y": (2, 3, 4), "node": (2, 12)},
            lambda g, x, y: (x, g.create_node("call_method", "size", (y,), {"dim": 0}), -1),
        ),
        # Computed (node) and bool indices decline.
        (
            {"x": (2, 3, 4), "y": (2, 3, 4), "node": (2, 12)},
            lambda g, x, y: (x, _size(g, y, x), -1),
        ),
        (
            {"x": (2, 3, 4), "y": (2, 3, 4), "node": (2, 12)},
            lambda g, x, y: (x, _size(g, y, True), -1),
        ),
        # Non-size node arguments decline: x.shape getattr, and the export
        # aten.sym_size.int spelling (its SymInt value is not a literal).
        (
            {"x": (2, 3, 4), "y": (2, 3, 4), "node": (2, 12)},
            lambda g, x, y: (x, g.call_function(getattr, (y, "shape")), -1),
        ),
        (
            {"x": (2, 3, 4), "y": (2, 3, 4), "node": (2, 12)},
            lambda g, x, y: (
                x,
                g.call_function(torch.ops.aten.sym_size.int, (y, 0)),
                -1,
            ),
        ),
        # A literal dim below -1 mixed with a size() arg is inconsistent.
        (
            {"x": (2, 3, 4), "y": (2, 3, 4), "node": (2, 12)},
            lambda g, x, y: (x, _size(g, y, 0), -2),
        ),
        # Positional dims agree but the numels do not (24 in, 12 out).
        (
            {"x": (2, 3, 4), "y": (2, 3, 4), "node": (2, 6)},
            lambda g, x, y: (x, _size(g, y, 0), -1),
        ),
        # A call_method other than size is not a size() source.
        (
            {"x": (2, 3, 4), "y": (2, 3, 4), "node": (2, 12)},
            lambda g, x, y: (x, g.call_method("dim", (y, 0)), -1),
        ),
        # size() on a non-node source carries no propagated shape.
        (
            {"x": (2, 3, 4), "y": (2, 3, 4), "node": (2, 12)},
            lambda g, x, y: (x, g.call_method("size", (5, 0)), -1),
        ),
    ],
)
def test_size_arg_resolver_declines_unsafe_spellings(stamps, make_args) -> None:
    import sympy

    # String dims stand in for sympy symbols, the shape the dynamic
    # propagation actually stamps; resolve them before building the case.
    stamps = {
        key: tuple(sympy.Symbol(d) if isinstance(d, str) else d for d in shape)
        for key, shape in stamps.items()
    }
    node = _case_reshape_node(stamps, make_args)
    assert _resolve_size_arg_reshape_dims(node) is None


# ---------------------------------------------------------------------------
# MKT-1357: transpose nodes whose dim arguments are ``size()`` calls lift
# from propagated metadata under the MKT-1351 concrete+consistent contract.
# Census before the fix (FX-traced, both engines): the method spelling
# ``x.transpose(0, x.size(0))``, ``x.transpose(x.size(0), -1)``, the
# negative-index ``x.size(-3)`` spelling, a different-source ``y.size(0)``,
# the ``torch.transpose`` function spelling, and the ``aten.transpose.int``
# spelling all passed the lifting gate yet 0 lifted -- every one survived
# verbatim with its size() producer, because transpose lowering accepted
# only literal int dims. Literal-dim spellings lifted in both forms.
# ---------------------------------------------------------------------------


class _SizeArgTransposeNet(nn.Module):
    """Five size()-arg transpose spellings, runtime-valid on (2, 3, 4, 5)/(1, 7).

    ``x.size(0)`` is 2, so the resolved dim pairs are (0, 2), (2, 3),
    (1, 2), (0, 1) and (0, 2) -- four distinct unordered dim pairs.
    """

    def forward(
        self, x: torch.Tensor, y: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        trigger = -(-x)  # lifts and splices, so behaviour is tested under rewriting
        a = x.transpose(0, x.size(0))  # dims (0, 2)
        b = x.transpose(x.size(0), -1)  # dims (2, 3) after -1 normalization
        c = torch.transpose(x, 1, x.size(0))  # dims (1, 2)
        d = x.transpose(0, y.size(0))  # size source differs from input: dims (0, 1)
        e = torch.ops.aten.transpose.int(x, 0, x.size(0))  # dims (0, 2)
        return trigger, a, b, c, d, e


def _transpose_census(gm: fx.GraphModule) -> list[fx.Node]:
    nodes: list[fx.Node] = []
    for node in gm.graph.nodes:
        descriptor = lookup_op(node)
        if descriptor is not None and descriptor.name == "transpose":
            nodes.append(node)
    return nodes


def _size_nodes(gm: fx.GraphModule) -> list[fx.Node]:
    return [
        node
        for node in gm.graph.nodes
        if node.op == "call_method" and node.target == "size"
    ]


@pytest.mark.parametrize("engine", ENGINES)
def test_size_arg_transposes_census_lift_end_to_end(
    monkeypatch: pytest.MonkeyPatch, engine
) -> None:
    """All five size()-arg spellings passed the gate pre-fix yet 0 lifted;
    post-fix each resolves to normalized literal dims and splices to the
    canonical ``torch.transpose`` emission in both engines."""
    monkeypatch.delenv("MARKAT_REQUIRE_RS", raising=False)
    monkeypatch.setenv("MARKAT_EGRAPH", engine)
    torch.manual_seed(1357)
    x = torch.randn(2, 3, 4, 5)
    y = torch.randn(1, 7)
    gm = fx.symbolic_trace(_SizeArgTransposeNet().eval())
    transpose_nodes = _transpose_census(gm)
    assert len(transpose_nodes) == 5, engine
    assert len(_size_nodes(gm)) == 5, engine
    modules = dict(gm.named_modules())
    assert all(_is_algebraic_node(n, modules) for n in transpose_nodes), engine
    assert all(
        any(isinstance(arg, fx.Node) for arg in n.args[1:]) for n in transpose_nodes
    ), engine
    with torch.no_grad():
        reference = gm(x, y)
    events = run_egraph_simplification(
        gm,
        config=AlgebraicConfig(enabled=True),
        hardware=HardwareProfile(),
        example_inputs=(x, y),
    )
    assert events, engine
    with torch.no_grad():
        output = gm(x, y)
    assert all(torch.equal(ref, out) for ref, out in zip(reference, output)), engine
    # No size() producer and no method/aten transpose spelling survives: the
    # splice re-emits canonical torch.transpose over normalized literal dims
    # (a/e share dims (0, 2) on the same input, so they emit once). Dim pairs
    # are unordered -- transpose(d0, d1) always swaps the same two axes --
    # so compare them as frozensets.
    assert not _size_nodes(gm), engine
    remaining = _transpose_census(gm)
    assert remaining, engine
    assert all(
        n.op == "call_function" and n.target is torch.transpose for n in remaining
    ), engine
    assert {frozenset((n.args[1], n.args[2])) for n in remaining} == {
        frozenset((0, 2)),
        frozenset((2, 3)),
        frozenset((1, 2)),
        frozenset((0, 1)),
    }, engine


@pytest.mark.parametrize("engine", ENGINES)
def test_size_arg_transposes_decline_under_declared_dynamic_shapes(
    monkeypatch: pytest.MonkeyPatch, engine
) -> None:
    """A declared dynamic axis makes the propagated shapes symbolic, so the
    size() substitution must decline exactly as before: the original
    transpose nodes and their size() producers survive verbatim."""
    from torch.export import Dim

    monkeypatch.delenv("MARKAT_REQUIRE_RS", raising=False)
    monkeypatch.setenv("MARKAT_EGRAPH", engine)
    torch.manual_seed(1357)
    x = torch.randn(2, 3, 4, 5)
    y = torch.randn(1, 7)
    gm = fx.symbolic_trace(_SizeArgTransposeNet().eval())
    with torch.no_grad():
        reference = gm(x, y)
    run_egraph_simplification(
        gm,
        config=AlgebraicConfig(enabled=True),
        hardware=HardwareProfile(),
        example_inputs=(x, y),
        dynamic_shapes={"x": {0: Dim("B", min=1, max=8)}},
    )
    with torch.no_grad():
        output = gm(x, y)
    assert all(torch.equal(ref, out) for ref, out in zip(reference, output)), engine
    assert len(_transpose_census(gm)) == 5, engine
    assert len(_size_nodes(gm)) == 5, engine
    assert all(
        any(isinstance(arg, fx.Node) for arg in n.args[1:])
        for n in _transpose_census(gm)
    ), engine


@pytest.mark.parametrize("engine", ENGINES)
def test_size_arg_transposes_decline_without_example_inputs(
    monkeypatch: pytest.MonkeyPatch, engine
) -> None:
    """With no example inputs the propagated shapes carry fresh symbols, so
    the substitution declines (never guesses) and does not raise. This path
    also exercises the metadata placeholder-hint scan, which must skip
    size()-arg transpose dims instead of int()-ing a Node (MKT-1357)."""
    monkeypatch.delenv("MARKAT_REQUIRE_RS", raising=False)
    monkeypatch.setenv("MARKAT_EGRAPH", engine)
    torch.manual_seed(1357)
    x = torch.randn(2, 3, 4, 5)
    y = torch.randn(1, 7)
    gm = fx.symbolic_trace(_SizeArgTransposeNet().eval())
    with torch.no_grad():
        reference = gm(x, y)
    events = run_egraph_simplification(
        gm,
        config=AlgebraicConfig(enabled=True),
        hardware=HardwareProfile(),
        example_inputs=None,
    )
    assert isinstance(events, list), engine
    with torch.no_grad():
        output = gm(x, y)
    assert all(torch.equal(ref, out) for ref, out in zip(reference, output)), engine
    assert len(_transpose_census(gm)) == 5, engine
    assert len(_size_nodes(gm)) == 5, engine
    assert all(
        any(isinstance(arg, fx.Node) for arg in n.args[1:])
        for n in _transpose_census(gm)
    ), engine


def _case_transpose_node(stamps: dict[str, Any], make_args, aten: bool = False) -> fx.Node:
    graph = fx.Graph()
    x = graph.placeholder("x")
    y = graph.placeholder("y")
    if "x" in stamps:
        x.meta["markat_shape"] = stamps["x"]
    if "y" in stamps:
        y.meta["markat_shape"] = stamps["y"]
    if aten:
        node = graph.call_function(torch.ops.aten.transpose.int, make_args(graph, x, y))
    else:
        node = graph.call_method("transpose", make_args(graph, x, y))
    if "node" in stamps:
        node.meta["markat_shape"] = stamps["node"]
    return node


def test_size_arg_transpose_resolver_accepts_concrete_spellings() -> None:
    # Size arg in the second position, positive index.
    node = _case_transpose_node(
        {"x": (1, 4, 5), "node": (4, 1, 5)},
        lambda g, x, y: (x, 0, _size(g, x, 0)),
    )
    assert _resolve_size_arg_transpose_dims(node) == (0, 1)
    # Size arg in the first position; the literal -1 normalizes against the
    # input rank, so the pair is absolute.
    node = _case_transpose_node(
        {"x": (1, 4, 5), "node": (1, 5, 4)},
        lambda g, x, y: (x, _size(g, x, 0), -1),
    )
    assert _resolve_size_arg_transpose_dims(node) == (1, 2)
    # Negative size() indices normalize against the source rank.
    node = _case_transpose_node(
        {"x": (1, 4, 5), "node": (4, 1, 5)},
        lambda g, x, y: (x, _size(g, x, -3), 0),
    )
    assert _resolve_size_arg_transpose_dims(node) == (1, 0)
    # The size() source need not be the transpose input.
    node = _case_transpose_node(
        {"x": (1, 4, 5), "y": (1, 7), "node": (4, 1, 5)},
        lambda g, x, y: (x, 0, _size(g, y, 0)),
    )
    assert _resolve_size_arg_transpose_dims(node) == (0, 1)
    # Both dims from size() args, resolving to the same axis (identity swap).
    node = _case_transpose_node(
        {"x": (1, 4, 5), "node": (1, 4, 5)},
        lambda g, x, y: (x, _size(g, x, 0), _size(g, x, -3)),
    )
    assert _resolve_size_arg_transpose_dims(node) == (1, 1)
    # A zero extent in the size source resolves like any other concrete dim.
    node = _case_transpose_node(
        {"x": (0, 4, 5), "node": (4, 0, 5)},
        lambda g, x, y: (x, _size(g, x, 0), 1),
    )
    assert _resolve_size_arg_transpose_dims(node) == (0, 1)
    # The aten.transpose.int spelling resolves identically (same args shape).
    node = _case_transpose_node(
        {"x": (1, 4, 5), "node": (4, 1, 5)},
        lambda g, x, y: (x, 0, _size(g, x, 0)),
        aten=True,
    )
    assert _resolve_size_arg_transpose_dims(node) == (0, 1)


def test_size_arg_transpose_resolver_declines_malformed_and_literal_nodes() -> None:
    graph = fx.Graph()
    x = graph.placeholder("x")
    x.meta["markat_shape"] = (1, 4, 5)
    # The literal-only path owns all-int dims; the resolver declines them so
    # the call site keeps exactly one owner per spelling.
    literal = graph.call_method("transpose", (x, 0, 1))
    literal.meta["markat_shape"] = (4, 1, 5)
    assert _resolve_size_arg_transpose_dims(literal) is None
    # Arity and a non-node input carry no dims to resolve.
    assert _resolve_size_arg_transpose_dims(graph.call_method("transpose", (x, _size(graph, x, 0)))) is None
    assert _resolve_size_arg_transpose_dims(graph.call_method("transpose", (5, 0, _size(graph, x, 0)))) is None
    # A keyword spelling on the transpose node itself declines.
    kwarg_node = graph.create_node(
        "call_method", "transpose", (x, 0, _size(graph, x, 0)), {"dim1": 1}
    )
    kwarg_node.meta["markat_shape"] = (4, 1, 5)
    assert _resolve_size_arg_transpose_dims(kwarg_node) is None


@pytest.mark.parametrize(
    "stamps,make_args",
    [
        # Symbolic size source shape (declared dynamic axis).
        (
            {"x": (1, 4, 5), "y": ("B", 7), "node": (4, 1, 5)},
            lambda g, x, y: (x, 0, _size(g, y, 0)),
        ),
        # Symbolic transpose-node output shape.
        (
            {"x": (1, 4, 5), "node": ("B", 1, 5)},
            lambda g, x, y: (x, 0, _size(g, x, 0)),
        ),
        # Symbolic transpose input shape.
        (
            {"x": ("B", 4, 5), "node": (4, 1, 5)},
            lambda g, x, y: (x, 0, _size(g, x, 0)),
        ),
        # Missing size-source metadata.
        (
            {"x": (1, 4, 5), "node": (4, 1, 5)},
            lambda g, x, y: (x, 0, _size(g, y, 0)),
        ),
        # Missing transpose-node metadata.
        (
            {"x": (1, 4, 5), "y": (1, 7)},
            lambda g, x, y: (x, 0, _size(g, y, 0)),
        ),
        # Missing transpose-input metadata.
        (
            {"y": (1, 7), "node": (4, 1, 5)},
            lambda g, x, y: (x, 0, _size(g, y, 0)),
        ),
        # Inconsistent metadata: dims (0, 1) swap (1,4,5) to (4,1,5), not (1,4,5).
        (
            {"x": (1, 4, 5), "node": (1, 4, 5)},
            lambda g, x, y: (x, 0, _size(g, x, 0)),
        ),
        # Rank mismatch between input and output shapes.
        (
            {"x": (1, 4, 5), "node": (4, 1)},
            lambda g, x, y: (x, 0, _size(g, x, 0)),
        ),
        # Resolved size() value is not a valid dim of the input (5 >= rank 3).
        (
            {"x": (1, 4, 5), "y": (5, 7), "node": (4, 1, 5)},
            lambda g, x, y: (x, 0, _size(g, y, 0)),
        ),
        # Literal dim out of range, both directions.
        (
            {"x": (1, 4, 5), "node": (4, 1, 5)},
            lambda g, x, y: (x, _size(g, x, 0), 5),
        ),
        (
            {"x": (1, 4, 5), "node": (4, 1, 5)},
            lambda g, x, y: (x, _size(g, x, 0), -4),
        ),
        # size() index out of range, both directions.
        (
            {"x": (1, 4, 5), "node": (4, 1, 5)},
            lambda g, x, y: (x, 0, _size(g, x, 5)),
        ),
        (
            {"x": (1, 4, 5), "node": (4, 1, 5)},
            lambda g, x, y: (x, 0, _size(g, x, -4)),
        ),
        # size() with no index returns a tuple, not a dim.
        (
            {"x": (1, 4, 5), "node": (4, 1, 5)},
            lambda g, x, y: (x, 0, g.call_method("size", (x,))),
        ),
        # Keyword spelling of the size() index declines.
        (
            {"x": (1, 4, 5), "node": (4, 1, 5)},
            lambda g, x, y: (x, 0, g.create_node("call_method", "size", (x,), {"dim": 0})),
        ),
        # Computed (node), bool, and float dim spellings decline.
        (
            {"x": (1, 4, 5), "node": (4, 1, 5)},
            lambda g, x, y: (x, 0, _size(g, x, x)),
        ),
        (
            {"x": (1, 4, 5), "node": (4, 1, 5)},
            lambda g, x, y: (x, 0, _size(g, x, True)),
        ),
        (
            {"x": (1, 4, 5), "node": (4, 1, 5)},
            lambda g, x, y: (x, True, _size(g, x, 0)),
        ),
        (
            {"x": (1, 4, 5), "node": (4, 1, 5)},
            lambda g, x, y: (x, 0.0, _size(g, x, 0)),
        ),
        # Non-size node arguments decline: x.shape getattr, the export
        # aten.sym_size.int spelling, and a dim() call.
        (
            {"x": (1, 4, 5), "node": (4, 1, 5)},
            lambda g, x, y: (x, 0, g.call_function(getattr, (x, "shape"))),
        ),
        (
            {"x": (1, 4, 5), "node": (4, 1, 5)},
            lambda g, x, y: (
                x,
                0,
                g.call_function(torch.ops.aten.sym_size.int, (x, 0)),
            ),
        ),
        (
            {"x": (1, 4, 5), "node": (4, 1, 5)},
            lambda g, x, y: (x, 0, g.call_method("dim", (x,))),
        ),
        # size() on a non-node source carries no propagated shape.
        (
            {"x": (1, 4, 5), "node": (4, 1, 5)},
            lambda g, x, y: (x, 0, g.call_method("size", (5, 0))),
        ),
    ],
)
def test_size_arg_transpose_resolver_declines_unsafe_spellings(stamps, make_args) -> None:
    import sympy

    # String dims stand in for sympy symbols, the shape the dynamic
    # propagation actually stamps; resolve them before building the case.
    stamps = {
        key: tuple(sympy.Symbol(d) if isinstance(d, str) else d for d in shape)
        for key, shape in stamps.items()
    }
    node = _case_transpose_node(stamps, make_args)
    assert _resolve_size_arg_transpose_dims(node) is None





# ---------------------------------------------------------------------------
# MKT-1349: clone/expand layout transparency. Clone materializes a copy, so
# it lifts only under a load-bearing gate (direct opaque/output/contraction
# consumers decline, mirroring MKT-210's contiguous gate); preserve-format
# clones are value+layout identities for algebraic consumers and fold.
# Expand is a view: identity-size expands fold so layout chains compose
# through them, true broadcasts stay as expand e-nodes (slot layouts cannot
# represent duplication).
# ---------------------------------------------------------------------------


def _clone_nodes(gm: fx.GraphModule) -> list[fx.Node]:
    return [
        node
        for node in gm.graph.nodes
        if (node.op == "call_method" and node.target == "clone")
        or (
            node.op == "call_function"
            and node.target
            in (torch.clone, torch.ops.aten.clone.default)
        )
    ]


def _expand_nodes(gm: fx.GraphModule) -> list[fx.Node]:
    return [
        node
        for node in gm.graph.nodes
        if (node.op == "call_method" and node.target == "expand")
        or (
            node.op == "call_function"
            and node.target is torch.ops.aten.expand.default
        )
    ]


def test_clone_expand_spellings_resolve_and_pass_the_gate() -> None:
    graph = fx.Graph()
    x = graph.placeholder("x")
    accepted = [
        graph.call_function(torch.clone, (x,)),
        graph.call_method("clone", (x,)),
        graph.call_function(torch.ops.aten.clone.default, (x,)),
        graph.call_function(
            torch.ops.aten.clone.default,
            (x,),
            {"memory_format": torch.preserve_format},
        ),
        graph.call_function(
            torch.clone, (x,), {"memory_format": torch.contiguous_format}
        ),
        graph.call_function(torch.ops.aten.expand.default, (x, [4, 2, 3])),
        graph.call_method("expand", (x, 4, 2, 3)),
        graph.call_method("expand", (x, (4, 2, 3))),
        graph.call_method("expand", (x, -1, 3)),
        graph.call_function(torch.ops.aten.expand.default, (x, [-1, 3])),
    ]
    for node in accepted:
        descriptor = lookup_op(node)
        assert descriptor is not None, (node.op, node.target)
        assert descriptor.liftable is True, (node.op, node.target)
        assert _is_algebraic_node(node, {}) is True, (node.args, node.kwargs)
    declined = [
        graph.call_function(torch.clone, (x,), {"memory_format": 1}),
        graph.call_function(torch.clone, (x,), {"memory_format": "preserve"}),
        graph.call_function(torch.clone, (x,), {"memory_format": x}),
        graph.call_function(torch.clone, (x,), {"bogus": 1}),
        graph.call_function(torch.clone, (x, torch.preserve_format)),
        graph.call_function(torch.clone, ()),
        graph.call_function(torch.ops.aten.expand.default, (x, [4, 2.0])),
        graph.call_function(torch.ops.aten.expand.default, (x, [4, True])),
        graph.call_function(torch.ops.aten.expand.default, (x, x)),
        graph.call_function(torch.ops.aten.expand.default, (x, [4, -2])),
        graph.create_node(
            "call_function", torch.ops.aten.expand.default, (x, [4, 3]), {"bogus": 1}
        ),
        graph.call_method("expand", (x,)),
        graph.call_method("expand", (x, ())),
        graph.call_function(torch.ops.aten.expand.default, (x, [])),
    ]
    for node in declined:
        assert _is_algebraic_node(node, {}) is False, (node.args, node.kwargs)


def test_load_bearing_clone_gate_direct_consumers() -> None:
    """Direct-edge analogue of MKT-210: opaque/output/direct-contraction
    consumers are load-bearing; a layout-op consumer is not."""

    def _graph(user_kind: str, memory_format, sibling_opaque: bool = False):
        graph = fx.Graph()
        x = graph.placeholder("x")
        if memory_format is None:
            clone = graph.call_method("clone", (x,))
        else:
            clone = graph.create_node(
                "call_function",
                torch.ops.aten.clone.default,
                (x,),
                {"memory_format": memory_format},
            )
        if sibling_opaque:
            # The cloned input also feeds an opaque consumer (which may
            # observe/mutate its storage): the snapshot must survive.
            graph.call_function(torch.topk, (x, 1))
        if user_kind == "add":
            out = graph.call_function(operator.add, (clone, x))
        elif user_kind == "permute":
            out = graph.call_function(torch.permute, (clone, (1, 0)))
        elif user_kind == "matmul":
            out = graph.call_function(torch.matmul, (clone, x))
        elif user_kind == "sigmoid":
            # topk stands in for a genuinely opaque consumer (sigmoid is
            # algebraic since MKT-1350 and would not be load-bearing).
            out = graph.call_function(torch.topk, (clone, 1))
        elif user_kind == "select":
            out = graph.call_function(torch.ops.aten.select.int, (clone, 0))
        else:  # output
            out = clone
        graph.output(out)
        return clone

    preserve = torch.preserve_format
    contiguous = torch.contiguous_format
    cases = [
        ("add", None, False),
        ("add", preserve, False),
        ("add", contiguous, False),
        ("permute", contiguous, False),
        ("matmul", None, True),
        ("matmul", preserve, True),
        ("matmul", contiguous, True),
        ("sigmoid", None, True),
        ("sigmoid", contiguous, True),
        ("select", contiguous, True),
        ("output", None, True),
        ("output", contiguous, True),
    ]
    for user_kind, fmt, expected in cases:
        clone = _graph(user_kind, fmt)
        assert _is_load_bearing_clone(clone, {}) is expected, (user_kind, fmt)
    # Input-sibling opaque consumer: the clone is a snapshot of storage
    # another (opaque) node also observes, so it declines.
    clone = _graph("add", None, sibling_opaque=True)
    assert _is_load_bearing_clone(clone, {}) is True
    # Direct nn.Linear module consumer is a contraction edge.
    graph = fx.Graph()
    x = graph.placeholder("x")
    clone = graph.call_method("clone", (x,))
    linear = graph.call_module("lin", (clone,))
    graph.output(linear)
    assert _is_load_bearing_clone(clone, {"lin": nn.Linear(8, 8)}) is True


def test_load_bearing_materializer_gate_transitive_snapshot_views() -> None:
    """MKT-1365: the snapshot guard follows alias-preserving views of the
    materialized input transitively. A view of the cloned tensor feeding an
    in-place (or otherwise opaque) consumer taints the clone even though the
    view itself is algebraic; a view chain ending at algebraic consumers
    does not. The contiguous gate shares the same snapshot helper."""

    def _build(kind: str, materializer: str):
        graph = fx.Graph()
        x = graph.placeholder("x")
        # Ancestor kinds materialize a view of ``x``; the mutation (or the
        # algebraic consumer) hangs off a sibling view of the same base.
        src = graph.call_method("permute", (x, (1, 0))) if kind.startswith("ancestor_") else x
        if materializer == "clone":
            node = graph.call_method("clone", (src,))
        else:
            node = graph.call_method("contiguous", (src,))
        if kind == "direct_mutation":
            mut = graph.call_method("add_", (x, 1.0))
        elif kind == "view_mutation":
            view = graph.call_method("reshape", (x, -1))
            mut = graph.call_method("add_", (view, 1.0))
        elif kind == "two_view_mutation":
            view = graph.call_method("permute", (x, (1, 0)))
            view = graph.call_method("reshape", (view, -1))
            mut = graph.call_method("add_", (view, 1.0))
        elif kind == "select_mutation":
            view = graph.call_function(torch.ops.aten.select.int, (x, 0, 0))
            mut = graph.call_method("add_", (view, 1.0))
        elif kind == "split_getitem_mutation":
            pieces = graph.call_method("split", (x, 2, 0))
            view = graph.call_function(operator.getitem, (pieces, 0))
            mut = graph.call_method("add_", (view, 1.0))
        elif kind == "view_observer":
            view = graph.call_method("reshape", (x, -1))
            mut = graph.call_function(torch.topk, (view, 1))
        elif kind == "view_algebraic":
            view = graph.call_method("reshape", (x, -1))
            mut = graph.call_function(operator.add, (view, 1.0))
        elif kind == "view_chain_algebraic":
            view = graph.call_method("permute", (x, (1, 0)))
            view = graph.call_method("reshape", (view, -1))
            mut = graph.call_function(operator.mul, (view, 2.0))
        elif kind == "opaque_slice_view":
            view = graph.call_function(
                torch.ops.aten.slice.Tensor, (x, 0, 1, None, 1)
            )
            mut = graph.call_method("add_", (view, 1.0))
        elif kind == "diamond_mutation":
            view1 = graph.call_method("reshape", (x, -1))
            graph.call_function(operator.mul, (view1, 3.0))
            view2 = graph.call_method("permute", (x, (1, 0)))
            mut = graph.call_method("add_", (view2, 1.0))
        elif kind == "view_output":
            mut = graph.call_method("reshape", (x, -1))
        elif kind == "ancestor_mutation":
            sibling = graph.call_method("reshape", (x, -1))
            mut = graph.call_method("add_", (sibling, 1.0))
        elif kind == "ancestor_algebraic":
            sibling = graph.call_method("reshape", (x, -1))
            mut = graph.call_function(operator.add, (sibling, 1.0))
        else:
            raise ValueError(kind)
        out = graph.call_function(operator.mul, (node, 2.0))
        graph.output((out, mut))
        return node

    cases = [
        ("direct_mutation", True),
        ("view_mutation", True),
        ("two_view_mutation", True),
        ("select_mutation", True),
        ("split_getitem_mutation", True),
        ("view_observer", True),
        ("view_algebraic", False),
        ("view_chain_algebraic", False),
        ("opaque_slice_view", True),
        ("diamond_mutation", True),
        ("view_output", True),
        ("ancestor_mutation", True),
        ("ancestor_algebraic", False),
    ]
    for kind, expected in cases:
        clone = _build(kind, "clone")
        assert _is_load_bearing_clone(clone, {}) is expected, ("clone", kind)
        contiguous = _build(kind, "contiguous")
        assert _is_load_bearing_contiguous(contiguous, {}) is expected, (
            "contiguous",
            kind,
        )


def test_load_bearing_clone_gate_snapshot_edge_cases() -> None:
    """Boundary pins for the snapshot walk: a missing/non-node clone input
    carries no snapshot edge, and a malformed users-cycle among views
    terminates through the seen-set instead of looping."""
    graph = fx.Graph()
    x = graph.placeholder("x")
    empty = graph.call_method("clone", ())
    graph.output(empty)
    assert _is_load_bearing_clone(empty, {}) is True  # output consumer

    graph = fx.Graph()
    scalar = graph.call_method("clone", (1.0,))
    graph.output(graph.call_function(operator.mul, (scalar, 2.0)))
    assert _is_load_bearing_clone(scalar, {}) is False

    graph = fx.Graph()
    x = graph.placeholder("x")
    clone = graph.call_method("clone", (x,))
    view1 = graph.call_method("reshape", (x, -1))
    view2 = graph.call_method("reshape", (view1, -1))
    view2.users[view1] = 1  # malformed cycle: helper follows users only
    out = graph.call_function(operator.mul, (clone, 2.0))
    graph.output(out)
    assert _is_load_bearing_clone(clone, {}) is False


def test_load_bearing_materializer_gate_view_module_ancestor() -> None:
    """Round-1: a materializer over a view-module output (nn.Flatten) aliases
    the module's input storage, so a sibling-view mutation of that input
    taints it. A non-view terminal (nn.Linear) has fresh output storage, so
    the same sibling mutation does not taint a clone of its output."""

    def _build(kind: str, materializer: str):
        graph = fx.Graph()
        x = graph.placeholder("x")
        if kind == "flatten":
            src = graph.call_module("flat", (x,))
            modules = {"flat": nn.Flatten()}
        else:
            src = graph.call_module("lin", (x,))
            modules = {"lin": nn.Linear(2, 2)}
        sibling = graph.call_method("reshape", (x, -1))
        mut = graph.call_method("add_", (sibling, 1.0))
        node = graph.call_method(materializer, (src,))
        out = graph.call_function(operator.mul, (node, 2.0))
        graph.output((out, mut))
        return node, modules

    clone, modules = _build("flatten", "clone")
    assert _is_load_bearing_clone(clone, modules) is True
    contiguous, modules = _build("flatten", "contiguous")
    assert _is_load_bearing_contiguous(contiguous, modules) is True
    # Negative control: Linear output storage is fresh, so mutating ``x``
    # through a sibling view cannot alias (or have aliased) the clone copy.
    clone, modules = _build("linear", "clone")
    assert _is_load_bearing_clone(clone, modules) is False
    contiguous, modules = _build("linear", "contiguous")
    assert _is_load_bearing_contiguous(contiguous, modules) is False


class _ClonePermuteRoundtrip(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.permute(0, 2, 1).clone().permute(0, 2, 1) * 1.0


class _CloneContiguousView(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.relu().clone(memory_format=torch.contiguous_format).reshape(-1) * 1.0


class _CloneMatmul(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("w", torch.randn(8, 16))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.matmul(x.clone(), self.w) * 1.0


class _CloneOutput(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x * 2.0).clone()


class _CloneOpaque(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # topk is genuinely opaque to the e-graph (a bare sigmoid consumer
        # stopped being opaque when MKT-1350 lifted sigmoid, which
        # legitimately lets the clone fold).
        return torch.topk(x.permute(1, 0).clone(), k=1, dim=-1).values


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize(
    "module_type,sample_fn",
    [
        (_ClonePermuteRoundtrip, lambda: torch.randn(4, 3, 2).permute(2, 1, 0)),
        (_CloneContiguousView, lambda: torch.randn(3, 4).permute(1, 0)),
    ],
)
def test_clone_transparency_folds_and_preserves_values(
    monkeypatch: pytest.MonkeyPatch, engine, module_type, sample_fn
) -> None:
    """Clone between layout ops folds (non-contiguous inputs included)."""
    torch.manual_seed(1349)
    sample = sample_fn()
    assert not sample.is_contiguous()
    gm, events, reference, output = _run(monkeypatch, engine, module_type(), sample)
    assert events, engine
    assert "redundant_clone" in events[0].description, (engine, events[0].rule_name)
    assert torch.equal(output, reference), engine
    assert _clone_nodes(gm) == [], engine


@pytest.mark.parametrize("engine", ENGINES)
def test_clone_feeding_matmul_declines_transparency(
    monkeypatch: pytest.MonkeyPatch, engine
) -> None:
    """A clone directly feeding a contraction stays (load-bearing edge)."""
    torch.manual_seed(1350)
    gm = _aten_gm(
        lambda g, graph: (
            g.register_buffer("w", torch.randn(8, 16)),
            graph.output(
                graph.call_function(
                    operator.mul,
                    (
                        graph.call_function(
                            torch.ops.aten.matmul.default,
                            (
                                graph.call_function(
                                    torch.ops.aten.clone.default,
                                    (graph.placeholder("x"),),
                                    {"memory_format": torch.contiguous_format},
                                ),
                                graph.get_attr("w"),
                            ),
                        ),
                        1.0,
                    ),
                )
            ),
        )
    )
    sample = torch.randn(4, 8)
    events, reference, output = _run_gm(monkeypatch, engine, gm, sample)
    assert torch.equal(output, reference), engine
    assert len(_clone_nodes(gm)) == 1, engine
    assert all("redundant_clone" not in e.description for e in events), engine


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("module_type", [_CloneMatmul, _CloneOpaque, _CloneOutput])
def test_clone_declines_end_to_end(
    monkeypatch: pytest.MonkeyPatch, engine, module_type
) -> None:
    torch.manual_seed(1351)
    sample = torch.randn(4, 8)
    gm = fx.symbolic_trace(module_type().eval()) if module_type is not _CloneMatmul else fx.symbolic_trace(module_type().eval())
    with torch.no_grad():
        reference = gm(sample)
    monkeypatch.delenv("MARKAT_REQUIRE_RS", raising=False)
    monkeypatch.setenv("MARKAT_EGRAPH", engine)
    events = run_egraph_simplification(
        gm,
        config=AlgebraicConfig(enabled=True),
        hardware=HardwareProfile(),
        example_inputs=(sample,),
    )
    with torch.no_grad():
        output = gm(sample)
    assert torch.equal(output, reference), (engine, module_type)
    assert len(_clone_nodes(gm)) == 1, (engine, module_type)
    assert all("redundant_clone" not in e.description for e in events), engine


# ---------------------------------------------------------------------------
# MKT-1365: transitive snapshot guard. The clone below snapshots ``x``
# before a view of ``x`` mutates its storage; the folded clone consumer is
# anchored after the mutation in graph order, so folding reads post-mutation
# values. The contiguous fixture is the identical pattern (a non-contiguous
# input makes ``contiguous`` materialize the same snapshot copy).
# ---------------------------------------------------------------------------


class _CloneSnapshotMutation(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c = x.clone()
        v = x.reshape(-1)
        w = v.add_(1.0)
        return w.reshape(2, 2) + c * 1.0


class _CloneAncestorSnapshotMutation(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c = x.t().clone()
        v = x.reshape(-1)
        w = v.add_(1.0)
        return c * w.reshape(2, 2)


class _ContiguousSnapshotMutation(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c = x.contiguous()
        v = x.t()
        w = v.add_(1.0)
        return w.t() + c * 1.0


class _CloneFlattenSnapshotMutation(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.flat = nn.Flatten()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c = self.flat(x).clone()
        v = x.reshape(-1)
        w = v.add_(1.0)
        return w.reshape(2, 2) + c * 1.0


class _ContiguousFlattenSnapshotMutation(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.flat = nn.Flatten()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c = self.flat(x).contiguous()
        v = x.reshape(-1)
        w = v.add_(1.0)
        return w.reshape(2, 2) + c * 1.0


def _run_mutating_gm(monkeypatch: pytest.MonkeyPatch, engine: str, gm, sample):
    # The traced graph mutates its input through the view, so every
    # execution (reference, example inputs, post-pass output) runs on a
    # fresh copy of the same starting values.
    monkeypatch.delenv("MARKAT_REQUIRE_RS", raising=False)
    monkeypatch.setenv("MARKAT_EGRAPH", engine)
    with torch.no_grad():
        reference = gm(sample.clone())
    events = run_egraph_simplification(
        gm,
        config=AlgebraicConfig(enabled=True),
        hardware=HardwareProfile(),
        example_inputs=(sample.clone(),),
    )
    with torch.no_grad():
        output = gm(sample.clone())
    return events, reference, output


@pytest.mark.parametrize("engine", ENGINES)
def test_clone_snapshot_through_view_mutation_declines(
    monkeypatch: pytest.MonkeyPatch, engine
) -> None:
    gm = fx.symbolic_trace(_CloneSnapshotMutation().eval())
    sample = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    events, reference, output = _run_mutating_gm(monkeypatch, engine, gm, sample)
    assert torch.equal(output, reference), engine
    assert len(_clone_nodes(gm)) == 1, engine
    assert all("redundant_clone" not in e.description for e in events), engine


@pytest.mark.parametrize("engine", ENGINES)
def test_clone_snapshot_through_sibling_view_mutation_declines(
    monkeypatch: pytest.MonkeyPatch, engine
) -> None:
    gm = fx.symbolic_trace(_CloneAncestorSnapshotMutation().eval())
    sample = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    events, reference, output = _run_mutating_gm(monkeypatch, engine, gm, sample)
    assert torch.equal(output, reference), engine
    assert len(_clone_nodes(gm)) == 1, engine
    assert all("redundant_clone" not in e.description for e in events), engine


@pytest.mark.parametrize("engine", ENGINES)
def test_contiguous_snapshot_through_view_mutation_declines(
    monkeypatch: pytest.MonkeyPatch, engine
) -> None:
    gm = fx.symbolic_trace(_ContiguousSnapshotMutation().eval())
    sample = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]).t()
    assert not sample.is_contiguous()
    events, reference, output = _run_mutating_gm(monkeypatch, engine, gm, sample)
    assert torch.equal(output, reference), engine
    assert len(_contiguous_nodes(gm)) == 1, engine
    assert all("redundant_contiguous" not in e.description for e in events), engine


@pytest.mark.parametrize("engine", ENGINES)
def test_clone_flatten_snapshot_through_sibling_mutation_declines(
    monkeypatch: pytest.MonkeyPatch, engine
) -> None:
    gm = fx.symbolic_trace(_CloneFlattenSnapshotMutation().eval())
    sample = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    events, reference, output = _run_mutating_gm(monkeypatch, engine, gm, sample)
    assert torch.equal(output, reference), engine
    assert len(_clone_nodes(gm)) == 1, engine
    assert all("redundant_clone" not in e.description for e in events), engine


@pytest.mark.parametrize("engine", ENGINES)
def test_contiguous_flatten_snapshot_through_sibling_mutation_declines(
    monkeypatch: pytest.MonkeyPatch, engine
) -> None:
    gm = fx.symbolic_trace(_ContiguousFlattenSnapshotMutation().eval())
    sample = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    events, reference, output = _run_mutating_gm(monkeypatch, engine, gm, sample)
    assert torch.equal(output, reference), engine
    assert len(_contiguous_nodes(gm)) == 1, engine
    assert all("redundant_contiguous" not in e.description for e in events), engine


class _ExpandIdentityChain(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.permute(0, 2, 1).expand(2, 4, 3).reshape(2, 3, 4) * 1.0


class _ExpandBroadcast(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.unsqueeze(0).expand(3, 1, 8) * 2.0 * 1.0


class _ExpandBroadcastMatmul(nn.Module):
    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        w = y[0].expand(3, 4, 8)
        return torch.matmul(x, w) * 1.0


@pytest.mark.parametrize("engine", ENGINES)
def test_expand_identity_folds_layout_chain_exactly(
    monkeypatch: pytest.MonkeyPatch, engine
) -> None:
    torch.manual_seed(1352)
    sample = torch.randn(4, 3, 2).permute(2, 1, 0)  # non-contiguous (2,3,4)
    gm, events, reference, output = _run(
        monkeypatch, engine, _ExpandIdentityChain(), sample
    )
    assert events, engine
    assert "expand_identity" in events[0].description, (engine, events[0].rule_name)
    assert torch.equal(output, reference), engine
    assert _expand_nodes(gm) == [], engine
    assert not any(
        node.op == "call_method" and node.target == "permute"
        for node in gm.graph.nodes
    ), engine


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize(
    "module_type,sample",
    [
        (_ExpandBroadcast, torch.randn(1, 8)),
        (_ExpandBroadcastMatmul, (torch.randn(3, 2, 4), torch.randn(2, 4, 8))),
    ],
)
def test_expand_broadcast_keeps_node_and_exact_values(
    monkeypatch: pytest.MonkeyPatch, engine, module_type, sample
) -> None:
    torch.manual_seed(1353)
    samples = sample if isinstance(sample, tuple) else (sample,)
    gm, events, reference, output = _run(monkeypatch, engine, module_type(), *samples)
    assert events, engine
    assert torch.equal(output, reference), (engine, module_type)
    assert len(_expand_nodes(gm)) == 1, (engine, module_type)


@pytest.mark.parametrize("engine", ENGINES)
def test_clone_expand_unknown_shapes_do_not_raise(
    monkeypatch: pytest.MonkeyPatch, engine
) -> None:
    """``simplify()`` with no example inputs: clone/expand pricing uses the
    unknown-shape fallbacks without raising."""
    gm = fx.symbolic_trace(_ClonePermuteRoundtrip().eval())
    monkeypatch.delenv("MARKAT_REQUIRE_RS", raising=False)
    monkeypatch.setenv("MARKAT_EGRAPH", engine)
    events = run_egraph_simplification(
        gm,
        config=AlgebraicConfig(enabled=True),
        hardware=HardwareProfile(),
        example_inputs=None,
    )
    assert isinstance(events, list), engine


@pytest.mark.parametrize("engine", ENGINES)
def test_clone_expand_decomposed_census_transparent(
    monkeypatch: pytest.MonkeyPatch, engine
) -> None:
    """Census (MKT-1349): a decomposed 3-layer TransformerEncoder carries
    clone/expand nodes blocking layout chains. Post-canonicalize every
    remaining clone passes the gate and is not load-bearing (direct users
    are add/flatten), and every identity-shape expand folds; true-broadcast
    expands (one per layer) stay as expand e-nodes."""
    from markat.frontend.metadata import propagate_metadata
    from markat.ir import canonicalize_graph

    torch.manual_seed(0)
    layer = nn.TransformerEncoderLayer(
        d_model=32, nhead=4, dim_feedforward=64, batch_first=True
    )
    model = nn.TransformerEncoder(layer, num_layers=3).eval()
    sample = torch.randn(2, 4, 32)
    gm = torch.export.export(model, (sample,), strict=False).run_decompositions().module()
    propagate_metadata(gm, (sample,))
    canonicalize_graph(gm)
    propagate_metadata(gm, (sample,))
    modules = dict(gm.named_modules())
    clones = _clone_nodes(gm)
    expands = _expand_nodes(gm)
    assert clones and expands, engine
    assert all(_is_algebraic_node(n, modules) for n in clones), engine
    assert not any(_is_load_bearing_clone(n, modules) for n in clones), engine
    identity_expands = [
        n
        for n in expands
        if n.args
        and isinstance(n.args[0], fx.Node)
        and n.args[0].meta.get("markat_shape") == n.meta.get("markat_shape")
    ]
    assert identity_expands, engine
    events, reference, output = _run_gm(monkeypatch, engine, gm, sample)
    assert events, engine
    assert "redundant_clone" in events[0].description, engine
    assert "expand_identity" in events[0].description, engine
    _assert_matches(output, reference)
    assert len(output) == len(reference)
    assert _clone_nodes(gm) == [], engine
    # Identity expands fold by rule; the per-layer true-broadcast weight
    # expands are consumed by the post-splice Linear resynthesis (their
    # values are materialized into the rebuilt Linear weights), so no
    # expand spelling survives on this fixture.
    assert _expand_nodes(gm) == [], engine


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize(
    "module_type,sample,expect_contiguous_kwarg",
    [
        (_ClonePermuteRoundtrip, torch.randn(2, 3, 4), False),
        (_CloneContiguousView, torch.randn(3, 4), True),
    ],
)
def test_clone_emission_preserves_memory_format_when_rule_disabled(
    monkeypatch: pytest.MonkeyPatch, engine, module_type, sample, expect_contiguous_kwarg
) -> None:
    """With ``redundant_clone`` filtered out, extraction re-emits the clone
    e-node verbatim (kind 0 as plain ``torch.clone``, kind 1 with the
    contiguous ``memory_format``) and values stay exact."""
    import markat.egraph.pass_runner as pass_runner_module

    original = pass_runner_module.standard_rule_names

    def _without_redundant_clone():
        return [name for name in original() if name != "redundant_clone"]

    monkeypatch.setattr(
        pass_runner_module, "standard_rule_names", _without_redundant_clone
    )
    gm, events, reference, output = _run(monkeypatch, engine, module_type(), sample)
    assert events, engine
    assert torch.equal(output, reference), engine
    clones = _clone_nodes(gm)
    assert len(clones) == 1, engine
    if expect_contiguous_kwarg:
        assert clones[0].kwargs.get("memory_format") is torch.contiguous_format, engine
    else:
        assert clones[0].kwargs == {}, engine


def test_expand_identity_rule_guards() -> None:
    """Identity fold fires only for concrete equal shapes (MKT-1349).

    Saturate-by-name form of the deleted ``_apply_expand_identity`` /
    ``_resolved_expand_shape`` probes; the same cases run as scenarios in
    ``test_egraph_rs_equivalence`` (``clone_expand_transparency``).
    """
    eg = _engine("rust")
    x = _leaf(eg, "x", (2, 3, 4))
    identity = eg.add(
        ENode("expand", (x,), ((2, 3, 4),)),
        ClassMeta(shape=(2, 3, 4), dtype=torch.float32),
    )
    assert eg.saturate(["expand_identity"], max_iterations=3) == ["expand_identity"]
    assert eg.find(identity) == eg.find(x)
    eg.add(
        ENode("expand", (x,), ((5, 2, 3, 4),)),
        ClassMeta(shape=(5, 2, 3, 4), dtype=torch.float32),
    )
    assert eg.saturate(["expand_identity"], max_iterations=3) == []
    # Malformed attrs (no sizes tuple) decline instead of folding.
    eg.add(
        ENode("expand", (x,)),
        ClassMeta(shape=(2, 3, 4), dtype=torch.float32),
    )
    assert eg.saturate(["expand_identity"], max_iterations=3) == []
    # Symbolic input shapes are not representable: decline.
    symbolic = _leaf(eg, "s", ("B", 3, 4))
    eg.add(
        ENode("expand", (symbolic,), (("B", 3, 4),)),
        ClassMeta(shape=("B", 3, 4), dtype=torch.float32),
    )
    assert eg.saturate(["expand_identity"], max_iterations=3) == []


def test_expand_enode_cost_prices_broadcast_output() -> None:
    """Expand prices as a view on its broadcast output extent (MKT-1349)."""
    eg = _engine("rust")
    x = _leaf(eg, "x", (1, 8))
    expanded = eg.add(
        ENode("expand", (x,), ((3, 1, 8),)),
        ClassMeta(shape=(3, 1, 8), dtype=torch.float32),
    )
    bare = eg.add(
        ENode("expand", (x,), ()),
        ClassMeta(shape=(1, 8), dtype=torch.float32),
    )
    minus_one = eg.add(
        ENode("expand", (x,), ((-1, 8),)),
        ClassMeta(shape=(1, 8), dtype=torch.float32),
    )
    cost = _make_enode_cost_fn(RooflineCostModel(HardwareProfile()))
    expanded_node = next(iter(eg.classes[expanded].nodes))
    bare_node = next(iter(eg.classes[bare].nodes))
    minus_node = next(iter(eg.classes[minus_one].nodes))
    # 24 output elements at the 15% view rate, plus tiebreak.
    assert cost(expanded_node, eg) == 24 * 4 * 0.15 * 1e-9 + 1e-5
    assert cost(expanded_node, eg) == cost(expanded_node, eg)
    assert cost(bare_node, eg) == 8 * 4 * 0.15 * 1e-9 + 1e-5
    assert cost(minus_node, eg) == 8 * 4 * 0.15 * 1e-9 + 1e-5


def test_expand_metadata_propagates_broadcast_shape() -> None:
    """Symbolic/no-example metadata stamps the broadcast shape (MKT-1349)."""
    from markat.frontend.metadata import propagate_metadata

    class _ExpandMeta(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x.expand(-1, 8).expand(3, 2, 8)

    gm = fx.symbolic_trace(_ExpandMeta().eval())
    propagate_metadata(gm, (torch.randn(2, 8),))
    expands = _expand_nodes(gm)
    assert [n.meta.get("markat_shape") for n in expands] == [(2, 8), (3, 2, 8)]


# ---------------------------------------------------------------------------
# MKT-1353: aten.select.int axis-dropping slice e-node
# ---------------------------------------------------------------------------


def _select_nodes(gm: fx.GraphModule) -> list[fx.Node]:
    return [
        node
        for node in gm.graph.nodes
        if (node.op == "call_method" and node.target == "select")
        or (
            node.op == "call_function"
            and node.target in (torch.select, torch.ops.aten.select.int)
        )
    ]


def _contiguous_nodes(gm: fx.GraphModule) -> list[fx.Node]:
    return [
        node
        for node in gm.graph.nodes
        if (node.op == "call_method" and node.target == "contiguous")
        or (
            node.op == "call_function"
            and node.target is torch.ops.aten.contiguous.default
        )
    ]


def test_select_spellings_resolve_and_pass_the_gate() -> None:
    graph = fx.Graph()
    x = graph.placeholder("x")
    idx = graph.placeholder("idx")
    accepted = [
        graph.call_function(torch.ops.aten.select.int, (x, 0, 1)),
        graph.call_function(torch.ops.aten.select.int, (x, -1, -1)),
        graph.call_function(torch.select, (x, 0, 1)),
        graph.call_method("select", (x, 0, 1)),
    ]
    for node in accepted:
        descriptor = lookup_op(node)
        assert descriptor is not None, (node.op, node.target)
        assert descriptor.name == "select", (node.op, node.target)
        assert descriptor.liftable is True, (node.op, node.target)
        assert _is_algebraic_node(node, {}) is True, (node.args, node.kwargs)
        assert _select_dim_index(node) is not None, (node.args, node.kwargs)
    declined = [
        graph.call_function(torch.ops.aten.select.int, (x, 0)),
        graph.call_function(torch.ops.aten.select.int, (x, 0, 1, 2)),
        graph.call_function(torch.ops.aten.select.int, (x, 0.0, 1)),
        graph.call_function(torch.ops.aten.select.int, (x, 0, 1.5)),
        graph.call_function(torch.ops.aten.select.int, (x, True, 1)),
        graph.call_function(torch.ops.aten.select.int, (x, 0, False)),
        graph.call_function(torch.ops.aten.select.int, (x, idx, 1)),
        graph.call_function(torch.ops.aten.select.int, (x, 0, idx)),
        graph.create_node(
            "call_function", torch.ops.aten.select.int, (x, 0, 1), {"dim": 0}
        ),
        graph.call_function(torch.select, (x, 0, 1), {"bogus": 1}),
    ]
    for node in declined:
        assert _is_algebraic_node(node, {}) is False, (node.args, node.kwargs)
        assert _select_dim_index(node) is None, (node.args, node.kwargs)


def test_select_normalized_dims_resolve_negative_spellings() -> None:
    assert _normalize_select_dim_index((2, 4, 3), 0, 1) == (0, 1)
    assert _normalize_select_dim_index((2, 4, 3), -1, -1) == (2, 2)
    assert _normalize_select_dim_index((2, 4, 3), -3, 0) == (0, 0)
    assert _normalize_select_dim_index((4,), 0, 3) == (0, 3)


@pytest.mark.parametrize(
    "shape,dim,index",
    [
        (None, 0, 0),
        ((), 0, 0),
        (("B", 4), 0, 0),
        ((2, "S"), 1, 0),
        ((2, True), 0, 0),
        ((2, 4), 2, 0),
        ((2, 4), -3, 0),
        ((2, 4), 0, 2),
        ((2, 4), 0, -3),
        ((2, 4), 1, 4),
        ((0, 4), 0, 0),
        ((2, 4), True, 0),
        ((2, 4), 0, False),
        ((2, 4), 0.0, 0),
        ((2, 4), 0, 1.0),
    ],
)
def test_select_normalized_dims_reject_out_of_range_and_non_concrete(
    shape, dim, index
) -> None:
    assert _normalize_select_dim_index(shape, dim, index) is None


class _SelectTorchNegative(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.select(x.permute(0, 2, 1), 1, -1) * 1.0


class _SelectMethod(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.select(-1, 0) * 1.0


class _SelectContiguousChain(nn.Module):
    """select -> transpose -> matmul over a contiguous() input edge.

    Before MKT-1353 the select was an opaque leaf, so the contiguous call
    feeding it was load-bearing and could never fold: the permute below the
    select and the transpose/matmul above it lived in disjoint islands.
    """

    def forward(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        y = x.permute(0, 2, 1).contiguous()
        z = torch.select(y, 1, -1)
        return torch.matmul(z.transpose(0, 1), w) * 1.0


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize(
    "module_type,sample",
    [
        (_SelectTorchNegative, torch.randn(2, 3, 4)),
        (_SelectMethod, torch.randn(2, 3, 4)),
    ],
)
def test_select_spellings_end_to_end_and_normalized_emission(
    monkeypatch: pytest.MonkeyPatch, engine, module_type, sample
) -> None:
    torch.manual_seed(1353)
    gm, events, reference, output = _run(monkeypatch, engine, module_type(), sample)
    assert events, engine
    assert torch.equal(output, reference), engine
    selects = _select_nodes(gm)
    assert len(selects) == 1, engine
    # Canonical emission: the functional torch.select spelling with the
    # normalized (non-negative) dim/index (slice precedent: absolute attrs).
    assert selects[0].op == "call_function", engine
    assert selects[0].target is torch.select, engine
    if module_type is _SelectTorchNegative:
        assert selects[0].args[1:] == (1, 3), engine
    else:
        assert selects[0].args[1:] == (2, 0), engine


@pytest.mark.parametrize("engine", ENGINES)
def test_select_unblocks_contiguous_layout_chain(
    monkeypatch: pytest.MonkeyPatch, engine
) -> None:
    """Composition win: redundant_contiguous fires through the lifted select."""
    torch.manual_seed(1354)
    sample = (torch.randn(2, 3, 4), torch.randn(2, 5))
    gm, events, reference, output = _run(
        monkeypatch, engine, _SelectContiguousChain(), *sample
    )
    assert events, engine
    assert "redundant_contiguous" in events[0].description, (engine, events)
    assert torch.equal(output, reference), engine
    assert _contiguous_nodes(gm) == [], engine
    selects = _select_nodes(gm)
    assert len(selects) == 1 and selects[0].target is torch.select, engine
    assert selects[0].args[1:] == (1, 3), engine


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize(
    "dim,index",
    [(0, 7), (5, 0), (-3, 0), (0, -3)],
)
def test_select_out_of_range_declines_and_spelling_survives(
    monkeypatch: pytest.MonkeyPatch, engine, dim, index
) -> None:
    """Out-of-range dim/index: the lowering declines, the ATen node stays."""
    monkeypatch.delenv("MARKAT_REQUIRE_RS", raising=False)
    monkeypatch.setenv("MARKAT_EGRAPH", engine)

    def build(gm: fx.GraphModule, graph: fx.Graph) -> None:
        x = graph.placeholder("x")
        selected = graph.call_function(
            torch.ops.aten.select.int, (x, dim, index)
        )
        graph.output(
            graph.call_function(operator.mul, (selected, 1.0))
        )

    gm = _aten_gm(build)
    events = run_egraph_simplification(
        gm,
        config=AlgebraicConfig(enabled=True),
        hardware=HardwareProfile(),
        example_inputs=(torch.randn(2, 4),),
    )
    assert isinstance(events, list), engine
    selects = _select_nodes(gm)
    assert len(selects) == 1, engine
    assert selects[0].target is torch.ops.aten.select.int, engine
    assert selects[0].args[1:] == (dim, index), engine


@pytest.mark.parametrize("engine", ENGINES)
def test_select_unknown_shapes_do_not_raise(
    monkeypatch: pytest.MonkeyPatch, engine
) -> None:
    """No example inputs: the concrete-shape gate declines the lift."""
    monkeypatch.delenv("MARKAT_REQUIRE_RS", raising=False)
    monkeypatch.setenv("MARKAT_EGRAPH", engine)
    gm = fx.symbolic_trace(_SelectContiguousChain().eval())
    events = run_egraph_simplification(
        gm,
        config=AlgebraicConfig(enabled=True),
        hardware=HardwareProfile(),
        example_inputs=None,
    )
    assert isinstance(events, list), engine


def test_select_enode_cost_prices_dropped_axis_output() -> None:
    """Select prices as a view on its dropped-axis output extent (MKT-1353)."""
    eg = _engine("rust")
    x = _leaf(eg, "x", (2, 4, 3))
    selected = eg.add(
        ENode("select", (x,), (1, 3)),
        ClassMeta(shape=(2, 3), dtype=torch.float32),
    )
    malformed = eg.add(
        ENode("select", (x,), (9, 0)),
        ClassMeta(shape=(2, 3), dtype=torch.float32),
    )
    cost = _make_enode_cost_fn(RooflineCostModel(HardwareProfile()))
    selected_node = next(iter(eg.classes[selected].nodes))
    malformed_node = next(iter(eg.classes[malformed].nodes))
    # 6 output elements at the 15% view rate, plus tiebreak.
    assert cost(selected_node, eg) == 6 * 4 * 0.15 * 1e-9 + 1e-5
    assert cost(selected_node, eg) == cost(selected_node, eg)
    # A malformed axis falls back to the input extent rather than raising.
    assert cost(malformed_node, eg) == 24 * 4 * 0.15 * 1e-9 + 1e-5


def test_select_metadata_stamps_dropped_axis() -> None:
    """``select`` metadata is the input shape minus the selected dim."""
    from markat.frontend.metadata import propagate_metadata

    class _SelectMeta(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.select(x, 0, 1).select(-1, 2)

    gm = fx.symbolic_trace(_SelectMeta().eval())
    propagate_metadata(gm, (torch.randn(2, 4, 3),))
    selects = _select_nodes(gm)
    assert [n.meta.get("markat_shape") for n in selects] == [(4, 3), (4,)]

    def build(gm: fx.GraphModule, graph: fx.Graph) -> None:
        x = graph.placeholder("x")
        graph.output(
            graph.call_function(torch.ops.aten.select.int, (x, -2, 0))
        )

    aten_gm = _aten_gm(build)
    propagate_metadata(aten_gm, (torch.randn(2, 4, 3),))
    assert _select_nodes(aten_gm)[0].meta.get("markat_shape") == (2, 3)


@pytest.mark.parametrize("engine", ENGINES)
def test_select_decomposed_census_lifts_and_unblocks_contiguous(
    monkeypatch: pytest.MonkeyPatch, engine
) -> None:
    """Census (MKT-1353): the decomposed 3-layer TransformerEncoder carries
    9 aten.select.int nodes (dim 0, indices 0/1/2 per layer), each fed by a
    contiguous() whose only consumer is the select. Before the lift that
    contiguous was load-bearing (opaque consumer), blocking the layout
    chain; now every select passes the gate and the contiguous folds."""
    from markat.frontend.metadata import propagate_metadata
    from markat.ir import canonicalize_graph

    torch.manual_seed(0)
    layer = nn.TransformerEncoderLayer(
        d_model=32, nhead=4, dim_feedforward=64, batch_first=True
    )
    model = nn.TransformerEncoder(layer, num_layers=3).eval()
    sample = torch.randn(2, 4, 32)
    gm = torch.export.export(model, (sample,), strict=False).run_decompositions().module()
    propagate_metadata(gm, (sample,))
    canonicalize_graph(gm)
    propagate_metadata(gm, (sample,))
    modules = dict(gm.named_modules())
    selects = _select_nodes(gm)
    assert len(selects) == 9, engine
    assert {(n.args[1], n.args[2]) for n in selects} == {(0, 0), (0, 1), (0, 2)}
    assert all(_is_algebraic_node(n, modules) for n in selects), engine
    select_inputs = {n.args[0] for n in selects}
    assert select_inputs <= set(_contiguous_nodes(gm)), engine
    assert not any(
        _is_load_bearing_contiguous(n, modules)
        for n in _contiguous_nodes(gm)
        if n in select_inputs
    ), engine
    events, reference, output = _run_gm(monkeypatch, engine, gm, sample)
    assert events, engine
    assert "redundant_contiguous" in events[0].description, (engine, events)
    _assert_matches(output, reference)
    assert len(output) == len(reference)
    post_selects = _select_nodes(gm)
    assert len(post_selects) == 9, engine
    assert all(
        n.args[1] == 0 and n.args[2] in (0, 1, 2) for n in post_selects
    ), engine
