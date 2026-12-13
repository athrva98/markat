"""MKT-1386 spike tests: declarative DSL, dual codegen, and drift parity.

The generated Python rules must behave bit-identically to the hand-written
rules on well-formed graphs (exact e-graph state after saturation), must
decline malformed-attribute nodes that make the hand-written Python
reference raise (the documented divergence in
``crates/markat-egraph/src/lib.rs``, unified here and in the generated
Rust twin), and the generator must be idempotent and drift-free.
"""

from __future__ import annotations

import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from markat.egraph.core import ClassMeta, EGraph, ENode, PatOp, PatVar
from markat.egraph.generated_rules import (
    GENERATED_RULE_NAMES,
    apply_permute_composition,
    apply_reshape_collapse,
    apply_transpose_involution,
    apply_transpose_matmul_duality,
    build_generated_rules,
)
from markat.egraph.rules import build_standard_rules
from markat.egraph.theory_dsl import (
    SPIKE_SPECS,
    AttrSpec,
    AttrValueSpec,
    ConstructStep,
    GuardSpec,
    MetaSpec,
    PatternSpec,
    RuleSpec,
    RuleSpecError,
    RhsSpec,
    SoundnessTier,
    V,
    O,
    pattern_of,
    validate_spec,
    validate_theory,
)

ROOT = Path(__file__).resolve().parents[1]
GENERATED = {rule.name: rule for rule in build_generated_rules()}
HANDWRITTEN = {rule.name: rule for rule in build_standard_rules()}

Builder = object  # callable[[EGraph], None]


def _leaf(eg: EGraph, name: str, shape: object, dtype: object = torch.float32) -> int:
    return eg.add(
        ENode("leaf", (), (name,)), ClassMeta(shape=shape, dtype=dtype)  # type: ignore[arg-type]
    )


def _typed_leaf(
    eg: EGraph,
    name: str,
    shape: object,
    dtype: object,
    scalar_val: float | None = None,
    const: bool = False,
) -> int:
    return eg.add(
        ENode("leaf", (), (name,)),
        ClassMeta(shape=shape, dtype=dtype, is_const=const, scalar_val=scalar_val),  # type: ignore[arg-type]
    )


def _scalar(eg: EGraph, value: float) -> int:
    return eg.add(
        ENode("scalar", (), (value,)),
        ClassMeta(shape=(), dtype=torch.float32, is_const=True, scalar_val=value),
    )


def _meta_signature(meta: ClassMeta) -> tuple[object, ...]:
    return (
        None if meta.shape is None else tuple(repr(dim) for dim in meta.shape),
        None if meta.dtype is None else str(meta.dtype),
        bool(meta.is_const),
        repr(meta.scalar_val),
        repr(meta.const_bounds),
    )


def _exact_state(eg: EGraph) -> tuple[object, ...]:
    roots = sorted(cid for cid in eg.classes if eg.find(cid) == cid)
    return tuple(
        (
            cid,
            _meta_signature(eg.classes[cid].meta),
            tuple(
                (node.op, repr(node.attrs), tuple(eg.find(arg) for arg in node.args))
                for node in eg.classes[cid].nodes
            ),
        )
        for cid in roots
    )


def _assert_matches_handwritten(builder: Builder, rule_names: list[str]) -> None:
    py_eg = EGraph()
    builder(py_eg)  # type: ignore[operator]
    py_triggered = py_eg.saturate([HANDWRITTEN[name] for name in rule_names], max_iterations=3)

    gen_eg = EGraph()
    builder(gen_eg)  # type: ignore[operator]
    gen_triggered = gen_eg.saturate([GENERATED[name] for name in rule_names], max_iterations=3)

    assert gen_triggered == py_triggered, rule_names
    assert _exact_state(gen_eg) == _exact_state(py_eg), rule_names


# -- Equivalence scenarios (well-formed graphs) --------------------------------


def _identities_positive(eg: EGraph) -> None:
    x = _leaf(eg, "x", (4, 8))
    neg_zero = _typed_leaf(eg, "neg_zero", (), torch.float32, scalar_val=-0.0, const=True)
    pos_zero = _scalar(eg, 0.0)
    one = _scalar(eg, 1.0)
    inner_neg = eg.add(ENode("neg", (x,)), ClassMeta(shape=(4, 8), dtype=torch.float32))
    eg.add(ENode("neg", (inner_neg,)), ClassMeta(shape=(4, 8), dtype=torch.float32))
    eg.add(ENode("contiguous", (x,)), ClassMeta(shape=(4, 8), dtype=torch.float32))
    eg.add(ENode("add", (x, neg_zero)), ClassMeta(shape=(4, 8), dtype=torch.float32))
    eg.add(ENode("add", (neg_zero, x)), ClassMeta(shape=(4, 8), dtype=torch.float32))
    eg.add(ENode("sub", (x, pos_zero)), ClassMeta(shape=(4, 8), dtype=torch.float32))
    eg.add(ENode("mul", (x, one)), ClassMeta(shape=(4, 8), dtype=torch.float32))
    eg.add(ENode("mul", (one, x)), ClassMeta(shape=(4, 8), dtype=torch.float32))
    eg.add(ENode("div", (x, one)), ClassMeta(shape=(4, 8), dtype=torch.float32))


def test_generated_identities_positive() -> None:
    _assert_matches_handwritten(
        _identities_positive,
        [
            "double_neg",
            "redundant_contiguous",
            "add_zero_right",
            "add_zero_left",
            "sub_zero",
            "mul_one_right",
            "mul_one_left",
            "div_one",
        ],
    )


def _identities_refuse_wrong_scalar(eg: EGraph) -> None:
    x = _leaf(eg, "x", (4, 8))
    pos_zero = _scalar(eg, 0.0)
    neg_zero = _typed_leaf(eg, "neg_zero", (), torch.float32, scalar_val=-0.0, const=True)
    two = _scalar(eg, 2.0)
    plain = _leaf(eg, "plain", ())
    eg.add(ENode("add", (x, pos_zero)), ClassMeta(shape=(4, 8), dtype=torch.float32))
    eg.add(ENode("add", (x, two)), ClassMeta(shape=(4, 8), dtype=torch.float32))
    eg.add(ENode("add", (x, plain)), ClassMeta(shape=(4, 8), dtype=torch.float32))
    eg.add(ENode("sub", (x, neg_zero)), ClassMeta(shape=(4, 8), dtype=torch.float32))
    eg.add(ENode("mul", (x, two)), ClassMeta(shape=(4, 8), dtype=torch.float32))
    eg.add(ENode("mul", (x, plain)), ClassMeta(shape=(4, 8), dtype=torch.float32))
    eg.add(ENode("div", (x, two)), ClassMeta(shape=(4, 8), dtype=torch.float32))


def test_generated_identities_refuse_wrong_scalar() -> None:
    _assert_matches_handwritten(
        _identities_refuse_wrong_scalar,
        ["add_zero_right", "sub_zero", "mul_one_right", "div_one"],
    )


def _identities_refuse_dtype_promotion(eg: EGraph) -> None:
    x = _typed_leaf(eg, "x", (4, 8), torch.int32)
    neg_zero = _typed_leaf(eg, "neg_zero", (), torch.float32, scalar_val=-0.0, const=True)
    pos_zero = _typed_leaf(eg, "pos_zero", (), torch.float32, scalar_val=0.0, const=True)
    one = _typed_leaf(eg, "one", (), torch.float32, scalar_val=1.0, const=True)
    eg.add(ENode("add", (x, neg_zero)), ClassMeta(shape=(4, 8), dtype=torch.float32))
    eg.add(ENode("add", (neg_zero, x)), ClassMeta(shape=(4, 8), dtype=torch.float32))
    eg.add(ENode("sub", (x, pos_zero)), ClassMeta(shape=(4, 8), dtype=torch.float32))
    eg.add(ENode("mul", (x, one)), ClassMeta(shape=(4, 8), dtype=torch.float32))
    eg.add(ENode("mul", (one, x)), ClassMeta(shape=(4, 8), dtype=torch.float32))
    eg.add(ENode("div", (x, one)), ClassMeta(shape=(4, 8), dtype=torch.float32))


def test_generated_identities_refuse_dtype_promotion() -> None:
    _assert_matches_handwritten(
        _identities_refuse_dtype_promotion,
        [
            "add_zero_right",
            "add_zero_left",
            "sub_zero",
            "mul_one_right",
            "mul_one_left",
            "div_one",
        ],
    )


def _identities_refuse_unknown_and_complex(eg: EGraph) -> None:
    neg_zero = _typed_leaf(eg, "neg_zero", (), torch.float32, scalar_val=-0.0, const=True)
    x_empty = _typed_leaf(eg, "x_empty", (4, 8), "")
    eg.add(ENode("add", (x_empty, neg_zero)), ClassMeta(shape=(4, 8), dtype=""))
    x_none = _typed_leaf(eg, "x_none", (4, 8), None)
    eg.add(ENode("add", (x_none, neg_zero)), ClassMeta(shape=(4, 8), dtype=None))
    x_cplx = _typed_leaf(eg, "x_cplx", (4, 8), torch.complex64)
    eg.add(ENode("add", (x_cplx, neg_zero)), ClassMeta(shape=(4, 8), dtype=torch.complex64))
    eg.add(ENode("add", (neg_zero, x_cplx)), ClassMeta(shape=(4, 8), dtype=torch.complex64))
    pos_zero = _typed_leaf(eg, "pos_zero", (), torch.float32, scalar_val=0.0, const=True)
    eg.add(ENode("sub", (x_cplx, pos_zero)), ClassMeta(shape=(4, 8), dtype=torch.complex64))
    one = _typed_leaf(eg, "one", (), torch.float32, scalar_val=1.0, const=True)
    eg.add(ENode("mul", (x_cplx, one)), ClassMeta(shape=(4, 8), dtype=torch.complex64))
    eg.add(ENode("mul", (one, x_cplx)), ClassMeta(shape=(4, 8), dtype=torch.complex64))
    eg.add(ENode("div", (x_cplx, one)), ClassMeta(shape=(4, 8), dtype=torch.complex64))


def test_generated_identities_refuse_unknown_and_complex() -> None:
    _assert_matches_handwritten(
        _identities_refuse_unknown_and_complex,
        [
            "add_zero_right",
            "add_zero_left",
            "sub_zero",
            "mul_one_right",
            "mul_one_left",
            "div_one",
        ],
    )


def _sub_self_scenarios(eg: EGraph) -> None:
    xf = _typed_leaf(eg, "xf", (), torch.float32, scalar_val=2.0)
    eg.add(ENode("sub", (xf, xf)), ClassMeta(shape=(), dtype=torch.float32))
    xi = _typed_leaf(eg, "xi", (), torch.int32, scalar_val=2.0)
    eg.add(ENode("sub", (xi, xi)), ClassMeta(shape=(), dtype=torch.int32))
    xn = _typed_leaf(eg, "xn", (), "", scalar_val=2.0)
    eg.add(ENode("sub", (xn, xn)), ClassMeta(shape=(), dtype=""))
    xw = _leaf(eg, "xw", (4, 8))
    eg.add(ENode("sub", (xw, xw)), ClassMeta(shape=(4, 8), dtype=torch.float32))


def test_generated_sub_self() -> None:
    _assert_matches_handwritten(_sub_self_scenarios, ["sub_self"])


def _reshape_identity_scenarios(eg: EGraph) -> None:
    y = _leaf(eg, "y", (4, 8))
    eg.add(ENode("reshape", (y,), ((4, 8),)), ClassMeta(shape=(4, 8), dtype=torch.float32))
    eg.add(ENode("reshape", (y,), ((32,),)), ClassMeta(shape=(32,), dtype=torch.float32))
    s = _leaf(eg, "s", ("n", 8))
    eg.add(ENode("reshape", (s,), ((4, 8),)), ClassMeta(shape=("n", 8), dtype=torch.float32))
    u = _leaf(eg, "u", None)
    eg.add(ENode("reshape", (u,), ((4, 8),)), ClassMeta(shape=None, dtype=torch.float32))


def test_generated_reshape_identity() -> None:
    _assert_matches_handwritten(_reshape_identity_scenarios, ["reshape_identity"])


def _transpose_involution_scenarios(eg: EGraph) -> None:
    for dims in ((1, 2), (-1, -2)):
        x = _leaf(eg, f"x{dims[0]}", (2, 3, 4))
        inner = eg.add(
            ENode("transpose", (x,), dims), ClassMeta(shape=(2, 4, 3), dtype=torch.float32)
        )
        eg.add(
            ENode("transpose", (inner,), dims),
            ClassMeta(shape=(2, 3, 4), dtype=torch.float32),
        )
    x_bad = _leaf(eg, "xbad", (2, 3, 4))
    inner_bad = eg.add(
        ENode("transpose", (x_bad,), (0, 1)), ClassMeta(shape=(3, 2, 4), dtype=torch.float32)
    )
    eg.add(
        ENode("transpose", (inner_bad,), (0, 2)),
        ClassMeta(shape=(4, 2, 3), dtype=torch.float32),
    )
    x_none = _leaf(eg, "xnone", None)
    inner_none = eg.add(
        ENode("transpose", (x_none,), (0, 1)), ClassMeta(shape=None, dtype=torch.float32)
    )
    eg.add(
        ENode("transpose", (inner_none,), (1, 0)),
        ClassMeta(shape=None, dtype=torch.float32),
    )


def test_generated_transpose_involution() -> None:
    _assert_matches_handwritten(_transpose_involution_scenarios, ["transpose_involution"])


def _permute_scenarios(eg: EGraph) -> None:
    x = _leaf(eg, "x", (2, 3, 4))
    inner = eg.add(
        ENode("permute", (x,), ((1, 0, 2),)), ClassMeta(shape=(3, 2, 4), dtype=torch.float32)
    )
    eg.add(
        ENode("permute", (inner,), ((1, 2, 0),)), ClassMeta(shape=(2, 4, 3), dtype=torch.float32)
    )
    y = _leaf(eg, "y", (2, 3, 4))
    i1 = eg.add(
        ENode("permute", (y,), ((1, 0, 2),)), ClassMeta(shape=(3, 2, 4), dtype=torch.float32)
    )
    eg.add(
        ENode("permute", (i1,), ((1, 0, 2),)), ClassMeta(shape=(2, 3, 4), dtype=torch.float32)
    )
    z = _leaf(eg, "z", (2, 3, 4))
    i2 = eg.add(
        ENode("permute", (z,), ((1, 0),)), ClassMeta(shape=(3, 2, 4), dtype=torch.float32)
    )
    eg.add(
        ENode("permute", (i2,), ((2, 1, 0),)), ClassMeta(shape=(4, 2, 3), dtype=torch.float32)
    )


def test_generated_permute_composition() -> None:
    _assert_matches_handwritten(_permute_scenarios, ["permute_composition"])


def _reshape_collapse_scenarios(eg: EGraph) -> None:
    x = _leaf(eg, "x", (4, 8))
    inner = eg.add(ENode("reshape", (x,), ((2, 16),)), ClassMeta(shape=(2, 16)))
    eg.add(ENode("reshape", (inner,), ((32,),)), ClassMeta(shape=(32,)))
    y = _leaf(eg, "y", (4, 8))
    r1 = eg.add(ENode("reshape", (y,), ((2, 16),)), ClassMeta(shape=(2, 16)))
    eg.add(ENode("reshape", (r1,), ((4, 8),)), ClassMeta(shape=(4, 8)))
    z = _leaf(eg, "z", None)
    rz = eg.add(ENode("reshape", (z,), ((2, 16),)), ClassMeta(shape=(2, 16)))
    eg.add(ENode("reshape", (rz,), ((4, 8),)), ClassMeta(shape=(4, 8)))


def test_generated_reshape_collapse() -> None:
    _assert_matches_handwritten(_reshape_collapse_scenarios, ["reshape_collapse"])


def _transpose_duality_scenarios(eg: EGraph) -> None:
    x = _leaf(eg, "x", (4, 8))
    y = _leaf(eg, "y", (8, 16))
    mm = eg.add(ENode("matmul", (x, y)), ClassMeta(shape=(4, 16), dtype=torch.float32))
    eg.add(ENode("transpose", (mm,), (0, 1)), ClassMeta(shape=(16, 4), dtype=torch.float32))
    x2 = _leaf(eg, "x2", (4, 8))
    y2 = _leaf(eg, "y2", (2, 8, 16))
    mm2 = eg.add(ENode("matmul", (x2, y2)), ClassMeta(shape=(4, 16), dtype=torch.float32))
    eg.add(ENode("transpose", (mm2,), (0, 1)), ClassMeta(shape=(16, 4), dtype=torch.float32))
    x3 = _leaf(eg, "x3", (2, 4, 8))
    y3 = _leaf(eg, "y3", (8, 16))
    mm3 = eg.add(ENode("matmul", (x3, y3)), ClassMeta(shape=(2, 4, 16), dtype=torch.float32))
    eg.add(ENode("transpose", (mm3,), (0, 1)), ClassMeta(shape=(16, 2, 4), dtype=torch.float32))
    x4 = _leaf(eg, "x4", (4, 8))
    y4 = _leaf(eg, "y4", (8, 16))
    mm4 = eg.add(ENode("matmul", (x4, y4)), ClassMeta(shape=(4, 16), dtype=torch.float32))
    eg.add(ENode("transpose", (mm4,), (0, 2)), ClassMeta(shape=(16, 4), dtype=torch.float32))


def test_generated_transpose_matmul_duality() -> None:
    _assert_matches_handwritten(
        _transpose_duality_scenarios, ["transpose_matmul_duality"]
    )


def _branch_merge_scenarios(eg: EGraph) -> None:
    x = _leaf(eg, "x", (4, 8))
    a = _leaf(eg, "a", (8, 16), dtype=torch.float32)
    b = _leaf(eg, "b", (8, 16), dtype=torch.float32)
    left = eg.add(ENode("matmul", (x, a)), ClassMeta(shape=(4, 16), dtype=torch.float32))
    right = eg.add(ENode("matmul", (x, b)), ClassMeta(shape=(4, 16), dtype=torch.float32))
    eg.add(ENode("add", (left, right)), ClassMeta(shape=(4, 16), dtype=torch.float32))
    c = _leaf(eg, "c", (8, 32))
    left2 = eg.add(ENode("matmul", (x, a)), ClassMeta(shape=(4, 16), dtype=torch.float32))
    right2 = eg.add(ENode("matmul", (x, c)), ClassMeta(shape=(4, 32), dtype=torch.float32))
    eg.add(ENode("add", (left2, right2)), ClassMeta(shape=(4, 32), dtype=torch.float32))
    d = _leaf(eg, "d", (2, 8, 16))
    e = _leaf(eg, "e", (2, 8, 16))
    left3 = eg.add(ENode("matmul", (x, d)), ClassMeta(shape=(4, 16), dtype=torch.float32))
    right3 = eg.add(ENode("matmul", (x, e)), ClassMeta(shape=(4, 16), dtype=torch.float32))
    eg.add(ENode("add", (left3, right3)), ClassMeta(shape=(4, 16), dtype=torch.float32))
    f = _leaf(eg, "f", None)
    left4 = eg.add(ENode("matmul", (x, f)), ClassMeta(shape=(4, 16), dtype=torch.float32))
    right4 = eg.add(ENode("matmul", (x, a)), ClassMeta(shape=(4, 16), dtype=torch.float32))
    eg.add(ENode("add", (left4, right4)), ClassMeta(shape=(4, 16), dtype=torch.float32))


def test_generated_matmul_branch_merge() -> None:
    _assert_matches_handwritten(_branch_merge_scenarios, ["matmul_branch_merge"])


# -- Pattern / theory parity ----------------------------------------------------


def test_generated_patterns_and_names_match_handwritten() -> None:
    assert GENERATED_RULE_NAMES == tuple(spec.name for spec in SPIKE_SPECS)
    assert len(GENERATED_RULE_NAMES) == 15
    for name in GENERATED_RULE_NAMES:
        assert name in HANDWRITTEN
        assert GENERATED[name].lhs == HANDWRITTEN[name].lhs
        spec = next(s for s in SPIKE_SPECS if s.name == name)
        assert GENERATED[name].lhs == pattern_of(spec.lhs_conjuncts[0])
    tiers = [spec.tier for spec in SPIKE_SPECS]
    assert tiers.count(SoundnessTier.BITWISE_EXACT) == 13
    assert tiers.count(SoundnessTier.REAL_EXACT_FP_BOUNDED) == 2
    assert SoundnessTier.QUANTIZATION_APPROXIMATION.value == "quantization_approximation"


# -- Malformed-attribute unification (generated declines, handwritten raises) --


def _transpose_graph(eg: EGraph, outer_attrs: tuple) -> tuple[int, int]:
    x = _leaf(eg, "x", (2, 3, 4))
    inner = eg.add(
        ENode("transpose", (x,), (0, 1)), ClassMeta(shape=(3, 2, 4), dtype=torch.float32)
    )
    outer = eg.add(
        ENode("transpose", (inner,), outer_attrs),
        ClassMeta(shape=(2, 3, 4), dtype=torch.float32),
    )
    return outer, x


@pytest.mark.parametrize("outer_attrs", [(), (0,), (0, 1, 2), ("a", 1), (0, "b"), (True, 1)])
def test_generated_transpose_involution_declines_malformed(outer_attrs: tuple) -> None:
    eg = EGraph()
    outer, x = _transpose_graph(eg, outer_attrs)
    assert apply_transpose_involution(eg, eg.find(outer), {"x": eg.find(x)}) is None
    assert eg.saturate([GENERATED["transpose_involution"]], max_iterations=2) == []


def test_generated_transpose_involution_declines_malformed_inner() -> None:
    eg = EGraph()
    x = _leaf(eg, "x", (2, 3, 4))
    inner = eg.add(
        ENode("transpose", (x,), (0,)), ClassMeta(shape=(3, 2, 4), dtype=torch.float32)
    )
    outer = eg.add(
        ENode("transpose", (inner,), (1, 0)), ClassMeta(shape=(2, 3, 4), dtype=torch.float32)
    )
    assert apply_transpose_involution(eg, eg.find(outer), {"x": eg.find(x)}) is None


def test_handwritten_transpose_involution_raises_on_malformed() -> None:
    eg = EGraph()
    outer, _x = _transpose_graph(eg, ())
    with pytest.raises((IndexError, ValueError)):
        eg.saturate([HANDWRITTEN["transpose_involution"]], max_iterations=2)


def _permute_graph(eg: EGraph, outer_attrs: tuple, inner_attrs: tuple = ((1, 0, 2),)) -> tuple[int, int]:
    x = _leaf(eg, "x", (2, 3, 4))
    inner = eg.add(
        ENode("permute", (x,), inner_attrs), ClassMeta(shape=(3, 2, 4), dtype=torch.float32)
    )
    outer = eg.add(
        ENode("permute", (inner,), outer_attrs),
        ClassMeta(shape=(2, 4, 3), dtype=torch.float32),
    )
    return outer, x


@pytest.mark.parametrize(
    "outer_attrs,inner_attrs",
    [
        ((), ((1, 0, 2),)),
        ((5,), ((1, 0, 2),)),
        (((5, 0, 2),), ((1, 0, 2),)),
        (((1, 2, 0),), ()),
        (((1, 2, 0),), (5,)),
        (((1, 2, 0),), ((1, "a", 2),)),
        (((1, 2, 0),), ((True, 0, 2),)),
    ],
)
def test_generated_permute_composition_declines_malformed(
    outer_attrs: tuple, inner_attrs: tuple
) -> None:
    eg = EGraph()
    outer, x = _permute_graph(eg, outer_attrs, inner_attrs)
    assert apply_permute_composition(eg, eg.find(outer), {"x": eg.find(x)}) is None


def test_handwritten_permute_composition_raises_on_missing_attr() -> None:
    eg = EGraph()
    outer, _x = _permute_graph(eg, ())
    with pytest.raises((IndexError, ValueError, TypeError)):
        eg.saturate([HANDWRITTEN["permute_composition"]], max_iterations=2)


def _reshape_graph(eg: EGraph, outer_attrs: tuple) -> tuple[int, int]:
    x = _leaf(eg, "x", (4, 8))
    inner = eg.add(ENode("reshape", (x,), ((2, 16),)), ClassMeta(shape=(2, 16)))
    outer = eg.add(ENode("reshape", (inner,), outer_attrs), ClassMeta(shape=(32,)))
    return outer, x


@pytest.mark.parametrize("outer_attrs", [(), ((32,), 99)])
def test_generated_reshape_collapse_declines_malformed(outer_attrs: tuple) -> None:
    eg = EGraph()
    outer, x = _reshape_graph(eg, outer_attrs)
    assert apply_reshape_collapse(eg, eg.find(outer), {"x": eg.find(x)}) is None


def test_handwritten_reshape_collapse_raises_on_missing_attr() -> None:
    eg = EGraph()
    _outer, _x = _reshape_graph(eg, ())
    with pytest.raises((IndexError, ValueError)):
        eg.saturate([HANDWRITTEN["reshape_collapse"]], max_iterations=2)


def test_scan_rules_skip_noise_nodes() -> None:
    # Noise nodes inserted at the head of the scanned classes exercise every
    # scan ``continue`` branch before the well-formed pair is reached.
    eg = EGraph()
    x = _leaf(eg, "base", (2, 3, 4))
    inner = eg.add(
        ENode("transpose", (x,), (0, 1)), ClassMeta(shape=(3, 2, 4), dtype=torch.float32)
    )
    outer = eg.add(
        ENode("transpose", (inner,), (1, 0)), ClassMeta(shape=(2, 3, 4), dtype=torch.float32)
    )
    inner_root = eg.find(inner)
    eg.classes[inner_root].nodes[ENode("add", (x, x), ())] = None
    eg.classes[inner_root].nodes[ENode("transpose", (), (0, 1))] = None
    outer_root = eg.find(outer)
    eg.classes[outer_root].nodes[ENode("add", (inner, x), ())] = None
    eg.classes[outer_root].nodes[ENode("transpose", (), (0, 1))] = None
    # Reorder: dict preserves insertion, so rebuild with noise first.
    for root in (inner_root, outer_root):
        items = list(eg.classes[root].nodes.items())
        eg.classes[root].nodes = dict(reversed(items))
    assert apply_transpose_involution(eg, outer_root, {"x": eg.find(x)}) == eg.find(x)


def test_generated_reshape_collapse_inner_without_reshape() -> None:
    eg = EGraph()
    x = _leaf(eg, "x", (4, 8))
    inner = eg.add(ENode("add", (x, x), ()), ClassMeta(shape=(4, 8), dtype=torch.float32))
    outer = eg.add(
        ENode("reshape", (inner,), ((32,),)), ClassMeta(shape=(32,), dtype=torch.float32)
    )
    assert apply_reshape_collapse(eg, eg.find(outer), {"x": eg.find(x)}) is None


def test_generated_duality_skips_outer_noise() -> None:
    eg = EGraph()
    x = _leaf(eg, "x", (4, 8))
    y = _leaf(eg, "y", (8, 16))
    mm = eg.add(ENode("matmul", (x, y)), ClassMeta(shape=(4, 16), dtype=torch.float32))
    outer = eg.add(
        ENode("transpose", (mm,), (0, 1)), ClassMeta(shape=(16, 4), dtype=torch.float32)
    )
    root = eg.find(outer)
    nodes = list(eg.classes[root].nodes.items())
    eg.classes[root].nodes = {ENode("add", (mm, mm), ()): None, **dict(nodes)}
    result = apply_transpose_matmul_duality(eg, root, {"x": eg.find(x), "y": eg.find(y)})
    assert result is not None
    assert any(
        node.op == "matmul" for node in eg.classes[eg.find(result)].nodes
    )


def test_generated_duality_declines_malformed_outer() -> None:
    eg = EGraph()
    x = _leaf(eg, "x", (4, 8))
    y = _leaf(eg, "y", (8, 16))
    mm = eg.add(ENode("matmul", (x, y)), ClassMeta(shape=(4, 16), dtype=torch.float32))
    outer = eg.add(
        ENode("transpose", (mm,), (0,)), ClassMeta(shape=(16, 4), dtype=torch.float32)
    )
    assert eg.saturate([GENERATED["transpose_matmul_duality"]], max_iterations=2) == []
    assert eg.find(outer) != eg.find(x)


# -- Validator rejection paths ---------------------------------------------------


def _spec(name: str) -> RuleSpec:
    return next(s for s in SPIKE_SPECS if s.name == name)


def _invalid(spec: RuleSpec, match: str) -> None:
    with pytest.raises(RuleSpecError, match=match):
        validate_spec(spec)


def test_validator_accepts_spike_theory() -> None:
    validate_theory(SPIKE_SPECS)
    validate_theory(list(SPIKE_SPECS))


def test_validator_rejects_bad_identity_fields() -> None:
    base = _spec("add_zero_right")
    _invalid(replace(base, name="AddZero"), "malformed rule name")
    _invalid(replace(base, name=""), "malformed rule name")
    _invalid(replace(base, tier="bitwise_exact"), "unknown soundness tier")  # type: ignore[arg-type]
    _invalid(replace(base, lhs_conjuncts=()), "exactly one LHS conjunct")
    _invalid(
        replace(base, lhs_conjuncts=base.lhs_conjuncts + base.lhs_conjuncts),
        "multi-root conjuncts are deferred",
    )
    _invalid(replace(base, lhs_conjuncts=(V("x"),)), "LHS root must be an operator")
    _invalid(
        replace(base, lhs_conjuncts=(PatternSpec(op="add", var="x"),)),
        "exactly one of op/var",
    )
    _invalid(replace(base, lhs_conjuncts=(PatternSpec(),)), "exactly one of op/var")
    _invalid(
        replace(base, lhs_conjuncts=(PatternSpec(var="9bad"),)),
        "malformed pattern variable",
    )
    _invalid(
        replace(base, lhs_conjuncts=(PatternSpec(var="x", args=(V("y"),)),)),
        "malformed pattern variable",
    )
    _invalid(replace(base, lhs_conjuncts=(O("Add", V("x")),)), "malformed pattern operator")


def test_validator_rejects_bad_guards() -> None:
    base = _spec("add_zero_right")
    _invalid(
        replace(base, guards=(GuardSpec("nope"),) + base.guards),
        "unknown guard predicate",
    )
    mul = _spec("mul_one_right")
    _invalid(
        replace(mul, guards=(GuardSpec("scalar_close", var="y"),) + mul.guards[1:]),
        "requires a value",
    )
    _invalid(
        replace(base, guards=(GuardSpec("not_complex", var="x", value=1),) + base.guards[:1] + base.guards[2:]),
        "takes no value",
    )
    _invalid(
        replace(base, guards=(GuardSpec("scalar_close", var="zz", value=1.0),) + base.guards),
        "is not bound by the LHS",
    )
    branch = _spec("matmul_branch_merge")
    _invalid(
        replace(branch, guards=(GuardSpec("shapes_equal_len2", var="y"),)),
        "var2 .* is not bound",
    )
    sub_self = _spec("sub_self")
    _invalid(
        replace(sub_self, guards=(GuardSpec("cid_shape_is_scalar", var="x"),) + sub_self.guards[1:]),
        "takes no variable",
    )
    transpose = _spec("transpose_involution")
    _invalid(
        replace(
            transpose,
            guards=(GuardSpec("normalized_transpose_axes_equal", var="x", args=("d_inner0", "d_inner1")),),
        ),
        "needs 4 args",
    )
    _invalid(
        replace(
            transpose,
            guards=(
                GuardSpec(
                    "normalized_transpose_axes_equal", var="x",
                    args=("zz", "d_inner1", "d_outer0", "d_outer1"),
                ),
            ),
        ),
        "is not a scanned attribute",
    )


def test_validator_rejects_bad_scans_and_transforms() -> None:
    transpose = _spec("transpose_involution")
    scan = transpose.scan
    assert scan is not None
    _invalid(replace(transpose, scan=replace(scan, outer_op="permute")), "scan outer op")
    _invalid(replace(transpose, scan=replace(scan, inner_op="reshape")), "scan inner op")
    duality = _spec("transpose_matmul_duality")
    assert duality.scan is not None
    _invalid(
        replace(duality, scan=replace(duality.scan, inner_attrs=(AttrSpec("int", "zz"),))),
        "inner attributes without",
    )
    _invalid(
        replace(transpose, scan=replace(scan, outer_attrs=(AttrSpec("float", "d0"),))),
        "unknown attribute kind",
    )
    _invalid(
        replace(transpose, scan=replace(scan, outer_attrs=(AttrSpec("int", "x"), AttrSpec("int", "d_outer1")))),
        "attribute name collision",
    )
    _invalid(
        replace(transpose, scan=replace(scan, outer_attrs=(AttrSpec("int", "9bad"), AttrSpec("int", "d_outer1")))),
        "attribute name collision",
    )
    _invalid(
        replace(
            transpose,
            scan=replace(scan, outer_attrs=(AttrSpec("int", "dup"), AttrSpec("int", "dup"))),
        ),
        "attribute name collision",
    )
    permute = _spec("permute_composition")
    _invalid(
        replace(permute, transforms=(replace(permute.transforms[0], name="nope"),)),
        "unknown transform",
    )
    _invalid(
        replace(permute, transforms=(replace(permute.transforms[0], args=("p_inner",)),)),
        "arg count mismatch",
    )
    _invalid(
        replace(permute, transforms=(replace(permute.transforms[0], args=("zz", "p_outer")),)),
        "is not a scanned attribute",
    )
    _invalid(
        replace(permute, transforms=(replace(permute.transforms[0], result="x"),)),
        "transform result collision",
    )
    _invalid(
        replace(permute, transforms=(replace(permute.transforms[0], result="9bad"),)),
        "transform result collision",
    )


def test_validator_rejects_bad_rhs() -> None:
    base = _spec("add_zero_right")
    _invalid(replace(base, rhs=RhsSpec(kind="return_var", var="zz")), "returns unbound")
    _invalid(replace(base, rhs=None), "missing right-hand side")
    _invalid(replace(base, rhs=RhsSpec(kind="explode")), "unknown or empty RHS")
    _invalid(
        replace(base, rhs=RhsSpec(kind="construct_seq", steps=())),
        "unknown or empty RHS",
    )
    sub_self = _spec("sub_self")
    step = sub_self.rhs.steps[0]  # type: ignore[union-attr]
    _invalid(
        replace(sub_self, rhs=RhsSpec("construct_seq", steps=(replace(step, args=("zz",)),))),
        "is not available",
    )
    _invalid(
        replace(sub_self, rhs=RhsSpec("construct_seq", steps=(replace(step, temp="x"),))),
        "construction temp collision",
    )
    _invalid(
        replace(sub_self, rhs=RhsSpec("construct_seq", steps=(step, replace(step, temp="result"),))),
        "construction temp collision",
    )
    _invalid(
        replace(sub_self, rhs=RhsSpec("construct_seq", steps=(replace(step, op="Scalar"),))),
        "malformed constructed op",
    )
    _invalid(
        replace(sub_self, rhs=RhsSpec("construct_seq", steps=(replace(step, attrs=(AttrValueSpec("weird", value=1),)),))),
        "unknown RHS attribute kind",
    )
    _invalid(
        replace(sub_self, rhs=RhsSpec("construct_seq", steps=(replace(step, attrs=(AttrValueSpec("const_float"),)),))),
        "requires a value",
    )
    _invalid(
        replace(sub_self, rhs=RhsSpec("construct_seq", steps=(replace(step, meta=MetaSpec("nope")),))),
        "unknown meta kind",
    )
    _invalid(
        replace(sub_self, rhs=RhsSpec("construct_seq", steps=(replace(step, meta=MetaSpec("const_scalar")),))),
        "const_scalar meta requires a value",
    )
    _invalid(
        replace(sub_self, rhs=RhsSpec("construct_seq", steps=(replace(step, meta=MetaSpec("cid_meta", value=1.0)),))),
        "takes no value",
    )
    _invalid(
        replace(sub_self, rhs=RhsSpec("construct_seq", steps=(replace(step, meta=MetaSpec("swapped_shape", var="zz")),))),
        "meta var .* is not available",
    )
    branch = _spec("matmul_branch_merge")
    apb_step = branch.rhs.steps[0]  # type: ignore[union-attr]
    _invalid(
        replace(
            branch,
            rhs=RhsSpec(
                "construct_seq",
                steps=(replace(apb_step, meta=MetaSpec("var_const_and", var="y")), branch.rhs.steps[1]),  # type: ignore[union-attr]
            ),
        ),
        "meta var2 .* is not available",
    )
    reshape = _spec("reshape_collapse")
    assert reshape.rhs is not None and reshape.rhs.else_rhs is not None
    bad_step = reshape.rhs.else_rhs.steps[0]
    _invalid(
        replace(
            reshape,
            rhs=replace(
                reshape.rhs,
                else_rhs=RhsSpec(
                    "construct_seq",
                    steps=(replace(bad_step, attrs=(AttrValueSpec("attr_var", name="zz"),)),),
                ),
            ),
        ),
        "is not bound",
    )
    duality = _spec("transpose_matmul_duality")
    assert duality.rhs is not None
    bad_attr_step = replace(
        duality.rhs.steps[0], attrs=(AttrValueSpec("const_int"), AttrValueSpec("const_int", value=1))
    )
    _invalid(
        replace(duality, rhs=RhsSpec("construct_seq", steps=(bad_attr_step,) + duality.rhs.steps[1:])),
        "requires a value",
    )


def test_validator_rejects_bad_conditionals() -> None:
    permute = _spec("permute_composition")
    assert permute.rhs is not None
    _invalid(
        replace(permute, rhs=replace(permute.rhs, predicate="nope")),
        "unknown conditional predicate",
    )
    _invalid(
        replace(permute, rhs=replace(permute.rhs, predicate_args=())),
        "arg count mismatch",
    )
    _invalid(
        replace(permute, rhs=replace(permute.rhs, predicate_args=("zz",))),
        "is not bound",
    )
    _invalid(
        replace(permute, rhs=replace(permute.rhs, then_rhs=None)),
        "missing right-hand side",
    )
    reshape = _spec("reshape_collapse")
    assert reshape.rhs is not None
    _invalid(
        replace(reshape, rhs=replace(reshape.rhs, predicate_var="zz")),
        "conditional var .* is not bound",
    )


def test_validator_rejects_duplicate_theory_names() -> None:
    spec = _spec("double_neg")
    with pytest.raises(RuleSpecError, match="duplicate rule name"):
        validate_theory((spec, spec))


def test_pattern_of_leaf_and_op() -> None:
    assert pattern_of(V("x")) == PatVar("x")
    assert pattern_of(O("neg", V("x"))) == PatOp("neg", (PatVar("x"),))


# -- Generator drift / idempotence ----------------------------------------------


def test_generator_idempotent_and_drift_free() -> None:
    script = ROOT / "scripts" / "generate_egraph_rules.py"
    outputs = [
        ROOT / "src" / "markat" / "egraph" / "generated_rules.py",
        ROOT / "crates" / "markat-egraph" / "src" / "generated_rules.rs",
    ]
    def normalized(path: Path) -> bytes:
        # Windows checkouts may carry CRLF; the generator always emits LF.
        return path.read_bytes().replace(b"\r\n", b"\n")

    before = [normalized(path) for path in outputs]
    for run in (1, 2):
        result = subprocess.run(
            [sys.executable, str(script)],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        assert result.returncode == 0, result.stderr
        after = [normalized(path) for path in outputs]
        assert after == before, f"generator run {run} drifted from the checked-in files"
