"""Negative-path tests proving rewrite rules reject malformed or unprovable patterns."""

from __future__ import annotations

import torch

from markat.egraph._rs_bridge import make_egraph
from markat.egraph.core import ClassMeta, ENode


def _apply(eg, name: str) -> list[str]:
    return eg.saturate([name], max_iterations=3)


def _leaf(eg, name: str, shape: tuple[int, ...] | None, const: bool = False, bounds=None) -> int:
    return eg.add(ENode("leaf", (), (name,)), ClassMeta(shape=shape, dtype=torch.float32, is_const=const, const_bounds=bounds))


def _scalar(eg, value: float) -> int:
    return eg.add(ENode("scalar", (), (value,)), ClassMeta(shape=(), is_const=True, scalar_val=value))


def test_div_by_zero_is_rejected() -> None:
    eg = make_egraph()
    x = _leaf(eg, "x", (4, 8))
    zero = _scalar(eg, 0.0)
    eg.add(ENode("div", (x, zero)), ClassMeta(shape=(4, 8), dtype=torch.float32))
    assert _apply(eg, "div_const_to_mul_recip") == []


def test_scale_absorption_rejects_non_constant_and_bad_channel_shapes() -> None:
    eg = make_egraph()
    x = _leaf(eg, "x", (4, 8))
    scale = _scalar(eg, 2.0)
    dynamic_weight = _leaf(eg, "w", (8, 16), const=False)
    scaled = eg.add(ENode("mul", (x, scale)), ClassMeta(shape=(4, 8), dtype=torch.float32))
    eg.add(ENode("matmul", (scaled, dynamic_weight)), ClassMeta(shape=(4, 16), dtype=torch.float32))
    assert _apply(eg, "absorb_scale_into_matmul") == []

    eg2 = make_egraph()
    x2 = _leaf(eg2, "x", (4, 8))
    channel7 = _leaf(eg2, "s", (7,), const=True)
    weight = _leaf(eg2, "w", (8, 16), const=True)
    scaled2 = eg2.add(ENode("mul", (x2, channel7)), ClassMeta(shape=(4, 8), dtype=torch.float32))
    eg2.add(ENode("matmul", (scaled2, weight)), ClassMeta(shape=(4, 16), dtype=torch.float32))
    assert _apply(eg2, "absorb_scale_into_matmul") == []


def test_matmul_associativity_rejects_unknown_or_mismatched_shapes() -> None:
    eg = make_egraph()
    x = _leaf(eg, "x", (4, 8))
    y = _leaf(eg, "y", None, const=True)
    z = _leaf(eg, "z", (16, 32), const=True)
    inner = eg.add(ENode("matmul", (x, y)), ClassMeta(shape=(4, 16), dtype=torch.float32))
    eg.add(ENode("matmul", (inner, z)), ClassMeta(shape=(4, 32), dtype=torch.float32))
    assert _apply(eg, "matmul_assoc_right") == []

    eg2 = make_egraph()
    x2 = _leaf(eg2, "x", (4, 8))
    y2 = _leaf(eg2, "y", (8, 16), const=True)
    z2 = _leaf(eg2, "z", (18, 32), const=True)
    inner2 = eg2.add(ENode("matmul", (x2, y2)), ClassMeta(shape=(4, 16), dtype=torch.float32))
    eg2.add(ENode("matmul", (inner2, z2)), ClassMeta(shape=(4, 32), dtype=torch.float32))
    assert _apply(eg2, "matmul_assoc_right") == []

    eg3 = make_egraph()
    x3 = _leaf(eg3, "x", None)
    y3 = _leaf(eg3, "y", (8, 16), const=True)
    z3 = _leaf(eg3, "z", (16, 32), const=True)
    inner3 = eg3.add(ENode("matmul", (y3, z3)), ClassMeta(shape=(8, 32), dtype=torch.float32))
    eg3.add(ENode("matmul", (x3, inner3)), ClassMeta(shape=(4, 32), dtype=torch.float32))
    assert _apply(eg3, "matmul_assoc_left") == []


def test_affine_collapse_rejects_missing_or_mismatched_bias() -> None:
    eg = make_egraph()
    x = _leaf(eg, "x", (4, 8))
    a = _leaf(eg, "a", (8, 16), const=True)
    bias = _leaf(eg, "bias", None, const=True)
    b = _leaf(eg, "b", (16, 32), const=True)
    inner = eg.add(ENode("matmul", (x, a)), ClassMeta(shape=(4, 16), dtype=torch.float32))
    affine = eg.add(ENode("add", (inner, bias)), ClassMeta(shape=(4, 16), dtype=torch.float32))
    eg.add(ENode("matmul", (affine, b)), ClassMeta(shape=(4, 32), dtype=torch.float32))
    assert _apply(eg, "affine_matmul_collapse") == []

    eg2 = make_egraph()
    x2 = _leaf(eg2, "x", (4, 8))
    a2 = _leaf(eg2, "a", (8, 16), const=True)
    bad_bias = _leaf(eg2, "bias", (5,), const=True)
    b2 = _leaf(eg2, "b", (16, 32), const=True)
    inner2 = eg2.add(ENode("matmul", (x2, a2)), ClassMeta(shape=(4, 16), dtype=torch.float32))
    aff2 = eg2.add(ENode("add", (inner2, bad_bias)), ClassMeta(shape=(4, 16), dtype=torch.float32))
    eg2.add(ENode("matmul", (aff2, b2)), ClassMeta(shape=(4, 32), dtype=torch.float32))
    assert _apply(eg2, "affine_matmul_collapse") == []


def test_branch_merge_rules_reject_shape_mismatch() -> None:
    def _branches(a_shape: tuple[int, ...], b_shape: tuple[int, ...]) -> object:
        eg = make_egraph()
        x = _leaf(eg, "x", (4, 8))
        a = _leaf(eg, "a", a_shape, const=True)
        b = _leaf(eg, "b", b_shape, const=True)
        bias = _leaf(eg, "bias", (16,), const=True)
        m1 = eg.add(ENode("matmul", (x, a)), ClassMeta(shape=(4, 16), dtype=torch.float32))
        m2 = eg.add(ENode("matmul", (x, b)), ClassMeta(shape=(4, 16), dtype=torch.float32))
        aff = eg.add(ENode("add", (m1, bias)), ClassMeta(shape=(4, 16), dtype=torch.float32))
        eg.add(ENode("add", (aff, m2)), ClassMeta(shape=(4, 16), dtype=torch.float32))
        return eg

    assert _apply(_branches((8, 16), (8, 17)), "affine_branch_lora_merge") == []

    eg = make_egraph()
    x = _leaf(eg, "x", (4, 8))
    a = _leaf(eg, "a", (8, 16), const=True)
    b = _leaf(eg, "b", (8, 17), const=True)
    m1 = eg.add(ENode("matmul", (x, a)), ClassMeta(shape=(4, 16), dtype=torch.float32))
    m2 = eg.add(ENode("matmul", (x, b)), ClassMeta(shape=(4, 17), dtype=torch.float32))
    eg.add(ENode("add", (m1, m2)), ClassMeta(shape=(4, 16), dtype=torch.float32))
    assert _apply(eg, "matmul_branch_merge") == []

    eg2 = make_egraph()
    x2 = _leaf(eg2, "x", (4, 8))
    a2 = _leaf(eg2, "a", (8, 16), const=True)
    b2 = _leaf(eg2, "b", (8, 17), const=True)
    bias1 = _leaf(eg2, "bias1", (16,), const=True)
    bias2 = _leaf(eg2, "bias2", (17,), const=True)
    m1 = eg2.add(ENode("matmul", (x2, a2)), ClassMeta(shape=(4, 16), dtype=torch.float32))
    m2 = eg2.add(ENode("matmul", (x2, b2)), ClassMeta(shape=(4, 17), dtype=torch.float32))
    br1 = eg2.add(ENode("add", (m1, bias1)), ClassMeta(shape=(4, 16), dtype=torch.float32))
    br2 = eg2.add(ENode("add", (m2, bias2)), ClassMeta(shape=(4, 17), dtype=torch.float32))
    eg2.add(ENode("add", (br1, br2)), ClassMeta(shape=(4, 16), dtype=torch.float32))
    assert _apply(eg2, "double_affine_branch_merge") == []


def test_transpose_involution_handles_unknown_base_shape_and_non_transpose_inner() -> None:
    eg = make_egraph()
    base = _leaf(eg, "base", None)
    t1 = eg.add(ENode("transpose", (base,), (0, 1)), ClassMeta(shape=None))
    t2 = eg.add(ENode("transpose", (t1,), (0, 1)), ClassMeta(shape=None))
    assert _apply(eg, "transpose_involution") == ["transpose_involution"]
    assert eg.find(t2) == eg.find(base)

    eg2 = make_egraph()
    x = _leaf(eg2, "x", (2, 3))
    add = eg2.add(ENode("add", (x, x)), ClassMeta(shape=(2, 3), dtype=torch.float32))
    outer = eg2.add(ENode("transpose", (add,), (0, 1)), ClassMeta(shape=(3, 2), dtype=torch.float32))
    assert _apply(eg2, "transpose_involution") == []
    assert eg2.find(outer) != eg2.find(add)


def test_permute_composition_rejects_length_mismatch_and_non_permute_inner() -> None:
    eg = make_egraph()
    base = _leaf(eg, "base", (2, 3, 4))
    inner = eg.add(ENode("permute", (base,), ((1, 0),)), ClassMeta(shape=(3, 2, 4)))
    eg.add(ENode("permute", (inner,), ((2, 1, 0),)), ClassMeta(shape=(4, 2, 3)))
    assert _apply(eg, "permute_composition") == []

    eg2 = make_egraph()
    x = _leaf(eg2, "x", (2, 3))
    add = eg2.add(ENode("add", (x, x)), ClassMeta(shape=(2, 3), dtype=torch.float32))
    eg2.add(ENode("permute", (add,), ((1, 0),)), ClassMeta(shape=(3, 2), dtype=torch.float32))
    assert _apply(eg2, "permute_composition") == []


def test_reshape_rules_reject_non_reshape_inner_and_unknown_identity() -> None:
    eg = make_egraph()
    x = _leaf(eg, "x", (4, 8))
    add = eg.add(ENode("add", (x, x)), ClassMeta(shape=(4, 8), dtype=torch.float32))
    eg.add(ENode("reshape", (add,), ((2, 16),)), ClassMeta(shape=(2, 16), dtype=torch.float32))
    assert _apply(eg, "reshape_collapse") == []

    eg2 = make_egraph()
    y = _leaf(eg2, "y", None)
    eg2.add(ENode("reshape", (y,), ((4, 8),)), ClassMeta(shape=None))
    assert _apply(eg2, "reshape_identity") == []


def test_transpose_matmul_duality_rejects_non_matrix_shapes() -> None:
    eg = make_egraph()
    x = _leaf(eg, "x", (2, 4, 8))
    y = _leaf(eg, "y", (2, 8, 16))
    mm = eg.add(ENode("matmul", (x, y)), ClassMeta(shape=(2, 4, 16), dtype=torch.float32))
    eg.add(ENode("transpose", (mm,), (0, 1)), ClassMeta(shape=(4, 2, 16), dtype=torch.float32))
    assert _apply(eg, "transpose_matmul_duality") == []

    eg2 = make_egraph()
    x2 = _leaf(eg2, "x", (4, 8))
    add = eg2.add(ENode("add", (x2, x2)), ClassMeta(shape=(4, 8), dtype=torch.float32))
    eg2.add(ENode("transpose", (add,), (0, 1)), ClassMeta(shape=(8, 4), dtype=torch.float32))
    assert _apply(eg2, "transpose_matmul_duality") == []


def test_mul_const_assoc_requires_broadcastable_constants() -> None:
    eg = make_egraph()
    x = _leaf(eg, "x", (4, 8))
    c1 = _leaf(eg, "c1", (4, 1), const=True)
    c2 = _leaf(eg, "c2", (3, 1), const=True)
    inner = eg.add(ENode("mul", (x, c1)), ClassMeta(shape=(4, 8), dtype=torch.float32))
    eg.add(ENode("mul", (inner, c2)), ClassMeta(shape=(4, 8), dtype=torch.float32))
    assert _apply(eg, "mul_const_assoc") == []

    # A non-constant scale on either side cannot be merged into one literal.
    eg2 = make_egraph()
    x2 = _leaf(eg2, "x", (4, 8))
    const_scale = _leaf(eg2, "c1", (4, 1), const=True)
    dynamic_scale = _leaf(eg2, "c2", (4, 1), const=False)
    inner2 = eg2.add(
        ENode("mul", (x2, const_scale)), ClassMeta(shape=(4, 8), dtype=torch.float32)
    )
    eg2.add(
        ENode("mul", (inner2, dynamic_scale)), ClassMeta(shape=(4, 8), dtype=torch.float32)
    )
    assert _apply(eg2, "mul_const_assoc") == []


def test_broadcast_shape_right_unit_keeps_left_extent() -> None:
    """The right operand's unit axis must not erase the left extent.

    Saturate-by-name form of the deleted ``_infer_broadcast_shape`` unit
    pin: ``mul_const_assoc`` can only merge ``c1 (1, 3)`` and ``c2 (2, 1)``
    into a single ``(2, 3)`` constant over ``x (2, 3)`` when the broadcast
    of the two constants keeps the left operand's extent.
    """
    eg = make_egraph()
    x = _leaf(eg, "x", (2, 3))
    c1 = _leaf(eg, "c1", (1, 3), const=True, bounds=(2.0, 2.0, False))
    c2 = _leaf(eg, "c2", (2, 1), const=True, bounds=(3.0, 3.0, False))
    inner = eg.add(ENode("mul", (x, c1)), ClassMeta(shape=(2, 3), dtype=torch.float32))
    eg.add(ENode("mul", (inner, c2)), ClassMeta(shape=(2, 3), dtype=torch.float32))
    assert _apply(eg, "mul_const_assoc") == ["mul_const_assoc"]


def test_transpose_involution_skips_non_transpose_nodes_in_both_classes() -> None:
    """Extra e-nodes merged into either class are skipped while scanning."""
    eg = make_egraph()
    base = _leaf(eg, "base", (2, 3, 4))
    inner = eg.add(
        ENode("transpose", (base,), (0, 1)), ClassMeta(shape=(3, 2, 4))
    )
    inner_noise = eg.add(
        ENode("add", (base, base)), ClassMeta(shape=(2, 3, 4), dtype=torch.float32)
    )
    eg.merge(inner, inner_noise)

    outer = eg.add(
        ENode("transpose", (inner,), (0, 2)), ClassMeta(shape=(4, 2, 3))
    )
    outer_noise = eg.add(
        ENode("add", (inner, base)), ClassMeta(shape=(3, 2, 4), dtype=torch.float32)
    )
    eg.merge(outer, outer_noise)

    # The nested transpose exists but its axes differ, so nothing is merged.
    assert _apply(eg, "transpose_involution") == []


def test_reshape_collapse_returns_none_without_a_reshape_node() -> None:
    """The collapse rule is a no-op on a class that has no reshape representation."""
    eg = make_egraph()
    x = _leaf(eg, "x", (2, 3))
    add = eg.add(
        ENode("add", (x, x)), ClassMeta(shape=(2, 3), dtype=torch.float32)
    )
    assert _apply(eg, "reshape_collapse") == []
    assert eg.find(add) != eg.find(x)


def test_transpose_matmul_duality_skips_non_transpose_and_bad_axes() -> None:
    """Duality requires a transpose node and an axis pair that swaps matrix axes."""
    eg = make_egraph()
    x = _leaf(eg, "x", (2, 3))
    y = _leaf(eg, "y", (3, 4))
    mm = eg.add(ENode("matmul", (x, y)), ClassMeta(shape=(2, 4), dtype=torch.float32))
    outer = eg.add(
        ENode("transpose", (mm,), (0, 2)), ClassMeta(shape=(4, 2), dtype=torch.float32)
    )
    noise = eg.add(
        ENode("add", (mm, mm)), ClassMeta(shape=(2, 4), dtype=torch.float32)
    )
    eg.merge(outer, noise)

    assert _apply(eg, "transpose_matmul_duality") == []


def test_batched_duality_rejects_wrong_axes_batch_and_contraction() -> None:
    """MKT-1352: the batched tier requires the last-two axes, exactly equal
    batch prefixes, a matching contraction axis, concrete shapes, and the
    exact transposed result shape; every deviation declines."""

    def _graph(x_shape, y_shape, out_shape, mm_shape, dims):
        eg = make_egraph()
        x = _leaf(eg, "x", x_shape)
        y = _leaf(eg, "y", y_shape)
        mm = eg.add(ENode("matmul", (x, y)), ClassMeta(shape=mm_shape, dtype=torch.float32))
        eg.add(ENode("transpose", (mm,), dims), ClassMeta(shape=out_shape, dtype=torch.float32))
        return eg

    # Wrong axes on a rank-4 result: (0, 1) swaps batch dims, not matrix dims.
    eg = _graph((2, 3, 4, 8), (2, 3, 8, 16), (3, 2, 4, 16), (2, 3, 4, 16), (0, 1))
    assert _apply(eg, "transpose_matmul_duality") == []

    # Broadcastable but unequal batch prefixes decline (equal-batch guard).
    eg = _graph((2, 3, 4, 8), (1, 3, 8, 16), (2, 3, 16, 4), (2, 3, 4, 16), (-2, -1))
    assert _apply(eg, "transpose_matmul_duality") == []

    # Contraction axes disagree.
    eg = _graph((2, 3, 4, 8), (2, 3, 7, 16), (2, 3, 16, 4), (2, 3, 4, 16), (-2, -1))
    assert _apply(eg, "transpose_matmul_duality") == []

    # Symbolic batch extents are not concrete.
    eg = _graph(("B", 3, 4, 8), ("B", 3, 8, 16), ("B", 3, 16, 4), ("B", 3, 4, 16), (-2, -1))
    assert _apply(eg, "transpose_matmul_duality") == []

    # Result class does not carry the transposed shape.
    eg = _graph((2, 3, 4, 8), (2, 3, 8, 16), (2, 3, 4, 16), (2, 3, 4, 16), (-2, -1))
    assert _apply(eg, "transpose_matmul_duality") == []

    # Bool / non-int axes decline instead of being read as extents.
    eg = _graph((2, 3, 4, 8), (2, 3, 8, 16), (2, 3, 16, 4), (2, 3, 4, 16), (True, 3))
    assert _apply(eg, "transpose_matmul_duality") == []
    eg = _graph((2, 3, 4, 8), (2, 3, 8, 16), (2, 3, 16, 4), (2, 3, 4, 16), ("a", 3))
    assert _apply(eg, "transpose_matmul_duality") == []

    # Rank-1 operand: there are no last-two matrix axes to swap.
    eg = _graph((8,), (8, 16), (16,), (16,), (0, 0))
    assert _apply(eg, "transpose_matmul_duality") == []


def test_batched_matmul_assoc_rejects_unequal_batch_and_bad_shapes() -> None:
    """MKT-1352: batched assoc requires equal batch prefixes, both
    contractions matching, concrete shapes, and the exact result shape."""

    def _right(x_shape, a_shape, b_shape, out_shape):
        eg = make_egraph()
        x = _leaf(eg, "x", x_shape)
        a = _leaf(eg, "a", a_shape, const=True)
        b = _leaf(eg, "b", b_shape, const=True)
        inner = eg.add(
            ENode("matmul", (x, a)), ClassMeta(shape=out_shape, dtype=torch.float32)
        )
        eg.add(ENode("matmul", (inner, b)), ClassMeta(shape=out_shape, dtype=torch.float32))
        return eg

    # Unequal (broadcastable) batch prefix on the middle operand.
    eg = _right((2, 3, 4, 8), (1, 3, 8, 16), (2, 3, 16, 32), (2, 3, 4, 32))
    assert _apply(eg, "matmul_assoc_right") == []

    # First contraction disagrees.
    eg = _right((2, 3, 4, 8), (2, 3, 7, 16), (2, 3, 16, 32), (2, 3, 4, 32))
    assert _apply(eg, "matmul_assoc_right") == []

    # Second contraction disagrees.
    eg = _right((2, 3, 4, 8), (2, 3, 8, 16), (2, 3, 15, 32), (2, 3, 4, 32))
    assert _apply(eg, "matmul_assoc_right") == []

    # Symbolic batch extent is not concrete.
    eg = _right((2, 3, 4, 8), ("B", 3, 8, 16), (2, 3, 16, 32), (2, 3, 4, 32))
    assert _apply(eg, "matmul_assoc_right") == []

    # Result class shape is not the reassociated shape.
    eg = _right((2, 3, 4, 8), (2, 3, 8, 16), (2, 3, 16, 32), (2, 3, 4, 31))
    assert _apply(eg, "matmul_assoc_right") == []

    # Rank-1 right operand has no contraction axis pair for the batched tier.
    eg = _right((2, 3, 4, 8), (2, 3, 8, 16), (16,), (2, 3, 4, 16))
    assert _apply(eg, "matmul_assoc_right") == []

    def _left(x_shape, a_shape, b_shape, out_shape):
        eg = make_egraph()
        x = _leaf(eg, "x", x_shape)
        a = _leaf(eg, "a", a_shape, const=True)
        b = _leaf(eg, "b", b_shape, const=True)
        inner = eg.add(
            ENode("matmul", (a, b)), ClassMeta(shape=out_shape, dtype=torch.float32)
        )
        eg.add(ENode("matmul", (x, inner)), ClassMeta(shape=out_shape, dtype=torch.float32))
        return eg

    # Left direction: unequal batch prefix declines.
    eg = _left((2, 3, 4, 8), (2, 1, 8, 16), (2, 3, 16, 32), (2, 3, 4, 32))
    assert _apply(eg, "matmul_assoc_left") == []

    # Left direction: symbolic extent declines.
    eg = _left((2, 3, 4, 8), (2, 3, 8, 16), (2, 3, 16, "N"), (2, 3, 4, 32))
    assert _apply(eg, "matmul_assoc_left") == []

    # Left direction: result shape mismatch declines.
    eg = _left((2, 3, 4, 8), (2, 3, 8, 16), (2, 3, 16, 32), (2, 3, 5, 32))
    assert _apply(eg, "matmul_assoc_left") == []

    # Left direction: rank-1 right operand declines.
    eg = _left((2, 3, 4, 8), (2, 3, 8, 16), (16,), (2, 3, 4, 16))
    assert _apply(eg, "matmul_assoc_left") == []
