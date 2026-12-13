"""Transpose/permute-operand matmul associativity (MKT-1377).

Separator census on the real SmolVLA graph (1368 Stage-2 baseline: egraph
events=3, matmul-rule triggers=0, scene 1185 / step 2542 call ops) showed
that a transposed *operand* alone never blocked reassociation -- the
existing ``matmul_assoc_*`` rules bind the transposed operand's class as an
ordinary variable. What blocked it was a transpose/permute of a *product*
between two matmuls, in the permute spelling, and the absence of any rule
whose pattern spans ``matmul(transpose(matmul(...)), ...)`` (or the permute
spelling). These fixtures pin the new spanning rules, their declines, and
the eager algebra they rely on.

Integer fixtures use ``torch.equal`` (exact in the integer ring); float
fixtures pin the same measured-envelope discipline as the MKT-1352 batched
assoc/duality pins (reassociation is not bitwise in floating point).
"""

from __future__ import annotations

import pytest
import torch

from markat.egraph.core import ClassMeta, EGraph, ENode
from markat.egraph.rules import (
    _is_last_two_swap_layout,
    _matmul_intermediate_refused,
    build_standard_rules,
)


def _leaf(
    eg: EGraph,
    name: str,
    shape: tuple[int, ...] | None,
    dtype: object = torch.float32,
    const: bool = False,
    bounds: tuple[float, float, bool] | None = None,
) -> int:
    return eg.add(
        ENode("leaf", (), (name,)),
        ClassMeta(shape=shape, dtype=dtype, is_const=const, const_bounds=bounds),
    )


def _rule(name: str):
    rules = {r.name: r for r in build_standard_rules()}
    assert name in rules, f"standard rule {name} is not registered"
    return rules[name]


def _apply(eg: EGraph, name: str) -> list[str]:
    return eg.saturate([_rule(name)], max_iterations=3)


def _find_node(eg: EGraph, cid: int, op: str, arg_shapes: tuple | None = None) -> ENode:
    root = eg.classes[eg.find(cid)]
    for node in root.nodes:
        if node.op != op:
            continue
        if arg_shapes is not None:
            shapes = tuple(eg.classes[eg.find(a)].meta.shape for a in node.args)
            if shapes != arg_shapes:
                continue
        return node
    raise AssertionError(f"no {op} node with arg shapes {arg_shapes} in class of {cid}")


# -- eager algebra truth tables (integer-exact, then float envelope) ----------


def test_transpose_product_spanning_algebra_is_exact_for_integers() -> None:
    torch.manual_seed(1377)
    x = torch.randint(-3, 4, (4, 8), dtype=torch.int64)
    y = torch.randint(-3, 4, (8, 16), dtype=torch.int64)
    z = torch.randint(-3, 4, (4, 32), dtype=torch.int64)
    # ((X @ Y)^T @ Z) == Y^T @ (X^T @ Z)
    assert torch.equal((x @ y).T @ z, y.T @ (x.T @ z))
    a = torch.randint(-3, 4, (4, 32), dtype=torch.int64)
    b = torch.randint(-3, 4, (8, 16), dtype=torch.int64)
    c = torch.randint(-3, 4, (16, 32), dtype=torch.int64)
    # (A @ (B @ C)^T) == (A @ C^T) @ B^T   (A is (4,32), (B@C)^T is (32,8))
    assert torch.equal(a @ (b @ c).T, (a @ c.T) @ b.T)
    # permute spelling of the same last-two swap, batched
    xb = torch.randint(-3, 4, (2, 3, 4, 8), dtype=torch.int64)
    yb = torch.randint(-3, 4, (2, 3, 8, 16), dtype=torch.int64)
    zb = torch.randint(-3, 4, (2, 3, 4, 32), dtype=torch.int64)
    assert torch.equal(
        torch.permute(xb @ yb, (0, 1, 3, 2)) @ zb,
        torch.permute(yb, (0, 1, 3, 2)) @ (torch.permute(xb, (0, 1, 3, 2)) @ zb),
    )
    # permute-of-product duality
    assert torch.equal(torch.permute(xb @ yb, (0, 1, 3, 2)), torch.permute(yb, (0, 1, 3, 2)) @ torch.permute(xb, (0, 1, 3, 2)))


def test_transpose_spanning_float_envelope() -> None:
    torch.manual_seed(1377)
    x = torch.randn(2, 4, 8)
    y = torch.randn(2, 8, 16)
    z = torch.randn(2, 4, 32)
    lhs = torch.transpose(x @ y, -2, -1) @ z
    rhs = torch.transpose(y, -2, -1) @ (torch.transpose(x, -2, -1) @ z)
    assert lhs.shape == rhs.shape == (2, 16, 32)
    assert torch.allclose(lhs, rhs, atol=2e-5, rtol=1e-5)


# -- characterization: a transposed operand alone never blocked assoc ---------


def test_existing_assoc_spans_transposed_and_permuted_operands() -> None:
    # (X @ Y^T) @ Z already reassociates through matmul_assoc_right.
    eg = EGraph()
    x = _leaf(eg, "x", (4, 8))
    y = _leaf(eg, "y", (16, 8))
    yt = eg.add(ENode("transpose", (y,), (0, 1)), ClassMeta(shape=(8, 16), dtype=torch.float32))
    z = _leaf(eg, "z", (16, 32))
    inner = eg.add(ENode("matmul", (x, yt)), ClassMeta(shape=(4, 16), dtype=torch.float32))
    eg.add(ENode("matmul", (inner, z)), ClassMeta(shape=(4, 32), dtype=torch.float32))
    assert _apply(eg, "matmul_assoc_right") == ["matmul_assoc_right"]

    # X @ (Y @ Z^T) already reassociates through matmul_assoc_left.
    eg2 = EGraph()
    x2 = _leaf(eg2, "x2", (4, 8))
    y2 = _leaf(eg2, "y2", (8, 16))
    z2 = _leaf(eg2, "z2", (16, 24))
    zp = eg2.add(
        ENode("permute", (z2,), ((1, 0),)), ClassMeta(shape=(24, 16), dtype=torch.float32)
    )
    inner2 = eg2.add(ENode("matmul", (y2, zp)), ClassMeta(shape=(8, 16), dtype=torch.float32))
    # inner2 @ ... use explicit left form instead: X @ (Y @ Z^T) needs (8,16)@(16,24)^T
    eg3 = EGraph()
    gx = _leaf(eg3, "gx", (4, 8))
    gy = _leaf(eg3, "gy", (8, 16))
    gz = _leaf(eg3, "gz", (24, 16))
    gzp = eg3.add(
        ENode("permute", (gz,), ((1, 0),)), ClassMeta(shape=(16, 24), dtype=torch.float32)
    )
    ginner = eg3.add(ENode("matmul", (gy, gzp)), ClassMeta(shape=(8, 24), dtype=torch.float32))
    eg3.add(ENode("matmul", (gx, ginner)), ClassMeta(shape=(4, 24), dtype=torch.float32))
    assert _apply(eg3, "matmul_assoc_left") == ["matmul_assoc_left"]
    assert eg2 is not None and inner2 is not None


# -- permute_matmul_duality ----------------------------------------------------


def test_permute_matmul_duality_2d_and_batched() -> None:
    eg = EGraph()
    x = _leaf(eg, "x", (4, 8))
    y = _leaf(eg, "y", (8, 16))
    mm = eg.add(ENode("matmul", (x, y)), ClassMeta(shape=(4, 16), dtype=torch.float32))
    perm = eg.add(
        ENode("permute", (mm,), ((1, 0),)), ClassMeta(shape=(16, 4), dtype=torch.float32)
    )
    assert _apply(eg, "permute_matmul_duality") == ["permute_matmul_duality"]
    dual = _find_node(eg, perm, "matmul", ((16, 8), (8, 4)))
    left, right = (eg.classes[eg.find(a)] for a in dual.args)
    assert any(n.op == "permute" and n.args[0] == eg.find(y) for n in left.nodes)
    assert any(n.op == "permute" and n.args[0] == eg.find(x) for n in right.nodes)

    eg2 = EGraph()
    bx = _leaf(eg2, "bx", (2, 3, 4, 8))
    by = _leaf(eg2, "by", (2, 3, 8, 16))
    bmm = eg2.add(ENode("matmul", (bx, by)), ClassMeta(shape=(2, 3, 4, 16), dtype=torch.float32))
    bperm = eg2.add(
        ENode("permute", (bmm,), ((0, 1, 3, 2),)),
        ClassMeta(shape=(2, 3, 16, 4), dtype=torch.float32),
    )
    assert _apply(eg2, "permute_matmul_duality") == ["permute_matmul_duality"]
    _find_node(eg2, bperm, "matmul", ((2, 3, 16, 8), (2, 3, 8, 4)))


@pytest.mark.parametrize(
    "build",
    [
        # permute swaps batch axes, not the last two matrix axes
        "batch_swap",
        # negative permute dims are not the exact literal last-two swap
        "negative_dims",
        # unequal (broadcastable) batch prefixes
        "unequal_batch",
        # contraction mismatch
        "contraction",
        # symbolic extent is not concrete
        "symbolic",
        # rank mismatch between operands
        "rank_mismatch",
        # result class does not carry the permuted shape
        "result_shape",
    ],
)
def test_permute_matmul_duality_declines(build: str) -> None:
    eg = EGraph()
    if build == "batch_swap":
        x, y, perm_dims, out_shape = _leaf(eg, "x", (2, 3, 4, 8)), _leaf(eg, "y", (2, 3, 8, 16)), (0, 2, 1, 3), (2, 4, 3, 16)
    elif build == "negative_dims":
        x, y, perm_dims, out_shape = _leaf(eg, "x", (4, 8)), _leaf(eg, "y", (8, 16)), (-1, -2), (16, 4)
    elif build == "unequal_batch":
        x, y, perm_dims, out_shape = _leaf(eg, "x", (2, 3, 4, 8)), _leaf(eg, "y", (1, 3, 8, 16)), (0, 1, 3, 2), (2, 3, 16, 4)
    elif build == "contraction":
        x, y, perm_dims, out_shape = _leaf(eg, "x", (4, 8)), _leaf(eg, "y", (7, 16)), (1, 0), (16, 4)
    elif build == "symbolic":
        x, y, perm_dims, out_shape = _leaf(eg, "x", ("B", 4, 8)), _leaf(eg, "y", ("B", 8, 16)), (0, 2, 1), ("B", 16, 4)
    elif build == "rank_mismatch":
        x, y, perm_dims, out_shape = _leaf(eg, "x", (4, 8)), _leaf(eg, "y", (2, 8, 16)), (1, 0), (2, 16, 4)
    else:
        x, y, perm_dims, out_shape = _leaf(eg, "x", (4, 8)), _leaf(eg, "y", (8, 16)), (1, 0), (4, 16)
    sx = eg.classes[x].meta.shape
    sy = eg.classes[y].meta.shape
    mm_shape = sx[:-1] + (sy[-1],) if build != "rank_mismatch" else (2, 4, 16)
    mm = eg.add(ENode("matmul", (x, y)), ClassMeta(shape=mm_shape, dtype=torch.float32))
    eg.add(
        ENode("permute", (mm,), (perm_dims,)),
        ClassMeta(shape=out_shape, dtype=torch.float32),
    )
    assert _apply(eg, "permute_matmul_duality") == []


def test_permute_matmul_duality_declines_unknown_or_mixed_dtype() -> None:
    for y_dtype in (None, torch.float16):
        eg = EGraph()
        x = _leaf(eg, "x", (4, 8), dtype=torch.float32)
        y = _leaf(eg, "y", (8, 16), dtype=y_dtype)
        mm = eg.add(ENode("matmul", (x, y)), ClassMeta(shape=(4, 16), dtype=torch.float32))
        eg.add(
            ENode("permute", (mm,), ((1, 0),)), ClassMeta(shape=(16, 4), dtype=torch.float32)
        )
        assert _apply(eg, "permute_matmul_duality") == [], y_dtype


# -- matmul_transpose_assoc_right / _left --------------------------------------


def _transpose_assoc_right_graph(eg: EGraph, dims=(4, 8, 16, 32), batch: tuple = ()) -> int:
    m, k, n, p = dims
    x = _leaf(eg, "x", batch + (m, k))
    y = _leaf(eg, "y", batch + (k, n))
    z = _leaf(eg, "z", batch + (n, p)) if False else _leaf(eg, "z", batch + (m, p))
    # z is (..., m, p): (X@Y)^T is (..., n, m), contraction on m.
    inner = eg.add(
        ENode("matmul", (x, y)), ClassMeta(shape=batch + (m, n), dtype=torch.float32)
    )
    axes = (len(batch), len(batch) + 1)
    tr = eg.add(
        ENode("transpose", (inner,), axes), ClassMeta(shape=batch + (n, m), dtype=torch.float32)
    )
    return eg.add(
        ENode("matmul", (tr, z)), ClassMeta(shape=batch + (n, p), dtype=torch.float32)
    )


def test_matmul_transpose_assoc_right_2d_and_batched() -> None:
    eg = EGraph()
    outer = _transpose_assoc_right_graph(eg)
    assert _apply(eg, "matmul_transpose_assoc_right") == ["matmul_transpose_assoc_right"]
    # RHS: Y^T (16,8) @ (X^T (8,4) @ Z (4,32) = (8,32))
    _find_node(eg, outer, "matmul", ((16, 8), (8, 32)))

    eg2 = EGraph()
    outer2 = _transpose_assoc_right_graph(eg2, batch=(2, 3))
    assert _apply(eg2, "matmul_transpose_assoc_right") == ["matmul_transpose_assoc_right"]
    _find_node(eg2, outer2, "matmul", ((2, 3, 16, 8), (2, 3, 8, 32)))


def test_matmul_transpose_assoc_left_2d_and_batched() -> None:
    eg = EGraph()
    # X (4,32) @ (Y (8,16) @ Z (16,32))^T (32,8) = (4,8); RHS (X@Z^T)@Y^T
    x = _leaf(eg, "x", (4, 32))
    y = _leaf(eg, "y", (8, 16))
    z = _leaf(eg, "z", (16, 32))
    inner = eg.add(ENode("matmul", (y, z)), ClassMeta(shape=(8, 32), dtype=torch.float32))
    tr = eg.add(
        ENode("transpose", (inner,), (0, 1)), ClassMeta(shape=(32, 8), dtype=torch.float32)
    )
    outer = eg.add(ENode("matmul", (x, tr)), ClassMeta(shape=(4, 8), dtype=torch.float32))
    assert _apply(eg, "matmul_transpose_assoc_left") == ["matmul_transpose_assoc_left"]
    _find_node(eg, outer, "matmul", ((4, 16), (16, 8)))

    eg2 = EGraph()
    bx = _leaf(eg2, "bx", (2, 4, 32))
    by = _leaf(eg2, "by", (2, 8, 16))
    bz = _leaf(eg2, "bz", (2, 16, 32))
    binner = eg2.add(
        ENode("matmul", (by, bz)), ClassMeta(shape=(2, 8, 32), dtype=torch.float32)
    )
    btr = eg2.add(
        ENode("transpose", (binner,), (1, 2)), ClassMeta(shape=(2, 32, 8), dtype=torch.float32)
    )
    bouter = eg2.add(ENode("matmul", (bx, btr)), ClassMeta(shape=(2, 4, 8), dtype=torch.float32))
    assert _apply(eg2, "matmul_transpose_assoc_left") == ["matmul_transpose_assoc_left"]
    _find_node(eg2, bouter, "matmul", ((2, 4, 16), (2, 16, 8)))


def test_matmul_permute_assoc_both_directions() -> None:
    # Right: permute(X@Y,(1,0)) @ Z -> Y^p @ (X^p @ Z)
    eg = EGraph()
    x = _leaf(eg, "x", (4, 8))
    y = _leaf(eg, "y", (8, 16))
    z = _leaf(eg, "z", (4, 32))
    inner = eg.add(ENode("matmul", (x, y)), ClassMeta(shape=(4, 16), dtype=torch.float32))
    perm = eg.add(
        ENode("permute", (inner,), ((1, 0),)), ClassMeta(shape=(16, 4), dtype=torch.float32)
    )
    outer = eg.add(ENode("matmul", (perm, z)), ClassMeta(shape=(16, 32), dtype=torch.float32))
    assert _apply(eg, "matmul_permute_assoc_right") == ["matmul_permute_assoc_right"]
    _find_node(eg, outer, "matmul", ((16, 8), (8, 32)))

    # Left: A @ permute(B@C,(1,0)) -> (A @ C^p) @ B^p
    eg2 = EGraph()
    a = _leaf(eg2, "a", (4, 32))
    b = _leaf(eg2, "b", (8, 16))
    c = _leaf(eg2, "c", (16, 32))
    inner2 = eg2.add(ENode("matmul", (b, c)), ClassMeta(shape=(8, 32), dtype=torch.float32))
    perm2 = eg2.add(
        ENode("permute", (inner2,), ((1, 0),)), ClassMeta(shape=(32, 8), dtype=torch.float32)
    )
    outer2 = eg2.add(ENode("matmul", (a, perm2)), ClassMeta(shape=(4, 8), dtype=torch.float32))
    assert _apply(eg2, "matmul_permute_assoc_left") == ["matmul_permute_assoc_left"]
    _find_node(eg2, outer2, "matmul", ((4, 16), (16, 8)))

    # Batched right with a two-axis batch prefix.
    eg3 = EGraph()
    bx = _leaf(eg3, "bx", (2, 3, 4, 8))
    by = _leaf(eg3, "by", (2, 3, 8, 16))
    bz = _leaf(eg3, "bz", (2, 3, 4, 32))
    binner = eg3.add(
        ENode("matmul", (bx, by)), ClassMeta(shape=(2, 3, 4, 16), dtype=torch.float32)
    )
    bperm = eg3.add(
        ENode("permute", (binner,), ((0, 1, 3, 2),)),
        ClassMeta(shape=(2, 3, 16, 4), dtype=torch.float32),
    )
    bouter = eg3.add(
        ENode("matmul", (bperm, bz)), ClassMeta(shape=(2, 3, 16, 32), dtype=torch.float32)
    )
    assert _apply(eg3, "matmul_permute_assoc_right") == ["matmul_permute_assoc_right"]
    _find_node(eg3, bouter, "matmul", ((2, 3, 16, 8), (2, 3, 8, 32)))


def test_spanning_assoc_spans_mixed_transposed_inner_operand() -> None:
    # ((X @ W^T)^T @ Z): the inner product's right operand is itself transposed.
    eg = EGraph()
    x = _leaf(eg, "x", (4, 8))
    w = _leaf(eg, "w", (16, 8))
    wt = eg.add(ENode("transpose", (w,), (0, 1)), ClassMeta(shape=(8, 16), dtype=torch.float32))
    z = _leaf(eg, "z", (4, 32))
    inner = eg.add(ENode("matmul", (x, wt)), ClassMeta(shape=(4, 16), dtype=torch.float32))
    tr = eg.add(
        ENode("transpose", (inner,), (0, 1)), ClassMeta(shape=(16, 4), dtype=torch.float32)
    )
    outer = eg.add(ENode("matmul", (tr, z)), ClassMeta(shape=(16, 32), dtype=torch.float32))
    assert _apply(eg, "matmul_transpose_assoc_right") == ["matmul_transpose_assoc_right"]
    _find_node(eg, outer, "matmul", ((16, 8), (8, 32)))


# -- declines: guards must prove the rewrite from meta --------------------------


def test_spanning_assoc_declines_wrong_transpose_axes() -> None:
    # Transpose swaps batch/row axes (0,1) on a rank-3 product, not (-2,-1).
    eg = EGraph()
    x = _leaf(eg, "x", (2, 4, 8))
    y = _leaf(eg, "y", (2, 8, 16))
    z = _leaf(eg, "z", (4, 32))
    inner = eg.add(ENode("matmul", (x, y)), ClassMeta(shape=(2, 4, 16), dtype=torch.float32))
    tr = eg.add(
        ENode("transpose", (inner,), (0, 1)), ClassMeta(shape=(4, 2, 16), dtype=torch.float32)
    )
    eg.add(ENode("matmul", (tr, z)), ClassMeta(shape=(4, 2, 32), dtype=torch.float32))
    assert _apply(eg, "matmul_transpose_assoc_right") == []


def test_spanning_assoc_declines_unequal_batch_and_contraction() -> None:
    # Z batch disagrees with X/Y batch.
    eg = EGraph()
    x = _leaf(eg, "x", (2, 4, 8))
    y = _leaf(eg, "y", (2, 8, 16))
    z = _leaf(eg, "z", (3, 4, 32))
    inner = eg.add(ENode("matmul", (x, y)), ClassMeta(shape=(2, 4, 16), dtype=torch.float32))
    tr = eg.add(
        ENode("transpose", (inner,), (1, 2)), ClassMeta(shape=(2, 16, 4), dtype=torch.float32)
    )
    eg.add(ENode("matmul", (tr, z)), ClassMeta(shape=(2, 16, 32), dtype=torch.float32))
    assert _apply(eg, "matmul_transpose_assoc_right") == []

    # Outer contraction disagrees: (X@Y)^T is (16,4), Z rows are 9.
    eg2 = EGraph()
    x2 = _leaf(eg2, "x2", (4, 8))
    y2 = _leaf(eg2, "y2", (8, 16))
    z2 = _leaf(eg2, "z2", (9, 32))
    inner2 = eg2.add(ENode("matmul", (x2, y2)), ClassMeta(shape=(4, 16), dtype=torch.float32))
    tr2 = eg2.add(
        ENode("transpose", (inner2,), (0, 1)), ClassMeta(shape=(16, 4), dtype=torch.float32)
    )
    eg2.add(ENode("matmul", (tr2, z2)), ClassMeta(shape=(16, 32), dtype=torch.float32))
    assert _apply(eg2, "matmul_transpose_assoc_right") == []


def test_spanning_assoc_declines_symbolic_and_unknown_dtype() -> None:
    eg = EGraph()
    x = _leaf(eg, "x", ("B", 4, 8))
    y = _leaf(eg, "y", ("B", 8, 16))
    z = _leaf(eg, "z", ("B", 4, 32))
    inner = eg.add(
        ENode("matmul", (x, y)), ClassMeta(shape=("B", 4, 16), dtype=torch.float32)
    )
    tr = eg.add(
        ENode("transpose", (inner,), (1, 2)), ClassMeta(shape=("B", 16, 4), dtype=torch.float32)
    )
    eg.add(ENode("matmul", (tr, z)), ClassMeta(shape=("B", 16, 32), dtype=torch.float32))
    assert _apply(eg, "matmul_transpose_assoc_right") == []

    eg2 = EGraph()
    x2 = _leaf(eg2, "x2", (4, 8), dtype=None)
    y2 = _leaf(eg2, "y2", (8, 16))
    z2 = _leaf(eg2, "z2", (4, 32))
    inner2 = eg2.add(ENode("matmul", (x2, y2)), ClassMeta(shape=(4, 16), dtype=torch.float32))
    tr2 = eg2.add(
        ENode("transpose", (inner2,), (0, 1)), ClassMeta(shape=(16, 4), dtype=torch.float32)
    )
    eg2.add(ENode("matmul", (tr2, z2)), ClassMeta(shape=(16, 32), dtype=torch.float32))
    assert _apply(eg2, "matmul_transpose_assoc_right") == []


def test_spanning_assoc_refuses_overflowing_and_subnormal_intermediates() -> None:
    # X^T @ Z bound 4 * 1e20 * 1e20 crosses float32 max: refuse (MKT-1364 guard).
    eg = EGraph()
    x = _leaf(eg, "x", (4, 8), const=True, bounds=(1e20, 1e20, False))
    y = _leaf(eg, "y", (8, 16))
    z = _leaf(eg, "z", (4, 32), const=True, bounds=(1e20, 1e20, False))
    inner = eg.add(ENode("matmul", (x, y)), ClassMeta(shape=(4, 16), dtype=torch.float32))
    tr = eg.add(
        ENode("transpose", (inner,), (0, 1)), ClassMeta(shape=(16, 4), dtype=torch.float32)
    )
    eg.add(ENode("matmul", (tr, z)), ClassMeta(shape=(16, 32), dtype=torch.float32))
    assert _apply(eg, "matmul_transpose_assoc_right") == []

    # Whole intermediate bound below float32 smallest normal: refuse.
    eg2 = EGraph()
    x2 = _leaf(eg2, "x2", (4, 8), const=True, bounds=(1e-20, 1e-20, False))
    y2 = _leaf(eg2, "y2", (8, 16))
    z2 = _leaf(eg2, "z2", (4, 32), const=True, bounds=(1e-20, 1e-20, False))
    inner2 = eg2.add(ENode("matmul", (x2, y2)), ClassMeta(shape=(4, 16), dtype=torch.float32))
    tr2 = eg2.add(
        ENode("transpose", (inner2,), (0, 1)), ClassMeta(shape=(16, 4), dtype=torch.float32)
    )
    eg2.add(ENode("matmul", (tr2, z2)), ClassMeta(shape=(16, 32), dtype=torch.float32))
    assert _apply(eg2, "matmul_transpose_assoc_right") == []

    # Unknown bounds keep the legacy fire (runtime operands).
    eg3 = EGraph()
    outer3 = _transpose_assoc_right_graph(eg3)
    assert _apply(eg3, "matmul_transpose_assoc_right") == ["matmul_transpose_assoc_right"]
    assert outer3 is not None


def test_last_two_swap_layout_helper_declines_malformed_nodes() -> None:
    eg = EGraph()
    x = _leaf(eg, "x", (4, 8))
    y = _leaf(eg, "y", (8, 4))
    # Rank below 2 and multi-arg nodes are never a last-two swap.
    assert _is_last_two_swap_layout(ENode("transpose", (x,), (0, 1)), "transpose", 1) is False
    assert _is_last_two_swap_layout(ENode("transpose", (x, y), (0, 1)), "transpose", 2) is False
    # Malformed transpose attrs: wrong arity, bool dims.
    assert _is_last_two_swap_layout(ENode("transpose", (x,), (0,)), "transpose", 2) is False
    assert _is_last_two_swap_layout(ENode("transpose", (x,), (True, 1)), "transpose", 2) is False
    assert _is_last_two_swap_layout(ENode("transpose", (x,), (0, 1)), "transpose", 2) is True
    # Malformed permute attrs: missing tuple attr, non-int dims.
    assert _is_last_two_swap_layout(ENode("permute", (x,), (5,)), "permute", 2) is False
    assert _is_last_two_swap_layout(ENode("permute", (x,), ((0, "a"),)), "permute", 2) is False
    assert _is_last_two_swap_layout(ENode("permute", (x,), ((1, 0),)), "permute", 2) is True
    # Any other layout op is out of scope for this helper.
    assert _is_last_two_swap_layout(ENode("reshape", (x,), ((8, 4),)), "reshape", 2) is False


def test_permute_duality_skips_permute_over_non_matmul_in_same_class() -> None:
    eg = EGraph()
    x = _leaf(eg, "x", (4, 8))
    y = _leaf(eg, "y", (8, 16))
    mm = eg.add(ENode("matmul", (x, y)), ClassMeta(shape=(4, 16), dtype=torch.float32))
    add = eg.add(ENode("add", (x, x)), ClassMeta(shape=(4, 8), dtype=torch.float32))
    stray = eg.add(
        ENode("permute", (add,), ((1, 0),)), ClassMeta(shape=(16, 4), dtype=torch.float32)
    )
    good = eg.add(
        ENode("permute", (mm,), ((1, 0),)), ClassMeta(shape=(16, 4), dtype=torch.float32)
    )
    eg.merge(stray, good)
    assert _apply(eg, "permute_matmul_duality") == ["permute_matmul_duality"]
    _find_node(eg, good, "matmul", ((16, 8), (8, 4)))


def test_transpose_assoc_left_declines_contraction_and_result_shape() -> None:
    # Outer contraction disagrees: sz[-1]=99 != sx[-1]=32.
    eg = EGraph()
    a = _leaf(eg, "a", (4, 32))
    b = _leaf(eg, "b", (8, 16))
    c = _leaf(eg, "c", (16, 99))
    inner = eg.add(ENode("matmul", (b, c)), ClassMeta(shape=(8, 99), dtype=torch.float32))
    tr = eg.add(
        ENode("transpose", (inner,), (0, 1)), ClassMeta(shape=(99, 8), dtype=torch.float32)
    )
    eg.add(ENode("matmul", (a, tr)), ClassMeta(shape=(4, 8), dtype=torch.float32))
    assert _apply(eg, "matmul_transpose_assoc_left") == []

    # Result class does not carry the reassociated shape (expected (4, 8)).
    eg2 = EGraph()
    a2 = _leaf(eg2, "a2", (4, 32))
    b2 = _leaf(eg2, "b2", (8, 16))
    c2 = _leaf(eg2, "c2", (16, 32))
    inner2 = eg2.add(ENode("matmul", (b2, c2)), ClassMeta(shape=(8, 32), dtype=torch.float32))
    tr2 = eg2.add(
        ENode("transpose", (inner2,), (0, 1)), ClassMeta(shape=(32, 8), dtype=torch.float32)
    )
    eg2.add(ENode("matmul", (a2, tr2)), ClassMeta(shape=(4, 9), dtype=torch.float32))
    assert _apply(eg2, "matmul_transpose_assoc_left") == []


def test_spanning_assoc_search_skips_wrong_layout_and_wrong_pair() -> None:
    # The layout class also holds a non-swap transpose and a swap transpose
    # over a different product; the search must skip both and fire on the
    # tied pair.
    eg = EGraph()
    x = _leaf(eg, "x", (2, 4, 8))
    y = _leaf(eg, "y", (2, 8, 16))
    z = _leaf(eg, "z", (2, 4, 32))
    inner = eg.add(ENode("matmul", (x, y)), ClassMeta(shape=(2, 4, 16), dtype=torch.float32))
    wrong_axes = eg.add(
        ENode("transpose", (inner,), (0, 1)), ClassMeta(shape=(4, 2, 16), dtype=torch.float32)
    )
    x2 = _leaf(eg, "x2", (2, 4, 8))
    y2 = _leaf(eg, "y2", (2, 8, 16))
    inner2 = eg.add(ENode("matmul", (x2, y2)), ClassMeta(shape=(2, 4, 16), dtype=torch.float32))
    wrong_pair = eg.add(
        ENode("transpose", (inner2,), (1, 2)), ClassMeta(shape=(2, 16, 4), dtype=torch.float32)
    )
    good = eg.add(
        ENode("transpose", (inner,), (1, 2)), ClassMeta(shape=(2, 16, 4), dtype=torch.float32)
    )
    eg.merge(wrong_axes, wrong_pair)
    eg.merge(wrong_axes, good)
    outer = eg.add(ENode("matmul", (good, z)), ClassMeta(shape=(2, 16, 32), dtype=torch.float32))
    assert _apply(eg, "matmul_transpose_assoc_right") == ["matmul_transpose_assoc_right"]
    _find_node(eg, outer, "matmul", ((2, 16, 8), (2, 8, 32)))


def test_spanning_assoc_declines_when_no_tied_layout_node_matches() -> None:
    # Shape/dtype guards pass, but the only transpose over the inner product
    # swaps axes (0, 2) on a rank-3 product: no tied last-two-swap node.
    eg = EGraph()
    x = _leaf(eg, "x", (2, 4, 8))
    y = _leaf(eg, "y", (2, 8, 16))
    z = _leaf(eg, "z", (2, 4, 32))
    inner = eg.add(ENode("matmul", (x, y)), ClassMeta(shape=(2, 4, 16), dtype=torch.float32))
    tr = eg.add(
        ENode("transpose", (inner,), (0, 2)), ClassMeta(shape=(16, 4, 2), dtype=torch.float32)
    )
    eg.add(ENode("matmul", (tr, z)), ClassMeta(shape=(2, 16, 32), dtype=torch.float32))
    assert _apply(eg, "matmul_transpose_assoc_right") == []


def test_permute_spanning_declines_non_last_two_permute() -> None:
    eg = EGraph()
    x = _leaf(eg, "x", (2, 3, 4, 8))
    y = _leaf(eg, "y", (2, 3, 8, 16))
    z = _leaf(eg, "z", (2, 3, 4, 32))
    inner = eg.add(
        ENode("matmul", (x, y)), ClassMeta(shape=(2, 3, 4, 16), dtype=torch.float32)
    )
    perm = eg.add(
        ENode("permute", (inner,), ((0, 2, 1, 3),)),
        ClassMeta(shape=(2, 4, 3, 16), dtype=torch.float32),
    )
    eg.add(ENode("matmul", (perm, z)), ClassMeta(shape=(2, 4, 3, 32), dtype=torch.float32))
    assert _apply(eg, "matmul_permute_assoc_right") == []


def test_matmul_intermediate_refused_mkt1364_semantics() -> None:
    """Direct pin of the MKT-1364 guard the spanning rules compose with.

    The helper is defined on this branch's dev lineage (1685a8f) and is the
    verbatim transplant in integration commit f53a9b3; it is absent from
    origin/main, where this branch's calls would otherwise have no
    definition. Unknown bounds keep the legacy fire; known bounds refuse
    exactly at overflow (> dtype max, non-finite) and wholly-subnormal
    ranges, and fire at the dtype maximum boundary.
    """
    f32_max = 3.4028234663852886e38
    assert _matmul_intermediate_refused(None, "float32") is False
    assert _matmul_intermediate_refused((1e40, 0.0, True), "float32") is True
    assert _matmul_intermediate_refused((float("inf"), 0.0, True), "float32") is True
    assert _matmul_intermediate_refused((f32_max, 0.0, True), "float32") is False
    assert _matmul_intermediate_refused((1e-40, 0.0, True), "float32") is True
    assert _matmul_intermediate_refused((0.0, 0.0, True), "float32") is False
    # Unknown dtype tags fall back to the float64 maximum, no subnormal leg.
    assert _matmul_intermediate_refused((1e300, 0.0, True), "int64") is False
    assert _matmul_intermediate_refused((1e-40, 0.0, True), "int64") is False
    assert _matmul_intermediate_refused((float("inf"), 0.0, True), "int64") is True
