"""Direct unit tests for the tensor E-Graph rewrite rules and metadata helpers."""

from __future__ import annotations

import pytest
import torch

from markat.egraph.core import ClassMeta, EGraph, ENode
from markat.egraph.rules import (
    _infer_broadcast_shape,
    _infer_matmul_shape,
    _transpose_shape,
    build_standard_rules,
)


def _leaf(eg: EGraph, name: str, shape: tuple[int, ...], const: bool = False) -> int:
    return eg.add(ENode("leaf", (), (name,)), ClassMeta(shape=shape, dtype=torch.float32, is_const=const))


def _tensor_const(
    eg: EGraph,
    name: str,
    shape: tuple[int, ...],
    bounds: tuple[float, float, bool],
    dtype: object = torch.float32,
) -> int:
    return eg.add(
        ENode("leaf", (), (name,)),
        ClassMeta(shape=shape, dtype=dtype, is_const=True, const_bounds=bounds),
    )


def _scalar(eg: EGraph, value: float) -> int:
    return eg.add(ENode("scalar", (), (value,)), ClassMeta(shape=(), is_const=True, scalar_val=value))


def _typed_scalar(eg: EGraph, value: float, dtype: object) -> int:
    return eg.add(
        ENode("scalar", (), (value,)),
        ClassMeta(shape=(), dtype=dtype, is_const=True, scalar_val=value),
    )


def _mul_chain(
    eg: EGraph, first: float, second: float, const_dtype: object, outer_dtype: object
) -> tuple[int, int]:
    x = _leaf(eg, "x", (4, 8))
    c1 = _typed_scalar(eg, first, const_dtype)
    c2 = _typed_scalar(eg, second, const_dtype)
    inner = eg.add(ENode("mul", (x, c1)), ClassMeta(shape=(4, 8), dtype=outer_dtype))
    outer = eg.add(ENode("mul", (inner, c2)), ClassMeta(shape=(4, 8), dtype=outer_dtype))
    return outer, x


def _div_chain(
    eg: EGraph, const_value: float, const_dtype: object, outer_dtype: object
) -> tuple[int, int]:
    x = _leaf(eg, "x", (4, 8))
    c = _typed_scalar(eg, const_value, const_dtype)
    div = eg.add(ENode("div", (x, c)), ClassMeta(shape=(4, 8), dtype=outer_dtype))
    return div, x


def _add_chain(
    eg: EGraph, first: float, second: float, const_dtype: object, outer_dtype: object
) -> tuple[int, int]:
    x = _leaf(eg, "x", (4, 8))
    c1 = _typed_scalar(eg, first, const_dtype)
    c2 = _typed_scalar(eg, second, const_dtype)
    inner = eg.add(ENode("add", (x, c1)), ClassMeta(shape=(4, 8), dtype=outer_dtype))
    outer = eg.add(ENode("add", (inner, c2)), ClassMeta(shape=(4, 8), dtype=outer_dtype))
    return outer, x


def _rewritten(eg: EGraph, outer: int, x: int, op: str) -> list[ENode]:
    root = eg.classes[eg.find(outer)]
    return [
        node for node in root.nodes if node.op == op and node.args[0] == eg.find(x)
    ]


def _rule(name: str):
    rules = {r.name: r for r in build_standard_rules()}
    assert name in rules
    return rules[name]


def _apply(eg: EGraph, name: str) -> list[str]:
    return eg.saturate([_rule(name)], max_iterations=3)


def test_ruleset_is_well_formed() -> None:
    rules = build_standard_rules()
    names = [r.name for r in rules]
    assert len(names) == len(set(names))
    assert len(names) >= 24
    assert {"matmul_assoc_left", "transpose_involution", "reshape_identity"} <= set(names)


def test_shape_inference_helpers() -> None:
    assert _infer_matmul_shape((4, 8), (8, 16)) == (4, 16)
    assert _infer_matmul_shape((2, 4, 8), (8, 16)) == (2, 4, 16)
    assert _infer_matmul_shape((8,), (8, 16)) is None
    assert _infer_matmul_shape((4, 8), (9, 16)) is None

    assert _infer_broadcast_shape(None, (2, 3)) == (2, 3)
    assert _infer_broadcast_shape((2, 3), None) == (2, 3)
    assert _infer_broadcast_shape((2, 1), (3,)) == (2, 3)
    assert _infer_broadcast_shape((2, 3), (3,)) == (2, 3)
    assert _infer_broadcast_shape((1, 3), (2, 3)) == (2, 3)
    assert _infer_broadcast_shape((2, 4), (3, 4)) is None

    assert _transpose_shape((2, 3, 4), 0, 2) == (4, 3, 2)
    assert _transpose_shape((2, 3, 4), -1, 0) == (4, 3, 2)
    assert _transpose_shape((2, 3, 4), 0, 5) is None
    assert _transpose_shape(None, 0, 1) is None


def test_div_const_becomes_mul_reciprocal() -> None:
    eg = EGraph()
    x = _leaf(eg, "x", (4, 8))
    c = _scalar(eg, 2.0)
    div = eg.add(ENode("div", (x, c)), ClassMeta(shape=(4, 8), dtype=torch.float32))

    assert _apply(eg, "div_const_to_mul_recip") == ["div_const_to_mul_recip"]
    root = eg.classes[eg.find(div)]
    assert any(node.op == "mul" for node in root.nodes)
    mul_node = next(node for node in root.nodes if node.op == "mul")
    assert mul_node.args[0] == eg.find(x)
    recip = eg.classes[eg.find(mul_node.args[1])]
    assert any(node.op == "div" for node in recip.nodes)


def test_per_channel_scale_absorption_into_matmul() -> None:
    eg = EGraph()
    x = _leaf(eg, "x", (4, 8))
    scale = _tensor_const(eg, "scale", (8,), (2.0, 2.0, False))
    weight = _tensor_const(eg, "w", (8, 16), (0.5, 0.25, False))
    scaled = eg.add(ENode("mul", (x, scale)), ClassMeta(shape=(4, 8), dtype=torch.float32))
    mm = eg.add(ENode("matmul", (scaled, weight)), ClassMeta(shape=(4, 16), dtype=torch.float32))

    assert _apply(eg, "absorb_scale_into_matmul") == ["absorb_scale_into_matmul"]
    root = eg.classes[eg.find(mm)]
    absorbed = [
        node
        for node in root.nodes
        if node.op == "matmul"
        and any(child.op == "mul" for child in eg.classes[eg.find(node.args[1])].nodes)
    ]
    assert absorbed, "matmul must be rewritten with a merged (scale * weight) constant"
    scaled_weight = eg.classes[eg.find(absorbed[0].args[1])]
    mul_node = next(node for node in scaled_weight.nodes if node.op == "mul")
    assert any(
        node.op == "reshape" for node in eg.classes[eg.find(mul_node.args[0])].nodes
    ), "per-channel scale must be reshaped to (K, 1) before absorption"


def test_matmul_branch_merge() -> None:
    eg = EGraph()
    x = _leaf(eg, "x", (4, 8))
    a = _leaf(eg, "a", (8, 16), const=True)
    b = _leaf(eg, "b", (8, 16), const=True)
    left = eg.add(ENode("matmul", (x, a)), ClassMeta(shape=(4, 16), dtype=torch.float32))
    right = eg.add(ENode("matmul", (x, b)), ClassMeta(shape=(4, 16), dtype=torch.float32))
    add = eg.add(ENode("add", (left, right)), ClassMeta(shape=(4, 16), dtype=torch.float32))

    assert _apply(eg, "matmul_branch_merge") == ["matmul_branch_merge"]
    root = eg.classes[eg.find(add)]
    matmul_node = next(node for node in root.nodes if node.op == "matmul")
    merged_weight = eg.classes[eg.find(matmul_node.args[1])]
    assert any(node.op == "add" for node in merged_weight.nodes)


def test_affine_matmul_collapse_propagates_bias() -> None:
    eg = EGraph()
    x = _leaf(eg, "x", (4, 8))
    a = _leaf(eg, "a", (8, 16), const=True)
    bias = _leaf(eg, "bias", (16,), const=True)
    b = _leaf(eg, "b", (16, 32), const=True)
    inner = eg.add(ENode("matmul", (x, a)), ClassMeta(shape=(4, 16), dtype=torch.float32))
    affine = eg.add(ENode("add", (inner, bias)), ClassMeta(shape=(4, 16), dtype=torch.float32))
    outer = eg.add(ENode("matmul", (affine, b)), ClassMeta(shape=(4, 32), dtype=torch.float32))

    assert _apply(eg, "affine_matmul_collapse") == ["affine_matmul_collapse"]
    root = eg.classes[eg.find(outer)]
    assert any(node.op == "add" for node in root.nodes)
    add_node = next(node for node in root.nodes if node.op == "add")
    assert any(node.op == "matmul" for node in eg.classes[eg.find(add_node.args[0])].nodes)


def test_permute_composition_non_identity_and_identity() -> None:
    eg = EGraph()
    x = _leaf(eg, "x", (2, 3, 4))
    inner = eg.add(
        ENode("permute", (x,), ((1, 0, 2),)),
        ClassMeta(shape=(3, 2, 4), dtype=torch.float32),
    )
    outer = eg.add(
        ENode("permute", (inner,), ((1, 2, 0),)),
        ClassMeta(shape=(2, 4, 3), dtype=torch.float32),
    )

    assert _apply(eg, "permute_composition") == ["permute_composition"]
    root = eg.classes[eg.find(outer)]
    composed = [node for node in root.nodes if node.op == "permute" and node.args[0] == eg.find(x)]
    assert composed and composed[0].attrs == ((0, 2, 1),)

    # A composition that is itself the identity collapses straight to the base tensor.
    eg2 = EGraph()
    y = _leaf(eg2, "y", (2, 3, 4))
    i1 = eg2.add(ENode("permute", (y,), ((1, 0, 2),)), ClassMeta(shape=(3, 2, 4), dtype=torch.float32))
    i2 = eg2.add(ENode("permute", (i1,), ((1, 0, 2),)), ClassMeta(shape=(2, 3, 4), dtype=torch.float32))
    assert _apply(eg2, "permute_composition") == ["permute_composition"]
    assert eg2.find(i2) == eg2.find(y)


def test_reshape_collapse_and_identity() -> None:
    eg = EGraph()
    x = _leaf(eg, "x", (4, 8))
    inner = eg.add(ENode("reshape", (x,), ((2, 16),)), ClassMeta(shape=(2, 16), dtype=torch.float32))
    outer = eg.add(ENode("reshape", (inner,), ((32,),)), ClassMeta(shape=(32,), dtype=torch.float32))

    assert _apply(eg, "reshape_collapse") == ["reshape_collapse"]
    root = eg.classes[eg.find(outer)]
    collapsed = [node for node in root.nodes if node.op == "reshape" and node.args[0] == eg.find(x)]
    assert collapsed and collapsed[0].attrs == ((32,),)

    # Collapsing the round-trip reshape must return the original tensor.
    eg2 = EGraph()
    y = _leaf(eg2, "y", (4, 8))
    r1 = eg2.add(ENode("reshape", (y,), ((2, 16),)), ClassMeta(shape=(2, 16), dtype=torch.float32))
    r2 = eg2.add(ENode("reshape", (r1,), ((4, 8),)), ClassMeta(shape=(4, 8), dtype=torch.float32))
    assert _apply(eg2, "reshape_collapse") == ["reshape_collapse"]
    assert eg2.find(r2) == eg2.find(y)

    # A single reshape with equal in/out shape is the identity.
    eg3 = EGraph()
    z = _leaf(eg3, "z", (4, 8))
    r3 = eg3.add(ENode("reshape", (z,), ((4, 8),)), ClassMeta(shape=(4, 8), dtype=torch.float32))
    assert _apply(eg3, "reshape_identity") == ["reshape_identity"]
    assert eg3.find(r3) == eg3.find(z)


def test_transpose_matmul_duality() -> None:
    eg = EGraph()
    x = _leaf(eg, "x", (4, 8))
    y = _leaf(eg, "y", (8, 16))
    mm = eg.add(ENode("matmul", (x, y)), ClassMeta(shape=(4, 16), dtype=torch.float32))
    tr = eg.add(ENode("transpose", (mm,), (0, 1)), ClassMeta(shape=(16, 4), dtype=torch.float32))

    assert _apply(eg, "transpose_matmul_duality") == ["transpose_matmul_duality"]
    root = eg.classes[eg.find(tr)]
    dual = next(node for node in root.nodes if node.op == "matmul")
    left = eg.classes[eg.find(dual.args[0])]
    right = eg.classes[eg.find(dual.args[1])]
    assert any(node.op == "transpose" and node.args[0] == eg.find(y) for node in left.nodes)
    assert any(node.op == "transpose" and node.args[0] == eg.find(x) for node in right.nodes)


def test_batched_transpose_matmul_duality() -> None:
    """MKT-1352: transpose(A @ B, -2, -1) -> transpose(B) @ transpose(A) for
    batched operands whose batch prefixes are exactly equal."""
    for dims in ((-2, -1), (2, 3), (3, 2)):
        eg = EGraph()
        x = _leaf(eg, "x", (2, 3, 4, 8))
        y = _leaf(eg, "y", (2, 3, 8, 16))
        mm = eg.add(
            ENode("matmul", (x, y)), ClassMeta(shape=(2, 3, 4, 16), dtype=torch.float32)
        )
        tr = eg.add(
            ENode("transpose", (mm,), dims),
            ClassMeta(shape=(2, 3, 16, 4), dtype=torch.float32),
        )

        assert _apply(eg, "transpose_matmul_duality") == ["transpose_matmul_duality"], dims
        root = eg.classes[eg.find(tr)]
        dual = next(node for node in root.nodes if node.op == "matmul")
        left = eg.classes[eg.find(dual.args[0])]
        right = eg.classes[eg.find(dual.args[1])]
        assert left.meta.shape == (2, 3, 16, 8), dims
        assert right.meta.shape == (2, 3, 8, 4), dims
        assert any(
            node.op == "transpose" and node.attrs == (2, 3) and node.args[0] == eg.find(y)
            for node in left.nodes
        ), dims
        assert any(
            node.op == "transpose" and node.attrs == (2, 3) and node.args[0] == eg.find(x)
            for node in right.nodes
        ), dims


def test_batched_duality_and_assoc_parity_measured() -> None:
    """MKT-1352 parity pin: batched duality/assoc are reassociations, not
    bitwise identities in floating point. Measured on seed 1352 (CPU):
    duality max abs diff 6.0e-07, assoc max abs diff 7.6e-06 at magnitudes
    up to ~40 (about 2 ulp). The bounds below are those measured envelopes
    with margin, in the same tolerance class the existing 2-D assoc and
    duality rules already ship under; no bitwise claim is made."""
    torch.manual_seed(1352)
    x = torch.randn(2, 3, 4, 8)
    y = torch.randn(2, 3, 8, 16)
    a = torch.randn(2, 3, 8, 16)
    b = torch.randn(2, 3, 16, 32)

    dual_lhs = torch.transpose(x @ y, -2, -1)
    dual_rhs = torch.transpose(y, -2, -1) @ torch.transpose(x, -2, -1)
    assert dual_lhs.shape == dual_rhs.shape == (2, 3, 16, 4)
    assert (dual_lhs - dual_rhs).abs().max().item() <= 2e-6
    assert torch.allclose(dual_lhs, dual_rhs, atol=2e-5, rtol=1e-5)

    assoc_lhs = (x @ a) @ b
    assoc_rhs = x @ (a @ b)
    assert assoc_lhs.shape == assoc_rhs.shape == (2, 3, 4, 32)
    assert (assoc_lhs - assoc_rhs).abs().max().item() <= 2e-5
    assert torch.allclose(assoc_lhs, assoc_rhs, atol=2e-5, rtol=1e-5)


def test_scalar_const_chain_folding() -> None:
    eg = EGraph()
    x = _leaf(eg, "x", (4, 8))
    c1 = _scalar(eg, 2.0)
    c2 = _scalar(eg, 3.0)
    inner = eg.add(ENode("mul", (x, c1)), ClassMeta(shape=(4, 8), dtype=torch.float32))
    outer = eg.add(ENode("mul", (inner, c2)), ClassMeta(shape=(4, 8), dtype=torch.float32))

    assert _apply(eg, "mul_const_assoc") == ["mul_const_assoc"]
    root = eg.classes[eg.find(outer)]
    rewritten = [
        node for node in root.nodes if node.op == "mul" and node.args[0] == eg.find(x)
    ]
    assert rewritten
    merged = eg.classes[eg.find(rewritten[0].args[1])]
    assert merged.meta.scalar_val == 6.0
    assert any(node.op == "mul" for node in merged.nodes)


def test_mul_const_assoc_refuses_overflowing_product() -> None:
    # (x * 1e30) * 1e30 is finite for x = 1e-40 in float32, but the
    # precomputed 1e30 * 1e30 = 1e60 overflows float32 to inf.
    eg = EGraph()
    outer, x = _mul_chain(eg, 1e30, 1e30, torch.float32, torch.float32)
    assert _apply(eg, "mul_const_assoc") == []
    assert _rewritten(eg, outer, x, "mul") == []


def test_mul_const_assoc_refuses_underflowing_product_to_zero() -> None:
    # (x * 1e-30) * 1e-30 is nonzero for x = 1e30 in float32, but the
    # precomputed 1e-30 * 1e-30 = 1e-60 underflows float32 to zero.
    eg = EGraph()
    outer, x = _mul_chain(eg, 1e-30, 1e-30, torch.float32, torch.float32)
    assert _apply(eg, "mul_const_assoc") == []
    assert _rewritten(eg, outer, x, "mul") == []


def test_mul_const_assoc_refuses_nonfinite_float64_product() -> None:
    eg = EGraph()
    outer, x = _mul_chain(eg, 1e200, 1e200, torch.float64, torch.float64)
    assert _apply(eg, "mul_const_assoc") == []
    assert _rewritten(eg, outer, x, "mul") == []


def test_mul_const_assoc_refuses_underflowing_float64_product_to_zero() -> None:
    eg = EGraph()
    outer, x = _mul_chain(eg, 1e-200, 1e-200, torch.float64, torch.float64)
    assert _apply(eg, "mul_const_assoc") == []
    assert _rewritten(eg, outer, x, "mul") == []


def test_mul_const_assoc_refuses_overflowing_float16_product() -> None:
    # 300 * 300 = 90000 exceeds the float16 maximum of 65504.
    eg = EGraph()
    outer, x = _mul_chain(eg, 300.0, 300.0, torch.float16, torch.float16)
    assert _apply(eg, "mul_const_assoc") == []
    assert _rewritten(eg, outer, x, "mul") == []


def test_mul_const_assoc_uses_constant_dtype_when_outer_dtype_unknown() -> None:
    eg = EGraph()
    outer, x = _mul_chain(eg, 1e30, 1e30, torch.float32, None)
    assert _apply(eg, "mul_const_assoc") == []
    assert _rewritten(eg, outer, x, "mul") == []


def test_mul_const_assoc_fires_with_zero_factor() -> None:
    eg = EGraph()
    outer, x = _mul_chain(eg, 0.0, 3.0, torch.float32, torch.float32)
    assert _apply(eg, "mul_const_assoc") == ["mul_const_assoc"]
    rewritten = _rewritten(eg, outer, x, "mul")
    assert rewritten
    merged = eg.classes[eg.find(rewritten[0].args[1])]
    assert merged.meta.scalar_val == 0.0

    eg2 = EGraph()
    outer2, x2 = _mul_chain(eg2, 3.0, 0.0, torch.float32, torch.float32)
    assert _apply(eg2, "mul_const_assoc") == ["mul_const_assoc"]
    rewritten2 = _rewritten(eg2, outer2, x2, "mul")
    assert rewritten2
    merged2 = eg2.classes[eg2.find(rewritten2[0].args[1])]
    assert merged2.meta.scalar_val == 0.0


def test_mul_const_assoc_fires_for_ordinary_constants_without_dtypes() -> None:
    eg = EGraph()
    outer, x = _mul_chain(eg, 2.0, 3.0, None, None)
    assert _apply(eg, "mul_const_assoc") == ["mul_const_assoc"]
    rewritten = _rewritten(eg, outer, x, "mul")
    assert rewritten
    merged = eg.classes[eg.find(rewritten[0].args[1])]
    assert merged.meta.scalar_val == 6.0


def test_mul_const_assoc_refuses_subnormal_product_float32() -> None:
    # MKT-1309 residual (1): 1e-22 * 1e-22 = 1e-44 is nonzero-subnormal in
    # float32 (about 3 mantissa bits), so reassociating destroys precision
    # the sequential form keeps. Measured counterexample (float32 eager):
    # x = 1e30 sequential is 1.0000002e-14, reassociated x * 1e-44 is
    # 9.809090e-15, a 1.91% relative difference.
    x = torch.tensor([1e30], dtype=torch.float32)
    c = torch.tensor([1e-22], dtype=torch.float32)
    sequential = (x * c) * c
    reassociated = x * torch.tensor([1e-44], dtype=torch.float32)
    assert float(reassociated.item()) != float(sequential.item())
    rel_diff = abs(float(reassociated.item()) - float(sequential.item())) / abs(
        float(sequential.item())
    )
    assert rel_diff > 0.01

    eg = EGraph()
    outer, x_id = _mul_chain(eg, 1e-22, 1e-22, torch.float32, torch.float32)
    assert _apply(eg, "mul_const_assoc") == []
    assert _rewritten(eg, outer, x_id, "mul") == []


def test_mul_const_assoc_refuses_subnormal_product_other_dtypes() -> None:
    # Nonzero-subnormal folded products refuse in every float dtype whose
    # smallest-normal boundary is tabulated, magnitudes chosen so the
    # product lands strictly between the smallest subnormal and the
    # smallest normal (operands themselves are normal in the dtype).
    cases = [
        (0.001, 0.001, torch.float16),  # 1e-6; min normal 2^-14 ~= 6.1e-5
        (1e-20, 1e-20, torch.bfloat16),  # 1e-40; min normal 2^-126 ~= 1.18e-38
        (1e-160, 1e-160, torch.float64),  # 1e-320 < min normal 2^-1022
        (0.125, 0.0625, torch.float8_e4m3fn),  # 2^-7; min normal 2^-6
        (0.0078125, 0.001953125, torch.float8_e5m2),  # 2^-16; min normal 2^-14
    ]
    for first, second, dtype in cases:
        eg = EGraph()
        outer, x_id = _mul_chain(eg, first, second, dtype, dtype)
        assert _apply(eg, "mul_const_assoc") == [], (first, second, dtype)
        assert _rewritten(eg, outer, x_id, "mul") == []


def test_mul_const_assoc_fires_at_smallest_normal_product() -> None:
    # Boundary pin: a folded product exactly at the dtype's smallest normal
    # is representable at full precision and still reassociates.
    cases = [
        (2.0**-63, 2.0**-63, torch.float32, 2.0**-126),
        (2.0**-63, 2.0**-63, torch.bfloat16, 2.0**-126),
        (2.0**-7, 2.0**-7, torch.float16, 2.0**-14),
        (2.0**-511, 2.0**-511, torch.float64, 2.0**-1022),
        (0.125, 0.125, torch.float8_e4m3fn, 0.015625),
        (2.0**-7, 2.0**-7, torch.float8_e5m2, 2.0**-14),
        # Operand exactly at the smallest normal is not subnormal: fires.
        (2.0**-126, 2.0, torch.float32, 2.0**-125),
    ]
    for first, second, dtype, expected in cases:
        eg = EGraph()
        outer, x_id = _mul_chain(eg, first, second, dtype, dtype)
        assert _apply(eg, "mul_const_assoc") == ["mul_const_assoc"], (first, second, dtype)
        rewritten = _rewritten(eg, outer, x_id, "mul")
        assert rewritten
        merged = eg.classes[eg.find(rewritten[0].args[1])]
        assert merged.meta.scalar_val == expected


def test_mul_const_assoc_refuses_just_below_smallest_normal_product() -> None:
    # Boundary pin from below: products just under the smallest normal
    # refuse even though they round to a nonzero subnormal (not zero).
    cases = [
        (1e-19, 1e-19, torch.float32),  # 1e-38 < 2^-126 ~= 1.175e-38
        (1e-19, 1e-19, torch.bfloat16),
        (1e-154, 1e-154, torch.float64),  # 1e-308 < 2^-1022 ~= 2.225e-308
        (0.007, 0.008, torch.float16),  # 5.6e-5 < 2^-14 ~= 6.1e-5
    ]
    for first, second, dtype in cases:
        eg = EGraph()
        outer, x_id = _mul_chain(eg, first, second, dtype, dtype)
        assert _apply(eg, "mul_const_assoc") == [], (first, second, dtype)
        assert _rewritten(eg, outer, x_id, "mul") == []


def test_mul_const_assoc_refuses_subnormal_operand() -> None:
    # Operand-side case (MKT-1309 audit): a nonzero operand that is itself
    # subnormal in the target dtype was already rounded onto the subnormal
    # grid by the sequential form, with far fewer than eps-relative bits.
    # Folding from the ideal Python values bypasses that rounding. Measured
    # bfloat16 eager, x = 1e20: sequential (x * 1e-40) * 1e35 differs from
    # x * (1e-40 * 1e35) by 9.1% relative. The folded products below are
    # all normal, so only the operand-side guard refuses them.
    x = torch.tensor([1e20], dtype=torch.bfloat16)
    sequential = (
        x * torch.tensor([1e-40], dtype=torch.bfloat16)
    ) * torch.tensor([1e35], dtype=torch.bfloat16)
    reassociated = x * torch.tensor([1e-5], dtype=torch.bfloat16)
    rel_diff = abs(float(reassociated.item()) - float(sequential.item())) / abs(
        float(sequential.item())
    )
    assert rel_diff > 0.05

    cases = [
        (1e-40, 1e35, torch.float32),
        (1e35, 1e-40, torch.float32),
        (1e-6, 1000.0, torch.float16),
        (1e-40, 1e35, torch.bfloat16),
        (1e-320, 1e300, torch.float64),
    ]
    for first, second, dtype in cases:
        eg = EGraph()
        outer, x_id = _mul_chain(eg, first, second, dtype, dtype)
        assert _apply(eg, "mul_const_assoc") == [], (first, second, dtype)
        assert _rewritten(eg, outer, x_id, "mul") == []


def test_mul_const_assoc_refuses_overflowing_operand() -> None:
    # Operand-side overflow (same audit): an operand beyond the dtype's
    # largest finite value materialises as inf in the sequential form,
    # while the folded normal product would silently bypass that. Measured
    # float32 eager: (1.0 * 1e39) * 1e-39 is inf, 1.0 * (1e39 * 1e-39) is 1.
    x = torch.tensor([1.0], dtype=torch.float32)
    sequential = (
        x * torch.tensor([1e39], dtype=torch.float32)
    ) * torch.tensor([1e-39], dtype=torch.float32)
    assert float(sequential.item()) == float("inf")

    cases = [
        (1e39, 1e-39, torch.float32),
        (1e-39, 1e39, torch.float32),
        (1e5, 1e-3, torch.float16),
    ]
    for first, second, dtype in cases:
        eg = EGraph()
        outer, x_id = _mul_chain(eg, first, second, dtype, dtype)
        assert _apply(eg, "mul_const_assoc") == [], (first, second, dtype)
        assert _rewritten(eg, outer, x_id, "mul") == []


def test_mul_const_assoc_unknown_dtype_keeps_float64_only_guard() -> None:
    # No dtype anywhere: the tabulated per-dtype boundaries do not apply
    # (MKT-1303 pattern), so only the float64 nonfinite / underflow-to-zero
    # checks refuse. A float64-subnormal product therefore still fires.
    eg = EGraph()
    outer, x_id = _mul_chain(eg, 1e-160, 1e-160, None, None)
    assert _apply(eg, "mul_const_assoc") == ["mul_const_assoc"]
    rewritten = _rewritten(eg, outer, x_id, "mul")
    assert rewritten
    merged = eg.classes[eg.find(rewritten[0].args[1])]
    assert merged.meta.scalar_val == 1e-160 * 1e-160


def test_div_const_refuses_subnormal_reciprocal() -> None:
    # MKT-1324 (MKT-1309 slice B audit): ``x / c -> x * (1 / c)`` with a
    # subnormal reciprocal keeps only a few mantissa bits in ``1 / c``, so
    # the folded form diverges from sequential division far beyond the
    # ordinary ~1ulp recip rounding. Measured eager counterexamples
    # (sequential ``x / c_dtype`` vs ``x * fl(1 / c_ideal)``):
    # bfloat16 c=3e38, x=1e20: 0.51% relative; float16 c=60000, x=100:
    # 0.11% relative; float32 c=3e38 with a subnormal result: 3.3e-05
    # relative (~280 ulps of the result); float64 c=1e308: 9.5e-14
    # relative (~430 ulps of the subnormal-grid result).
    eager_cases = [
        (3e38, 1e20, torch.bfloat16, 0.004),
        (60000.0, 100.0, torch.float16, 0.001),
        (3e38, 0.012884309515357018, torch.float32, 1e-05),
        (1e308, 0.005181563917282089, torch.float64, 1e-14),
    ]
    for const_value, x_value, dtype, floor in eager_cases:
        x = torch.tensor([x_value], dtype=dtype)
        sequential = x / torch.tensor([const_value], dtype=dtype)
        folded = x * torch.tensor([1.0 / const_value], dtype=dtype)
        rel_diff = abs(float(folded.item()) - float(sequential.item())) / abs(
            float(sequential.item())
        )
        assert rel_diff > floor, (const_value, dtype, rel_diff)

    cases = [
        (3e38, torch.bfloat16),
        (-3e38, torch.bfloat16),
        (60000.0, torch.float16),
        (65504.0, torch.float16),  # c at max: reciprocal is subnormal in f16
        (3e38, torch.float32),
        (1e38, torch.float32),
        (1e308, torch.float64),
    ]
    for const_value, dtype in cases:
        eg = EGraph()
        outer, x_id = _div_chain(eg, const_value, dtype, dtype)
        assert _apply(eg, "div_const_to_mul_recip") == [], (const_value, dtype)
        assert _rewritten(eg, outer, x_id, "mul") == []


def test_div_const_refuses_reciprocal_overflow() -> None:
    # Reciprocal overflow: ``1 / c`` is beyond the dtype's largest finite
    # value, so the folded form multiplies by inf where sequential
    # division stays finite. Measured eager: float16 c=1e-6, x=0.001 --
    # sequential is 987.5, folded is inf; float32 c=1e-40, x=0.001 --
    # sequential is ~1e37, folded is inf. float8 has no CPU mul/div, so
    # the e4m3fn case is a guard pin only (1/0.002 = 500 > 448).
    eager_cases = [
        (1e-6, 0.001, torch.float16),
        (1e-40, 0.001, torch.float32),
        (1e-310, 1e-310, torch.float64),
    ]
    for const_value, x_value, dtype in eager_cases:
        x = torch.tensor([x_value], dtype=dtype)
        sequential = x / torch.tensor([const_value], dtype=dtype)
        folded = x * torch.tensor([1.0 / const_value], dtype=dtype)
        assert float(folded.item()) == float("inf"), (const_value, dtype)
        assert float(sequential.item()) != float("inf"), (const_value, dtype)

    cases = [
        (1e-6, torch.float16),
        (1e-40, torch.float32),
        (1e-310, torch.float64),
        (1e-39, torch.bfloat16),
        (0.002, torch.float8_e4m3fn),
        (float("inf"), torch.float32),  # reciprocal underflows to zero
    ]
    for const_value, dtype in cases:
        eg = EGraph()
        outer, x_id = _div_chain(eg, const_value, dtype, dtype)
        assert _apply(eg, "div_const_to_mul_recip") == [], (const_value, dtype)
        assert _rewritten(eg, outer, x_id, "mul") == []


def test_div_const_refuses_subnormal_or_overmax_operand() -> None:
    # Operand side (mirrors the MKT-1309 slice-A operand guard): sequential
    # division casts ``c`` onto the dtype grid first, so a subnormal ``c``
    # has already lost mantissa bits before the division, while the folded
    # reciprocal is taken from the ideal Python value. Measured eager with
    # a normal finite reciprocal: bfloat16 c=5e-39 (r=2e38), x=1 -- 1.32%
    # relative; float16 c=2e-5 (r=50000), x=1 -- 0.13% relative. An operand
    # beyond the largest finite value materialises as inf sequentially
    # (x / inf = 0) while the ideal reciprocal is a nonzero subnormal.
    eager_cases = [
        (5e-39, 1.0, torch.bfloat16, 0.01),
        (2e-5, 1.0, torch.float16, 0.001),
    ]
    for const_value, x_value, dtype, floor in eager_cases:
        x = torch.tensor([x_value], dtype=dtype)
        sequential = x / torch.tensor([const_value], dtype=dtype)
        folded = x * torch.tensor([1.0 / const_value], dtype=dtype)
        rel_diff = abs(float(folded.item()) - float(sequential.item())) / abs(
            float(sequential.item())
        )
        assert rel_diff > floor, (const_value, dtype, rel_diff)

    cases = [
        (5e-39, torch.bfloat16),  # subnormal c, normal reciprocal 2e38
        (2e-5, torch.float16),  # subnormal c, normal reciprocal 50000
        (4e-39, torch.float32),  # subnormal c, normal reciprocal 2.5e38
        (1e-308, torch.float64),  # subnormal c, normal reciprocal 1e308
        (0.01, torch.float8_e4m3fn),  # subnormal c, normal reciprocal 100
        (2e-5, torch.float8_e5m2),  # subnormal c, normal reciprocal 50000
        (1e5, torch.float16),  # over max (65504)
        (1e39, torch.bfloat16),  # over max
        (1000.0, torch.float8_e4m3fn),  # over max (448)
    ]
    for const_value, dtype in cases:
        eg = EGraph()
        outer, x_id = _div_chain(eg, const_value, dtype, dtype)
        assert _apply(eg, "div_const_to_mul_recip") == [], (const_value, dtype)
        assert _rewritten(eg, outer, x_id, "mul") == []


def test_div_const_fires_at_reciprocal_min_normal_boundary() -> None:
    # Boundary pin: a reciprocal exactly at the dtype's smallest normal is
    # representable at full precision and the rewrite still fires. An
    # operand exactly at the smallest normal (float16) likewise fires, as
    # does an ordinary negative constant.
    cases = [
        (16384.0, torch.float16, 2.0**-14),
        (2.0**126, torch.float32, 2.0**-126),
        (2.0**126, torch.bfloat16, 2.0**-126),
        (2.0**1022, torch.float64, 2.0**-1022),
        (64.0, torch.float8_e4m3fn, 0.015625),
        (16384.0, torch.float8_e5m2, 2.0**-14),
        (2.0**-14, torch.float16, 16384.0),
        (-2.0, torch.float32, -0.5),
    ]
    for const_value, dtype, expected_recip in cases:
        eg = EGraph()
        outer, x_id = _div_chain(eg, const_value, dtype, dtype)
        assert _apply(eg, "div_const_to_mul_recip") == ["div_const_to_mul_recip"], (
            const_value,
            dtype,
        )
        rewritten = _rewritten(eg, outer, x_id, "mul")
        assert rewritten
        recip = eg.classes[eg.find(rewritten[0].args[1])]
        assert recip.meta.scalar_val == expected_recip


def test_div_const_refuses_just_below_reciprocal_min_normal() -> None:
    # Boundary pin from below: reciprocals one power of two under the
    # smallest normal refuse in every tabulated dtype.
    cases = [
        (32768.0, torch.float16),
        (2.0**127, torch.float32),
        (2.0**127, torch.bfloat16),
        (2.0**1023, torch.float64),
        (128.0, torch.float8_e4m3fn),
        (32768.0, torch.float8_e5m2),
    ]
    for const_value, dtype in cases:
        eg = EGraph()
        outer, x_id = _div_chain(eg, const_value, dtype, dtype)
        assert _apply(eg, "div_const_to_mul_recip") == [], (const_value, dtype)
        assert _rewritten(eg, outer, x_id, "mul") == []


def test_div_const_unknown_dtype_keeps_legacy_gate() -> None:
    # No dtype anywhere: the tabulated per-dtype boundaries do not apply
    # (MKT-1309 slice-A pattern), so only the legacy ``|c| > 1e-12`` gate
    # decides. A reciprocal that would be subnormal in float64 therefore
    # still fires with no dtype tag, and tiny constants still refuse.
    eg = EGraph()
    outer, x_id = _div_chain(eg, 2.0, None, None)
    assert _apply(eg, "div_const_to_mul_recip") == ["div_const_to_mul_recip"]
    assert _rewritten(eg, outer, x_id, "mul")

    eg = EGraph()
    outer, x_id = _div_chain(eg, 1e308, None, None)
    assert _apply(eg, "div_const_to_mul_recip") == ["div_const_to_mul_recip"]
    assert _rewritten(eg, outer, x_id, "mul")

    eg = EGraph()
    outer, x_id = _div_chain(eg, 1e-13, None, None)
    assert _apply(eg, "div_const_to_mul_recip") == []

    # The legacy gate is supplemented, not replaced: a typed float64
    # constant inside the normal range but at/below 1e-12 still refuses,
    # exactly as before this guard.
    eg = EGraph()
    outer, x_id = _div_chain(eg, 1e-13, torch.float64, torch.float64)
    assert _apply(eg, "div_const_to_mul_recip") == []
    assert _rewritten(eg, outer, x_id, "mul") == []


def test_div_const_tensor_constant_bounds_guard() -> None:
    # MKT-1331 (MKT-1309 item (4)): a tensor constant carries no
    # ``scalar_val``; the lifter summarises its elements in
    # ``const_bounds`` instead. Unknown bounds decline the fold (no element
    # can be ruled out); safe bounds fire exactly as before.
    eg = EGraph()
    x = _leaf(eg, "x", (4, 8))
    c = _leaf(eg, "c", (), const=True)
    div = eg.add(ENode("div", (x, c)), ClassMeta(shape=(4, 8), dtype=torch.float32))
    assert _apply(eg, "div_const_to_mul_recip") == []
    assert _rewritten(eg, div, x, "mul") == []

    eg2 = EGraph()
    x2 = _leaf(eg2, "x", (4, 8))
    c2 = _tensor_const(eg2, "c", (8,), (4.0, 4.0, False))
    div2 = eg2.add(ENode("div", (x2, c2)), ClassMeta(shape=(4, 8), dtype=torch.float32))
    assert _apply(eg2, "div_const_to_mul_recip") == ["div_const_to_mul_recip"]
    assert _rewritten(eg2, div2, x2, "mul")


def _tensor_mul_chain(eg, c1_bounds, c2_bounds, dtype=torch.float32):
    x = _leaf(eg, "x", (4, 8))
    c1 = _tensor_const(eg, "c1", (8,), c1_bounds, dtype)
    c2 = _tensor_const(eg, "c2", (8,), c2_bounds, dtype)
    inner = eg.add(ENode("mul", (x, c1)), ClassMeta(shape=(4, 8), dtype=dtype))
    outer = eg.add(ENode("mul", (inner, c2)), ClassMeta(shape=(4, 8), dtype=dtype))
    return outer, x


def test_mul_tensor_const_refused_on_subnormal_or_overflowing_product() -> None:
    # MKT-1331 (MKT-1309 item (4)): tensor-constant products materialise in
    # the target dtype, so a subnormal or overflowing product element
    # diverges from sequential eager mul. Measured: f32 1e-22*1e-22 at
    # x=1e30 differs by 1.91% relative; f32 1e20*1e20 at x=1e-30 is finite
    # sequentially (1e10) and inf folded; f16 1000*100 at x=0.001 is 100
    # sequentially and inf folded.
    eager = [
        (torch.tensor([1e30], dtype=torch.float32), 1e-22, 1e-22, torch.float32, 0.01),
        (torch.tensor([1e-30], dtype=torch.float32), 1e20, 1e20, torch.float32, None),
        (torch.tensor([0.001], dtype=torch.float16), 1000.0, 100.0, torch.float16, None),
    ]
    for x, first, second, dtype, floor in eager:
        c1 = torch.tensor([first], dtype=dtype)
        c2 = torch.tensor([second], dtype=dtype)
        sequential = (x * c1) * c2
        folded = x * (c1 * c2)
        if floor is None:
            assert float(folded.item()) == float("inf")
            assert float(sequential.item()) != float("inf")
        else:
            rel = abs(float(folded.item()) - float(sequential.item())) / abs(
                float(sequential.item())
            )
            assert rel > floor, (rel, dtype)

    cases = [
        ((1e-22, 1e-22, False), (1e-22, 1e-22, False), torch.float32),
        ((1e20, 1e20, False), (1e20, 1e20, False), torch.float32),
        ((1000.0, 1000.0, False), (100.0, 100.0, False), torch.float16),
        ((1e-20, 1e-20, False), (1e-20, 1e-20, False), torch.bfloat16),
        ((1e-160, 1e-160, False), (1e-160, 1e-160, False), torch.float64),
        ((1e-30, 1e-30, False), (1e-30, 1e-30, False), torch.float32),  # prod -> 0
        ((1.0, 0.0, True), (2.0, 2.0, False), torch.float32),  # matmul sentinel min
    ]
    for c1_bounds, c2_bounds, dtype in cases:
        eg = EGraph()
        outer, x_id = _tensor_mul_chain(eg, c1_bounds, c2_bounds, dtype)
        assert _apply(eg, "mul_const_assoc") == [], (c1_bounds, c2_bounds, dtype)
        assert _rewritten(eg, outer, x_id, "mul") == []


def test_mul_tensor_const_fires_at_min_normal_product_and_for_ordinary() -> None:
    # Boundary pin: a product exactly at the dtype's smallest normal fires;
    # ordinary tensor constants fire. Unknown bounds decline.
    cases = [
        ((2.0**-63, 2.0**-63, False), (2.0**-63, 2.0**-63, False), torch.float32),
        ((2.0, 2.0, False), (3.0, 3.0, False), torch.float32),
        ((2.0, 2.0, False), (3.0, 3.0, False), torch.bfloat16),
        ((2.0, 0.0 + 0.5, True), (3.0, 3.0, False), torch.float32),  # zero element ok
        ((0.0, float("inf"), True), (3.0, 3.0, False), torch.float32),  # all-zero tensor
    ]
    for c1_bounds, c2_bounds, dtype in cases:
        eg = EGraph()
        outer, x_id = _tensor_mul_chain(eg, c1_bounds, c2_bounds, dtype)
        assert _apply(eg, "mul_const_assoc") == ["mul_const_assoc"], (c1_bounds, dtype)
        assert _rewritten(eg, outer, x_id, "mul")

    eg = EGraph()
    x = _leaf(eg, "x", (4, 8))
    c1 = _leaf(eg, "c1", (8,), const=True)
    c2 = _tensor_const(eg, "c2", (8,), (3.0, 3.0, False))
    inner = eg.add(ENode("mul", (x, c1)), ClassMeta(shape=(4, 8), dtype=torch.float32))
    eg.add(ENode("mul", (inner, c2)), ClassMeta(shape=(4, 8), dtype=torch.float32))
    assert _apply(eg, "mul_const_assoc") == [], "unknown element bounds must decline"

    # Mixed scalar x tensor: a subnormal *scalar* operand still refuses
    # (the scalar guard's operand side); an ordinary scalar fires.
    eg = EGraph()
    x = _leaf(eg, "x", (4, 8))
    c1 = _typed_scalar(eg, 1e-40, torch.float32)
    c2 = _tensor_const(eg, "c2", (8,), (1e35, 1e35, False))
    inner = eg.add(ENode("mul", (x, c1)), ClassMeta(shape=(4, 8), dtype=torch.float32))
    outer = eg.add(ENode("mul", (inner, c2)), ClassMeta(shape=(4, 8), dtype=torch.float32))
    assert _apply(eg, "mul_const_assoc") == []
    assert _rewritten(eg, outer, x, "mul") == []

    eg = EGraph()
    x = _leaf(eg, "x", (4, 8))
    c1 = _typed_scalar(eg, 2.0, torch.float32)
    c2 = _tensor_const(eg, "c2", (8,), (3.0, 3.0, False))
    inner = eg.add(ENode("mul", (x, c1)), ClassMeta(shape=(4, 8), dtype=torch.float32))
    outer = eg.add(ENode("mul", (inner, c2)), ClassMeta(shape=(4, 8), dtype=torch.float32))
    assert _apply(eg, "mul_const_assoc") == ["mul_const_assoc"]
    assert _rewritten(eg, outer, x, "mul")


def test_add_tensor_const_refused_on_overflowing_sum() -> None:
    # MKT-1331: tensor-constant sums materialise in the target dtype, so
    # an overflowing sum element is inf folded where sequential eager adds
    # stay finite (measured f32/f16/bf16/f64). A sum exactly at the
    # largest finite value fires; unknown bounds decline.
    eager = [
        (-1e38, 2e38, 2e38, torch.float32),
        (-60000.0, 30000.0, 40000.0, torch.float16),
        (-2e38, 2e38, 2e38, torch.bfloat16),
        (-1e308, 1e308, 1e308, torch.float64),
    ]
    for x_value, first, second, dtype in eager:
        x = torch.tensor([x_value], dtype=dtype)
        c1 = torch.tensor([first], dtype=dtype)
        c2 = torch.tensor([second], dtype=dtype)
        sequential = (x + c1) + c2
        folded = x + (c1 + c2)
        assert float(folded.item()) == float("inf"), dtype
        assert float(sequential.item()) != float("inf"), dtype

    def chain(c1_bounds, c2_bounds, dtype):
        eg = EGraph()
        x = _leaf(eg, "x", (4, 8))
        c1 = _tensor_const(eg, "c1", (8,), c1_bounds, dtype)
        c2 = _tensor_const(eg, "c2", (8,), c2_bounds, dtype)
        inner = eg.add(ENode("add", (x, c1)), ClassMeta(shape=(4, 8), dtype=dtype))
        outer = eg.add(ENode("add", (inner, c2)), ClassMeta(shape=(4, 8), dtype=dtype))
        return eg, outer, x

    for dtype, magnitude in (
        (torch.float32, 2e38),
        (torch.float16, 40000.0),
        (torch.bfloat16, 2e38),
        (torch.float64, 1e308),
    ):
        eg, outer, x_id = chain((magnitude, magnitude, False), (magnitude, magnitude, False), dtype)
        assert _apply(eg, "add_const_assoc") == [], dtype
        assert _rewritten(eg, outer, x_id, "add") == []

    # Boundary: sum exactly at max finite (max + all-zero tensor) fires.
    f32_max = 3.4028234663852886e38
    eg, outer, x_id = chain((f32_max, f32_max, False), (0.0, float("inf"), True), torch.float32)
    assert _apply(eg, "add_const_assoc") == ["add_const_assoc"]
    assert _rewritten(eg, outer, x_id, "add")

    # Matmul-derived sentinel bounds (min_nonzero 0.0, has_zero): the add
    # guard reads only the max, so safe sums still fire.
    eg, outer, x_id = chain((1.0, 0.0, True), (2.0, 2.0, False), torch.float32)
    assert _apply(eg, "add_const_assoc") == ["add_const_assoc"]
    assert _rewritten(eg, outer, x_id, "add")

    eg = EGraph()
    x = _leaf(eg, "x", (4, 8))
    c1 = _leaf(eg, "c1", (8,), const=True)
    c2 = _tensor_const(eg, "c2", (8,), (2.0, 2.0, False))
    inner = eg.add(ENode("add", (x, c1)), ClassMeta(shape=(4, 8), dtype=torch.float32))
    eg.add(ENode("add", (inner, c2)), ClassMeta(shape=(4, 8), dtype=torch.float32))
    assert _apply(eg, "add_const_assoc") == [], "unknown element bounds must decline"


def test_div_tensor_const_refused_on_dangerous_reciprocal() -> None:
    # MKT-1331: per-element reciprocals materialise in the target dtype.
    # Measured eager (sequential div vs mul-by-reciprocal): bf16 c=3e38
    # 0.51% relative; f16 c=60000 0.11%; f32 c=3e38 3.3e-05; f64 c=1e308
    # 9.5e-14; f16 c=1e-6 reciprocal overflow finite-vs-inf. A reciprocal
    # exactly at the smallest normal fires; just below refuses.
    eager = [
        (torch.tensor([1e20], dtype=torch.bfloat16), 3e38, torch.bfloat16, 0.004),
        (torch.tensor([100.0], dtype=torch.float16), 60000.0, torch.float16, 0.001),
        (torch.tensor([0.012884309515357018], dtype=torch.float32), 3e38, torch.float32, 1e-05),
        (torch.tensor([0.005181563917282089], dtype=torch.float64), 1e308, torch.float64, 1e-14),
    ]
    for x, const_value, dtype, floor in eager:
        c = torch.tensor([const_value], dtype=dtype)
        sequential = x / c
        folded = x * (1.0 / c)
        rel = abs(float(folded.item()) - float(sequential.item())) / abs(float(sequential.item()))
        assert rel > floor, (const_value, dtype, rel)

    def chain(bounds, dtype):
        eg = EGraph()
        x = _leaf(eg, "x", (4, 8))
        c = _tensor_const(eg, "c", (8,), bounds, dtype)
        div = eg.add(ENode("div", (x, c)), ClassMeta(shape=(4, 8), dtype=dtype))
        return eg, div, x

    refused = [
        ((3e38, 3e38, False), torch.bfloat16),  # subnormal reciprocal
        ((60000.0, 60000.0, False), torch.float16),  # subnormal reciprocal
        ((3e38, 3e38, False), torch.float32),
        ((1e308, 1e308, False), torch.float64),
        ((1e-6, 1e-6, False), torch.float16),  # reciprocal overflow
        ((1e-40, 1e-40, False), torch.float32),  # reciprocal overflow
        ((2.0, 1.0, True), torch.float32),  # zero element -> reciprocal inf
        ((32768.0, 32768.0, False), torch.float16),  # recip just below min normal
        ((2.0**127, 2.0**127, False), torch.float32),
        ((float("inf"), 1.0, False), torch.float32),  # inf element -> recip 0
    ]
    for bounds, dtype in refused:
        eg, div, x_id = chain(bounds, dtype)
        assert _apply(eg, "div_const_to_mul_recip") == [], (bounds, dtype)
        assert _rewritten(eg, div, x_id, "mul") == []

    fired = [
        ((16384.0, 16384.0, False), torch.float16),  # recip exactly min normal
        ((2.0**126, 2.0**126, False), torch.float32),
        ((2.0**126, 2.0**126, False), torch.bfloat16),
        ((2.0**1022, 2.0**1022, False), torch.float64),
        ((4.0, 4.0, False), torch.float32),
    ]
    for bounds, dtype in fired:
        eg, div, x_id = chain(bounds, dtype)
        assert _apply(eg, "div_const_to_mul_recip") == ["div_const_to_mul_recip"], (bounds, dtype)
        assert _rewritten(eg, div, x_id, "mul")


def test_absorb_tensor_const_refused_on_overflowing_or_subnormal_scale_weight() -> None:
    # MKT-1331: ``s * W`` materialises in the target dtype. Measured
    # eager: f32 scale 1e20 x weight 1e20 sequential (x*s)@W is finite
    # (2e20) while x@(s*W) is inf; subnormal s*W (1e-22 * 1e-22) differs
    # by 1.9% relative in f32. A product exactly at max finite fires.
    x = torch.tensor([[1e-20, 1e-20]], dtype=torch.float32)
    s = torch.tensor([1e20], dtype=torch.float32)
    w = torch.tensor([[1e20], [1e20]], dtype=torch.float32)
    sequential = (x * s) @ w
    folded = x @ (s * w)
    assert float(folded.item()) == float("inf")
    assert float(sequential.item()) != float("inf")

    x2 = torch.tensor([[1e30, 1e30]], dtype=torch.float32)
    s2 = torch.tensor([1e-22], dtype=torch.float32)
    w2 = torch.tensor([[1e-22], [1e-22]], dtype=torch.float32)
    seq2 = (x2 * s2) @ w2
    fold2 = x2 @ (s2 * w2)
    rel2 = abs(float(fold2.item()) - float(seq2.item())) / abs(float(seq2.item()))
    assert rel2 > 0.01, rel2

    def absorb(scale_maker, weight_bounds, dtype=torch.float32):
        eg = EGraph()
        x = _leaf(eg, "x", (4, 8))
        scale = scale_maker(eg)
        weight = _tensor_const(eg, "w", (8, 16), weight_bounds, dtype)
        scaled = eg.add(ENode("mul", (x, scale)), ClassMeta(shape=(4, 8), dtype=dtype))
        mm = eg.add(ENode("matmul", (scaled, weight)), ClassMeta(shape=(4, 16), dtype=dtype))
        return eg, mm, x

    def absorbed(eg, mm):
        root = eg.classes[eg.find(mm)]
        return any(
            node.op == "matmul"
            and any(child.op == "mul" for child in eg.classes[eg.find(node.args[1])].nodes)
            for node in root.nodes
        )

    # Scalar scale overflowing the weight tensor.
    eg, mm, _ = absorb(lambda e: _scalar(e, 1e20), (1e20, 1e20, False))
    assert _apply(eg, "absorb_scale_into_matmul") == []
    assert not absorbed(eg, mm)
    # Scalar scale with subnormal product.
    eg, mm, _ = absorb(lambda e: _scalar(e, 1e-22), (1e-22, 1e-22, False))
    assert _apply(eg, "absorb_scale_into_matmul") == []
    assert not absorbed(eg, mm)
    # Per-channel tensor scale overflowing a weight element.
    eg, mm, _ = absorb(
        lambda e: _tensor_const(e, "scale", (8,), (1e20, 1e20, False)), (1e20, 1e20, False)
    )
    assert _apply(eg, "absorb_scale_into_matmul") == []
    assert not absorbed(eg, mm)
    # Boundary: scale * max weight exactly at f32 max finite fires.
    half_max = 1.7014117331925683e38
    eg, mm, _ = absorb(lambda e: _scalar(e, 2.0), (half_max, half_max, False))
    assert _apply(eg, "absorb_scale_into_matmul") == ["absorb_scale_into_matmul"]
    assert absorbed(eg, mm)
    # Unknown weight bounds decline even with an ordinary scalar scale.
    eg = EGraph()
    x = _leaf(eg, "x", (4, 8))
    scale = _scalar(eg, 2.0)
    weight = _leaf(eg, "w", (8, 16), const=True)
    scaled = eg.add(ENode("mul", (x, scale)), ClassMeta(shape=(4, 8), dtype=torch.float32))
    mm = eg.add(ENode("matmul", (scaled, weight)), ClassMeta(shape=(4, 16), dtype=torch.float32))
    assert _apply(eg, "absorb_scale_into_matmul") == []
    assert not absorbed(eg, mm)


def test_tensor_const_bounds_lifter_summary() -> None:
    # The lifter summarises a tensor constant's elements for the guards.
    from markat.egraph.pass_runner import _tensor_const_bounds

    assert _tensor_const_bounds(torch.tensor([1.0, -2.0, 0.0])) == (2.0, 1.0, True)
    assert _tensor_const_bounds(torch.tensor([0.0, 0.0])) == (0.0, float("inf"), True)
    assert _tensor_const_bounds(torch.tensor([], dtype=torch.float32)) == (0.0, float("inf"), False)
    assert _tensor_const_bounds(torch.tensor([float("inf"), 1.0])) == (
        float("inf"),
        1.0,
        False,
    )
    assert _tensor_const_bounds(torch.tensor([float("nan"), 2.0])) == (
        float("inf"),
        2.0,
        False,
    )
    assert _tensor_const_bounds(torch.tensor([3, -1])) == (3.0, 1.0, False)
    assert _tensor_const_bounds(torch.empty(2, device="meta")) is None
    assert _tensor_const_bounds(torch.tensor([1 + 2j])) is None
    assert _tensor_const_bounds(None) is None


def test_scalar_scale_absorption_into_matmul() -> None:
    eg = EGraph()
    x = _leaf(eg, "x", (4, 8))
    scale = _scalar(eg, 2.0)
    weight = _tensor_const(eg, "w", (8, 16), (0.5, 0.25, False))
    scaled = eg.add(ENode("mul", (x, scale)), ClassMeta(shape=(4, 8), dtype=torch.float32))
    mm = eg.add(ENode("matmul", (scaled, weight)), ClassMeta(shape=(4, 16), dtype=torch.float32))

    assert _apply(eg, "absorb_scale_into_matmul") == ["absorb_scale_into_matmul"]
    root = eg.classes[eg.find(mm)]
    assert any(
        node.op == "matmul"
        and any(child.op == "mul" for child in eg.classes[eg.find(node.args[1])].nodes)
        for node in root.nodes
    )


def test_matmul_associativity_both_directions() -> None:
    eg = EGraph()
    x = _leaf(eg, "x", (4, 8))
    y = _leaf(eg, "y", (8, 16), const=True)
    z = _leaf(eg, "z", (16, 32), const=True)
    inner = eg.add(ENode("matmul", (x, y)), ClassMeta(shape=(4, 16), dtype=torch.float32))
    outer = eg.add(ENode("matmul", (inner, z)), ClassMeta(shape=(4, 32), dtype=torch.float32))

    assert _apply(eg, "matmul_assoc_right") == ["matmul_assoc_right"]
    root = eg.classes[eg.find(outer)]
    assert any(
        node.op == "matmul" and any(
            child.op == "matmul" for child in eg.classes[eg.find(node.args[1])].nodes
        )
        for node in root.nodes
    )

    eg2 = EGraph()
    x2 = _leaf(eg2, "x", (4, 8))
    y2 = _leaf(eg2, "y", (8, 16), const=True)
    z2 = _leaf(eg2, "z", (16, 32), const=True)
    inner2 = eg2.add(ENode("matmul", (y2, z2)), ClassMeta(shape=(8, 32), dtype=torch.float32))
    outer2 = eg2.add(ENode("matmul", (x2, inner2)), ClassMeta(shape=(4, 32), dtype=torch.float32))

    assert _apply(eg2, "matmul_assoc_left") == ["matmul_assoc_left"]
    root2 = eg2.classes[eg2.find(outer2)]
    assert any(
        node.op == "matmul" and any(
            child.op == "matmul" for child in eg2.classes[eg2.find(node.args[0])].nodes
        )
        for node in root2.nodes
    )


def test_absorb_scale_declines_runtime_operands_and_synthesized_overflow() -> None:
    """MKT-1364 audit pin: absorption fires only on constant scale x constant
    weight (the MKT-1331 bounds guard), so a runtime scale or a runtime weight
    can never be absorbed -- the eager overflow those combinations would create
    (``x @ (s * W)`` with ``s * W`` overflowing while ``(x * s) @ W`` stays
    finite) is unreachable through this rule."""

    def absorb(scale_maker, weight_maker):
        eg = EGraph()
        x = _leaf(eg, "x", (4, 8))
        scale = scale_maker(eg)
        weight = weight_maker(eg)
        scaled = eg.add(ENode("mul", (x, scale)), ClassMeta(shape=(4, 8), dtype=torch.float32))
        eg.add(ENode("matmul", (scaled, weight)), ClassMeta(shape=(4, 16), dtype=torch.float32))
        return eg

    huge = (1e20, 1e20, False)
    # Runtime scale against a bounded constant weight: declines.
    eg = absorb(
        lambda e: _leaf(e, "s", (), const=False),
        lambda e: _tensor_const(e, "w", (8, 16), huge),
    )
    assert _apply(eg, "absorb_scale_into_matmul") == []
    # Constant scale against a runtime weight: declines.
    eg = absorb(
        lambda e: _scalar(e, 1e20),
        lambda e: _leaf(e, "w", (8, 16), const=False),
    )
    assert _apply(eg, "absorb_scale_into_matmul") == []
    # Synthesized constant scale class (a mul-of-constants class carrying the
    # MKT-1331 product bounds) against a bounded constant weight: the product
    # bound crosses float32 max, so absorption declines.
    def synthesized_scale(e: EGraph) -> int:
        c1 = _tensor_const(e, "c1", (), (1e10, 1e10, False))
        c2 = _tensor_const(e, "c2", (), (1e10, 1e10, False))
        return e.add(
            ENode("mul", (c1, c2)),
            ClassMeta(shape=(), dtype=torch.float32, is_const=True, const_bounds=huge),
        )

    eg = absorb(synthesized_scale, lambda e: _tensor_const(e, "w", (8, 16), huge))
    assert _apply(eg, "absorb_scale_into_matmul") == []


def test_matmul_assoc_refuses_overflowing_const_intermediate() -> None:
    """MKT-1364: ``(X @ Y) @ Z -> X @ (Y @ Z)`` materialises ``Y @ Z`` in the
    target dtype. When Y and Z are bounded constants whose sound product bound
    ``K * max|Y| * max|Z|`` crosses the dtype maximum (or the whole bound lies
    below the smallest normal), the reassociation is refused; the sequential
    form is exact where the reassociated intermediate overflows."""
    # Measured eager counterexample (float32): sequential is finite, the
    # reassociated intermediate is inf.
    x_t = torch.full((2, 8), 1e-20, dtype=torch.float32)
    y_t = torch.full((8, 8), 1e20, dtype=torch.float32)
    z_t = torch.full((8, 4), 1e20, dtype=torch.float32)
    assert torch.isfinite(((x_t @ y_t) @ z_t)).all()
    assert not torch.isfinite(x_t @ (y_t @ z_t)).all()
    # Subnormal intermediate (float32): Y @ Z lands subnormal and the
    # reassociated result differs from sequential eager by ~1.9%.
    xs = torch.full((1, 4), 1e30, dtype=torch.float32)
    ys = torch.full((4, 4), 1e-22, dtype=torch.float32)
    zs = torch.full((4, 1), 1e-22, dtype=torch.float32)
    seq = float(((xs @ ys) @ zs)[0, 0])
    rea = float((xs @ (ys @ zs))[0, 0])
    assert abs(rea - seq) / abs(seq) > 0.01
    # Float16 overflow: sequential finite, reassociated inf.
    xh = torch.full((2, 8), 1e-3, dtype=torch.float16)
    yh = torch.full((8, 8), 100.0, dtype=torch.float16)
    zh = torch.full((8, 4), 100.0, dtype=torch.float16)
    assert torch.isfinite(((xh @ yh) @ zh)).all()
    assert not torch.isfinite(xh @ (yh @ zh)).all()

    huge = (1e20, 1e20, False)

    def assoc_right(y_bounds, z_bounds, dtype=torch.float32):
        eg = EGraph()
        x = _leaf(eg, "x", (4, 8))
        y = _tensor_const(eg, "y", (8, 16), y_bounds, dtype)
        z = _tensor_const(eg, "z", (16, 32), z_bounds, dtype)
        inner = eg.add(
            ENode("matmul", (x, y)), ClassMeta(shape=(4, 16), dtype=dtype)
        )
        eg.add(ENode("matmul", (inner, z)), ClassMeta(shape=(4, 32), dtype=dtype))
        return eg

    # Overflowing Y @ Z bound (16 * 1e40) refuses.
    assert _apply(assoc_right(huge, huge), "matmul_assoc_right") == []
    # All-subnormal Y @ Z bound (16 * 1e-44 < float32 smallest normal) refuses.
    tiny = (1e-22, 1e-22, False)
    assert _apply(assoc_right(tiny, tiny), "matmul_assoc_right") == []
    # Float16: bound 16 * 1e3 * 1e3 = 1.6e7 exceeds the float16 maximum.
    assert (
        _apply(
            assoc_right((1e3, 1e3, False), (1e3, 1e3, False), torch.float16),
            "matmul_assoc_right",
        )
        == []
    )
    # Boundary: bound exactly at float32 max finite still fires.
    z_max = 3.4028234663852886e38 / 32.0
    assert _apply(assoc_right((2.0, 2.0, False), (z_max, z_max, False)), "matmul_assoc_right") == [
        "matmul_assoc_right"
    ]
    # Ordinary bounded constants still fire.
    assert _apply(assoc_right((0.5, 0.25, False), (0.5, 0.25, False)), "matmul_assoc_right") == [
        "matmul_assoc_right"
    ]

    # Left direction: the synthesized X @ Y intermediate is guarded the same way.
    eg = EGraph()
    x = _tensor_const(eg, "x", (4, 8), huge)
    y = _tensor_const(eg, "y", (8, 16), huge)
    z = _leaf(eg, "z", (16, 32))
    inner = eg.add(ENode("matmul", (y, z)), ClassMeta(shape=(8, 32), dtype=torch.float32))
    eg.add(ENode("matmul", (x, inner)), ClassMeta(shape=(4, 32), dtype=torch.float32))
    assert _apply(eg, "matmul_assoc_left") == []

    # Runtime intermediate operand: no element bounds exist, so no overflow is
    # provable statically and the legacy reassociation stands (documented
    # residual, MKT-1364); the const-only bound above is what is guarded.
    eg = EGraph()
    x = _leaf(eg, "x", (4, 8))
    y = _leaf(eg, "y", (8, 16))
    z = _tensor_const(eg, "z", (16, 32), huge)
    inner = eg.add(ENode("matmul", (x, y)), ClassMeta(shape=(4, 16), dtype=torch.float32))
    eg.add(ENode("matmul", (inner, z)), ClassMeta(shape=(4, 32), dtype=torch.float32))
    assert _apply(eg, "matmul_assoc_right") == ["matmul_assoc_right"]

    # Unknown dtypes fall back to the float64 maximum with no subnormal leg
    # (mirrors the MKT-1331 tensor mul guard): a bound overflowing float64
    # refuses, an ordinary bound fires.
    def assoc_right_unknown_dtype(bounds):
        eg = EGraph()
        x = eg.add(
            ENode("leaf", (), ("x",)), ClassMeta(shape=(4, 8), is_const=False)
        )
        y = _tensor_const(eg, "y", (8, 16), bounds, dtype=None)
        z = _tensor_const(eg, "z", (16, 32), bounds, dtype=None)
        inner = eg.add(ENode("matmul", (x, y)), ClassMeta(shape=(4, 16)))
        eg.add(ENode("matmul", (inner, z)), ClassMeta(shape=(4, 32)))
        return eg

    assert _apply(assoc_right_unknown_dtype((1e200, 1e200, False)), "matmul_assoc_right") == []
    assert _apply(assoc_right_unknown_dtype((0.5, 0.25, False)), "matmul_assoc_right") == [
        "matmul_assoc_right"
    ]


def test_affine_matmul_collapse_refuses_overflowing_const_intermediates() -> None:
    """MKT-1364: ``(X @ A + b) @ B -> X @ (A @ B) + (b @ B)`` materialises both
    ``A @ B`` and ``b @ B``; either bounded product crossing the dtype maximum
    refuses the collapse."""
    # Measured eager counterexample: sequential finite, collapsed inf.
    x_t = torch.full((2, 8), 1e-20, dtype=torch.float32)
    a_t = torch.full((8, 8), 1e20, dtype=torch.float32)
    b_t = torch.full((8, 8), 1e20, dtype=torch.float32)
    bias_t = torch.full((8,), 1.0, dtype=torch.float32)
    assert torch.isfinite(((x_t @ a_t + bias_t) @ b_t)).all()
    assert not torch.isfinite(x_t @ (a_t @ b_t) + bias_t @ b_t).all()

    huge = (1e20, 1e20, False)

    def collapse(a_bounds, b_bounds, bias_bounds):
        eg = EGraph()
        x = _leaf(eg, "x", (4, 8))
        a = _tensor_const(eg, "a", (8, 16), a_bounds)
        b = _tensor_const(eg, "b", (16, 32), b_bounds)
        bias = _tensor_const(eg, "bias", (16,), bias_bounds)
        inner = eg.add(ENode("matmul", (x, a)), ClassMeta(shape=(4, 16), dtype=torch.float32))
        affine = eg.add(ENode("add", (inner, bias)), ClassMeta(shape=(4, 16), dtype=torch.float32))
        eg.add(ENode("matmul", (affine, b)), ClassMeta(shape=(4, 32), dtype=torch.float32))
        return eg

    small = (0.5, 0.25, False)
    unit = (1.0, 1.0, False)
    # A @ B bound overflows (16 * 1e40): refuses.
    assert _apply(collapse(huge, huge, unit), "affine_matmul_collapse") == []
    # Only b @ B overflows (A @ B bound is 16 * 1e-20 * 1e20 = 16): still refuses.
    assert _apply(collapse((1e-20, 1e-20, False), huge, huge), "affine_matmul_collapse") == []
    # Boundary: A @ B bound exactly at float32 max, b @ B bound at half max.
    z_max = 3.4028234663852886e38 / 32.0
    assert _apply(
        collapse((2.0, 2.0, False), (z_max, z_max, False), unit), "affine_matmul_collapse"
    ) == [
        "affine_matmul_collapse"
    ]
    # Ordinary bounded constants still collapse.
    assert _apply(collapse(small, small, small), "affine_matmul_collapse") == [
        "affine_matmul_collapse"
    ]


def test_branch_merges_refuse_overflowing_const_sums() -> None:
    """MKT-1364: the branch merges materialise ``A + B`` (and, for the double
    affine merge, ``b1 + b2``) in the target dtype before the shared ``X @``
    consumes it. When both summands are bounded constants and the sum of the
    max magnitudes crosses the dtype maximum, the merge is refused: the
    sequential branches stay finite where the merged sum is inf."""
    # Measured eager counterexample: sequential finite, merged inf.
    x_t = torch.full((2, 8), 1e-20, dtype=torch.float32)
    a_t = torch.full((8, 4), 2e38, dtype=torch.float32)
    b_t = torch.full((8, 4), 2e38, dtype=torch.float32)
    assert torch.isfinite((x_t @ a_t) + (x_t @ b_t)).all()
    assert not torch.isfinite(x_t @ (a_t + b_t)).all()

    huge = (2e38, 2e38, False)
    small = (0.5, 0.25, False)
    unit = (1.0, 1.0, False)

    def branch(a_bounds, b_bounds, with_bias: bool, double: bool):
        eg = EGraph()
        x = _leaf(eg, "x", (4, 8))
        a = _tensor_const(eg, "a", (8, 16), a_bounds)
        b = _tensor_const(eg, "b", (8, 16), b_bounds)
        m1 = eg.add(ENode("matmul", (x, a)), ClassMeta(shape=(4, 16), dtype=torch.float32))
        m2 = eg.add(ENode("matmul", (x, b)), ClassMeta(shape=(4, 16), dtype=torch.float32))
        if double:
            b1 = _tensor_const(eg, "b1", (16,), unit if not with_bias else huge)
            b2 = _tensor_const(eg, "b2", (16,), unit if not with_bias else huge)
            br1 = eg.add(ENode("add", (m1, b1)), ClassMeta(shape=(4, 16), dtype=torch.float32))
            br2 = eg.add(ENode("add", (m2, b2)), ClassMeta(shape=(4, 16), dtype=torch.float32))
            eg.add(ENode("add", (br1, br2)), ClassMeta(shape=(4, 16), dtype=torch.float32))
        elif with_bias:
            bias = _tensor_const(eg, "bias", (16,), unit)
            affine = eg.add(ENode("add", (m1, bias)), ClassMeta(shape=(4, 16), dtype=torch.float32))
            eg.add(ENode("add", (affine, m2)), ClassMeta(shape=(4, 16), dtype=torch.float32))
        else:
            eg.add(ENode("add", (m1, m2)), ClassMeta(shape=(4, 16), dtype=torch.float32))
        return eg

    # A + B bound 4e38 exceeds float32 max: every merge flavour refuses.
    assert _apply(branch(huge, huge, False, False), "matmul_branch_merge") == []
    assert _apply(branch(huge, huge, True, False), "affine_branch_lora_merge") == []
    assert _apply(branch(huge, huge, False, True), "double_affine_branch_merge") == []
    # Bias-sum-only overflow (weights ordinary, b1 + b2 bound 4e38) refuses too.
    assert _apply(branch(small, small, True, True), "double_affine_branch_merge") == []
    # Boundary: A + B bound exactly at float32 max finite still merges.
    half_max = (1.7014117331925683e38, 1.7014117331925683e38, False)
    assert _apply(branch(half_max, half_max, False, False), "matmul_branch_merge") == [
        "matmul_branch_merge"
    ]
    # Ordinary bounded constants still merge in every flavour.
    assert _apply(branch(small, small, False, False), "matmul_branch_merge") == [
        "matmul_branch_merge"
    ]
    assert _apply(branch(small, small, True, False), "affine_branch_lora_merge") == [
        "affine_branch_lora_merge"
    ]
    assert _apply(branch(small, small, False, True), "double_affine_branch_merge") == [
        "double_affine_branch_merge"
    ]


def test_batched_matmul_associativity_both_directions() -> None:
    """MKT-1352: (X @ A) @ B <-> X @ (A @ B) with exactly equal batch prefixes
    on every operand (attention-style [B, H, ...] shapes)."""
    eg = EGraph()
    x = _leaf(eg, "x", (2, 3, 4, 8))
    a = _leaf(eg, "a", (2, 3, 8, 16), const=True)
    b = _leaf(eg, "b", (2, 3, 16, 32), const=True)
    inner = eg.add(
        ENode("matmul", (x, a)), ClassMeta(shape=(2, 3, 4, 16), dtype=torch.float32)
    )
    outer = eg.add(
        ENode("matmul", (inner, b)), ClassMeta(shape=(2, 3, 4, 32), dtype=torch.float32)
    )

    assert _apply(eg, "matmul_assoc_right") == ["matmul_assoc_right"]
    root = eg.classes[eg.find(outer)]
    reassoc = [
        node
        for node in root.nodes
        if node.op == "matmul" and eg.find(node.args[0]) == eg.find(x)
    ]
    assert reassoc
    yz_class = eg.classes[eg.find(reassoc[0].args[1])]
    assert yz_class.meta.shape == (2, 3, 8, 32)
    assert any(child.op == "matmul" for child in yz_class.nodes)

    eg2 = EGraph()
    x2 = _leaf(eg2, "x", (2, 3, 4, 8))
    a2 = _leaf(eg2, "a", (2, 3, 8, 16), const=True)
    b2 = _leaf(eg2, "b", (2, 3, 16, 32), const=True)
    inner2 = eg2.add(
        ENode("matmul", (a2, b2)), ClassMeta(shape=(2, 3, 8, 32), dtype=torch.float32)
    )
    outer2 = eg2.add(
        ENode("matmul", (x2, inner2)), ClassMeta(shape=(2, 3, 4, 32), dtype=torch.float32)
    )

    assert _apply(eg2, "matmul_assoc_left") == ["matmul_assoc_left"]
    root2 = eg2.classes[eg2.find(outer2)]
    reassoc2 = [
        node
        for node in root2.nodes
        if node.op == "matmul" and eg2.find(node.args[1]) == eg2.find(b2)
    ]
    assert reassoc2
    xy_class = eg2.classes[eg2.find(reassoc2[0].args[0])]
    assert xy_class.meta.shape == (2, 3, 4, 16)
    assert any(child.op == "matmul" for child in xy_class.nodes)


def test_affine_and_double_affine_branch_merges() -> None:
    eg = EGraph()
    x = _leaf(eg, "x", (4, 8))
    a = _leaf(eg, "a", (8, 16), const=True)
    b = _leaf(eg, "b", (8, 16), const=True)
    bias = _leaf(eg, "bias", (16,), const=True)
    mm1 = eg.add(ENode("matmul", (x, a)), ClassMeta(shape=(4, 16), dtype=torch.float32))
    affine = eg.add(ENode("add", (mm1, bias)), ClassMeta(shape=(4, 16), dtype=torch.float32))
    mm2 = eg.add(ENode("matmul", (x, b)), ClassMeta(shape=(4, 16), dtype=torch.float32))
    merged = eg.add(ENode("add", (affine, mm2)), ClassMeta(shape=(4, 16), dtype=torch.float32))

    assert _apply(eg, "affine_branch_lora_merge") == ["affine_branch_lora_merge"]
    root = eg.classes[eg.find(merged)]
    merged_nodes = [
        node
        for node in root.nodes
        if node.op == "add"
        and any(
            child.op == "matmul"
            and any(
                sub.op == "add" for sub in eg.classes[eg.find(child.args[1])].nodes
            )
            for child in eg.classes[eg.find(node.args[0])].nodes
        )
    ]
    assert merged_nodes
    assert eg.find(merged_nodes[0].args[1]) == eg.find(bias)

    # Two biased branches fold both the weights and the biases.
    eg2 = EGraph()
    x2 = _leaf(eg2, "x", (4, 8))
    a2 = _leaf(eg2, "a", (8, 16), const=True)
    b2 = _leaf(eg2, "b", (8, 16), const=True)
    bias1 = _leaf(eg2, "bias1", (16,), const=True)
    bias2 = _leaf(eg2, "bias2", (16,), const=True)
    m1 = eg2.add(ENode("matmul", (x2, a2)), ClassMeta(shape=(4, 16), dtype=torch.float32))
    br1 = eg2.add(ENode("add", (m1, bias1)), ClassMeta(shape=(4, 16), dtype=torch.float32))
    m2 = eg2.add(ENode("matmul", (x2, b2)), ClassMeta(shape=(4, 16), dtype=torch.float32))
    br2 = eg2.add(ENode("add", (m2, bias2)), ClassMeta(shape=(4, 16), dtype=torch.float32))
    out = eg2.add(ENode("add", (br1, br2)), ClassMeta(shape=(4, 16), dtype=torch.float32))

    assert _apply(eg2, "double_affine_branch_merge") == ["double_affine_branch_merge"]
    root2 = eg2.classes[eg2.find(out)]
    merged2 = [
        node
        for node in root2.nodes
        if node.op == "add"
        and any(child.op == "matmul" for child in eg2.classes[eg2.find(node.args[0])].nodes)
        and any(child.op == "add" for child in eg2.classes[eg2.find(node.args[1])].nodes)
    ]
    assert merged2
    mm_node = next(
        node
        for node in eg2.classes[eg2.find(merged2[0].args[0])].nodes
        if node.op == "matmul"
    )
    weight_sum = eg2.classes[eg2.find(mm_node.args[1])]
    assert any(node.op == "add" for node in weight_sum.nodes)


def test_transpose_involution_positive_and_negative_dims() -> None:
    for dims in ((1, 2), (-1, -2)):
        eg = EGraph()
        x = _leaf(eg, "x", (2, 3, 4))
        inner = eg.add(
            ENode("transpose", (x,), dims),
            ClassMeta(shape=(2, 4, 3), dtype=torch.float32),
        )
        outer = eg.add(
            ENode("transpose", (inner,), dims),
            ClassMeta(shape=(2, 3, 4), dtype=torch.float32),
        )
        assert _apply(eg, "transpose_involution") == ["transpose_involution"]
        assert eg.find(outer) == eg.find(x)


def test_add_const_associativity() -> None:
    eg = EGraph()
    x = _leaf(eg, "x", (4, 8))
    c1 = _tensor_const(eg, "c1", (), (1.0, 1.0, False))
    c2 = _tensor_const(eg, "c2", (), (2.0, 2.0, False))
    inner = eg.add(ENode("add", (x, c1)), ClassMeta(shape=(4, 8), dtype=torch.float32))
    outer = eg.add(ENode("add", (inner, c2)), ClassMeta(shape=(4, 8), dtype=torch.float32))

    assert _apply(eg, "add_const_assoc") == ["add_const_assoc"]
    root = eg.classes[eg.find(outer)]
    rewritten = [
        node for node in root.nodes if node.op == "add" and node.args[0] == eg.find(x)
    ]
    assert rewritten
    const_sum = eg.classes[eg.find(rewritten[0].args[1])]
    assert any(node.op == "add" for node in const_sum.nodes)


def test_add_const_assoc_rejects_non_broadcastable_constants() -> None:
    eg = EGraph()
    x = _leaf(eg, "x", (4, 8))
    c1 = _leaf(eg, "c1", (4, 1), const=True)
    c2 = _leaf(eg, "c2", (3, 1), const=True)
    inner = eg.add(ENode("add", (x, c1)), ClassMeta(shape=(4, 8), dtype=torch.float32))
    eg.add(ENode("add", (inner, c2)), ClassMeta(shape=(4, 8), dtype=torch.float32))
    assert _apply(eg, "add_const_assoc") == []


def test_add_const_assoc_refuses_overflowing_sum() -> None:
    # (x + 2e38) + 2e38 is finite for x = -1e38 in float32, but the
    # precomputed 2e38 + 2e38 = 4e38 overflows float32 to inf.
    eg = EGraph()
    outer, x = _add_chain(eg, 2e38, 2e38, torch.float32, torch.float32)
    assert _apply(eg, "add_const_assoc") == []
    assert _rewritten(eg, outer, x, "add") == []


def test_add_const_assoc_refuses_nonfinite_float64_sum() -> None:
    eg = EGraph()
    outer, x = _add_chain(eg, 1e308, 1e308, torch.float64, torch.float64)
    assert _apply(eg, "add_const_assoc") == []
    assert _rewritten(eg, outer, x, "add") == []


def test_add_const_assoc_uses_constant_dtype_when_outer_dtype_unknown() -> None:
    eg = EGraph()
    outer, x = _add_chain(eg, 2e38, 2e38, torch.float32, None)
    assert _apply(eg, "add_const_assoc") == []
    assert _rewritten(eg, outer, x, "add") == []


def test_add_const_assoc_fires_for_ordinary_scalar_constants() -> None:
    eg = EGraph()
    outer, x = _add_chain(eg, 2.0, 3.0, torch.float32, torch.float32)
    assert _apply(eg, "add_const_assoc") == ["add_const_assoc"]
    rewritten = _rewritten(eg, outer, x, "add")
    assert rewritten
    const_sum = eg.classes[eg.find(rewritten[0].args[1])]
    assert any(node.op == "add" for node in const_sum.nodes)

    eg2 = EGraph()
    outer2, x2 = _add_chain(eg2, 2.0, 3.0, None, None)
    assert _apply(eg2, "add_const_assoc") == ["add_const_assoc"]
    assert _rewritten(eg2, outer2, x2, "add")


def _typed_leaf(
    eg: EGraph,
    name: str,
    shape: tuple[int, ...],
    dtype: object,
    const: bool = False,
    scalar_val: float | None = None,
) -> int:
    return eg.add(
        ENode("leaf", (), (name,)),
        ClassMeta(shape=shape, dtype=dtype, is_const=const, scalar_val=scalar_val)
    )


def _cancel_pair(
    eg: EGraph,
    *,
    dtype: object,
    inner_op: str,
    outer_op: str,
    y: int,
    z: int,
    x_shape: tuple[int, ...] = (4, 8),
    out_shape: tuple[int, ...] = (4, 8),
    x_dtype: object = None,
    inner_dtype: object = None,
    outer_dtype: object = None,
) -> tuple[int, int]:
    x = _typed_leaf(eg, "x", x_shape, dtype if x_dtype is None else x_dtype)
    inner = eg.add(
        ENode(inner_op, (x, y)),
        ClassMeta(shape=out_shape, dtype=dtype if inner_dtype is None else inner_dtype)
    )
    outer = eg.add(
        ENode(outer_op, (inner, z)),
        ClassMeta(shape=out_shape, dtype=dtype if outer_dtype is None else outer_dtype)
    )
    return x, outer


def test_const_cancel_integer_dtype_fires_both_orders() -> None:
    # (x + c) - c -> x and (x - c) + c -> x are exact in integer arithmetic:
    # addition/subtraction form the ring Z/2^n, so the pair cancels for every
    # input, including values that wrap around the dtype range.
    for inner_op, outer_op, rule in (
        ("add", "sub", "add_const_cancel"),
        ("sub", "add", "sub_const_cancel"),
    ):
        eg = EGraph()
        c = _scalar(eg, 3.0)
        x, outer = _cancel_pair(
            eg, dtype=torch.int64, inner_op=inner_op, outer_op=outer_op, y=c, z=c
        )
        assert _apply(eg, rule) == [rule]
        assert eg.find(outer) == eg.find(x)


def test_const_cancel_integer_equal_scalar_consts_and_tensor_const() -> None:
    # Two distinct constant classes carrying the same integer scalar cancel.
    eg = EGraph()
    c1 = _typed_leaf(eg, "c1", (), torch.int64, const=True, scalar_val=3.0)
    c2 = _typed_leaf(eg, "c2", (), torch.int64, const=True, scalar_val=3.0)
    x, outer = _cancel_pair(eg, dtype=torch.int64, inner_op="add", outer_op="sub", y=c1, z=c2)
    assert _apply(eg, "add_const_cancel") == ["add_const_cancel"]
    assert eg.find(outer) == eg.find(x)

    # The same tensor-valued constant class on both sides cancels without a
    # scalar value: identity of the class is identity of the values.
    eg = EGraph()
    bias = _typed_leaf(eg, "bias", (8,), torch.int32, const=True)
    x, outer = _cancel_pair(
        eg, dtype=torch.int32, inner_op="sub", outer_op="add", y=bias, z=bias
    )
    assert _apply(eg, "sub_const_cancel") == ["sub_const_cancel"]
    assert eg.find(outer) == eg.find(x)


def test_const_cancel_float_boundary_is_measured_and_refused() -> None:
    # Boundary pin (MKT-237): (x + c) - c == x is NOT bit-exact in binary
    # floating point for any nonzero c, because fl(x + c) discards low
    # mantissa bits of x that fl(... - c) cannot restore. Measured on the
    # runtime: in float32, x = -(1 - 2^-23) with c = 3 gives x + c == 2.0
    # (half-ulp tie to even) and (x + c) - c == -1.0 != x; x = 1 + 2^-23
    # with c = 4 gives (x + c) - c == 1.0 != x. The float pair must therefore
    # stay unfolded; only the proven-exact integer subset cancels.
    x3 = torch.tensor(-0.9999998807907104, dtype=torch.float32)
    assert ((x3 + 3.0) - 3.0).item() == -1.0
    assert ((x3 + 3.0) - 3.0).item() != x3.item()
    x4 = torch.tensor(1.0000001192092896, dtype=torch.float32)
    assert ((x4 + 4.0) - 4.0).item() == 1.0
    assert ((x4 + 4.0) - 4.0).item() != x4.item()

    for inner_op, outer_op, rule in (
        ("add", "sub", "add_const_cancel"),
        ("sub", "add", "sub_const_cancel"),
    ):
        eg = EGraph()
        c = _scalar(eg, 3.0)
        x, outer = _cancel_pair(
            eg, dtype=torch.float32, inner_op=inner_op, outer_op=outer_op, y=c, z=c
        )
        assert _apply(eg, rule) == []
        assert eg.find(outer) != eg.find(x)


def test_const_cancel_rejects_mismatched_nonconst_shape_and_unknown_dtype() -> None:
    # Different constants do not cancel.
    eg = EGraph()
    x, outer = _cancel_pair(
        eg,
        dtype=torch.int64,
        inner_op="add",
        outer_op="sub",
        y=_scalar(eg, 3.0),
        z=_scalar(eg, 4.0),
    )
    assert _apply(eg, "add_const_cancel") == []
    assert eg.find(outer) != eg.find(x)

    # A runtime (non-constant) operand pair is outside the constant rule.
    eg = EGraph()
    w = _typed_leaf(eg, "w", (), torch.int64)
    x, outer = _cancel_pair(
        eg, dtype=torch.int64, inner_op="add", outer_op="sub", y=w, z=w
    )
    assert _apply(eg, "add_const_cancel") == []
    assert eg.find(outer) != eg.find(x)

    # Broadcasting the constant changes the result shape away from x's, so
    # returning x would change the graph's output shape.
    eg = EGraph()
    bias = _typed_leaf(eg, "bias", (1, 8), torch.int64, const=True)
    x, outer = _cancel_pair(
        eg,
        dtype=torch.int64,
        inner_op="add",
        outer_op="sub",
        y=bias,
        z=bias,
        x_shape=(4, 1),
        out_shape=(4, 8),
    )
    assert _apply(eg, "add_const_cancel") == []
    assert eg.find(outer) != eg.find(x)

    # Unknown dtype on both the result and x: exactness cannot be proven.
    eg = EGraph()
    c = _scalar(eg, 3.0)
    x, outer = _cancel_pair(
        eg, dtype=None, inner_op="add", outer_op="sub", y=c, z=c, x_dtype=None
    )
    assert _apply(eg, "add_const_cancel") == []
    assert eg.find(outer) != eg.find(x)

    # Unknown result (outer) dtype: the outer ring is not established, so
    # exactness cannot be proven even when x and the inner op are int64.
    # There is no fallback to x's dtype (round-1 review: inner-ring ==
    # outer-ring must both be known).
    eg = EGraph()
    c = _scalar(eg, 3.0)
    x = _typed_leaf(eg, "x", (4, 8), torch.int64)
    inner = eg.add(ENode("add", (x, c)), ClassMeta(shape=(4, 8), dtype=torch.int64))
    outer = eg.add(ENode("sub", (inner, c)), ClassMeta(shape=(4, 8)))
    assert _apply(eg, "add_const_cancel") == []
    assert eg.find(outer) != eg.find(x)


def test_const_cancel_rejects_noninteger_and_unrepresentable_scalars() -> None:
    # Equal but non-integer scalar constants are not proven exact once the
    # computation dtype's cast of the literal is involved.
    eg = EGraph()
    c1 = _typed_leaf(eg, "c1", (), torch.int64, const=True, scalar_val=3.5)
    c2 = _typed_leaf(eg, "c2", (), torch.int64, const=True, scalar_val=3.5)
    x, outer = _cancel_pair(eg, dtype=torch.int64, inner_op="add", outer_op="sub", y=c1, z=c2)
    assert _apply(eg, "add_const_cancel") == []
    assert eg.find(outer) != eg.find(x)

    # Integer scalars beyond 2^53 are not exactly represented by the float
    # scalar_val, so float equality cannot prove the constants equal.
    eg = EGraph()
    big = float(2**54)
    c1 = _typed_leaf(eg, "c1", (), torch.int64, const=True, scalar_val=big)
    c2 = _typed_leaf(eg, "c2", (), torch.int64, const=True, scalar_val=big)
    x, outer = _cancel_pair(eg, dtype=torch.int64, inner_op="add", outer_op="sub", y=c1, z=c2)
    assert _apply(eg, "add_const_cancel") == []
    assert eg.find(outer) != eg.find(x)

    # Distinct tensor constants without scalar values cannot be proven equal.
    eg = EGraph()
    b1 = _typed_leaf(eg, "b1", (8,), torch.int64, const=True)
    b2 = _typed_leaf(eg, "b2", (8,), torch.int64, const=True)
    x, outer = _cancel_pair(eg, dtype=torch.int64, inner_op="sub", outer_op="add", y=b1, z=b2)
    assert _apply(eg, "sub_const_cancel") == []
    assert eg.find(outer) != eg.find(x)


def test_const_cancel_mixed_width_rings_refused_both_orders() -> None:
    # Round-1 blocking: the guard must establish inner-ring == outer-ring.
    # Distinct constants of different widths break the fold: measured on the
    # runtime, x=100 (int8) + 100 (int8) wraps to -56, and -56 - 100 (int64)
    # is -156, not 100. Both constants are const with equal scalar_val 100
    # and the result dtype is int64, so a result-only dtype check fires and
    # corrupts the value.
    x_val = torch.tensor(100, dtype=torch.int8)
    inner_val = x_val + torch.tensor(100, dtype=torch.int8)
    assert inner_val.item() == -56
    assert (inner_val - torch.tensor(100, dtype=torch.int64)).item() == -156

    # int8 inner ring, int64 outer ring: (x + c8) - c64 must refuse.
    eg = EGraph()
    c1 = _typed_leaf(eg, "c1", (), torch.int8, const=True, scalar_val=100.0)
    c2 = _typed_leaf(eg, "c2", (), torch.int64, const=True, scalar_val=100.0)
    x, outer = _cancel_pair(
        eg,
        dtype=torch.int64,
        inner_op="add",
        outer_op="sub",
        y=c1,
        z=c2,
        x_dtype=torch.int8,
        inner_dtype=torch.int8,
        outer_dtype=torch.int64,
    )
    assert _apply(eg, "add_const_cancel") == []
    assert eg.find(outer) != eg.find(x)

    # Mirror order: int64 inner ring, int8 outer ring: (x - c64) + c8 refuses.
    eg = EGraph()
    c1 = _typed_leaf(eg, "c1", (), torch.int64, const=True, scalar_val=100.0)
    c2 = _typed_leaf(eg, "c2", (), torch.int8, const=True, scalar_val=100.0)
    x, outer = _cancel_pair(
        eg,
        dtype=torch.int8,
        inner_op="sub",
        outer_op="add",
        y=c1,
        z=c2,
        x_dtype=torch.int64,
        inner_dtype=torch.int64,
        outer_dtype=torch.int8,
    )
    assert _apply(eg, "sub_const_cancel") == []
    assert eg.find(outer) != eg.find(x)


def test_const_cancel_bool_and_empty_dtype_refused() -> None:
    # Bool is not in the integer whitelist: add/sub on bool is not Z/2^n
    # arithmetic, so the pair must refuse in both orders.
    for inner_op, outer_op, rule in (
        ("add", "sub", "add_const_cancel"),
        ("sub", "add", "sub_const_cancel"),
    ):
        eg = EGraph()
        c = _scalar(eg, 1.0)
        x, outer = _cancel_pair(
            eg, dtype=torch.bool, inner_op=inner_op, outer_op=outer_op, y=c, z=c
        )
        assert _apply(eg, rule) == []
        assert eg.find(outer) != eg.find(x)

    # Empty-string dtype counts as missing in both engines: an empty outer
    # dtype refuses, and so does an empty inner dtype, even with int64 x.
    eg = EGraph()
    c = _scalar(eg, 3.0)
    x, outer = _cancel_pair(
        eg, dtype="", inner_op="add", outer_op="sub", y=c, z=c, x_dtype=torch.int64,
        inner_dtype=torch.int64, outer_dtype="",
    )
    assert _apply(eg, "add_const_cancel") == []
    assert eg.find(outer) != eg.find(x)

    eg = EGraph()
    c = _scalar(eg, 3.0)
    x, outer = _cancel_pair(
        eg, dtype=torch.int64, inner_op="add", outer_op="sub", y=c, z=c,
        inner_dtype="", outer_dtype=torch.int64,
    )
    assert _apply(eg, "add_const_cancel") == []
    assert eg.find(outer) != eg.find(x)


def test_const_cancel_inner_lookup_miss_refused() -> None:
    # Direct apply with a substitution that does not match the outer node:
    # the inner-ring lookup must miss and refuse rather than guess a dtype.
    eg = EGraph()
    c1 = _scalar(eg, 3.0)
    c2 = _scalar(eg, 3.0)
    other = _scalar(eg, 999.0)
    x, outer = _cancel_pair(
        eg, dtype=torch.int64, inner_op="add", outer_op="sub", y=c1, z=c2
    )
    rule = _rule("add_const_cancel")
    # z is not the outer node's second operand: outer scan finds nothing.
    assert rule.apply_fn(eg, outer, {"x": x, "y": c1, "z": other}) is None
    # z matches, but x is not the inner node's first operand: inner scan misses.
    wrong_x = _typed_leaf(eg, "wrong", (4, 8), torch.int64)
    assert rule.apply_fn(eg, outer, {"x": wrong_x, "y": c1, "z": c2}) is None


def test_metadata_merge_fills_missing_fields() -> None:
    meta = ClassMeta()
    meta.merge_from(ClassMeta(shape=(4, 8), dtype=torch.float32, is_const=True, scalar_val=2.0))
    assert meta.shape == (4, 8)
    assert meta.dtype is torch.float32
    assert meta.is_const is True
    assert meta.scalar_val == 2.0

    # Existing non-None fields win over later merges.
    meta.merge_from(ClassMeta(shape=(1,), dtype=torch.float64, is_const=False, scalar_val=9.0))
    assert meta.shape == (4, 8)
    assert meta.dtype is torch.float32
    assert meta.scalar_val == 2.0


def test_add_existing_node_merges_metadata() -> None:
    eg = EGraph()
    node = ENode("leaf", (), ("x",))
    first = eg.add(node, ClassMeta(shape=None))
    second = eg.add(node, ClassMeta(shape=(4, 8), dtype=torch.float32))
    assert first == second
    assert eg.classes[first].meta.shape == (4, 8)


def test_saturate_respects_node_limit() -> None:
    eg = EGraph()
    x = _leaf(eg, "x", (4, 8))
    c = _scalar(eg, 2.0)
    eg.add(ENode("div", (x, c)), ClassMeta(shape=(4, 8), dtype=torch.float32))

    # A one-node budget stops equational rewriting immediately.
    triggered = eg.saturate(build_standard_rules(), max_iterations=4, node_limit=1)
    assert triggered == []


def test_rule_metadata_is_snapshotted_at_rule_entry() -> None:
    """A rule never observes metadata merged by its own ``add`` calls."""
    eg = EGraph()
    x = _leaf(eg, "x", (4, 8))
    one = eg.add(
        ENode("scalar", (), (1.0,)),
        ClassMeta(
            shape=(),
            dtype=torch.float32,
            is_const=True,
            scalar_val=None,
            const_bounds=(1.0, 1.0, False),
        ),
    )
    eg.add(ENode("div", (x, one)), ClassMeta(shape=(4, 8), dtype=torch.float32))
    rule = {r.name: r for r in build_standard_rules()}["div_const_to_mul_recip"]
    (cid, subst), = eg.ematch(rule.lhs)
    result = rule.apply_fn(eg, cid, subst)
    assert result is not None

    # Adding scalar(1.0) hashconsed onto `one` and merged its scalar value...
    assert eg.classes[eg.find(one)].meta.scalar_val == 1.0
    # ...but the reciprocal was computed from the entry snapshot.
    mul_node = next(node for node in eg.classes[eg.find(result)].nodes if node.op == "mul")
    recip = eg.classes[eg.find(mul_node.args[1])]
    assert recip.meta.scalar_val is None


def test_transpose_involution_rejects_mismatched_unknown_shape_axes() -> None:
    """Without a known rank, distinct axis pairs cannot be proven involutions."""
    eg = EGraph()
    base = eg.add(ENode("leaf", (), ("base",)), ClassMeta(shape=None))
    inner = eg.add(ENode("transpose", (base,), (0, 2)), ClassMeta(shape=None))
    eg.add(ENode("transpose", (inner,), (1, 3)), ClassMeta(shape=None))
    assert _apply(eg, "transpose_involution") == []


def test_matmul_assoc_left_rejects_incompatible_known_shapes() -> None:
    eg = EGraph()
    x = _leaf(eg, "x", (4, 8))
    y = _leaf(eg, "y", (9, 16))
    z = _leaf(eg, "z", (16, 32))
    inner = eg.add(ENode("matmul", (y, z)), ClassMeta(shape=(9, 32), dtype=torch.float32))
    eg.add(ENode("matmul", (x, inner)), ClassMeta(shape=(4, 32), dtype=torch.float32))
    assert _apply(eg, "matmul_assoc_left") == []


def test_malformed_permute_attributes_raise_in_the_reference_engine() -> None:
    """The documented divergence: Python raises, the native rule skips.

    ``permute_composition`` indexes ``outer.attrs[0]`` in the reference engine,
    so a ``permute`` e-node without attributes raises ``IndexError``. The Rust
    port validates the attribute and skips the node instead (pinned by
    ``crates/markat-egraph/tests/engine.rs``).
    """
    eg = EGraph()
    x = _leaf(eg, "x", (2, 3))
    inner = eg.add(
        ENode("permute", (x,), ((1, 0),)),
        ClassMeta(shape=(3, 2), dtype=torch.float32),
    )
    eg.add(
        ENode("permute", (inner,), ()),
        ClassMeta(shape=(3, 2), dtype=torch.float32),
    )

    with pytest.raises(IndexError):
        _apply(eg, "permute_composition")


# -- MKT-1302: identity rules must not drop dtype promotion -------------------
#
# Measured on the torch runtime: an int32 tensor combined with a float
# constant promotes to float32 (``x + 0.0``, ``x * 1.0``, ``x / 1`` all yield
# float32), while a Python int constant does not (``x + 0`` stays int32) and
# a Python float constant does not promote float64 (``x64 + 0.0`` stays
# float64). The lifter stamps Python scalars as float32 constants but stamps
# each operation result with the propagated result dtype, so the guard is
# result-dtype == tensor-dtype (both known), never a recomputation from the
# constant's stamped dtype.

# MKT-1306: add only fires for a -0.0 addend (+0.0 would flip a -0.0
# input's sign). The +0.0 refusal itself is pinned in the signed-zero
# equivalence tests; these dtype-focused cases use the fireable spelling.
_IDENTITY_CASES = (
    ("add_zero_right", "add", -0.0, False),
    ("add_zero_left", "add", -0.0, True),
    ("sub_zero", "sub", 0.0, False),
    ("mul_one_right", "mul", 1.0, False),
    ("mul_one_left", "mul", 1.0, True),
    ("div_one", "div", 1.0, False),
)


def _identity_graph(
    eg: EGraph,
    op: str,
    const_value: float,
    const_left: bool,
    *,
    x_dtype: object,
    result_dtype: object,
    const_dtype: object = torch.float32,
    const_shape: tuple[int, ...] = (),
    result_shape: tuple[int, ...] = (4, 8),
) -> tuple[int, int]:
    x = _typed_leaf(eg, "x", (4, 8), x_dtype)
    c = _typed_leaf(
        eg, "c", const_shape, const_dtype, const=True, scalar_val=const_value
    )
    args = (c, x) if const_left else (x, c)
    result = eg.add(
        ENode(op, args), ClassMeta(shape=result_shape, dtype=result_dtype)
    )
    return x, result


def test_identity_promotion_ground_truth_on_torch_runtime() -> None:
    xi = torch.zeros(4, 8, dtype=torch.int32)
    assert (xi + 0.0).dtype == torch.float32
    assert (0.0 + xi).dtype == torch.float32
    assert (xi - 0.0).dtype == torch.float32
    assert (xi * 1.0).dtype == torch.float32
    assert (1.0 * xi).dtype == torch.float32
    assert (xi / 1).dtype == torch.float32
    assert (xi + 0).dtype == torch.int32
    assert (xi * 1).dtype == torch.int32
    xf = torch.zeros(4, 8, dtype=torch.float32)
    assert (xf + 0.0).dtype == torch.float32
    assert (xf / 1).dtype == torch.float32
    xd = torch.zeros(4, 8, dtype=torch.float64)
    assert (xd + 0.0).dtype == torch.float64
    assert (xd / 1.0).dtype == torch.float64


@pytest.mark.parametrize(
    "rule,op,const_value,const_left", _IDENTITY_CASES
)
def test_identity_rules_refuse_dtype_promotion(
    rule: str, op: str, const_value: float, const_left: bool
) -> None:
    # int32 tensor + float32 constant promotes the result to float32:
    # eliding the operation would silently drop that promotion.
    eg = EGraph()
    x, result = _identity_graph(
        eg,
        op,
        const_value,
        const_left,
        x_dtype=torch.int32,
        result_dtype=torch.float32,
    )
    assert _apply(eg, rule) == []
    assert eg.find(result) != eg.find(x)


@pytest.mark.parametrize(
    "rule,op,const_value,const_left", _IDENTITY_CASES
)
def test_identity_rules_fire_on_matching_float_dtype(
    rule: str, op: str, const_value: float, const_left: bool
) -> None:
    eg = EGraph()
    x, result = _identity_graph(
        eg,
        op,
        const_value,
        const_left,
        x_dtype=torch.float32,
        result_dtype=torch.float32,
    )
    assert _apply(eg, rule) == [rule]
    assert eg.find(result) == eg.find(x)


@pytest.mark.parametrize(
    "rule,op,const_value,const_left,x_dtype",
    [
        # -0.0 addend spellings: the only zero-addend the MKT-1306 sign
        # guard lets fire; dtype preservation is the subject of this test.
        ("add_zero_right", "add", -0.0, False, torch.int32),
        ("add_zero_left", "add", -0.0, True, torch.int32),
        ("sub_zero", "sub", 0.0, False, torch.int32),
        ("mul_one_right", "mul", 1.0, False, torch.int32),
        ("mul_one_left", "mul", 1.0, True, torch.int32),
        ("add_zero_right", "add", -0.0, False, torch.float64),
        ("add_zero_left", "add", -0.0, True, torch.float64),
        ("sub_zero", "sub", 0.0, False, torch.float64),
        ("mul_one_right", "mul", 1.0, False, torch.float64),
        ("mul_one_left", "mul", 1.0, True, torch.float64),
        ("div_one", "div", 1.0, False, torch.float64),
    ],
)
def test_identity_rules_fire_when_result_dtype_matches_tensor(
    rule: str, op: str, const_value: float, const_left: bool, x_dtype: object
) -> None:
    # The constant keeps the float32 stamp the lifter gives every Python
    # scalar, but the propagated result dtype equals the tensor dtype
    # (int32 + Python int 0, float64 + Python float 0.0), so the fold is
    # dtype-preserving and must still fire.
    eg = EGraph()
    x, result = _identity_graph(
        eg,
        op,
        const_value,
        const_left,
        x_dtype=x_dtype,
        result_dtype=x_dtype,
    )
    assert _apply(eg, rule) == [rule]
    assert eg.find(result) == eg.find(x)


@pytest.mark.parametrize(
    "rule,op,const_value,const_left", _IDENTITY_CASES
)
def test_identity_rules_refuse_unknown_dtypes(
    rule: str, op: str, const_value: float, const_left: bool
) -> None:
    # Unknown (missing/empty) dtype on either side: dtype preservation
    # cannot be proven, so every identity rule refuses.
    for x_dtype, result_dtype in (
        (torch.int32, None),
        (None, torch.float32),
        (None, None),
        ("", ""),
    ):
        eg = EGraph()
        x, result = _identity_graph(
            eg,
            op,
            const_value,
            const_left,
            x_dtype=x_dtype,
            result_dtype=result_dtype,
        )
        assert _apply(eg, rule) == []
        assert eg.find(result) != eg.find(x)


@pytest.mark.parametrize(
    "rule,op,const_value,const_left", _IDENTITY_CASES
)
def test_identity_rules_refuse_result_shape_mismatch(
    rule: str, op: str, const_value: float, const_left: bool
) -> None:
    eg = EGraph()
    x, result = _identity_graph(
        eg,
        op,
        const_value,
        const_left,
        x_dtype=torch.float32,
        result_dtype=torch.float32,
        result_shape=(8, 4),
    )
    assert _apply(eg, rule) == []
    assert eg.find(result) != eg.find(x)


def test_identity_rules_refuse_bool_plus_int_promotion() -> None:
    # Reviewer add (MKT-1302 round 2): bool tensor + int constant promotes
    # to int64 on torch, so add_zero must refuse for a bool operand.
    assert (
        torch.tensor([True]) + torch.tensor(0, dtype=torch.int64)
    ).dtype == torch.int64
    assert (torch.tensor([True]) + 0).dtype == torch.int64
    for const_dtype in (torch.int64, torch.float32):
        eg = EGraph()
        x, result = _identity_graph(
            eg,
            "add",
            0.0,
            False,
            x_dtype=torch.bool,
            result_dtype=torch.int64,
            const_dtype=const_dtype,
        )
        assert _apply(eg, "add_zero_right") == []
        assert eg.find(result) != eg.find(x)


def test_identity_rules_refuse_float16_full_shape_float32_const() -> None:
    # Reviewer add (MKT-1302 round 2): a full-shape float32 tensor constant
    # is not a weak scalar: float16 + float32 promotes to float32.
    assert (
        torch.zeros(4, 8, dtype=torch.float16)
        + torch.zeros(4, 8, dtype=torch.float32)
    ).dtype == torch.float32
    eg = EGraph()
    x, result = _identity_graph(
        eg,
        "add",
        0.0,
        False,
        x_dtype=torch.float16,
        result_dtype=torch.float32,
        const_shape=(4, 8),
    )
    assert _apply(eg, "add_zero_right") == []
    assert eg.find(result) != eg.find(x)


def test_lifted_node_dtype_preference_order() -> None:
    # MKT-1302 round 2: the lifter trusts exact export metadata over
    # markat_dtype, and a missing dtype stays unknown (never the
    # float32 fabrication extract_node_shape_dtype applies for costing).
    import types

    import torch.fx as fx

    from markat.egraph.pass_runner import _lifted_node_dtype

    graph = fx.Graph()
    exact_meta = graph.placeholder("exact_meta")
    exact_meta.meta["tensor_meta"] = types.SimpleNamespace(
        dtype=torch.int64, shape=(2, 2)
    )
    tuple_meta = graph.placeholder("tuple_meta")
    tuple_meta.meta["tensor_meta"] = (
        types.SimpleNamespace(dtype=torch.uint8, shape=(2, 2)),
    )
    val_node = graph.placeholder("val_node")
    val_node.meta["val"] = torch.zeros(2, dtype=torch.int32)
    val_node.meta["markat_dtype"] = torch.float32
    marked = graph.placeholder("marked")
    marked.meta["markat_dtype"] = torch.float64
    unknown = graph.placeholder("unknown")
    graph.output((exact_meta, tuple_meta, val_node, marked, unknown))

    assert _lifted_node_dtype(exact_meta) is torch.int64
    assert _lifted_node_dtype(tuple_meta) is torch.uint8
    assert _lifted_node_dtype(val_node) is torch.int32
    assert _lifted_node_dtype(marked) is torch.float64
    assert _lifted_node_dtype(unknown) is None


def _sub_self_graph(
    eg: EGraph, *, x_dtype: object, result_dtype: object
) -> tuple[int, int]:
    x = _typed_leaf(eg, "x", (), x_dtype, scalar_val=2.0)
    result = eg.add(
        ENode("sub", (x, x)), ClassMeta(shape=(), dtype=result_dtype)
    )
    return x, result


@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.float32, torch.float64]
)
def test_sub_self_fires_for_float_scalars(dtype: object) -> None:
    # sub_self emits a Python float 0.0 scalar; for a floating operand that
    # weak scalar cannot promote the result dtype downstream.
    eg = EGraph()
    _, result = _sub_self_graph(eg, x_dtype=dtype, result_dtype=dtype)
    assert _apply(eg, "sub_self") == ["sub_self"]
    root = eg.classes[eg.find(result)]
    assert any(node.op == "scalar" for node in root.nodes)
    assert root.meta.scalar_val == 0.0
    assert str(root.meta.dtype).endswith(str(dtype)[len("torch.") :])


@pytest.mark.parametrize(
    "dtype", [torch.int32, torch.int64, torch.uint8, torch.bool]
)
def test_sub_self_refuses_for_non_float_scalars(dtype: object) -> None:
    # Measured downstream leak: (s - s) * t with int32 scalars simplified
    # to ``0.0 * t`` (float32) in markat vs int32 in torch, because the
    # emitted Python float promotes an integral operand.
    eg = EGraph()
    x, result = _sub_self_graph(eg, x_dtype=dtype, result_dtype=dtype)
    assert _apply(eg, "sub_self") == []
    assert eg.find(result) != eg.find(x)
    assert not any(
        node.op == "scalar" for node in eg.classes[eg.find(result)].nodes
    )


def test_sub_self_refuses_unknown_and_mismatched_dtypes() -> None:
    for x_dtype, result_dtype in (
        (torch.float32, None),
        (None, torch.float32),
        (None, None),
        (torch.float32, torch.float64),
        ("", ""),
    ):
        eg = EGraph()
        x, result = _sub_self_graph(
            eg, x_dtype=x_dtype, result_dtype=result_dtype
        )
        assert _apply(eg, "sub_self") == []
        assert eg.find(result) != eg.find(x)
