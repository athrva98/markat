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
    scale = _leaf(eg, "scale", (8,), const=True)
    weight = _leaf(eg, "w", (8, 16), const=True)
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


def test_scalar_scale_absorption_into_matmul() -> None:
    eg = EGraph()
    x = _leaf(eg, "x", (4, 8))
    scale = _scalar(eg, 2.0)
    weight = _leaf(eg, "w", (8, 16), const=True)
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
    c1 = _leaf(eg, "c1", (), const=True)
    c2 = _leaf(eg, "c2", (), const=True)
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
        ClassMeta(shape=(), dtype=torch.float32, is_const=True, scalar_val=None),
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
