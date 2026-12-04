"""Direct unit tests for the tensor E-Graph rewrite rules and metadata helpers."""

from __future__ import annotations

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
