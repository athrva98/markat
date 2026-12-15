# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Epilogue-fusion-aware extraction costing (MKT-1382).

The standard cost model priced every e-node additively, so a producer whose
output the runtime fuses into its consumer's epilogue (``MatMul + Bias ->
Gemm``, ``Conv + Bias + ReLU``) was charged a full intermediate DRAM write
plus read even when the target execution provider never materialises it,
and a layout materialisation feeding a contraction was charged at the
generic view rate on every target.

The epilogue-aware pricing folds a pairwise term into the consumer e-node
cost (the exact reformulation of the pairwise objective when eligibility is
a class-edge property): when the consumer's child class has only fusible
producer candidates and exactly one consumer owner class, the intermediate
traffic copies declared by the target profile are rebated from the consumer
cost; when a contraction's child class has only layout-materialiser
candidates, the profile's reformat copies are charged on the contraction.
All terms are deterministic work units from profile data (MKT-107).

These tests build the failing-first graphs: additive costing extracts the
unfused form, epilogue-aware costing extracts the fused form, with exact
cost arithmetic pinned. No timing assertions (MKT-217).
"""

from __future__ import annotations

from typing import Any

import torch

from markat.backends.profiles import QDQDialect, TargetBackendProfile, resolve_profile
from markat.egraph import _rs_bridge
from markat.egraph.core import ClassMeta, ENode
from markat.egraph.pass_runner import _make_enode_cost_fn

HAVE_RS = _rs_bridge.rust_extension_available()
if _rs_bridge.require_rust_extension() and not HAVE_RS:
    raise RuntimeError(
        "MARKAT_REQUIRE_RS is set but markat._egraph_rs is not importable: the "
        "epilogue-cost tests need the Rust engine. Install the built wheel or "
        "unset MARKAT_REQUIRE_RS."
    )

_WS = 1e-9
_TIE = 1e-5


def _engine() -> Any:
    if not HAVE_RS:
        raise RuntimeError("the Rust engine was requested but is not installed")
    return _rs_bridge.EGraphEngine()


def _leaf(eg: Any, name: str, shape: tuple[int, ...], const: bool = False) -> int:
    return eg.add(
        ENode("leaf", (), (name,)),
        ClassMeta(shape=shape, dtype=torch.float32, is_const=const),
    )


def _add(eg: Any, enode: ENode, shape: tuple[int, ...]) -> int:
    return eg.add(enode, ClassMeta(shape=shape, dtype=torch.float32))


def _root_op(eg: Any, fn: Any, root: int) -> str:
    entries = eg.extract_best(fn, roots=[root])
    return entries[eg.find(root)][1].op


def _selection_ops(eg: Any, fn: Any, root: int) -> dict[int, str]:
    entries = eg.extract_best(fn, roots=[root])
    return {cid: enode.op for cid, (_cost, enode) in entries.items()}


def _stripped(fn: Any) -> Any:
    fn.__dict__.pop("_markat_cost_params", None)
    return fn


# ---------------------------------------------------------------------------
# Rebate flip: relu(matmul(x, W)) vs matmul(relu(x), W)
# ---------------------------------------------------------------------------


def _rebate_fixture() -> tuple[Any, int, ENode, ENode]:
    eg = _engine()
    x = _leaf(eg, "x", (4, 8))
    w = _leaf(eg, "w", (8, 16))
    p = _add(eg, ENode("matmul", (x, w)), (4, 16))
    s = _add(eg, ENode("relu", (x,)), (4, 8))
    relu_p = ENode("relu", (p,))
    matmul_s = ENode("matmul", (s, w))
    root_a = eg.add(relu_p, ClassMeta(shape=(4, 16), dtype=torch.float32))
    root_b = eg.add(matmul_s, ClassMeta(shape=(4, 16), dtype=torch.float32))
    root = eg.merge(root_a, root_b)
    eg.rebuild()
    return eg, eg.find(root), relu_p, matmul_s


def test_epilogue_rebate_flips_extraction_to_fused_form() -> None:
    eg, root, relu_p, _matmul_s = _rebate_fixture()
    legacy = _make_enode_cost_fn(_roofline(), {})
    generic = _make_enode_cost_fn(_roofline(), {}, target_profile=resolve_profile(None))

    # Exact arithmetic for the relu(matmul) candidate, legacy vs rebated.
    # relu: flops = 64, mem = 2 * 64 * 4 = 512. Rebate: 2 copies * 64 * 4.
    legacy_cost = (64.0 + 512.0) * _WS + _TIE
    rebated_cost = (64.0 + (512.0 - 2.0 * 64.0 * 4.0)) * _WS + _TIE
    assert legacy(relu_p, eg) == legacy_cost
    assert generic(relu_p, eg) == rebated_cost

    # Additive costing extracts matmul(relu(x), W) (2208 work units beats
    # 2496); the epilogue rebate makes relu(matmul(x, W)) win (1984).
    assert _root_op(eg, legacy, root) == "matmul"
    assert _root_op(eg, generic, root) == "relu"


def test_epilogue_rebate_native_python_parity() -> None:
    eg, root, _relu_p, _matmul_s = _rebate_fixture()
    profile = resolve_profile(None)
    marked = _make_enode_cost_fn(_roofline(), {}, target_profile=profile)
    assert getattr(marked, "_markat_cost_params", None) is not None
    stripped = _stripped(_make_enode_cost_fn(_roofline(), {}, target_profile=profile))
    assert _selection_ops(eg, marked, root) == _selection_ops(eg, stripped, root)
    assert _root_op(eg, marked, root) == "relu"


# ---------------------------------------------------------------------------
# Reformat flip: matmul(transpose(x), W) vs add(matmul(y, W), b)
# ---------------------------------------------------------------------------


def _reformat_fixture() -> tuple[Any, int, ENode, ENode]:
    eg = _engine()
    x = _leaf(eg, "x", (1024, 8))
    t = _add(eg, ENode("transpose", (x,), (0, 1)), (8, 1024))
    wa = _leaf(eg, "wa", (1024, 8))
    matmul_t = ENode("matmul", (t, wa))
    y = _leaf(eg, "y", (8, 1024))
    wb = _leaf(eg, "wb", (1024, 8))
    p2 = _add(eg, ENode("matmul", (y, wb)), (8, 8))
    b = _leaf(eg, "b", (64, 64))
    add_p2 = ENode("add", (p2, b))
    root_a = eg.add(matmul_t, ClassMeta(shape=(8, 8), dtype=torch.float32))
    root_b = eg.add(add_p2, ClassMeta(shape=(8, 8), dtype=torch.float32))
    root = eg.merge(root_a, root_b)
    eg.rebuild()
    return eg, eg.find(root), matmul_t, add_p2


def test_reformat_charge_flips_layout_choice() -> None:
    eg, root, matmul_t, _add_p2 = _reformat_fixture()
    legacy = _make_enode_cost_fn(_roofline(), {})
    trt = _make_enode_cost_fn(
        _roofline(), {}, target_profile=TargetBackendProfile.tensorrt_orin()
    )

    # matmul(T, W): flops 131072, mem (8192 + 8192 + 64) * 4 = 65792.
    # TRT reformat edge: T's only candidate is a transpose materialiser, so
    # the contraction is charged 2 copies * 8192 * 4 bytes of reformat work.
    legacy_cost = (131072.0 + 65792.0) * _WS + _TIE
    trt_cost = (131072.0 + (65792.0 + 2.0 * 8192.0 * 4.0)) * _WS + _TIE
    assert legacy(matmul_t, eg) == legacy_cost
    assert trt(matmul_t, eg) == trt_cost

    # Additive costing extracts the transposed-operand matmul (201779.2
    # units); the TRT reformat charge (267315.2) makes the direct form win.
    assert _root_op(eg, legacy, root) == "matmul"
    assert _root_op(eg, trt, root) == "add"


def test_reformat_native_python_parity() -> None:
    eg, root, _matmul_t, _add_p2 = _reformat_fixture()
    profile = TargetBackendProfile.tensorrt_orin()
    marked = _make_enode_cost_fn(_roofline(), {}, target_profile=profile)
    stripped = _stripped(_make_enode_cost_fn(_roofline(), {}, target_profile=profile))
    assert _selection_ops(eg, marked, root) == _selection_ops(eg, stripped, root)
    assert _root_op(eg, marked, root) == "add"


# ---------------------------------------------------------------------------
# Eligibility boundaries: no rebate / no charge outside the declared shape
# ---------------------------------------------------------------------------


def test_no_rebate_when_producer_class_has_mixed_candidates() -> None:
    eg = _engine()
    x = _leaf(eg, "x", (4, 8))
    w = _leaf(eg, "w", (8, 16))
    p = _add(eg, ENode("matmul", (x, w)), (4, 16))
    # A non-fusible candidate in the producer class: extraction could select
    # it, so the epilogue rebate must not be credited on the consumer.
    other = _add(eg, ENode("neg", (x,)), (4, 16))
    eg.merge(p, other)
    relu_p = ENode("relu", (eg.find(p),))
    _add(eg, relu_p, (4, 16))
    eg.rebuild()
    legacy = _make_enode_cost_fn(_roofline(), {})
    generic = _make_enode_cost_fn(_roofline(), {}, target_profile=resolve_profile(None))
    assert generic(relu_p, eg) == legacy(relu_p, eg)


def test_no_rebate_when_producer_class_has_no_candidates() -> None:
    eg = _engine()
    x = _leaf(eg, "x", (4, 8))
    w = _leaf(eg, "w", (8, 16))
    p = _add(eg, ENode("matmul", (x, w)), (4, 16))
    relu_p = ENode("relu", (p,))
    _add(eg, relu_p, (4, 16))
    eg.rebuild()
    # Boundary input for the eligibility summary: a child class whose
    # candidate set is empty (here cleared through the mirror view before
    # any pricing call on this engine) earns no rebate and no charge --
    # with no candidate ops there is no fusible producer to credit.
    eg.classes[eg.find(p)].nodes = []
    legacy = _make_enode_cost_fn(_roofline(), {})
    generic = _make_enode_cost_fn(_roofline(), {}, target_profile=resolve_profile(None))
    assert generic(relu_p, eg) == legacy(relu_p, eg)


def test_no_rebate_when_producer_has_second_consumer_owner() -> None:
    eg = _engine()
    x = _leaf(eg, "x", (4, 8))
    w = _leaf(eg, "w", (8, 16))
    b = _leaf(eg, "b", (16,))
    p = _add(eg, ENode("matmul", (x, w)), (4, 16))
    relu_p = ENode("relu", (p,))
    _add(eg, relu_p, (4, 16))
    _add(eg, ENode("add", (p, b)), (4, 16))  # second consumer owner class
    eg.rebuild()
    legacy = _make_enode_cost_fn(_roofline(), {})
    generic = _make_enode_cost_fn(_roofline(), {}, target_profile=resolve_profile(None))
    assert generic(relu_p, eg) == legacy(relu_p, eg)


def test_no_rebate_for_non_epilogue_consumer() -> None:
    eg = _engine()
    x = _leaf(eg, "x", (4, 8))
    w = _leaf(eg, "w", (8, 16))
    b = _leaf(eg, "b", (16,))
    p = _add(eg, ENode("matmul", (x, w)), (4, 16))
    mul_p = ENode("mul", (p, b))
    _add(eg, mul_p, (4, 16))
    eg.rebuild()
    legacy = _make_enode_cost_fn(_roofline(), {})
    generic = _make_enode_cost_fn(_roofline(), {}, target_profile=resolve_profile(None))
    assert generic(mul_p, eg) == legacy(mul_p, eg)


def test_no_reformat_charge_when_producer_class_is_mixed() -> None:
    eg = _engine()
    x = _leaf(eg, "x", (1024, 8))
    t = _add(eg, ENode("transpose", (x,), (0, 1)), (8, 1024))
    # A plain leaf candidate in the same class disqualifies the edge: the
    # extracted producer may not materialise at all.
    y = _add(eg, ENode("leaf", (), ("y",)), (8, 1024))
    eg.merge(t, y)
    t = eg.find(t)
    wa = _leaf(eg, "wa", (1024, 8))
    matmul_t = ENode("matmul", (t, wa))
    _add(eg, matmul_t, (8, 8))
    eg.rebuild()
    legacy = _make_enode_cost_fn(_roofline(), {})
    trt = _make_enode_cost_fn(
        _roofline(), {}, target_profile=TargetBackendProfile.tensorrt_orin()
    )
    assert trt(matmul_t, eg) == legacy(matmul_t, eg)


def test_no_rebate_on_constant_folded_consumer() -> None:
    eg = _engine()
    x = _leaf(eg, "x", (4, 8), const=True)
    w = _leaf(eg, "w", (8, 16), const=True)
    p = _add(eg, ENode("matmul", (x, w)), (4, 16))
    relu_p = ENode("relu", (p,))
    _add(eg, relu_p, (4, 16))
    eg.rebuild()
    generic = _make_enode_cost_fn(_roofline(), {}, target_profile=resolve_profile(None))
    # All-constant arguments fold to the const-op cost before any epilogue
    # term is considered (the P class is not marked const, so use a fully
    # constant relu operand instead): a relu over a constant leaf.
    const_relu = ENode("relu", (x,))
    assert generic(const_relu, eg) == 1e-7


def test_profile_without_epilogue_declaration_prices_legacy() -> None:
    eg, _root, relu_p, _matmul_s = _rebate_fixture()
    bare = TargetBackendProfile(
        name="bare",
        ep_name="CPUExecutionProvider",
        qdq_dialect=QDQDialect.ORT_DYNAMIC_AND_STATIC,
    )
    legacy = _make_enode_cost_fn(_roofline(), {})
    with_bare = _make_enode_cost_fn(_roofline(), {}, target_profile=bare)
    assert with_bare(relu_p, eg) == legacy(relu_p, eg)


def test_profile_epilogue_declarations() -> None:
    generic = resolve_profile(None)
    assert generic.epilogue_rebate_copies == 2.0
    assert generic.epilogue_producers >= {"matmul", "conv2d"}
    assert generic.epilogue_consumers >= {"add", "relu", "gelu", "silu", "sigmoid"}
    assert generic.reformat_edge_copies == 0.0

    trt = TargetBackendProfile.tensorrt_orin()
    assert trt.epilogue_rebate_copies == 2.0
    assert trt.reformat_edge_copies == 2.0
    assert trt.reformat_consumers >= {"matmul", "conv2d", "sdpa"}
    assert trt.reformat_producers >= {"layout", "permute", "transpose"}

    openvino = TargetBackendProfile.openvino_cpu()
    assert openvino.epilogue_rebate_copies == 2.0
    assert openvino.reformat_edge_copies == 0.0


def _roofline() -> Any:
    from markat.cost_model import RooflineCostModel

    return RooflineCostModel()
