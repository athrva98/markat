# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Tests for symbolic lazy weight algebra and WeightRecipeEvaluator (MKT-1801)."""

from __future__ import annotations

import math

import pytest
import torch

from markat.egraph import (
    SYMBOLIC_WEIGHT_OPS,
    ClassMeta,
    ENode,
    WeightRecipeEvaluator,
    propagate_weight_meta,
)
from markat.egraph._rs_bridge import make_egraph, rust_extension_available
from markat.egraph.lazy_weights import is_symbolic_weight_op


def _w_meta(
    shape: tuple[int | str, ...] | None,
    dtype: str | None = "torch.float32",
    error_bound: float | None = 0.0,
) -> ClassMeta:
    return ClassMeta(
        shape=shape,
        dtype=dtype,
        is_const=True,
        error_bound=error_bound,
    )


def test_symbolic_weight_ops_vocabulary() -> None:
    expected = {
        "w_ref",
        "w_cat",
        "w_scale",
        "w_bias_shift",
        "w_fold_bn",
        "w_svd_u",
        "w_svd_v",
        "w_block_diag",
        "w_reshape",
        "w_transpose",
        "w_matmul",
        "w_add",
        "w_sub",
        "w_mul",
        "w_div",
        "w_neg",
        "w_cast_fp16",
        "w_cast_bf16",
        "w_quant_int8",
        "w_quant_int8_scale",
        "w_dw_slice",
        "w_conv_pad_sum",
        "w_conv_add_identity",
    }
    assert SYMBOLIC_WEIGHT_OPS == expected
    for op in expected:
        assert is_symbolic_weight_op(op)
    assert not is_symbolic_weight_op("matmul")


def test_class_meta_error_bound_merge() -> None:
    m1 = ClassMeta(error_bound=None)
    m2 = ClassMeta(error_bound=1e-4)
    m1.merge_from(m2)
    assert m1.error_bound == pytest.approx(1e-4)

    m3 = ClassMeta(error_bound=5e-3)
    m1.merge_from(m3)
    assert m1.error_bound == pytest.approx(5e-3)

    m_nan = ClassMeta(error_bound=float("nan"))
    m1.merge_from(m_nan)
    assert math.isnan(m1.error_bound)


def test_propagate_weight_meta_happy_paths() -> None:
    w1 = _w_meta((16, 32))
    w2 = _w_meta((8, 32))
    cat = propagate_weight_meta(ENode("w_cat", (0, 1), (0,)), [w1, w2])
    assert cat.shape == (24, 32)
    assert cat.dtype == "torch.float32"
    assert cat.is_const is True
    assert cat.error_bound == pytest.approx(0.0)
    assert cat.conflict is None

    # Negative axis
    cat_neg = propagate_weight_meta(ENode("w_cat", (0, 1), (-2,)), [w1, w2])
    assert cat_neg.shape == (24, 32)

    # w_scale
    s = _w_meta((16, 1))
    scaled = propagate_weight_meta(ENode("w_scale", (0, 1), ()), [w1, s])
    assert scaled.shape == (16, 32)
    assert scaled.conflict is None

    # w_bias_shift
    b = _w_meta((16,), error_bound=1e-5)
    d = _w_meta((16,), error_bound=2e-5)
    shifted = propagate_weight_meta(ENode("w_bias_shift", (0, 1), ()), [b, d])
    assert shifted.shape == (16,)
    assert shifted.error_bound == pytest.approx(3e-5)

    # w_fold_bn
    conv_w = _w_meta((16, 8, 3, 3))
    gamma = _w_meta((16,))
    var = _w_meta((16,))
    folded = propagate_weight_meta(ENode("w_fold_bn", (0, 1, 2), (1e-5,)), [conv_w, gamma, var])
    assert folded.shape == (16, 8, 3, 3)
    assert folded.conflict is None

    # w_svd_u / w_svd_v
    svd_u = propagate_weight_meta(ENode("w_svd_u", (0,), (8, 1e-3)), [w1])
    svd_v = propagate_weight_meta(ENode("w_svd_v", (0,), (8, 1e-3)), [w1])
    assert svd_u.shape == (16, 8)
    assert svd_v.shape == (8, 32)
    assert svd_u.error_bound == pytest.approx(1e-3)
    assert svd_v.error_bound == pytest.approx(1e-3)

    # w_block_diag
    bd = propagate_weight_meta(ENode("w_block_diag", (0, 1), ()), [svd_u, svd_v])
    assert bd.shape == (24, 40)
    assert bd.error_bound == pytest.approx(1e-3)

    # w_reshape with -1 inference
    rs = propagate_weight_meta(ENode("w_reshape", (0,), ((-1, 64),)), [w1])
    assert rs.shape == (8, 64)
    assert rs.conflict is None


def test_propagate_weight_meta_conflicts_and_boundaries() -> None:
    w1 = _w_meta((16, 32), "torch.float32")
    w_bad_dim = _w_meta((16, 16), "torch.float32")
    w_bad_dtype = _w_meta((8, 32), "torch.float16")
    w_0d = _w_meta((), "torch.float32")

    # w_cat errors
    assert "shape conflict:" in (propagate_weight_meta(ENode("w_cat", (), (0,)), []).conflict or "")
    assert "shape conflict:" in (propagate_weight_meta(ENode("w_cat", (0,), ()), [w1]).conflict or "")
    assert "shape conflict:" in (propagate_weight_meta(ENode("w_cat", (0,), (0,)), [w_0d]).conflict or "")
    assert "shape conflict:" in (propagate_weight_meta(ENode("w_cat", (0, 1), (5,)), [w1, w1]).conflict or "")
    assert "shape conflict:" in (propagate_weight_meta(ENode("w_cat", (0, 1), (0,)), [w1, w_0d]).conflict or "")
    assert "shape conflict:" in (propagate_weight_meta(ENode("w_cat", (0, 1), (0,)), [w1, w_bad_dim]).conflict or "")
    assert "dtype conflict:" in (propagate_weight_meta(ENode("w_cat", (0, 1), (0,)), [w1, w_bad_dtype]).conflict or "")
    w_sym = _w_meta(("N", 32), "torch.float32")
    assert "shape conflict:" in (propagate_weight_meta(ENode("w_cat", (0, 1), (0,)), [w_sym, w_sym]).conflict or "")

    # w_scale / w_bias_shift / w_fold_bn errors
    assert "shape conflict:" in (propagate_weight_meta(ENode("w_scale", (0,), ()), [w1]).conflict or "")
    assert "shape conflict:" in (propagate_weight_meta(ENode("w_scale", (0, 1), ()), [w1, _w_meta((3, 5))]).conflict or "")
    assert "shape conflict:" in (propagate_weight_meta(ENode("w_bias_shift", (0,), ()), [w1]).conflict or "")
    assert "shape conflict:" in (propagate_weight_meta(ENode("w_bias_shift", (0, 1), ()), [_w_meta((16,)), _w_meta((8,))]).conflict or "")
    assert "shape conflict:" in (propagate_weight_meta(ENode("w_fold_bn", (0,), ()), [w1]).conflict or "")
    assert "shape conflict:" in (propagate_weight_meta(ENode("w_fold_bn", (0, 1, 2), ()), [w_0d, w_0d, w_0d]).conflict or "")
    assert "shape conflict:" in (propagate_weight_meta(ENode("w_fold_bn", (0, 1, 2), ()), [w1, _w_meta((8,)), _w_meta((16,))]).conflict or "")

    # w_svd errors
    assert "shape conflict:" in (propagate_weight_meta(ENode("w_svd_u", (), (4,)), []).conflict or "")
    assert "shape conflict:" in (propagate_weight_meta(ENode("w_svd_u", (0,), ()), [w1]).conflict or "")
    assert "shape conflict:" in (propagate_weight_meta(ENode("w_svd_u", (0,), (0,)), [w1]).conflict or "")
    assert "shape conflict:" in (propagate_weight_meta(ENode("w_svd_u", (0,), (4,)), [_w_meta((4, 4, 4))]).conflict or "")
    assert "shape conflict:" in (propagate_weight_meta(ENode("w_svd_u", (0,), (32,)), [w1]).conflict or "")

    # w_block_diag errors
    assert "shape conflict:" in (propagate_weight_meta(ENode("w_block_diag", (), ()), []).conflict or "")
    assert "shape conflict:" in (propagate_weight_meta(ENode("w_block_diag", (0,), ()), [_w_meta((4,))]).conflict or "")
    assert "shape conflict:" in (propagate_weight_meta(ENode("w_block_diag", (0,), ()), [_w_meta(("N", 4))]).conflict or "")

    # w_reshape errors
    assert "shape conflict:" in (propagate_weight_meta(ENode("w_reshape", (), ((4,),)), []).conflict or "")
    assert "shape conflict:" in (propagate_weight_meta(ENode("w_reshape", (0,), ()), [w1]).conflict or "")
    assert "shape conflict:" in (propagate_weight_meta(ENode("w_reshape", (0,), ((-1, -1),)), [w1]).conflict or "")
    assert "shape conflict:" in (propagate_weight_meta(ENode("w_reshape", (0,), ((-2, 8),)), [w1]).conflict or "")
    assert "shape conflict:" in (propagate_weight_meta(ENode("w_reshape", (0,), ((10, 10),)), [w1]).conflict or "")
    assert "shape conflict:" in (propagate_weight_meta(ENode("w_reshape", (0,), ((-1, 7),)), [w1]).conflict or "")


def test_rust_python_parity_and_zero_eager_allocation() -> None:
    if not rust_extension_available():
        return
    eg = make_egraph()
    w1_cid = eg.add(
        ENode("w_ref", (), ("lin1.weight",)),
        _w_meta((16, 32), "torch.float32", 0.0),
    )
    w2_cid = eg.add(
        ENode("w_ref", (), ("lin2.weight",)),
        _w_meta((8, 32), "torch.float32", 0.0),
    )
    cat_cid = eg.add(ENode("w_cat", (w1_cid, w2_cid), (0,)))
    svd_u_cid = eg.add(ENode("w_svd_u", (cat_cid,), (4, 1e-2)))
    svd_v_cid = eg.add(ENode("w_svd_v", (cat_cid,), (4, 1e-2)))
    bd_cid = eg.add(ENode("w_block_diag", (svd_u_cid, svd_v_cid), ()))

    # Verify Rust engine and Python bridge agree on shape, dtype, is_const, error_bound
    assert eg.classes[cat_cid].meta.shape == (24, 32)
    assert eg.classes[svd_u_cid].meta.shape == (24, 4)
    assert eg.classes[svd_v_cid].meta.shape == (4, 32)
    assert eg.classes[bd_cid].meta.shape == (28, 36)
    assert eg.class_error_bound(cat_cid) == pytest.approx(0.0)
    assert eg.class_error_bound(svd_u_cid) == pytest.approx(1e-2)
    assert eg.class_error_bound(bd_cid) == pytest.approx(1e-2)

    # Rebuild / sync from Rust preserves metadata
    eg.rebuild()
    assert eg.classes[bd_cid].meta.shape == (28, 36)
    assert eg.class_error_bound(bd_cid) == pytest.approx(1e-2)

    # Evaluator materializes on demand bit-identically
    torch.manual_seed(0)
    t1 = torch.randn(16, 32)
    t2 = torch.randn(8, 32)
    evaluator = WeightRecipeEvaluator({"lin1.weight": t1, "lin2.weight": t2})
    mat_cat = evaluator.evaluate_egraph(eg, cat_cid)
    assert torch.equal(mat_cat, torch.cat([t1, t2], dim=0))

    mat_u = evaluator.evaluate_egraph(eg, svd_u_cid)
    mat_v = evaluator.evaluate_egraph(eg, svd_v_cid)
    assert mat_u.shape == (24, 4)
    assert mat_v.shape == (4, 32)

    # Deterministic replay across fresh evaluator
    evaluator2 = WeightRecipeEvaluator({"lin1.weight": t1, "lin2.weight": t2})
    assert torch.equal(mat_u, evaluator2.evaluate_egraph(eg, svd_u_cid))
    assert torch.equal(mat_v, evaluator2.evaluate_egraph(eg, svd_v_cid))

    evaluator.clear_cache()
    assert torch.equal(mat_cat, evaluator.evaluate_egraph(eg, cat_cid))


def test_weight_recipe_evaluator_all_ops_and_errors() -> None:
    torch.manual_seed(42)
    w = torch.randn(8, 4, 3, 3)
    gamma = torch.rand(8) + 0.5
    var = torch.rand(8) + 0.1
    b = torch.randn(8)
    d = torch.randn(8)
    m1 = torch.randn(4, 3)
    m2 = torch.randn(2, 5)

    # Exact-rank SVD reconstructs matrix within fp32 precision
    base = {
        "w": w,
        "gamma": gamma,
        "var": var,
        "b": b,
        "d": d,
        "m1": m1,
        "m2": m2,
    }
    ev = WeightRecipeEvaluator(base)

    # Direct node evaluation
    nodes = {
        0: ENode("w_ref", (), ("w",)),
        1: ENode("w_ref", (), ("gamma",)),
        2: ENode("w_ref", (), ("var",)),
        3: ENode("w_fold_bn", (0, 1, 2), (1e-5,)),
        4: ENode("w_ref", (), ("b",)),
        5: ENode("w_ref", (), ("d",)),
        6: ENode("w_bias_shift", (4, 5), ()),
        7: ENode("scalar", (), (0.5,)),
        8: ENode("w_scale", (4, 7), ()),
        9: ENode("w_ref", (), ("m1",)),
        10: ENode("w_ref", (), ("m2",)),
        11: ENode("w_block_diag", (9, 10), ()),
        12: ENode("w_svd_u", (9,), (3,)),
        13: ENode("w_svd_v", (9,), (3,)),
        14: ENode("w_reshape", (9,), ((2, 6),)),
    }

    def eval_id(cid: int) -> torch.Tensor:
        return ev.evaluate_node(nodes[cid], eval_id)

    folded = eval_id(3)
    expected_folded = w * (gamma * torch.rsqrt(var + 1e-5)).view(-1, 1, 1, 1)
    assert torch.allclose(folded, expected_folded, atol=1e-6)
    assert torch.equal(eval_id(6), b + d)
    assert torch.equal(eval_id(8), b * 0.5)
    assert torch.equal(eval_id(11), torch.block_diag(m1, m2))
    assert torch.allclose(eval_id(12) @ eval_id(13), m1, atol=1e-5)
    assert torch.equal(eval_id(14), m1.reshape(2, 6))

    # Error handling
    with pytest.raises(KeyError):
        ev.evaluate_node(ENode("w_ref", (), ("missing",)), eval_id)
    with pytest.raises(ValueError, match="Unsupported symbolic weight op"):
        ev.evaluate_node(ENode("unknown_op", (), ()), eval_id)
    with pytest.raises(ValueError, match="2D weight"):
        ev.evaluate_node(ENode("w_svd_u", (0,), (2,)), eval_id)
    with pytest.raises(ValueError, match="out of bounds"):
        ev.evaluate_node(ENode("w_svd_u", (9,), (10,)), eval_id)
    with pytest.raises(ValueError, match="string weight_id"):
        ev.evaluate_node(ENode("w_ref", (), (123,)), eval_id)
    with pytest.raises(ValueError, match="numeric attribute"):
        ev.evaluate_node(ENode("scalar", (), ("bad",)), eval_id)
    with pytest.raises(ValueError, match="integer axis"):
        ev.evaluate_node(ENode("w_cat", (9,), ()), eval_id)
    with pytest.raises(ValueError, match="at least one operand"):
        ev.evaluate_node(ENode("w_cat", (), (0,)), eval_id)
    with pytest.raises(ValueError, match="exactly 2 operands"):
        ev.evaluate_node(ENode("w_scale", (9,), ()), eval_id)
    with pytest.raises(ValueError, match="exactly 2 operands"):
        ev.evaluate_node(ENode("w_bias_shift", (4,), ()), eval_id)
    with pytest.raises(ValueError, match="exactly 3 operands"):
        ev.evaluate_node(ENode("w_fold_bn", (0, 1), ()), eval_id)
    with pytest.raises(ValueError, match="exactly 1 operand"):
        ev.evaluate_node(ENode("w_svd_u", (), (2,)), eval_id)
    with pytest.raises(ValueError, match="integer rank"):
        ev.evaluate_node(ENode("w_svd_u", (9,), ()), eval_id)
    with pytest.raises(ValueError, match="at least one operand"):
        ev.evaluate_node(ENode("w_block_diag", (), ()), eval_id)
    with pytest.raises(ValueError, match="exactly 1 operand"):
        ev.evaluate_node(ENode("w_reshape", (), ((2, 6),)), eval_id)
    with pytest.raises(ValueError, match="shape tuple"):
        ev.evaluate_node(ENode("w_reshape", (9,), ()), eval_id)


def test_propagate_weight_meta_extra_branches() -> None:
    # w_ref with and without base_meta
    ref_none = propagate_weight_meta(ENode("w_ref", (), ("x",)), [], None)
    assert ref_none.is_const is True
    assert ref_none.error_bound == pytest.approx(0.0)

    ref_with = propagate_weight_meta(
        ENode("w_ref", (), ("x",)),
        [],
        ClassMeta(shape=(4, 4), dtype="torch.float32", error_bound=None),
    )
    assert ref_with.shape == (4, 4)
    assert ref_with.error_bound == pytest.approx(0.0)

    # Inherited conflicts and NaN error bound propagation
    c_dtype = ClassMeta(shape=(4, 4), dtype="torch.float32", is_const=True, conflict="dtype conflict: a vs b", error_bound=float("nan"))
    c_shape = ClassMeta(shape=(4, 4), dtype="torch.float32", is_const=True, conflict="shape conflict: x vs y", error_bound=0.1)
    joined_err = propagate_weight_meta(ENode("w_cat", (0, 1), (0,)), [c_shape, c_dtype])
    assert joined_err.conflict == "dtype conflict: a vs b"
    assert math.isnan(joined_err.error_bound or 0.0)

    # Unknown shapes return cleanly without conflict
    unknown = ClassMeta(shape=None, dtype="torch.float32", is_const=True)
    assert propagate_weight_meta(ENode("w_cat", (0, 1), (0,)), [unknown, unknown]).shape is None
    assert propagate_weight_meta(ENode("w_scale", (0, 1), ()), [None, unknown]).shape is None
    assert propagate_weight_meta(ENode("w_scale", (0, 1), ()), [_w_meta((4, 4)), _w_meta((2, 4, 4))]).conflict is not None
    assert propagate_weight_meta(ENode("w_bias_shift", (0, 1), ()), [None, unknown]).shape is None
    assert propagate_weight_meta(ENode("w_fold_bn", (0, 1, 2), ()), [None, unknown, unknown]).shape is None
    assert propagate_weight_meta(ENode("w_fold_bn", (0, 1, 2), ()), [unknown, unknown, unknown]).shape is None
    assert propagate_weight_meta(ENode("w_svd_u", (0,), (2,)), [unknown]).shape is None
    assert propagate_weight_meta(ENode("w_svd_v", (0,), (2,)), [_w_meta(("M", "N"))]).shape == (2, "N")
    assert propagate_weight_meta(ENode("w_block_diag", (0,), ()), [unknown]).shape is None
    assert propagate_weight_meta(ENode("w_reshape", (0,), (("M", 4),)), [unknown]).shape == ("M", 4)
    assert propagate_weight_meta(ENode("w_reshape", (0,), ((1.5,),)), [unknown]).conflict is not None

    # Symbolic single-arg w_cat keeps symbolic shape; base_meta merges
    w_sym = _w_meta(("N", 8))
    cat_sym = propagate_weight_meta(ENode("w_cat", (0,), (0,)), [w_sym], ClassMeta(dtype="torch.float32"))
    assert cat_sym.shape == ("N", 8)


def test_evaluate_egraph_selection_and_error_paths() -> None:
    if not rust_extension_available():
        return
    eg = make_egraph()
    w1_cid = eg.add(ENode("w_ref", (), ("w1",)), _w_meta((4, 4)))
    leaf_cid = eg.add(ENode("leaf", (), ("x",)), ClassMeta(shape=(4, 4), dtype="torch.float32"))
    t1 = torch.ones(4, 4)
    ev = WeightRecipeEvaluator({"w1": t1})

    # Explicit selection override
    sel = {w1_cid: ENode("w_ref", (), ("w1",))}
    assert torch.equal(ev.evaluate_egraph(eg, w1_cid, selection=sel), t1)

    # Class with no symbolic weight recipe raises ValueError
    with pytest.raises(ValueError, match="no symbolic weight recipe"):
        ev.evaluate_egraph(eg, leaf_cid)

    # Cycle detection in selection
    cyc_sel = {w1_cid: ENode("w_reshape", (w1_cid,), ((4, 4),))}
    ev.clear_cache()
    with pytest.raises(ValueError, match="Cycle detected"):
        ev.evaluate_egraph(eg, w1_cid, selection=cyc_sel)

    # Re-adding an existing symbolic weight node merges metadata
    w1_dup = eg.add(
        ENode("w_ref", (), ("w1",)),
        ClassMeta(shape=(4, 4), dtype="torch.float32", const_bounds=(1.0, 1.0, False)),
    )
    assert w1_dup == w1_cid

    # Fail closed in EGraphEngine.class_error_bound when native lacks method
    class _LegacyGraph:
        def find(self, cid: int) -> int:
            return eg.find(cid)

    orig_graph = eg._graph
    try:
        eg._graph = _LegacyGraph()
        with pytest.raises(RuntimeError, match="class_error_bound"):
            eg.class_error_bound(w1_cid)
    finally:
        eg._graph = orig_graph


def test_lazy_weights_branch_coverage_and_evaluator_cache() -> None:
    class _StubClass:
        def __init__(self, nodes: list[ENode]) -> None:
            self.nodes = nodes

    class _StubEGraph:
        def __init__(self) -> None:
            self.classes: dict[int, _StubClass] = {}

        def find(self, cid: int) -> int:
            return cid

    # 68->64: _inherit_conflict when multiple children have shape conflicts
    s_err1 = ClassMeta(shape=(4, 4), dtype="torch.float32", conflict="shape conflict: first")
    s_err2 = ClassMeta(shape=(4, 4), dtype="torch.float32", conflict="shape conflict: second")
    res_two_shape = propagate_weight_meta(ENode("w_scale", (0, 1), ()), [s_err1, s_err2])
    assert res_two_shape.conflict == "shape conflict: first"

    # 98, 99->exit: _set_conflict when dtype conflict or shape conflict already exists
    d_err = ClassMeta(shape=(4, 4), dtype="torch.float32", conflict="dtype conflict: prior")
    res_dtype_prior = propagate_weight_meta(ENode("w_scale", (0,), ()), [d_err])
    assert res_dtype_prior.conflict == "dtype conflict: prior"
    res_shape_prior = propagate_weight_meta(ENode("w_scale", (0,), ()), [s_err1])
    assert res_shape_prior.conflict == "shape conflict: first"

    # 173->exit, 176->exit: w_scale with missing w_meta.shape or missing s_meta.shape
    no_shape = ClassMeta(shape=None, dtype="torch.float32", is_const=True)
    w_4x4 = _w_meta((4, 4))
    assert propagate_weight_meta(ENode("w_scale", (0, 1), ()), [no_shape, w_4x4]).shape is None
    assert propagate_weight_meta(ENode("w_scale", (0, 1), ()), [w_4x4, no_shape]).shape == (4, 4)

    # 205->exit: w_bias_shift with missing delta shape
    assert propagate_weight_meta(ENode("w_bias_shift", (0, 1), ()), [w_4x4, no_shape]).shape == (4, 4)

    # 233->232: w_fold_bn with None/missing gamma/var shapes
    assert propagate_weight_meta(ENode("w_fold_bn", (0, 1, 2), ()), [w_4x4, None, no_shape]).conflict is None

    # 366-367, 368->383: w_reshape with symbolic input shape
    w_sym = _w_meta(("N", 8))
    res_sym_rs = propagate_weight_meta(ENode("w_reshape", (0,), ((2, 4),)), [w_sym])
    assert res_sym_rs.shape == (2, 4)
    assert res_sym_rs.conflict is None

    # 377->383: w_reshape with exact concrete numel and no -1
    res_exact_rs = propagate_weight_meta(ENode("w_reshape", (0,), ((2, 8),)), [w_4x4])
    assert res_exact_rs.shape == (2, 8)
    assert res_exact_rs.conflict is None

    # 435->438: unknown op falls through to base_meta merge
    res_unknown = propagate_weight_meta(
        ENode("w_unknown", (0,), ()),
        [w_4x4],
        base_meta=ClassMeta(error_bound=0.5),
    )
    assert res_unknown.error_bound == pytest.approx(0.5)

    # 533->535: w_fold_bn evaluate_node with 1-D weight (skips view broadcast)
    w_1d = torch.randn(4)
    g_1d = torch.rand(4) + 0.5
    v_1d = torch.rand(4) + 0.1
    ev = WeightRecipeEvaluator({"w1d": w_1d, "g1d": g_1d, "v1d": v_1d, "m": torch.randn(4, 3)})
    nodes = {
        0: ENode("w_ref", (), ("w1d",)),
        1: ENode("w_ref", (), ("g1d",)),
        2: ENode("w_ref", (), ("v1d",)),
        3: ENode("w_fold_bn", (0, 1, 2), (1e-5,)),
        4: ENode("w_ref", (), ("m",)),
        5: ENode("w_cat", (0, 0), (0,)),
        6: ENode("w_svd_u", (4,), (2,)),
        7: ENode("w_svd_v", (4,), (2,)),
    }

    def eval_id(cid: int) -> torch.Tensor:
        return ev.evaluate_node(nodes[cid], eval_id)

    folded_1d = eval_id(3)
    assert torch.allclose(folded_1d, w_1d * g_1d * torch.rsqrt(v_1d + 1e-5), atol=1e-6)
    assert torch.equal(eval_id(5), torch.cat([w_1d, w_1d], dim=0))
    # 458-459: _svd_factors cache hit on second call
    u1 = eval_id(6)
    v1 = eval_id(7)
    assert u1.shape == (4, 2) and v1.shape == (2, 3)

    # 578: evaluate_egraph top-level cache hit requires explicit selection + cache_token
    stub_eg = _StubEGraph()
    node_w1d = ENode("w_ref", (), ("w1d",))
    stub_eg.classes[0] = _StubClass([node_w1d])
    sel = {0: node_w1d}
    first = ev.evaluate_egraph(stub_eg, 0, selection=sel, cache_token="snap_v1")
    second = ev.evaluate_egraph(stub_eg, 0, selection=sel, cache_token="snap_v1")
    assert first is second
    # Without selection/cache_token, memoization is strictly per-call.
    no_tok_1 = ev.evaluate_egraph(stub_eg, 0)
    assert torch.equal(no_tok_1, w_1d)


def test_propagate_weight_meta_all_23_ops_and_parity() -> None:
    w_a = _w_meta((8, 4), "torch.float32", 0.0)
    w_b = _w_meta((4, 6), "torch.float32", 0.0)
    w_bcast = _w_meta((1, 4), "torch.float32", 0.0)
    w_3d = _w_meta((2, 3, 4), "torch.float32", 0.0)
    w_vec = _w_meta((4,), "torch.float32", 0.0)
    w_0d = _w_meta((), "torch.float32", 0.0)

    # w_transpose happy + error paths
    assert propagate_weight_meta(ENode("w_transpose", (0,), ()), [w_a]).shape == (4, 8)
    assert propagate_weight_meta(ENode("w_transpose", (0,), ((2, 0, -2),)), [w_3d]).shape == (4, 2, 3)
    assert "shape conflict:" in (propagate_weight_meta(ENode("w_transpose", (0,), ()), [w_vec]).conflict or "")
    assert "shape conflict:" in (propagate_weight_meta(ENode("w_transpose", (0,), ((0, 0),)), [w_a]).conflict or "")
    assert "shape conflict:" in (propagate_weight_meta(ENode("w_transpose", (0,), ((5, 0),)), [w_a]).conflict or "")
    assert "shape conflict:" in (propagate_weight_meta(ENode("w_transpose", (0,), ((0,),)), [w_a]).conflict or "")

    # w_matmul happy + error paths
    assert propagate_weight_meta(ENode("w_matmul", (0, 1), ()), [w_a, w_b]).shape == (8, 6)
    assert propagate_weight_meta(ENode("w_matmul", (0, 1), ()), [w_vec, w_vec]).shape == ()
    assert propagate_weight_meta(ENode("w_matmul", (0, 1), ()), [w_vec, w_b]).shape == (6,)
    assert propagate_weight_meta(ENode("w_matmul", (0, 1), ()), [w_a, w_vec]).shape == (8,)
    assert "shape conflict:" in (propagate_weight_meta(ENode("w_matmul", (0, 1), ()), [w_a, w_a]).conflict or "")
    assert "shape conflict:" in (propagate_weight_meta(ENode("w_matmul", (0, 1), ()), [w_0d, w_a]).conflict or "")

    # w_add / w_sub / w_mul / w_div
    for op in ("w_add", "w_sub", "w_mul", "w_div"):
        res = propagate_weight_meta(ENode(op, (0, 1), ()), [w_a, w_bcast])
        assert res.shape == (8, 4)
        assert res.dtype == "torch.float32"
        assert res.conflict is None
        assert "shape conflict:" in (propagate_weight_meta(ENode(op, (0, 1), ()), [w_a, w_b]).conflict or "")

    # w_neg / w_cast_fp16 / w_cast_bf16 / w_quant_int8 / w_quant_int8_scale
    neg = propagate_weight_meta(ENode("w_neg", (0,), ()), [w_a])
    assert neg.shape == (8, 4) and neg.dtype == "torch.float32"
    fp16 = propagate_weight_meta(ENode("w_cast_fp16", (0,), ()), [w_a])
    assert fp16.shape == (8, 4) and fp16.dtype == "torch.float16"
    bf16 = propagate_weight_meta(ENode("w_cast_bf16", (0,), ()), [w_a])
    assert bf16.shape == (8, 4) and bf16.dtype == "torch.bfloat16"
    qi8 = propagate_weight_meta(ENode("w_quant_int8", (0,), (0,)), [w_a])
    assert qi8.shape == (8, 4) and qi8.dtype == "torch.int8"
    assert "shape conflict:" in (propagate_weight_meta(ENode("w_quant_int8", (0,), (5,)), [w_a]).conflict or "")
    assert "shape conflict:" in (propagate_weight_meta(ENode("w_quant_int8", (0,), (0,)), [w_0d]).conflict or "")
    qs = propagate_weight_meta(ENode("w_quant_int8_scale", (0,), (-1,)), [w_a])
    assert qs.shape == (4,) and qs.dtype == "torch.float32"
    assert "shape conflict:" in (propagate_weight_meta(ENode("w_quant_int8_scale", (0,), (5,)), [w_a]).conflict or "")

    # Cross-language parity with Rust e-graph engine across all 23 ops
    if not rust_extension_available():
        return
    eg = make_egraph()
    cid_a = eg.add(ENode("w_ref", (), ("a",)), w_a)
    cid_b = eg.add(ENode("w_ref", (), ("b",)), w_b)
    cid_bc = eg.add(ENode("w_ref", (), ("bc",)), w_bcast)
    cid_3d = eg.add(ENode("w_ref", (), ("t3",)), w_3d)
    cid_g = eg.add(ENode("w_ref", (), ("g",)), _w_meta((8,), "torch.float32", 0.0))
    cid_v = eg.add(ENode("w_ref", (), ("v",)), _w_meta((8,), "torch.float32", 0.0))
    cid_a2 = eg.add(ENode("w_ref", (), ("a2",)), w_a)
    cid_bias = eg.add(ENode("w_ref", (), ("bias",)), _w_meta((8,), "torch.float32", 0.0))
    cid_delta = eg.add(ENode("w_ref", (), ("delta",)), _w_meta((8,), "torch.float32", 0.0))
    w_c3 = _w_meta((8, 8, 3, 3), "torch.float32", 0.0)
    w_c1 = _w_meta((8, 8, 1, 1), "torch.float32", 0.0)
    cid_c3 = eg.add(ENode("w_ref", (), ("c3",)), w_c3)
    cid_c1 = eg.add(ENode("w_ref", (), ("c1",)), w_c1)

    cases: list[tuple[ENode, list[ClassMeta]]] = [
        (ENode("w_cat", (cid_a, cid_a2), (0,)), [w_a, w_a]),
        (ENode("w_scale", (cid_a, cid_bc), ()), [w_a, w_bcast]),
        (ENode("w_bias_shift", (cid_bias, cid_delta), ()), [_w_meta((8,), "torch.float32", 0.0), _w_meta((8,), "torch.float32", 0.0)]),
        (ENode("w_fold_bn", (cid_a, cid_g, cid_v), (1e-5,)), [w_a, _w_meta((8,), "torch.float32", 0.0), _w_meta((8,), "torch.float32", 0.0)]),
        (ENode("w_svd_u", (cid_a,), (2, 1e-3)), [w_a]),
        (ENode("w_svd_v", (cid_a,), (2, 1e-3)), [w_a]),
        (ENode("w_block_diag", (cid_a, cid_b), ()), [w_a, w_b]),
        (ENode("w_reshape", (cid_a,), ((-1, 8),)), [w_a]),
        (ENode("w_transpose", (cid_3d,), ((2, 0, 1),)), [w_3d]),
        (ENode("w_matmul", (cid_a, cid_b), ()), [w_a, w_b]),
        (ENode("w_add", (cid_a, cid_bc), ()), [w_a, w_bcast]),
        (ENode("w_sub", (cid_a, cid_bc), ()), [w_a, w_bcast]),
        (ENode("w_mul", (cid_a, cid_bc), ()), [w_a, w_bcast]),
        (ENode("w_div", (cid_a, cid_bc), ()), [w_a, w_bcast]),
        (ENode("w_neg", (cid_a,), ()), [w_a]),
        (ENode("w_cast_fp16", (cid_a,), ()), [w_a]),
        (ENode("w_cast_bf16", (cid_a,), ()), [w_a]),
        (ENode("w_quant_int8", (cid_a,), (0,)), [w_a]),
        (ENode("w_quant_int8_scale", (cid_a,), (-1,)), [w_a]),
        (ENode("w_dw_slice", (cid_c3,), (0, 2)), [w_c3]),
        (ENode("w_conv_pad_sum", (cid_c3, cid_c1), ()), [w_c3, w_c1]),
        (ENode("w_conv_add_identity", (cid_c3,), (1,)), [w_c3]),
    ]
    seen_ops = {"w_ref"}
    expected_entries: list[tuple[ENode, int, ClassMeta]] = []
    for node, cmetas in cases:
        seen_ops.add(node.op)
        py_meta = propagate_weight_meta(node, cmetas)
        cid = eg.add(node)
        expected_entries.append((node, cid, py_meta))
    # Force full sync from the native Rust e-graph so assertions test Rust, not Python's local cache.
    eg.rebuild()
    for node, cid, py_meta in expected_entries:
        rs_meta = eg.classes[eg.find(cid)].meta
        assert rs_meta.shape == py_meta.shape, f"shape mismatch for {node.op}: {rs_meta.shape} vs {py_meta.shape}"
        rs_dt = str(rs_meta.dtype).removeprefix("torch.") if rs_meta.dtype is not None else None
        py_dt = str(py_meta.dtype).removeprefix("torch.") if py_meta.dtype is not None else None
        assert rs_dt == py_dt, f"dtype mismatch for {node.op}: {rs_meta.dtype} vs {py_meta.dtype}"
        assert rs_meta.conflict == py_meta.conflict, f"conflict mismatch for {node.op}: {rs_meta.conflict} vs {py_meta.conflict}"
        assert rs_meta.is_const == py_meta.is_const, f"is_const mismatch for {node.op}: {rs_meta.is_const} vs {py_meta.is_const}"
    assert seen_ops == SYMBOLIC_WEIGHT_OPS


def test_negative_and_non_int_axis_attrs_parity_and_eval_errors() -> None:
    w_nhwc = _w_meta((4, 3, 2, 16), "torch.float32", 0.0)
    g16 = _w_meta((16,), "torch.float32", 0.0)
    v16 = _w_meta((16,), "torch.float32", 0.0)

    # Negative axis valid and out-of-range for w_fold_bn
    py_neg_ok = propagate_weight_meta(
        ENode("w_fold_bn", (0, 1, 2), (1e-5, -1)),
        [w_nhwc, g16, v16],
    )
    assert py_neg_ok.conflict is None and py_neg_ok.shape == (4, 3, 2, 16)
    py_neg_oob = propagate_weight_meta(
        ENode("w_fold_bn", (0, 1, 2), (1e-5, -5)),
        [w_nhwc, g16, v16],
    )
    assert py_neg_oob.conflict is not None and "out of range" in py_neg_oob.conflict

    # Non-int explicit axis attrs rejected in propagate_weight_meta and evaluate_node
    ev = WeightRecipeEvaluator(
        {
            "w": torch.randn(4, 3, 2, 16),
            "g": torch.ones(16),
            "v": torch.ones(16),
        }
    )
    base_nodes = {
        0: ENode("w_ref", (), ("w",)),
        1: ENode("w_ref", (), ("g",)),
        2: ENode("w_ref", (), ("v",)),
    }

    def eval_id(cid: int) -> torch.Tensor:
        return ev.evaluate_node(base_nodes[cid], eval_id)

    bad_axes: list[object] = ["bad", 1.5, True]
    for bad in bad_axes:
        bn_bad = ENode("w_fold_bn", (0, 1, 2), (1e-5, bad))
        py_bn_bad = propagate_weight_meta(bn_bad, [w_nhwc, g16, v16])
        assert py_bn_bad.conflict is not None
        assert py_bn_bad.conflict.startswith("shape conflict:")
        with pytest.raises(ValueError, match="integer"):
            ev.evaluate_node(bn_bad, eval_id)

        for op in ("w_quant_int8", "w_quant_int8_scale"):
            q_bad = ENode(op, (0,), (bad,))
            py_q_bad = propagate_weight_meta(q_bad, [w_nhwc])
            assert py_q_bad.conflict is not None
            assert py_q_bad.conflict.startswith("shape conflict:")
            with pytest.raises(ValueError, match="integer"):
                ev.evaluate_node(q_bad, eval_id)

    # Cross-language parity with Rust e-graph engine, including Python bool attrs
    # preserved via Attr::Bool across the PyO3 boundary.
    if not rust_extension_available():
        return
    eg = make_egraph()
    cw = eg.add(ENode("w_ref", (), ("w",)), w_nhwc)
    cg = eg.add(ENode("w_ref", (), ("g",)), g16)
    cv = eg.add(ENode("w_ref", (), ("v",)), v16)
    parity_cases: list[tuple[ENode, list[ClassMeta]]] = [
        (ENode("w_fold_bn", (cw, cg, cv), (1e-5, -1)), [w_nhwc, g16, v16]),
        (ENode("w_fold_bn", (cw, cg, cv), (1e-5, -5)), [w_nhwc, g16, v16]),
    ]
    for bad in ("bad", 1.5, True, False):
        parity_cases.append((ENode("w_fold_bn", (cw, cg, cv), (1e-5, bad)), [w_nhwc, g16, v16]))
        parity_cases.append((ENode("w_quant_int8", (cw,), (bad,)), [w_nhwc]))
        parity_cases.append((ENode("w_quant_int8_scale", (cw,), (bad,)), [w_nhwc]))
    expected: list[tuple[ENode, int, ClassMeta]] = []
    for node, cmetas in parity_cases:
        py_m = propagate_weight_meta(node, cmetas)
        cid = eg.add(node)
        expected.append((node, cid, py_m))
    # Verify bool round-trip stays bool (not int) across PyO3.
    bool_true_cid = eg.add(ENode("sdpa", (cw, cw, cw), (True, False, 0)))
    eg.rebuild()
    for node, cid, py_m in expected:
        rs_m = eg.classes[eg.find(cid)].meta
        assert rs_m.shape == py_m.shape, f"shape mismatch for {node}: {rs_m.shape} vs {py_m.shape}"
        assert rs_m.conflict == py_m.conflict, f"conflict mismatch for {node}: {rs_m.conflict} vs {py_m.conflict}"
    sdpa_node = next(n for n in eg.classes[eg.find(bool_true_cid)].nodes if n.op == "sdpa")
    assert type(sdpa_node.attrs[0]) is bool and sdpa_node.attrs[0] is True
    assert type(sdpa_node.attrs[1]) is bool and sdpa_node.attrs[1] is False
    assert type(sdpa_node.attrs[2]) is int and sdpa_node.attrs[2] == 0


def test_evaluate_egraph_cache_token_distinguishes_int_and_bool() -> None:
    class _StubClass:
        def __init__(self, nodes: list[ENode]) -> None:
            self.nodes = nodes

    class _StubEGraph:
        def __init__(self) -> None:
            self.classes: dict[int, _StubClass] = {}

        def find(self, cid: int) -> int:
            return cid

    t1 = torch.tensor([1.0, 2.0])
    t2 = torch.tensor([3.0, 4.0])
    ev = WeightRecipeEvaluator({"w": t1})
    stub_eg = _StubEGraph()
    node = ENode("w_ref", (), ("w",))
    stub_eg.classes[0] = _StubClass([node])
    sel = {0: node}

    out_int = ev.evaluate_egraph(stub_eg, 0, selection=sel, cache_token=1)
    assert torch.equal(out_int, t1)
    # Swap underlying weight while using cache_token=True (same equality hash as 1 in Python dicts).
    ev._base_weights["w"] = t2
    out_bool = ev.evaluate_egraph(stub_eg, 0, selection=sel, cache_token=True)
    assert torch.equal(out_bool, t2)
    assert out_int is not out_bool
    assert torch.equal(ev.evaluate_egraph(stub_eg, 0, selection=sel, cache_token=1), t1)

    # Nested tuples (1,) vs (True,) must also remain distinct cache keys.
    t3 = torch.tensor([5.0, 6.0])
    t4 = torch.tensor([7.0, 8.0])
    ev._base_weights["w"] = t3
    out_tup_int = ev.evaluate_egraph(stub_eg, 0, selection=sel, cache_token=(1,))
    ev._base_weights["w"] = t4
    out_tup_bool = ev.evaluate_egraph(stub_eg, 0, selection=sel, cache_token=(True,))
    assert torch.equal(out_tup_int, t3)
    assert torch.equal(out_tup_bool, t4)
    assert out_tup_int is not out_tup_bool
    assert torch.equal(ev.evaluate_egraph(stub_eg, 0, selection=sel, cache_token=(1,)), t3)


def test_evaluate_node_w_quant_int8_rejects_0d_and_oob_axis() -> None:
    ev = WeightRecipeEvaluator({"s": torch.tensor(3.0), "v": torch.tensor([1.0, 2.0])})
    nodes = {
        0: ENode("w_ref", (), ("s",)),
        1: ENode("w_ref", (), ("v",)),
    }

    def eval_id(cid: int) -> torch.Tensor:
        return ev.evaluate_node(nodes[cid], eval_id)

    for op in ("w_quant_int8", "w_quant_int8_scale"):
        with pytest.raises(ValueError, match="at least 1D"):
            ev.evaluate_node(ENode(op, (0,), (0,)), eval_id)
        with pytest.raises(ValueError, match="out of range"):
            ev.evaluate_node(ENode(op, (1,), (1,)), eval_id)
        with pytest.raises(ValueError, match="out of range"):
            ev.evaluate_node(ENode(op, (1,), (-2,)), eval_id)


def test_lazy_weights_broadcast_meta_canonicalize_and_egraph_cache_hits() -> None:
    """Cover _broadcast_shape None dims, 1D/0D meta conflicts, attr canonicalization, and cache hits."""
    from markat.egraph.lazy_weights import _broadcast_shape

    # _broadcast_shape with None dims on either side
    assert _broadcast_shape((None, 4), (2, 4)) == (2, 4)
    assert _broadcast_shape((2, 4), (None, 4)) == (2, 4)

    # w_matmul with unknown shape, w_quant_int8 with unknown shape
    assert propagate_weight_meta(ENode("w_matmul", (0, 1), ()), [None, _w_meta((4,))]).conflict is None
    assert propagate_weight_meta(ENode("w_quant_int8", (0,), (0,)), [None]).conflict is None

    # w_matmul 1D/1D inner-dim mismatch and w_quant_int8 0D weight conflict
    mm_bad = propagate_weight_meta(ENode("w_matmul", (0, 1), ()), [_w_meta((3,)), _w_meta((4,))])
    assert mm_bad.conflict is not None
    q_0d = propagate_weight_meta(ENode("w_quant_int8", (0,), (0,)), [_w_meta(())])
    assert q_0d.conflict is not None

    # Non-integer / out-of-range axis attrs raise ValueError in evaluate_node; default axis=0 path
    ev = WeightRecipeEvaluator({"w": torch.ones((4, 4)), "g": torch.ones((4,)), "v": torch.ones((4,))})
    ref_map = {0: ENode("w_ref", (), ("w",)), 1: ENode("w_ref", (), ("g",)), 2: ENode("w_ref", (), ("v",))}

    def eval_id(cid: int) -> torch.Tensor:
        return ev.evaluate_node(ref_map[cid], eval_id)

    with pytest.raises(ValueError, match="channel_axis must be an integer"):
        ev.evaluate_node(ENode("w_fold_bn", (0, 1, 2), (1e-5, "bad")), eval_id)
    with pytest.raises(ValueError, match="out of range"):
        ev.evaluate_node(ENode("w_fold_bn", (0, 1, 2), (1e-5, 5)), eval_id)
    with pytest.raises(ValueError, match="axis must be an integer"):
        ev.evaluate_node(ENode("w_quant_int8", (0,), ("bad",)), eval_id)
    q_default = ev.evaluate_node(ENode("w_quant_int8", (0,), ()), eval_id)
    assert q_default.dtype == torch.int8 and q_default.shape == (4, 4)

    # _canonicalize_attr_value handles dict, set, frozenset, and unhashable custom objects
    class _Unhashable:
        __hash__ = None  # type: ignore[assignment]

        def __repr__(self) -> str:
            return "Unhashable()"

    c_dict = WeightRecipeEvaluator._canonicalize_attr_value({"b": 1, "a": 2})
    c_set = WeightRecipeEvaluator._canonicalize_attr_value({1, 2})
    c_fset = WeightRecipeEvaluator._canonicalize_attr_value(frozenset({3, 4}))
    c_unhash = WeightRecipeEvaluator._canonicalize_attr_value(_Unhashable())
    obj_hash = object()
    c_hash = WeightRecipeEvaluator._canonicalize_attr_value(obj_hash)
    assert c_dict[0] == "dict"
    assert c_set[0] == "set"
    assert c_fset[0] == "frozenset"
    assert c_unhash == (_Unhashable.__qualname__, "Unhashable()")
    assert c_hash == ("object", obj_hash)

    # evaluate_egraph top-level cache hit AND child-class c_key cache hit
    class _StubClass:
        def __init__(self, nodes: list[ENode]) -> None:
            self.nodes = nodes

    class _StubEGraph:
        def __init__(self) -> None:
            self.classes: dict[int, _StubClass] = {}

        def find(self, cid: int) -> int:
            return cid

    eg = _StubEGraph()
    leaf = ENode("w_ref", (), ("w",))
    neg_node = ENode("w_neg", (0,), ())
    eg.classes[0] = _StubClass([leaf])
    eg.classes[1] = _StubClass([neg_node])
    sel = {0: leaf, 1: neg_node}

    first_leaf = ev.evaluate_egraph(eg, 0, selection=sel, cache_token="tok")
    second_leaf = ev.evaluate_egraph(eg, 0, selection=sel, cache_token="tok")
    assert first_leaf is second_leaf
    neg_out = ev.evaluate_egraph(eg, 1, selection=sel, cache_token="tok")
    assert torch.equal(neg_out, -first_leaf)

    # DAG reuse within a single non-cached call hits local_memo.
    dup_add = ENode("w_add", (0, 0), ())
    eg.classes[2] = _StubClass([dup_add])
    add_out = ev.evaluate_egraph(eg, 2, selection={0: leaf, 2: dup_add})
    assert torch.equal(add_out, first_leaf + first_leaf)

