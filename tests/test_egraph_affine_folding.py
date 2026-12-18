# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Parity and safety-guard tests for MKT-1804 Tier-2 affine folding rules."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from markat.egraph._rs_bridge import (
    affine_fold_rule_names,
    make_egraph,
    rust_extension_available,
    standard_rule_names,
    tier2_rule_names,
)
from markat.egraph.core import ClassMeta, ENode
from markat.egraph.lazy_weights import WeightRecipeEvaluator
from markat.egraph.scheduler import RuleTier, classify_rule_tier

HAVE_RS = rust_extension_available()

AFFINE_FOLD_RULES = (
    "conv_bn_fold",
    "conv_bn_fold_4arg",
    "conv_bn_fold_no_affine",
    "linear_bn_fold",
    "linear_bn_fold_4arg",
    "linear_bn_fold_no_affine",
    "film_linear_bias_offset_fold",
    "film_affine_fold",
    "trailing_scale_conv_fold",
    "trailing_scale_linear_fold",
)


def _tensor_meta(
    tensor: torch.Tensor, *, is_const: bool = True
) -> ClassMeta:
    bounds: tuple[float, float, bool] | None = None
    scalar_val: float | None = None
    if is_const and tensor.numel() > 0:
        abs_t = tensor.detach().abs().double()
        max_abs = float(abs_t.max().item())
        has_zero = bool((tensor.detach() == 0).any().item())
        nz = abs_t[abs_t > 0]
        min_nz = float(nz.min().item()) if nz.numel() > 0 else 0.0
        bounds = (max_abs, min_nz, has_zero)
        if tensor.ndim == 0:
            scalar_val = float(tensor.detach().item())
    return ClassMeta(
        shape=tuple(int(d) for d in tensor.shape),
        dtype=str(tensor.dtype).replace("torch.", ""),
        is_const=is_const,
        scalar_val=scalar_val,
        const_bounds=bounds,
    )


def _eval_weight_cid(
    eg: object, cid: int, base_tensors: dict[int, torch.Tensor]
) -> torch.Tensor:
    """Evaluate a weight/bias e-class (with optional transpose/sub/neg) via WeightRecipeEvaluator."""
    memo: dict[int, torch.Tensor] = {}
    evaluator = WeightRecipeEvaluator({})

    def _eval(c: int) -> torch.Tensor:
        r = eg.find(c)  # type: ignore[attr-defined]
        if r in memo:
            return memo[r]
        if r in base_tensors:
            memo[r] = base_tensors[r]
            return memo[r]
        for node in eg.classes[r].nodes:  # type: ignore[attr-defined]
            if node.op == "const" and node.attrs:
                val = torch.tensor(float(node.attrs[0]), dtype=torch.float32)
                memo[r] = val
                return val
            if node.op == "neg":
                memo[r] = -_eval(node.args[0])
                return memo[r]
            if node.op == "sub":
                memo[r] = _eval(node.args[0]) - _eval(node.args[1])
                return memo[r]
            if node.op == "transpose":
                memo[r] = _eval(node.args[0]).transpose(
                    int(node.attrs[0]), int(node.attrs[1])
                )
                return memo[r]
            if node.op in ("w_fold_bn", "w_scale", "w_bias_shift"):
                memo[r] = evaluator.evaluate_node(node, _eval)
                return memo[r]
        raise KeyError(f"Cannot evaluate class {r}")

    return _eval(cid)


def test_affine_folding_rules_registered_as_tier2() -> None:
    for name in AFFINE_FOLD_RULES:
        assert classify_rule_tier(name) is RuleTier.TIER2
    if not HAVE_RS:
        return
    std = set(standard_rule_names())
    t2 = set(tier2_rule_names())
    af = set(affine_fold_rule_names())
    for name in AFFINE_FOLD_RULES:
        assert name in af
        assert name not in std
        assert name not in t2


@pytest.mark.parametrize("has_bias", [True, False])
@pytest.mark.parametrize("has_gamma", [True, False])
@pytest.mark.parametrize("has_beta", [True, False])
def test_conv2d_bn_fold_parity_and_baseline_preserved(
    has_bias: bool, has_gamma: bool, has_beta: bool
) -> None:
    if not HAVE_RS:
        return
    torch.manual_seed(0)
    x = torch.randn(2, 3, 6, 6)
    w = torch.randn(4, 3, 3, 3)
    b = torch.randn(4) if has_bias else None
    gamma = torch.randn(4) if has_gamma else None
    beta = torch.randn(4) if has_beta else None
    rm = torch.randn(4)
    rv = torch.rand(4) + 0.5
    eps = 1e-5

    y_ref = F.batch_norm(
        F.conv2d(x, w, b), rm, rv, gamma, beta, training=False, momentum=0.1, eps=eps
    )

    eg = make_egraph()
    c_x = eg.add(ENode("input", (), ()), _tensor_meta(x, is_const=False))
    c_w = eg.add(ENode("const", (), ("w",)), _tensor_meta(w))
    base: dict[int, torch.Tensor] = {eg.find(c_w): w}
    conv_args = [c_x, c_w]
    if b is not None:
        c_b = eg.add(ENode("const", (), ("b",)), _tensor_meta(b))
        base[eg.find(c_b)] = b
        conv_args.append(c_b)
    y_conv = F.conv2d(x, w, b)
    c_conv = eg.add(
        ENode("conv2d", tuple(conv_args), (1, 1, 0, 0, 1, 1, 1)),
        _tensor_meta(y_conv, is_const=False),
    )

    bn_args = [c_conv]
    if gamma is not None:
        c_g = eg.add(ENode("const", (), ("gamma",)), _tensor_meta(gamma))
        base[eg.find(c_g)] = gamma
        bn_args.append(c_g)
    if beta is not None:
        c_bt = eg.add(ENode("const", (), ("beta",)), _tensor_meta(beta))
        base[eg.find(c_bt)] = beta
        bn_args.append(c_bt)
    c_rm = eg.add(ENode("const", (), ("rm",)), _tensor_meta(rm))
    c_rv = eg.add(ENode("const", (), ("rv",)), _tensor_meta(rv))
    base[eg.find(c_rm)] = rm
    base[eg.find(c_rv)] = rv
    bn_args.extend([c_rm, c_rv])

    c_bn = eg.add(
        ENode(
            "batch_norm",
            tuple(bn_args),
            (0.1, eps, 1, int(has_gamma), int(has_beta), 1, 1),
        ),
        _tensor_meta(y_ref, is_const=False),
    )

    fired = eg.saturate(list(AFFINE_FOLD_RULES), max_iterations=2, node_limit=1000)
    assert fired
    nodes = eg.classes[eg.find(c_bn)].nodes
    ops = {n.op for n in nodes}
    assert "batch_norm" in ops
    assert "conv2d" in ops

    folded_conv = next(n for n in nodes if n.op == "conv2d")
    w_folded = _eval_weight_cid(eg, folded_conv.args[1], base)
    b_folded = _eval_weight_cid(eg, folded_conv.args[2], base)
    y_folded = F.conv2d(x, w_folded, b_folded)
    torch.testing.assert_close(y_folded, y_ref, rtol=1e-5, atol=1e-5)


def test_linear_bn_fold_2d_parity_and_3d_guard() -> None:
    if not HAVE_RS:
        return
    torch.manual_seed(1)
    x = torch.randn(3, 5)
    w = torch.randn(4, 5)
    b = torch.randn(4)
    gamma = torch.randn(4)
    beta = torch.randn(4)
    rm = torch.randn(4)
    rv = torch.rand(4) + 0.5
    eps = 1e-5
    y_ref = F.batch_norm(
        F.linear(x, w, b), rm, rv, gamma, beta, training=False, momentum=0.1, eps=eps
    )

    eg = make_egraph()
    c_x = eg.add(ENode("input", (), ()), _tensor_meta(x, is_const=False))
    c_w = eg.add(ENode("const", (), ("w",)), _tensor_meta(w))
    c_wt = eg.add(ENode("transpose", (c_w,), (0, 1)), _tensor_meta(w.t()))
    c_b = eg.add(ENode("const", (), ("b",)), _tensor_meta(b))
    c_mm = eg.add(ENode("matmul", (c_x, c_wt), ()), _tensor_meta(x @ w.t(), is_const=False))
    c_lin = eg.add(ENode("add", (c_mm, c_b), ()), _tensor_meta(F.linear(x, w, b), is_const=False))
    c_g = eg.add(ENode("const", (), ("gamma",)), _tensor_meta(gamma))
    c_bt = eg.add(ENode("const", (), ("beta",)), _tensor_meta(beta))
    c_rm = eg.add(ENode("const", (), ("rm",)), _tensor_meta(rm))
    c_rv = eg.add(ENode("const", (), ("rv",)), _tensor_meta(rv))
    base = {
        eg.find(c_w): w,
        eg.find(c_b): b,
        eg.find(c_g): gamma,
        eg.find(c_bt): beta,
        eg.find(c_rm): rm,
        eg.find(c_rv): rv,
    }
    c_bn = eg.add(
        ENode("batch_norm", (c_lin, c_g, c_bt, c_rm, c_rv), (0.1, eps, 1, 1, 1, 1, 1)),
        _tensor_meta(y_ref, is_const=False),
    )

    fired = eg.saturate(["linear_bn_fold"], max_iterations=2, node_limit=1000)
    assert "linear_bn_fold" in fired
    folded_add = next(n for n in eg.classes[eg.find(c_bn)].nodes if n.op == "add")
    mm_node = next(n for n in eg.classes[eg.find(folded_add.args[0])].nodes if n.op == "matmul")
    wt_folded = _eval_weight_cid(eg, mm_node.args[1], base)
    b_folded = _eval_weight_cid(eg, folded_add.args[1], base)
    y_folded = x @ wt_folded + b_folded
    torch.testing.assert_close(y_folded, y_ref, rtol=1e-5, atol=1e-5)

    # 3D Linear + BatchNorm1d must be refused
    eg3 = make_egraph()
    x3 = torch.randn(2, 4, 5)
    c_x3 = eg3.add(ENode("input", (), ()), _tensor_meta(x3, is_const=False))
    c_wt3 = eg3.add(ENode("const", (), ("wt3",)), _tensor_meta(w.t()))
    c_mm3 = eg3.add(
        ENode("matmul", (c_x3, c_wt3), ()),
        _tensor_meta(x3 @ w.t(), is_const=False),
    )
    c_rm3 = eg3.add(ENode("const", (), ("rm3",)), _tensor_meta(rm))
    c_rv3 = eg3.add(ENode("const", (), ("rv3",)), _tensor_meta(rv))
    eg3.add(
        ENode("batch_norm", (c_mm3, c_rm3, c_rv3), (0.1, eps, 1, 0, 0, 1, 1)),
        _tensor_meta(x3 @ w.t(), is_const=False),
    )
    assert eg3.saturate(["linear_bn_fold_no_affine"], max_iterations=2, node_limit=1000) == []


def test_trailing_scale_conv_and_linear_parity_and_guards() -> None:
    if not HAVE_RS:
        return
    torch.manual_seed(2)
    x = torch.randn(2, 3, 5, 5)
    w = torch.randn(4, 3, 3, 3)
    b = torch.randn(4)
    s = torch.tensor(0.5)
    y_ref = F.conv2d(x, w, b) * s

    eg = make_egraph()
    c_x = eg.add(ENode("input", (), ()), _tensor_meta(x, is_const=False))
    c_w = eg.add(ENode("const", (), ("w",)), _tensor_meta(w))
    c_b = eg.add(ENode("const", (), ("b",)), _tensor_meta(b))
    c_conv = eg.add(
        ENode("conv2d", (c_x, c_w, c_b), (1, 1, 0, 0, 1, 1, 1)),
        _tensor_meta(F.conv2d(x, w, b), is_const=False),
    )
    c_s = eg.add(ENode("const", (), (0.5,)), _tensor_meta(s))
    c_mul = eg.add(ENode("mul", (c_s, c_conv), ()), _tensor_meta(y_ref, is_const=False))
    base = {eg.find(c_w): w, eg.find(c_b): b, eg.find(c_s): s}

    fired = eg.saturate(["trailing_scale_conv_fold"], max_iterations=2, node_limit=1000)
    assert "trailing_scale_conv_fold" in fired
    folded_conv = next(n for n in eg.classes[eg.find(c_mul)].nodes if n.op == "conv2d")
    w_folded = _eval_weight_cid(eg, folded_conv.args[1], base)
    b_folded = _eval_weight_cid(eg, folded_conv.args[2], base)
    torch.testing.assert_close(F.conv2d(x, w_folded, b_folded), y_ref, rtol=1e-5, atol=1e-5)

    # Linear trailing scale
    xl = torch.randn(2, 5)
    wl = torch.randn(4, 5)
    bl = torch.randn(4)
    y_lin_ref = F.linear(xl, wl, bl) * s
    egl = make_egraph()
    cl_x = egl.add(ENode("input", (), ()), _tensor_meta(xl, is_const=False))
    cl_w = egl.add(ENode("const", (), ("wl",)), _tensor_meta(wl))
    cl_wt = egl.add(ENode("transpose", (cl_w,), (0, 1)), _tensor_meta(wl.t()))
    cl_b = egl.add(ENode("const", (), ("bl",)), _tensor_meta(bl))
    cl_mm = egl.add(ENode("matmul", (cl_x, cl_wt), ()), _tensor_meta(xl @ wl.t(), is_const=False))
    cl_lin = egl.add(ENode("add", (cl_mm, cl_b), ()), _tensor_meta(F.linear(xl, wl, bl), is_const=False))
    cl_s = egl.add(ENode("const", (), (0.5,)), _tensor_meta(s))
    cl_mul = egl.add(ENode("mul", (cl_lin, cl_s), ()), _tensor_meta(y_lin_ref, is_const=False))
    basel = {egl.find(cl_w): wl, egl.find(cl_b): bl, egl.find(cl_s): s}

    firedl = egl.saturate(["trailing_scale_linear_fold"], max_iterations=2, node_limit=1000)
    assert "trailing_scale_linear_fold" in firedl
    folded_add = next(n for n in egl.classes[egl.find(cl_mul)].nodes if n.op == "add")
    mm_node = next(n for n in egl.classes[egl.find(folded_add.args[0])].nodes if n.op == "matmul")
    wt_folded = _eval_weight_cid(egl, mm_node.args[1], basel)
    b_folded_l = _eval_weight_cid(egl, folded_add.args[1], basel)
    torch.testing.assert_close(xl @ wt_folded + b_folded_l, y_lin_ref, rtol=1e-5, atol=1e-5)


def test_film_bias_offset_and_affine_parity() -> None:
    if not HAVE_RS:
        return
    torch.manual_seed(3)
    c = torch.randn(2, 5)
    w = torch.randn(4, 5)
    b = torch.randn(4)
    one = torch.tensor(1.0)
    y_ref = one + F.linear(c, w, b).unsqueeze(1)

    eg = make_egraph()
    c_in = eg.add(ENode("input", (), ()), _tensor_meta(c, is_const=False))
    c_w = eg.add(ENode("const", (), ("w",)), _tensor_meta(w))
    c_wt = eg.add(ENode("transpose", (c_w,), (0, 1)), _tensor_meta(w.t()))
    c_b = eg.add(ENode("const", (), ("b",)), _tensor_meta(b))
    c_mm = eg.add(ENode("matmul", (c_in, c_wt), ()), _tensor_meta(c @ w.t(), is_const=False))
    c_lin = eg.add(ENode("add", (c_mm, c_b), ()), _tensor_meta(F.linear(c, w, b), is_const=False))
    c_unsq = eg.add(ENode("unsqueeze", (c_lin,), (1,)), _tensor_meta(F.linear(c, w, b).unsqueeze(1), is_const=False))
    c_one = eg.add(ENode("const", (), (1.0,)), _tensor_meta(one))
    c_out = eg.add(ENode("add", (c_one, c_unsq), ()), _tensor_meta(y_ref, is_const=False))
    base = {eg.find(c_wt): w.t(), eg.find(c_b): b, eg.find(c_one): one}

    fired = eg.saturate(["film_linear_bias_offset_fold"], max_iterations=2, node_limit=1000)
    assert "film_linear_bias_offset_fold" in fired
    unsq_node = next(n for n in eg.classes[eg.find(c_out)].nodes if n.op == "unsqueeze")
    add_node = next(n for n in eg.classes[eg.find(unsq_node.args[0])].nodes if n.op == "add")
    b_shifted = _eval_weight_cid(eg, add_node.args[1], base)
    torch.testing.assert_close((c @ w.t() + b_shifted).unsqueeze(1), y_ref, rtol=1e-5, atol=1e-5)

    # FiLM affine: conv * 2.0 + 0.5
    x = torch.randn(1, 3, 4, 4)
    wc = torch.randn(4, 3, 3, 3)
    bc = torch.randn(4)
    scale = torch.tensor(2.0)
    shift = torch.tensor(0.5)
    y_film_ref = F.conv2d(x, wc, bc) * scale + shift

    egf = make_egraph()
    cf_x = egf.add(ENode("input", (), ()), _tensor_meta(x, is_const=False))
    cf_w = egf.add(ENode("const", (), ("wcf",)), _tensor_meta(wc))
    cf_b = egf.add(ENode("const", (), ("bcf",)), _tensor_meta(bc))
    cf_conv = egf.add(ENode("conv2d", (cf_x, cf_w, cf_b), (1, 1, 0, 0, 1, 1, 1)), _tensor_meta(F.conv2d(x, wc, bc), is_const=False))
    cf_s = egf.add(ENode("const", (), (2.0,)), _tensor_meta(scale))
    cf_sh = egf.add(ENode("const", (), (0.5,)), _tensor_meta(shift))
    cf_mul = egf.add(ENode("mul", (cf_conv, cf_s), ()), _tensor_meta(F.conv2d(x, wc, bc) * scale, is_const=False))
    cf_add = egf.add(ENode("add", (cf_mul, cf_sh), ()), _tensor_meta(y_film_ref, is_const=False))
    basef = {egf.find(cf_w): wc, egf.find(cf_b): bc, egf.find(cf_s): scale, egf.find(cf_sh): shift}

    firedf = egf.saturate(["film_affine_fold"], max_iterations=2, node_limit=1000)
    assert "film_affine_fold" in firedf
    folded_conv = next(n for n in egf.classes[egf.find(cf_add)].nodes if n.op == "conv2d")
    w_f = _eval_weight_cid(egf, folded_conv.args[1], basef)
    b_f = _eval_weight_cid(egf, folded_conv.args[2], basef)
    torch.testing.assert_close(F.conv2d(x, w_f, b_f), y_film_ref, rtol=1e-5, atol=1e-5)
