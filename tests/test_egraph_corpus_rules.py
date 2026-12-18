# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""MKT-1826: Behavioral tests for ported external passes in unified e-graph mode."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

_TESTS_DIR = Path(__file__).resolve().parent
if str(_TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(_TESTS_DIR))

from corpus.builders import CORPUS  # noqa: E402
from corpus.runner import _entry_config, _entry_inputs  # noqa: E402

from markat.benchmark.oracle import OrtEpOracle  # noqa: E402
from markat.config import AlgebraicConfig, QuantizationConfig, SimplificationConfig, StructuralConfig  # noqa: E402
from markat.egraph._rs_bridge import (  # noqa: E402
    make_egraph,
    standard_rule_names,
    unified_ported_rule_names,
)
from markat.egraph.core import ClassMeta, ENode  # noqa: E402
from markat.egraph.lazy_weights import WeightRecipeEvaluator, propagate_weight_meta  # noqa: E402
from markat.ponnx.corpus_audit import AuditModelSpec, audit_model  # noqa: E402
from markat.simplifier import MarkatSimplifier  # noqa: E402


def _unified_cfg(*, enable_affine_folding: bool = True) -> SimplificationConfig:
    return SimplificationConfig(
        quantization=QuantizationConfig(enabled=False),
        structural=StructuralConfig(enabled=False),
        algebraic=AlgebraicConfig(
            enabled=True,
            enable_egraph=True,
            enable_affine_folding=enable_affine_folding,
            enable_block_templates=False,
            unified_egraph_mode=True,
        ),
        unified_egraph_mode=True,
        verify_numerics=True,
    )


def _legacy_cfg() -> SimplificationConfig:
    return SimplificationConfig(
        quantization=QuantizationConfig(enabled=False),
        structural=StructuralConfig(enabled=False),
        algebraic=AlgebraicConfig(
            enabled=True,
            enable_egraph=True,
            enable_block_templates=False,
            unified_egraph_mode=False,
        ),
        unified_egraph_mode=False,
        verify_numerics=True,
    )


def test_unified_ported_rule_names_and_tiers() -> None:
    """Ported rules are exposed without altering standard_rule_names()."""
    std = standard_rule_names()
    ported = unified_ported_rule_names()
    assert len(std) == 82 or len(std) == 57  # 57 when MARKAT_SLOT_ALGEBRA=0
    assert "detach_elision" in ported
    assert "layernorm_affine_absorption" in ported
    assert "per_channel_scale_linear_fold" in ported
    assert "conv_transpose_bn_fold" in ported
    assert "matmul_bias_horizontal_fuse" in ported
    for name in ported:
        assert name not in std


def test_unified_egraph_fires_conv_bn_conv_transpose_bn_and_per_channel_scale() -> None:
    """Conv+BN, ConvTranspose+BN, and per-channel Conv scale fold in unified_egraph_mode=True."""

    class _ConvBnModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv2d(3, 6, 3, padding=1)
            self.bn = nn.BatchNorm2d(6)
            self.register_buffer("scale", torch.full((1, 6, 1, 1), 0.5))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.bn(self.conv(x)) * self.scale

    class _ConvTransposeBnModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.deconv = nn.ConvTranspose2d(3, 6, 2, stride=2)
            self.bn = nn.BatchNorm2d(6)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.bn(self.deconv(x))

    torch.manual_seed(0)
    x = torch.randn(1, 3, 8, 8)

    m1 = _ConvBnModel().eval()
    gm1, rep1 = MarkatSimplifier(_unified_cfg()).simplify(m1, (x,))
    with torch.no_grad():
        torch.testing.assert_close(gm1(x), m1(x), atol=1e-4, rtol=1e-4)
    rules1 = [ev.rule_name for ev in rep1.rewrites if ev.phase == "algebraic_egraph"]
    assert any("conv_bn_fold" in r for r in rules1)

    m2 = _ConvTransposeBnModel().eval()
    gm2, rep2 = MarkatSimplifier(_unified_cfg()).simplify(m2, (x,))
    with torch.no_grad():
        torch.testing.assert_close(gm2(x), m2(x), atol=1e-4, rtol=1e-4)
    rules2 = [ev.rule_name for ev in rep2.rewrites if ev.phase == "algebraic_egraph"]
    assert any("conv_transpose_bn_fold" in r for r in rules2)

    # Disabled affine folding keeps Conv+BN untouched in legacy mode too.
    _, rep_no_fold = MarkatSimplifier(_unified_cfg(enable_affine_folding=False)).simplify(m1, (x,))
    rules_no_fold = [
        ev.rule_name for ev in rep_no_fold.rewrites if ev.phase == "algebraic_egraph"
    ]
    assert not any("conv_bn_fold" in r for r in rules_no_fold)


def test_unified_egraph_fires_detach_rmsnorm_and_horizontal_matmul() -> None:
    """detach_elision, rmsnorm_affine_absorption, and matmul_bias_horizontal_fuse fire cleanly."""

    class _DetachAndSiblingLinear(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.l1 = nn.Linear(8, 4)
            self.l2 = nn.Linear(8, 6)

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            xd = x.detach()
            return self.l1(xd), self.l2(xd)

    torch.manual_seed(1)
    x = torch.randn(2, 8)
    m = _DetachAndSiblingLinear().eval()
    gm_u, rep_u = MarkatSimplifier(_unified_cfg()).simplify(m, (x,))
    with torch.no_grad():
        y_sim = gm_u(x)
        y_ref = m(x)
        torch.testing.assert_close(y_sim[0], y_ref[0], atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(y_sim[1], y_ref[1], atol=1e-4, rtol=1e-4)
    rules = [ev.rule_name for ev in rep_u.rewrites if ev.phase == "algebraic_egraph"]
    assert any("detach_elision" in r for r in rules)
    assert any("matmul_bias_horizontal_fuse" in r for r in rules)

    # Legacy mode does not lift detach or run unified_ported_rule_names.
    _, rep_leg = MarkatSimplifier(_legacy_cfg()).simplify(m, (x,))
    leg_rules = [ev.rule_name for ev in rep_leg.rewrites if ev.phase == "algebraic_egraph"]
    assert not any("detach_elision" in r for r in leg_rules)

    if hasattr(nn, "RMSNorm"):
        class _RmsLinear(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.rms = nn.RMSNorm(8)
                self.fc = nn.Linear(8, 4)

            def forward(self, inp: torch.Tensor) -> torch.Tensor:
                return self.fc(self.rms(inp))

        m_rms = _RmsLinear().eval()
        gm_rms, rep_rms = MarkatSimplifier(_unified_cfg()).simplify(m_rms, (x,))
        with torch.no_grad():
            torch.testing.assert_close(gm_rms(x), m_rms(x), atol=1e-4, rtol=1e-4)
        rms_rules = [
            ev.rule_name for ev in rep_rms.rewrites if ev.phase == "algebraic_egraph"
        ]
        assert any("rmsnorm_affine_absorption" in r for r in rms_rules)


def test_corpus_arch04_missed_rewrites_closed_with_ort_parity() -> None:
    """arch04_dinov2_layerscale closes its missed_rewrites gap and passes ORT parity."""
    entry = CORPUS["arch04_dinov2_layerscale"]
    torch.manual_seed(entry.seed)
    spec = AuditModelSpec(
        name="arch04_dinov2_layerscale",
        family=entry.family,
        config_kind=entry.config_kind,
        seed=entry.seed,
        build=entry.build,
        inputs=_entry_inputs(entry),
        config=_entry_config(entry.config_kind),
        dynamic_shapes=entry.dynamic_shapes,
    )
    oracle = OrtEpOracle(
        providers=["CPUExecutionProvider"],
        adaptive_warmup=False,
        warmup_cv_threshold=0.5,
    )
    res = audit_model(spec, oracle=oracle, max_k=3, budget=3)
    assert res.passed is True
    assert res.missed_rewrites == ()
    assert res.ort_max_abs_diff is not None and res.ort_max_abs_diff < 1e-4


def test_w_fold_bn_channel_axis_and_boundary_guards() -> None:
    """Verify w_fold_bn channel_axis=1 evaluation and out-of-range axis guard."""
    w = torch.randn(3, 6, 2, 2)
    g = torch.randn(6)
    rv = torch.rand(6) + 0.5
    ev = WeightRecipeEvaluator({"w": w, "g": g, "rv": rv})
    eg = make_egraph()
    cw = eg.add(ENode("w_ref", (), ("w",)), ClassMeta(shape=(3, 6, 2, 2), dtype=torch.float32, is_const=True))
    cg = eg.add(ENode("w_ref", (), ("g",)), ClassMeta(shape=(6,), dtype=torch.float32, is_const=True))
    crv = eg.add(ENode("w_ref", (), ("rv",)), ClassMeta(shape=(6,), dtype=torch.float32, is_const=True))
    node_ok = ENode("w_fold_bn", (cw, cg, crv), (1e-5, 1))
    out = ev.evaluate_node(node_ok, lambda cid: {cw: w, cg: g, crv: rv}[cid])
    expected = w * (g * torch.rsqrt(rv + 1e-5)).view(1, 6, 1, 1)
    torch.testing.assert_close(out, expected)

    bad_meta = propagate_weight_meta(
        ENode("w_fold_bn", (cw, cg, crv), (1e-5, 9)),
        (
            ClassMeta(shape=(3, 6, 2, 2), dtype=torch.float32, is_const=True),
            ClassMeta(shape=(6,), dtype=torch.float32, is_const=True),
            ClassMeta(shape=(6,), dtype=torch.float32, is_const=True),
        ),
    )
    assert bad_meta.conflict is not None and "channel_axis" in bad_meta.conflict


def test_unified_module_lifting_and_audit_token_boundaries() -> None:
    """Cover _is_unified_liftable_module guards, Conv1d/Conv3d/LayerNorm lifting, and _unified_tokens."""
    from markat.egraph.pass_runner import _is_unified_liftable_module
    from markat.ponnx.corpus_audit import _unified_tokens

    assert _unified_tokens({"algebraic_egraph:conv_bn_fold": 0, "a:b+c": 2}) == {"b", "c"}

    conv_train = nn.Conv2d(3, 3, 1).train()
    assert _is_unified_liftable_module(conv_train) is False
    conv_meta = nn.Conv2d(3, 3, 1).eval().to("meta")
    assert _is_unified_liftable_module(conv_meta) is False
    conv_bad_b = nn.Conv2d(3, 3, 1).eval()
    conv_bad_b.bias = nn.Parameter(conv_bad_b.bias.detach().half())
    assert _is_unified_liftable_module(conv_bad_b) is False
    bn_no_stats = nn.BatchNorm2d(3, track_running_stats=False).eval()
    assert _is_unified_liftable_module(bn_no_stats) is False
    bn_meta = nn.BatchNorm2d(3).eval().to("meta")
    assert _is_unified_liftable_module(bn_meta) is False
    ln_meta = nn.LayerNorm(4).eval().to("meta")
    assert _is_unified_liftable_module(ln_meta) is False
    assert _is_unified_liftable_module(nn.ReLU().eval()) is False
    if hasattr(nn, "RMSNorm"):
        rms_meta = nn.RMSNorm(4).eval().to("meta")
        assert _is_unified_liftable_module(rms_meta) is False

    from markat.config import HardwareProfile
    from markat.cost_model import RooflineCostModel
    from markat.egraph.pass_runner import _is_detach_node, _make_enode_cost_fn
    import torch.fx as fx
    g_det = fx.Graph()
    p_det = g_det.placeholder("x")
    n_det_kw = g_det.call_method("detach", (p_det,), {"bad": 1})
    assert _is_detach_node(n_det_kw) is False
    eg_c = make_egraph()
    c_x = eg_c.add(ENode("leaf", (), ("x",)), ClassMeta(shape=(2, 8), dtype=torch.float32))
    c_w = eg_c.add(ENode("leaf", (), ("w",)), ClassMeta(shape=(8,), dtype=torch.float32, is_const=True))
    cost_fn = _make_enode_cost_fn(RooflineCostModel(HardwareProfile()))
    import math
    assert math.isinf(cost_fn(ENode("decomposed_rms", (c_x, c_w)), eg_c))

    class _Conv1dAndLn(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.c1 = nn.Conv1d(4, 4, 1, bias=False)
            self.bn1 = nn.BatchNorm1d(4)
            self.ln = nn.LayerNorm(4)
            self.fc = nn.Linear(4, 4)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            y = self.bn1(self.c1(x)).transpose(1, 2)
            return self.fc(self.ln(y))

    torch.manual_seed(2)
    m = _Conv1dAndLn().eval()
    inp = torch.randn(1, 4, 6)
    gm_out, rep_out = MarkatSimplifier(_unified_cfg()).simplify(m, (inp,))
    with torch.no_grad():
        torch.testing.assert_close(gm_out(inp), m(inp), atol=1e-4, rtol=1e-4)
    rules = [ev.rule_name for ev in rep_out.rewrites if ev.phase == "algebraic_egraph"]
    assert any("conv_bn_fold" in r for r in rules)
    assert any("layernorm_affine_absorption" in r for r in rules)

    from markat.egraph.pass_runner import _resolve_static_fx
    import operator
    g_s = fx.Graph()
    ph_s = g_s.placeholder("x")
    ga_s = g_s.get_attr("a")
    add_s = g_s.call_function(operator.add, (ga_s, ga_s))
    neg_s = g_s.call_function(operator.neg, (ga_s,))
    dyn_s = g_s.call_function(operator.add, (ph_s, ga_s))
    mod_s = nn.Module()
    mod_s.register_buffer("a", torch.tensor([2.0]))
    gm_s = fx.GraphModule(mod_s, g_s)
    assert _resolve_static_fx(gm_s, "bad") is None
    assert _resolve_static_fx(gm_s, dyn_s) is None
    torch.testing.assert_close(_resolve_static_fx(gm_s, add_s), torch.tensor([4.0]))
    torch.testing.assert_close(_resolve_static_fx(gm_s, neg_s), torch.tensor([-2.0]))


