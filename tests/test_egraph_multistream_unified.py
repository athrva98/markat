# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Tests for MKT-1806: Tier-2 multi-stream zipper e-graph rules and unified simplifier mode."""

from __future__ import annotations

from typing import Any

import pytest
import torch
import torch.fx as fx
import torch.nn as nn

from markat.config import AlgebraicConfig, SimplificationConfig
from markat.egraph import _rs_bridge
from markat.egraph.core import ClassMeta, ENode
from markat.egraph.scheduler import RuleClass, classify_rule
from markat.simplifier import (
    MarkatSimplifier,
    _normalize_calibration_batches,
    _normalize_input_tuple,
    simplify,
)


MULTISTREAM_ZIPPER_RULES = (
    "multistream_zipper_linear_batch",
    "multistream_zipper_linear_bias_batch",
    "multistream_zipper_conv1d_batch",
    "multistream_zipper_conv1d_bias_batch",
    "multistream_zipper_conv2d_batch",
    "multistream_zipper_conv2d_bias_batch",
    "multistream_zipper_layer_norm_batch",
    "multistream_zipper_rms_norm_batch",
    "multistream_zipper_whole_block_batch",
    "multistream_zipper_unbatch",
)


class _SharedStemMultiCameraNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Linear(8, 8)
        self.head = nn.Linear(16, 4)

    def forward(self, cam0: torch.Tensor, cam1: torch.Tensor) -> torch.Tensor:
        f0 = torch.relu(self.stem(cam0))
        f1 = torch.relu(self.stem(cam1))
        return self.head(torch.cat([f0, f1], dim=-1))


class _DistinctStemMultiCameraNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stem0 = nn.Linear(8, 8)
        self.stem1 = nn.Linear(8, 8)
        self.head = nn.Linear(16, 4)

    def forward(self, cam0: torch.Tensor, cam1: torch.Tensor) -> torch.Tensor:
        f0 = torch.relu(self.stem0(cam0))
        f1 = torch.relu(self.stem1(cam1))
        return self.head(torch.cat([f0, f1], dim=-1))


def test_unified_egraph_mode_config_flags_sync_and_default_true() -> None:
    default_alg = AlgebraicConfig()
    default_cfg = SimplificationConfig()
    assert default_alg.unified_egraph_mode is True
    assert default_cfg.unified_egraph_mode is True
    assert default_cfg.algebraic.unified_egraph_mode is True

    with pytest.warns(DeprecationWarning, match="unified_egraph_mode=False is deprecated"):
        from_top = SimplificationConfig(unified_egraph_mode=False)
    assert from_top.unified_egraph_mode is False
    assert from_top.algebraic.unified_egraph_mode is False

    with pytest.warns(DeprecationWarning, match="unified_egraph_mode=False is deprecated"):
        from_alg = SimplificationConfig(algebraic=AlgebraicConfig(unified_egraph_mode=False))
    assert from_alg.unified_egraph_mode is False
    assert from_alg.algebraic.unified_egraph_mode is False

    # Post-init mutation of top-level flag emits DeprecationWarning and still runs unified mode.
    post_mut = SimplificationConfig()
    post_mut.unified_egraph_mode = False
    post_mut.quantization.enabled = False
    m = _SharedStemMultiCameraNet().eval()
    c0, c1 = torch.randn(2, 8), torch.randn(2, 8)
    with pytest.warns(DeprecationWarning, match="unified_egraph_mode=False is deprecated"):
        _, post_rep = simplify(m, example_inputs=(c0, c1), calibration_data=[(c0, c1)], config=post_mut)
    assert "multistream" not in post_rep.cost_attribution
    assert "structural_attention" not in post_rep.cost_attribution


def test_multistream_zipper_rules_registered_as_tier2_and_guard_distinct_weights() -> None:
    zipper_names = _rs_bridge.multistream_zipper_rule_names()
    assert set(zipper_names) == set(MULTISTREAM_ZIPPER_RULES)
    for rule in MULTISTREAM_ZIPPER_RULES:
        assert classify_rule(rule) is RuleClass.BRIDGE
        assert _rs_bridge.classify_rule_tier(rule) == "tier2"

    all_names = [*_rs_bridge.standard_rule_names(), *zipper_names]

    eg = _rs_bridge.make_egraph()
    s0 = eg.add(
        ENode("var", (), ("s0",)),
        ClassMeta(shape=(2, 8), dtype="torch.float32"),
    )
    s1 = eg.add(
        ENode("var", (), ("s1",)),
        ClassMeta(shape=(2, 8), dtype="torch.float32"),
    )
    w_shared = eg.add(
        ENode("w_ref", (), ("stem.weight",)),
        ClassMeta(shape=(4, 8), dtype="torch.float32", is_const=True),
    )
    w_other = eg.add(
        ENode("w_ref", (), ("other.weight",)),
        ClassMeta(shape=(4, 8), dtype="torch.float32", is_const=True),
    )
    y0 = eg.add(
        ENode("linear", (s0, w_shared), ()),
        ClassMeta(shape=(2, 4), dtype="torch.float32"),
    )
    y1 = eg.add(
        ENode("linear", (s1, w_shared), ()),
        ClassMeta(shape=(2, 4), dtype="torch.float32"),
    )
    y_distinct = eg.add(
        ENode("linear", (s0, w_other), ()),
        ClassMeta(shape=(2, 4), dtype="torch.float32"),
    )

    triggered = eg.saturate_stratified(
        list(all_names),
        tier1_max_iterations=4,
        tier1_node_limit=5000,
        tier2_max_iterations=4,
        tier2_node_limit=5000,
    )
    assert "multistream_zipper_linear_batch" in triggered

    y0_ops = {n.op for n in eg.classes[eg.find(y0)].nodes}
    y1_ops = {n.op for n in eg.classes[eg.find(y1)].nodes}
    yd_ops = {n.op for n in eg.classes[eg.find(y_distinct)].nodes}
    assert {"linear", "unbind"} <= y0_ops
    assert {"linear", "unbind"} <= y1_ops
    assert "unbind" not in yd_ops


def test_simplifier_legacy_and_unified_modes_preserve_numerics_and_skip_external_passes() -> None:
    torch.manual_seed(7)
    model = _SharedStemMultiCameraNet().eval()
    cam0 = torch.randn(2, 8)
    cam1 = torch.randn(2, 8)
    with torch.no_grad():
        ref = model(cam0, cam1)

    with pytest.warns(DeprecationWarning, match="unified_egraph_mode=False is deprecated"):
        legacy_cfg = SimplificationConfig(unified_egraph_mode=False)
    legacy_cfg.quantization.enabled = False
    legacy_gm, legacy_report = simplify(
        model,
        example_inputs=(cam0, cam1),
        calibration_data=[(cam0, cam1)],
        config=legacy_cfg,
    )
    assert "multistream" not in legacy_report.cost_attribution
    assert "structural_attention" not in legacy_report.cost_attribution

    unified_cfg = SimplificationConfig(unified_egraph_mode=True)
    unified_cfg.quantization.enabled = False
    unified_cfg.algebraic.enable_block_templates = False
    unified_gm, unified_report = simplify(
        model,
        example_inputs=(cam0, cam1),
        calibration_data=[(cam0, cam1)],
        config=unified_cfg,
    )
    assert "multistream" not in unified_report.cost_attribution
    assert "structural_attention" not in unified_report.cost_attribution
    assert unified_report.cost_attribution["algebraic"].counters.get("egraph_calls", 0) >= 1

    with torch.no_grad():
        legacy_out = legacy_gm(cam0, cam1)
        unified_out = unified_gm(cam0, cam1)
    assert torch.allclose(legacy_out, ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(unified_out, ref, atol=1e-5, rtol=1e-5)


def test_unified_mode_handles_distinct_weights_disabled_egraph_and_skipped_resynth() -> None:
    torch.manual_seed(11)
    distinct_model = _DistinctStemMultiCameraNet().eval()
    cam0 = torch.randn(2, 8)
    cam1 = torch.randn(2, 8)
    with torch.no_grad():
        ref = distinct_model(cam0, cam1)

    # 1. Unified mode with structural & quantization disabled (skips resynthesis).
    class _AddmmModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.randn(8, 4))
            self.b = nn.Parameter(torch.randn(4))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.addmm(self.b, x, self.w)

    addmm_model = _AddmmModel().eval()
    x_in = torch.randn(2, 8)
    with torch.no_grad():
        addmm_ref = addmm_model(x_in)

    cfg_no_resynth = SimplificationConfig(frontend="fx", unified_egraph_mode=True)
    cfg_no_resynth.algebraic.enable_egraph = False
    cfg_no_resynth.structural.enabled = False
    cfg_no_resynth.quantization.enabled = False
    gm_no_resynth, rep_no_resynth = MarkatSimplifier(cfg_no_resynth).simplify(
        addmm_model,
        example_inputs=(x_in,),
        calibration_data=[(x_in,)],
    )
    assert any(
        ev.rule_name == "linear_resynthesis_skipped" for ev in rep_no_resynth.rewrites
    )
    with torch.no_grad():
        assert torch.allclose(gm_no_resynth(x_in), addmm_ref, atol=1e-5, rtol=1e-5)

    # 2. Unified mode with enable_egraph=False and quantization enabled.
    cfg_no_eg = SimplificationConfig(unified_egraph_mode=True)
    cfg_no_eg.algebraic.enable_egraph = False
    cfg_no_eg.structural.enabled = False
    cfg_no_eg.quantization.enabled = False
    gm_no_eg, rep_no_eg = MarkatSimplifier(cfg_no_eg).simplify(
        distinct_model,
        example_inputs=(cam0, cam1),
    )
    assert rep_no_eg.template_stats is None
    with torch.no_grad():
        assert torch.allclose(gm_no_eg(cam0, cam1), ref, atol=1e-5, rtol=1e-5)

    # 3. Unified mode with export frontend and quantization enabled (exercises post-splice resynthesis).
    cfg_quant = SimplificationConfig(frontend="export", unified_egraph_mode=True)
    cfg_quant.structural.enabled = False
    cfg_quant.quantization.enabled = True
    gm_quant, rep_quant = MarkatSimplifier(cfg_quant).simplify(
        distinct_model,
        example_inputs=(cam0, cam1),
        calibration_data=[(cam0, cam1)],
    )
    assert rep_quant.after is not None
    with torch.no_grad():
        assert torch.allclose(gm_quant(cam0, cam1), ref, atol=1e-1, rtol=1e-1)


def test_simplifier_input_normalization_and_calibration_only_entry() -> None:
    t = torch.randn(2, 4)
    assert _normalize_input_tuple([t]) == (t,)
    assert _normalize_input_tuple(42) == (42,)
    assert _normalize_calibration_batches([None, [t]], None) == [(t,)]

    model = nn.Sequential(nn.Linear(4, 4), nn.ReLU()).eval()
    cfg = SimplificationConfig(frontend="fx")
    cfg.quantization.enabled = False
    with torch.no_grad():
        ref = model(t)
    gm, report = simplify(
        model,
        example_inputs=None,
        calibration_data=[(t,)],
        config=cfg,
    )
    assert report.after is not None
    with torch.no_grad():
        assert torch.allclose(gm(t), ref, atol=1e-5, rtol=1e-5)


def test_simplifier_calibration_cache_empty_param_and_region_toggles() -> None:
    class _EmptyParamNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.empty = nn.Parameter(torch.empty(0))
            self.proj = nn.Linear(4, 4)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.proj(x) + self.empty.sum()

    torch.manual_seed(3)
    model = _EmptyParamNet().eval()
    x = torch.randn(2, 4)
    with torch.no_grad():
        ref = model(x)

    cfg = SimplificationConfig(frontend="fx")
    cfg.structural.enabled = True
    cfg.structural.enable_block_diagonal_linear = False
    cfg.structural.enable_low_rank_svd = False
    cfg.quantization.enabled = True
    cfg.algebraic.enable_constant_folding = False
    cfg.algebraic.enable_affine_folding = False

    cache: dict[Any, Any] = {}
    simplifier = MarkatSimplifier(cfg, calibration_cache=cache)

    gm1, rep1 = simplifier.simplify(model, example_inputs=(x,), calibration_data=[(x,)])
    assert len(cache) == 1
    assert rep1.after is not None
    with torch.no_grad():
        assert torch.allclose(gm1(x), ref, atol=1e-1, rtol=1e-1)

    gm2, rep2 = simplifier.simplify(model, example_inputs=(x,), calibration_data=[(x,)])
    assert len(cache) == 1
    assert rep2.after is not None
    with torch.no_grad():
        assert torch.allclose(gm2(x), ref, atol=1e-1, rtol=1e-1)

    # Non-tensor batch element and empty parameter in cache key builder.
    key_with_non_tensor = simplifier._calibration_cache_key(
        fx.symbolic_trace(model), [(x, "meta")]
    )
    assert isinstance(key_with_non_tensor, tuple)

    # _simplify_region with constant folding and affine folding disabled.
    class _IdentityAdd(nn.Module):
        def forward(self, v: torch.Tensor) -> torch.Tensor:
            return v + 0

    sub_gm = fx.symbolic_trace(_IdentityAdd())
    region_events = simplifier._simplify_region(sub_gm)
    assert isinstance(region_events, list)

    # Graph with no tensor output skips baseline_outputs capture and profile.reference_outputs.
    g = fx.Graph()
    px = g.placeholder("x")
    _ = px
    g.output(())
    empty_out_gm = fx.GraphModule(nn.Module(), g)
    _, empty_rep = MarkatSimplifier(cfg).simplify(
        empty_out_gm,
        example_inputs=(x,),
        calibration_data=[(x,)],
    )
    assert empty_rep.after is not None


def test_resolve_static_fx_handles_pure_tensor_ops_and_rejects_dynamic() -> None:
    import operator
    from markat.egraph.pass_runner import _resolve_static_fx

    class _Dummy(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.arange(12, dtype=torch.float32).reshape(3, 4))
            self.s = nn.Parameter(torch.full((2, 2), 2.0))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x

    mod = _Dummy().eval()
    g = fx.Graph()
    px = g.placeholder("x")
    gw = g.get_attr("w")
    gs = g.get_attr("s")
    narrowed = g.call_function(torch.narrow, (gw, 1, 0, 2))
    transposed = g.call_function(torch.transpose, (narrowed, 0, 1))
    reshaped = g.call_function(torch.reshape, (transposed, (2, 3)))
    sliced = g.call_function(torch.narrow, (reshaped, 1, 0, 2))
    scaled = g.call_function(operator.mul, (sliced, gs))
    cat_node = g.call_function(torch.cat, ((scaled, gs),), {"dim": 0})
    dyn_narrow = g.call_function(torch.narrow, (px, 1, 0, 2))
    g.output(cat_node)
    gm = fx.GraphModule(mod, g)

    resolved = _resolve_static_fx(gm, cat_node)
    assert resolved is not None
    expected = torch.cat(
        (mod.w.narrow(1, 0, 2).transpose(0, 1).reshape(2, 3).narrow(1, 0, 2) * mod.s, mod.s),
        dim=0,
    )
    torch.testing.assert_close(resolved, expected)
    assert _resolve_static_fx(gm, dyn_narrow) is None
    assert _resolve_static_fx(gm, None) is None


def test_resynthesize_conv2d_modules_happy_and_boundary() -> None:
    from markat.egraph.pass_runner import resynthesize_conv2d_modules

    class _WeightHolder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv_weight = nn.Parameter(torch.randn(4, 3, 3, 3))
            self.conv_bias = nn.Parameter(torch.randn(4))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x

    holder = _WeightHolder().eval()
    g = fx.Graph()
    px = g.placeholder("x")
    gw = g.get_attr("conv_weight")
    gb = g.get_attr("conv_bias")
    c_static = g.call_function(
        torch.nn.functional.conv2d,
        (px, gw, gb),
        {"stride": (1, 1), "padding": (1, 1), "dilation": (1, 1), "groups": 1},
    )
    c_static2 = g.call_function(
        torch.nn.functional.conv2d,
        (c_static, torch.randn(4, 4, 1, 1)),
    )
    g.output(c_static2)
    gm = fx.GraphModule(holder, g)

    x = torch.randn(1, 3, 8, 8)
    with torch.no_grad():
        ref_static = torch.nn.functional.conv2d(x, holder.conv_weight, holder.conv_bias, stride=1, padding=1)
        ref = torch.nn.functional.conv2d(ref_static, c_static2.args[1])

    converted = resynthesize_conv2d_modules(gm)
    assert converted == 2
    convs = [m for m in gm.modules() if type(m) is nn.Conv2d]
    assert len(convs) == 2
    with torch.no_grad():
        assert torch.allclose(gm(x), ref, atol=1e-5, rtol=1e-5)

    # Boundary/invalid inputs: dynamic weight, invalid padding/stride/groups/bias/args must decline cleanly.
    g_bad = fx.Graph()
    bx = g_bad.placeholder("x")
    bw = g_bad.placeholder("dyn_w")
    bgw = g_bad.get_attr("conv_weight")
    b_missing = g_bad.get_attr("conv_weight")
    b1 = g_bad.call_function(torch.nn.functional.conv2d, (bx, bw))
    b2 = g_bad.call_function(torch.nn.functional.conv2d, (b1, bgw), {"padding": "invalid_pad"})
    b3 = g_bad.call_function(torch.nn.functional.conv2d, (b2, bgw), {"unknown": 1})
    b4 = g_bad.call_function(torch.nn.functional.conv2d, (b3,))
    b5 = g_bad.call_function(torch.nn.functional.conv2d, ("not_a_node", bgw))
    b6 = g_bad.call_function(torch.nn.functional.conv2d, (b3, b_missing))
    b7 = g_bad.call_function(torch.nn.functional.conv2d, (b3, bgw, torch.randn(2)))
    b8 = g_bad.call_function(torch.nn.functional.conv2d, (b3, bgw), {"stride": "bad"})
    b9 = g_bad.call_function(torch.nn.functional.conv2d, (b3, bgw), {"padding": (1, 2, 3)})
    b10 = g_bad.call_function(torch.nn.functional.conv2d, (b3, bgw), {"groups": 3})
    g_bad.output((b4, b5, b6, b7, b8, b9, b10))
    gm_bad = fx.GraphModule(_WeightHolder().eval(), g_bad)
    b_missing.target = "missing_weight"
    assert resynthesize_conv2d_modules(gm_bad) == 0

    # Valid stride=None, padding="same", and direct weight with .bias get_attr naming.
    g_same = fx.Graph()
    sx = g_same.placeholder("x")
    sb = g_same.get_attr("conv_bias")
    s1 = g_same.call_function(
        torch.nn.functional.conv2d,
        (sx, torch.randn(4, 3, 3, 3), sb),
        {"stride": None, "padding": "same"},
    )
    g_same.output(s1)
    gm_same = fx.GraphModule(_WeightHolder().eval(), g_same)
    assert resynthesize_conv2d_modules(gm_same) == 1


def test_unified_conv_bn_fold_resynthesizes_for_quantization_planning() -> None:
    class _ConvBN(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False)
            self.bn = nn.BatchNorm2d(64)
            self.relu = nn.ReLU()
            self.pool = nn.AdaptiveAvgPool2d(1)
            self.fc = nn.Linear(64, 32)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.relu(self.bn(self.conv(x)))
            return self.fc(self.pool(h).flatten(1))

    torch.manual_seed(11)
    model = _ConvBN().eval()
    model.bn.running_mean.uniform_(-0.2, 0.2)
    model.bn.running_var.uniform_(0.5, 1.5)
    x = torch.randn(2, 32, 16, 16)
    cfg = SimplificationConfig(unified_egraph_mode=True)
    cfg.structural.enabled = False
    cfg.quantization.enabled = True
    cfg.quantization.quantize_conv2d = True
    gm, report = simplify(
        model,
        example_inputs=(x,),
        calibration_data=[(x,), (torch.randn(2, 32, 16, 16),)],
        config=cfg,
    )
    assert not any(isinstance(m, nn.BatchNorm2d) for m in gm.modules())
    assert len(report.quantization_map) == 2
    assert any(d.module_type == "Conv2d" for d in report.quantization_map.values())
    quant_events = [e for e in report.rewrites if e.phase == "quantization"]
    assert quant_events and "2 Linear/Conv2d op(s)" in quant_events[0].description


def test_unified_mode_qkv_fusion_rope_and_identity_cleanup() -> None:
    """Unified mode fuses QKV projections, lowers RoPE slice-writes, and removes Identity."""
    from types import SimpleNamespace
    import markat
    from scripts.real_model_gate import fusion_event_count

    class _SmolVLALikeStep(nn.Module):
        def __init__(self, d: int = 64) -> None:
            super().__init__()
            self.id = nn.Identity()
            self.ln = nn.LayerNorm(d)
            self.q = nn.Linear(d, d)
            self.k = nn.Linear(d, d)
            self.v = nn.Linear(d, d)

        def forward(
            self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            h = self.ln(self.id(x))
            q, k, v = self.q(h), self.k(h), self.v(h)
            half = q.shape[-1] // 2
            q_rot = torch.empty_like(q)
            q_rot[..., :half] = q[..., :half] * cos - q[..., half:] * sin
            q_rot[..., half:] = q[..., half:] * cos + q[..., :half] * sin
            return q_rot, k, v

    torch.manual_seed(1828)
    model = _SmolVLALikeStep().eval()
    x = torch.randn(2, 16, 64)
    cos = torch.randn(2, 16, 32)
    sin = torch.randn(2, 16, 32)
    with torch.no_grad():
        ref = model(x, cos, sin)

    cfg = SimplificationConfig()
    cfg.quantization.enabled = False
    gm, report = simplify(model, example_inputs=(x, cos, sin), config=cfg)
    assert "structural_attention" not in report.cost_attribution
    assert not any(isinstance(m, nn.Identity) for m in gm.modules())
    rules = {e.rule_name for e in report.rewrites}
    assert "identity_and_cse" in rules
    assert "rope_slice_writes_to_cat" in rules
    assert any(
        "matmul_horizontal_fuse" in r
        or "horizontal_linear" in r
        or "sibling_linear_fusion" in r
        for r in rules
    )

    proto, export_report = markat.export_onnx(gm, (x, cos, sin), verify_ort=True)
    assert export_report.onnx_checker_passed is True
    op_types = [node.op_type for node in proto.graph.node]
    assert op_types.count("ScatterND") == 0
    assert op_types.count("Identity") == 0
    assert op_types.count("MatMul") == 1
    assert op_types.count("Split") >= 1

    hoist_stub = SimpleNamespace(
        scene_encoder_report=SimpleNamespace(rewrites=[]),
        denoise_step_report=report,
    )
    assert fusion_event_count(hoist_stub) >= 1

    with torch.no_grad():
        out = gm(x, cos, sin)
    for o, r in zip(out, ref):
        assert torch.allclose(o, r, atol=1e-4, rtol=1e-4)

    # Also verify float16 3-way GQA QKV + 2-way gate/up projections under torch.export.
    class _Float16GQA(nn.Module):
        def __init__(self, d: int = 128, kv_d: int = 64, mlp_d: int = 256) -> None:
            super().__init__()
            self.ln1 = nn.LayerNorm(d)
            self.q = nn.Linear(d, d, bias=False)
            self.k = nn.Linear(d, kv_d, bias=False)
            self.v = nn.Linear(d, kv_d, bias=False)
            self.ln2 = nn.LayerNorm(d)
            self.gate = nn.Linear(d, mlp_d, bias=False)
            self.up = nn.Linear(d, mlp_d, bias=False)
            self.down = nn.Linear(mlp_d, d, bias=False)

        def forward(self, h_in: torch.Tensor) -> tuple[torch.Tensor, ...]:
            h1 = self.ln1(h_in)
            q, k, v = self.q(h1), self.k(h1), self.v(h1)
            h2 = self.ln2(h_in)
            mlp = self.down(torch.nn.functional.silu(self.gate(h2)) * self.up(h2))
            return q, k, v, mlp

    gqa_model = _Float16GQA().eval().half()
    h_in = torch.randn(1, 16, 128, dtype=torch.float16)
    gqa_cfg = SimplificationConfig(frontend="export")
    gqa_cfg.quantization.enabled = False
    gqa_gm, gqa_rep = simplify(gqa_model, example_inputs=(h_in,), config=gqa_cfg)
    gqa_rules = {e.rule_name for e in gqa_rep.rewrites}
    assert any(
        "sibling_linear_fusion" in r or "horizontal_linear" in r or "matmul_horizontal_fuse" in r
        for r in gqa_rules
    )
    with torch.no_grad():
        for o, r in zip(gqa_gm(h_in), gqa_model(h_in)):
            assert torch.allclose(o, r, atol=1e-2, rtol=1e-2)

    # Pure QKV e-graph fusion emits Split (>=1) and zero Slice ops in ONNX.
    class _PureQKV(nn.Module):
        def __init__(self, d: int = 64) -> None:
            super().__init__()
            self.ln = nn.LayerNorm(d)
            self.q = nn.Linear(d, d)
            self.k = nn.Linear(d, d)
            self.v = nn.Linear(d, d)

        def forward(self, x_in: torch.Tensor) -> tuple[torch.Tensor, ...]:
            h = self.ln(x_in)
            return self.q(h), self.k(h), self.v(h)

    qkv_m = _PureQKV().eval()
    qkv_x = torch.randn(2, 8, 64)
    qkv_cfg = SimplificationConfig()
    qkv_cfg.quantization.enabled = False
    qkv_gm, _ = simplify(qkv_m, example_inputs=(qkv_x,), config=qkv_cfg)
    qkv_proto, qkv_exp = markat.export_onnx(qkv_gm, (qkv_x,), verify_ort=True)
    assert qkv_exp.onnx_checker_passed is True
    qkv_ops = [n.op_type for n in qkv_proto.graph.node]
    assert qkv_ops.count("Split") >= 1
    assert qkv_ops.count("Slice") == 0

    # Boundary: non-partitioning / invalid narrows are not coalesced.
    from markat.egraph.pass_runner import _coalesce_contiguous_narrows_to_split

    g = fx.Graph()
    px = g.placeholder("x")
    px.meta["markat_shape"] = (2, 16)
    n0 = g.call_function(torch.narrow, (px, 1, 0, 4))
    n1 = g.call_function(torch.narrow, (px, 1, 8, 4))
    n_kw = g.call_function(torch.narrow, (px, 1, 0, 4), {"dummy": 1})
    n_bad_dim = g.call_function(torch.narrow, (px, 5, 0, 4))
    n_bad_dim2 = g.call_function(torch.narrow, (px, 5, 4, 4))
    g.output((n0, n1, n_kw, n_bad_dim, n_bad_dim2))
    assert _coalesce_contiguous_narrows_to_split(fx.GraphModule(nn.Module(), g)) == 0
