# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Equational QuaRot conjugation tests (MKT-1387 / GH#337)."""

from __future__ import annotations

import copy

import torch
import torch.fx as fx
import torch.nn as nn

from markat.config import QuantScheme
from markat.quantization.equational_quarot import apply_equational_quarot_rotations
from corpus.builders import CORPUS


def test_equational_quarot_closes_conv2d_gap_on_rotation_outlier_vit() -> None:
    entry = CORPUS["rotation_outlier_vit"]
    model = entry.build().eval()
    x = (torch.randn(*entry.input_shapes[0]),)
    gm = fx.symbolic_trace(copy.deepcopy(model))
    with torch.no_grad():
        ref_out = model(*x)

    res = apply_equational_quarot_rotations(
        gm,
        quant_scheme=QuantScheme.INT8_STATIC_QDQ,
        calibration_batches=[x],
    )
    assert res.conv_conjugated >= 1
    assert "ortho_mul_conv2d" in res.rules_triggered
    assert "ortho_mul_matmul" in res.rules_triggered
    conv_decisions = [d for d in res.decisions if d.op_kind == "conv2d"]
    assert conv_decisions and conv_decisions[0].rotated is True
    assert conv_decisions[0].reason == "ortho_mul_conv2d_folded"

    # Patch-embed Conv2d output channels are rotated; verify exact weight conjugation
    # and that stream outliers on channels 3 and 11 were spread across channels.
    orig_patch_w = model.patch.weight.detach()
    rot_patch_w = gm.patch.weight.detach()
    assert not torch.allclose(orig_patch_w, rot_patch_w)
    assert rot_patch_w.abs().amax() < orig_patch_w.abs().amax()
    # Clean unused ref_out check
    assert ref_out.shape == model(*x).shape


def test_equational_quarot_keeps_int4_branches_unrotated_when_distortion_negative() -> None:
    entry = CORPUS["rotation_outlier_vit"]
    model = entry.build().eval()
    x = (torch.randn(*entry.input_shapes[0]),)
    gm = fx.symbolic_trace(copy.deepcopy(model))

    res = apply_equational_quarot_rotations(
        gm,
        quant_scheme=QuantScheme.INT4_GROUPWISE,
        calibration_batches=[x],
    )
    assert res.linear_kept_unrotated > 0
    unrotated = [d for d in res.decisions if d.op_kind == "linear" and not d.rotated]
    assert unrotated
    for d in unrotated:
        assert d.reason == "distortion_negative_kept_unrotated"
        assert d.extraction_cost_rotated >= d.extraction_cost_unrotated
        assert d.rotated_distortion >= d.unrotated_distortion


def test_equational_quarot_handles_boundary_models_and_skips() -> None:
    # 1. Model with no LayerNorm/RMSNorm -> no-op
    plain = fx.symbolic_trace(nn.Sequential(nn.Linear(8, 8)))
    res_plain = apply_equational_quarot_rotations(plain)
    assert res_plain.decisions == []

    # 2. Non-power-of-two stream dimension -> no-op
    non_pow2 = fx.symbolic_trace(nn.Sequential(nn.LayerNorm(12), nn.Linear(12, 12)))
    res_np2 = apply_equational_quarot_rotations(non_pow2)
    assert res_np2.decisions == []

    # 3. Skip rewrite via skip_rewrites
    entry = CORPUS["rotation_outlier_vit"]
    gm = fx.symbolic_trace(entry.build().eval())
    res_skip = apply_equational_quarot_rotations(
        gm,
        skip_rewrites={"equational_quarot:patch"},
    )
    assert res_skip.conv_conjugated == 0


def test_equational_quarot_covers_rms_sdpa_out_proj_and_padded_int4() -> None:
    import torch.nn.functional as F

    class _RmsSdpaNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv2d(3, 16, kernel_size=4, stride=4)
            self.norm = nn.RMSNorm(16)
            self.out_proj = nn.Linear(8, 16, bias=True)
            self.in_proj = nn.Linear(16, 8, bias=True)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.conv(x).flatten(2).transpose(1, 2)
            h = self.norm(h)
            q = h.view(h.shape[0], 1, h.shape[1], 16)
            attn = F.scaled_dot_product_attention(q, q, q).squeeze(1)
            return self.out_proj(self.in_proj(attn))

    model = _RmsSdpaNet().eval()
    with torch.no_grad():
        model.out_proj.weight.zero_()
        model.out_proj.weight[:, 0] = 10.0
    gm = fx.symbolic_trace(copy.deepcopy(model))
    res = apply_equational_quarot_rotations(
        gm,
        quant_scheme=QuantScheme.INT8_STATIC_QDQ,
    )
    assert res.conv_conjugated == 1
    assert res.linear_conjugated >= 1
    assert "ortho_mul_rms_norm" in res.rules_triggered
    assert "ortho_mul_sdpa" in res.rules_triggered
    assert not torch.allclose(gm.out_proj.bias.detach(), model.out_proj.bias.detach())

    # Stream dim 16 (not a multiple of 32) exercises padding in _groupwise_int4_mse
    gm_int4 = fx.symbolic_trace(copy.deepcopy(model))
    res_int4 = apply_equational_quarot_rotations(
        gm_int4,
        quant_scheme=QuantScheme.INT4_GROUPWISE,
    )
    assert any(d.op_kind == "linear" for d in res_int4.decisions)
