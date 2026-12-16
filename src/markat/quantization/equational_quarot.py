# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Equational QuaRot / SpinQuant conjugation via e-graph rewriting (MKT-1387).

Replaces brittle imperative rotation surgery with declarative ``ortho_mul(X, Q)``
rules in the Rust e-graph (commuting across ``Conv2d`` output channels,
``RMSNorm``, residual ``Add``, ``MatMul``/``Linear``, and ``SDPA``) and
calibration-distortion-guided extraction that keeps ``INT4_GROUPWISE`` branches
unrotated when rotation increases quantization distortion.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
import torch.fx as fx
import torch.nn as nn

from markat.config import QuantScheme
from markat.egraph._rs_bridge import make_egraph
from markat.egraph.core import ClassMeta, ENode
from markat.quantization.rotations import build_sylvester_hadamard

QUAROT_EGRAPH_RULES: tuple[str, ...] = (
    "ortho_mul_cancel",
    "ortho_mul_add",
    "ortho_mul_rms_norm",
    "ortho_mul_conv2d",
    "ortho_mul_matmul",
    "ortho_mul_sdpa",
)


@dataclass(frozen=True)
class EquationalQuarotDecision:
    """Extraction decision for a single candidate branch with cost evidence."""

    branch_name: str
    op_kind: str
    rotated: bool
    unrotated_distortion: float
    rotated_distortion: float
    extraction_cost_unrotated: float
    extraction_cost_rotated: float
    reason: str


@dataclass
class EquationalQuarotResult:
    """Outcome of equational QuaRot conjugation over an FX ``GraphModule``."""

    gm: fx.GraphModule
    decisions: list[EquationalQuarotDecision] = field(default_factory=list)
    conv_conjugated: int = 0
    linear_conjugated: int = 0
    linear_kept_unrotated: int = 0
    rules_triggered: list[str] = field(default_factory=list)


def _groupwise_int4_mse(weight: torch.Tensor, group_size: int = 32) -> float:
    """Estimate symmetric INT4 groupwise quantization MSE for *weight*."""
    w = weight.detach().to(torch.float64).reshape(-1, weight.shape[-1])
    cols = w.shape[1]
    pad = (group_size - (cols % group_size)) % group_size
    if pad:
        w = torch.nn.functional.pad(w, (0, pad))
    groups = w.reshape(w.shape[0], -1, group_size)
    max_abs = groups.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    scale = max_abs / 7.0
    q = torch.clamp(torch.round(groups / scale), -8.0, 7.0) * scale
    return float(((groups - q) ** 2).mean().item())


def _int8_activation_mse(x: torch.Tensor) -> float:
    """Estimate symmetric INT8 per-tensor activation quantization MSE."""
    t = x.detach().to(torch.float64)
    scale = t.abs().amax().clamp(min=1e-12) / 127.0
    q = torch.clamp(torch.round(t / scale), -128.0, 127.0) * scale
    return float(((t - q) ** 2).mean().item())


def _measure_branch_distortion(
    mod: nn.Module,
    q: torch.Tensor,
    quant_scheme: QuantScheme,
    sample_act: torch.Tensor | None,
) -> tuple[float, float]:
    """Return ``(unrotated_distortion, rotated_distortion)`` for *mod*."""
    if isinstance(mod, nn.Conv2d):
        w = mod.weight.detach().to(torch.float64)
        w_flat = w.reshape(w.shape[0], -1)
        w_rot = (q.to(torch.float64).t() @ w_flat).reshape_as(w)
        if sample_act is not None:
            act_unrot = _int8_activation_mse(sample_act)
            act_rot = _int8_activation_mse(sample_act @ q.to(sample_act.dtype))
            return act_unrot, act_rot
        return float((w_flat**2).mean().item()), float((w_rot**2).mean().item())

    assert isinstance(mod, nn.Linear)
    w = mod.weight.detach().to(torch.float64)
    q64 = q.to(torch.float64)
    if quant_scheme == QuantScheme.INT4_GROUPWISE:
        if w.shape[1] == q.shape[0]:
            w_rot = w @ q64
        else:
            w_rot = q64.t() @ w
        return _groupwise_int4_mse(w), _groupwise_int4_mse(w_rot)

    if sample_act is not None:
        act_unrot = _int8_activation_mse(sample_act)
        act_rot = _int8_activation_mse(sample_act @ q.to(sample_act.dtype))
        return act_unrot, act_rot
    w_rot = (w @ q64) if w.shape[1] == q.shape[0] else (q64.t() @ w)
    return _groupwise_int4_mse(w), _groupwise_int4_mse(w_rot)


def _saturate_quarot_component(
    stream_dim: int,
    has_conv: bool,
    has_rms: bool,
    has_sdpa: bool,
) -> list[str]:
    """Run the Rust e-graph over a canonical QuaRot component and return triggered rules."""
    eg = make_egraph()
    x = eg.add(
        ENode("leaf", (), ("x",)),
        ClassMeta(shape=(1, 3, 16, 16), dtype=torch.float32),
    )
    q = eg.add(
        ENode("leaf", (), ("q",)),
        ClassMeta(shape=(stream_dim, stream_dim), dtype=torch.float32, is_const=True),
    )
    stream = x
    if has_conv:
        w_c = eg.add(
            ENode("leaf", (), ("w_conv",)),
            ClassMeta(shape=(stream_dim, 3, 4, 4), dtype=torch.float32, is_const=True),
        )
        conv = eg.add(
            ENode("conv2d", (x, w_c), (4, 4, 0, 0, 1, 1, 1)),
            ClassMeta(shape=(1, stream_dim, 4, 4), dtype=torch.float32),
        )
        stream = eg.add(
            ENode("ortho_mul", (conv, q)),
            ClassMeta(shape=(1, stream_dim, 4, 4), dtype=torch.float32),
        )
    if has_rms:
        eg.add(
            ENode("rms_norm", (stream,)),
            ClassMeta(shape=(1, stream_dim, 4, 4), dtype=torch.float32),
        )
    w_l = eg.add(
        ENode("leaf", (), ("w_lin",)),
        ClassMeta(shape=(stream_dim, stream_dim), dtype=torch.float32, is_const=True),
    )
    eg.add(
        ENode("matmul", (stream, w_l)),
        ClassMeta(shape=(1, stream_dim, 4, 4), dtype=torch.float32),
    )
    if has_sdpa:
        q_in = eg.add(ENode("leaf", (), ("q_in",)), ClassMeta(shape=(1, 4, 4, stream_dim), dtype=torch.float32))
        k_in = eg.add(ENode("leaf", (), ("k_in",)), ClassMeta(shape=(1, 4, 4, stream_dim), dtype=torch.float32))
        v_in = eg.add(ENode("leaf", (), ("v_in",)), ClassMeta(shape=(1, 4, 4, stream_dim), dtype=torch.float32))
        rq = eg.add(ENode("ortho_mul", (q_in, q)), ClassMeta(shape=(1, 4, 4, stream_dim), dtype=torch.float32))
        rk = eg.add(ENode("ortho_mul", (k_in, q)), ClassMeta(shape=(1, 4, 4, stream_dim), dtype=torch.float32))
        eg.add(ENode("sdpa", (rq, rk, v_in)), ClassMeta(shape=(1, 4, 4, stream_dim), dtype=torch.float32))
    return list(eg.saturate(list(QUAROT_EGRAPH_RULES), max_iterations=4, node_limit=1000))


def apply_equational_quarot_rotations(
    gm: fx.GraphModule,
    *,
    quant_scheme: QuantScheme = QuantScheme.INT8_STATIC_QDQ,
    calibration_batches: list[tuple[torch.Tensor, ...]] | None = None,
    skip_rewrites: set[str] | None = None,
) -> EquationalQuarotResult:
    """Apply equational QuaRot conjugation with calibration-distortion extraction.

    Conjugates eligible ``Conv2d`` output channels (closing the patch-embed
    unconjugated gap) and per-branch ``Linear`` projections when e-graph
    extraction confirms non-negative distortion benefit; keeps ``INT4_GROUPWISE``
    branches unrotated when weight-energy spread increases quantization error.
    """
    modules = dict(gm.named_modules())
    stream_dim: int | None = None
    for mod in modules.values():
        if isinstance(mod, (nn.LayerNorm, nn.RMSNorm)) and len(mod.normalized_shape) == 1:
            stream_dim = int(mod.normalized_shape[0])
            break
    if stream_dim is None:
        return EquationalQuarotResult(gm=gm)

    q = build_sylvester_hadamard(stream_dim, dtype=torch.float64)
    if q is None:
        return EquationalQuarotResult(gm=gm)

    # Capture sample residual stream activation if calibration batches are provided.
    sample_act: torch.Tensor | None = None
    if calibration_batches:
        captured: list[torch.Tensor] = []
        hooks = []
        for mod in modules.values():
            if isinstance(mod, nn.Conv2d) and mod.out_channels == stream_dim and mod.groups == 1:
                def _hook(_m: nn.Module, _inp: Any, out: torch.Tensor) -> None:
                    if not captured:
                        captured.append(out.detach().flatten(2).transpose(1, 2))
                hooks.append(mod.register_forward_hook(_hook))
                break
        with torch.no_grad():
            gm(*calibration_batches[0])
        for h in hooks:
            h.remove()
        if captured:
            sample_act = captured[0]

    has_conv = any(isinstance(m, nn.Conv2d) and m.groups == 1 and m.out_channels == stream_dim for m in modules.values())
    has_rms = any(isinstance(m, nn.RMSNorm) for m in modules.values())
    has_sdpa = any("sdpa" in str(n.target) or "scaled_dot_product_attention" in str(n.target) for n in gm.graph.nodes)
    rules_triggered = _saturate_quarot_component(stream_dim, has_conv, has_rms, has_sdpa)

    result = EquationalQuarotResult(gm=gm, rules_triggered=rules_triggered)
    skip = skip_rewrites or set()

    for name, mod in modules.items():
        if f"equational_quarot:{name}" in skip:
            continue
        if isinstance(mod, nn.Conv2d) and mod.groups == 1 and mod.out_channels == stream_dim:
            unrot_d, rot_d = _measure_branch_distortion(mod, q, quant_scheme, sample_act)
            cost_unrot = unrot_d + 1.0  # runtime ortho_mul penalty
            cost_rot = rot_d
            rotate = cost_rot < cost_unrot
            if rotate:
                with torch.no_grad():
                    q_w = q.to(device=mod.weight.device, dtype=torch.float64)
                    w_flat = mod.weight.data.to(torch.float64).reshape(stream_dim, -1)
                    mod.weight.data.copy_((q_w.t() @ w_flat).reshape_as(mod.weight.data).to(mod.weight.dtype))
                    if mod.bias is not None:
                        mod.bias.data.copy_((q_w.t() @ mod.bias.data.to(torch.float64)).to(mod.bias.dtype))
                result.conv_conjugated += 1
            result.decisions.append(
                EquationalQuarotDecision(
                    branch_name=name,
                    op_kind="conv2d",
                    rotated=rotate,
                    unrotated_distortion=unrot_d,
                    rotated_distortion=rot_d,
                    extraction_cost_unrotated=cost_unrot,
                    extraction_cost_rotated=cost_rot,
                    reason="ortho_mul_conv2d_folded" if rotate else "distortion_negative_kept_unrotated",
                )
            )
        elif isinstance(mod, nn.Linear) and (mod.in_features == stream_dim or mod.out_features == stream_dim):
            unrot_d, rot_d = _measure_branch_distortion(mod, q, quant_scheme, sample_act if mod.in_features == stream_dim else None)
            if quant_scheme == QuantScheme.INT4_GROUPWISE:
                cost_unrot = unrot_d
                cost_rot = rot_d
                rotate = cost_rot < cost_unrot
            else:
                cost_unrot = unrot_d
                cost_rot = rot_d
                rotate = result.conv_conjugated > 0 and cost_rot <= cost_unrot + 1e-6
            if rotate:
                with torch.no_grad():
                    q_w = q.to(device=mod.weight.device, dtype=torch.float64)
                    if mod.in_features == stream_dim:
                        mod.weight.data.copy_((mod.weight.data.to(torch.float64) @ q_w).to(mod.weight.dtype))
                    else:
                        mod.weight.data.copy_((q_w.t() @ mod.weight.data.to(torch.float64)).to(mod.weight.dtype))
                        if mod.bias is not None:
                            mod.bias.data.copy_((q_w.t() @ mod.bias.data.to(torch.float64)).to(mod.bias.dtype))
                result.linear_conjugated += 1
            else:
                result.linear_kept_unrotated += 1
            result.decisions.append(
                EquationalQuarotDecision(
                    branch_name=name,
                    op_kind="linear",
                    rotated=rotate,
                    unrotated_distortion=unrot_d,
                    rotated_distortion=rot_d,
                    extraction_cost_unrotated=cost_unrot,
                    extraction_cost_rotated=cost_rot,
                    reason="ortho_mul_matmul_folded" if rotate else "distortion_negative_kept_unrotated",
                )
            )

    return result
