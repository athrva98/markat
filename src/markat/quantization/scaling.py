# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Grid-searched activation-aware scaling (AWQ + SmoothQuant migration).

Scales ``s(alpha) = ((act / w) / geomean(act / w)) ** alpha`` migrate difficulty
between activations (``x / s``) and weights (``W * s``) with the FP output
unchanged; alpha is grid-searched on [0, 1] minimizing measured INT8 QDQ MSE.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math

import torch
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F

from markat.calibration.profiler import CalibrationProfile, LayerActivationStats
from markat.config import QuantizationConfig
from markat.diagnostics.provenance import next_rewrite_key
from markat.passes.folding import _set_submodule
from markat.quantization.smoothing import _materialize_owned
from markat.report import RewriteEvent


@dataclass(frozen=True)
class ScalingSearchResult:
    alpha: float
    scales: torch.Tensor
    baseline_mse: float
    scaled_mse: float


def migration_scales(act_channel_max: torch.Tensor, weight_channel_max: torch.Tensor, alpha: float) -> torch.Tensor:
    """Migration factor for one alpha: 0 is identity, 1 is full act/w migration."""
    if not math.isfinite(alpha) or alpha < 0.0 or alpha > 1.0:
        raise ValueError(f"alpha must lie in [0, 1], got {alpha!r}")
    if act_channel_max.shape != weight_channel_max.shape:
        raise ValueError(f"shape mismatch: act {tuple(act_channel_max.shape)} vs weight {tuple(weight_channel_max.shape)}")
    act = act_channel_max.detach().float().abs()
    wth = weight_channel_max.detach().float().abs()
    if alpha == 0.0:
        return torch.ones_like(act)
    valid = (act > 0) & (wth > 0) & torch.isfinite(act) & torch.isfinite(wth)
    if not bool(valid.any()):
        return torch.ones_like(act)
    log_ratio = torch.log(torch.where(valid, act, torch.ones_like(act))) - torch.log(torch.where(valid, wth, torch.ones_like(wth)))
    center = float(log_ratio[valid].mean().item())
    return torch.where(valid, alpha * (log_ratio - center), torch.zeros_like(act)).exp().clamp(min=1e-3, max=1e3)


def _pair_sse(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None, scales: torch.Tensor) -> tuple[float, int]:
    """Squared INT8 fake-quant output error sum and element count for one Linear."""
    s = scales.to(device=weight.device, dtype=torch.float32)
    xs = x.float().to(weight.device) / s
    ws = weight.detach().float() * s.unsqueeze(0)
    act_max = float(xs.abs().max().item()) if xs.numel() else 0.0
    xq = torch.fake_quantize_per_tensor_affine(xs, act_max / 127.0, 0, -128, 127) if act_max > 0 else xs
    w_max = ws.abs().amax(dim=1)
    w_scales = torch.where(w_max > 0, w_max / 127.0, torch.ones_like(w_max))
    wq = torch.fake_quantize_per_channel_affine(ws, w_scales, torch.zeros_like(w_scales, dtype=torch.int32), 0, -128, 127)
    ref = F.linear(x.float().to(weight.device), weight.detach().float(), bias)
    err = (ref - F.linear(xq, wq, bias)).pow(2)
    return float(err.sum().item()), err.numel()


def quantized_output_mse(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None, scales: torch.Tensor) -> float:
    """Mean squared post-QDQ output error of a Linear under per-channel scales."""
    sse, count = _pair_sse(x, weight, bias, scales)
    return sse / max(count, 1)


def _search_pairs(x: torch.Tensor, pairs: list[tuple[torch.Tensor, torch.Tensor | None]], grid_points: int, max_sample_rows: int) -> ScalingSearchResult:
    rows = x[:: math.ceil(x.shape[0] / max_sample_rows)][:max_sample_rows] if x.shape[0] > max_sample_rows else x
    act_max = rows.abs().amax(dim=0)
    w_max = torch.stack([w.detach().float().abs().amax(dim=0) for w, _ in pairs]).amax(dim=0)

    def total_mse(scales: torch.Tensor) -> float:
        sse, count = 0.0, 0
        for w, b in pairs:
            pair_sse, pair_count = _pair_sse(rows, w, b, scales)
            sse += pair_sse
            count += pair_count
        return sse / max(count, 1)

    ones = torch.ones(rows.shape[1])
    best_alpha, best_scales, best_mse = 0.0, ones, total_mse(ones)
    baseline = best_mse
    for step in range(1, grid_points):
        scales = migration_scales(act_max, w_max, step / (grid_points - 1))
        mse = total_mse(scales)
        if mse < best_mse:  # strict: earliest alpha wins ties (deterministic)
            best_alpha, best_scales, best_mse = step / (grid_points - 1), scales, mse
    return ScalingSearchResult(float(best_alpha), best_scales, float(baseline), float(best_mse))


def search_activation_scaling(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None, *, grid_points: int = 20, max_sample_rows: int = 256) -> ScalingSearchResult:
    """Grid-search alpha minimizing INT8 post-QDQ MSE; deterministic rows/grid/ties."""
    if grid_points < 2:
        raise ValueError(f"grid_points must be >= 2, got {grid_points}")
    if x.dim() != 2 or weight.dim() != 2 or x.numel() == 0 or weight.numel() == 0:
        raise ValueError(f"shape mismatch: x {tuple(x.shape)} and weight {tuple(weight.shape)} must be non-empty 2-D")
    if x.shape[1] != weight.shape[1]:
        raise ValueError(f"feature mismatch: x has {x.shape[1]} features, weight expects {weight.shape[1]}")
    if bias is not None and bias.shape != (weight.shape[0],):
        raise ValueError(f"shape mismatch: bias {tuple(bias.shape)} for weight {tuple(weight.shape)}")
    finite = torch.isfinite(x).all() and torch.isfinite(weight).all() and (bias is None or torch.isfinite(bias).all())
    if not finite:
        raise ValueError("inputs must be finite")
    return _search_pairs(x.float(), [(weight, bias)], grid_points, max_sample_rows)


def _called_once(gm: fx.GraphModule, target: object) -> bool:
    return sum(1 for n in gm.graph.nodes if n.op == "call_module" and n.target == target) == 1


def _absorber(src: fx.Node, modules: dict[str, nn.Module]) -> tuple[fx.Node, nn.Module] | None:
    """Module that can absorb 1/s exactly (LN/RMSNorm/Linear, optionally via ReLU)."""
    mod = modules.get(str(src.target)) if src.op == "call_module" else None
    if isinstance(mod, (nn.LayerNorm, nn.Linear)) or (isinstance(mod, nn.RMSNorm) and mod.weight is not None):
        return src, mod
    is_relu = (src.op == "call_function" and src.target in (torch.relu, F.relu)) or (src.op == "call_module" and isinstance(mod, nn.ReLU))
    if is_relu and len(src.args) == 1 and isinstance(src.args[0], fx.Node):
        prev = src.args[0]
        pmod = modules.get(str(prev.target)) if prev.op == "call_module" else None
        if isinstance(pmod, (nn.LayerNorm, nn.RMSNorm, nn.Linear)) and len(prev.users) == 1 and not (isinstance(pmod, nn.RMSNorm) and pmod.weight is None):
            return prev, pmod
    return None


def _divide_output(gm: fx.GraphModule, modules: dict[str, nn.Module], name: str, mod: nn.Module, s: torch.Tensor) -> None:
    """Divide mod's output channels by s (installing a private copy first)."""
    if isinstance(mod, nn.LayerNorm) and not (mod.elementwise_affine and mod.weight is not None):
        new_ln = nn.LayerNorm(mod.normalized_shape, eps=mod.eps, elementwise_affine=True, device=s.device, dtype=s.dtype).eval()
        with torch.no_grad():
            new_ln.weight.copy_(1.0 / s)  # type: ignore[union-attr]
            new_ln.bias.zero_()  # type: ignore[union-attr]
        for p in new_ln.parameters():
            p.requires_grad_(False)
        _set_submodule(gm, name, new_ln)
        modules[name] = new_ln
        return
    owned = _materialize_owned(gm, modules, name)
    assert isinstance(owned, (nn.LayerNorm, nn.RMSNorm, nn.Linear))
    with torch.no_grad():
        if isinstance(owned, nn.Linear):
            owned.weight.div_(s.unsqueeze(1))
            if owned.bias is not None:
                owned.bias.div_(s)
        else:
            owned.weight.div_(s)  # type: ignore[union-attr]
            bias = getattr(owned, "bias", None)
            if bias is not None:
                bias.div_(s)


def apply_awq_scaling(gm: fx.GraphModule, profile: CalibrationProfile | None, config: QuantizationConfig, skip_rewrites: set[str] | None = None) -> list[RewriteEvent]:
    """Migrate grid-searched scales across producer->Linear boundaries when they win."""
    if not config.enable_awq_scaling or profile is None:
        return []
    key = next_rewrite_key(gm, "outlier_smoothing", "awq_grid_searched_scaling")
    if skip_rewrites and key in skip_rewrites:
        return []
    modules = dict(gm.named_modules())
    consumers_by_src: dict[fx.Node, list[fx.Node]] = defaultdict(list)
    for node in gm.graph.nodes:
        if node.op == "call_module" and len(node.args) == 1 and isinstance(node.args[0], fx.Node) and type(modules.get(str(node.target))) is nn.Linear:
            consumers_by_src[node.args[0]].append(node)
    migrated: list[tuple[str, float]] = []
    targets: set[str] = set()
    for src_node, lin_nodes in consumers_by_src.items():
        if len(src_node.users) != len(lin_nodes) or not all(_called_once(gm, n.target) for n in lin_nodes):
            continue
        resolved = _absorber(src_node, modules)
        if resolved is None:
            continue
        absorber_node, absorber_mod = resolved
        if not _called_once(gm, absorber_node.target):
            continue
        lin_mods = [modules[str(n.target)] for n in lin_nodes]
        assert all(type(m) is nn.Linear for m in lin_mods)
        first = lin_mods[0]
        assert isinstance(first, nn.Linear)
        stats = profile.layer_stats.get(str(lin_nodes[0].target))
        if stats is None or stats.sample_inputs.numel() == 0 or stats.sample_inputs.dim() < 2:
            continue
        x = stats.sample_inputs.float().reshape(-1, stats.sample_inputs.shape[-1])
        if x.shape[1] != first.in_features or any(m.in_features != first.in_features for m in lin_mods):
            continue
        if isinstance(absorber_mod, nn.LayerNorm) and (len(absorber_mod.normalized_shape) != 1 or absorber_mod.normalized_shape[0] != first.in_features):
            continue
        pairs = [(m.weight.detach(), m.bias.detach() if m.bias is not None else None) for m in lin_mods]
        result = _search_pairs(x, pairs, config.awq_grid_points, 256)
        if result.alpha == 0.0 or result.scaled_mse >= result.baseline_mse:
            continue
        s_dev = result.scales.to(device=first.weight.device, dtype=first.weight.dtype)
        _divide_output(gm, modules, str(absorber_node.target), modules[str(absorber_node.target)], s_dev)
        with torch.no_grad():
            for n in lin_nodes:
                lname = str(n.target)
                lmod = _materialize_owned(gm, modules, lname)
                assert isinstance(lmod, nn.Linear)
                lmod.weight.mul_(result.scales.to(device=lmod.weight.device, dtype=lmod.weight.dtype).unsqueeze(0))
                if lname in profile.layer_stats:
                    st = profile.layer_stats[lname]
                    assert isinstance(st, LayerActivationStats)
                    st.sample_inputs = st.sample_inputs / result.scales.unsqueeze(0).to(st.sample_inputs.dtype)
                    abs_s = st.sample_inputs.float().abs()
                    st.max_abs_activation = float(abs_s.max().item())
                    st.percentile_999_abs = float(torch.quantile(abs_s.reshape(-1)[:65536], 0.9995).item())
                    st.min_activation = float(st.sample_inputs.float().min().item())
                    st.max_activation = float(st.sample_inputs.float().max().item())
                    st.outlier_ratio = st.max_abs_activation / max(float(abs_s.median().item()), 1e-6)
        migrated.append((str(absorber_node.target), result.alpha))
        targets.update([src_node.name, absorber_node.name] + [n.name for n in lin_nodes])
    if not migrated:
        return []
    gm.recompile()
    detail = ", ".join(f"{name}:alpha={alpha:.4f}" for name, alpha in migrated)
    description = f"Grid-searched AWQ scales over {config.awq_grid_points} alpha point(s) ({detail}) across {len(migrated)} group(s), 0 extra ops"
    return [RewriteEvent(phase="outlier_smoothing", rule_name="awq_grid_searched_scaling", description=description, rewrite_id=key, target_nodes=tuple(sorted(targets)))]
