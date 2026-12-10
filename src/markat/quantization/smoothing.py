# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Exact algebraic outlier smoothing: SmoothQuant channel migration and Walsh-Hadamard rotations."""

from __future__ import annotations

from collections import defaultdict
import math
import operator
from typing import Any

import torch
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F

from markat.calibration.profiler import (
    CalibrationProfile,
    LayerActivationStats,
    activation_range_from_tensor,
)
from markat.config import QuantizationConfig
from markat.diagnostics.provenance import next_rewrite_key
from markat.ir.weight_store import own_module
from markat.passes.folding import _set_submodule
from markat.report import RewriteEvent
from markat.structure.ops import LowRankLinear


def _refresh_calibrated_range(st: LayerActivationStats) -> None:
    """Recompute histogram-calibrated ranges after per-channel sample scaling."""
    sym = activation_range_from_tensor(st.sample_inputs, st.calibrator)
    asym = activation_range_from_tensor(st.sample_inputs, st.calibrator, asymmetric=True)
    st.calibrated_min_activation, st.calibrated_max_activation = sym.lo, sym.hi
    st.calibrated_amax_activation = sym.amax
    st.calibrated_asym_min_activation, st.calibrated_asym_max_activation = asym.lo, asym.hi


def _materialize_owned(
    gm: nn.Module, modules: dict[str, nn.Module], name: str
) -> nn.Module:
    """Install a private copy of ``name`` before a pass mutates it in place."""
    owned = own_module(modules[name])
    owned.eval()
    for parameter in owned.parameters():
        parameter.requires_grad_(False)
    _set_submodule(gm, name, owned)  # type: ignore[arg-type]
    modules[name] = owned
    return owned


def build_block_hadamard(dim: int, device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor | None:
    """Build an exact orthonormal block-Sylvester Walsh-Hadamard matrix $H \\in \\mathbb{R}^{d \\times d}$ ($H^T H = I$)."""
    # Find largest power-of-2 factor >= 4 dividing `dim`
    radix = 1
    while radix * 2 <= dim and dim % (radix * 2) == 0:
        radix *= 2
    if radix < 4:
        return None

    h = torch.tensor([[1.0]], device=device, dtype=torch.float32)
    curr = 1
    while curr < radix:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
        curr *= 2
    h = h / math.sqrt(float(radix))

    num_blocks = dim // radix
    if num_blocks == 1:
        return h.to(dtype=dtype)
    eye = torch.eye(num_blocks, device=device, dtype=torch.float32)
    return torch.kron(eye, h).to(dtype=dtype)


def apply_hadamard_lowrank_smoothing(
    gm: fx.GraphModule, skip_rewrites: set[str] | None = None
) -> list[RewriteEvent]:
    """Apply zero-cost orthogonal Walsh-Hadamard rotation inside `LowRankLinear` bottlenecks (`W_up @ H`, `H^T @ W_down`)."""
    events: list[RewriteEvent] = []
    key = next_rewrite_key(gm, "outlier_smoothing", "hadamard_bottleneck_rotation")
    if skip_rewrites and key in skip_rewrites:
        return events
    rotated = 0
    rotated_names: list[str] = []
    for name, mod in list(gm.named_modules()):
        if not isinstance(mod, LowRankLinear):
            continue
        h = build_block_hadamard(mod.rank, device=mod.proj_down.weight.device, dtype=torch.float32)
        if h is None:
            continue
        # A LowRankLinear reached through the graph may share storage with the
        # caller's model, so rotate a private copy and install it. A LowRankLinear
        # passed as the root module is the caller's object and is rotated in place.
        if name == "":
            target = mod
        else:
            target = own_module(mod)
            assert isinstance(target, LowRankLinear)
            _set_submodule(gm, name, target)  # type: ignore[arg-type]
        with torch.no_grad():
            orig_dtype = target.proj_down.weight.dtype
            # proj_down(x) = x @ W_down^T; we want (x @ W_down^T) @ H = x @ (H^T @ W_down)^T
            w_down_rot = (h.t() @ target.proj_down.weight.float()).to(dtype=orig_dtype)
            # proj_up(z_rot) = z_rot @ W_up^T; since z_rot = z @ H and H H^T = I, W_up_rot = W_up @ H
            w_up_rot = (target.proj_up.weight.float() @ h).to(dtype=orig_dtype)
            target.proj_down.weight.copy_(w_down_rot)
            target.proj_up.weight.copy_(w_up_rot)
            rotated += 1
            rotated_names.append(name)

    if rotated > 0:
        graph = getattr(gm, "graph", None)
        targets = tuple(
            node.name
            for node in getattr(graph, "nodes", ())
            if node.op == "call_module" and str(node.target) in rotated_names
        )
        events.append(
            RewriteEvent(
                phase="outlier_smoothing",
                rule_name="hadamard_bottleneck_rotation",
                description=f"Fused exact orthonormal Walsh-Hadamard rotations into {rotated} LowRankLinear bottleneck(s) (0 runtime overhead)",
                rewrite_id=key,
                target_nodes=targets,
            )
        )
    return events


def apply_smoothquant_migration(
    gm: fx.GraphModule,
    profile: CalibrationProfile | None,
    config: QuantizationConfig,
    skip_rewrites: set[str] | None = None,
) -> list[RewriteEvent]:
    """Migrate per-channel activation outlier scales from Linear consumers into upstream LayerNorm/Linear."""
    if not config.enable_smoothquant or profile is None:
        return []

    key = next_rewrite_key(gm, "outlier_smoothing", "smoothquant_channel_migration")
    if skip_rewrites and key in skip_rewrites:
        return []
    events: list[RewriteEvent] = []
    modules = dict(gm.named_modules())
    migrated_targets: set[str] = set()

    # Group Linear call_module consumers by their shared producer FX node
    consumers_by_src: dict[fx.Node, list[fx.Node]] = defaultdict(list)
    for node in gm.graph.nodes:
        if node.op == "call_module" and len(node.args) == 1 and isinstance(node.args[0], fx.Node):
            mod = modules.get(str(node.target))
            if type(mod) is nn.Linear:
                consumers_by_src[node.args[0]].append(node)

    migrated_groups = 0
    alpha = config.smoothquant_alpha

    for src_node, lin_nodes in consumers_by_src.items():
        # Ensure ALL users of `src_node` in the entire graph are in `lin_nodes`!
        if len(src_node.users) != len(lin_nodes):
            continue
        # Ensure each Linear submodule is invoked only once
        if any(
            sum(1 for n in gm.graph.nodes if n.op == "call_module" and n.target == ln.target) != 1
            for ln in lin_nodes
        ):
            continue

        first_name = str(lin_nodes[0].target)
        stats = profile.layer_stats.get(first_name)
        if stats is None or stats.sample_inputs.numel() == 0 or stats.outlier_ratio < 3.5:
            continue

        # Compute per-channel max activation |X_j| and max weight column |W_{:, j}| across sibling Linears
        x_samples = stats.sample_inputs.float()
        act_max = x_samples.abs().amax(dim=0).clamp(min=1e-5)  # [C]

        lin_mods = [modules[str(n.target)] for n in lin_nodes]
        assert all(isinstance(m, nn.Linear) for m in lin_mods)
        cat_w = torch.cat([m.weight.detach().float().cpu() for m in lin_mods], dim=0)
        w_max = cat_w.abs().amax(dim=0).clamp(min=1e-5)  # [C]

        scales = (act_max.pow(alpha) / w_max.pow(1.0 - alpha)).clamp(min=1e-3, max=1e3)
        # Normalize geometric mean to 1.0 to keep numerical dynamic range centered
        scales = scales / scales.log().mean().exp().clamp(min=1e-6)

        # Case 1: Upstream `src_node` is `nn.LayerNorm` -> fold `1 / scales` into LayerNorm affine!
        if src_node.op == "call_module" and isinstance(modules.get(str(src_node.target)), nn.LayerNorm):
            ln_mod = modules[str(src_node.target)]
            assert isinstance(ln_mod, nn.LayerNorm)
            if len(ln_mod.normalized_shape) != 1 or ln_mod.normalized_shape[0] != scales.numel():
                continue

            device = lin_mods[0].weight.device
            dtype = lin_mods[0].weight.dtype
            s_dev = scales.to(device=device, dtype=dtype)

            new_ln = nn.LayerNorm(
                ln_mod.normalized_shape,
                eps=ln_mod.eps,
                elementwise_affine=True,
                device=device,
                dtype=dtype,
            ).eval()
            with torch.no_grad():
                if ln_mod.elementwise_affine and ln_mod.weight is not None:
                    new_ln.weight.copy_(ln_mod.weight.detach() / s_dev)
                else:
                    new_ln.weight.copy_(1.0 / s_dev)
                if ln_mod.elementwise_affine and ln_mod.bias is not None:
                    new_ln.bias.copy_(ln_mod.bias.detach() / s_dev)
                else:
                    new_ln.bias.zero_()
            for p in new_ln.parameters():
                p.requires_grad_(False)
            _set_submodule(gm, str(src_node.target), new_ln)
            modules[str(src_node.target)] = new_ln

            # Multiply downstream Linear weight columns by `s_dev` AND update cached calibration inputs!
            with torch.no_grad():
                for n in lin_nodes:
                    lname = str(n.target)
                    lmod = _materialize_owned(gm, modules, lname)
                    assert isinstance(lmod, nn.Linear)
                    lmod.weight.mul_(s_dev.unsqueeze(0))
                    if lname in profile.layer_stats:
                        st = profile.layer_stats[lname]
                        st.sample_inputs = st.sample_inputs / scales.unsqueeze(0).to(st.sample_inputs.dtype)
                        xf_s = st.sample_inputs.float()
                        abs_s = xf_s.abs()
                        st.max_abs_activation = float(abs_s.max().item())
                        st.percentile_999_abs = float(
                            torch.quantile(abs_s.reshape(-1)[:65536], 0.9995).item()
                        )
                        st.min_activation = float(xf_s.min().item())
                        st.max_activation = float(xf_s.max().item())
                        st.outlier_ratio = st.max_abs_activation / max(float(abs_s.median().item()), 1e-6)
                        _refresh_calibrated_range(st)

            migrated_groups += 1
            migrated_targets.add(src_node.name)
            migrated_targets.update(node.name for node in lin_nodes)

        # Case 2: Upstream `src_node` is `ReLU(Linear_or_Conv)` or direct `Linear` with extreme outliers
        elif (
            src_node.op in ("call_function", "call_module")
            and stats.outlier_ratio >= 6.0
        ):
            # Check for ReLU(prev_linear) since ReLU(z / s) == ReLU(z) / s for s > 0!
            is_relu = (
                src_node.op == "call_function" and src_node.target in (torch.relu, F.relu)
            ) or (
                src_node.op == "call_module" and isinstance(modules.get(str(src_node.target)), nn.ReLU)
            )
            prev_node = src_node.args[0] if (is_relu and len(src_node.args) == 1 and isinstance(src_node.args[0], fx.Node)) else None
            if (
                prev_node is not None
                and len(prev_node.users) == 1
                and prev_node.op == "call_module"
                and type(modules.get(str(prev_node.target))) is nn.Linear
                and sum(1 for n in gm.graph.nodes if n.op == "call_module" and n.target == prev_node.target) == 1
            ):
                up_lin_ref = modules[str(prev_node.target)]
                assert isinstance(up_lin_ref, nn.Linear)
                if up_lin_ref.out_features == scales.numel():
                    up_lin = _materialize_owned(gm, modules, str(prev_node.target))
                    assert isinstance(up_lin, nn.Linear)
                    device = up_lin.weight.device
                    dtype = up_lin.weight.dtype
                    s_dev = scales.to(device=device, dtype=dtype)
                    with torch.no_grad():
                        up_lin.weight.div_(s_dev.unsqueeze(1))
                        if up_lin.bias is not None:
                            up_lin.bias.div_(s_dev)
                        for n in lin_nodes:
                            lname = str(n.target)
                            lmod = _materialize_owned(gm, modules, lname)
                            assert isinstance(lmod, nn.Linear)
                            lmod.weight.mul_(s_dev.unsqueeze(0))
                            if lname in profile.layer_stats:
                                st = profile.layer_stats[lname]
                                st.sample_inputs = st.sample_inputs / scales.unsqueeze(0).to(st.sample_inputs.dtype)
                                abs_s = st.sample_inputs.float().abs()
                                st.max_abs_activation = float(abs_s.max().item())
                                st.outlier_ratio = st.max_abs_activation / max(float(abs_s.median().item()), 1e-6)
                                _refresh_calibrated_range(st)
                    migrated_groups += 1
                    migrated_targets.add(src_node.name)
                    migrated_targets.add(prev_node.name)
                    migrated_targets.update(node.name for node in lin_nodes)

    if migrated_groups > 0:
        gm.recompile()
        events.append(
            RewriteEvent(
                phase="outlier_smoothing",
                rule_name="smoothquant_channel_migration",
                description=(
                    f"Migrated per-channel activation outlier scales (alpha={alpha}) across "
                    f"{migrated_groups} LayerNorm/ReLU->Linear boundary group(s) with 0 extra runtime ops"
                ),
                rewrite_id=key,
                target_nodes=tuple(sorted(migrated_targets)),
            )
        )
    return events
