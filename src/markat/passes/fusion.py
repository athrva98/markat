# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Horizontal sibling Linear fusion (e.g., QKV / SwiGLU) and graph-level CSE / identity cleanup."""

from __future__ import annotations

from collections import defaultdict
import operator
from typing import Any

import torch
import torch.fx as fx
import torch.nn as nn

from markat.egraph.pass_runner import _cleanup_unused_submodules_and_buffers
from markat.report import RewriteEvent


def fuse_horizontal_linears(gm: fx.GraphModule) -> list[RewriteEvent]:
    """Fuse 2+ sibling `nn.Linear` ops sharing the same input tensor into one GEMM + `torch.split`."""
    events: list[RewriteEvent] = []
    modules = dict(gm.named_modules())
    existing_names = {name for name, _ in gm.named_modules()}

    # Group Linear call_module nodes by their single input FX node
    groups: dict[fx.Node, list[fx.Node]] = defaultdict(list)
    for node in gm.graph.nodes:
        if node.op == "call_module" and len(node.args) == 1 and isinstance(node.args[0], fx.Node):
            mod = modules.get(str(node.target))
            if type(mod) is nn.Linear:
                groups[node.args[0]].append(node)

    fuse_idx = 0
    for src_node, siblings in groups.items():
        if len(siblings) < 2:
            continue
        lin_mods = [modules[str(s.target)] for s in siblings]
        assert all(isinstance(m, nn.Linear) for m in lin_mods)

        # Ensure compatible in_features, dtype, and device
        in_f = lin_mods[0].in_features
        dtype = lin_mods[0].weight.dtype
        device = lin_mods[0].weight.device
        if not all(m.in_features == in_f and m.weight.dtype == dtype and m.weight.device == device for m in lin_mods):
            continue

        split_sizes = [m.out_features for m in lin_mods]
        total_out = sum(split_sizes)
        has_any_bias = any(m.bias is not None for m in lin_mods)

        fused_lin = nn.Linear(in_f, total_out, bias=has_any_bias, dtype=dtype, device=device)
        with torch.no_grad():
            fused_lin.weight.copy_(torch.cat([m.weight.detach() for m in lin_mods], dim=0))
            if has_any_bias and fused_lin.bias is not None:
                biases = [
                    m.bias.detach()
                    if m.bias is not None
                    else torch.zeros(m.out_features, dtype=dtype, device=device)
                    for m in lin_mods
                ]
                fused_lin.bias.copy_(torch.cat(biases, dim=0))
        fused_lin.eval()
        for p in fused_lin.parameters():
            p.requires_grad_(False)

        while f"fused_horizontal_linear_{fuse_idx}" in existing_names or hasattr(
            gm, f"fused_horizontal_linear_{fuse_idx}"
        ):
            fuse_idx += 1
        fused_name = f"fused_horizontal_linear_{fuse_idx}"
        existing_names.add(fused_name)
        gm.add_submodule(fused_name, fused_lin)

        # Insert fused call right before the earliest sibling in topological order
        anchor = siblings[0]
        with gm.graph.inserting_before(anchor):
            fused_call = gm.graph.call_module(fused_name, (src_node,))
            split_call = gm.graph.call_function(torch.split, (fused_call, split_sizes), {"dim": -1})
            for idx, sib in enumerate(siblings):
                chunk_node = gm.graph.call_function(operator.getitem, (split_call, idx))
                chunk_node.meta.update(sib.meta)
                sib.replace_all_uses_with(chunk_node)

        events.append(
            RewriteEvent(
                phase="horizontal_fusion",
                rule_name="sibling_linear_fusion",
                description=(
                    f"Fused {len(siblings)} parallel Linear projections "
                    f"({[str(s.target) for s in siblings]}) -> {fused_name} ({in_f} -> {total_out})"
                ),
            )
        )

    if events:
        gm.graph.eliminate_dead_code()
        _cleanup_unused_submodules_and_buffers(gm)
        gm.recompile()
    return events


def eliminate_identities_and_cse(gm: fx.GraphModule, enable_cse: bool = True) -> list[RewriteEvent]:
    """Remove identity slices/casts/dropouts and deduplicate common pure subexpressions."""
    events: list[RewriteEvent] = []
    modules = dict(gm.named_modules())
    removed_identities = 0

    # 1. Remove eval-time no-op modules (nn.Identity, nn.Dropout) and full-range slices
    for node in list(gm.graph.nodes):
        if node.op == "call_module":
            mod = modules.get(str(node.target))
            if isinstance(mod, (nn.Identity, nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.Dropout3d)):
                if node.args:
                    node.replace_all_uses_with(node.args[0])
                    removed_identities += 1
        elif node.op == "call_function" and node.target is operator.getitem and len(node.args) == 2:
            idx_spec = node.args[1]
            # Detect x[:] or x[:, :, :] where all slice bounds are None
            if isinstance(idx_spec, slice) and idx_spec == slice(None, None, None):
                node.replace_all_uses_with(node.args[0])
                removed_identities += 1
            elif isinstance(idx_spec, tuple) and all(
                isinstance(s, slice) and s == slice(None, None, None) for s in idx_spec
            ):
                node.replace_all_uses_with(node.args[0])
                removed_identities += 1
        elif node.op == "call_method" and str(node.target) in ("to", "type") and len(node.args) == 2:
            src = node.args[0]
            if isinstance(src, fx.Node) and src.meta.get("markat_dtype") == node.args[1]:
                node.replace_all_uses_with(src)
                removed_identities += 1

    # 2. Common Subexpression Elimination (CSE) for pure functional/method ops
    cse_count = 0
    if enable_cse:
        seen_exprs: dict[tuple[Any, ...], fx.Node] = {}
        impure_names = {"rand", "randn", "randint", "bernoulli", "dropout", "empty", "normal_"}
        for node in list(gm.graph.nodes):
            if node.op not in ("call_function", "call_method"):
                continue
            tname = getattr(node.target, "__name__", str(node.target))
            if tname in impure_names or tname.endswith("_"):
                continue
            try:
                key = (
                    node.op,
                    node.target,
                    node.args,
                    tuple(sorted(node.kwargs.items())),
                )
                hash(key)
            except TypeError:
                continue
            existing = seen_exprs.get(key)
            if existing is not None and existing is not node:
                node.replace_all_uses_with(existing)
                cse_count += 1
            else:
                seen_exprs[key] = node

    if removed_identities > 0 or cse_count > 0:
        gm.graph.eliminate_dead_code()
        _cleanup_unused_submodules_and_buffers(gm)
        gm.recompile()
        events.append(
            RewriteEvent(
                phase="cleanup",
                rule_name="identity_and_cse",
                description=f"Removed {removed_identities} no-op/identity node(s) and merged {cse_count} duplicate subexpression(s)",
            )
        )
    return events
