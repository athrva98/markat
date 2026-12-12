# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Horizontal sibling Linear fusion (e.g., QKV / SwiGLU) and graph-level CSE / identity cleanup."""

from __future__ import annotations

from collections import defaultdict
import math
import operator
from typing import Any, Sequence

import torch
import torch.fx as fx
import torch.nn as nn

from markat.diagnostics.provenance import next_rewrite_key
from markat.egraph.pass_runner import _cleanup_unused_submodules_and_buffers
from markat.quantization.protection import is_protected_module
from markat.report import RewriteEvent


def _cse_key_component(value: Any) -> Any:
    """CSE key component that keeps ``-0.0`` distinct from ``+0.0``.

    ``-0.0 == 0.0`` and their hashes agree, so a raw args tuple would merge
    ``x + -0.0`` with ``x + 0.0`` and flip a negative-zero input's sign
    (MKT-1306). Floats therefore key on (value, sign bit); tuples recurse.
    Every other value (including unhashable containers, which the caller's
    ``hash()`` guard then skips exactly as before) is passed through.
    """
    if isinstance(value, float):
        return ("__cse_float__", value, math.copysign(1.0, value))
    if isinstance(value, tuple):
        return tuple(_cse_key_component(item) for item in value)
    return value


def fuse_horizontal_linears(
    gm: fx.GraphModule,
    skip_rewrites: set[str] | None = None,
    protected_module_patterns: Sequence[str] = (),
) -> list[RewriteEvent]:
    """Fuse 2+ sibling `nn.Linear` ops sharing the same input tensor into one GEMM + `torch.split`.

    A sibling whose module path matches ``protected_module_patterns`` is never
    merged (MKT-230): the fused module's generated name matches no protection
    pattern, so the name-based precision lock would silently stop applying to
    its weights and the planner could plan INT8 for FP32/FP16/BF16-only heads.
    """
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
        # Precision-locked members are excluded before any fusion decision:
        # their weights must stay under module paths the planner still
        # protects. The list preserves graph order, so [0] below remains the
        # topologically earliest fuseable sibling.
        fuseable = [
            sib
            for sib in siblings
            if not is_protected_module(str(sib.target), protected_module_patterns)
        ]
        if len(fuseable) < 2:
            continue
        lin_mods = [modules[str(s.target)] for s in fuseable]
        assert all(isinstance(m, nn.Linear) for m in lin_mods)

        # Ensure compatible in_features, dtype, and device
        in_f = lin_mods[0].in_features
        dtype = lin_mods[0].weight.dtype
        device = lin_mods[0].weight.device
        if not all(m.in_features == in_f and m.weight.dtype == dtype and m.weight.device == device for m in lin_mods):
            continue
        key = next_rewrite_key(gm, "horizontal_fusion", "sibling_linear_fusion")
        if skip_rewrites and key in skip_rewrites:
            continue
        carried = tuple(
            lineage
            for lineage in (s.meta.get("markat_lineage") for s in fuseable)
            if lineage is not None
        )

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
        anchor = fuseable[0]
        with gm.graph.inserting_before(anchor):
            fused_call = gm.graph.call_module(fused_name, (src_node,))
            split_call = gm.graph.call_function(torch.split, (fused_call, split_sizes), {"dim": -1})
            for idx, sib in enumerate(fuseable):
                chunk_node = gm.graph.call_function(operator.getitem, (split_call, idx))
                chunk_node.meta.update(sib.meta)
                sib.replace_all_uses_with(chunk_node)

        events.append(
            RewriteEvent(
                phase="horizontal_fusion",
                rule_name="sibling_linear_fusion",
                description=(
                    f"Fused {len(fuseable)} parallel Linear projections "
                    f"({[str(s.target) for s in fuseable]}) -> {fused_name} ({in_f} -> {total_out})"
                ),
                rewrite_id=key,
                target_nodes=(fused_call.name,),
                carried_lineage=carried,
            )
        )

    if events:
        gm.graph.eliminate_dead_code()
        _cleanup_unused_submodules_and_buffers(gm)
        gm.recompile()
    return events


def eliminate_identities_and_cse(
    gm: fx.GraphModule,
    enable_cse: bool = True,
    skip_rewrites: set[str] | None = None,
) -> list[RewriteEvent]:
    """Remove identity slices/casts/dropouts and deduplicate common pure subexpressions."""
    events: list[RewriteEvent] = []
    modules = dict(gm.named_modules())
    removed_identities = 0
    key = next_rewrite_key(gm, "cleanup", "identity_and_cse")
    # A bisect selection disables only the identity-elision half of this pass;
    # common-subexpression elimination is always kept because it is required by
    # later phases and is not a separately addressable transformation.
    skip_identities = bool(skip_rewrites and key in skip_rewrites)
    target_names: list[str] = []
    carried: list[Any] = []

    def _replaced(node: fx.Node, survivor: Any) -> None:
        if not isinstance(survivor, fx.Node):
            return
        lineage_raw = node.meta.get("markat_lineage")
        if lineage_raw is not None:
            carried.append(lineage_raw)
        target_names.append(survivor.name)

    # 1. Remove eval-time no-op modules (nn.Identity, nn.Dropout) and full-range slices
    identity_nodes = [] if skip_identities else list(gm.graph.nodes)
    for node in identity_nodes:
        if node.op == "call_module":
            mod = modules.get(str(node.target))
            if isinstance(mod, (nn.Identity, nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.Dropout3d)):
                if node.args:
                    _replaced(node, node.args[0])
                    node.replace_all_uses_with(node.args[0])
                    removed_identities += 1
        elif node.op == "call_function" and node.target is operator.getitem and len(node.args) == 2:
            idx_spec = node.args[1]
            # Detect x[:] or x[:, :, :] where all slice bounds are None
            if isinstance(idx_spec, slice) and idx_spec == slice(None, None, None):
                _replaced(node, node.args[0])
                node.replace_all_uses_with(node.args[0])
                removed_identities += 1
            elif isinstance(idx_spec, tuple) and all(
                isinstance(s, slice) and s == slice(None, None, None) for s in idx_spec
            ):
                _replaced(node, node.args[0])
                node.replace_all_uses_with(node.args[0])
                removed_identities += 1
        elif node.op == "call_method" and str(node.target) in ("to", "type") and len(node.args) == 2:
            src = node.args[0]
            if isinstance(src, fx.Node) and src.meta.get("markat_dtype") == node.args[1]:
                _replaced(node, src)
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
                expr_key = (
                    node.op,
                    node.target,
                    _cse_key_component(node.args),
                    tuple(
                        (key, _cse_key_component(val))
                        for key, val in sorted(node.kwargs.items())
                    ),
                )
                hash(expr_key)
            except TypeError:
                continue
            existing = seen_exprs.get(expr_key)
            if existing is not None and existing is not node:
                _replaced(node, existing)
                node.replace_all_uses_with(existing)
                cse_count += 1
            else:
                seen_exprs[expr_key] = node

    if removed_identities > 0 or cse_count > 0:
        gm.graph.eliminate_dead_code()
        _cleanup_unused_submodules_and_buffers(gm)
        gm.recompile()
        # When bisect disabled the identity half, a CSE-only event must not
        # claim the skipped key in the applied-items list; the addressable
        # transformation did not run.
        applied_key = "" if skip_identities and removed_identities == 0 else key
        events.append(
            RewriteEvent(
                phase="cleanup",
                rule_name="identity_and_cse",
                description=f"Removed {removed_identities} no-op/identity node(s) and merged {cse_count} duplicate subexpression(s)",
                rewrite_id=applied_key,
                target_nodes=tuple(dict.fromkeys(target_names)),
                carried_lineage=tuple(carried),
            )
        )
    return events
