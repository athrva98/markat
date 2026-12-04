# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Compile-time constant folding and Conv/Linear + BatchNorm / LayerNorm affine folding."""

from __future__ import annotations

import copy
from typing import Any

import torch
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.fusion import fuse_conv_bn_eval, fuse_linear_bn_eval

from markat.egraph.pass_runner import _cleanup_unused_submodules_and_buffers
from markat.frontend.metadata import resolve_attr
from markat.report import RewriteEvent


def fold_constants(gm: fx.GraphModule) -> list[RewriteEvent]:
    """Evaluate all pure static subgraphs (depending only on parameters/buffers/literals) at compile time."""
    events: list[RewriteEvent] = []
    modules = dict(gm.named_modules())
    env: dict[fx.Node, Any] = {}
    folded_nodes: list[fx.Node] = []

    impure_targets = {
        torch.rand,
        torch.randn,
        torch.randint,
        torch.empty,
        torch.bernoulli,
        torch.normal,
    }
    impure_names = {"rand", "randn", "randint", "empty", "bernoulli", "normal", "normal_", "uniform_"}

    for node in list(gm.graph.nodes):
        if node.op == "placeholder" or node.op == "output":
            continue
        if node.op == "get_attr":
            try:
                env[node] = resolve_attr(gm, str(node.target))
            except Exception:
                pass
            continue

        tname = getattr(node.target, "__name__", str(node.target))
        if node.target in impure_targets or tname in impure_names or tname.endswith("_"):
            continue

        # Check if every Node dependency is already evaluated as a compile-time constant
        in_nodes = node.all_input_nodes
        if not all(n in env for n in in_nodes):
            continue

        # Evaluate node under torch.no_grad()
        try:
            args = fx.map_arg(node.args, lambda n: env[n])
            kwargs = fx.map_arg(node.kwargs, lambda n: env[n])
            with torch.no_grad():
                if node.op == "call_function":
                    val = node.target(*args, **kwargs)
                elif node.op == "call_method":
                    self_obj = args[0]
                    val = getattr(self_obj, str(node.target))(*args[1:], **kwargs)
                elif node.op == "call_module":
                    submod = modules[str(node.target)]
                    val = submod(*args, **kwargs)
                else:
                    continue
            if isinstance(val, (torch.Tensor, int, float, bool)):
                env[node] = val
                folded_nodes.append(node)
        except Exception:
            continue

    if not folded_nodes:
        return events

    # Replace maximal folded nodes (those consumed by non-folded nodes) with registered buffers
    folded_set = set(folded_nodes)
    buf_idx = 0
    replaced_count = 0
    for node in folded_nodes:
        if not any(u not in folded_set for u in node.users):
            continue
        val = env[node]
        if isinstance(val, torch.Tensor):
            while hasattr(gm, f"_folded_const_{buf_idx}"):
                buf_idx += 1
            bname = f"_folded_const_{buf_idx}"
            buf_idx += 1
            gm.register_buffer(bname, val.detach().clone().contiguous())
            with gm.graph.inserting_before(node):
                attr_node = gm.graph.get_attr(bname)
                attr_node.meta["markat_shape"] = tuple(val.shape)
                attr_node.meta["markat_dtype"] = val.dtype
                attr_node.meta["is_static_const"] = True
            for user in list(node.users.keys()):
                if user not in folded_set:
                    user.replace_input_with(node, attr_node)
            replaced_count += 1
        else:
            for user in list(node.users.keys()):
                if user not in folded_set:
                    user.replace_input_with(node, val)
            replaced_count += 1

    if replaced_count > 0:
        gm.graph.eliminate_dead_code()
        _cleanup_unused_submodules_and_buffers(gm)
        gm.recompile()
        events.append(
            RewriteEvent(
                phase="constant_folding",
                rule_name="compile_time_const_eval",
                description=f"Folded {len(folded_nodes)} static op(s) into {replaced_count} precomputed buffer(s)",
            )
        )
    return events


def _set_submodule(gm: fx.GraphModule, target: str, new_mod: nn.Module) -> None:
    parts = target.split(".")
    parent: nn.Module = gm
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], new_mod)


def fold_affine_norms(gm: fx.GraphModule) -> list[RewriteEvent]:
    """Fold Conv+BatchNorm, Linear+BatchNorm, and LayerNorm affine parameters into downstream Linear."""
    events: list[RewriteEvent] = []
    modules = dict(gm.named_modules())

    # 1. Conv1d/2d/3d + BatchNorm and Linear + BatchNorm1d
    for node in list(gm.graph.nodes):
        if node.op != "call_module":
            continue
        bn_mod = modules.get(str(node.target))
        if not isinstance(bn_mod, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
            continue
        if len(node.args) != 1 or not isinstance(node.args[0], fx.Node):
            continue
        prev = node.args[0]
        if prev.op != "call_module" or len(prev.users) != 1:
            continue
        prev_mod = modules.get(str(prev.target))

        if isinstance(prev_mod, (nn.Conv1d, nn.Conv2d, nn.Conv3d)):
            fused_conv = fuse_conv_bn_eval(copy.deepcopy(prev_mod).eval(), copy.deepcopy(bn_mod).eval())
            _set_submodule(gm, str(prev.target), fused_conv)
            modules[str(prev.target)] = fused_conv
            node.replace_all_uses_with(prev)
            events.append(
                RewriteEvent(
                    phase="affine_folding",
                    rule_name="conv_bn_fusion",
                    description=f"Folded {node.target} ({type(bn_mod).__name__}) into {prev.target} ({type(prev_mod).__name__})",
                )
            )
        elif isinstance(prev_mod, nn.Linear) and isinstance(bn_mod, nn.BatchNorm1d):
            # Valid when input is 2D [B, C]
            in_shape = prev.meta.get("markat_shape")
            if in_shape is None or len(in_shape) == 2:
                fused_lin = fuse_linear_bn_eval(copy.deepcopy(prev_mod).eval(), copy.deepcopy(bn_mod).eval())
                _set_submodule(gm, str(prev.target), fused_lin)
                modules[str(prev.target)] = fused_lin
                node.replace_all_uses_with(prev)
                events.append(
                    RewriteEvent(
                        phase="affine_folding",
                        rule_name="linear_bn_fusion",
                        description=f"Folded {node.target} (BatchNorm1d) into {prev.target} (Linear)",
                    )
                )

    # 2. LayerNorm affine absorption into exclusively-Linear consumers:
    #    LN(x) = LN_raw(x) * gamma + beta
    #    Linear(LN(x)) = LN_raw(x) @ diag(gamma) @ W^T + (beta @ W^T + b)
    for node in list(gm.graph.nodes):
        if node.op != "call_module" or not node.users:
            continue
        ln_mod = modules.get(str(node.target))
        if not isinstance(ln_mod, nn.LayerNorm) or not ln_mod.elementwise_affine:
            continue
        if len(ln_mod.normalized_shape) != 1:
            continue
        d_norm = ln_mod.normalized_shape[0]

        # Check that ALL consumers of this LayerNorm are nn.Linear modules with in_features == d_norm
        users = list(node.users.keys())
        if not all(
            u.op == "call_module"
            and isinstance(modules.get(str(u.target)), nn.Linear)
            and modules[str(u.target)].in_features == d_norm
            # Ensure each consumer Linear is only called once in the graph
            and sum(1 for n in gm.graph.nodes if n.op == "call_module" and n.target == u.target) == 1
            for u in users
        ):
            continue

        gamma = ln_mod.weight.detach() if ln_mod.weight is not None else torch.ones(d_norm)
        beta = ln_mod.bias.detach() if ln_mod.bias is not None else torch.zeros(d_norm)

        with torch.no_grad():
            for u in users:
                lin_mod = copy.deepcopy(modules[str(u.target)])
                assert isinstance(lin_mod, nn.Linear)
                # W_new = W * gamma.unsqueeze(0)  [out_features, in_features]
                w_orig = lin_mod.weight.detach()
                b_shift = torch.matmul(w_orig, beta)
                w_new = w_orig * gamma.unsqueeze(0)

                new_lin = nn.Linear(
                    lin_mod.in_features,
                    lin_mod.out_features,
                    bias=True,
                    dtype=w_orig.dtype,
                    device=w_orig.device,
                )
                new_lin.weight.copy_(w_new)
                if lin_mod.bias is not None:
                    new_lin.bias.copy_(lin_mod.bias.detach() + b_shift)
                else:
                    new_lin.bias.copy_(b_shift)
                new_lin.eval()
                for p in new_lin.parameters():
                    p.requires_grad_(False)
                _set_submodule(gm, str(u.target), new_lin)
                modules[str(u.target)] = new_lin

        # Replace LayerNorm with affine-free LayerNorm
        raw_ln = nn.LayerNorm(
            ln_mod.normalized_shape,
            eps=ln_mod.eps,
            elementwise_affine=False,
        ).eval()
        _set_submodule(gm, str(node.target), raw_ln)
        modules[str(node.target)] = raw_ln
        events.append(
            RewriteEvent(
                phase="affine_folding",
                rule_name="layernorm_affine_absorption",
                description=(
                    f"Absorbed affine scale/shift of {node.target} (LayerNorm) into "
                    f"{len(users)} downstream Linear layer(s)"
                ),
            )
        )

    if events:
        gm.graph.eliminate_dead_code()
        _cleanup_unused_submodules_and_buffers(gm)
        gm.recompile()
    return events
