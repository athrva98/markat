# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Residual-stream orthogonal rotation: QuaRot/SpinQuant-style weight conjugation (MKT-301 slice 1).

Identifies ``Embedding/PatchEmbed -> [Norm -> branch -> ResidualAdd]* -> FinalNorm -> Head`` components and
conjugates the residual stream by an exact orthonormal Sylvester Walsh-Hadamard matrix ``Q`` (``Q^T Q = I``):
Linears reading the normed stream fuse ``W_in <- W_in @ diag(gamma) @ Q`` (each norm is swapped to a bare
``RMSNorm`` with its gain/bias folded into the adjacent weights) and projections writing into the stream fuse
``W_out <- Q^T @ W_out`` (``nn.Linear.weight`` stores exactly that column-convention matrix); with
``branch_rot(y) = Q^T f(Q y)`` and unchanged residual adds the composed function is equivalent up to float
rounding with zero inserted operators. LayerNorm mean-centering: when the scale/gain structure permits (all
component norms are LayerNorms) the stream writers fold the rotated mean projection ``P = I - (1/D) 1 1^T``
(``P_y = Q^T P Q`` zeroes stream channel 0 for the Sylvester order) and each LayerNorm is swapped to a bare
``RMSNorm`` with gain/bias fused into adjacent weights; all-RMSNorm components need no projection, mixed ones
skip by name. ``Q`` exists only for power-of-two stream dimensions (others skip, never approximate); the fusion
is a pure pre-pass inserting no operator — no FastWalshHadamard kernel (slice 2).
"""

from __future__ import annotations

import math, operator

import torch
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F

from markat.diagnostics.provenance import next_rewrite_key
from markat.passes.folding import _set_submodule
from markat.quantization.smoothing import _materialize_owned
from markat.report import RewriteEvent

_EMBEDDER_TYPES = (nn.Linear, nn.Conv2d, nn.Embedding)
_NORM_TYPES = (nn.LayerNorm, nn.RMSNorm)
_LAYOUT_METHODS = frozenset({"view", "reshape", "transpose", "flatten", "permute", "contiguous", "mean"})
_HEAD_FUNCTIONS = frozenset({torch.flatten, torch.transpose, torch.reshape, torch.permute, torch.mean})
# Ops allowed INSIDE a branch (norm -> writer Linear); none may sit between the writer
# and the residual add: the conjugation folds only the writer's weight.
_CORE_FUNCTIONS = _HEAD_FUNCTIONS | frozenset({
    operator.getitem, operator.add, operator.mul, torch.add, getattr, F.gelu, F.silu, F.relu, torch.relu,
    torch.sigmoid, torch.softmax, F.softmax, torch.matmul, torch.mul, torch.split, torch.chunk,
})

def build_sylvester_hadamard(dim: int, device: torch.device | None = None, dtype: torch.dtype = torch.float32):
    """Build the exact orthonormal Sylvester Walsh-Hadamard matrix (``Q^T Q = I``).

    Sylvester recursion normalized by ``1/sqrt(dim)``; requires a power-of-two ``dim`` (otherwise ``None``:
    the component is skipped). ``dim >= 4`` is symmetric, ``det = +1``; the ``dim == 2`` reflection is
    sign-adjusted to keep ``det = +1`` while orthonormal."""
    if dim < 2 or dim & (dim - 1) != 0:
        return None
    q = torch.tensor([[1.0]], dtype=torch.float64)  # exact recursion, normalized before the dtype cast
    n = 1
    while n < dim:
        q = torch.cat([torch.cat([q, q], dim=1), torch.cat([q, -q], dim=1)], dim=0)
        n *= 2
    q = q / math.sqrt(float(dim))
    if dim == 2:
        q[:, 1] = -q[:, 1]  # base-case reflection -> proper rotation
    return q.to(device=device, dtype=dtype)

def _passthrough(node: fx.Node, core: bool = False) -> bool:
    if node.op == "call_method":
        return str(node.target) in _LAYOUT_METHODS or (core and str(node.target) in ("chunk", "split"))
    return node.op == "call_function" and node.target in (_CORE_FUNCTIONS if core else _HEAD_FUNCTIONS)

def _norm_width(mod: nn.Module | None) -> int | None:
    return int(mod.normalized_shape[0]) if isinstance(mod, _NORM_TYPES) and len(mod.normalized_shape) == 1 else None

def _back_to_module(node: fx.Node | None) -> fx.Node | None:
    while node is not None and node.op in ("call_function", "call_method"):
        if not _passthrough(node):
            return None
        node = node.args[0] if node.args and isinstance(node.args[0], fx.Node) else None
    return node if node is not None and node.op == "call_module" else None

def _gain(norm: nn.Module, dim: int) -> tuple[torch.Tensor, torch.Tensor | None]:
    gamma = norm.weight.detach().float() if norm.weight is not None else torch.ones(dim)
    return gamma, norm.bias.detach().float() if isinstance(norm, nn.LayerNorm) and norm.bias is not None else None

def _branch_norm_and_inputs(writer: fx.Node, modules: dict[str, nn.Module], dim: int):
    norm, seen, calls = None, set(), []
    work = [a for a in writer.args if isinstance(a, fx.Node)]
    while work:
        node = work.pop()
        if node in seen:
            continue
        seen.add(node)
        if node.op == "call_module":
            mod = modules[str(node.target)]
            width = _norm_width(mod)
            if width is not None:
                if width != dim or (norm is not None and norm != node.target):
                    return None, [], "unsupported_norm_kind_mix"
                norm = node.target
                continue
            if not isinstance(mod, nn.Linear):
                return None, [], "unsupported_branch_structure"
            calls.append(node)
        elif not _passthrough(node, core=True):
            return None, [], "unsupported_branch_structure"
        work.extend(a for a in node.args if isinstance(a, fx.Node))
    if norm is None:
        return None, [], "unsupported_branch_structure"
    inputs = [n for n in [writer, *calls] if any(getattr(a, "target", None) == norm for a in n.args if isinstance(a, fx.Node))]
    return norm, inputs, None

def _anchored_heads(gm: fx.GraphModule, modules: dict[str, nn.Module]):
    """``(final-norm, head Linears)`` per norm whose consumers reach a graph output, plus rejected anchors."""
    results, rejected_anchors = [], []
    for node in gm.graph.nodes:
        if node.op != "call_module" or _norm_width(modules.get(str(node.target))) is None:
            continue
        frontier, seen, heads = [(u, False) for u in node.users], set(), []
        anchored = rejected = False
        while frontier:
            u, past = frontier.pop()
            if (u, past) in seen:
                continue
            seen.add((u, past))
            if u.op == "output":
                if past:
                    anchored = True
                else:
                    rejected = True  # a raw norm-value edge straight to a graph output
            elif u.op == "call_module" and isinstance(modules[str(u.target)], nn.Linear):
                if not past:
                    heads.append(u)
                frontier.extend((v, True) for v in u.users)  # reachability only past a head
            elif _passthrough(u):
                frontier.extend((v, past) for v in u.users)
            else:
                rejected = rejected or not past  # unfolded consumer of the raw norm value
        if rejected:
            rejected_anchors.append(node.name)
        elif anchored:
            results.append((node, heads))
    return results, rejected_anchors

def _identify_component(gm: fx.GraphModule, anchor: fx.Node, modules: dict[str, nn.Module], heads: list[fx.Node]):
    dim = _norm_width(modules[str(anchor.target)])
    by_target = {str(n.target): n for n in gm.graph.nodes if n.op == "call_module"}
    blocks, cur, chain = [], anchor.args[0], None
    kinds = {type(modules[str(anchor.target)])}
    while isinstance(cur, fx.Node) and cur.op == "call_function" and cur.target in (operator.add, torch.add):
        writer = carry = norm = w_ins = None
        reason = None
        for a, b in ((cur.args[0], cur.args[1]), (cur.args[1], cur.args[0])):
            candidate = _back_to_module(b)
            if candidate is None:
                continue
            # only the ordering whose writer's branch BFS reaches a norm is the branch
            norm, w_ins, bfs_reason = _branch_norm_and_inputs(candidate, modules, dim)
            if bfs_reason is None:
                writer, carry = candidate, a
                break
            reason = bfs_reason if reason is None else reason
        if writer is None:
            return anchor.name, reason or "unsupported_branch_structure"
        if not isinstance(modules[str(writer.target)], nn.Linear) or modules[str(writer.target)].out_features != dim:
            return str(writer.target), "unsupported_branch_structure"
        norm_node = by_target[norm]
        if norm_node.args[0] is not carry or any(u not in w_ins for u in norm_node.users):
            return norm, "unsupported_stream_consumer"
        boundary = (anchor,) if chain is None else chain
        if any(u not in boundary for u in cur.users) or any(u not in (norm_node, cur) for u in carry.users):
            return anchor.name, "unsupported_stream_consumer"
        blocks.append((norm, w_ins, str(writer.target)))
        kinds.add(type(modules[norm]))
        chain, cur = (norm_node, cur), carry
    source = _back_to_module(cur) if isinstance(cur, fx.Node) else None
    if source is None or not isinstance(modules[str(source.target)], _EMBEDDER_TYPES) or any(
        u not in ((anchor,) if chain is None else chain) for u in cur.users
    ):
        return anchor.name, "unsupported_stream_source"
    if len(kinds) != 1:
        return anchor.name, "unsupported_norm_kind_mix"
    return {"dim": dim, "blocks": blocks, "heads": heads, "emb": str(source.target),
            "ln": issubclass(kinds.pop(), nn.LayerNorm)}

def _fold(module: nn.Module, mat: torch.Tensor, beta: torch.Tensor | None = None, write: bool = False) -> None:
    with torch.no_grad():
        w = module.weight.detach().float()
        if isinstance(module, nn.Embedding):
            module.weight.copy_((w @ mat.t()).to(module.weight.dtype))
            return
        if isinstance(module, nn.Conv2d):
            shape = tuple(w.shape)
            module.weight.copy_((mat @ w.reshape(shape[0], -1)).to(module.weight.dtype).reshape(shape))
        else:
            module.weight.copy_(((mat @ w) if write else (w @ mat)).to(module.weight.dtype))
        if module.bias is not None:
            b = module.bias.detach().float()
            module.bias.copy_(((mat @ b) if write else (b if beta is None else b + w @ beta)).to(module.bias.dtype))

def rotate_residual_streams(gm: fx.GraphModule, skip_rewrites: set[str] | None = None) -> tuple[list[dict], list[tuple[str, str]]]:
    """Identify and conjugate every connected residual component; returns (components, skips) records."""
    components, skips = [], []
    modules = dict(gm.named_modules())
    anchors, rejected = _anchored_heads(gm, modules)
    skips.extend((name, "unsupported_stream_consumer") for name in rejected)
    for anchor, heads in anchors:
        key = next_rewrite_key(gm, "outlier_smoothing", "residual_stream_rotation")
        if skip_rewrites and key in skip_rewrites:
            continue
        comp = _identify_component(gm, anchor, modules, heads)
        if isinstance(comp, tuple):
            skips.append(comp); continue
        dim = comp["dim"]
        param = next(modules[comp["emb"]].parameters())
        q = build_sylvester_hadamard(dim, device=param.device, dtype=param.dtype)
        if q is None:
            skips.append((anchor.name, "stream_dim_not_power_of_two")); continue
        occurrences = [(comp["emb"], None, "emb")] + [(str(c.target), None, "head") for c in heads]
        for block_index, (_, inputs, writer_name) in enumerate(comp["blocks"]):
            occurrences += [(str(c.target), block_index, "reader") for c in inputs]
            occurrences.append((writer_name, block_index, "writer"))
        roles_by_path: dict[str, list] = {}
        for path, block, role in occurrences:
            roles_by_path.setdefault(path, []).append((block, role))
        owners: dict[int, str] = {}
        tied = False
        for path, roles in roles_by_path.items():
            # the minimal residual branch x + fc(norm(x)) folds fc as both the block's
            # reader and writer: the dual role composes exactly (Q^T P W diag(gamma) Q).
            # Every other repetition shares one weight across roles or blocks and would
            # fold it twice under the owned copies.
            dual = len(roles) == 2 and roles[0][0] == roles[1][0] and {r[1] for r in roles} == {"reader", "writer"}
            if len(roles) > 1 and not dual:
                tied = True
            mod = modules[path]
            for param in (mod.weight, getattr(mod, "bias", None)):
                if param is not None and owners.setdefault(id(param), path) != path:
                    tied = True
        if tied:
            skips.append((anchor.name, "tied_weights_unsupported")); continue
        u = q.t() @ torch.ones(dim, device=q.device, dtype=q.dtype)
        eye = torch.eye(dim, device=q.device, dtype=q.dtype)
        write = ((eye - torch.outer(u, u) / dim) if comp["ln"] else eye) @ q.t()

        ln_fusions = sum(isinstance(modules[n], nn.LayerNorm) for n, _, _ in comp["blocks"])
        ln_fusions += int(isinstance(modules[str(anchor.target)], nn.LayerNorm))
        for norm_name, inputs, writer_name in comp["blocks"]:
            gamma, beta = _gain(modules[norm_name], dim)
            for call in inputs:
                _fold(_materialize_owned(gm, modules, str(call.target)), gamma.unsqueeze(1) * q, beta)
            _set_submodule(gm, norm_name, (bare := nn.RMSNorm(dim, eps=modules[norm_name].eps, elementwise_affine=False).eval()))
            modules[norm_name] = bare
            _fold(_materialize_owned(gm, modules, writer_name), write, write=True)
        gamma, beta = _gain(modules[str(anchor.target)], dim)
        for call in heads:
            _fold(_materialize_owned(gm, modules, str(call.target)), gamma.unsqueeze(1) * q, beta)
        anchor_name = str(anchor.target)
        _set_submodule(gm, anchor_name, (bare := nn.RMSNorm(dim, eps=modules[anchor_name].eps, elementwise_affine=False).eval()))
        modules[anchor_name] = bare
        _fold(_materialize_owned(gm, modules, comp["emb"]), write, write=True)
        components.append({
            "rewrite_id": key, "anchor": anchor.name, "stream_dim": dim, "blocks": len(comp["blocks"]),
            "layernorm_fusions": ln_fusions,
            "fused_linears": sum(len(i) for _, i, _ in comp["blocks"]) + len(comp["blocks"]) + len(heads)})
    return components, skips

def apply_residual_stream_rotations(gm: fx.GraphModule, skip_rewrites: set[str] | None = None) -> list[RewriteEvent]:
    """Opt-in quantization pre-pass: conjugate residual streams by Hadamard ``Q`` (zero inserted ops)."""
    components, _ = rotate_residual_streams(gm, skip_rewrites=skip_rewrites)
    events = [
        RewriteEvent(
            "outlier_smoothing", "residual_stream_rotation",
            f"Conjugated residual stream (dim={c['stream_dim']}, blocks={c['blocks']}, "
            f"layernorm_fusions={c['layernorm_fusions']}, fused_linears={c['fused_linears']})"
            " by an orthonormal Sylvester Walsh-Hadamard matrix: 0 inserted operators",
            rewrite_id=c["rewrite_id"], target_nodes=(c["anchor"],),
        )
        for c in components
    ]
    if events:
        gm.recompile()
    return events
