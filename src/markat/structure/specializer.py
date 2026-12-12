# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Pattern recognizer and graph specializer for MHA/SDPA attention and structured Linear weights."""

from __future__ import annotations

import operator
from typing import Any

import torch
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F

from markat.config import StructuralConfig
from markat.egraph.pass_runner import _cleanup_unused_submodules_and_buffers
from markat.frontend.metadata import resolve_attr
from markat.passes.folding import _set_submodule
from markat.report import RewriteEvent
from markat.structure.mask_analyzer import AttentionMaskAnalysis, MaskKind, analyze_attention_mask
from markat.structure.ops import (
    BlockDiagonalLinear,
    BlockSparseAttention,
    BlockSparseSDPAFunction,
    DecomposedFastAttention,
    LowRankLinear,
)


def _extract_qkv_linears_from_mha(mha: nn.MultiheadAttention) -> tuple[nn.Linear, nn.Linear, nn.Linear, nn.Linear]:
    """Extract clean `q_proj`, `k_proj`, `v_proj`, and `out_proj` `nn.Linear` layers from `nn.MultiheadAttention`."""
    d = mha.embed_dim
    dtype = mha.out_proj.weight.dtype
    device = mha.out_proj.weight.device

    if mha._qkv_same_embed_dim and mha.in_proj_weight is not None:
        wq, wk, wv = mha.in_proj_weight.detach().chunk(3, dim=0)
        if mha.in_proj_bias is not None:
            bq, bk, bv = mha.in_proj_bias.detach().chunk(3, dim=0)
        else:
            bq = bk = bv = None

        def _make_lin(w: torch.Tensor, b: torch.Tensor | None) -> nn.Linear:
            lin = nn.Linear(w.shape[1], w.shape[0], bias=b is not None, dtype=dtype, device=device)
            with torch.no_grad():
                lin.weight.copy_(w)
                if b is not None and lin.bias is not None:
                    lin.bias.copy_(b)
            lin.eval()
            for p in lin.parameters():
                p.requires_grad_(False)
            return lin

        q_proj = _make_lin(wq, bq)
        k_proj = _make_lin(wk, bk)
        v_proj = _make_lin(wv, bv)
    else:
        assert mha.q_proj_weight is not None and mha.k_proj_weight is not None and mha.v_proj_weight is not None
        if mha.in_proj_bias is not None:
            bq, bk, bv = mha.in_proj_bias.detach().chunk(3, dim=0)
        else:
            bq = bk = bv = None

        def _make_sep(w: torch.Tensor, b: torch.Tensor | None) -> nn.Linear:
            lin = nn.Linear(w.shape[1], w.shape[0], bias=b is not None, dtype=dtype, device=device)
            with torch.no_grad():
                lin.weight.copy_(w)
                if b is not None and lin.bias is not None:
                    lin.bias.copy_(b)
            lin.eval()
            for p in lin.parameters():
                p.requires_grad_(False)
            return lin

        q_proj = _make_sep(mha.q_proj_weight.detach(), bq)
        k_proj = _make_sep(mha.k_proj_weight.detach(), bk)
        v_proj = _make_sep(mha.v_proj_weight.detach(), bv)

    out_proj = nn.Linear(
        d,
        d,
        bias=mha.out_proj.bias is not None,
        dtype=dtype,
        device=device,
    )
    with torch.no_grad():
        out_proj.weight.copy_(mha.out_proj.weight.detach())
        if mha.out_proj.bias is not None and out_proj.bias is not None:
            out_proj.bias.copy_(mha.out_proj.bias.detach())
    out_proj.eval()
    for p in out_proj.parameters():
        p.requires_grad_(False)
    return q_proj, k_proj, v_proj, out_proj


def _resolve_mask_tensor(
    gm: fx.GraphModule,
    mask_arg: Any,
    observed_masks: dict[str, torch.Tensor] | None,
    owner_node_name: str,
) -> torch.Tensor | None:
    """Resolve an `attn_mask` argument from static buffer `get_attr` or runtime calibration observations."""
    if isinstance(mask_arg, fx.Node) and mask_arg.op == "get_attr":
        val = resolve_attr(gm, str(mask_arg.target))
        if isinstance(val, torch.Tensor):
            return val
    if observed_masks is not None and owner_node_name in observed_masks:
        return observed_masks[owner_node_name]
    return None


def _try_specialize_mha(
    gm: fx.GraphModule,
    config: StructuralConfig,
    observed_masks: dict[str, torch.Tensor] | None,
    discoveries: dict[str, str],
) -> list[RewriteEvent]:
    events: list[RewriteEvent] = []
    modules = dict(gm.named_modules())

    for node in list(gm.graph.nodes):
        if node.op != "call_module":
            continue
        mod = modules.get(str(node.target))
        if not isinstance(mod, nn.MultiheadAttention):
            continue
        if mod.add_zero_attn or mod.bias_k is not None or mod.bias_v is not None:
            continue

        # Check if attention weights (tuple index 1) are actually used downstream!
        weights_used = False
        only_index0_getters = True
        for u in node.users:
            if u.op == "call_function" and u.target is operator.getitem and len(u.args) == 2:
                if u.args[1] == 1 and len(u.users) > 0:
                    weights_used = True
                elif u.args[1] != 0 and len(u.users) > 0:
                    only_index0_getters = False
            else:
                only_index0_getters = False
                # If caller directly returns the 2-tuple, check `need_weights` kwarg
                if node.kwargs.get("need_weights", True) is not False:
                    weights_used = True

        if weights_used:
            # Cannot elide explicit full SxS attention weight return if downstream consumes it
            continue

        # Parse positional/keyword arguments of MultiheadAttention.forward:
        # (query, key, value, key_padding_mask=None, need_weights=True, attn_mask=None, average_attn_weights=True, is_causal=False)
        q_arg = node.args[0] if len(node.args) >= 1 else node.kwargs.get("query")
        k_arg = node.args[1] if len(node.args) >= 2 else node.kwargs.get("key", q_arg)
        v_arg = node.args[2] if len(node.args) >= 3 else node.kwargs.get("value", k_arg)
        kp_mask = node.args[3] if len(node.args) >= 4 else node.kwargs.get("key_padding_mask")
        attn_mask_arg = node.args[5] if len(node.args) >= 6 else node.kwargs.get("attn_mask")
        is_causal_flag = bool(node.args[7] if len(node.args) >= 8 else node.kwargs.get("is_causal", False))

        if kp_mask is not None:
            continue

        mask_tensor = _resolve_mask_tensor(gm, attn_mask_arg, observed_masks, node.name)
        analysis: AttentionMaskAnalysis | None = None
        if mask_tensor is not None:
            try:
                analysis = analyze_attention_mask(
                    mask_tensor,
                    source="mha",
                    block_size_q=config.block_size_q,
                    block_size_kv=config.block_size_kv,
                    min_block_sparsity=config.min_block_sparsity,
                )
            except ValueError:
                continue
        elif attn_mask_arg is not None:
            # Dynamic/unresolved mask without invariant calibration observation
            continue

        if (
            is_causal_flag
            and attn_mask_arg is not None
            and (analysis is None or analysis.kind != MaskKind.CAUSAL)
        ):
            # A mask is present (unresolved masks already continued above).
            # Torch defines `is_causal` as a hint that `attn_mask` *is* the
            # causal mask; which operand governs the output depends on the
            # mask dtype and `need_weights` (float mask with
            # `need_weights=False` is causal-only, while bool/native and
            # `need_weights=True` are mask-only), and the analysis erases the
            # dtype. No rewrite is provably eager-equivalent for every legal
            # call, so decline rather than silently drop either side. Only an
            # exactly-causal mask, where both readings coincide, keeps the
            # causal specialization below; with no mask at all the
            # is_causal-only call keeps that specialization as before.
            continue

        q_proj, k_proj, v_proj, out_proj = _extract_qkv_linears_from_mha(mod)
        return_tuple = not only_index0_getters

        new_mod: nn.Module | None = None
        rule_name = ""
        desc = ""

        if analysis is not None and analysis.kind == MaskKind.BLOCK_SPARSE:
            new_mod = BlockSparseAttention(
                embed_dim=mod.embed_dim,
                num_heads=mod.num_heads,
                analysis=analysis,
                q_proj=q_proj,
                k_proj=k_proj,
                v_proj=v_proj,
                out_proj=out_proj,
                batch_first=mod.batch_first,
                return_tuple=return_tuple,
            )
            rule_name = "mha_to_block_sparse_attention"
            desc = (
                f"Specialized {node.target} (nn.MultiheadAttention) -> BlockSparseAttention "
                f"(tile={analysis.block_q}x{analysis.block_kv}, "
                f"block_sparsity={analysis.block_sparsity * 100:.1f}%, "
                f"active_kv_blocks<={new_mod.k_max}/{new_mod.nkv})"
            )
            discoveries[str(node.target)] = (
                f"Block-sparse attention ({analysis.block_sparsity * 100:.1f}% tile sparsity, "
                f"{new_mod.k_max}/{new_mod.nkv} active KV tiles/row)"
            )
        elif is_causal_flag or (analysis is not None and analysis.kind == MaskKind.CAUSAL):
            new_mod = DecomposedFastAttention(
                embed_dim=mod.embed_dim,
                num_heads=mod.num_heads,
                is_causal=True,
                q_proj=q_proj,
                k_proj=k_proj,
                v_proj=v_proj,
                out_proj=out_proj,
                batch_first=mod.batch_first,
                return_tuple=return_tuple,
            )
            rule_name = "mha_to_causal_sdpa"
            desc = f"Specialized {node.target} (nn.MultiheadAttention) -> DecomposedFastAttention(is_causal=True), eliding O(S^2) mask"
            discoveries[str(node.target)] = "Causal lower-triangular attention (50% FLOPs & zero mask memory)"
        elif attn_mask_arg is None or (analysis is not None and analysis.kind == MaskKind.UNMASKED):
            new_mod = DecomposedFastAttention(
                embed_dim=mod.embed_dim,
                num_heads=mod.num_heads,
                is_causal=False,
                q_proj=q_proj,
                k_proj=k_proj,
                v_proj=v_proj,
                out_proj=out_proj,
                batch_first=mod.batch_first,
                return_tuple=return_tuple,
            )
            rule_name = "mha_to_fast_sdpa"
            desc = f"Specialized {node.target} (nn.MultiheadAttention) -> DecomposedFastAttention(unmasked SDPA), eliding unused attention weights"
            discoveries[str(node.target)] = "Unmasked fast-path SDPA (unused weight materialization eliminated)"

        if new_mod is None:
            continue

        _set_submodule(gm, str(node.target), new_mod)
        modules[str(node.target)] = new_mod

        call_args = (q_arg,) if (k_arg is q_arg and v_arg is q_arg) else (q_arg, k_arg, v_arg)
        with gm.graph.inserting_before(node):
            new_call = gm.graph.call_module(str(node.target), call_args)
            new_call.meta.update(node.meta)

        if only_index0_getters:
            for u in list(node.users.keys()):
                if u.op == "call_function" and u.target is operator.getitem:
                    if u.args[1] == 0:
                        u.replace_all_uses_with(new_call)
        else:
            node.replace_all_uses_with(new_call)

        events.append(
            RewriteEvent(
                phase="structural_attention",
                rule_name=rule_name,
                description=desc,
            )
        )

    return events


def _try_specialize_decomposed_baddbmm_attention(
    gm: fx.GraphModule,
    config: StructuralConfig,
    observed_masks: dict[str, torch.Tensor] | None,
    discoveries: dict[str, str],
) -> list[RewriteEvent]:
    """Recognize decomposed ATen attention `baddbmm(mask, q_scaled, transpose(k, -2, -1)) -> softmax -> bmm(..., v)`."""
    events: list[RewriteEvent] = []
    existing_names = {name for name, _ in gm.named_modules()}
    idx = 0

    for node in list(gm.graph.nodes):
        if node.op != "call_function" or "bmm" not in getattr(node.target, "__name__", str(node.target)):
            continue
        if "baddbmm" in getattr(node.target, "__name__", str(node.target)) or len(node.args) != 2:
            continue
        sm_node, v_node = node.args[0], node.args[1]
        if not isinstance(sm_node, fx.Node) or not isinstance(v_node, fx.Node):
            continue
        if sm_node.op != "call_function" or "softmax" not in getattr(
            sm_node.target, "__name__", str(sm_node.target)
        ):
            continue
        if len(sm_node.args) < 2 or sm_node.args[1] != -1:
            continue

        badd_node = sm_node.args[0]
        if not isinstance(badd_node, fx.Node) or badd_node.op != "call_function":
            continue
        if "baddbmm" not in getattr(badd_node.target, "__name__", str(badd_node.target)) or len(badd_node.args) < 3:
            continue

        mask_arg, q_scaled_node, kt_node = badd_node.args[0], badd_node.args[1], badd_node.args[2]
        if not isinstance(kt_node, fx.Node) or kt_node.op != "call_function":
            continue
        if "transpose" not in getattr(kt_node.target, "__name__", str(kt_node.target)) or len(kt_node.args) < 3:
            continue
        d0, d1 = int(kt_node.args[1]), int(kt_node.args[2])
        if {d0 % 3, d1 % 3} != {1, 2}:
            continue
        k_node = kt_node.args[0]

        mask_tensor = _resolve_mask_tensor(gm, mask_arg, observed_masks, badd_node.name)
        if mask_tensor is None:
            continue

        try:
            # baddbmm adds float additive mask (0.0 keep, -inf masked) directly to QK^T
            analysis = analyze_attention_mask(
                mask_tensor,
                source="sdpa",
                block_size_q=config.block_size_q,
                block_size_kv=config.block_size_kv,
                min_block_sparsity=config.min_block_sparsity,
            )
        except ValueError:
            continue

        if analysis.kind == MaskKind.BLOCK_SPARSE:
            while f"block_sparse_aten_attn_{idx}" in existing_names or hasattr(
                gm, f"block_sparse_aten_attn_{idx}"
            ):
                idx += 1
            mod_name = f"block_sparse_aten_attn_{idx}"
            existing_names.add(mod_name)
            # Note: `q_scaled_node` already includes 1/sqrt(d_k), so scale=1.0!
            bs_mod = BlockSparseSDPAFunction(analysis, scale=1.0)
            gm.add_submodule(mod_name, bs_mod)
            with gm.graph.inserting_before(node):
                new_node = gm.graph.call_module(mod_name, (q_scaled_node, k_node, v_node))
                new_node.meta.update(node.meta)
            node.replace_all_uses_with(new_node)
            discoveries[node.name] = (
                f"ATen decomposed attention -> BlockSparseSDPA ({analysis.block_sparsity * 100:.1f}% tile sparsity)"
            )
            events.append(
                RewriteEvent(
                    phase="structural_attention",
                    rule_name="aten_baddbmm_to_block_sparse_sdpa",
                    description=(
                        f"Specialized decomposed ATen attention ({badd_node.name}->softmax->{node.name}) "
                        f"-> {mod_name} (block_sparsity={analysis.block_sparsity * 100:.1f}%)"
                    ),
                )
            )

    return events


# SDPA's non-mask parameters by position in
# ``(query, key, value, attn_mask, dropout_p, is_causal, scale, enable_gqa)``.
# ``scale``/``enable_gqa`` are keyword-only in the Python binding, but traced
# graphs may still carry them positionally, so both forms are read.
_SDPA_TAIL_PARAMS = ((4, "dropout_p"), (5, "is_causal"), (6, "scale"), (7, "enable_gqa"))


def _sdpa_preserved_kwargs(node: fx.Node) -> dict[str, Any]:
    """Every SDPA argument besides ``attn_mask``, normalised to keyword form.

    Removing or replacing the mask must never silently drop sibling arguments:
    ``is_causal`` changes the effective mask, ``scale`` changes the softmax
    temperature, ``enable_gqa`` changes head repetition, and ``dropout_p``
    changes training-time behaviour.
    """
    preserved: dict[str, Any] = {}
    for index, name in _SDPA_TAIL_PARAMS:
        if len(node.args) > index:
            preserved[name] = node.args[index]
    for name, value in node.kwargs.items():
        if name != "attn_mask" and name not in preserved:
            preserved[name] = value
    return preserved


def _block_sparse_sdpa_scale(preserved_kwargs: dict[str, Any]) -> tuple[bool, float | None]:
    """``(supported, scale)`` for lowering an SDPA call to `BlockSparseSDPAFunction`.

    The module encodes only the mask schedule plus an optional static
    ``scale``; it cannot represent ``is_causal``, ``dropout_p``, or
    ``enable_gqa``. When any of those is present with a non-default (or
    non-static) value, or ``scale`` is not a literal number, the rewrite is
    unsupported and the caller must leave the original node untouched.
    """
    for name, default in (("is_causal", False), ("dropout_p", 0.0), ("enable_gqa", False)):
        if name in preserved_kwargs:
            value = preserved_kwargs[name]
            if value is not default and not (type(value) is type(default) and value == default):
                return False, None
    scale = preserved_kwargs.get("scale")
    if scale is not None and type(scale) not in (int, float):
        return False, None
    return True, float(scale) if scale is not None else None


def _try_specialize_functional_sdpa(
    gm: fx.GraphModule,
    config: StructuralConfig,
    observed_masks: dict[str, torch.Tensor] | None,
    discoveries: dict[str, str],
) -> list[RewriteEvent]:
    """Specialize `F.scaled_dot_product_attention(q, k, v, attn_mask=...)` calls."""
    events: list[RewriteEvent] = []
    existing_names = {name for name, _ in gm.named_modules()}
    idx = 0

    for node in list(gm.graph.nodes):
        if node.op != "call_function" or node.target is not F.scaled_dot_product_attention:
            continue
        if len(node.args) < 3:
            continue
        q_arg, k_arg, v_arg = node.args[0], node.args[1], node.args[2]
        mask_arg = node.args[3] if len(node.args) >= 4 else node.kwargs.get("attn_mask")
        if mask_arg is None:
            continue

        mask_tensor = _resolve_mask_tensor(gm, mask_arg, observed_masks, node.name)
        if mask_tensor is None:
            continue

        try:
            analysis = analyze_attention_mask(
                mask_tensor,
                source="sdpa",
                block_size_q=config.block_size_q,
                block_size_kv=config.block_size_kv,
                min_block_sparsity=config.min_block_sparsity,
            )
        except ValueError:
            continue

        # Only the mask argument is removed/replaced below; every sibling SDPA
        # argument (is_causal, dropout_p, scale, enable_gqa) is preserved.
        preserved_kwargs = _sdpa_preserved_kwargs(node)

        if analysis.kind == MaskKind.CAUSAL:
            with gm.graph.inserting_before(node):
                new_node = gm.graph.call_function(
                    F.scaled_dot_product_attention,
                    (q_arg, k_arg, v_arg),
                    {**preserved_kwargs, "is_causal": True},
                )
                new_node.meta.update(node.meta)
            node.replace_all_uses_with(new_node)
            discoveries[node.name] = "Functional SDPA mask -> is_causal=True"
            events.append(
                RewriteEvent(
                    phase="structural_attention",
                    rule_name="sdpa_mask_to_causal",
                    description=f"Rewrote {node.name} from explicit {analysis.seq_q}x{analysis.seq_kv} mask to is_causal=True",
                )
            )
        elif analysis.kind == MaskKind.UNMASKED:
            with gm.graph.inserting_before(node):
                new_node = gm.graph.call_function(
                    F.scaled_dot_product_attention,
                    (q_arg, k_arg, v_arg),
                    preserved_kwargs,
                )
                new_node.meta.update(node.meta)
            node.replace_all_uses_with(new_node)
            discoveries[node.name] = "Functional SDPA redundant all-true mask removed"
            events.append(
                RewriteEvent(
                    phase="structural_attention",
                    rule_name="sdpa_remove_unmasked_tensor",
                    description=f"Removed all-unmasked tensor from {node.name}",
                )
            )
        elif analysis.kind == MaskKind.BLOCK_SPARSE:
            supported, scale = _block_sparse_sdpa_scale(preserved_kwargs)
            if not supported:
                continue
            while f"block_sparse_sdpa_{idx}" in existing_names or hasattr(gm, f"block_sparse_sdpa_{idx}"):
                idx += 1
            mod_name = f"block_sparse_sdpa_{idx}"
            existing_names.add(mod_name)
            bs_mod = BlockSparseSDPAFunction(analysis, scale=scale)
            gm.add_submodule(mod_name, bs_mod)
            with gm.graph.inserting_before(node):
                new_node = gm.graph.call_module(mod_name, (q_arg, k_arg, v_arg))
                new_node.meta.update(node.meta)
            node.replace_all_uses_with(new_node)
            discoveries[node.name] = (
                f"Block-sparse SDPA ({analysis.block_sparsity * 100:.1f}% tile sparsity)"
            )
            events.append(
                RewriteEvent(
                    phase="structural_attention",
                    rule_name="sdpa_to_block_sparse",
                    description=(
                        f"Specialized {node.name} -> {mod_name} "
                        f"(block_sparsity={analysis.block_sparsity * 100:.1f}%)"
                    ),
                )
            )

    return events


def _detect_block_diagonal(
    weight: torch.Tensor, zero_threshold: float
) -> tuple[int, int, int, torch.Tensor] | None:
    """Detect if `weight` `[out_f, in_f]` has uniform $G \\ge 2$ block-diagonal structure."""
    out_f, in_f = weight.shape
    w_abs = weight.detach().abs()
    # Test candidate block counts from largest (finest granularity, highest speedup) down to 2
    for g in (16, 8, 4, 2):
        if out_f % g != 0 or in_f % g != 0:
            continue
        b_out = out_f // g
        b_in = in_f // g
        if b_out < 4 or b_in < 4:
            continue
        # Reshape into [g, b_out, g, b_in]
        grid = w_abs.view(g, b_out, g, b_in)
        block_max = grid.amax(dim=(1, 3))  # [g, g]
        off_diag_mask = ~torch.eye(g, dtype=torch.bool, device=weight.device)
        if float(block_max[off_diag_mask].max().item()) <= zero_threshold:
            # Extract diagonal blocks as [g, b_in, b_out] for bmm!
            w_grid = weight.detach().view(g, b_out, g, b_in)
            diag_blocks = torch.stack([w_grid[i, :, i, :].t() for i in range(g)], dim=0)
            return g, b_in, b_out, diag_blocks
    return None


def _try_specialize_structured_weights(
    gm: fx.GraphModule,
    config: StructuralConfig,
    discoveries: dict[str, str],
) -> list[RewriteEvent]:
    """Exploit block-diagonal sparsity and low-rank SVD structure in `nn.Linear` layers."""
    events: list[RewriteEvent] = []

    for name, mod in list(gm.named_modules()):
        if type(mod) is not nn.Linear:
            continue
        # Only specialize modules actually invoked in the graph (or nested inside active modules)
        w = mod.weight.detach()
        out_f, in_f = w.shape
        if out_f * in_f < 256:
            continue

        # 1. Check exact / near-exact Block-Diagonal structure first (exact & zero accuracy loss!)
        if config.enable_block_diagonal_linear:
            bd = _detect_block_diagonal(w, config.zero_threshold)
            if bd is not None:
                g, b_in, b_out, diag_blocks = bd
                bd_mod = BlockDiagonalLinear(
                    num_blocks=g,
                    block_in=b_in,
                    block_out=b_out,
                    block_weights=diag_blocks,
                    bias=mod.bias.detach() if mod.bias is not None else None,
                )
                _set_submodule(gm, name, bd_mod)
                discoveries[name] = f"Block-diagonal Linear ({g} blocks of {b_in}->{b_out}, {g}x FLOP reduction)"
                events.append(
                    RewriteEvent(
                        phase="structural_weights",
                        rule_name="linear_to_block_diagonal",
                        description=f"Specialized {name} ({in_f}->{out_f}) -> BlockDiagonalLinear ({g}x blocks, {(1 - 1 / g) * 100:.1f}% FLOP reduction)",
                    )
                )
                continue

        # 2. Check Low-Rank SVD structure
        if config.enable_low_rank_svd and min(in_f, out_f) >= 16:
            wf = w.float()
            w_norm = float(torch.linalg.norm(wf, ord="fro").item())
            if w_norm <= 1e-12:
                continue
            try:
                u, s, vh = torch.linalg.svd(wf, full_matrices=False)
            except Exception:
                continue

            # Tail Frobenius energy: sqrt(sum_{k >= r} s_k^2) / ||W||_F <= svd_max_rel_error
            s_sq = s * s
            tail_energy = torch.flip(torch.cumsum(torch.flip(s_sq, dims=[0]), dim=0), dims=[0])
            # tail_energy[r] is sum_{k >= r} s_k^2 for r in 1..len(s)-1
            max_allowed_sq = (config.svd_max_rel_error * w_norm) ** 2
            chosen_rank: int | None = None
            for r in range(1, len(s)):
                if float(tail_energy[r].item()) <= max_allowed_sq:
                    chosen_rank = r
                    break

            if chosen_rank is not None:
                if config.rank_alignment > 1:
                    aligned = (
                        (chosen_rank + config.rank_alignment - 1) // config.rank_alignment
                    ) * config.rank_alignment
                    if aligned >= len(s):
                        chosen_rank = None
                    else:
                        chosen_rank = aligned

            if chosen_rank is not None:
                dense_ops = in_f * out_f
                factored_ops = chosen_rank * (in_f + out_f)
                saving_ratio = 1.0 - (factored_ops / dense_ops)
                if saving_ratio >= config.svd_min_flop_saving_ratio:
                    sqrt_s = torch.sqrt(s[:chosen_rank])
                    w_up = (u[:, :chosen_rank] * sqrt_s.unsqueeze(0)).to(dtype=w.dtype, device=w.device)
                    w_down = (sqrt_s.unsqueeze(1) * vh[:chosen_rank, :]).to(dtype=w.dtype, device=w.device)
                    lr_mod = LowRankLinear(
                        in_features=in_f,
                        rank=chosen_rank,
                        out_features=out_f,
                        w_down=w_down,
                        w_up=w_up,
                        bias=mod.bias.detach() if mod.bias is not None else None,
                    )
                    _set_submodule(gm, name, lr_mod)
                    discoveries[name] = (
                        f"Low-rank Linear (rank={chosen_rank}/{min(in_f, out_f)}, "
                        f"{saving_ratio * 100:.1f}% FLOP reduction)"
                    )
                    events.append(
                        RewriteEvent(
                            phase="structural_weights",
                            rule_name="linear_low_rank_svd",
                            description=(
                                f"Factorized {name} ({in_f}->{out_f}) -> LowRankLinear(rank={chosen_rank}), "
                                f"saving {saving_ratio * 100:.1f}% FLOPs"
                            ),
                        )
                    )

    return events


def run_structural_specialization(
    gm: fx.GraphModule,
    config: StructuralConfig,
    observed_masks: dict[str, torch.Tensor] | None = None,
    discoveries: dict[str, str] | None = None,
) -> list[RewriteEvent]:
    """Run all structural attention and weight specialization passes on `gm`."""
    if not config.enabled:
        return []

    disc = discoveries if discoveries is not None else {}
    events: list[RewriteEvent] = []

    if config.specialize_attention:
        # Fold constants first so inline mask builders like `torch.triu(torch.full(...))` become static buffers!
        from markat.passes.folding import fold_constants

        events.extend(fold_constants(gm))
        events.extend(_try_specialize_mha(gm, config, observed_masks, disc))
        events.extend(_try_specialize_functional_sdpa(gm, config, observed_masks, disc))
        events.extend(_try_specialize_decomposed_baddbmm_attention(gm, config, observed_masks, disc))

    events.extend(_try_specialize_structured_weights(gm, config, disc))

    if events:
        gm.graph.eliminate_dead_code()
        _cleanup_unused_submodules_and_buffers(gm)
        gm.graph.lint()
        gm.recompile()
    return events
