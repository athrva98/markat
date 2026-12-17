# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Pattern recognizer and graph specializer for MHA/SDPA attention and structured Linear weights."""

from __future__ import annotations

import math
import operator
from typing import TYPE_CHECKING, Any, NamedTuple

if TYPE_CHECKING:
    from markat.ir.op_index import OpTypeIndex

import torch
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F

from markat.config import StructuralConfig
from markat.cost_model import extract_node_shape_dtype
from markat.diagnostics.provenance import next_rewrite_key
from markat.egraph.pass_runner import _cleanup_unused_submodules_and_buffers
from markat.egraph.slots import concrete_shape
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


def _mha_analysis_compatible(a: AttentionMaskAnalysis, b: AttentionMaskAnalysis) -> bool:
    """True when two block-sparse analyses produce the same `BlockSparseAttention` schedule.

    Compatibility is defined on exactly the fields the replacement module
    encodes (sequence/block geometry, pure-block flag, block sparsity, the
    gathered KV-tile indices and the local additive mask); two sites whose
    analyses differ in any of them cannot share one replacement module.
    """
    if (a.seq_q, a.seq_kv, a.block_q, a.block_kv, a.block_sparsity, a.is_pure_full_blocks) != (
        b.seq_q,
        b.seq_kv,
        b.block_q,
        b.block_kv,
        b.block_sparsity,
        b.is_pure_full_blocks,
    ):
        return False
    for ta, tb in (
        (a.kv_block_indices, b.kv_block_indices),
        (a.local_additive_mask, b.local_additive_mask),
    ):
        if (ta is None) != (tb is None):
            return False
        if ta is not None and tb is not None and not torch.equal(ta, tb):
            return False
    return True


def _try_specialize_mha(
    gm: fx.GraphModule,
    config: StructuralConfig,
    observed_masks: dict[str, torch.Tensor] | None,
    discoveries: dict[str, str],
    *,
    candidate_nodes: list[fx.Node] | None = None,
) -> list[RewriteEvent]:
    events: list[RewriteEvent] = []
    # Snapshot of the ORIGINAL modules. This dict is never updated with
    # replacements (MKT-1367): a tied/shared `nn.MultiheadAttention` called
    # from several sites must stay visible as the original module to every
    # site's gate evaluation. The previous code rewrote ``modules[target]``
    # after converting the first site, so every later site of the same
    # module failed the ``isinstance(nn.MultiheadAttention)`` check and was
    # silently skipped -- leaving it calling the first site's replacement
    # (`DecomposedFastAttention(return_tuple=False)`) with its original
    # MHA arguments, kwargs and ``getitem[0]`` consumer intact.
    modules = dict(gm.named_modules())

    # ``candidate_nodes`` (MKT-1346 fused sweep) supplies node identities
    # only: module lookup and every gate below still re-read live state, so
    # applying a shared candidate list is identical to scanning here. The
    # bucket holds every tied-module site (bucketed by node identity), so
    # grouping by target below sees all of them.
    candidates = candidate_nodes if candidate_nodes is not None else list(gm.graph.nodes)

    # Group candidate call sites by module target, in first-appearance
    # order. Every site is planned against the original module BEFORE any
    # graph mutation, so site order and live gates are unaffected by the
    # application of a sibling site.
    targets_order: list[str] = []
    sites_by_target: dict[str, list[fx.Node]] = {}
    for node in candidates:
        if node.op != "call_module":
            continue
        if not isinstance(modules.get(str(node.target)), nn.MultiheadAttention):
            continue
        target = str(node.target)
        if target not in sites_by_target:
            sites_by_target[target] = []
            targets_order.append(target)
        sites_by_target[target].append(node)

    existing_names = set(modules)
    fresh_idx = 0
    # Producer-node substitutions recorded while applying conversions.
    # Plans capture arg nodes before any mutation; when a sibling site is
    # applied first, its `getitem[0]` consumers (or the node itself) are
    # rewired to the new call, so a later site whose input is that getitem
    # must be re-pointed at the new call instead of the dead original
    # producer (which now calls the replacement module and would slice a
    # tensor result). Producer-before-consumer graph order guarantees the
    # substitution exists by the time a consumer site is applied.
    arg_subst: dict[fx.Node, fx.Node] = {}

    def _resolve_arg(arg: Any) -> Any:
        if isinstance(arg, fx.Node):
            return arg_subst.get(arg, arg)
        if isinstance(arg, tuple):
            return tuple(_resolve_arg(a) for a in arg)
        if isinstance(arg, list):
            return [_resolve_arg(a) for a in arg]
        return arg

    for target in targets_order:
        mod = modules[target]
        assert isinstance(mod, nn.MultiheadAttention)
        sites = sites_by_target[target]

        # ---- Plan phase: evaluate every gate per site against the
        # original module and the site's own args/kwargs/users.
        plans: list[dict[str, Any] | None] = []
        reasons: list[str] = []
        for node in sites:
            decline: str | None = None
            plan: dict[str, Any] | None = None
            if mod.add_zero_attn or mod.bias_k is not None or mod.bias_v is not None:
                decline = "nn.MultiheadAttention uses add_zero_attn/bias_k/bias_v"
            else:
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
                    decline = "attention weights are consumed downstream"
                else:
                    # Parse positional/keyword arguments of MultiheadAttention.forward:
                    # (query, key, value, key_padding_mask=None, need_weights=True, attn_mask=None, average_attn_weights=True, is_causal=False)
                    q_arg = node.args[0] if len(node.args) >= 1 else node.kwargs.get("query")
                    k_arg = node.args[1] if len(node.args) >= 2 else node.kwargs.get("key", q_arg)
                    v_arg = node.args[2] if len(node.args) >= 3 else node.kwargs.get("value", k_arg)
                    kp_mask = node.args[3] if len(node.args) >= 4 else node.kwargs.get("key_padding_mask")
                    attn_mask_arg = node.args[5] if len(node.args) >= 6 else node.kwargs.get("attn_mask")
                    is_causal_flag = bool(node.args[7] if len(node.args) >= 8 else node.kwargs.get("is_causal", False))

                    if kp_mask is not None:
                        decline = "key_padding_mask is present"
                    else:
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
                                decline = "attn_mask analysis failed"
                        elif attn_mask_arg is not None:
                            # Dynamic/unresolved mask without invariant calibration observation
                            decline = "attn_mask is dynamic/unresolved"

                        if decline is None and (
                            is_causal_flag
                            and attn_mask_arg is not None
                            and (analysis is None or analysis.kind != MaskKind.CAUSAL)
                        ):
                            # A mask is present (unresolved masks already declined above).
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
                            decline = "is_causal=True with a non-causal attn_mask"

                        if decline is None:
                            if analysis is not None and analysis.kind == MaskKind.BLOCK_SPARSE:
                                kind = "block_sparse"
                                rule_name = "mha_to_block_sparse_attention"
                            elif is_causal_flag or (analysis is not None and analysis.kind == MaskKind.CAUSAL):
                                kind = "causal"
                                rule_name = "mha_to_causal_sdpa"
                            elif attn_mask_arg is None or (analysis is not None and analysis.kind == MaskKind.UNMASKED):
                                kind = "unmasked"
                                rule_name = "mha_to_fast_sdpa"
                            else:
                                kind = ""
                                rule_name = ""
                                decline = (
                                    f"attn_mask kind {analysis.kind.value if analysis is not None else 'unresolved'}"
                                    " is not supported"
                                )
                            if decline is None:
                                plan = {
                                    "kind": kind,
                                    "analysis": analysis,
                                    "only_index0": only_index0_getters,
                                    "tuple_site": not only_index0_getters,
                                    "q": q_arg,
                                    "k": k_arg,
                                    "v": v_arg,
                                    "rule_name": rule_name,
                                }
            plans.append(plan)
            reasons.append(decline or "")

        # Compatibility groups among converting sites: kind encodes the
        # causal flag for decomposed modules; block-sparse sites also need
        # an identical mask schedule. `return_tuple` is unified per group
        # (any tuple-shaped site forces a tuple return; index0-only sites
        # then keep their getitem consumer), so it is not part of the key.
        compat_reps: list[dict[str, Any]] = []
        for plan in plans:
            if plan is None:
                continue
            for ci, rep in enumerate(compat_reps):
                if rep["kind"] != plan["kind"]:
                    continue
                if plan["kind"] == "block_sparse" and not _mha_analysis_compatible(
                    rep["analysis"], plan["analysis"]
                ):
                    continue
                plan["compat"] = ci
                break
            else:
                plan["compat"] = len(compat_reps)
                compat_reps.append(plan)

        any_convert = any(plan is not None for plan in plans)
        has_decline = any(plan is None for plan in plans)
        multi_site = len(sites) > 1

        # ---- Apply phase, in original site order.
        placed: dict[int, tuple[str, str]] = {}  # compat index -> (placement target, desc)
        for node, plan, decline in zip(sites, plans, reasons):
            if plan is None:
                # A declined site of a partially converted tied module is
                # recorded (single-site and all-declined groups keep the
                # legacy silent decline). The site itself is untouched and
                # keeps calling the original module at `target`.
                if multi_site and any_convert:
                    events.append(
                        RewriteEvent(
                            phase="structural_attention",
                            rule_name="mha_specialization_declined",
                            description=(
                                f"Declined nn.MultiheadAttention specialization at {node.name} ({target}): "
                                f"{decline}; shared-module site left unchanged while sibling site(s) specialize"
                            ),
                        )
                    )
                continue

            ci = int(plan["compat"])
            if ci not in placed:
                rep = compat_reps[ci]
                return_tuple = any(
                    p is not None and p["compat"] == ci and p["tuple_site"] for p in plans
                )
                q_proj, k_proj, v_proj, out_proj = _extract_qkv_linears_from_mha(mod)
                rep_analysis = rep["analysis"]
                if rep["kind"] == "block_sparse":
                    new_mod: nn.Module = BlockSparseAttention(
                        embed_dim=mod.embed_dim,
                        num_heads=mod.num_heads,
                        analysis=rep_analysis,
                        q_proj=q_proj,
                        k_proj=k_proj,
                        v_proj=v_proj,
                        out_proj=out_proj,
                        batch_first=mod.batch_first,
                        return_tuple=return_tuple,
                    )
                    desc = (
                        f"Specialized {target} (nn.MultiheadAttention) -> BlockSparseAttention "
                        f"(tile={rep_analysis.block_q}x{rep_analysis.block_kv}, "
                        f"block_sparsity={rep_analysis.block_sparsity * 100:.1f}%, "
                        f"active_kv_blocks<={new_mod.k_max}/{new_mod.nkv})"
                    )
                    discovery = (
                        f"Block-sparse attention ({rep_analysis.block_sparsity * 100:.1f}% tile sparsity, "
                        f"{new_mod.k_max}/{new_mod.nkv} active KV tiles/row)"
                    )
                elif rep["kind"] == "causal":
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
                    desc = f"Specialized {target} (nn.MultiheadAttention) -> DecomposedFastAttention(is_causal=True), eliding O(S^2) mask"
                    discovery = "Causal lower-triangular attention (50% FLOPs & zero mask memory)"
                else:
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
                    desc = f"Specialized {target} (nn.MultiheadAttention) -> DecomposedFastAttention(unmasked SDPA), eliding unused attention weights"
                    discovery = "Unmasked fast-path SDPA (unused weight materialization eliminated)"

                # Placement: the original target slot is reused only when
                # no site of this tied module declines (a declined site
                # must keep calling the original `nn.MultiheadAttention`
                # there) and only for the first compatibility group.
                # Every other group is a fresh clone at a new root name,
                # mirroring the functional-SDPA block-sparse naming.
                if not has_decline and ci == 0:
                    placement = target
                    _set_submodule(gm, target, new_mod)
                else:
                    leaf = target.rsplit(".", 1)[-1]
                    while True:
                        fresh_name = f"{leaf}_fast_{fresh_idx}"
                        fresh_idx += 1
                        if fresh_name not in existing_names and not hasattr(gm, fresh_name):
                            break
                    existing_names.add(fresh_name)
                    gm.add_submodule(fresh_name, new_mod)
                    placement = fresh_name
                discoveries[placement] = discovery
                placed[ci] = (placement, desc)
            else:
                placement, desc = placed[ci]
                return_tuple = any(
                    p is not None and p["compat"] == ci and p["tuple_site"] for p in plans
                )

            q_arg = _resolve_arg(plan["q"])
            k_arg = _resolve_arg(plan["k"])
            v_arg = _resolve_arg(plan["v"])
            call_args = (q_arg,) if (k_arg is q_arg and v_arg is q_arg) else (q_arg, k_arg, v_arg)
            with gm.graph.inserting_before(node):
                new_call = gm.graph.call_module(placement, call_args)
                new_call.meta.update(node.meta)

            arg_subst[node] = new_call
            if not return_tuple:
                # Every site in this compatibility group is index0-only:
                # rewire its getitem[0] consumers to the tensor result.
                for u in list(node.users.keys()):
                    if u.op == "call_function" and u.target is operator.getitem:
                        if u.args[1] == 0:
                            arg_subst[u] = new_call
                            u.replace_all_uses_with(new_call)
            else:
                node.replace_all_uses_with(new_call)

            events.append(
                RewriteEvent(
                    phase="structural_attention",
                    rule_name=str(plan["rule_name"]),
                    description=desc,
                )
            )

    return events


def _try_specialize_decomposed_baddbmm_attention(
    gm: fx.GraphModule,
    config: StructuralConfig,
    observed_masks: dict[str, torch.Tensor] | None,
    discoveries: dict[str, str],
    *,
    candidate_nodes: list[fx.Node] | None = None,
) -> list[RewriteEvent]:
    """Recognize decomposed ATen attention `baddbmm(mask, q_scaled, transpose(k, -2, -1)) -> softmax -> bmm(..., v)`."""
    events: list[RewriteEvent] = []
    existing_names = {name for name, _ in gm.named_modules()}
    idx = 0

    for node in candidate_nodes if candidate_nodes is not None else list(gm.graph.nodes):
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
    *,
    candidate_nodes: list[fx.Node] | None = None,
) -> list[RewriteEvent]:
    """Specialize `F.scaled_dot_product_attention(q, k, v, attn_mask=...)` calls."""
    events: list[RewriteEvent] = []
    existing_names = {name for name, _ in gm.named_modules()}
    idx = 0

    for node in candidate_nodes if candidate_nodes is not None else list(gm.graph.nodes):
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


# ---------------------------------------------------------------------------
# MKT-1320 slice 1: diagnostics for idioms no specializer lowers.
#
# The passes above recognize ``nn.MultiheadAttention`` modules, functional
# SDPA calls, and the decomposed ``baddbmm -> softmax -> bmm`` spelling. Three
# widely used spellings match none of them and used to pass through simplify
# with zero structural events explaining why:
#
# - eager GQA attention: kv ``expand``/``repeat_interleave`` -> fp32-upcast
#   ``matmul`` QK^T -> mask application (``where``/add) -> ``softmax`` ->
#   ``matmul`` AV;
# - decomposed RMSNorm: mean of squares over the last dim -> ``rsqrt`` (or
#   ``sqrt`` + reciprocal/division) -> multiply by the (cast) input;
# - rotate-half RoPE: ``cat((-x_hi, x_lo))`` multiplied by sin and added to
#   ``x * cos``, or the same rotation written as paired half/interleaved
#   slice writes (``copy_`` into a clone), which exports as ScatterND.
#
# ``_diagnose_unlowered_idioms`` counts complete occurrences of each form in
# the graph exactly as the attention specializers left it and emits one
# recorded diagnostic event per idiom present. It never mutates the graph:
# lowering these idioms is a later slice, and the diagnostic events carry no
# target nodes, so lineage recording folds them in as a no-op. Slice 2b
# (MKT-1329) lowers the paired slice-write RoPE form to cat form before
# diagnostics run, so rewritten groups count as neither form (the cat's
# operands are computed rotated halves, not negated slices) while the native
# rotate-half cat form remains diagnosed as unlowered. MKT-1340 extends the
# cat detector/finder to chunk-operand halves (``getitem(chunk(x, 2))``)
# and lowers complete chunk completions to the same computed-halves cat
# form, so rewritten chunk completions are silent and declined ones keep
# their diagnostic; pure repeat_interleave kv chains count through the
# same expand-evidence helper as the expand spelling.
# ---------------------------------------------------------------------------

#: Base op names (``aten.matmul.default`` -> ``matmul``, ``pow.Tensor_Scalar``
#: -> ``pow``) for the matmul spellings that can join an eager attention chain.
_IDIOM_MATMUL_OPS = frozenset({"matmul", "mm", "bmm"})

#: Cast spellings that may wrap a tensor operand inside any idiom chain.
_IDIOM_CAST_OPS = frozenset(
    {"to", "_to_copy", "float", "double", "half", "bfloat16", "int", "long", "bool", "short", "char", "byte"}
)

#: Layout spellings a kv tensor passes through between its ``expand`` and the
#: attention matmuls (traced methods and ATen overloads canonicalize alike).
_IDIOM_LAYOUT_OPS = frozenset(
    {"reshape", "view", "flatten", "unsqueeze", "squeeze", "expand", "transpose", "permute", "contiguous", "clone"}
)


def _idiom_op_name(node: fx.Node) -> str:
    """Base name of a node's call target across traced and ATen spellings."""
    if node.op == "call_method":
        return str(node.target)
    if node.op != "call_function":
        return ""
    return str(getattr(node.target, "__name__", node.target)).split(".", 1)[0]


def _idiom_node_rank(node: fx.Node) -> int | None:
    """Concrete rank from propagated/exact shape metadata, or ``None``."""
    shape = node.meta.get("markat_shape")
    if isinstance(shape, (tuple, list)) and shape:
        return len(shape)
    tensor_shape = getattr(node.meta.get("tensor_meta"), "shape", None)
    if tensor_shape is not None:
        return len(tuple(tensor_shape))
    val = node.meta.get("val")
    if isinstance(val, torch.Tensor):
        return val.dim()
    return None


def _strip_idiom_cast(node: fx.Node) -> fx.Node:
    """Peel ``to``/``float``/``_to_copy``-style casts off a tensor operand."""
    while (
        isinstance(node, fx.Node)
        and _idiom_op_name(node) in _IDIOM_CAST_OPS
        and node.args
        and isinstance(node.args[0], fx.Node)
    ):
        node = node.args[0]
    return node


def _is_idiom_scalar(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_idiom_int(value: Any, target: int) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value == target


def _last_two_transpose_input(node: Any) -> fx.Node | None:
    """Input of a transpose/permute that swaps exactly the last two axes."""
    if not isinstance(node, fx.Node):
        return None
    node = _strip_idiom_cast(node)
    name = _idiom_op_name(node)
    if name == "transpose":
        if len(node.args) >= 3:
            inp, dim0, dim1 = node.args[0], node.args[1], node.args[2]
        elif node.args:
            inp = node.args[0]
            dim0, dim1 = node.kwargs.get("dim0"), node.kwargs.get("dim1")
        else:
            return None
        if not isinstance(inp, fx.Node) or not isinstance(dim0, int) or not isinstance(dim1, int):
            return None
        if isinstance(dim0, bool) or isinstance(dim1, bool):
            return None
        rank = _idiom_node_rank(inp)
        if rank is not None and rank >= 2:
            return inp if {dim0 % rank, dim1 % rank} == {rank - 2, rank - 1} else None
        return inp if {dim0, dim1} in (frozenset({-2, -1}), frozenset({2, 3})) else None
    if name == "permute":
        if not node.args or not isinstance(node.args[0], fx.Node):
            return None
        inp = node.args[0]
        raw_dims = node.args[1] if len(node.args) == 2 and isinstance(node.args[1], (tuple, list)) else node.args[1:]
        dims = tuple(raw_dims)
        if not dims or not all(isinstance(d, int) and not isinstance(d, bool) for d in dims):
            return None
        rank = _idiom_node_rank(inp)
        if rank is not None and len(dims) == rank:
            normalized = [d % rank for d in dims]
            if normalized[:-2] == list(range(rank - 2)) and normalized[-2:] == [rank - 1, rank - 2]:
                return inp
            return None
        if dims == (0, 1, 3, 2) or (len(dims) >= 2 and dims[-2:] == (-1, -2)):
            return inp
    return None


def _expand_in_tensor_chain(node: fx.Node) -> bool:
    """True when a layout/cast chain from ``node`` back to its source has an expand.

    ``repeat_interleave`` counts identically (MKT-1340): it is the other kv
    materialization spelling HF GQA code uses (``k.repeat_interleave(n_rep,
    dim=1)``), and the SDPA rewrite feeds the tensor as-written either way,
    so no repeat count/dim interpretation is needed here or downstream.
    The walk also follows the multistream-fused spelling Phase 0 can leave
    behind (``getitem(split(flatten(cat(expand_k, expand_v))))``): split
    projections and cats are transparent, and any expanded cat operand counts
    as kv materialization.
    """
    seen: set[int] = set()
    stack = [_strip_idiom_cast(node)]
    while stack:
        current = stack.pop()
        if not isinstance(current, fx.Node) or id(current) in seen:
            continue
        seen.add(id(current))
        name = _idiom_op_name(current)
        if name in ("expand", "repeat_interleave"):
            return True
        if name == "cat":
            if current.args and isinstance(current.args[0], (list, tuple)):
                stack.extend(
                    _strip_idiom_cast(item) for item in current.args[0] if isinstance(item, fx.Node)
                )
            continue
        if name in _IDIOM_LAYOUT_OPS or name in ("getitem", "split"):
            if current.args and isinstance(current.args[0], fx.Node):
                stack.append(_strip_idiom_cast(current.args[0]))
    return False


def _find_scores_matmul(node: Any, depth: int = 0) -> tuple[fx.Node | None, bool]:
    """Unwrap scaling/mask layers over a scores tensor to its QK matmul.

    Returns ``(matmul_node, saw_mask_application)`` where a mask application is
    a ``where`` selecting between the scores and a filler, or an ``add`` of an
    additive mask. Casts are transparent at every level.
    """
    if not isinstance(node, fx.Node) or depth > 8:
        return None, False
    node = _strip_idiom_cast(node)
    name = _idiom_op_name(node)
    if name in _IDIOM_MATMUL_OPS:
        return node, False
    if name == "where" and len(node.args) >= 3:
        for candidate in node.args[1:3]:
            found, _inner_mask = _find_scores_matmul(candidate, depth + 1)
            if found is not None:
                return found, True
    elif name == "add" and len(node.args) >= 2:
        for candidate in node.args[:2]:
            found, _inner_mask = _find_scores_matmul(candidate, depth + 1)
            if found is not None:
                return found, True
    elif name in ("mul", "div", "truediv"):
        for candidate in node.args[:2]:
            found, inner_mask = _find_scores_matmul(candidate, depth + 1)
            if found is not None:
                return found, inner_mask
    return None, False


def _softmax_dim_is_last(node: fx.Node) -> bool:
    dim = node.args[1] if len(node.args) > 1 else node.kwargs.get("dim")
    if _is_idiom_int(dim, -1):
        return True
    if isinstance(dim, int) and not isinstance(dim, bool) and node.args and isinstance(node.args[0], fx.Node):
        rank = _idiom_node_rank(node.args[0])
        return rank is not None and dim == rank - 1
    return False


def _matmul_consuming(node: fx.Node) -> fx.Node | None:
    """Matmul whose first operand is ``node``, optionally through casts."""
    frontier = [node]
    for _ in range(4):
        following: list[fx.Node] = []
        for current in frontier:
            for user in current.users:
                if (
                    _idiom_op_name(user) in _IDIOM_MATMUL_OPS
                    and len(user.args) >= 2
                    and isinstance(user.args[0], fx.Node)
                    and _strip_idiom_cast(user.args[0]) is node
                ):
                    return user
                if _idiom_op_name(user) in _IDIOM_CAST_OPS:
                    following.append(user)
        if not following:
            break
        frontier = following
    return None


def _count_eager_attention_idioms(nodes: list[fx.Node]) -> int:
    """Complete eager-GQA chains: expand -> QK^T matmul -> mask -> softmax -> AV matmul.

    Counting delegates to the shared finder ``_find_eager_attention_chains``
    (MKT-1336 slice 2c), so the detector and the SDPA recognizer can never
    disagree on what a complete chain is.
    """
    return len(_find_eager_attention_chains(nodes))


def _mean_dim_is_last(mean_node: fx.Node) -> bool:
    dim: Any = mean_node.kwargs.get("dim")
    if dim is None and len(mean_node.args) > 1:
        dim = mean_node.args[1]
    if isinstance(dim, (list, tuple)):
        if len(dim) != 1:
            return False
        dim = dim[0]
    if _is_idiom_int(dim, -1):
        return True
    if (
        isinstance(dim, int)
        and not isinstance(dim, bool)
        and mean_node.args
        and isinstance(mean_node.args[0], fx.Node)
    ):
        rank = _idiom_node_rank(mean_node.args[0])
        return rank is not None and dim == rank - 1
    return False


def _cast_chain(node: fx.Node) -> tuple[fx.Node, list[fx.Node]]:
    """Strip a cast chain, returning ``(core, casts)`` outermost-cast first."""
    casts: list[fx.Node] = []
    current = node
    while (
        isinstance(current, fx.Node)
        and _idiom_op_name(current) in _IDIOM_CAST_OPS
        and current.args
        and isinstance(current.args[0], fx.Node)
    ):
        casts.append(current)
        current = current.args[0]
    return current, casts


_SIMPLE_CAST_DTYPES = {
    "float": torch.float32,
    "double": torch.float64,
    "half": torch.float16,
    "bfloat16": torch.bfloat16,
    "int": torch.int32,
    "long": torch.int64,
    "short": torch.int16,
    "char": torch.int8,
    "byte": torch.uint8,
    "bool": torch.bool,
}


def _cast_target_dtype(node: fx.Node) -> torch.dtype | None:
    """Static result dtype of a cast node, or ``None`` when not provable."""
    name = _idiom_op_name(node)
    if name in _SIMPLE_CAST_DTYPES:
        return _SIMPLE_CAST_DTYPES[name]
    if name in ("to", "_to_copy"):
        dtype_arg = node.kwargs.get("dtype")
        if isinstance(dtype_arg, torch.dtype):
            return dtype_arg
        for arg in node.args[1:]:
            if isinstance(arg, torch.dtype):
                return arg
        for value in node.kwargs.values():
            if isinstance(value, torch.dtype):
                return value
    return None


def _node_dtype(node: fx.Node) -> torch.dtype | None:
    """Dtype from propagated/exported metadata, or ``None``."""
    tensor_meta = node.meta.get("tensor_meta")
    dtype = getattr(tensor_meta, "dtype", None)
    if isinstance(dtype, torch.dtype):
        return dtype
    val = node.meta.get("val")
    if isinstance(val, torch.Tensor):
        return val.dtype
    return None


def _node_shape(node: fx.Node) -> tuple[Any, ...] | None:
    """Shape from propagated/exported metadata (entries may be symbolic)."""
    shape = node.meta.get("markat_shape")
    if isinstance(shape, (tuple, list)) and shape:
        return tuple(shape)
    tensor_meta = node.meta.get("tensor_meta")
    meta_shape = getattr(tensor_meta, "shape", None)
    if meta_shape is not None:
        return tuple(meta_shape)
    val = node.meta.get("val")
    if isinstance(val, torch.Tensor):
        return tuple(val.shape)
    return None


def _concrete_last_dim(node: fx.Node) -> int | None:
    shape = _node_shape(node)
    if not shape:
        return None
    last = shape[-1]
    return last if type(last) is int and last > 0 else None


def _is_assert_node(node: fx.Node) -> bool:
    return _idiom_op_name(node).startswith("_assert")


def _node_erased(node: fx.Node) -> bool:
    """True when fx has erased ``node`` (``erase_node``/dead-code elimination).

    The fused recognition sweep (MKT-1346) computes finder results once and
    then applies recognizers in sequence; a chain whose pivotal node an
    earlier recognizer erased is gone exactly as a fresh finder run on the
    mutated graph would (not) find it, so recognizers skip it silently
    instead of evaluating gates against an erased node (whose args fx has
    nulled). ``getattr`` keeps this a no-op filter on fx versions without
    the flag, where gates simply see the stale node as before fusion.
    """
    return bool(getattr(node, "_erased", False))


def _mean_keepdim_is_true(mean_node: fx.Node) -> bool:
    """True only when the mean node provably keeps the reduced dimension."""
    keepdim = mean_node.kwargs.get("keepdim")
    if keepdim is None and len(mean_node.args) > 2:
        keepdim = mean_node.args[2]
    return keepdim is True


class _DecomposedRMSNormChain(NamedTuple):
    """One matched decomposed RMSNorm chain (shared by detector and recognizer).

    ``internal_nodes`` are the deletable chain ops in data-flow order (square
    through the multiply-back), including junction casts between ops but not
    the base-side input casts. ``successors`` maps ``id(node)`` to the ids of
    its chain-internal consumers, for the recognizer's single-consumer gate.
    """

    mean_node: fx.Node
    square_node: fx.Node
    square_base_operand: fx.Node
    base_core: fx.Node
    eps_add_node: fx.Node | None
    eps_kind: str  # "absent" | "scalar" | "tensor"
    eps_value: float | None
    sqrt_node: fx.Node | None
    inv_node: fx.Node
    effective_inv: fx.Node
    inv_scale: float | None  # None when the scale operand is a tensor node
    mulback_node: fx.Node
    base_operand: fx.Node
    internal_nodes: tuple[fx.Node, ...]
    successors: dict[int, frozenset[int]]


def _find_decomposed_rmsnorm_chains(nodes: list[fx.Node]) -> list[_DecomposedRMSNormChain]:
    """Match complete decomposed RMSNorm chains, once per mean-of-squares.

    A chain is: ``mean`` over the last dim of a square (``pow(x, 2)`` or
    ``mul(x, x)``), an optional ``+ eps``, ``rsqrt`` or ``sqrt`` (+ reciprocal /
    ``1 / sqrt`` spelling), then a ``mul`` of the inverse RMS by the squared
    quantity's own (possibly cast) base. The base must not be a mean-centered
    quantity (``x - mean(x)``), which keeps a hand-decomposed LayerNorm from
    matching. This matcher is the single pattern implementation shared by the
    slice-1 detector (``_count_decomposed_rmsnorm_idioms``) and the slice-2a
    recognizer; the detector counts only scalar/absent-eps chains, exactly as
    the original counter did.
    """
    chains: list[_DecomposedRMSNormChain] = []
    counted_means: set[int] = set()
    for node in nodes:
        name = _idiom_op_name(node)
        inv: fx.Node | None = None
        mean_input: Any = None
        sqrt_node: fx.Node | None = None
        reciprocal_node: fx.Node | None = None
        inv_scale: float | None = 1.0
        if name == "rsqrt" and node.args and isinstance(node.args[0], fx.Node):
            inv, mean_input = node, node.args[0]
        elif (
            name == "reciprocal"
            and node.args
            and isinstance(node.args[0], fx.Node)
            and _idiom_op_name(node.args[0]) == "sqrt"
            and node.args[0].args
            and isinstance(node.args[0].args[0], fx.Node)
        ):
            inv, mean_input = node, node.args[0].args[0]
            sqrt_node, reciprocal_node = node.args[0], node
        elif (
            name in ("div", "truediv")
            and len(node.args) >= 2
            and isinstance(node.args[1], fx.Node)
            and _idiom_op_name(node.args[1]) == "sqrt"
            and node.args[1].args
            and isinstance(node.args[1].args[0], fx.Node)
        ):
            inv, mean_input = node, node.args[1].args[0]
            sqrt_node = node.args[1]
            numerator = node.args[0]
            inv_scale = float(numerator) if _is_idiom_scalar(numerator) else None
        elif name == "mul":
            for operand in node.args:
                if (
                    isinstance(operand, fx.Node)
                    and _idiom_op_name(operand) == "reciprocal"
                    and operand.args
                    and isinstance(operand.args[0], fx.Node)
                    and _idiom_op_name(operand.args[0]) == "sqrt"
                    and operand.args[0].args
                    and isinstance(operand.args[0].args[0], fx.Node)
                ):
                    inv, mean_input = node, operand.args[0].args[0]
                    sqrt_node, reciprocal_node = operand.args[0], operand
                    others = [arg for arg in node.args if arg is not operand]
                    if len(others) == 1 and _is_idiom_scalar(others[0]):
                        inv_scale = float(others[0])
                    elif len(others) == 1 and isinstance(others[0], fx.Node):
                        inv_scale = None
                    break
        if inv is None or not isinstance(mean_input, fx.Node):
            continue

        # Casts between the inverse-RMS op and the (add or mean) input.
        pre_mean_core, pre_mean_casts = _cast_chain(mean_input)
        eps_add: fx.Node | None = None
        eps_kind = "absent"
        eps_value: float | None = None
        mean_node: fx.Node | None = None
        mean_casts: list[fx.Node] = []
        if _idiom_op_name(pre_mean_core) == "add":
            node_operands = [arg for arg in pre_mean_core.args if isinstance(arg, fx.Node)]
            scalar_operands = [arg for arg in pre_mean_core.args if _is_idiom_scalar(arg)]
            if len(node_operands) == 1 and len(scalar_operands) == 1:
                eps_add = pre_mean_core
                eps_kind = "scalar"
                eps_value = float(scalar_operands[0])
                mean_node, mean_casts = _cast_chain(node_operands[0])
            elif len(node_operands) == 2 and not scalar_operands:
                # Tensor-eps spelling: one operand strips to the mean, the
                # other is the eps tensor. The detector never counted this
                # form; the recognizer records it as a decline candidate.
                for cand in node_operands:
                    cand_core, cand_casts = _cast_chain(cand)
                    if _idiom_op_name(cand_core) == "mean":
                        eps_add = pre_mean_core
                        eps_kind = "tensor"
                        mean_node, mean_casts = cand_core, cand_casts
                        break
                if mean_node is None:
                    continue
            else:
                continue
        else:
            mean_node = pre_mean_core
        if _idiom_op_name(mean_node) != "mean" or id(mean_node) in counted_means:
            continue
        if not _mean_dim_is_last(mean_node):
            continue
        if not mean_node.args or not isinstance(mean_node.args[0], fx.Node):
            continue

        square, square_casts = _cast_chain(mean_node.args[0])
        base: fx.Node | None = None
        if _idiom_op_name(square) == "pow" and len(square.args) >= 2 and isinstance(square.args[0], fx.Node):
            exponent = square.args[1]
            if _is_idiom_scalar(exponent) and float(exponent) == 2.0:
                base = square.args[0]
        elif (
            _idiom_op_name(square) == "mul"
            and len(square.args) >= 2
            and square.args[0] is square.args[1]
            and isinstance(square.args[0], fx.Node)
        ):
            base = square.args[0]
        if base is None:
            continue
        base_core = _strip_idiom_cast(base)
        # A mean-centered base (``x - mean(x)``) is a hand-decomposed
        # LayerNorm, not RMSNorm: the squaring/multiply operand is built by
        # subtracting a last-dim mean node from the input itself.
        if _idiom_op_name(base_core) in ("sub", "add") and any(
            isinstance(arg, fx.Node) and _idiom_op_name(_strip_idiom_cast(arg)) == "mean"
            for arg in base_core.args
        ):
            continue

        # The exported 1/sqrt spelling wraps the reciprocal in a scalar mul
        # (``mul(reciprocal, 1.0)``) before the multiply by the input.
        candidates: list[fx.Node] = [inv]
        scales: dict[int, float | None] = {id(inv): inv_scale}
        for user in inv.users:
            if _idiom_op_name(user) == "mul" and len(user.args) >= 2:
                others = [arg for arg in user.args if arg is not inv]
                if len(others) == 1 and _is_idiom_scalar(others[0]):
                    candidates.append(user)
                    scales[id(user)] = float(others[0])

        matched: tuple[fx.Node, fx.Node, fx.Node] | None = None
        for effective_inv in candidates:
            for user in effective_inv.users:
                if _idiom_op_name(user) != "mul" or len(user.args) < 2:
                    continue
                operands = [arg for arg in user.args if isinstance(arg, fx.Node)]
                if effective_inv not in operands:
                    continue
                others = [arg for arg in operands if arg is not effective_inv]
                if len(others) == 1 and _strip_idiom_cast(others[0]) is base_core:
                    matched = (effective_inv, user, others[0])
                    break
            if matched is not None:
                break
        if matched is None:
            continue
        counted_means.add(id(mean_node))
        effective_inv, mulback, base_operand = matched

        # Chain-internal successor links (junction casts innermost-first).
        succ: dict[int, set[int]] = {}
        internal: list[fx.Node] = []

        def _note(chain_node: fx.Node) -> None:
            if chain_node not in internal:
                internal.append(chain_node)

        def _link(src: fx.Node, dst: fx.Node) -> None:
            succ.setdefault(id(src), set()).add(id(dst))
            _note(src)
            _note(dst)

        def _link_casts(src: fx.Node, casts: list[fx.Node], dst: fx.Node) -> None:
            seq = [src, *reversed(casts), dst]
            for first, second in zip(seq, seq[1:]):
                _link(first, second)

        _link_casts(square, square_casts, mean_node)
        inv_side_start = sqrt_node if sqrt_node is not None else inv
        if eps_add is not None:
            _link_casts(mean_node, mean_casts, eps_add)
            _link_casts(eps_add, pre_mean_casts, inv_side_start)
        else:
            _link_casts(mean_node, pre_mean_casts, inv_side_start)
        if sqrt_node is not None:
            _link(sqrt_node, reciprocal_node if reciprocal_node is not None else inv)
        if reciprocal_node is not None and reciprocal_node is not inv:
            _link(reciprocal_node, inv)
        if effective_inv is not inv:
            _link(inv, effective_inv)
        _link(effective_inv, mulback)

        chains.append(
            _DecomposedRMSNormChain(
                mean_node=mean_node,
                square_node=square,
                square_base_operand=base,
                base_core=base_core,
                eps_add_node=eps_add,
                eps_kind=eps_kind,
                eps_value=eps_value,
                sqrt_node=sqrt_node,
                inv_node=inv,
                effective_inv=effective_inv,
                inv_scale=scales.get(id(effective_inv)),
                mulback_node=mulback,
                base_operand=base_operand,
                internal_nodes=tuple(internal),
                successors={key: frozenset(val) for key, val in succ.items()},
            )
        )
    return chains


def _count_decomposed_rmsnorm_idioms(nodes: list[fx.Node]) -> int:
    """Complete decomposed RMSNorm chains, counted once per mean-of-squares.

    Slice-1 counting semantics over the shared matcher: only chains whose eps
    is absent or a scalar constant count (tensor-eps chains never counted).
    """
    return sum(1 for chain in _find_decomposed_rmsnorm_chains(nodes) if chain.eps_kind in ("absent", "scalar"))


class _SliceInfo(NamedTuple):
    base: fx.Node
    dim: Any
    start: Any
    end: Any
    step: Any


def _normalize_slice_bound(value: Any) -> Any:
    """Map the exported open-end sentinel (``2**63 - 1``) to ``None``."""
    if isinstance(value, int) and not isinstance(value, bool) and value >= 2**62:
        return None
    return value


def _slice_info(node: Any) -> _SliceInfo | None:
    """Slice geometry of an ATen ``slice.Tensor`` node or a traced ``getitem`` slice."""
    if not isinstance(node, fx.Node) or not node.args or not isinstance(node.args[0], fx.Node):
        return None
    name = _idiom_op_name(node)
    if name == "slice":
        dim = node.args[1] if len(node.args) > 1 else node.kwargs.get("dim", 0)
        start = node.args[2] if len(node.args) > 2 else node.kwargs.get("start")
        end = node.args[3] if len(node.args) > 3 else node.kwargs.get("end")
        step = node.args[4] if len(node.args) > 4 else node.kwargs.get("step", 1)
        return _SliceInfo(
            base=node.args[0],
            dim=dim,
            start=_normalize_slice_bound(start),
            end=_normalize_slice_bound(end),
            step=1 if step is None else step,
        )
    if name == "getitem" and len(node.args) >= 2:
        index = node.args[1]
        items = index if isinstance(index, tuple) else (index,)
        slices = [item for item in items if isinstance(item, slice)]
        if len(slices) != 1:
            return None
        if any(not isinstance(item, slice) and item is not Ellipsis for item in items):
            return None
        only = slices[0]
        return _SliceInfo(
            base=node.args[0],
            dim=-1,
            start=only.start,
            end=only.stop,
            step=1 if only.step is None else only.step,
        )
    return None


def _dim_is_last(dim: Any, base: fx.Node) -> bool:
    if _is_idiom_int(dim, -1):
        return True
    if isinstance(dim, int) and not isinstance(dim, bool):
        rank = _idiom_node_rank(base)
        return rank is not None and dim == rank - 1
    return False


def _dims_equal(dim_a: Any, dim_b: Any, base: fx.Node) -> bool:
    both_ints = (
        isinstance(dim_a, int)
        and isinstance(dim_b, int)
        and not isinstance(dim_a, bool)
        and not isinstance(dim_b, bool)
    )
    if both_ints:
        return dim_a == dim_b or (_dim_is_last(dim_a, base) and _dim_is_last(dim_b, base))
    return bool(dim_a == dim_b)


def _idiom_structural_key(value: Any, depth: int = 0) -> tuple:
    """name-blind structural fingerprint used to equate recomputed slice bounds."""
    if isinstance(value, fx.Node):
        if depth > 8:
            return ("node", "depth")
        target_name = _idiom_op_name(value) if value.op in ("call_function", "call_method") else str(value.target)
        return (
            "node",
            value.op,
            target_name,
            tuple(_idiom_structural_key(arg, depth + 1) for arg in value.args),
            tuple(sorted((key, _idiom_structural_key(item, depth + 1)) for key, item in value.kwargs.items())),
        )
    if isinstance(value, (list, tuple)):
        return ("seq", tuple(_idiom_structural_key(item, depth + 1) for item in value))
    return ("const", repr(value))


def _bounds_equal(bound_a: Any, bound_b: Any) -> bool:
    if bound_a is bound_b:
        return True
    if isinstance(bound_a, fx.Node) and isinstance(bound_b, fx.Node):
        return _idiom_structural_key(bound_a) == _idiom_structural_key(bound_b)
    if _is_idiom_scalar(bound_a) and _is_idiom_scalar(bound_b):
        return bound_a == bound_b
    return False


def _is_open_slice_start(value: Any) -> bool:
    return value is None or _bounds_equal(value, 0)


#: Computed value ops a slice-write must carry to be a RoPE candidate (slice-1
#: detector semantics, kept identical for the slice-2b recognizer's matcher).
_ROPE_VALUE_OPS = frozenset({"mul", "add", "sub", "div", "truediv"})


class _RopeSliceWrite(NamedTuple):
    """One computed ``copy_`` slice-write (shared matcher output)."""

    copy_node: fx.Node
    dest_slice: fx.Node
    info: _SliceInfo
    value: fx.Node


class _RopeSliceWriteGroup(NamedTuple):
    """All computed slice-writes into one destination base on one dim spelling."""

    base: fx.Node
    dim: Any
    writes: tuple[_RopeSliceWrite, ...]


def _find_rope_slice_write_groups(nodes: list[fx.Node]) -> list[_RopeSliceWriteGroup]:
    """Group computed ``copy_`` slice-writes by ``(destination base, dim)``.

    This is the single pattern implementation shared by the slice-1 detector
    (``_count_rope_idioms``) and the slice-2b recognizer: at least one computed
    write (``mul``/``add``/``sub``/``div`` value) into a last-dim slice of a
    base. Plain slice values and whole-tensor copies never form a group.
    """
    grouped: dict[tuple[int, Any], list[_RopeSliceWrite]] = {}
    for node in nodes:
        if _idiom_op_name(node) != "copy_" or len(node.args) < 2:
            continue
        dest, value = node.args[0], node.args[1]
        if not isinstance(value, fx.Node) or _idiom_op_name(value) not in _ROPE_VALUE_OPS:
            continue
        info = _slice_info(dest)
        if info is None or not _dim_is_last(info.dim, info.base):
            continue
        dim_key = info.dim if isinstance(info.dim, int) and not isinstance(info.dim, bool) else -1
        grouped.setdefault((id(info.base), dim_key), []).append(
            _RopeSliceWrite(copy_node=node, dest_slice=dest, info=info, value=value)
        )
    groups: list[_RopeSliceWriteGroup] = []
    for (_base_id, dim_key), writes in grouped.items():
        groups.append(
            _RopeSliceWriteGroup(base=writes[0].info.base, dim=dim_key, writes=tuple(writes))
        )
    return groups


def _rope_group_detector_complete(group: _RopeSliceWriteGroup) -> bool:
    """Slice-1 detector predicate: a complementary or interleaved pair exists."""
    infos = [write.info for write in group.writes]
    if len(infos) < 2:
        return False
    for first in infos:
        for second in infos:
            if first is second:
                continue
            # Complementary halves: [0, h) and [h, end) at step 1.
            if (
                _is_idiom_int(first.step, 1)
                and _is_idiom_int(second.step, 1)
                and _is_open_slice_start(first.start)
                and _bounds_equal(first.end, second.start)
                and isinstance(first.end, int)
                and not isinstance(first.end, bool)
                and first.end > 0
                and second.end is None
            ):
                return True
            # Interleaved strides: 0::2 and 1::2.
            if (
                _is_idiom_int(first.step, 2)
                and _is_idiom_int(second.step, 2)
                and _bounds_equal(first.start, 0)
                and _bounds_equal(second.start, 1)
            ):
                return True
    return False


class _ChunkPartInfo(NamedTuple):
    """One ``getitem(chunk, i)`` part: chunk node, base, index, chunks, dim."""

    base: fx.Node
    chunk_node: fx.Node
    index: int
    chunks: Any
    dim: Any


def _rope_chunk_part_info(node: Any) -> _ChunkPartInfo | None:
    """``getitem(producer, 0|1)`` geometry, or ``None`` for any other node.

    Recognizes the traced ``chunk`` method and the ATen ``chunk.default``
    spellings alike (``_idiom_op_name`` canonicalizes both to ``chunk``),
    plus the ``split`` twin: simplify's canonicalizer rewrites
    ``chunk(2)`` to ``split`` with concrete section sizes
    (``chunk_to_split``/``aten_chunk_to_split``) *before* the structural
    phase, so the split spelling is what the recognizer actually ingests
    from ``simplify`` while raw ingests still carry ``chunk``. The
    chunk count/sections and dim ride along for the caller's gates.
    """
    if not isinstance(node, fx.Node) or _idiom_op_name(node) != "getitem" or len(node.args) < 2:
        return None
    src, index = node.args[0], node.args[1]
    if not isinstance(src, fx.Node) or _idiom_op_name(src) not in ("chunk", "split", "split_with_sizes"):
        return None
    if not (_is_idiom_int(index, 0) or _is_idiom_int(index, 1)):
        return None
    if len(src.args) < 2 or not isinstance(src.args[0], fx.Node):
        return None
    dim = src.args[2] if len(src.args) > 2 else src.kwargs.get("dim", 0)
    return _ChunkPartInfo(base=src.args[0], chunk_node=src, index=int(index), chunks=src.args[1], dim=dim)


class _RopeCatCompletion(NamedTuple):
    """One complete rotate-half cat completion (shared finder output).

    ``form`` is ``"slice"`` (complementary slice operands, the slice-1
    native form) or ``"chunk"`` (``getitem(chunk)`` operands, MKT-1340).
    ``neg_first`` records whether the negated hi part leads the cat; the
    chunk recognizer only rewrites the rotate-half order ``(-hi, lo)``.
    """

    cat_node: fx.Node
    base: fx.Node
    lo_part: fx.Node
    hi_part: fx.Node
    neg_node: fx.Node
    form: str
    chunk_node: fx.Node | None
    neg_first: bool
    mul_sin_node: fx.Node
    mul_cos_node: fx.Node
    add_node: fx.Node


def _rope_slice_cat_parts(neg_elem: fx.Node, plain_elem: fx.Node) -> tuple[fx.Node, fx.Node, fx.Node] | None:
    """Slice-1 cat operands: ``(base, lo_slice, hi_slice)`` or ``None``."""
    if _idiom_op_name(neg_elem) != "neg" or not neg_elem.args:
        return None
    hi = _slice_info(neg_elem.args[0])
    lo = _slice_info(plain_elem)
    if hi is None or lo is None or hi.base is not lo.base:
        return None
    if not _dim_is_last(lo.dim, lo.base) or not _dims_equal(lo.dim, hi.dim, lo.base):
        return None
    if not (_is_idiom_int(lo.step, 1) and _is_idiom_int(hi.step, 1)):
        return None
    if not _is_open_slice_start(lo.start) or hi.end is not None:
        return None
    if lo.end is None or not _bounds_equal(lo.end, hi.start):
        return None
    return lo.base, plain_elem, neg_elem.args[0]


def _rope_chunk_cat_parts(
    neg_elem: fx.Node, plain_elem: fx.Node
) -> tuple[fx.Node, fx.Node, fx.Node, fx.Node] | None:
    """MKT-1340 chunk cat operands: ``(base, lo_part, hi_part, chunk)`` or ``None``.

    Both parts must be ``getitem``\\ s of the *same* producer on the last
    dim (index 1 under the neg, index 0 plain) -- the chunk analogue of
    the slice classifier's complementary-halves gate. The producer is a
    literal ``chunk(2)`` or a ``split`` with exactly two sections (the
    canonicalized chunk spelling); a bare integer split size does not
    prove two parts and never counts.
    """
    if _idiom_op_name(neg_elem) != "neg" or not neg_elem.args:
        return None
    hi_info = _rope_chunk_part_info(neg_elem.args[0])
    lo_info = _rope_chunk_part_info(plain_elem)
    if hi_info is None or lo_info is None:
        return None
    if hi_info.index != 1 or lo_info.index != 0 or hi_info.chunk_node is not lo_info.chunk_node:
        return None
    if _idiom_op_name(lo_info.chunk_node) == "chunk":
        if not _is_idiom_int(lo_info.chunks, 2):
            return None
    elif not (isinstance(lo_info.chunks, (list, tuple)) and len(lo_info.chunks) == 2):
        return None
    if not _dim_is_last(lo_info.dim, lo_info.base):
        return None
    return lo_info.base, plain_elem, neg_elem.args[0], lo_info.chunk_node


def _rope_cat_completion(cat_node: fx.Node, base: fx.Node) -> tuple[fx.Node, fx.Node, fx.Node] | None:
    """``(mul(cat, sin), mul(base, cos), add)`` completing a cat, or ``None``.

    Slice-1 completion semantics, verbatim: a ``mul`` consuming the cat,
    then an ``add`` of exactly two tensor operands whose other side is a
    ``mul`` containing ``base`` itself.
    """
    for user in cat_node.users:
        if _idiom_op_name(user) != "mul":
            continue
        mul_operands = [arg for arg in user.args if isinstance(arg, fx.Node)]
        if cat_node not in mul_operands:
            continue
        for add_user in user.users:
            if _idiom_op_name(add_user) != "add":
                continue
            add_operands = [arg for arg in add_user.args if isinstance(arg, fx.Node)]
            if user not in add_operands or len(add_operands) != 2:
                continue
            other = add_operands[0] if add_operands[1] is user else add_operands[1]
            if _idiom_op_name(other) == "mul" and any(
                isinstance(arg, fx.Node) and arg is base for arg in other.args
            ):
                return user, other, add_user
    return None


def _find_rope_cat_completions(nodes: list[fx.Node]) -> list[_RopeCatCompletion]:
    """Match complete rotate-half cat completions, once per cat.

    The single matcher shared by the slice-1 detector (``_count_rope_idioms``,
    which counts slice and chunk forms together in its cat bucket) and the
    MKT-1340 chunk recognizer (which only acts on ``form == "chunk"``), so
    counter and recognizer can never disagree on completeness. Orientation
    order is slice-1's: either cat order counts for *detection*; the
    recognizer declines the reversed order (see its evaluator).
    """
    completions: list[_RopeCatCompletion] = []
    for node in nodes:
        if _idiom_op_name(node) != "cat":
            continue
        if not node.args or not isinstance(node.args[0], (list, tuple)):
            continue
        tensors = list(node.args[0])
        dim = node.args[1] if len(node.args) > 1 else node.kwargs.get("dim", 0)
        if len(tensors) != 2 or not all(isinstance(item, fx.Node) for item in tensors):
            continue
        for neg_first, neg_elem, plain_elem in (
            (True, tensors[0], tensors[1]),
            (False, tensors[1], tensors[0]),
        ):
            slice_parts = _rope_slice_cat_parts(neg_elem, plain_elem)
            if slice_parts is not None:
                base, lo_part, hi_part = slice_parts
                form, chunk_node = "slice", None
            else:
                chunk_parts = _rope_chunk_cat_parts(neg_elem, plain_elem)
                if chunk_parts is None:
                    continue
                base, lo_part, hi_part, chunk_node = chunk_parts
                form = "chunk"
            if not _dim_is_last(dim, base):
                continue
            completion = _rope_cat_completion(node, base)
            if completion is None:
                continue
            mul_sin, mul_cos, add_node = completion
            completions.append(
                _RopeCatCompletion(
                    cat_node=node,
                    base=base,
                    lo_part=lo_part,
                    hi_part=hi_part,
                    neg_node=neg_elem,
                    form=form,
                    chunk_node=chunk_node,
                    neg_first=neg_first,
                    mul_sin_node=mul_sin,
                    mul_cos_node=mul_cos,
                    add_node=add_node,
                )
            )
            break
    return completions


def _count_rope_idioms(nodes: list[fx.Node]) -> tuple[int, int]:
    """(rotate-half cat count, paired slice-write base count) for RoPE forms.

    Cat form: ``cat((-x_hi, x_lo), -1)`` over complementary halves of one
    base, consumed by ``mul(cat, sin)`` and added to ``mul(base, cos)``.
    The halves may be slices of the base (slice-1 form) or the two parts of
    a literal ``chunk(2)`` of the base on the last dim (MKT-1340 form);
    both delegate to the shared finder ``_find_rope_cat_completions``.
    Slice-write form: at least two computed ``copy_`` writes into slices of
    one base on the last dim whose ranges are complementary halves
    (``[0, h)``/``[h, end)``) or interleaved strides (``0::2``/``1::2``).
    """
    cat_count = len(_find_rope_cat_completions(nodes))
    write_count = sum(
        1 for group in _find_rope_slice_write_groups(nodes) if _rope_group_detector_complete(group)
    )
    return cat_count, write_count


class _SharedIdiomResults(NamedTuple):
    """Finder results computed once by the fused sweep (MKT-1346), shared by
    the recognizers that consume them and by diagnostics afterwards.

    ``rewrote_*`` hold ``id()`` of each rewritten chain's stable pivotal
    node (eager AV matmul, RMSNorm multiply-back, RoPE slice-write
    destination base, chunk completion add): diagnostics counts a shared
    chain exactly when its own recognizer did not rewrite it and the chain
    is still present in the graph (see the ``_still_present`` validators),
    which is the same set a fresh diagnostic finder run would count on the
    post-recognizer graph for disjoint idiom families.
    """

    eager_chains: list[_EagerAttentionChain]
    rms_chains: list[_DecomposedRMSNormChain]
    rope_groups: list[_RopeSliceWriteGroup]
    rope_completions: list[_RopeCatCompletion]
    rewrote_eager_av_ids: frozenset[int]
    rewrote_rms_mulback_ids: frozenset[int]
    rewrote_rope_base_ids: frozenset[int]
    rewrote_chunk_add_ids: frozenset[int]


def _arg_is(node: fx.Node, target: fx.Node) -> bool:
    return any(arg is target for arg in node.args)


def _eager_chain_still_present(chain: _EagerAttentionChain) -> bool:
    """Live-link revalidation of a shared eager chain (diagnostics only)."""
    pivotal = [
        chain.softmax_node,
        chain.qk_matmul,
        chain.av_matmul,
        *chain.walk_nodes,
        *chain.attn_cast_nodes,
    ]
    if chain.k_transpose_node is not None:
        pivotal.append(chain.k_transpose_node)
    if any(_node_erased(node) for node in pivotal):
        return False
    if not chain.softmax_node.args or not isinstance(chain.softmax_node.args[0], fx.Node):
        return False
    qk_matmul, saw_mask = _find_scores_matmul(chain.softmax_node.args[0])
    if qk_matmul is not chain.qk_matmul or not saw_mask:
        return False
    av_matmul, _casts, _via_dropout = _av_matmul_through_passthrough(chain.softmax_node)
    return av_matmul is chain.av_matmul


def _rms_chain_still_present(chain: _DecomposedRMSNormChain) -> bool:
    """Live-link revalidation of a shared RMSNorm chain (diagnostics only)."""
    if any(_node_erased(node) for node in chain.internal_nodes):
        return False
    if not chain.mean_node.args or not isinstance(chain.mean_node.args[0], fx.Node):
        return False
    square_core, _casts = _cast_chain(chain.mean_node.args[0])
    if square_core is not chain.square_node:
        return False
    if not chain.square_node.args or not isinstance(chain.square_node.args[0], fx.Node):
        return False
    live_base_core = _strip_idiom_cast(chain.square_node.args[0])
    operands = [arg for arg in chain.mulback_node.args if isinstance(arg, fx.Node)]
    if not any(operand is chain.effective_inv for operand in operands):
        return False
    return any(
        _strip_idiom_cast(operand) is live_base_core
        for operand in operands
        if operand is not chain.effective_inv
    )


def _rope_completion_live_base(completion: _RopeCatCompletion) -> fx.Node | None:
    """Base tensor a shared completion's lo part slices/chunks, re-read live.

    An earlier recognizer may have rewired the lo part's source to its
    replacement node; the stored base is stale then, the live source is not.
    """
    part_info = _rope_chunk_part_info(completion.lo_part)
    if part_info is not None:
        return part_info.base
    info = _slice_info(completion.lo_part)
    if info is not None:
        return info.base
    return None if _node_erased(completion.base) else completion.base


def _rope_completion_still_present(completion: _RopeCatCompletion) -> bool:
    """Live-link revalidation of a shared RoPE completion (diagnostics only)."""
    pivotal = [
        completion.cat_node,
        completion.neg_node,
        completion.mul_sin_node,
        completion.mul_cos_node,
        completion.add_node,
        completion.lo_part,
        completion.hi_part,
    ]
    if any(_node_erased(node) for node in pivotal):
        return False
    if not completion.cat_node.args or not isinstance(
        completion.cat_node.args[0], (list, tuple)
    ):
        return False
    if not any(item is completion.neg_node for item in completion.cat_node.args[0]):
        return False
    if not _arg_is(completion.mul_sin_node, completion.cat_node):
        return False
    if not _arg_is(completion.add_node, completion.mul_sin_node):
        return False
    if not _arg_is(completion.add_node, completion.mul_cos_node):
        return False
    live_base = _rope_completion_live_base(completion)
    if live_base is None:
        return False
    return _arg_is(completion.mul_cos_node, live_base)


def _rebuild_rope_groups_from_shared(
    groups: list[_RopeSliceWriteGroup],
) -> list[_RopeSliceWriteGroup]:
    """Re-derive slice-write groups from shared results against live ``copy_`` args.

    Mirrors ``_find_rope_slice_write_groups`` over the surviving writes: an
    earlier recognizer may have erased a write or rewired its value (dropping
    it out of the computed-value ops), and grouping by the live destination
    base/dim preserves the finder's groups and their order (predecessor
    rewrites never insert ``copy_`` nodes or reorder existing ones).
    """
    rebuilt: dict[tuple[int, Any], list[_RopeSliceWrite]] = {}
    for group in groups:
        for write in group.writes:
            copy_node = write.copy_node
            if _node_erased(copy_node) or len(copy_node.args) < 2:
                continue
            dest, value = copy_node.args[0], copy_node.args[1]
            if not isinstance(dest, fx.Node) or not isinstance(value, fx.Node):
                continue
            if _idiom_op_name(value) not in _ROPE_VALUE_OPS:
                continue
            info = _slice_info(dest)
            if info is None or not _dim_is_last(info.dim, info.base):
                continue
            dim_key = info.dim if isinstance(info.dim, int) and not isinstance(info.dim, bool) else -1
            rebuilt.setdefault((id(info.base), dim_key), []).append(
                _RopeSliceWrite(copy_node=copy_node, dest_slice=dest, info=info, value=value)
            )
    return [
        _RopeSliceWriteGroup(base=writes[0].info.base, dim=dim_key, writes=tuple(writes))
        for (_base_id, dim_key), writes in rebuilt.items()
    ]


def _diagnose_unlowered_idioms(
    gm: fx.GraphModule,
    *,
    shared: _SharedIdiomResults | None = None,
) -> list[RewriteEvent]:
    """Emit one diagnostic event per unlowered idiom present in ``gm`` (MKT-1320).

    Pure read-only scan: the graph, its modules, and every node's metadata
    are left untouched, so callers fold the events in exactly like any other
    specializer event. Counts are complete-pattern occurrences per idiom.

    With ``shared`` (MKT-1346 fused sweep) the counts come from the finder
    results the recognizers already consumed, minus the chains they rewrote
    and minus chains no longer present in the graph -- no finder re-runs.
    Without it the original fresh finder counts run unchanged.
    """
    events: list[RewriteEvent] = []

    if shared is None:
        nodes = list(gm.graph.nodes)
        eager_count = _count_eager_attention_idioms(nodes)
        rmsnorm_count = _count_decomposed_rmsnorm_idioms(nodes)
        rope_cat_count, rope_write_count = _count_rope_idioms(nodes)
    else:
        eager_count = sum(
            1
            for chain in shared.eager_chains
            if id(chain.av_matmul) not in shared.rewrote_eager_av_ids
            and _eager_chain_still_present(chain)
        )
        rmsnorm_count = sum(
            1
            for chain in shared.rms_chains
            if chain.eps_kind in ("absent", "scalar")
            and id(chain.mulback_node) not in shared.rewrote_rms_mulback_ids
            and _rms_chain_still_present(chain)
        )
        rope_cat_count = sum(
            1
            for completion in shared.rope_completions
            if id(completion.add_node) not in shared.rewrote_chunk_add_ids
            and _rope_completion_still_present(completion)
        )
        rope_write_count = sum(
            1
            for group in _rebuild_rope_groups_from_shared(shared.rope_groups)
            if id(group.base) not in shared.rewrote_rope_base_ids
            and _rope_group_detector_complete(group)
        )
    if eager_count:
        events.append(
            RewriteEvent(
                phase="structural_diagnostics",
                rule_name="eager_attention_idiom_unlowered",
                description=(
                    f"Diagnostic only, graph unchanged: found {eager_count} eager-attention occurrence(s) "
                    "(kv expand -> matmul QK^T -> mask -> softmax -> matmul AV); "
                    "no attention specializer matched this form and no lowering was applied"
                ),
            )
        )

    if rmsnorm_count:
        events.append(
            RewriteEvent(
                phase="structural_diagnostics",
                rule_name="rmsnorm_decomposed_idiom_unlowered",
                description=(
                    f"Diagnostic only, graph unchanged: found {rmsnorm_count} decomposed RMSNorm occurrence(s) "
                    "(mean of squares -> rsqrt/reciprocal-sqrt -> multiply by input); "
                    "no specializer lowered the decomposed chain"
                ),
            )
        )

    rope_total = rope_cat_count + rope_write_count
    if rope_total:
        events.append(
            RewriteEvent(
                phase="structural_diagnostics",
                rule_name="rope_rotate_half_idiom_unlowered",
                description=(
                    f"Diagnostic only, graph unchanged: found {rope_total} RoPE occurrence(s) "
                    f"({rope_cat_count} rotate-half cat, {rope_write_count} paired slice-write); "
                    "no specializer lowers this form"
                ),
            )
        )

    return events


#: MKT-1329 slice 2b: paired RoPE slice-writes -> cat / stack+flatten recognizer.
_ROPE_REWRITE_RULE = "rope_slice_writes_to_cat"
_ROPE_INTERLEAVED_RULE = "rope_interleaved_slice_writes_to_stack_flatten"
_ROPE_DECLINE_RULE = "rope_slice_write_recognizer_declined"

#: Destination ops that allocate a fresh tensor the writes fully overwrite.
#: Anything else (placeholder, get_attr, view/reshape/detach results, casts)
#: may alias storage other nodes observe, so the group declines as aliasing.
_ROPE_FRESH_DEST_OPS = frozenset(
    {"clone", "empty_like", "zeros_like", "ones_like", "full_like", "empty", "zeros", "ones", "full"}
)


def _classify_rope_group(
    group: _RopeSliceWriteGroup,
) -> tuple[str | None, tuple[_RopeSliceWrite, _RopeSliceWrite] | None, str | None]:
    """Classify a group as exact half/interleaved partition, or decline reason.

    Returns ``(kind, ordered_writes, reason)`` with exactly one of ``kind`` /
    ``reason`` set. ``ordered_writes`` is ``(lo, hi)`` for complementary halves
    and ``(even, odd)`` for interleaved strides. Interleaved additionally
    requires both ranges open-ended (the detector counts bounded interleaved
    pairs; the rewrite declines them as incomplete coverage).
    """
    if len(group.writes) != 2:
        return (
            None,
            None,
            f"group has {len(group.writes)} computed slice-writes; rewrite requires exactly 2 "
            "writes partitioning the last dim",
        )
    first, second = group.writes
    for lo, hi in ((first, second), (second, first)):
        lo_info, hi_info = lo.info, hi.info
        if (
            _is_idiom_int(lo_info.step, 1)
            and _is_idiom_int(hi_info.step, 1)
            and _is_open_slice_start(lo_info.start)
            and isinstance(lo_info.end, int)
            and not isinstance(lo_info.end, bool)
            and lo_info.end > 0
            and _bounds_equal(lo_info.end, hi_info.start)
            and hi_info.end is None
        ):
            return "halves", (lo, hi), None
    for even, odd in ((first, second), (second, first)):
        even_info, odd_info = even.info, odd.info
        if (
            _is_idiom_int(even_info.step, 2)
            and _is_idiom_int(odd_info.step, 2)
            and _bounds_equal(even_info.start, 0)
            and _bounds_equal(odd_info.start, 1)
            and even_info.end is None
            and odd_info.end is None
        ):
            return "interleaved", (even, odd), None
    return (
        None,
        None,
        "slice ranges do not partition the last dim exactly (gap, overlap, bounded or "
        "mismatched ranges)",
    )


def _rope_blocking_users(node: fx.Node) -> list[fx.Node]:
    """Users that make ``node`` undeletable-by-rewire: non-assert users, plus
    assert users that themselves have users (which cannot be erased away)."""
    return [user for user in node.users if not _is_assert_node(user) or user.users]


def _evaluate_rope_group(
    group: _RopeSliceWriteGroup,
    kind: str,
    ordered: tuple[_RopeSliceWrite, _RopeSliceWrite],
    positions: dict[int, float],
    nodes: list[fx.Node],
) -> str | None:
    """Gate one classified group for the cat rewrite; ``None`` exactly when safe.

    Writes are exact assignments, so the rewrite is sound only when the two
    writes provably tile the whole destination with values of exactly the
    destination's shape and dtype (``copy_`` would silently broadcast or cast
    a mismatched value; ``cat``/``stack`` never do), the destination is a
    fresh allocation nothing else mutates, both computed values feed only
    their write, and every other destination consumer runs after the last
    write (an earlier consumer would observe a partially written tensor the
    cat form cannot reproduce).

    ``nodes``/``positions`` may be the fused sweep's shared snapshot
    (MKT-1363): snapshot nodes an earlier recognizer erased are skipped here
    (their live args are fx-nulled, and the guard makes that explicit), and
    snapshot indices preserve the relative order of every surviving original
    node, so position comparisons against the writes are unchanged. A
    destination consumer inserted by an earlier recognizer is interpolated
    into ``positions`` by the caller before evaluation (see
    ``_interpolate_missing_user_positions``).
    """
    base = group.base
    if _idiom_op_name(base) not in _ROPE_FRESH_DEST_OPS:
        return (
            f"destination {base.name} is not a fresh clone/empty allocation "
            f"({_idiom_op_name(base) or base.op} node {base.name}), so it may alias "
            "storage other nodes observe"
        )
    pair_copies = {id(write.copy_node) for write in ordered}
    for node in nodes:
        if _node_erased(node) or id(node) in pair_copies:
            continue
        name = _idiom_op_name(node)
        if name == "copy_" and node.args and isinstance(node.args[0], fx.Node):
            info = _slice_info(node.args[0])
            mutated = info.base if info is not None else node.args[0]
            if mutated is base:
                return f"destination {base.name} is mutated elsewhere ({node.name})"
        elif (
            name.endswith("_")
            and not name.startswith("_")
            and node.args
            and isinstance(node.args[0], fx.Node)
        ):
            target = node.args[0]
            info = _slice_info(target)
            if target is base or (info is not None and info.base is base):
                return f"destination {base.name} is mutated elsewhere ({node.name})"
    for write in ordered:
        blocking = _rope_blocking_users(write.copy_node)
        if blocking:
            return f"copy_ result {write.copy_node.name} is consumed by {blocking[0].name}"
        slice_blocking = [
            user
            for user in _rope_blocking_users(write.dest_slice)
            if user is not write.copy_node
        ]
        if slice_blocking:
            return f"destination slice {write.dest_slice.name} is also read by {slice_blocking[0].name}"
    for write in ordered:
        value_users = {id(user) for user in write.value.users if not _is_assert_node(user)}
        if value_users != {id(write.copy_node)}:
            return (
                f"computed value {write.value.name} is not single-use into its "
                f"slice-write ({write.copy_node.name})"
            )
    last_write_pos = max(positions[id(write.copy_node)] for write in ordered)
    pair_slices = {id(write.dest_slice) for write in ordered}
    for user in base.users:
        if id(user) in pair_slices or _is_assert_node(user):
            continue
        if positions[id(user)] <= last_write_pos:
            return (
                f"destination {base.name} is consumed by {user.name} before all paired "
                "writes complete (intermediate read)"
            )
    first_value, second_value = ordered[0].value, ordered[1].value
    dtypes = (_node_dtype(first_value), _node_dtype(second_value), _node_dtype(base))
    if None in dtypes or len(set(dtypes)) != 1:
        return (
            f"dtype proof failed for destination {base.name}: value/destination dtypes "
            f"{dtypes} are not provably one dtype (copy_ would cast, cat/stack would not)"
        )
    shapes = (_node_shape(first_value), _node_shape(second_value), _node_shape(base))
    if any(shape is None or any(type(dim) is not int for dim in shape) for shape in shapes):
        return (
            f"shape proof failed for destination {base.name}: value/destination shapes "
            f"{shapes} are not all concrete, so exact tiling cannot be proven"
        )
    first_shape, second_shape, dest_shape = shapes
    assert first_shape is not None and second_shape is not None and dest_shape is not None
    if len(first_shape) != len(second_shape) or len(first_shape) != len(dest_shape):
        return (
            f"shape mismatch for destination {base.name}: value shapes {first_shape}/"
            f"{second_shape} against destination shape {dest_shape}"
        )
    if kind == "halves":
        if (
            first_shape[:-1] != second_shape[:-1]
            or first_shape[:-1] != dest_shape[:-1]
            or first_shape[-1] + second_shape[-1] != dest_shape[-1]
        ):
            return (
                f"shape mismatch: values {first_shape}/{second_shape} do not tile "
                f"destination {dest_shape} exactly"
            )
    elif (
        first_shape != second_shape
        or first_shape[:-1] != dest_shape[:-1]
        or dest_shape[-1] != 2 * first_shape[-1]
    ):
        return (
            f"shape mismatch: values {first_shape}/{second_shape} do not interleave "
            f"destination {dest_shape} exactly"
        )
    return None


def _interpolate_missing_user_positions(
    gm: fx.GraphModule,
    positions: dict[int, float],
    missing_ids: set[int],
) -> None:
    """Assign shared-snapshot positions to consumers inserted after it.

    In the fused sweep ``positions`` indexes the finder snapshot taken before
    the eager/RMSNorm recognizers ran; a consumer they inserted (e.g. a fused
    ``rms_norm`` whose input is the slice-write destination) is a live
    destination user with no snapshot index. Its live position sits between
    the surviving snapshot nodes around its insertion point, so it is
    assigned its successor snapshot index minus a half: against any snapshot
    index (in particular the last paired write) the comparison then matches
    the live-order comparison exactly, because the successor is the first
    surviving snapshot node after it. A missing user encountered after every
    snapshot node gets the snapshot length, past every snapshot index. One
    iterator pass over the live graph, no node list is materialized; users
    never encountered keep no entry, exactly as a fresh positions dict built
    from a graph that lacks them would behave.
    """
    if not missing_ids:
        return
    original_count = sum(1 for value in positions.values() if type(value) is int)
    pending: list[int] = []
    for node in gm.graph.nodes:
        node_id = id(node)
        live = positions.get(node_id)
        if type(live) is int:
            successor = float(live) - 0.5
            for pending_id in pending:
                positions[pending_id] = successor
            pending.clear()
        elif node_id in missing_ids:
            pending.append(node_id)
    for pending_id in pending:
        positions[pending_id] = float(original_count)


def _try_rewrite_rope_slice_writes_impl(
    gm: fx.GraphModule,
    discoveries: dict[str, str] | None = None,
    *,
    groups: list[_RopeSliceWriteGroup] | None = None,
    nodes: list[fx.Node] | None = None,
    positions: dict[int, float] | None = None,
) -> tuple[list[RewriteEvent], list[RewriteEvent], set[int]]:
    """Rewrite paired slice-write RoPE groups to cat / stack+flatten form.

    Returns ``(rewrite_events, decline_events)``. Rewritten groups emit one
    event and their ``copy_`` writes are erased (``copy_`` is impure, so dead
    code elimination alone would keep them); the destination is rewired to
    the new node and removed when dead. Declined groups stay untouched and
    are recorded with the reason, so detector-complete declines keep their
    slice-1 diagnostic. New nodes always use the aten spellings: ingested
    slice-write graphs are aten graphs (symbolic tracing cannot item-assign),
    and aten ops execute unchanged in traced-style graphs too. Callers that
    already hold an ordered node snapshot (the fused sweep) pass ``nodes``
    and its ``positions`` index; standalone callers omit both and get a fresh
    snapshot built here.
    """
    disc = discoveries if discoveries is not None else {}
    events: list[RewriteEvent] = []
    declines: list[RewriteEvent] = []
    rewrote_base_ids: set[int] = set()
    # One ordered snapshot per invocation (MKT-1363): the fused sweep passes
    # the finder snapshot and its position index it already built, so this
    # recognizer no longer materializes the node list a second time; the
    # standalone default builds a fresh list + index here, unchanged.
    if nodes is None:
        nodes = list(gm.graph.nodes)
    if positions is None:
        positions = {id(node): index for index, node in enumerate(nodes)}
    plans: list[tuple[_RopeSliceWriteGroup, str, tuple[_RopeSliceWrite, _RopeSliceWrite]]] = []
    # Shared groups (MKT-1346) are rebuilt from live ``copy_`` args at this
    # recognizer's turn; a fresh finder run is the standalone default. Gate
    # evaluation and application below are identical either way.
    source_groups = (
        _rebuild_rope_groups_from_shared(groups)
        if groups is not None
        else _find_rope_slice_write_groups(nodes)
    )
    # Destination consumers inserted by an earlier recognizer have no
    # snapshot index; interpolate them before any gate reads ``positions``.
    # The planning loop below mutates no graph, so the set is stable here.
    _interpolate_missing_user_positions(
        gm,
        positions,
        {
            id(user)
            for group in source_groups
            for user in group.base.users
            if id(user) not in positions
        },
    )
    for group in source_groups:
        if len(group.writes) < 2:
            continue
        kind, ordered, reason = _classify_rope_group(group)
        if reason is None:
            assert kind is not None and ordered is not None
            reason = _evaluate_rope_group(group, kind, ordered, positions, nodes)
        if reason is not None or kind is None or ordered is None:
            declines.append(
                RewriteEvent(
                    phase="structural_rope",
                    rule_name=_ROPE_DECLINE_RULE,
                    description=(
                        f"Declined RoPE slice-write rewrite at {group.base.name}: {reason}; "
                        "graph unchanged"
                    ),
                    target_nodes=(group.base.name,),
                )
            )
            continue
        plans.append((group, kind, ordered))

    rewrote = False
    for group, kind, ordered in plans:
        anchor = ordered[0].copy_node
        if positions[id(ordered[1].copy_node)] > positions[id(anchor)]:
            anchor = ordered[1].copy_node
        first_value, second_value = ordered[0].value, ordered[1].value
        with gm.graph.inserting_before(anchor):
            if kind == "halves":
                final = gm.graph.call_function(
                    torch.ops.aten.cat.default, ([first_value, second_value], -1)
                )
                form = "cat([lo, hi], dim=-1) (complementary halves)"
                rule_name = _ROPE_REWRITE_RULE
            else:
                stacked = gm.graph.call_function(
                    torch.ops.aten.stack.default, ([first_value, second_value], -1)
                )
                first_shape = _node_shape(first_value)
                assert first_shape is not None
                stacked.meta["markat_shape"] = tuple(first_shape[:-1]) + (first_shape[-1], 2)
                final = gm.graph.call_function(
                    torch.ops.aten.flatten.using_ints, (stacked, -2)
                )
                form = "stack+flatten (interleaved even/odd)"
                rule_name = _ROPE_INTERLEAVED_RULE
        final.meta.update(group.base.meta)
        carried = tuple(
            lineage
            for src in (
                group.base,
                ordered[0].dest_slice,
                ordered[1].dest_slice,
                ordered[0].copy_node,
                ordered[1].copy_node,
            )
            if (lineage := src.meta.get("markat_lineage")) is not None
        )
        group.base.replace_all_uses_with(final)
        by_position_desc = sorted(ordered, key=lambda w: positions[id(w.copy_node)], reverse=True)
        for write in by_position_desc:
            for user in list(write.copy_node.users):
                gm.graph.erase_node(user)
            gm.graph.erase_node(write.copy_node)
        for write in by_position_desc:
            for user in list(write.dest_slice.users):
                gm.graph.erase_node(user)
            gm.graph.erase_node(write.dest_slice)
        disc[group.base.name] = f"RoPE paired slice-writes -> {form}"
        events.append(
            RewriteEvent(
                phase="structural_rope",
                rule_name=rule_name,
                description=(
                    f"Rewrote paired RoPE slice-writes at {group.base.name} -> {form}; "
                    "exact copy semantics, writes removed"
                ),
                target_nodes=(final.name,),
                carried_lineage=carried,
            )
        )
        rewrote_base_ids.add(id(group.base))
        rewrote = True

    if rewrote:
        gm.graph.eliminate_dead_code()
        gm.recompile()
    return events, declines, rewrote_base_ids


def _try_rewrite_rope_slice_writes(
    gm: fx.GraphModule,
    discoveries: dict[str, str] | None = None,
) -> tuple[list[RewriteEvent], list[RewriteEvent]]:
    events, declines, _rewrote = _try_rewrite_rope_slice_writes_impl(gm, discoveries)
    return events, declines


#: MKT-1340: chunk-spelling rotate-half RoPE -> computed-halves cat recognizer.
_ROPE_CHUNK_REWRITE_RULE = "rope_chunk_cat_to_computed_cat"
_ROPE_CHUNK_DECLINE_RULE = "rope_chunk_recognizer_declined"


def _right_aligned_broadcastable(shape: tuple[Any, ...], ref_shape: tuple[Any, ...]) -> bool:
    """True when ``shape`` right-aligned against ``ref_shape`` broadcasts into it."""
    if len(shape) > len(ref_shape):
        return False
    offset = len(ref_shape) - len(shape)
    return all(dim == 1 or dim == ref_shape[offset + index] for index, dim in enumerate(shape))


def _rope_chunk_cos_sin_operands(
    completion: _RopeCatCompletion,
) -> tuple[fx.Node, fx.Node] | None:
    """``(cos_op, sin_op)`` iff the completion muls are exactly binary tensor muls."""
    mul_sin, mul_cos, add_node = completion.mul_sin_node, completion.mul_cos_node, completion.add_node
    if len(mul_sin.args) != 2 or not all(isinstance(arg, fx.Node) for arg in mul_sin.args):
        return None
    if len(mul_cos.args) != 2 or not all(isinstance(arg, fx.Node) for arg in mul_cos.args):
        return None
    if len(add_node.args) != 2 or {id(arg) for arg in add_node.args} != {id(mul_sin), id(mul_cos)}:
        return None
    sin_op = mul_sin.args[1] if mul_sin.args[0] is completion.cat_node else mul_sin.args[0]
    cos_op = mul_cos.args[1] if mul_cos.args[0] is completion.base else mul_cos.args[0]
    if sin_op is completion.cat_node or cos_op is completion.base:
        return None
    return cos_op, sin_op


def _evaluate_rope_chunk_completion(completion: _RopeCatCompletion) -> str | None:
    """Gate one chunk completion for the computed-halves cat rewrite.

    The rewrite is exact elementwise reassociation -- ``result = [x1*c1 -
    x2*s1, x2*c2 + x1*s2]`` -- so it is sound only for the rotate-half cat
    order, with the completion muls exactly binary, the neg/cat/mul chain
    single-use into the add (the chunk parts and base stay live inputs),
    one provable dtype across the whole completion (the slice-2b gate),
    and concrete shapes proving the parts are equal halves tiling the base
    with cos/sin last dims matching and other dims broadcastable (odd last
    dims and scalar-broadcast cos/sin last dims decline instead).
    """
    if not completion.neg_first:
        return (
            "cat operand order is (lo, -hi), not rotate-half (-hi, lo), so the "
            "computed-halves reassociation does not apply"
        )
    operands = _rope_chunk_cos_sin_operands(completion)
    if operands is None:
        return (
            f"completion mul/add nodes {completion.mul_sin_node.name}/"
            f"{completion.mul_cos_node.name}/{completion.add_node.name} are not exactly "
            "mul(cat, sin) + mul(base, cos) binary tensor operands"
        )
    cos_op, sin_op = operands
    for label, node, allowed in (
        ("negated hi part", completion.neg_node, completion.cat_node),
        ("chunk cat", completion.cat_node, completion.mul_sin_node),
        ("mul(cat, sin)", completion.mul_sin_node, completion.add_node),
        ("mul(base, cos)", completion.mul_cos_node, completion.add_node),
    ):
        extra = [user for user in _rope_blocking_users(node) if user is not allowed]
        if extra:
            return f"{label} {node.name} is consumed by {extra[0].name} outside the RoPE chunk completion"
    dtype_nodes = (
        completion.base,
        completion.lo_part,
        completion.hi_part,
        cos_op,
        sin_op,
        completion.cat_node,
        completion.mul_sin_node,
        completion.mul_cos_node,
        completion.add_node,
    )
    dtypes = tuple(_node_dtype(node) for node in dtype_nodes)
    if None in dtypes or len(set(dtypes)) != 1:
        return (
            f"dtype proof failed for chunk completion at {completion.add_node.name}: "
            f"completion dtypes {dtypes} are not provably one dtype "
            "(elementwise reassociation must not change promotion)"
        )
    shapes = (
        _node_shape(completion.base),
        _node_shape(completion.lo_part),
        _node_shape(completion.hi_part),
        _node_shape(cos_op),
        _node_shape(sin_op),
        _node_shape(completion.add_node),
    )
    if any(shape is None or any(type(dim) is not int for dim in shape) for shape in shapes):
        return (
            f"shape proof failed for chunk completion at {completion.add_node.name}: "
            f"shapes {shapes} are not all concrete, so exact tiling cannot be proven"
        )
    base_shape, lo_shape, hi_shape, cos_shape, sin_shape, add_shape = shapes
    assert None not in shapes
    if not base_shape or not lo_shape or not hi_shape or not cos_shape or not sin_shape:
        return (
            f"shape mismatch: scalar shapes {shapes} cannot be chunk halves of a "
            f"completion at {completion.add_node.name}"
        )
    if (
        lo_shape[-1] != hi_shape[-1]
        or lo_shape[:-1] != base_shape[:-1]
        or hi_shape[:-1] != base_shape[:-1]
        or cos_shape[-1] != base_shape[-1]
        or sin_shape[-1] != base_shape[-1]
        or add_shape != base_shape
        or not _right_aligned_broadcastable(cos_shape, base_shape)
        or not _right_aligned_broadcastable(sin_shape, base_shape)
    ):
        return (
            f"shape mismatch: parts {lo_shape}/{hi_shape} with cos {cos_shape} and "
            f"sin {sin_shape} do not tile base {base_shape} exactly at {completion.add_node.name}"
        )
    return None


def _reresolve_rope_chunk_completion(
    completion: _RopeCatCompletion,
) -> _RopeCatCompletion | None:
    """Re-read a shared chunk completion's base from its live lo part.

    Returns ``None`` when a pivotal node was erased by an earlier recognizer
    (a fresh finder would not report the completion). The base itself is an
    endpoint operand: an earlier rewrite may have rewired the lo part's
    source (and the cos multiply's operand) to a replacement node, so the
    live source -- not the stored base -- is what the gate must see.
    """
    pivotal = [
        completion.cat_node,
        completion.neg_node,
        completion.mul_sin_node,
        completion.mul_cos_node,
        completion.add_node,
        completion.lo_part,
        completion.hi_part,
    ]
    if any(_node_erased(node) for node in pivotal):
        return None
    live_base = _rope_completion_live_base(completion)
    if live_base is None:
        return None
    if live_base is completion.base:
        return completion
    return completion._replace(base=live_base)


def _try_rewrite_rope_chunk_cat_impl(
    gm: fx.GraphModule,
    discoveries: dict[str, str] | None = None,
    *,
    completions: list[_RopeCatCompletion] | None = None,
) -> tuple[list[RewriteEvent], list[RewriteEvent], set[int]]:
    """Rewrite chunk-cat RoPE completions to cat of computed rotated halves.

    Returns ``(rewrite_events, decline_events)``. The chosen path is the
    direct reassociation analogous to the slice-write recognizer's output
    (``cat([lo, hi])`` of computed halves), not a chunk->slice normalization:
    normalizing to slice operands would land on the native rotate-half cat
    form, which stays diagnosed as unlowered, whereas the computed-halves
    cat matches neither detector form and goes silent. cos/sin halves are
    ``narrow``\\ s of the original operands on the last dim; the chunk part
    nodes are reused as-written. Rewritten completions are bitwise equal to
    the original (each output element is the same mul/sub/add in the same
    order; ``a - b`` is ``a + (-b)`` exactly). Declined completions stay
    untouched, are recorded with the reason, and keep their diagnostic.
    Native slice-cat completions are not this recognizer's business.
    """
    disc = discoveries if discoveries is not None else {}
    events: list[RewriteEvent] = []
    declines: list[RewriteEvent] = []
    rewrote_add_ids: set[int] = set()
    plans: list[_RopeCatCompletion] = []
    source_completions = (
        completions
        if completions is not None
        else _find_rope_cat_completions(list(gm.graph.nodes))
    )
    for completion in source_completions:
        if completion.form != "chunk":
            continue
        if completions is not None:
            live_completion = _reresolve_rope_chunk_completion(completion)
            if live_completion is None:
                continue
            completion = live_completion
        reason = _evaluate_rope_chunk_completion(completion)
        if reason is not None:
            declines.append(
                RewriteEvent(
                    phase="structural_rope",
                    rule_name=_ROPE_CHUNK_DECLINE_RULE,
                    description=(
                        f"Declined RoPE chunk-cat rewrite at {completion.add_node.name}: {reason}; "
                        "graph unchanged"
                    ),
                    target_nodes=(completion.add_node.name,),
                )
            )
            continue
        plans.append(completion)

    rewrote = False
    for completion in plans:
        operands = _rope_chunk_cos_sin_operands(completion)
        assert operands is not None
        cos_op, sin_op = operands
        base_shape = _node_shape(completion.base)
        lo_shape = _node_shape(completion.lo_part)
        hi_shape = _node_shape(completion.hi_part)
        cos_shape = _node_shape(cos_op)
        sin_shape = _node_shape(sin_op)
        assert base_shape is not None and lo_shape is not None and hi_shape is not None
        assert cos_shape is not None and sin_shape is not None
        half = lo_shape[-1]
        cos_half_shape = tuple(cos_shape[:-1]) + (half,)
        sin_half_shape = tuple(sin_shape[:-1]) + (half,)

        def _narrow(node: fx.Node, start: int, shape: tuple[Any, ...]) -> fx.Node:
            narrowed = gm.graph.call_function(
                torch.ops.aten.narrow.default, (node, -1, start, half)
            )
            narrowed.meta["markat_shape"] = shape
            return narrowed

        def _mul(left: fx.Node, right: fx.Node, shape: tuple[Any, ...]) -> fx.Node:
            multiplied = gm.graph.call_function(torch.ops.aten.mul.Tensor, (left, right))
            multiplied.meta["markat_shape"] = shape
            return multiplied

        with gm.graph.inserting_before(completion.add_node):
            lo_rotated = gm.graph.call_function(
                torch.ops.aten.sub.Tensor,
                (
                    _mul(completion.lo_part, _narrow(cos_op, 0, cos_half_shape), lo_shape),
                    _mul(completion.hi_part, _narrow(sin_op, 0, sin_half_shape), hi_shape),
                ),
            )
            lo_rotated.meta["markat_shape"] = lo_shape
            hi_rotated = gm.graph.call_function(
                torch.ops.aten.add.Tensor,
                (
                    _mul(completion.hi_part, _narrow(cos_op, half, cos_half_shape), hi_shape),
                    _mul(completion.lo_part, _narrow(sin_op, half, sin_half_shape), lo_shape),
                ),
            )
            hi_rotated.meta["markat_shape"] = hi_shape
            final = gm.graph.call_function(
                torch.ops.aten.cat.default, ([lo_rotated, hi_rotated], -1)
            )
        final.meta.update(completion.add_node.meta)
        final.meta["markat_shape"] = base_shape
        carried = tuple(
            lineage
            for src in (
                completion.add_node,
                completion.cat_node,
                completion.mul_sin_node,
                completion.mul_cos_node,
            )
            if (lineage := src.meta.get("markat_lineage")) is not None
        )
        for src in (
            completion.neg_node,
            completion.cat_node,
            completion.mul_sin_node,
            completion.mul_cos_node,
            completion.add_node,
        ):
            for user in list(src.users):
                if _is_assert_node(user) and not user.users:
                    gm.graph.erase_node(user)
        completion.add_node.replace_all_uses_with(final)
        disc[completion.add_node.name] = (
            "RoPE chunk rotate-half -> cat([x1*c1 - x2*s1, x2*c2 + x1*s2], dim=-1) "
            "(computed halves, chunk parts reused as-written)"
        )
        events.append(
            RewriteEvent(
                phase="structural_rope",
                rule_name=_ROPE_CHUNK_REWRITE_RULE,
                description=(
                    f"Rewrote RoPE chunk-cat completion at {completion.add_node.name} -> "
                    "cat of computed rotated halves (cat([lo, hi], dim=-1)); "
                    "exact reassociation, chunk chain removed"
                ),
                target_nodes=(final.name,),
                carried_lineage=carried,
            )
        )
        rewrote_add_ids.add(id(completion.add_node))
        rewrote = True

    if rewrote:
        gm.graph.eliminate_dead_code()
        gm.recompile()
    return events, declines, rewrote_add_ids


def _try_rewrite_rope_chunk_cat(
    gm: fx.GraphModule,
    discoveries: dict[str, str] | None = None,
) -> tuple[list[RewriteEvent], list[RewriteEvent]]:
    events, declines, _rewrote = _try_rewrite_rope_chunk_cat_impl(gm, discoveries)
    return events, declines


#: MKT-1336 slice 2c: eager GQA attention -> functional SDPA recognizer.
_EAGER_SDPA_REWRITE_RULE = "eager_attention_to_sdpa"
_EAGER_SDPA_DECLINE_RULE = "eager_attention_to_sdpa_declined"

#: Ops that may sit between the softmax and the AV matmul in a detector
#: complete chain. Dropout is recognizer-visible only so it can decline.
_EAGER_AV_PASSTHROUGH_OPS = frozenset({"dropout"})


class _EagerAttentionChain(NamedTuple):
    """One detector-complete eager-attention chain (shared matcher output).

    ``walk_nodes`` are the scores-path nodes between the QK matmul and the
    softmax input in dataflow order (casts, scale layers, the mask layer).
    ``mask_info`` is ``("where", node, condition, filler, keep_when_true)``
    or ``("add", node, additive_operand)``. ``scale_layers`` are
    ``(node, above_mask, scores_side_index)`` in top-down walk order.
    ``unsupported`` records a detailed-extraction failure on a chain the
    detector predicates matched; the evaluator declines with that reason.
    """

    softmax_node: fx.Node
    qk_matmul: fx.Node
    k_transpose_node: fx.Node | None
    k_operand: fx.Node
    q_operand: Any
    v_operand: fx.Node
    av_matmul: fx.Node
    attn_cast_nodes: tuple[fx.Node, ...]
    via_dropout: bool
    walk_nodes: tuple[fx.Node, ...]
    mask_info: tuple | None
    scale_layers: tuple[tuple[fx.Node, bool, int], ...]
    unsupported: str | None


def _av_matmul_through_passthrough(
    softmax_node: fx.Node,
) -> tuple[fx.Node | None, tuple[fx.Node, ...], bool]:
    """AV matmul reachable from ``softmax_node`` through casts/dropout nodes.

    Returns ``(av_matmul, cast_path, via_dropout)`` where ``cast_path`` holds
    the cast nodes between softmax and AV in dataflow order. The plain cast
    walk (``_matmul_consuming``) is tried first so detector semantics for
    cast-only chains are unchanged; the dropout-aware search only runs when
    that fails, letting the recognizer decline dropout chains it can see.
    """
    av = _matmul_consuming(softmax_node)
    if av is not None and av.args and isinstance(av.args[0], fx.Node):
        _core, casts = _cast_chain(av.args[0])
        return av, tuple(reversed(casts)), False
    stack: list[tuple[fx.Node, tuple[fx.Node, ...]]] = [(softmax_node, ())]
    seen: set[int] = {id(softmax_node)}
    while stack:
        current, path = stack.pop()
        for user in current.users:
            if user is current:
                continue
            name = _idiom_op_name(user)
            if (
                name in _IDIOM_MATMUL_OPS
                and user.args
                and user.args[0] is current
            ):
                casts = tuple(node for node in path if _idiom_op_name(node) in _IDIOM_CAST_OPS)
                return user, casts, any(_idiom_op_name(node) == "dropout" for node in path)
            if (name in _IDIOM_CAST_OPS or name in _EAGER_AV_PASSTHROUGH_OPS) and id(user) not in seen:
                seen.add(id(user))
                stack.append((user, (*path, user)))
    return None, (), False


def _find_eager_attention_chains(nodes: list[fx.Node]) -> list[_EagerAttentionChain]:
    """Match complete eager-attention chains, once per softmax.

    Detector predicates are the slice-1 counter's, with one extension: the
    AV-matmul search also sees through dropout nodes (recorded as
    ``via_dropout``) so the recognizer can decline those chains, meaning
    this finder (and therefore the counter) also counts dropout-intervening
    chains. Otherwise the counter is unchanged: softmax over the last dim,
    scores unwrapping through a mask application to a QK matmul whose K
    operand is a last-two transpose of an expanded tensor (or whose AV
    partner V operand is expanded), and an AV matmul consuming the softmax.
    Detailed layer extraction runs only on detector-complete chains and
    records failures as ``unsupported`` for the recognizer.
    """
    chains: list[_EagerAttentionChain] = []
    for node in nodes:
        if _idiom_op_name(node) != "softmax" or not _softmax_dim_is_last(node):
            continue
        if not node.args or not isinstance(node.args[0], fx.Node):
            continue
        qk_matmul, saw_mask = _find_scores_matmul(node.args[0])
        if qk_matmul is None or not saw_mask or len(qk_matmul.args) < 2:
            continue
        k_node = _last_two_transpose_input(qk_matmul.args[1])
        if k_node is None:
            continue
        av_matmul, attn_casts, via_dropout = _av_matmul_through_passthrough(node)
        if av_matmul is None or len(av_matmul.args) < 2 or not isinstance(av_matmul.args[1], fx.Node):
            continue
        v_node = _strip_idiom_cast(av_matmul.args[1])
        if not (_expand_in_tensor_chain(k_node) or _expand_in_tensor_chain(v_node)):
            continue

        # Detailed extraction: walk softmax input -> QK matmul recording
        # casts, the (single) mask layer, and scale layers with their sides.
        layers_top_down: list[fx.Node] = []
        scale_layers: list[tuple[fx.Node, bool, int]] = []
        mask_info: tuple | None = None
        unsupported: str | None = None
        current: Any = node.args[0]
        # Invariant: ``current`` is always a Node here (the softmax-arg check
        # above, plus side selection below only descends into Node operands
        # whose scores-matmul search returned ``qk_matmul``), so a matmul
        # reached by this walk is ``qk_matmul`` by the same search.
        for _depth in range(10):
            core, casts = _cast_chain(current)
            layers_top_down.extend(casts)
            name = _idiom_op_name(core)
            if name in _IDIOM_MATMUL_OPS:
                break
            if name == "where" and len(core.args) >= 3:
                if mask_info is not None:
                    unsupported = "multiple mask applications in the eager-attention chain"
                    break
                sides = [
                    idx
                    for idx in (1, 2)
                    if isinstance(core.args[idx], fx.Node)
                    and _find_scores_matmul(core.args[idx])[0] is qk_matmul
                ]
                if len(sides) != 1:
                    unsupported = "where mask application does not isolate the scores tensor"
                    break
                side = sides[0]
                mask_info = ("where", core, core.args[0], core.args[2 if side == 1 else 1], side == 1)
                layers_top_down.append(core)
                current = core.args[side]
                continue
            if name == "add" and len(core.args) >= 2:
                if mask_info is not None:
                    unsupported = "multiple mask applications in the eager-attention chain"
                    break
                sides = [
                    idx
                    for idx in (0, 1)
                    if isinstance(core.args[idx], fx.Node)
                    and _find_scores_matmul(core.args[idx])[0] is qk_matmul
                ]
                if len(sides) != 1:
                    unsupported = "additive mask application does not isolate the scores tensor"
                    break
                side = sides[0]
                mask_info = ("add", core, core.args[1 - side])
                layers_top_down.append(core)
                current = core.args[side]
                continue
            if name in ("mul", "div", "truediv") and len(core.args) >= 2:
                sides = [
                    idx
                    for idx in (0, 1)
                    if isinstance(core.args[idx], fx.Node)
                    and _find_scores_matmul(core.args[idx])[0] is qk_matmul
                ]
                if len(sides) != 1:
                    unsupported = "scale layer does not isolate the scores tensor"
                    break
                side = sides[0]
                if name in ("div", "truediv") and side == 1:
                    unsupported = "scores tensor is the denominator of a scale division"
                    break
                scale_layers.append((core, mask_info is None, side))
                layers_top_down.append(core)
                current = core.args[side]
                continue
            unsupported = f"unsupported op {name or core.op} in the eager-attention scores chain at {core.name}"
            break
        # No depth-exceeded case: the detector search that gated this chain
        # reaches the matmul within 8 unwrap levels, so this walk (one level
        # per iteration, plus the matmul) breaks within 9 of its 10 steps.

        chains.append(
            _EagerAttentionChain(
                softmax_node=node,
                qk_matmul=qk_matmul,
                k_transpose_node=_strip_idiom_cast(qk_matmul.args[1])
                if isinstance(qk_matmul.args[1], fx.Node)
                else None,
                k_operand=k_node,
                q_operand=qk_matmul.args[0],
                v_operand=av_matmul.args[1],
                av_matmul=av_matmul,
                attn_cast_nodes=tuple(attn_casts),
                via_dropout=via_dropout,
                walk_nodes=tuple(reversed(layers_top_down)),
                mask_info=mask_info,
                scale_layers=tuple(scale_layers),
                unsupported=unsupported,
            )
        )
    return chains


def _peel_attention_operand(
    node: Any, allow_scale: bool
) -> tuple[fx.Node | None, list[torch.dtype | None], float | None, str | None]:
    """Peel casts (and optionally scalar scale layers) off an SDPA operand.

    Returns ``(core, cast_targets_outer_to_inner, scale_factor, reason)``;
    ``scale_factor`` is the combined scalar multiplier the peeled layers
    applied to the core (``None`` when no scalar layer was peeled), and
    ``reason`` is set exactly when the operand cannot be peeled safely.
    """
    targets: list[torch.dtype | None] = []
    scale: float | None = None
    current = node
    for _ in range(8):
        if not isinstance(current, fx.Node):
            return None, targets, scale, "operand is not a tensor node"
        name = _idiom_op_name(current)
        if name in _IDIOM_CAST_OPS:
            if not current.args or not isinstance(current.args[0], fx.Node):
                return None, targets, scale, f"cast node {current.name} has no tensor operand"
            targets.append(_cast_target_dtype(current) or _node_dtype(current))
            current = current.args[0]
            continue
        if allow_scale and name in ("mul", "div", "truediv") and len(current.args) >= 2:
            left, right = current.args[0], current.args[1]
            factor: float | None = None
            peeled: Any = None
            if _is_idiom_scalar(left) and isinstance(right, fx.Node) and name == "mul":
                factor, peeled = float(left), right
            elif _is_idiom_scalar(right) and isinstance(left, fx.Node):
                divisor = float(right)
                if name in ("div", "truediv") and divisor == 0.0:
                    return None, targets, scale, f"scale division by zero at {current.name}"
                factor = divisor if name == "mul" else 1.0 / divisor
                peeled = left
            if factor is not None and peeled is not None:
                if targets:
                    # A scalar layer inside a cast layer: peeling the scalar
                    # into the SDPA scale would drop the cast's rounding of
                    # the scaled operand, so this nesting declines while
                    # scalar-outside-cast (``q.float() * c``) rewrites by
                    # feeding the cast node itself.
                    return (
                        None,
                        targets,
                        scale,
                        f"scalar scale layer at {current.name} sits inside a cast layer",
                    )
                scale = factor if scale is None else scale * factor
                current = peeled
                continue
        break
    # ``current`` is a Node here: the in-loop check returns for non-Node
    # inputs, and every peel assignment above only takes Node operands.
    return current, targets, scale, None


def _leading_scalar_stripped_operand(node: Any) -> Any:
    """Operand as written minus its leading (outermost) scalar scale layers.

    The SDPA feed for Q/K is this node cast to the compute dtype: cast
    layers below the peeled scalars (e.g. ``q.float() * c``) stay in the
    graph exactly as written, preserving any rounding they applied, while
    the peeled scalar folds into the SDPA scale argument.
    """
    current = node
    for _ in range(8):
        if not isinstance(current, fx.Node) or len(current.args) < 2:
            break
        if _idiom_op_name(current) not in ("mul", "div", "truediv"):
            break
        left, right = current.args[0], current.args[1]
        if _is_idiom_scalar(left) and isinstance(right, fx.Node) and _idiom_op_name(current) == "mul":
            current = right
        elif _is_idiom_scalar(right) and isinstance(left, fx.Node):
            current = left
        else:
            break
    return current


def _shape_last_index_node(node: Any, cores: tuple[fx.Node, ...]) -> bool:
    """True for ``src.shape[-1]`` (or rank-1 index) with ``src`` stripping to a core."""
    if not isinstance(node, fx.Node) or _idiom_op_name(node) != "getitem" or len(node.args) < 2:
        return False
    owner = node.args[0]
    if not isinstance(owner, fx.Node) or _idiom_op_name(owner) != "getattr" or len(owner.args) < 2:
        return False
    if owner.args[1] != "shape" or not isinstance(owner.args[0], fx.Node):
        return False
    src = _strip_idiom_cast(owner.args[0])
    if src not in cores:
        return False
    index = node.args[1]
    if _is_idiom_int(index, -1):
        return True
    rank = _idiom_node_rank(src)
    return isinstance(index, int) and not isinstance(index, bool) and rank is not None and index == rank - 1


def _is_sqrt_of_last_dim(node: Any, cores: tuple[fx.Node, ...]) -> bool:
    if not isinstance(node, fx.Node):
        return False
    core = _strip_idiom_cast(node)
    name = _idiom_op_name(core)
    if name == "sqrt" and core.args:
        return _shape_last_index_node(core.args[0], cores)
    return False


def _is_inverse_sqrt_last_dim(node: Any, cores: tuple[fx.Node, ...]) -> bool:
    """True for ``rsqrt(E)`` / ``reciprocal(sqrt(E))`` / ``1/sqrt(E)`` spellings."""
    if not isinstance(node, fx.Node):
        return False
    core = _strip_idiom_cast(node)
    name = _idiom_op_name(core)
    if name == "rsqrt" and core.args:
        return _shape_last_index_node(core.args[0], cores)
    if name == "reciprocal" and core.args:
        inner = _strip_idiom_cast(core.args[0]) if isinstance(core.args[0], fx.Node) else None
        return (
            inner is not None
            and _idiom_op_name(inner) == "sqrt"
            and bool(inner.args)
            and _shape_last_index_node(inner.args[0], cores)
        )
    if name in ("div", "truediv") and len(core.args) >= 2:
        numerator, denominator = core.args[0], core.args[1]
        if _is_idiom_scalar(numerator) and float(numerator) == 1.0:
            denom = _strip_idiom_cast(denominator) if isinstance(denominator, fx.Node) else None
            return (
                denom is not None
                and _idiom_op_name(denom) == "sqrt"
                and bool(denom.args)
                and _shape_last_index_node(denom.args[0], cores)
            )
    return False


def _where_filler_is_neg_inf(gm: fx.GraphModule, node: Any) -> bool:
    """True when a ``where`` filler operand provably fills with ``-inf``."""
    if _is_idiom_scalar(node):
        return isinstance(node, float) and node == float("-inf")
    if not isinstance(node, fx.Node):
        return False
    core = _strip_idiom_cast(node)
    name = _idiom_op_name(core)
    if name == "full_like" and len(core.args) >= 2:
        fill = core.kwargs.get("fill_value", core.args[1])
        return _is_idiom_scalar(fill) and isinstance(fill, float) and fill == float("-inf")
    if name == "full" and len(core.args) >= 2:
        fill = core.kwargs.get("fill_value", core.args[1])
        return _is_idiom_scalar(fill) and isinstance(fill, float) and fill == float("-inf")
    if core.op == "get_attr":
        try:
            resolved = resolve_attr(gm, str(core.target))
        except (AttributeError, TypeError, KeyError):
            return False
        if not isinstance(resolved, torch.Tensor) or resolved.numel() == 0 or resolved.numel() > 1_000_000:
            return False
        if resolved.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            return False
        return bool((resolved.float() == float("-inf")).all().item())
    return False


class _EagerSDPAPlan(NamedTuple):
    """A gated SDPA rewrite: operands, mask routing, and scale resolution."""

    compute_dtype: torch.dtype
    v_dtype: torch.dtype
    q_core: fx.Node
    k_core: fx.Node
    v_core: fx.Node
    # As-written SDPA feeds (Q/K minus leading scalar layers, V verbatim),
    # cast to compute_dtype at rewrite time so operand cast chains keep
    # their rounding exactly; the *_core nodes above are peel results used
    # only for the dtype/shape gates.
    q_feed: fx.Node
    k_feed: fx.Node
    v_feed: fx.Node
    mask_kind: str
    mask_node: fx.Node
    mask_keep_when_true: bool
    mask_cast_to_compute: bool
    scale_value: float | None  # None = SDPA default 1/sqrt(E)
    above_scale_value: float | None  # numeric above-mask factor for additive masks


def _combine_scale_factors(
    factors: list[tuple[str, float]], concrete_e: int | None
) -> tuple[float | None, str | None]:
    """Resolve ``("explicit", v)`` / ``("default", 1.0)`` factors to one scale.

    Returns ``(value, reason)``; ``value is None`` with no reason is the
    SDPA-default sentinel (a sole ``1/sqrt(E)`` factor and nothing else).
    """
    explicit = 1.0
    has_explicit = False
    defaults = 0
    for kind, value in factors:
        if kind == "default":
            defaults += 1
        else:
            explicit *= value
            has_explicit = True
    if defaults == 0:
        return explicit, None
    if defaults == 1 and not has_explicit:
        return None, None
    if concrete_e is None:
        return None, "scale combines 1/sqrt(E) with other factors but the head dim is not concrete"
    return explicit * (1.0 / math.sqrt(concrete_e)) ** defaults, None


def _evaluate_eager_attention_chain(
    gm: fx.GraphModule, chain: _EagerAttentionChain
) -> tuple[str | None, _EagerSDPAPlan | None]:
    """Gate one matched chain for the SDPA rewrite; ``None`` reason = safe.

    The rewrite is sound only when the chain computes in fp32 from the Q/K
    operands onward (explicit fp32 upcasts, or native fp32), the mask layer
    routes to SDPA exactly (bool ``where`` with a provably ``-inf`` filler,
    or a float additive mask), every scale factor is a scalar constant (or
    the symbolic ``1/sqrt(E)`` spelling) resolving to a finite positive
    SDPA scale, operand shapes prove SDPA head compatibility, and every
    chain-internal node feeds only its chain successor. Measured parity
    (torch 2.13 CPU, GQA shapes): fp32 SQNR ~130 dB, fp16-upcast ~70 dB,
    bf16-upcast ~51 dB; no-cast fp16/bf16 chains measure 58.9/40.6 dB
    against native SDPA and decline below.
    """
    if chain.unsupported is not None:
        return chain.unsupported, None
    if chain.via_dropout:
        return "dropout node between the softmax and the AV matmul is not representable in SDPA", None

    q_core, q_targets, q_scale, reason = _peel_attention_operand(chain.q_operand, allow_scale=True)
    if reason is not None or q_core is None:
        return f"Q operand: {reason}", None
    k_core, k_targets, k_scale, reason = _peel_attention_operand(chain.k_operand, allow_scale=True)
    if reason is not None or k_core is None:
        return f"K operand: {reason}", None
    v_core, v_targets, _v_scale, reason = _peel_attention_operand(chain.v_operand, allow_scale=False)
    if reason is not None or v_core is None:
        return f"V operand: {reason}", None

    def _single_target(targets: list[torch.dtype | None], label: str) -> tuple[torch.dtype | None, str | None]:
        if not targets:
            return None, None
        if any(target is None for target in targets):
            return None, f"{label} cast dtype unknown (dtype unknown: a cast target is not provable)"
        distinct = set(targets)
        if len(distinct) != 1:
            return None, f"{label} cast chain targets mixed dtypes {sorted(distinct, key=str)}"
        return targets[0], None

    q_compute, reason = _single_target(q_targets, "Q")
    if reason is not None:
        return reason, None
    k_compute, reason = _single_target(k_targets, "K")
    if reason is not None:
        return reason, None
    if q_compute is not None and k_compute is not None and q_compute != k_compute:
        return f"Q/K compute dtypes differ ({q_compute} vs {k_compute})", None
    compute_dtype = q_compute or k_compute
    if compute_dtype is None:
        q_dtype, k_dtype = _node_dtype(q_core), _node_dtype(k_core)
        if q_dtype is None or k_dtype is None:
            return "compute dtype unknown: no cast and no dtype metadata for the Q/K operand", None
        if q_dtype != k_dtype:
            return f"Q/K dtypes differ without casts ({q_dtype} vs {k_dtype})", None
        compute_dtype = q_dtype
    elif q_compute is not None and k_compute is None:
        other_dtype = _node_dtype(k_core)
        if other_dtype is None:
            return "compute dtype unknown: the uncast Q/K operand has no dtype metadata", None
        if other_dtype != compute_dtype:
            return (
                f"mixed Q/K compute: cast operand computes in {compute_dtype}, "
                f"uncast operand in {other_dtype}",
                None,
            )
    elif k_compute is not None and q_compute is None:
        other_dtype = _node_dtype(q_core)
        if other_dtype is None:
            return "compute dtype unknown: the uncast Q/K operand has no dtype metadata", None
        if other_dtype != compute_dtype:
            return (
                f"mixed Q/K compute: cast operand computes in {compute_dtype}, "
                f"uncast operand in {other_dtype}",
                None,
            )

    # Junction casts on the scores path must target the compute dtype.
    for walk_node in chain.walk_nodes:
        if _idiom_op_name(walk_node) in _IDIOM_CAST_OPS:
            target = _cast_target_dtype(walk_node) or _node_dtype(walk_node)
            if target is None:
                return f"junction cast {walk_node.name} dtype unknown (dtype unknown)", None
            if target != compute_dtype:
                return (
                    f"junction cast {walk_node.name} targets {target}, not the compute dtype {compute_dtype}",
                    None,
                )

    # A softmax dtype override must agree with the compute dtype; scores
    # rounded in a narrower dtype before an fp32 softmax decline (measured
    # SQNR 59.3/41.6 dB for fp16/bf16 post-matmul upcasts vs SDPA).
    override: Any = chain.softmax_node.kwargs.get("dtype")
    if override is None and len(chain.softmax_node.args) > 2:
        override = chain.softmax_node.args[2]
    if override is not None:
        if not isinstance(override, torch.dtype):
            return "softmax dtype argument is not a static dtype", None
        if override != compute_dtype:
            return (
                f"softmax dtype override {override} differs from compute dtype {compute_dtype}: "
                "scores are rounded before the softmax upcast",
                None,
            )
    for meta_node, label in ((chain.softmax_node, "softmax"), (chain.qk_matmul, "scores matmul")):
        meta_dtype = _node_dtype(meta_node)
        if meta_dtype is not None and meta_dtype != compute_dtype:
            return f"{label} dtype {meta_dtype} differs from compute dtype {compute_dtype}", None

    if compute_dtype == torch.float64:
        return "chain explicitly computes in torch.float64, outside the measured fp32 SDPA parity set", None
    if compute_dtype != torch.float32:
        if q_targets or k_targets:
            return (
                f"upcast mismatch: chain explicitly computes in {compute_dtype} while "
                "the measured SDPA parity set is fp32 compute",
                None,
            )
        return (
            f"upcast mismatch: no-cast {compute_dtype} chain computes and rounds in {compute_dtype} while "
            "SDPA kernels upcast fp16/bf16 softmax internally to fp32 (measured SQNR 58.9 dB fp16 / "
            "40.6 dB bf16 for no-cast chains vs 69.4/51.4 dB for explicit fp32-upcast chains)",
            None,
        )

    # V dtype and the softmax->AV cast interface define the output dtype.
    v_dtype_decl, reason = _single_target(v_targets, "V")
    if reason is not None:
        return reason, None
    v_dtype = _node_dtype(chain.v_operand) or v_dtype_decl or _node_dtype(v_core)
    if v_dtype is None:
        return "V dtype unknown (dtype unknown: no cast and no dtype metadata for the V operand)", None
    attn_targets: list[torch.dtype] = []
    for cast_node in chain.attn_cast_nodes:
        cast_dtype = _cast_target_dtype(cast_node) or _node_dtype(cast_node)
        if cast_dtype is None:
            return f"attn cast {cast_node.name} dtype unknown (dtype unknown)", None
        attn_targets.append(cast_dtype)
    if len(set(attn_targets)) > 1:
        return "lossy cast chain between the softmax and the AV matmul targets multiple dtypes", None
    attn_dtype = attn_targets[0] if attn_targets else compute_dtype
    if attn_dtype != v_dtype:
        return f"attn dtype {attn_dtype} != V dtype {v_dtype} at the AV matmul", None

    # Mask routing.
    if chain.mask_info is None:
        return "no mask application found on the scores path", None
    mask_kind = str(chain.mask_info[0])
    mask_node: fx.Node
    mask_keep_when_true = True
    mask_cast_to_compute = False
    if mask_kind == "where":
        _kind, _node, condition, filler, keep_when_true = chain.mask_info
        if not isinstance(condition, fx.Node):
            return "where condition is not a tensor node", None
        cond_dtype = _cast_target_dtype(condition) or _node_dtype(condition)
        if cond_dtype is None:
            return "where condition dtype unknown (dtype unknown); an SDPA bool mask requires bool", None
        if cond_dtype != torch.bool:
            return f"where condition dtype {cond_dtype} is not bool, so it cannot route to an SDPA bool mask", None
        if not _where_filler_is_neg_inf(gm, filler):
            filler_name = filler.name if isinstance(filler, fx.Node) else repr(filler)
            return (
                f"where filler {filler_name} is not provably -inf: a finite filler changes "
                "all-masked-row semantics (eager uniform vs SDPA zero row)",
                None,
            )
        mask_node = condition
        mask_keep_when_true = bool(keep_when_true)
    else:
        _kind, _node, additive = chain.mask_info
        if not isinstance(additive, fx.Node):
            return "additive mask operand is not a tensor node (a scalar addend is not an SDPA mask)", None
        mask_dtype = _node_dtype(additive)
        if mask_dtype is None:
            _core, cast_list = _cast_chain(additive)
            cast_targets = [_cast_target_dtype(c) or _node_dtype(c) for c in cast_list]
            if cast_list and all(t == compute_dtype for t in cast_targets):
                mask_dtype = compute_dtype
            else:
                return "additive mask dtype unknown (dtype unknown)", None
        if mask_dtype == torch.bool:
            return "additive mask dtype torch.bool cannot route to a float SDPA mask", None
        if mask_dtype != compute_dtype:
            if mask_dtype in (torch.float16, torch.bfloat16):
                mask_cast_to_compute = True
            else:
                return (
                    f"additive mask dtype {mask_dtype} does not match SDPA compute dtype "
                    f"{compute_dtype} and is not a lossless widening to it",
                    None,
                )
        mask_node = additive

    # Scale accounting: Q/K peel factors and below-mask walk factors fold
    # into the SDPA scale; above-mask factors additionally scale an
    # additive mask (SDPA adds its mask after scaling the scores).
    concrete_e = _concrete_last_dim(q_core) or _concrete_last_dim(k_core)
    cores = (q_core, k_core)

    def _factor_for(node: fx.Node, side: int) -> tuple[tuple[str, float] | None, str | None]:
        other = node.args[1 - side]
        op = _idiom_op_name(node)
        if _is_idiom_scalar(other):
            value = float(other)
            if op == "mul":
                return ("explicit", value), None
            if value == 0.0:
                return None, f"scale division by zero at {node.name}"
            return ("explicit", 1.0 / value), None
        if isinstance(other, fx.Node):
            if op == "mul" and _is_inverse_sqrt_last_dim(other, cores):
                return ("default", 1.0), None
            if op in ("div", "truediv") and _is_sqrt_of_last_dim(other, cores):
                return ("default", 1.0), None
            return None, f"scale operand {other.name} is a computed tensor, not a scalar constant"
        return None, "scale operand is neither a scalar constant nor a tensor node"

    below_factors: list[tuple[str, float]] = []
    above_factors: list[tuple[str, float]] = []
    for peel_scale in (q_scale, k_scale):
        if peel_scale is not None:
            below_factors.append(("explicit", peel_scale))
    for scale_node, above_mask, side in chain.scale_layers:
        factor, reason = _factor_for(scale_node, side)
        if reason is not None or factor is None:
            return reason or f"scale layer {scale_node.name} is not resolvable", None
        (above_factors if above_mask else below_factors).append(factor)
    scale_value, reason = _combine_scale_factors(below_factors + above_factors, concrete_e)
    if reason is not None:
        return reason, None
    if scale_value is not None and (not math.isfinite(scale_value) or scale_value <= 0):
        return f"scale factor {scale_value!r} is not finite and positive with a mask present", None
    above_scale_value: float | None = None
    if above_factors:
        # No combine-failure case here: a failure needs a default factor
        # mixed with an explicit one at unknown ``concrete_e``, and the
        # total combine above (a superset of these factors) already
        # returned that same reason.
        above_value, _above_reason = _combine_scale_factors(above_factors, concrete_e)
        if above_value is not None and (not math.isfinite(above_value) or above_value <= 0):
            return f"above-mask scale factor {above_value!r} is not finite and positive with a mask present", None
        if mask_kind == "add":
            if above_value is None:
                if concrete_e is None:
                    return "above-mask scale is 1/sqrt(E) but the head dim is not concrete", None
                above_value = 1.0 / math.sqrt(concrete_e)
            above_scale_value = above_value

    # Operand shapes must prove SDPA head compatibility (expanded KV, no
    # enable_gqa): trailing (heads, seq, dim) concrete and matching.
    shapes = (_node_shape(q_core), _node_shape(k_core), _node_shape(v_core))
    if any(shape is None for shape in shapes):
        return "operand shape unknown (no concrete shape metadata) for Q/K/V", None
    q_shape, k_shape, v_shape = (shape for shape in shapes if shape is not None)
    if min(len(q_shape), len(k_shape), len(v_shape)) < 3:
        return "operand ranks differ from the (..., heads, seq, dim) SDPA form", None
    trailing = (q_shape[-3:], k_shape[-3:], v_shape[-3:])
    if any(type(dim) is not int for dims in trailing for dim in dims):
        return "head/seq/head-dim shape is not concrete for Q/K/V", None
    (q_heads, _q_len, q_dim), (k_heads, k_len, k_dim), (v_heads, v_len, _v_dim) = trailing
    if q_dim != k_dim:
        return f"Q/K head dims differ ({q_dim} vs {k_dim})", None
    if not (q_heads == k_heads == v_heads):
        return (
            f"head counts differ (Q {q_heads}, K {k_heads}, V {v_heads}); the chain carries "
            "materialized (expanded/repeat_interleave) KV so enable_gqa is not used",
            None,
        )
    if k_len != v_len:
        return f"K/V seq lens differ ({k_len} vs {v_len})", None
    mask_shape = _node_shape(mask_node)
    if mask_shape is None:
        return "mask shape unknown (no concrete shape metadata)", None
    # Reversed mask dims align to (S, L) first, then heads, then batch.
    scores_trailing = (k_shape[-2], q_shape[-2])
    for offset, dim in enumerate(reversed(mask_shape)):
        if offset < 2:
            target = scores_trailing[offset]
        else:
            # Offset 2 aligns with q's heads dim, offset 3 with batch, etc:
            # from the right of q_shape that is (offset + 1) positions back.
            q_from_right = offset + 1
            target = q_shape[-q_from_right] if q_from_right <= len(q_shape) else 1
        if type(dim) is int and type(target) is int and dim not in (1, target):
            return f"mask shape {mask_shape} is not broadcastable to the scores shape", None

    # Single-consumer gate over the deletable chain sequence.
    sequence = [
        chain.qk_matmul,
        *chain.walk_nodes,
        chain.softmax_node,
        *chain.attn_cast_nodes,
        chain.av_matmul,
    ]
    allowed: dict[int, frozenset[int]] = {}
    for index, seq_node in enumerate(sequence[:-1]):
        allowed[id(seq_node)] = frozenset({id(sequence[index + 1])})
    if chain.k_transpose_node is not None:
        allowed[id(chain.k_transpose_node)] = frozenset({id(chain.qk_matmul)})
    gated = [n for n in sequence[:-1]] + ([chain.k_transpose_node] if chain.k_transpose_node else [])
    # A where filler built from a scores node (``full_like(scores, -inf)``)
    # legitimately consumes that node alongside the mask layer; filler
    # construction nodes are chain-internal consumers, not outside ones.
    filler_ids: set[int] = set()
    if mask_kind == "where" and isinstance(chain.mask_info[3], fx.Node):
        stack: list[Any] = [chain.mask_info[3]]
        while stack and len(filler_ids) < 128:
            item = stack.pop()
            if isinstance(item, fx.Node):
                if id(item) in filler_ids:
                    continue
                filler_ids.add(id(item))
                stack.extend(item.args)
            elif isinstance(item, (list, tuple)):
                stack.extend(item)
    for seq_node in gated:
        extra = [
            u
            for u in _rope_blocking_users(seq_node)
            if id(u) not in allowed.get(id(seq_node), frozenset()) and id(u) not in filler_ids
        ]
        if extra:
            return (
                f"intermediate node {seq_node.name} has consumers outside the eager-attention "
                "chain; rewriting would fork its semantics",
                None,
            )
        if _idiom_op_name(seq_node).split(".")[0] in ("dropout", "alpha_dropout"):
            return f"dropout node {seq_node.name} in the eager-attention chain", None

    return None, _EagerSDPAPlan(
        compute_dtype=compute_dtype,
        v_dtype=v_dtype,
        q_core=q_core,
        k_core=k_core,
        v_core=v_core,
        q_feed=_leading_scalar_stripped_operand(chain.q_operand),
        k_feed=_leading_scalar_stripped_operand(chain.k_operand),
        v_feed=chain.v_operand,
        mask_kind=mask_kind,
        mask_node=mask_node,
        mask_keep_when_true=mask_keep_when_true,
        mask_cast_to_compute=mask_cast_to_compute,
        scale_value=scale_value,
        above_scale_value=above_scale_value,
    )


def _try_rewrite_eager_attention_to_sdpa_impl(
    gm: fx.GraphModule,
    discoveries: dict[str, str] | None = None,
    *,
    chains: list[_EagerAttentionChain] | None = None,
) -> tuple[list[RewriteEvent], list[RewriteEvent], set[int]]:
    """Rewrite complete eager-attention chains to functional SDPA nodes.

    Returns ``(rewrite_events, decline_events)``. Rewritten chains become
    one ``F.scaled_dot_product_attention`` call (plus explicit dtype casts
    where the chain's fp32 compute requires them) between the AV matmul's
    position and its consumers; the materialized K/V tensors feed SDPA
    directly as-written (expand or repeat_interleave forms alike, so no
    repeat count is interpreted), ``enable_gqa`` stays off and head counts
    match by construction. SDPA operands are the as-written Q/K/V operands (minus
    leading scalar scale layers on Q/K) cast to the compute dtype, never
    the peeled cores, so operand cast chains keep their rounding exactly.
    Declined chains stay untouched and recorded, keeping their slice-1
    diagnostic.
    """
    disc = discoveries if discoveries is not None else {}
    events: list[RewriteEvent] = []
    declines: list[RewriteEvent] = []
    rewrote_av_ids: set[int] = set()
    plans: list[tuple[_EagerAttentionChain, _EagerSDPAPlan]] = []
    source_chains = (
        chains if chains is not None else _find_eager_attention_chains(list(gm.graph.nodes))
    )
    for chain in source_chains:
        reason, plan = _evaluate_eager_attention_chain(gm, chain)
        if reason is not None or plan is None:
            declines.append(
                RewriteEvent(
                    phase="structural_attention",
                    rule_name=_EAGER_SDPA_DECLINE_RULE,
                    description=(
                        f"Declined eager-attention SDPA rewrite at {chain.av_matmul.name}: {reason}; "
                        "graph unchanged"
                    ),
                    target_nodes=(chain.av_matmul.name,),
                )
            )
            continue
        plans.append((chain, plan))

    rewrote = False
    for chain, plan in plans:
        av = chain.av_matmul

        def _cast_to(node: fx.Node, dtype: torch.dtype) -> fx.Node:
            if _node_dtype(node) == dtype:
                return node
            return gm.graph.call_function(
                torch.ops.aten._to_copy.default, (node,), {"dtype": dtype}
            )

        with gm.graph.inserting_before(av):
            # Cast the as-written operands (not the peeled cores) to the
            # compute dtype: the widening is exact, so any rounding in the
            # operand cast chains (e.g. a V downcast at the AV matmul) is
            # preserved bit-for-bit before SDPA sees the tensor.
            q_feed = _cast_to(plan.q_feed, plan.compute_dtype)
            k_feed = _cast_to(plan.k_feed, plan.compute_dtype)
            v_feed = _cast_to(plan.v_feed, plan.compute_dtype)
            if plan.mask_kind == "where":
                if plan.mask_keep_when_true:
                    mask_feed: fx.Node = plan.mask_node
                else:
                    mask_feed = gm.graph.call_function(
                        torch.ops.aten.logical_not.default, (plan.mask_node,)
                    )
            else:
                mask_feed = plan.mask_node
                if plan.mask_cast_to_compute:
                    mask_feed = gm.graph.call_function(
                        torch.ops.aten._to_copy.default,
                        (mask_feed,),
                        {"dtype": plan.compute_dtype},
                    )
                if plan.above_scale_value is not None and plan.above_scale_value != 1.0:
                    mask_feed = gm.graph.call_function(
                        torch.ops.aten.mul.Tensor, (mask_feed, plan.above_scale_value)
                    )
            sdpa_kwargs: dict[str, Any] = {"attn_mask": mask_feed}
            if plan.scale_value is not None:
                sdpa_kwargs["scale"] = plan.scale_value
            sdpa_node = gm.graph.call_function(
                F.scaled_dot_product_attention,
                (q_feed, k_feed, v_feed),
                sdpa_kwargs,
            )
            terminal: fx.Node = sdpa_node
            if plan.v_dtype != plan.compute_dtype:
                terminal = gm.graph.call_function(
                    torch.ops.aten._to_copy.default,
                    (sdpa_node,),
                    {"dtype": plan.v_dtype},
                )
        # AV metadata copied as a starting point; harmless if stale, since
        # simplify re-propagates metadata after Phase 1A.
        sdpa_node.meta.update(av.meta)
        if terminal is not sdpa_node:
            terminal.meta.update(av.meta)
        carried = tuple(
            lineage
            for src in (
                chain.qk_matmul,
                *chain.walk_nodes,
                chain.softmax_node,
                *chain.attn_cast_nodes,
                av,
            )
            if (lineage := src.meta.get("markat_lineage")) is not None
        )
        av.replace_all_uses_with(terminal)
        # Leaf assert users (export metadata asserts) would otherwise keep
        # the dead eager chain alive past dead-code elimination.
        for src in (
            chain.qk_matmul,
            *chain.walk_nodes,
            chain.softmax_node,
            *chain.attn_cast_nodes,
            av,
        ):
            for user in list(src.users):
                if _is_assert_node(user) and not user.users:
                    gm.graph.erase_node(user)
        scale_desc = "default 1/sqrt(E)" if plan.scale_value is None else f"{plan.scale_value:g}"
        disc[av.name] = (
            f"Eager GQA attention -> SDPA (compute={plan.compute_dtype}, "
            f"mask={plan.mask_kind}, scale={scale_desc})"
        )
        events.append(
            RewriteEvent(
                phase="structural_attention",
                rule_name=_EAGER_SDPA_REWRITE_RULE,
                description=(
                    f"Rewrote eager-attention chain at {av.name} -> "
                    f"F.scaled_dot_product_attention (compute={plan.compute_dtype}, "
                    f"mask={plan.mask_kind}, scale={scale_desc}); materialized KV fed "
                    "directly as-written (enable_gqa=False)"
                ),
                target_nodes=(terminal.name,),
                carried_lineage=carried,
            )
        )
        rewrote_av_ids.add(id(av))
        rewrote = True

    if rewrote:
        gm.graph.eliminate_dead_code()
        gm.recompile()
    return events, declines, rewrote_av_ids


def _try_rewrite_eager_attention_to_sdpa(
    gm: fx.GraphModule,
    discoveries: dict[str, str] | None = None,
) -> tuple[list[RewriteEvent], list[RewriteEvent]]:
    events, declines, _rewrote = _try_rewrite_eager_attention_to_sdpa_impl(gm, discoveries)
    return events, declines


_SCALAR_BINOPS: dict[Any, Any] = {
    operator.floordiv: operator.floordiv,
    operator.truediv: operator.truediv,
    operator.mul: operator.mul,
    operator.add: operator.add,
    operator.sub: operator.sub,
    operator.pow: operator.pow,
    pow: operator.pow,
}


def _shape_dim_at(node: fx.Node, idx: Any) -> Any:
    if not isinstance(idx, int) or isinstance(idx, bool):
        return None
    shape = node.meta.get("markat_shape")
    if isinstance(shape, (tuple, list)) and -len(shape) <= idx < len(shape):
        return shape[idx]
    return None


def _eval_const_scalar(gm: fx.GraphModule, val: Any, depth: int = 0) -> float | None:
    """Evaluate a pure constant scalar expression (including concrete shape arithmetic)."""
    if depth > 8:
        return None
    if isinstance(val, fx.Node):
        if val.op == "get_attr":
            try:
                resolved = resolve_attr(gm, str(val.target))
            except Exception:
                return None
            if isinstance(resolved, torch.Tensor):
                if resolved.numel() != 1:
                    return None
                resolved = resolved.detach().item()
            val = resolved
        elif val.op == "call_method" and str(val.target) == "size" and len(val.args) == 2 and isinstance(val.args[0], fx.Node):
            val = _shape_dim_at(val.args[0], val.args[1])
        elif val.op == "call_function" and not val.kwargs:
            if val.target is operator.getitem and len(val.args) == 2:
                seq, idx = val.args
                if (
                    isinstance(seq, fx.Node)
                    and seq.op == "call_function"
                    and seq.target is getattr
                    and len(seq.args) == 2
                    and seq.args[1] == "shape"
                    and isinstance(seq.args[0], fx.Node)
                ):
                    val = _shape_dim_at(seq.args[0], idx)
                else:
                    return None
            elif len(val.args) == 2 and val.target in _SCALAR_BINOPS:
                lhs = _eval_const_scalar(gm, val.args[0], depth + 1)
                rhs = _eval_const_scalar(gm, val.args[1], depth + 1)
                if lhs is None or rhs is None:
                    return None
                if val.target in (operator.floordiv, operator.truediv) and rhs == 0.0:
                    return None
                try:
                    val = _SCALAR_BINOPS[val.target](lhs, rhs)
                except (ArithmeticError, ValueError):
                    return None
            else:
                return None
        else:
            return None
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    fval = float(val)
    return fval if math.isfinite(fval) else None


def _finite_pos_scalar(gm: fx.GraphModule, val: Any) -> float | None:
    fval = _eval_const_scalar(gm, val)
    if fval is None or fval <= 0.0:
        return None
    return fval


def _extract_scores_scale(
    gm: fx.GraphModule,
    node: fx.Node,
) -> tuple[fx.Node, float] | None:
    """Match ``scores * scale`` or ``scores / inv_scale`` with a positive finite scalar."""
    name = _idiom_op_name(node)
    if name not in ("mul", "div", "truediv") or len(node.args) != 2 or node.kwargs:
        return None
    lhs, rhs = node.args
    if name in ("div", "truediv"):
        if not isinstance(lhs, fx.Node):
            return None
        inv = _finite_pos_scalar(gm, rhs)
        return (lhs, 1.0 / inv) if inv is not None else None
    if isinstance(lhs, fx.Node) and (s := _finite_pos_scalar(gm, rhs)) is not None:
        return lhs, s
    if isinstance(rhs, fx.Node) and (s := _finite_pos_scalar(gm, lhs)) is not None:
        return rhs, s
    return None


def _match_manual_or_baddbmm_sdpa(
    gm: fx.GraphModule,
    av_node: fx.Node,
) -> tuple[fx.Node, fx.Node, fx.Node, fx.Node | None, float, str] | None:
    """Match dense/causal ``baddbmm`` or manual ``((q @ k_t) * scale [+ bias])`` SDPA."""
    if av_node.op != "call_function" or _idiom_op_name(av_node) not in _IDIOM_MATMUL_OPS:
        return None
    if len(av_node.args) != 2 or av_node.kwargs:
        return None
    sm_node, v_node = av_node.args
    if not isinstance(sm_node, fx.Node) or not isinstance(v_node, fx.Node):
        return None
    if len(sm_node.users) != 1 or _idiom_op_name(sm_node) != "softmax" or not _softmax_dim_is_last(sm_node):
        return None
    if not sm_node.args or not isinstance(sm_node.args[0], fx.Node):
        return None

    scores_node = sm_node.args[0]
    if len(scores_node.users) != 1:
        return None

    mask_node: fx.Node | None = None
    if _idiom_op_name(scores_node) == "baddbmm" and len(scores_node.args) >= 3:
        beta_raw = scores_node.kwargs.get("beta", 1.0)
        alpha_raw = scores_node.kwargs.get("alpha", 1.0)
        if isinstance(beta_raw, bool) or not isinstance(beta_raw, (int, float)):
            return None
        beta = float(beta_raw)
        if beta not in (0.0, 1.0):
            return None
        scale_val = _finite_pos_scalar(gm, alpha_raw)
        if scale_val is None:
            return None
        if beta == 1.0:
            if not isinstance(scores_node.args[0], fx.Node):
                return None
            mask_node = scores_node.args[0]
        q_node = scores_node.args[1]
        k_node = _last_two_transpose_input(scores_node.args[2])
        kind = "baddbmm"
    else:
        cur = scores_node
        if _idiom_op_name(cur) == "add" and len(cur.args) == 2 and not cur.kwargs:
            lhs, rhs = cur.args
            if isinstance(lhs, fx.Node) and _extract_scores_scale(gm, lhs) is not None and isinstance(rhs, fx.Node):
                cur, mask_node = lhs, rhs
            elif isinstance(rhs, fx.Node) and _extract_scores_scale(gm, rhs) is not None and isinstance(lhs, fx.Node):
                cur, mask_node = rhs, lhs
            else:
                return None
            if len(cur.users) != 1:
                return None
        scaled = _extract_scores_scale(gm, cur)
        if scaled is None:
            return None
        qk_node, scale_val = scaled
        if len(qk_node.users) != 1 or _idiom_op_name(qk_node) not in _IDIOM_MATMUL_OPS:
            return None
        if len(qk_node.args) != 2 or qk_node.kwargs:
            return None
        q_node = qk_node.args[0]
        k_node = _last_two_transpose_input(qk_node.args[1])
        kind = "manual"

    if not isinstance(q_node, fx.Node) or k_node is None:
        return None

    q_shape = q_node.meta.get("markat_shape")
    k_shape = k_node.meta.get("markat_shape")
    v_shape = v_node.meta.get("markat_shape")
    if not (
        isinstance(q_shape, (tuple, list))
        and isinstance(k_shape, (tuple, list))
        and isinstance(v_shape, (tuple, list))
        and len(q_shape) in (3, 4)
        and len(q_shape) == len(k_shape) == len(v_shape)
    ):
        return None
    head_dim = q_shape[-1]
    if isinstance(head_dim, bool) or not isinstance(head_dim, int) or head_dim <= 0:
        return None
    if not math.isclose(scale_val, head_dim ** -0.5, rel_tol=1e-4, abs_tol=1e-6):
        return None

    q_dtype = _node_dtype(q_node)
    if q_dtype not in (torch.float32, torch.float16, torch.bfloat16):
        return None
    for peer in (k_node, v_node, sm_node, av_node):
        peer_dtype = _node_dtype(peer)
        if peer_dtype is not None and peer_dtype != q_dtype:
            return None
    if mask_node is not None:
        mask_dtype = _node_dtype(mask_node)
        if mask_dtype is not None and not mask_dtype.is_floating_point:
            return None
        mask_shape = mask_node.meta.get("markat_shape")
        if isinstance(mask_shape, (tuple, list)) and len(mask_shape) > len(q_shape):
            return None

    return q_node, k_node, v_node, mask_node, scale_val, kind


def _try_rewrite_manual_and_baddbmm_sdpa(
    gm: fx.GraphModule,
    discoveries: dict[str, str] | None = None,
) -> list[RewriteEvent]:
    """Lower decomposed ``baddbmm`` and manual scaled-dot-product attention to SDPA."""
    disc = discoveries if discoveries is not None else {}
    events: list[RewriteEvent] = []
    rewrote = False

    for av_node in list(gm.graph.nodes):
        matched = _match_manual_or_baddbmm_sdpa(gm, av_node)
        if matched is None:
            continue
        q_node, k_node, v_node, mask_node, scale_val, kind = matched
        q_shape = q_node.meta.get("markat_shape")
        is_3d = isinstance(q_shape, (tuple, list)) and len(q_shape) == 3
        with gm.graph.inserting_before(av_node):
            q_in: fx.Node = q_node
            k_in: fx.Node = k_node
            v_in: fx.Node = v_node
            mask_in: fx.Node | None = mask_node
            if is_3d:
                q_in = gm.graph.call_function(torch.unsqueeze, (q_node, 1))
                k_in = gm.graph.call_function(torch.unsqueeze, (k_node, 1))
                v_in = gm.graph.call_function(torch.unsqueeze, (v_node, 1))
                if mask_in is not None:
                    mask_shape = mask_in.meta.get("markat_shape")
                    if isinstance(mask_shape, (tuple, list)) and len(mask_shape) == 3:
                        mask_in = gm.graph.call_function(torch.unsqueeze, (mask_in, 1))
            sdpa_kwargs: dict[str, Any] = {}
            if mask_in is not None:
                sdpa_kwargs["attn_mask"] = mask_in
            sdpa_node = gm.graph.call_function(
                F.scaled_dot_product_attention,
                (q_in, k_in, v_in),
                sdpa_kwargs,
            )
            terminal: fx.Node = sdpa_node
            if is_3d:
                terminal = gm.graph.call_function(torch.squeeze, (sdpa_node, 1))
        sdpa_node.meta.update(av_node.meta)
        terminal.meta.update(av_node.meta)
        av_node.replace_all_uses_with(terminal)
        disc[av_node.name] = f"Decomposed {kind} attention -> SDPA (scale={scale_val:g})"
        events.append(
            RewriteEvent(
                phase="structural_attention",
                rule_name=_EAGER_SDPA_REWRITE_RULE,
                description=(
                    f"Rewrote decomposed {kind} attention at {av_node.name} -> "
                    f"F.scaled_dot_product_attention"
                ),
                target_nodes=(terminal.name,),
            )
        )
        rewrote = True

    if rewrote:
        gm.graph.eliminate_dead_code()
        gm.recompile()
    return events


#: MKT-1325 slice 2a: decomposed RMSNorm -> fused ``F.rms_norm`` recognizer.
_RMSNORM_REWRITE_RULE = "decomposed_rmsnorm_to_fused_rms_norm"
_RMSNORM_DECLINE_RULE = "rmsnorm_recognizer_declined"


def _rmsnorm_weight_mul(
    chain: _DecomposedRMSNormChain,
) -> tuple[list[tuple[fx.Node, fx.Node]], list[fx.Node]]:
    """Gamma-multiply candidates consuming the multiply-back node.

    Returns ``(candidates, cast_path)`` where each candidate is
    ``(weight_mul_node, weight_operand)`` and ``cast_path`` is the cast chain
    from the multiply-back to the candidate's input side (empty when the
    multiply consumes the multiply-back directly, or when no candidate was
    reached through it). A scalar multiply is not a gamma candidate: it stays
    downstream of the fused node untouched.
    """
    frontier: list[fx.Node] = [chain.mulback_node]
    path: list[fx.Node] = []
    for _ in range(4):
        candidates: list[tuple[fx.Node, fx.Node]] = []
        following: list[fx.Node] = []
        for current in frontier:
            for user in current.users:
                if _is_assert_node(user):
                    continue
                if _idiom_op_name(user) in _IDIOM_CAST_OPS:
                    following.append(user)
                    continue
                if _idiom_op_name(user) != "mul" or len(user.args) < 2:
                    continue
                node_operands = [arg for arg in user.args if isinstance(arg, fx.Node)]
                if current not in node_operands or len(node_operands) != 2:
                    continue
                if any(_is_idiom_scalar(arg) for arg in user.args):
                    continue
                other = node_operands[0] if node_operands[1] is current else node_operands[1]
                if _strip_idiom_cast(other) is chain.base_core:
                    continue
                candidates.append((user, other))
        if candidates:
            return candidates, path
        if not following:
            return [], path
        path = [*path, *following]
        frontier = following
    return [], path


def _evaluate_rmsnorm_chain(
    gm: fx.GraphModule, chain: _DecomposedRMSNormChain
) -> tuple[str | None, int | None, float, fx.Node | None, fx.Node]:
    """Gate one matched chain for the fused rewrite.

    Returns ``(decline_reason, dim, eps, weight_operand, terminal_node)``;
    ``decline_reason`` is ``None`` exactly when the rewrite is safe. The fused
    input is the multiply-back base operand *as written* (explicit cast nodes
    stay in the graph feeding the fused op), so an fp32-upcast chain keeps its
    fp32 compute by construction. A chain only rewrites when every dtype in
    the chain provably equals that compute dtype and the compute dtype is
    fp32: measured ``aten.rms_norm`` upcasts fp16/bf16 internally, so a
    no-cast fp16 chain would change numerics (~1 ulp, SQNR ~68 dB on the
    seeded probe) and must decline instead.
    """
    terminal = chain.mulback_node
    if chain.eps_kind == "tensor":
        return "eps is a tensor operand, not a scalar constant", None, 0.0, None, terminal
    eps = chain.eps_value if chain.eps_kind == "scalar" else 0.0
    if eps != eps or eps in (float("inf"), float("-inf")) or eps < 0:
        return f"eps {eps!r} is not a finite non-negative scalar", None, eps, None, terminal
    if chain.inv_scale is None or chain.inv_scale != 1.0:
        return "inverse-RMS scale is not 1.0", None, eps, None, terminal
    if not _mean_keepdim_is_true(chain.mean_node):
        return "mean does not keepdim, so the inverse-RMS broadcast is not over the last dim only", None, eps, None, terminal

    candidates, cast_path = _rmsnorm_weight_mul(chain)
    if len(candidates) > 1:
        return (
            "multiply-back node has consumers outside the decomposed RMSNorm chain "
            "(multiple candidate gamma multiplies)",
            None, eps, None, terminal,
        )
    weight_operand: fx.Node | None = None
    successors = dict(chain.successors)
    if candidates:
        weight_mul, weight_operand = candidates[0]
        terminal = weight_mul
        # The multiply-back and any casts toward it must feed only the gamma
        # multiply; any other consumer needs the bare normalized tensor.
        seq = [chain.mulback_node, *cast_path, weight_mul]
        for src, dst in zip(seq, seq[1:]):
            successors[id(src)] = successors.get(id(src), frozenset()) | {id(dst)}
        for src in seq[:-1]:
            allowed = successors.get(id(src), frozenset())
            extra = [u for u in src.users if not _is_assert_node(u) and id(u) not in allowed]
            if extra:
                return (
                    f"intermediate node {src.name} has consumers outside the decomposed "
                    "RMSNorm chain; rewriting would fork its semantics",
                    None, eps, None, chain.mulback_node,
                )

    # Single-consumer gate over the deletable chain ops and junction casts.
    for src in chain.internal_nodes:
        if src is chain.mulback_node:
            continue
        allowed = successors.get(id(src), frozenset())
        extra = [u for u in src.users if not _is_assert_node(u) and id(u) not in allowed]
        if extra:
            return (
                f"intermediate node {src.name} has consumers outside the decomposed "
                "RMSNorm chain; rewriting would fork its semantics",
                None, eps, None, chain.mulback_node,
            )

    # Junction casts must all target the compute dtype (checked below once the
    # compute dtype is known); collect them now.
    junction_casts = [
        n for n in chain.internal_nodes if _idiom_op_name(n) in _IDIOM_CAST_OPS
    ]

    # Compute dtype from the multiply-back base operand as written.
    _, base_casts = _cast_chain(chain.base_operand)
    if base_casts:
        base_cast_dtypes = [_cast_target_dtype(c) for c in base_casts]
        compute_dtype = base_cast_dtypes[0]
        if compute_dtype is None or any(d != compute_dtype for d in base_cast_dtypes):
            return (
                "upcast mismatch: multiply-back cast chain dtype is not provably constant",
                None, eps, None, chain.mulback_node,
            )
        if compute_dtype != torch.float32:
            return (
                f"upcast mismatch: chain explicitly computes in {compute_dtype} while "
                "fused rms_norm upcasts internally to fp32",
                None, eps, None, chain.mulback_node,
            )
    else:
        compute_dtype = _node_dtype(chain.base_operand)
        if compute_dtype is None:
            return (
                "compute dtype unknown: no cast and no dtype metadata for the multiply-back operand",
                None, eps, None, chain.mulback_node,
            )
        if compute_dtype != torch.float32:
            return (
                f"upcast mismatch: no-cast chain computes in {compute_dtype} while fused "
                "rms_norm upcasts internally to fp32",
                None, eps, None, chain.mulback_node,
            )

    for cast_node in junction_casts:
        if _cast_target_dtype(cast_node) != compute_dtype:
            return (
                f"upcast mismatch: junction cast {cast_node.name} targets "
                f"{_cast_target_dtype(cast_node)}, not the compute dtype {compute_dtype}",
                None, eps, None, chain.mulback_node,
            )

    # Casts on the path from the multiply-back to the gamma multiply are
    # deleted together with the chain when the gamma multiply is consumed,
    # so they get the same treatment as junction casts: a lossy cast there
    # (e.g. ``.half().float()``) would silently drop its rounding.
    if candidates:
        for cast_node in cast_path:
            if _cast_target_dtype(cast_node) != compute_dtype:
                return (
                    f"upcast mismatch: cast-before-gamma cast {cast_node.name} targets "
                    f"{_cast_target_dtype(cast_node)}, not the compute dtype {compute_dtype}",
                    None, eps, None, chain.mulback_node,
                )

    # The squared operand must compute in the same dtype as the multiply-back.
    _, square_casts = _cast_chain(chain.square_base_operand)
    if square_casts:
        if any(_cast_target_dtype(c) != compute_dtype for c in square_casts):
            return (
                "upcast mismatch: squared operand cast dtype differs from the multiply-back dtype",
                None, eps, None, chain.mulback_node,
            )
    else:
        square_dtype = _node_dtype(chain.square_base_operand)
        if square_dtype is None:
            return (
                "compute dtype unknown: squared operand has no cast and no dtype metadata",
                None, eps, None, chain.mulback_node,
            )
        if square_dtype != compute_dtype:
            return (
                f"upcast mismatch: squared operand computes in {square_dtype}, "
                f"multiply-back in {compute_dtype}",
                None, eps, None, chain.mulback_node,
            )

    base_last_dim = _concrete_last_dim(chain.base_operand)
    dim: int | None = None
    if weight_operand is not None:
        weight_core, weight_cast_list = _cast_chain(weight_operand)
        if weight_core.op not in ("get_attr", "placeholder"):
            return (
                f"weight is a computed tensor ({weight_core.op} node {weight_core.name}), "
                "not a parameter, buffer, or placeholder",
                None, eps, None, chain.mulback_node,
            )
        weight_tensor: torch.Tensor | None = None
        if weight_core.op == "get_attr":
            try:
                resolved = resolve_attr(gm, str(weight_core.target))
            except (AttributeError, TypeError, KeyError):
                resolved = None
            if isinstance(resolved, torch.Tensor):
                weight_tensor = resolved
        weight_shape = tuple(weight_tensor.shape) if weight_tensor is not None else _node_shape(weight_core)
        if weight_shape is None or any(type(d) is not int for d in weight_shape):
            return "weight shape unknown (no concrete shape metadata)", None, eps, None, chain.mulback_node
        if len(weight_shape) != 1:
            return (
                f"weight shape {weight_shape} mismatch: fused rms_norm gamma must be 1-D",
                None, eps, None, chain.mulback_node,
            )
        dim = int(weight_shape[0])
        if base_last_dim is not None and base_last_dim != dim:
            return (
                f"weight shape ({dim},) mismatch: normalized last dim is {base_last_dim}",
                None, eps, None, chain.mulback_node,
            )
        if base_last_dim is None and dim == 1:
            return (
                "normalized shape unknown: unit gamma with no concrete last-dim metadata",
                None, eps, None, chain.mulback_node,
            )
        if weight_cast_list:
            if any(_cast_target_dtype(c) != compute_dtype for c in weight_cast_list):
                return (
                    "weight dtype mismatch: gamma cast targets a dtype other than the compute dtype",
                    None, eps, None, chain.mulback_node,
                )
        else:
            weight_dtype = weight_tensor.dtype if weight_tensor is not None else _node_dtype(weight_core)
            if weight_dtype is None:
                return "weight dtype unknown (no dtype metadata)", None, eps, None, chain.mulback_node
            if weight_dtype != compute_dtype:
                return (
                    f"weight dtype mismatch: gamma dtype {weight_dtype} != compute dtype {compute_dtype}",
                    None, eps, None, chain.mulback_node,
                )
    else:
        dim = base_last_dim
        if dim is None:
            return "normalized shape unknown: no gamma and no concrete last-dim metadata", None, eps, None, terminal

    return None, dim, float(eps), weight_operand, terminal


def _reresolve_rmsnorm_chain(
    chain: _DecomposedRMSNormChain,
) -> _DecomposedRMSNormChain | None:
    """Re-read a shared RMSNorm chain's base operands from live parents.

    Returns ``None`` when a chain-internal node was erased by an earlier
    recognizer (a fresh finder would not report the chain). The base
    operands are endpoint references: an earlier rewrite (e.g. eager
    attention lowering) may have rewired the multiply-back's and the
    square's base operand to its replacement node -- possibly erasing the
    stored operand -- so the gate and the fused input must see the live
    operands, exactly as a fresh finder result would carry them.
    """
    if any(_node_erased(node) for node in chain.internal_nodes):
        return None
    operands = [arg for arg in chain.mulback_node.args if isinstance(arg, fx.Node)]
    others = [arg for arg in operands if arg is not chain.effective_inv]
    if len(others) != 1:
        return None
    if not chain.square_node.args or not isinstance(chain.square_node.args[0], fx.Node):
        return None
    live_square_base = chain.square_node.args[0]
    live_base_core = _strip_idiom_cast(live_square_base)
    if (
        others[0] is chain.base_operand
        and live_square_base is chain.square_base_operand
        and live_base_core is chain.base_core
    ):
        return chain
    return chain._replace(
        base_operand=others[0],
        square_base_operand=live_square_base,
        base_core=live_base_core,
    )


def _try_rewrite_decomposed_rmsnorm_impl(
    gm: fx.GraphModule,
    discoveries: dict[str, str] | None = None,
    *,
    chains: list[_DecomposedRMSNormChain] | None = None,
) -> tuple[list[RewriteEvent], list[RewriteEvent], set[int]]:
    """Rewrite complete decomposed RMSNorm chains to fused ``F.rms_norm`` nodes.

    Returns ``(rewrite_events, decline_events)``. Declined chains stay in the
    graph untouched and are recorded so the slice-1 diagnostic still fires
    for them; rewritten chains are replaced by one ``F.rms_norm`` call whose
    input is the multiply-back operand as written (explicit fp32 casts stay),
    whose gamma is the original gamma node (parameter name and storage
    preserved, MKT-1312), and whose eps is the chain's scalar eps (0.0 when
    the chain had no eps add).
    """
    disc = discoveries if discoveries is not None else {}
    events: list[RewriteEvent] = []
    declines: list[RewriteEvent] = []
    rewrote_mulback_ids: set[int] = set()
    rewrote = False

    source_chains = (
        chains
        if chains is not None
        else _find_decomposed_rmsnorm_chains(list(gm.graph.nodes))
    )
    for chain in source_chains:
        if chains is not None:
            live_chain = _reresolve_rmsnorm_chain(chain)
            if live_chain is None:
                continue
            chain = live_chain
        reason, dim, eps, weight_operand, terminal = _evaluate_rmsnorm_chain(gm, chain)
        if reason is not None:
            declines.append(
                RewriteEvent(
                    phase="structural_norms",
                    rule_name=_RMSNORM_DECLINE_RULE,
                    description=(
                        f"Declined decomposed RMSNorm rewrite at {chain.mulback_node.name}: {reason}; "
                        "graph unchanged"
                    ),
                    target_nodes=(chain.mulback_node.name,),
                )
            )
            continue
        assert dim is not None
        with gm.graph.inserting_before(terminal):
            fused = gm.graph.call_function(
                F.rms_norm,
                (chain.base_operand, (dim,), weight_operand, eps),
            )
        fused.meta.update(terminal.meta)
        carried = tuple(
            lineage
            for src in chain.internal_nodes
            if (lineage := src.meta.get("markat_lineage")) is not None
        )
        terminal.replace_all_uses_with(fused)
        disc[terminal.name] = (
            f"Decomposed RMSNorm -> fused rms_norm (normalized_shape=({dim},), eps={eps:g})"
        )
        events.append(
            RewriteEvent(
                phase="structural_norms",
                rule_name=_RMSNORM_REWRITE_RULE,
                description=(
                    f"Rewrote decomposed RMSNorm chain at {chain.mulback_node.name} -> fused "
                    f"rms_norm (normalized_shape=({dim},), eps={eps:g}, "
                    f"weight={'gamma' if weight_operand is not None else 'none'})"
                ),
                target_nodes=(fused.name,),
                carried_lineage=carried,
            )
        )
        rewrote_mulback_ids.add(id(chain.mulback_node))
        rewrote = True

    if rewrote:
        gm.graph.eliminate_dead_code()
        gm.recompile()
    return events, declines, rewrote_mulback_ids


def _try_rewrite_decomposed_rmsnorm(
    gm: fx.GraphModule,
    discoveries: dict[str, str] | None = None,
) -> tuple[list[RewriteEvent], list[RewriteEvent]]:
    events, declines, _rewrote = _try_rewrite_decomposed_rmsnorm_impl(gm, discoveries)
    return events, declines


def _find_attention_candidate_nodes(
    nodes: list[fx.Node],
) -> tuple[list[fx.Node], list[fx.Node], list[fx.Node]]:
    """Bucket one nodes snapshot into MHA / SDPA / baddbmm candidate nodes.

    MKT-1346 fused sweep: node identities only. The three specializers
    apply in their original order and re-read live module state, args, and
    users for every candidate, exactly as their standalone scans did; a
    predecessor specializer inserts only ``call_module``/SDPA nodes (never
    a new candidate for a later one), and its own scan snapshot likewise
    excluded nodes it inserted, so the candidate sets are identical.
    """
    mha_nodes: list[fx.Node] = []
    sdpa_nodes: list[fx.Node] = []
    baddbmm_nodes: list[fx.Node] = []
    for node in nodes:
        if node.op == "call_module":
            mha_nodes.append(node)
        elif node.op == "call_function":
            if node.target is F.scaled_dot_product_attention:
                sdpa_nodes.append(node)
            if "bmm" in getattr(node.target, "__name__", str(node.target)):
                baddbmm_nodes.append(node)
    return mha_nodes, sdpa_nodes, baddbmm_nodes


def attention_specialization_has_candidates(index: OpTypeIndex) -> bool:
    """True when the attention specializers could find a candidate (MKT-1354).

    Proof of the absence direction: ``_find_attention_candidate_nodes``
    buckets nodes into MHA candidates (every ``call_module`` node -- module
    types are only resolved live, so any call_module keeps the scan),
    functional-SDPA candidates (``target is F.scaled_dot_product_attention``
    exactly; the ATen SDPA overload is *not* collected there either), and
    decomposed-baddbmm candidates (``call_function`` targets whose raw name
    contains ``bmm``).  With all three buckets empty each specializer
    iterates an empty list and returns no events or discoveries.
    """
    if index.untrusted:
        return True
    if index.op_count("call_module") > 0:
        return True
    if index.target_count("call_function", F.scaled_dot_product_attention) > 0:
        return True
    return index.has_function_name_containing("bmm")


def idiom_recognition_has_candidates(index: OpTypeIndex) -> bool:
    """True when any shared idiom finder could match (MKT-1354).

    Proof of the absence direction, per finder in
    ``_recognize_idioms_with_shared_finders``: the eager-attention finder
    only starts a chain at a ``softmax`` node; the decomposed-RMSNorm
    finder only starts a chain at an inverse-RMS node -- ``rsqrt``, a
    ``reciprocal`` (of sqrt, or the operand of the mul spelling), or a
    ``div``/``truediv`` *of a sqrt node*, so a chain needs ``rsqrt``,
    ``reciprocal``, or both a division and a ``sqrt`` present; the RoPE
    slice-write finder only starts at a ``copy_`` node; the RoPE cat
    finder only starts at a ``cat`` node.  With none of those triggers
    every finder returns empty, every recognizer loop is a no-op, and the
    shared diagnostics count zero.
    """
    if index.untrusted:
        return True
    if (
        index.idiom_name_count("softmax") > 0
        or index.idiom_name_count("rsqrt") > 0
        or index.idiom_name_count("reciprocal") > 0
        or index.idiom_name_count("copy_") > 0
        or index.idiom_name_count("cat") > 0
    ):
        return True
    return bool(
        (index.idiom_name_count("div") > 0 or index.idiom_name_count("truediv") > 0)
        and index.idiom_name_count("sqrt") > 0
    )


_REPEAT_INTERLEAVE_ATEN = getattr(
    getattr(torch.ops.aten, "repeat_interleave", None), "self_int", None
)
_REPEAT_INTERLEAVE_TARGETS = tuple(
    t for t in (torch.repeat_interleave, _REPEAT_INTERLEAVE_ATEN) if t is not None
)
_EXPAND_TARGETS = tuple(
    t
    for t in (
        torch.Tensor.expand,
        getattr(getattr(torch.ops.aten, "expand", None), "default", None),
    )
    if t is not None
)
_UNSQUEEZE_TARGETS = tuple(
    t
    for t in (
        torch.unsqueeze,
        getattr(getattr(torch.ops.aten, "unsqueeze", None), "default", None),
    )
    if t is not None
)
_RESHAPE_GQA_TARGETS = tuple(
    t
    for t in (
        torch.reshape,
        getattr(getattr(torch.ops.aten, "reshape", None), "default", None),
        getattr(getattr(torch.ops.aten, "view", None), "default", None),
    )
    if t is not None
)
_SDPA_GQA_TARGETS = tuple(
    t
    for t in (
        F.scaled_dot_product_attention,
        getattr(getattr(torch.ops.aten, "scaled_dot_product_attention", None), "default", None),
    )
    if t is not None
)


def _unwrap_gqa_head_replication(
    node: fx.Node,
    expected_b: int,
    expected_h_q: int,
    expected_s_kv: int,
    expected_d: int,
) -> tuple[fx.Node, int, tuple[fx.Node, ...]] | None:
    """Unwrap a single-user GQA head-replication chain on K/V back to ``(B, H_kv, S_kv, D)``.

    Supports:
    - ``repeat_interleave(n_rep, dim=1)`` (or ``dim=-3`` on 4D)
    - ``unsqueeze(2) -> expand(B, H_kv, n_rep, S_kv, D) -> reshape(B, H_q, S_kv, D)``
    """
    if len(node.users) != 1:
        return None

    # Pattern 1: repeat_interleave(src, n_rep, dim=1)
    if (
        (node.op == "call_method" and node.target == "repeat_interleave")
        or (node.op == "call_function" and node.target in _REPEAT_INTERLEAVE_TARGETS)
    ):
        if len(node.args) < 2 or len(node.args) > 3 or not isinstance(node.args[0], fx.Node):
            return None
        if set(node.kwargs) - {"dim", "output_size"} or (
            len(node.args) == 3 and "dim" in node.kwargs
        ):
            return None
        if node.kwargs.get("output_size") is not None:
            return None
        repeats = node.args[1]
        dim = node.args[2] if len(node.args) == 3 else node.kwargs.get("dim")
        if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 2:
            return None
        if isinstance(dim, bool) or not isinstance(dim, int) or dim not in (1, -3):
            return None
        src = node.args[0]
        src_shape = concrete_shape(extract_node_shape_dtype(src)[0])
        if (
            src_shape is None
            or len(src_shape) != 4
            or src_shape[0] != expected_b
            or src_shape[2] != expected_s_kv
            or src_shape[3] != expected_d
            or src_shape[1] < 1
            or src_shape[1] * repeats != expected_h_q
        ):
            return None
        return (src, src_shape[1], (node,))

    # Pattern 2: unsqueeze(2) -> expand(B, H_kv, n_rep, S_kv, D) -> reshape(B, H_q, S_kv, D)
    is_reshape = (node.op == "call_method" and node.target in ("reshape", "view")) or (
        node.op == "call_function" and node.target in _RESHAPE_GQA_TARGETS
    )
    if is_reshape and node.args and isinstance(node.args[0], fx.Node):
        exp_node = node.args[0]
        is_expand = (exp_node.op == "call_method" and exp_node.target == "expand") or (
            exp_node.op == "call_function" and exp_node.target in _EXPAND_TARGETS
        )
        if not is_expand or len(exp_node.users) != 1 or not exp_node.args:
            return None
        exp_shape = concrete_shape(extract_node_shape_dtype(exp_node)[0])
        unsq_node = exp_node.args[0]
        if not isinstance(unsq_node, fx.Node) or len(unsq_node.users) != 1:
            return None
        is_unsq = (unsq_node.op == "call_method" and unsq_node.target == "unsqueeze") or (
            unsq_node.op == "call_function" and unsq_node.target in _UNSQUEEZE_TARGETS
        )
        if not is_unsq or len(unsq_node.args) != 2 or not isinstance(unsq_node.args[0], fx.Node):
            return None
        unsq_dim = unsq_node.args[1]
        if isinstance(unsq_dim, bool) or not isinstance(unsq_dim, int) or unsq_dim not in (2, -3):
            return None
        src = unsq_node.args[0]
        src_shape = concrete_shape(extract_node_shape_dtype(src)[0])
        if (
            src_shape is None
            or len(src_shape) != 4
            or exp_shape is None
            or len(exp_shape) != 5
            or src_shape[0] != expected_b
            or src_shape[2] != expected_s_kv
            or src_shape[3] != expected_d
            or src_shape[1] < 1
        ):
            return None
        h_kv = src_shape[1]
        if (
            exp_shape[0] != expected_b
            or exp_shape[1] != h_kv
            or exp_shape[3] != expected_s_kv
            or exp_shape[4] != expected_d
            or exp_shape[2] < 2
            or h_kv * exp_shape[2] != expected_h_q
        ):
            return None
        return (src, h_kv, (node, exp_node, unsq_node))

    return None


def elide_gqa_repeat_interleave(
    gm: fx.GraphModule,
    *,
    skip_rewrites: set[str] | None = None,
    candidate_nodes: list[fx.Node] | None = None,
) -> list[RewriteEvent]:
    """Elide redundant K/V GQA replication into ``F.scaled_dot_product_attention(..., enable_gqa=True)``."""
    events: list[RewriteEvent] = []
    nodes = list(candidate_nodes) if candidate_nodes is not None else list(gm.graph.nodes)
    elided_any = False

    for sdpa_node in nodes:
        if sdpa_node.op != "call_function" or sdpa_node.target not in _SDPA_GQA_TARGETS:
            continue
        if len(sdpa_node.args) < 3:
            continue
        q_node, k_node, v_node = sdpa_node.args[0], sdpa_node.args[1], sdpa_node.args[2]
        if not all(isinstance(n, fx.Node) for n in (q_node, k_node, v_node)):
            continue
        if sdpa_node.kwargs.get("enable_gqa", False) or (
            len(sdpa_node.args) > 7 and bool(sdpa_node.args[7])
        ):
            continue

        q_shape_raw, q_dtype = extract_node_shape_dtype(q_node)
        k_shape_raw, _ = extract_node_shape_dtype(k_node)
        v_shape_raw, _ = extract_node_shape_dtype(v_node)
        q_shape = concrete_shape(q_shape_raw)
        k_shape = concrete_shape(k_shape_raw)
        v_shape = concrete_shape(v_shape_raw)
        if (
            q_shape is None
            or k_shape is None
            or v_shape is None
            or len(q_shape) != 4
            or len(k_shape) != 4
            or len(v_shape) != 4
        ):
            continue
        bsz, h_q, _s_q, head_dim = q_shape
        s_kv = k_shape[2]
        if (
            k_shape != (bsz, h_q, s_kv, head_dim)
            or v_shape != (bsz, h_q, s_kv, head_dim)
            or any(d <= 0 for d in (bsz, h_q, s_kv, head_dim))
        ):
            continue

        k_info = _unwrap_gqa_head_replication(k_node, bsz, h_q, s_kv, head_dim)
        v_info = _unwrap_gqa_head_replication(v_node, bsz, h_q, s_kv, head_dim)
        if k_info is None or v_info is None:
            continue
        k_src, h_kv_k, k_dead = k_info
        v_src, h_kv_v, v_dead = v_info
        if h_kv_k != h_kv_v or h_q % h_kv_k != 0 or h_kv_k >= h_q:
            continue

        _, k_dtype = extract_node_shape_dtype(k_src)
        _, v_dtype = extract_node_shape_dtype(v_src)
        if not isinstance(q_dtype, torch.dtype) or k_dtype != q_dtype or v_dtype != q_dtype:
            continue

        key = next_rewrite_key(gm, "structural_attention", "gqa_repeat_interleave_elision")
        if skip_rewrites and key in skip_rewrites:
            continue

        new_args = list(sdpa_node.args)
        new_args[1] = k_src
        new_args[2] = v_src
        sdpa_node.args = tuple(new_args)
        new_kwargs = dict(sdpa_node.kwargs)
        new_kwargs["enable_gqa"] = True
        sdpa_node.kwargs = new_kwargs
        sdpa_node.target = F.scaled_dot_product_attention

        for dead in (*k_dead, *v_dead):
            if not dead.users:
                gm.graph.erase_node(dead)

        elided_any = True
        events.append(
            RewriteEvent(
                phase="structural_attention",
                rule_name="gqa_repeat_interleave_elision",
                description=(
                    f"Elided GQA K/V head replication ({h_kv_k}->{h_q} heads) into "
                    f"native enable_gqa=True on {sdpa_node.name!r}"
                ),
                rewrite_id=key,
                target_nodes=(sdpa_node.name, k_node.name, v_node.name),
            )
        )

    if elided_any:
        gm.graph.eliminate_dead_code()
        gm.graph.lint()
        gm.recompile()
    return events


def _specialize_attention_candidates(
    gm: fx.GraphModule,
    config: StructuralConfig,
    observed_masks: dict[str, torch.Tensor] | None,
    discoveries: dict[str, str],
    *,
    skip_rewrites: set[str] | None = None,
) -> list[RewriteEvent]:
    """Run MHA, functional-SDPA, GQA repeat_interleave elision, and decomposed-baddbmm specialization."""
    mha_nodes, sdpa_nodes, baddbmm_nodes = _find_attention_candidate_nodes(
        list(gm.graph.nodes)
    )
    events: list[RewriteEvent] = []
    events.extend(
        _try_specialize_mha(gm, config, observed_masks, discoveries, candidate_nodes=mha_nodes)
    )
    events.extend(
        _try_specialize_functional_sdpa(
            gm, config, observed_masks, discoveries, candidate_nodes=sdpa_nodes
        )
    )
    events.extend(
        elide_gqa_repeat_interleave(
            gm, skip_rewrites=skip_rewrites, candidate_nodes=sdpa_nodes
        )
    )
    events.extend(
        _try_specialize_decomposed_baddbmm_attention(
            gm, config, observed_masks, discoveries, candidate_nodes=baddbmm_nodes
        )
    )
    return events


class _IdiomRecognitionOutcome(NamedTuple):
    """One fused idiom-recognition pass's events, grouped for the callers'
    original assembly orders (MKT-1346)."""

    eager_events: list[RewriteEvent]
    eager_declines: list[RewriteEvent]
    rms_events: list[RewriteEvent]
    rms_declines: list[RewriteEvent]
    rope_events: list[RewriteEvent]
    rope_declines: list[RewriteEvent]
    chunk_events: list[RewriteEvent]
    chunk_declines: list[RewriteEvent]
    diagnostic_events: list[RewriteEvent]


def _recognize_idioms_with_shared_finders(
    gm: fx.GraphModule,
    discoveries: dict[str, str] | None = None,
) -> _IdiomRecognitionOutcome:
    """Run the four idiom recognizers and diagnostics over shared finders.

    One finder sweep over a single nodes snapshot computes each idiom
    family's chains/groups/completions once; the recognizers then apply in
    their original order (eager SDPA, RMSNorm, RoPE slice-writes, RoPE
    chunk-cat), each evaluating its gates live at its turn and skipping
    results an earlier recognizer erased or rewired away from (see the
    ``_reresolve_*``/``_rebuild_*`` helpers). Diagnostics run last, from
    the same results minus rewrote chains, so rewritten idioms go silent
    and declined ones keep their diagnostic -- the pre-fusion placement
    contract. Each finder used to run twice (recognizer, then diagnostics)
    over eight sequential graph snapshots; now each runs once over one.
    The snapshot's position index is built here once and handed to the
    slice-write recognizer with the snapshot itself (MKT-1363), so the
    fused sweep materializes the ordered node list exactly once; that
    recognizer interpolates positions for consumers an earlier recognizer
    inserted, preserving its live-order comparisons.
    """
    disc = discoveries if discoveries is not None else {}
    nodes = list(gm.graph.nodes)
    positions = {id(node): index for index, node in enumerate(nodes)}
    eager_chains = _find_eager_attention_chains(nodes)
    rms_chains = _find_decomposed_rmsnorm_chains(nodes)
    rope_groups = _find_rope_slice_write_groups(nodes)
    rope_completions = _find_rope_cat_completions(nodes)

    eager_events, eager_declines, rewrote_eager = _try_rewrite_eager_attention_to_sdpa_impl(
        gm, disc, chains=eager_chains
    )
    eager_events.extend(_try_rewrite_manual_and_baddbmm_sdpa(gm, disc))
    rms_events, rms_declines, rewrote_rms = _try_rewrite_decomposed_rmsnorm_impl(
        gm, disc, chains=rms_chains
    )
    rope_events, rope_declines, rewrote_rope = _try_rewrite_rope_slice_writes_impl(
        gm, disc, groups=rope_groups, nodes=nodes, positions=positions
    )
    chunk_events, chunk_declines, rewrote_chunk = _try_rewrite_rope_chunk_cat_impl(
        gm, disc, completions=rope_completions
    )

    shared = _SharedIdiomResults(
        eager_chains=eager_chains,
        rms_chains=rms_chains,
        rope_groups=rope_groups,
        rope_completions=rope_completions,
        rewrote_eager_av_ids=frozenset(rewrote_eager),
        rewrote_rms_mulback_ids=frozenset(rewrote_rms),
        rewrote_rope_base_ids=frozenset(rewrote_rope),
        rewrote_chunk_add_ids=frozenset(rewrote_chunk),
    )
    diagnostic_events = _diagnose_unlowered_idioms(gm, shared=shared)
    return _IdiomRecognitionOutcome(
        eager_events=eager_events,
        eager_declines=eager_declines,
        rms_events=rms_events,
        rms_declines=rms_declines,
        rope_events=rope_events,
        rope_declines=rope_declines,
        chunk_events=chunk_events,
        chunk_declines=chunk_declines,
        diagnostic_events=diagnostic_events,
    )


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
    diagnostic_events: list[RewriteEvent] = []

    if config.specialize_attention:
        # Fold constants first so inline mask builders like `torch.triu(torch.full(...))` become static buffers!
        from markat.passes.folding import fold_constants

        events.extend(fold_constants(gm))
        events.extend(_specialize_attention_candidates(gm, config, observed_masks, disc))
        # MKT-1336/1325/1329/1340 recognizers (eager SDPA, RMSNorm, RoPE
        # slice-writes, RoPE chunk-cat) run over finder results computed
        # once (MKT-1346), after the attention specializers above and before
        # diagnostics so rewritten idioms go silent. Declines ride with the
        # diagnostics (they rewrote nothing, so they must not trigger the
        # cleanup below by themselves); whatever the recognizers left
        # behind that matches a known unlowered idiom gets one diagnostic
        # event per idiom, kept out of `events` for the same reason.
        outcome = _recognize_idioms_with_shared_finders(gm, disc)
        events.extend(outcome.eager_events)
        events.extend(outcome.rms_events)
        events.extend(outcome.rope_events)
        events.extend(outcome.chunk_events)
        diagnostic_events = [
            *outcome.eager_declines,
            *outcome.rms_declines,
            *outcome.rope_declines,
            *outcome.chunk_declines,
            *outcome.diagnostic_events,
        ]

    events.extend(_try_specialize_structured_weights(gm, config, disc))

    if events:
        gm.graph.eliminate_dead_code()
        _cleanup_unused_submodules_and_buffers(gm)
        gm.graph.lint()
        gm.recompile()
    return [*events, *diagnostic_events]
