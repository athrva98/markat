# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Analyze static or runtime attention masks for causal and block-sparse structure."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from typing import Literal

import torch


class MaskKind(str, Enum):
    """Classified structural regime of an attention mask."""

    UNMASKED = "unmasked"
    CAUSAL = "causal"
    BLOCK_SPARSE = "block_sparse"
    DENSE_MASKED = "dense_masked"


@dataclass
class AttentionMaskAnalysis:
    """Result of inspecting a 2D/3D/4D attention mask tensor."""

    kind: MaskKind
    seq_q: int
    seq_kv: int
    block_q: int
    block_kv: int
    block_sparsity: float
    element_sparsity: float
    is_pure_full_blocks: bool = False
    kv_block_indices: torch.Tensor | None = None  # [N_q, K_max] int64
    active_counts: torch.Tensor | None = None     # [N_q] int64
    local_additive_mask: torch.Tensor | None = None  # [1, 1, N_q, B_q, K_max * B_kv] float32


def normalize_to_keep_bool_and_additive(
    mask: torch.Tensor,
    source: Literal["mha", "sdpa"] = "mha",
    masked_threshold: float = -1e4,
) -> tuple[torch.Tensor, torch.Tensor, bool]:
    """Return `(keep_bool [Sq, Skv], additive_float [Sq, Skv], has_soft_biases)`.

    Conventions handled:
    - `source == 'mha'` (`nn.MultiheadAttention`):
      bool `True` -> MASKED OUT (`keep=False`); float `< -1e4` -> MASKED OUT.
    - `source == 'sdpa'` (`F.scaled_dot_product_attention`):
      bool `True` -> KEEP (`keep=True`); float `< -1e4` -> MASKED OUT.
    """
    m = mask.detach().cpu()
    # Collapse leading singleton batch/head dimensions if uniform across batch/heads
    while m.ndim > 2:
        if m.shape[0] == 1:
            m = m.squeeze(0)
        else:
            # Check if all slices along leading dim are identical
            first = m[0]
            if torch.equal(m, first.unsqueeze(0).expand_as(m)):
                m = first
            else:
                raise ValueError("Sample/head-varying 3D/4D mask cannot be collapsed to 2D static schedule")

    if m.ndim != 2:
        raise ValueError(f"Expected 2D reducible mask, got shape {tuple(mask.shape)}")

    if m.dtype == torch.bool:
        keep = ~m if source == "mha" else m.clone()
        additive = torch.zeros(m.shape, dtype=torch.float32)
        additive.masked_fill_(~keep, float("-inf"))
        return keep, additive, False

    mf = m.float()
    keep = mf > masked_threshold
    # Check whether unmasked entries are strictly ~0.0 or carry non-zero relative position biases (e.g. ALiBi)
    kept_vals = mf[keep]
    has_soft_biases = bool(kept_vals.numel() > 0 and kept_vals.abs().max().item() > 1e-5)
    additive = torch.where(keep, mf, torch.full_like(mf, float("-inf")))
    return keep, additive, has_soft_biases


def _choose_tile_size(seq_len: int, requested: int) -> int:
    """Pick an effective tile size dividing or fitting `seq_len` cleanly."""
    if seq_len <= requested:
        # Try smaller tile sizes so moderate sequences (e.g., S=64 or 128) still expose block sparsity
        for cand in (32, 16, 8, 4):
            if cand < seq_len and seq_len % cand == 0:
                return cand
        return max(min(requested, seq_len), 1)
    if seq_len % requested == 0:
        return requested
    for cand in (64, 32, 16, 8):
        if cand <= requested and seq_len % cand == 0:
            return cand
    return requested


def analyze_attention_mask(
    mask: torch.Tensor,
    source: Literal["mha", "sdpa"] = "mha",
    block_size_q: int = 32,
    block_size_kv: int = 32,
    min_block_sparsity: float = 0.25,
) -> AttentionMaskAnalysis:
    """Classify an attention mask and build a compressed Block-CSR gather schedule if sparse."""
    keep, additive, has_soft_biases = normalize_to_keep_bool_and_additive(mask, source=source)
    seq_q, seq_kv = keep.shape
    total_elems = seq_q * seq_kv
    kept_elems = int(keep.sum().item())
    elem_sparsity = 1.0 - (kept_elems / max(total_elems, 1))

    # 1. Completely unmasked!
    if kept_elems == total_elems and not has_soft_biases:
        return AttentionMaskAnalysis(
            kind=MaskKind.UNMASKED,
            seq_q=seq_q,
            seq_kv=seq_kv,
            block_q=seq_q,
            block_kv=seq_kv,
            block_sparsity=0.0,
            element_sparsity=0.0,
            is_pure_full_blocks=True,
        )

    # 2. Exact square causal mask (lower triangular) without soft biases!
    if seq_q == seq_kv and not has_soft_biases:
        causal_ref = torch.tril(torch.ones((seq_q, seq_kv), dtype=torch.bool))
        if torch.equal(keep, causal_ref):
            return AttentionMaskAnalysis(
                kind=MaskKind.CAUSAL,
                seq_q=seq_q,
                seq_kv=seq_kv,
                block_q=block_size_q,
                block_kv=block_size_kv,
                block_sparsity=max(0.0, 0.5 - 1.0 / max(seq_q, 1)),
                element_sparsity=elem_sparsity,
            )

    # 3. Tile into (bq, bkv) blocks and check block-level sparsity
    bq = _choose_tile_size(seq_q, block_size_q)
    bkv = _choose_tile_size(seq_kv, block_size_kv)
    nq = math.ceil(seq_q / bq)
    nkv = math.ceil(seq_kv / bkv)
    pad_q = nq * bq - seq_q
    pad_kv = nkv * bkv - seq_kv

    if pad_q > 0 or pad_kv > 0:
        keep_pad = torch.zeros((nq * bq, nkv * bkv), dtype=torch.bool)
        keep_pad[:seq_q, :seq_kv] = keep
        add_pad = torch.full((nq * bq, nkv * bkv), float("-inf"), dtype=torch.float32)
        add_pad[:seq_q, :seq_kv] = additive
    else:
        keep_pad = keep
        add_pad = additive

    # [nq, bq, nkv, bkv] -> [nq, nkv, bq, bkv]
    tiles_keep = keep_pad.view(nq, bq, nkv, bkv).permute(0, 2, 1, 3)
    tiles_add = add_pad.view(nq, bq, nkv, bkv).permute(0, 2, 1, 3)

    block_any = tiles_keep.any(dim=(-1, -2))  # [nq, nkv]
    block_all = tiles_keep.all(dim=(-1, -2))  # [nq, nkv]

    active_per_q = block_any.sum(dim=-1)  # [nq]
    k_max = int(active_per_q.max().item()) if nq > 0 else 0

    # Effective compute ratio of gathered block-sparse vs dense relies on k_max / nkv!
    effective_block_sparsity = 1.0 - (k_max / max(nkv, 1))

    if k_max == 0 or effective_block_sparsity < min_block_sparsity:
        return AttentionMaskAnalysis(
            kind=MaskKind.DENSE_MASKED,
            seq_q=seq_q,
            seq_kv=seq_kv,
            block_q=bq,
            block_kv=bkv,
            block_sparsity=effective_block_sparsity,
            element_sparsity=elem_sparsity,
        )

    # Build gathered Block-CSR schedule:
    # kv_block_indices: [nq, k_max]
    # local_additive_mask: [1, 1, nq, bq, k_max * bkv]
    kv_indices = torch.zeros((nq, k_max), dtype=torch.long)
    local_mask = torch.full((nq, bq, k_max * bkv), float("-inf"), dtype=torch.float32)

    all_active_full = (
        not has_soft_biases
        and pad_q == 0
        and pad_kv == 0
        and bool((active_per_q == k_max).all().item())
    )

    for qi in range(nq):
        act_cols = torch.nonzero(block_any[qi], as_tuple=False).squeeze(-1)
        num_act = int(act_cols.numel())
        if num_act > 0:
            kv_indices[qi, :num_act] = act_cols
            for slot in range(num_act):
                col_j = int(act_cols[slot].item())
                if not bool(block_all[qi, col_j].item()):
                    all_active_full = False
                local_mask[qi, :, slot * bkv : (slot + 1) * bkv] = tiles_add[qi, col_j]
        else:
            all_active_full = False

    return AttentionMaskAnalysis(
        kind=MaskKind.BLOCK_SPARSE,
        seq_q=seq_q,
        seq_kv=seq_kv,
        block_q=bq,
        block_kv=bkv,
        block_sparsity=effective_block_sparsity,
        element_sparsity=elem_sparsity,
        is_pure_full_blocks=all_active_full,
        kv_block_indices=kv_indices,
        active_counts=active_per_q.to(torch.long),
        local_additive_mask=None if all_active_full else local_mask.unsqueeze(0).unsqueeze(0).contiguous(),
    )
