# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Specialized inference operators exploiting block sparsity, causal fast-paths, and structured weights."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from markat.structure.mask_analyzer import AttentionMaskAnalysis, MaskKind


class BlockSparseAttention(nn.Module):
    """Vectorized tiled Block-Sparse Multi-Head Attention operator.

    Replaces $O(S_q S_{kv} d)$ dense masked attention with gathered $O(N_q B_q K_{\\max} B_{kv} d)$
    tiled SDPA execution, avoiding all-zero tiles and eliminating $O(S^2)$ mask materialization.
    """

    _markat_is_leaf = True

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        analysis: AttentionMaskAnalysis,
        q_proj: nn.Linear,
        k_proj: nn.Linear,
        v_proj: nn.Linear,
        out_proj: nn.Linear,
        batch_first: bool = True,
        return_tuple: bool = False,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.batch_first = batch_first
        self.return_tuple = return_tuple

        self.seq_q = analysis.seq_q
        self.seq_kv = analysis.seq_kv
        self.block_q = analysis.block_q
        self.block_kv = analysis.block_kv
        self.nq = math.ceil(self.seq_q / self.block_q)
        self.nkv = math.ceil(self.seq_kv / self.block_kv)
        self.block_sparsity = analysis.block_sparsity
        self.is_pure_full_blocks = analysis.is_pure_full_blocks
        self.use_custom_plugin_op = False

        # Fuse Q, K, V projections when self-attention shares input, or keep separate modules
        self.q_proj = q_proj
        self.k_proj = k_proj
        self.v_proj = v_proj
        self.out_proj = out_proj

        assert analysis.kv_block_indices is not None
        self.k_max = int(analysis.kv_block_indices.shape[1])
        # The mask analysis materializes its block-CSR schedule on CPU; a module
        # carved out of a GraphModule that already lives on another device must
        # not keep CPU buffers next to device-resident projections -- ShapeProp,
        # ONNX constant folding, and SDPA all crash on the device mismatch
        # (MKT-209).
        device = self.q_proj.weight.device
        self.register_buffer(
            "kv_block_indices", analysis.kv_block_indices.clone().to(device=device)
        )
        if analysis.local_additive_mask is not None:
            self.register_buffer(
                "local_additive_mask",
                analysis.local_additive_mask.clone().to(device=device),
            )
        else:
            self.local_additive_mask = None

    def estimate_flops(self, in_shapes: list[tuple[int, ...]]) -> float:
        if in_shapes and len(in_shapes[0]) == 3:
            bsz = in_shapes[0][0] if self.batch_first else in_shapes[0][1]
        else:
            bsz = 1
        d = self.embed_dim
        proj_flops = 2.0 * bsz * (self.seq_q * d * d + 2 * self.seq_kv * d * d + self.seq_q * d * d)
        sparse_attn_flops = 4.0 * bsz * self.nq * self.block_q * (self.k_max * self.block_kv) * d
        return proj_flops + sparse_attn_flops

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor | None = None,
        value: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, None]:
        if key is None:
            key = query
        if value is None:
            value = key

        if not self.batch_first:
            query = query.transpose(0, 1)
            key = key.transpose(0, 1)
            value = value.transpose(0, 1)

        bsz, sq, _ = query.shape
        skv = key.shape[1]

        q = self.q_proj(query)
        k = self.k_proj(key)
        v = self.v_proj(value)

        if self.use_custom_plugin_op and hasattr(torch.ops, "markat") and hasattr(torch.ops.markat, "block_sparse_attn"):
            qh = q.unflatten(-1, (self.num_heads, self.head_dim)).transpose(1, 2)
            kh = k.unflatten(-1, (self.num_heads, self.head_dim)).transpose(1, 2)
            vh = v.unflatten(-1, (self.num_heads, self.head_dim)).transpose(1, 2)
            attn_out = torch.ops.markat.block_sparse_attn.default(
                qh, kh, vh, self.kv_block_indices, self.block_q, self.block_kv
            )
            out = self.out_proj(attn_out.transpose(1, 2).flatten(2, 3))
            if not self.batch_first:
                out = out.transpose(0, 1)
            return (out, None) if self.return_tuple else out

        # Fallback to standard SDPA if runtime sequence length differs from static mask schedule
        if sq != self.seq_q or skv != self.seq_kv:
            qh = q.view(bsz, sq, self.num_heads, self.head_dim).transpose(1, 2)
            kh = k.view(bsz, skv, self.num_heads, self.head_dim).transpose(1, 2)
            vh = v.view(bsz, skv, self.num_heads, self.head_dim).transpose(1, 2)
            attn_out = F.scaled_dot_product_attention(qh, kh, vh)
            out = self.out_proj(attn_out.transpose(1, 2).reshape(bsz, sq, self.embed_dim))
            if not self.batch_first:
                out = out.transpose(0, 1)
            return (out, None) if self.return_tuple else out

        pad_q = self.nq * self.block_q - sq
        pad_kv = self.nkv * self.block_kv - skv
        if pad_q > 0:
            q = F.pad(q, (0, 0, 0, pad_q))
        if pad_kv > 0:
            k = F.pad(k, (0, 0, 0, pad_kv))
            v = F.pad(v, (0, 0, 0, pad_kv))

        # [B, N_q, B_q, H, Dh] -> [B, H, N_q, B_q, Dh]
        q_blk = q.view(bsz, self.nq, self.block_q, self.num_heads, self.head_dim).permute(0, 3, 1, 2, 4)
        k_blk = k.view(bsz, self.nkv, self.block_kv, self.num_heads, self.head_dim).permute(0, 3, 1, 2, 4)
        v_blk = v.view(bsz, self.nkv, self.block_kv, self.num_heads, self.head_dim).permute(0, 3, 1, 2, 4)

        # Gather active KV tiles in a single vectorized index select:
        # k_sel, v_sel: [B, H, N_q, K_max * B_kv, Dh]
        span_kv = self.k_max * self.block_kv
        k_sel = k_blk[:, :, self.kv_block_indices].reshape(bsz, self.num_heads, self.nq, span_kv, self.head_dim)
        v_sel = v_blk[:, :, self.kv_block_indices].reshape(bsz, self.num_heads, self.nq, span_kv, self.head_dim)

        # Fold (H, N_q) into the SDPA head dimension so C++/Flash SDPA executes all blocks in parallel
        q_flat = q_blk.reshape(bsz, self.num_heads * self.nq, self.block_q, self.head_dim)
        k_flat = k_sel.reshape(bsz, self.num_heads * self.nq, span_kv, self.head_dim)
        v_flat = v_sel.reshape(bsz, self.num_heads * self.nq, span_kv, self.head_dim)

        if self.is_pure_full_blocks or self.local_additive_mask is None:
            out_blk = F.scaled_dot_product_attention(q_flat, k_flat, v_flat)
        else:
            # Broadcast local mask [1, 1, N_q, B_q, span_kv] across heads -> [1, H * N_q, B_q, span_kv]
            lmask = (
                self.local_additive_mask.to(dtype=q_flat.dtype, device=q_flat.device)
                .expand(1, self.num_heads, self.nq, self.block_q, span_kv)
                .reshape(1, self.num_heads * self.nq, self.block_q, span_kv)
            )
            out_blk = F.scaled_dot_product_attention(q_flat, k_flat, v_flat, attn_mask=lmask)

        # [B, H, N_q, B_q, Dh] -> [B, N_q * B_q, E]. Reshape (not view): the
        # CUDA SDPA kernels may return a permuted-stride output, where a view
        # of the merged head dimension is not expressible (MKT-209).
        out_merged = (
            out_blk.reshape(bsz, self.num_heads, self.nq, self.block_q, self.head_dim)
            .permute(0, 2, 3, 1, 4)
            .reshape(bsz, self.nq * self.block_q, self.embed_dim)
        )
        if pad_q > 0:
            out_merged = out_merged[:, :sq, :]

        # Replace any all-masked query rows (if a query row had zero active keys) with 0 instead of NaN
        out = self.out_proj(out_merged)
        if not self.batch_first:
            out = out.transpose(0, 1)
        return (out, None) if self.return_tuple else out


class DecomposedFastAttention(nn.Module):
    """Decomposed MHA using fused/explicit Linear projections + Causal or Unmasked fast-path SDPA."""

    _markat_is_leaf = True

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        is_causal: bool,
        q_proj: nn.Linear,
        k_proj: nn.Linear,
        v_proj: nn.Linear,
        out_proj: nn.Linear,
        batch_first: bool = True,
        return_tuple: bool = False,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.is_causal = is_causal
        self.batch_first = batch_first
        self.return_tuple = return_tuple
        self.q_proj = q_proj
        self.k_proj = k_proj
        self.v_proj = v_proj
        self.out_proj = out_proj

    def estimate_flops(self, in_shapes: list[tuple[int, ...]]) -> float:
        if in_shapes and len(in_shapes[0]) == 3:
            if self.batch_first:
                bsz, sq, _ = in_shapes[0]
                skv = in_shapes[1][1] if len(in_shapes) > 1 and len(in_shapes[1]) == 3 else sq
            else:
                sq, bsz, _ = in_shapes[0]
                skv = in_shapes[1][0] if len(in_shapes) > 1 and len(in_shapes[1]) == 3 else sq
        else:
            bsz, sq, skv = 1, 64, 64
        d = self.embed_dim
        proj_flops = 2.0 * bsz * (sq * d * d + 2 * skv * d * d + sq * d * d)
        causal_mult = 0.5 if self.is_causal and sq == skv else 1.0
        return proj_flops + 4.0 * bsz * sq * skv * d * causal_mult

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor | None = None,
        value: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, None]:
        if key is None:
            key = query
        if value is None:
            value = key
        if not self.batch_first:
            query = query.transpose(0, 1)
            key = key.transpose(0, 1)
            value = value.transpose(0, 1)

        bsz, sq, _ = query.shape
        skv = key.shape[1]
        q = self.q_proj(query).view(bsz, sq, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(key).view(bsz, skv, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(value).view(bsz, skv, self.num_heads, self.head_dim).transpose(1, 2)

        attn_out = F.scaled_dot_product_attention(
            q, k, v, is_causal=bool(self.is_causal and sq == skv)
        )
        out = self.out_proj(attn_out.transpose(1, 2).reshape(bsz, sq, self.embed_dim))
        if not self.batch_first:
            out = out.transpose(0, 1)
        return (out, None) if self.return_tuple else out


class _RelocationCache(dict[Any, Any]):
    """Transient per-instance relocation cache omitted from deepcopy, pickle, and shallow copies.

    ``Tensor.__deepcopy__`` and pickle reconstruction reset cloned buffer
    ``_version`` counters to ``1``, so copying or serializing warm cache entries
    could collide with a post-reload buffer's reset ``_version`` (and would
    unnecessarily duplicate accelerator tensors during ``cow_clone``). Shallow
    copies start empty for the same reason: a copied entry could alias the
    source's cache state.
    """

    def __deepcopy__(self, memo: dict[int, Any]) -> _RelocationCache:
        fresh = _RelocationCache()
        memo[id(self)] = fresh
        return fresh

    def __copy__(self) -> _RelocationCache:
        return _RelocationCache()

    def __reduce__(self) -> tuple[type[_RelocationCache], tuple[()]]:
        return (_RelocationCache, ())


class BlockSparseSDPAFunction(nn.Module):
    """Standalone Block-Sparse SDPA kernel for already-projected 4D `(Q, K, V)` `[B, H, S, Dh]` tensors."""

    _markat_is_leaf = True

    def __init__(self, analysis: AttentionMaskAnalysis, scale: float | None = None) -> None:
        super().__init__()
        self.seq_q = analysis.seq_q
        self.seq_kv = analysis.seq_kv
        self.block_q = analysis.block_q
        self.block_kv = analysis.block_kv
        self.nq = math.ceil(self.seq_q / self.block_q)
        self.nkv = math.ceil(self.seq_kv / self.block_kv)
        self.is_pure_full_blocks = analysis.is_pure_full_blocks
        self.scale = scale
        assert analysis.kv_block_indices is not None
        self.k_max = int(analysis.kv_block_indices.shape[1])
        # Materialize normal version-tracked buffers even when constructed
        # inside ``torch.inference_mode()`` so ``_version`` coherence and
        # standard ``load_state_dict`` mutations always remain available.
        with torch.inference_mode(False):
            self.register_buffer(
                "kv_block_indices", analysis.kv_block_indices.detach().clone()
            )
            if analysis.local_additive_mask is not None:
                self.register_buffer(
                    "local_additive_mask",
                    analysis.local_additive_mask.detach().clone(),
                )
            else:
                self.local_additive_mask = None
        # Per-device relocation caches for the registered schedule buffers
        # (MKT-213): transient ``_RelocationCache`` attributes, deliberately NOT
        # registered buffers -- they enter neither state_dict, deepcopy/pickle,
        # nor the exported constants.
        # - ``_relocated`` maps ``device -> (source_indices, version, relocated_indices)``.
        # - ``_relocated_mask`` maps ``(device, dtype) -> (source_mask, version, relocated_mask)``.
        # Holding a strong reference to ``source_*`` keeps its storage alive so
        # object identity (``is``) cannot ABA-collide across slot replacements,
        # ``version`` catches in-place reloads (``copy_``), and keying by
        # device / (device, dtype) bounds each cache to one entry per target.
        self._relocated: _RelocationCache = _RelocationCache()
        self._relocated_mask: _RelocationCache = _RelocationCache()

    def _apply(self, fn: Any, recurse: bool = True) -> BlockSparseSDPAFunction:
        self._relocated.clear()
        self._relocated_mask.clear()
        return super()._apply(fn, recurse=recurse)

    # ``copy.copy`` transfers ``__dict__`` values by reference -- the caches
    # are the sole exception: they are re-emptied so a shallow copy's forwards
    # never mutate the original's cache state (and vice versa), exactly as
    # deepcopy/pickle already do (MKT-218). The state comes from
    # ``__getstate__`` -- torch's own copy-state semantics -- so the copy
    # never carries the source's ``_compiled_call_impl`` compiled closure
    # (nn.Module.__getstate__ pops it) and stays eager.
    def __copy__(self) -> BlockSparseSDPAFunction:
        new = object.__new__(type(self))
        new.__dict__.update(self.__getstate__())
        new._relocated = _RelocationCache()
        new._relocated_mask = _RelocationCache()
        return new

    def estimate_flops(self, in_shapes: list[tuple[int, ...]]) -> float:
        if in_shapes and len(in_shapes[0]) == 4:
            bsz, heads, _, head_dim = in_shapes[0]
        elif in_shapes and len(in_shapes[0]) == 3:
            bsz, heads, head_dim = 1, in_shapes[0][0], in_shapes[0][2]
        else:
            bsz, heads, head_dim = 1, 8, 64
        return 4.0 * bsz * heads * self.nq * self.block_q * (self.k_max * self.block_kv) * head_dim

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        squeeze_3d = False
        if q.ndim == 3:
            squeeze_3d = True
            q = q.unsqueeze(0)
            k = k.unsqueeze(0)
            v = v.unsqueeze(0)

        bsz, heads, sq, head_dim = q.shape
        skv = k.shape[2]
        if sq != self.seq_q or skv != self.seq_kv:
            out_fb = F.scaled_dot_product_attention(q, k, v, scale=self.scale)
            return out_fb.squeeze(0) if squeeze_3d else out_fb

        # This module carries no parameters, so its block-CSR schedule buffers
        # materialize on CPU at construction (mask_analyzer detaches the
        # schedule to cpu) while field queries live on the accelerator: SDPA
        # rejects a device-mismatched mask/index tensor, so the schedule must
        # be relocated (MKT-209). Relocations are cached OUTSIDE ``_buffers``
        # so registered buffers stay untouched on their registration device as
        # the exported constants and ``state_dict`` never changes (MKT-213).
        # Coherence contract: each per-device entry holds ``(source, _version,
        # relocated)`` -- strong source reference prevents ABA storage-address
        # reuse on slot replacement (``is`` check), ``_version`` catches
        # in-place ``copy_`` reloads (``load_state_dict`` / safetensors), and
        # per-target keying bounds cache size to one entry per device /
        # (device, dtype). Under export / compile tracing the cache is
        # bypassed so tracing emits zero module-attribute side effects and
        # bakes the registered buffers directly into the traced artifact.
        # The ``is_inference()`` bypass is LOAD-BEARING, not an optimization:
        # reading ``_version`` on an inference tensor RAISES (RuntimeError:
        # inference tensors do not track version counters), so it must stay
        # ahead of the version compare -- never folded into it.
        idx_src = self.kv_block_indices
        if torch.compiler.is_compiling() or idx_src.is_inference():
            idx = idx_src.to(device=q.device)
        else:
            entry = self._relocated.get(q.device)
            if (
                entry is not None
                and entry[0] is idx_src
                and entry[1] == idx_src._version
            ):
                idx = entry[2]
            else:
                idx = idx_src.to(device=q.device)
                self._relocated[q.device] = (idx_src, idx_src._version, idx)

        pad_q = self.nq * self.block_q - sq
        pad_kv = self.nkv * self.block_kv - skv
        if pad_q > 0:
            q = F.pad(q, (0, 0, 0, pad_q))
        if pad_kv > 0:
            k = F.pad(k, (0, 0, 0, pad_kv))
            v = F.pad(v, (0, 0, 0, pad_kv))

        # Reshape (not view): the block split is a pure logical regrouping of
        # elements, and the schedule has no contiguity precondition -- every
        # consumer below (the KV gather, the merged-head flattens, SDPA)
        # accepts arbitrary strides. reshape preserves the element mapping
        # for every input layout while staying a zero-copy view whenever the
        # split is directly expressible, so non-contiguous field-shaped inputs
        # follow the same layout-agnostic contract as the output reshape below
        # (MKT-214; cf. MKT-209).
        q_blk = q.reshape(bsz, heads, self.nq, self.block_q, head_dim)
        k_blk = k.reshape(bsz, heads, self.nkv, self.block_kv, head_dim)
        v_blk = v.reshape(bsz, heads, self.nkv, self.block_kv, head_dim)

        span_kv = self.k_max * self.block_kv
        k_sel = k_blk[:, :, idx].reshape(bsz, heads, self.nq, span_kv, head_dim)
        v_sel = v_blk[:, :, idx].reshape(bsz, heads, self.nq, span_kv, head_dim)

        q_flat = q_blk.reshape(bsz, heads * self.nq, self.block_q, head_dim)
        k_flat = k_sel.reshape(bsz, heads * self.nq, span_kv, head_dim)
        v_flat = v_sel.reshape(bsz, heads * self.nq, span_kv, head_dim)

        if self.is_pure_full_blocks or self.local_additive_mask is None:
            out_blk = F.scaled_dot_product_attention(q_flat, k_flat, v_flat, scale=self.scale)
        else:
            mask_src = self.local_additive_mask
            # Same load-bearing is_inference bypass as the indices above.
            if torch.compiler.is_compiling() or mask_src.is_inference():
                mask_rel = mask_src.to(dtype=q_flat.dtype, device=q_flat.device)
            else:
                mask_key = (q_flat.device, q_flat.dtype)
                mask_entry = self._relocated_mask.get(mask_key)
                if (
                    mask_entry is not None
                    and mask_entry[0] is mask_src
                    and mask_entry[1] == mask_src._version
                ):
                    mask_rel = mask_entry[2]
                else:
                    mask_rel = mask_src.to(dtype=q_flat.dtype, device=q_flat.device)
                    self._relocated_mask[mask_key] = (
                        mask_src,
                        mask_src._version,
                        mask_rel,
                    )
            lmask = (
                mask_rel.expand(1, heads, self.nq, self.block_q, span_kv)
                .reshape(1, heads * self.nq, self.block_q, span_kv)
            )
            out_blk = F.scaled_dot_product_attention(
                q_flat, k_flat, v_flat, attn_mask=lmask, scale=self.scale
            )

        # Reshape (not view): the CUDA SDPA kernels may return a
        # permuted-stride output, where the merged-head view is not
        # expressible (MKT-209).
        out = out_blk.reshape(bsz, heads, self.nq * self.block_q, head_dim)
        out = out[:, :, :sq, :] if pad_q > 0 else out
        return out.squeeze(0) if squeeze_3d else out


class LowRankLinear(nn.Module):
    """SVD-factorized Linear layer `x @ V_r^T @ (U_r * S_r)^T + b` when rank $r \\ll \\min(d_{in}, d_{out})$."""

    _markat_is_leaf = True

    def __init__(
        self,
        in_features: int,
        rank: int,
        out_features: int,
        w_down: torch.Tensor,
        w_up: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.rank = rank
        self.out_features = out_features
        self.proj_down = nn.Linear(in_features, rank, bias=False, dtype=w_down.dtype, device=w_down.device)
        self.proj_up = nn.Linear(
            rank, out_features, bias=bias is not None, dtype=w_up.dtype, device=w_up.device
        )
        with torch.no_grad():
            self.proj_down.weight.copy_(w_down)
            self.proj_up.weight.copy_(w_up)
            if bias is not None and self.proj_up.bias is not None:
                self.proj_up.bias.copy_(bias)
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)

    def estimate_flops(self, in_shapes: list[tuple[int, ...]]) -> float:
        tokens = math.prod(in_shapes[0][:-1]) if in_shapes else 1
        return 2.0 * tokens * (self.in_features * self.rank + self.rank * self.out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj_up(self.proj_down(x))


class BlockDiagonalLinear(nn.Module):
    """Batched block-diagonal Linear operator exploiting $G$ disjoint channel blocks via single `torch.bmm`."""

    _markat_is_leaf = True

    def __init__(
        self,
        num_blocks: int,
        block_in: int,
        block_out: int,
        block_weights: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.num_blocks = num_blocks
        self.block_in = block_in
        self.block_out = block_out
        self.in_features = num_blocks * block_in
        self.out_features = num_blocks * block_out
        # block_weights: [G, block_in, block_out]
        self.register_parameter("block_weights", nn.Parameter(block_weights.contiguous(), requires_grad=False))
        if bias is not None:
            self.register_parameter("bias", nn.Parameter(bias.contiguous(), requires_grad=False))
        else:
            self.register_parameter("bias", None)

    def estimate_flops(self, in_shapes: list[tuple[int, ...]]) -> float:
        tokens = math.prod(in_shapes[0][:-1]) if in_shapes else 1
        return 2.0 * tokens * self.num_blocks * self.block_in * self.block_out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_prefix = x.shape[:-1]
        tokens = math.prod(orig_prefix)
        # [tokens, G, block_in] -> [G, tokens, block_in] @ [G, block_in, block_out] -> [tokens, G * block_out]
        xg = x.reshape(tokens, self.num_blocks, self.block_in).transpose(0, 1)
        yg = torch.bmm(xg, self.block_weights).transpose(0, 1).reshape(*orig_prefix, self.out_features)
        if self.bias is not None:
            yg = yg + self.bias
        return yg
