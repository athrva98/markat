"""Tests for block-sparse/decomposed attention kernels and structured Linear operators."""

from __future__ import annotations

import copy
import inspect
import math
import pickle

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import markat  # registers the markat::block_sparse_attn custom op
from markat.config import (
    AlgebraicConfig,
    QuantizationConfig,
    SimplificationConfig,
    StructuralConfig,
)
from markat.exporter.onnx_export import export_onnx
from markat.ir.weight_store import cow_clone, own_module
from markat.structure.mask_analyzer import analyze_attention_mask
from markat.structure.ops import (
    BlockDiagonalLinear,
    BlockSparseAttention,
    BlockSparseSDPAFunction,
    DecomposedFastAttention,
    _RelocationCache,
)

def _device_params() -> list[str]:
    """Devices the buffer-device contract is parametrized over.

    Same dynamic-list pattern as the engine parametrization in
    ``test_block_templates.py`` and the MHA specialization suite: the cuda
    param is appended only when a CUDA device exists, with no skip markers.
    The cpu param pins the device-following contract on CPU-only CI.
    """
    devices = ["cpu"]
    if torch.cuda.is_available():
        devices.append("cuda")
    return devices


def _projections(dim: int = 64) -> tuple[nn.Linear, nn.Linear, nn.Linear, nn.Linear]:
    return (
        nn.Linear(dim, dim),
        nn.Linear(dim, dim),
        nn.Linear(dim, dim),
        nn.Linear(dim, dim),
    )


def _block_analysis(
    seq: int = 64, block: int = 16, soft_bias: bool = False, pad: bool = False
):
    length = seq + (6 if pad else 0)
    idx = torch.arange(length) // (32 if pad else block)
    keep = idx.unsqueeze(1) == idx.unsqueeze(0)
    if soft_bias:
        bias = torch.arange(length, dtype=torch.float32).unsqueeze(1) * 0.01
        mask = torch.where(keep, bias, torch.full((length, length), float("-inf")))
    else:
        mask = keep
    return analyze_attention_mask(
        mask,
        source="sdpa",
        block_size_q=32 if pad else block,
        block_size_kv=32 if pad else block,
    ), keep.float()


def _dense_reference(
    mod: torch.nn.Module,
    x: torch.Tensor,
    keep: torch.Tensor,
    batch_first: bool = True,
) -> torch.Tensor:
    q_mod = mod.q_proj(x)
    k_mod = mod.k_proj(x)
    v_mod = mod.v_proj(x)
    if not batch_first:
        q_mod = q_mod.transpose(0, 1)
        k_mod = k_mod.transpose(0, 1)
        v_mod = v_mod.transpose(0, 1)
    bsz, seq, _ = q_mod.shape
    heads = mod.num_heads
    head_dim = mod.head_dim
    qh = q_mod.view(bsz, seq, heads, head_dim).transpose(1, 2)
    kh = k_mod.view(bsz, seq, heads, head_dim).transpose(1, 2)
    vh = v_mod.view(bsz, seq, heads, head_dim).transpose(1, 2)
    additive = torch.where(
        keep.bool(), torch.zeros_like(keep), torch.full_like(keep, float("-inf"))
    )
    attn = F.scaled_dot_product_attention(qh, kh, vh, attn_mask=additive)
    out = mod.out_proj(attn.transpose(1, 2).reshape(bsz, seq, mod.embed_dim))
    return out if batch_first else out.transpose(0, 1)


def test_block_sparse_attention_forward_variants() -> None:
    torch.manual_seed(160)
    analysis, keep = _block_analysis()
    projs = _projections()
    mod = BlockSparseAttention(64, 4, analysis, *projs).eval()
    x = torch.randn(2, 64, 64)

    with torch.no_grad():
        ref = _dense_reference(mod, x, keep)
        out = mod(x)  # key/value default to query
    assert torch.allclose(ref, out, atol=1e-5)

    # Non-batch-first layout and tuple return.
    projs2 = _projections()
    mod_nbf = BlockSparseAttention(64, 4, analysis, *projs2, batch_first=False, return_tuple=True).eval()
    x_nbf = torch.randn(64, 2, 64)
    with torch.no_grad():
        ref_nbf = _dense_reference(mod_nbf, x_nbf, keep, batch_first=False)
        out_nbf, weights = mod_nbf(x_nbf)
    assert weights is None
    assert torch.allclose(ref_nbf, out_nbf, atol=1e-5)

    assert mod.estimate_flops([(2, 64, 64)]) > 0
    assert mod.estimate_flops([]) > 0
    assert mod_nbf.estimate_flops([(64, 2, 64)]) > 0

    # Runtime sequence length differs from the static schedule -> dense fallback.
    with torch.no_grad():
        fallback = mod(torch.randn(2, 32, 64))
    assert fallback.shape == (2, 32, 64)


def test_block_sparse_attention_padding_and_local_mask() -> None:
    torch.manual_seed(161)
    padded, _ = _block_analysis(64, block=32, pad=True)
    projs = _projections()
    mod = BlockSparseAttention(64, 4, padded, *projs).eval()
    with torch.no_grad():
        out = mod(torch.randn(2, 70, 64))
    assert out.shape == (2, 70, 64)
    assert torch.isfinite(out).all()

    biased, _ = _block_analysis(64, block=16, soft_bias=True)
    mod2 = BlockSparseAttention(64, 4, biased, *_projections()).eval()
    with torch.no_grad():
        out2 = mod2(torch.randn(2, 64, 64))
    assert out2.shape == (2, 64, 64)
    assert torch.isfinite(out2).all()


def test_block_sparse_attention_custom_plugin_path() -> None:
    torch.manual_seed(162)
    analysis, _ = _block_analysis()
    mod = BlockSparseAttention(64, 4, analysis, *_projections(), batch_first=False).eval()
    mod.use_custom_plugin_op = True
    with torch.no_grad():
        out = mod(torch.randn(64, 2, 64))
    assert out.shape == (64, 2, 64)


def test_decomposed_fast_attention_non_batch_first() -> None:
    torch.manual_seed(163)
    projs = _projections()
    mod = DecomposedFastAttention(64, 4, False, *projs, batch_first=False).eval()
    x = torch.randn(64, 2, 64)
    with torch.no_grad():
        out = mod(x)
    assert out.shape == (64, 2, 64)
    assert mod.estimate_flops([(64, 2, 64)]) > 0
    assert mod.estimate_flops([]) > 0


def test_block_sparse_sdpa_function_variants() -> None:
    torch.manual_seed(164)
    analysis, keep = _block_analysis()
    fn = BlockSparseSDPAFunction(analysis).eval()
    q = torch.randn(2, 4, 64, 16)

    additive = torch.where(
        keep.bool(), torch.zeros_like(keep), torch.full_like(keep, float("-inf"))
    )
    with torch.no_grad():
        ref = F.scaled_dot_product_attention(q, q, q, attn_mask=additive)
        out = fn(q, q, q)
    assert torch.allclose(ref, out, atol=1e-5)

    # 3-D inputs are temporarily promoted and squeezed back.
    with torch.no_grad():
        out3 = fn(q[0], q[0], q[0])
    assert out3.shape == (4, 64, 16)

    # Dynamic sequence fallback and padded/local-mask execution.
    with torch.no_grad():
        fallback = fn(torch.randn(2, 4, 32, 16), torch.randn(2, 4, 32, 16), torch.randn(2, 4, 32, 16))
    assert fallback.shape == (2, 4, 32, 16)

    padded, _ = _block_analysis(64, block=32, pad=True)
    fn_pad = BlockSparseSDPAFunction(padded)
    with torch.no_grad():
        out_pad = fn_pad(torch.randn(2, 4, 70, 16), torch.randn(2, 4, 70, 16), torch.randn(2, 4, 70, 16))
    assert out_pad.shape == (2, 4, 70, 16)

    biased, _ = _block_analysis(64, block=16, soft_bias=True)
    fn_bias = BlockSparseSDPAFunction(biased)
    with torch.no_grad():
        out_bias = fn_bias(torch.randn(2, 4, 64, 16), torch.randn(2, 4, 64, 16), torch.randn(2, 4, 64, 16))
    assert torch.isfinite(out_bias).all()

    assert fn.estimate_flops([(2, 4, 64, 16)]) > 0
    assert fn.estimate_flops([(4, 64, 16)]) > 0
    assert fn.estimate_flops([]) > 0


def test_block_sparse_sdpa_function_non_contiguous_inputs() -> None:
    """MKT-214: the block split is layout-agnostic -- no contiguity precondition.

    Field inputs reach the kernel as projection+transpose outputs: strided
    views of a larger tensor. The block split is a pure logical regrouping of
    elements, so the kernel must match the contiguous baseline for every
    input layout -- including the padded variant, the local additive mask,
    and the dynamic-sequence fallback -- rather than assuming contiguous input.
    """
    torch.manual_seed(168)
    analysis, _ = _sliding_window_sdpa_analysis()
    fn = BlockSparseSDPAFunction(analysis).eval()
    seq = analysis.seq_q

    # Field-shaped non-contiguous layouts of [B, H, S, Dh] tensors.
    transposed = torch.randn(2, seq, 4, 16).transpose(1, 2)
    transposed_bhds = torch.randn(2, 4, 16, seq).transpose(2, 3)
    channels_last = torch.randn(2, 4, seq, 16).to(memory_format=torch.channels_last)
    seq_sliced = torch.randn(2, 4, seq + 6, 16)[:, :, 3 : 3 + seq, :]
    seq_strided = torch.randn(2, 4, 2 * seq, 16)[:, :, ::2, :]
    head_sliced = torch.randn(2, 4, seq, 32)[..., :16]
    layouts = [
        transposed,
        transposed_bhds,
        channels_last,
        seq_sliced,
        seq_strided,
        head_sliced,
    ]

    with torch.no_grad():
        for q_nc in layouts:
            assert not q_nc.is_contiguous()
            q_c = q_nc.contiguous()
            ref = fn(q_c, q_c, q_c)
            out = fn(q_nc, q_nc, q_nc)
            assert out.shape == ref.shape
            assert torch.allclose(ref, out, atol=1e-6), (
                f"layout strides {q_nc.stride()} diverged from contiguous baseline"
            )

    # Padded variant: F.pad materializes a dense buffer, then the split; a
    # non-contiguous pre-pad input must still match its contiguous baseline.
    padded, _ = _block_analysis(64, block=32, pad=True)
    fn_pad = BlockSparseSDPAFunction(padded).eval()
    pad_nc = torch.randn(2, 70, 4, 16).transpose(1, 2)
    with torch.no_grad():
        pad_ref = fn_pad(pad_nc.contiguous(), pad_nc.contiguous(), pad_nc.contiguous())
        pad_out = fn_pad(pad_nc, pad_nc, pad_nc)
    assert pad_out.shape == pad_ref.shape
    assert torch.allclose(pad_ref, pad_out, atol=1e-6)

    # Dynamic-sequence fallback with a non-contiguous query: dense SDPA on
    # the same values, no block schedule involved.
    fallback_nc = torch.randn(2, 96, 4, 16).transpose(1, 2)
    with torch.no_grad():
        fb_ref = F.scaled_dot_product_attention(
            fallback_nc.contiguous(), fallback_nc.contiguous(), fallback_nc.contiguous()
        )
        fb_out = fn(fallback_nc, fallback_nc, fallback_nc)
    assert fb_out.shape == (2, 4, 96, 16)
    assert torch.allclose(fb_ref, fb_out, atol=1e-6)

    # 3-D promoted boundary: a non-contiguous [H, S, Dh] slice of the
    # transposed view is promoted, run, and squeezed back.
    with torch.no_grad():
        q3 = transposed[0]
        assert not q3.is_contiguous()
        ref3 = fn(q3.contiguous(), q3.contiguous(), q3.contiguous())
        out3 = fn(q3, q3, q3)
    assert out3.shape == (4, seq, 16)
    assert torch.allclose(ref3, out3, atol=1e-6)


def test_block_diagonal_linear_with_and_without_bias() -> None:
    torch.manual_seed(165)
    weights = torch.randn(2, 4, 4)
    bias = torch.randn(8)
    with_bias = BlockDiagonalLinear(2, 4, 4, weights, bias=bias).eval()
    without_bias = BlockDiagonalLinear(2, 4, 4, weights).eval()

    x = torch.randn(3, 8)
    with torch.no_grad():
        out_b = with_bias(x)
        out_nb = without_bias(x)
    assert out_b.shape == (3, 8) and out_nb.shape == (3, 8)
    assert torch.allclose(out_b - bias, out_nb, atol=1e-6)
    assert with_bias.estimate_flops([(3, 8)]) == 2 * 3 * 2 * 4 * 4
    assert with_bias.estimate_flops([]) == 2 * 2 * 4 * 4
    assert without_bias.bias is None


def _sliding_window_sdpa_analysis(seq: int = 192, block: int = 32, window: int = 20):
    """Block-sparse SDPA analysis with partial active tiles (local additive mask)."""
    idx = torch.arange(seq)
    keep = (idx.unsqueeze(1) - idx.unsqueeze(0)).abs() <= window
    analysis = analyze_attention_mask(
        keep,
        source="sdpa",
        block_size_q=block,
        block_size_kv=block,
        min_block_sparsity=0.25,
    )
    return analysis, keep


@pytest.mark.parametrize("device", _device_params())
def test_block_sparse_sdpa_function_locals_follow_query_device(device: str) -> None:
    """MKT-213: forward relocates schedule tensors via cache, never buffer mutation.

    This module has no parameters, so its block-CSR schedule buffers
    materialize on CPU at construction. Executing on another device (field
    runtime: CUDA) used to feed SDPA a cpu ``attn_mask`` against cuda queries
    and crash; the schedule is now relocated per query device into plain
    cache attributes outside the buffer set, so registered buffers remain
    untouched on their registration device as the exported constants.
    """
    torch.manual_seed(166)
    analysis, keep = _sliding_window_sdpa_analysis()
    assert analysis.local_additive_mask is not None
    fn = BlockSparseSDPAFunction(analysis).eval()
    dev = torch.device(device)
    q = torch.randn(2, 4, analysis.seq_q, 16, device=dev)

    idx_buf = fn.kv_block_indices
    mask_buf = fn.local_additive_mask
    assert idx_buf.device.type == "cpu"
    assert mask_buf.device.type == "cpu"

    # Float additive reference (0 attend, -inf masked); built explicitly in
    # float32 because bool-mask SDPA uses keep semantics (True == attend).
    additive = torch.zeros_like(keep, dtype=torch.float32).masked_fill_(
        ~keep.bool(), float("-inf")
    )
    with torch.no_grad():
        ref = F.scaled_dot_product_attention(q, q, q, attn_mask=additive.to(dev))
        out = fn(q, q, q)
    assert torch.allclose(ref, out, atol=1e-5)
    # Buffers are the exact same objects on their registration device, and
    # state_dict contains only the two registered buffers.
    assert fn.kv_block_indices is idx_buf
    assert fn.local_additive_mask is mask_buf
    assert fn.kv_block_indices.device.type == "cpu"
    assert fn.local_additive_mask.device.type == "cpu"
    assert list(fn.state_dict()) == ["kv_block_indices", "local_additive_mask"]


def test_block_sparse_sdpa_function_relocation_cache() -> None:
    """MKT-213: per-device relocation caches reuse relocated schedule tensors.

    First forward on a target device / dtype caches the relocated schedule
    tensors outside ``_buffers``; subsequent forwards reuse the exact cached
    tensor objects (no per-call copy or cast), foreign device/dtype keys are
    isolated, and dynamic-sequence fallback bypasses the cache cleanly.
    """
    torch.manual_seed(169)
    analysis, keep = _sliding_window_sdpa_analysis()
    assert analysis.local_additive_mask is not None
    fn = BlockSparseSDPAFunction(analysis).eval()
    dev = torch.device("cpu")
    q = torch.randn(2, 4, analysis.seq_q, 16)
    idx_buf = fn.kv_block_indices
    mask_buf = fn.local_additive_mask
    assert fn._relocated == {}
    assert fn._relocated_mask == {}

    additive = torch.zeros_like(keep, dtype=torch.float32).masked_fill_(
        ~keep.bool(), float("-inf")
    )
    with torch.no_grad():
        ref = F.scaled_dot_product_attention(q, q, q, attn_mask=additive)
        out1 = fn(q, q, q)
    assert torch.allclose(ref, out1, atol=1e-5)
    assert set(fn._relocated) == {dev}
    assert set(fn._relocated_mask) == {(dev, torch.float32)}
    src_i, ver_i, cached_idx = fn._relocated[dev]
    src_m, ver_m, cached_mask = fn._relocated_mask[(dev, torch.float32)]
    assert src_i is idx_buf and ver_i == idx_buf._version
    assert src_m is mask_buf and ver_m == mask_buf._version
    assert cached_idx.data_ptr() == idx_buf.data_ptr()
    assert cached_mask.data_ptr() == mask_buf.data_ptr()

    # Second forward reuses the exact cached tensors.
    with torch.no_grad():
        out2 = fn(q, q, q)
    assert torch.allclose(ref, out2, atol=1e-5)
    assert fn._relocated[dev][2] is cached_idx
    assert fn._relocated_mask[(dev, torch.float32)][2] is cached_mask

    # Real non-aliasing copy path on CPU via float64 queries: the relocated
    # mask must be allocated once on miss and reused on the second call.
    q64 = q.to(torch.float64)
    with torch.no_grad():
        ref64 = F.scaled_dot_product_attention(
            q64, q64, q64, attn_mask=additive.to(torch.float64)
        )
        out64_1 = fn(q64, q64, q64)
    assert torch.allclose(ref64, out64_1, atol=1e-6)
    cached_mask64 = fn._relocated_mask[(dev, torch.float64)][2]
    assert cached_mask64 is not mask_buf
    assert cached_mask64.data_ptr() != mask_buf.data_ptr()
    with torch.no_grad():
        out64_2 = fn(q64, q64, q64)
    assert torch.allclose(ref64, out64_2, atol=1e-6)
    assert fn._relocated_mask[(dev, torch.float64)][2] is cached_mask64

    # Foreign-key isolation: poisoned entries under a foreign device or dtype
    # must never be consulted for (cpu, float32).
    foreign_dev = torch.device("cuda:0")
    poison_idx = torch.zeros_like(idx_buf)
    poison_mask = torch.full_like(mask_buf, -1e4)
    fn._relocated[foreign_dev] = (idx_buf, idx_buf._version, poison_idx)
    fn._relocated_mask[(dev, torch.float16)] = (mask_buf, mask_buf._version, poison_mask)
    with torch.no_grad():
        out3 = fn(q, q, q)
    assert torch.allclose(ref, out3, atol=1e-5)
    assert fn._relocated[foreign_dev][2] is poison_idx
    assert fn._relocated[dev][2] is cached_idx

    # Dynamic-sequence early return neither mutates nor evicts cached entries.
    q_dyn = torch.randn(2, 4, 96, 16)
    with torch.no_grad():
        out_dyn = fn(q_dyn, q_dyn, q_dyn)
        ref_dyn = F.scaled_dot_product_attention(q_dyn, q_dyn, q_dyn)
    assert torch.allclose(out_dyn, ref_dyn, atol=1e-6)
    assert fn._relocated[dev][2] is cached_idx
    assert fn.kv_block_indices is idx_buf
    assert fn.local_additive_mask is mask_buf


def test_block_sparse_sdpa_function_schedule_reload_coherence() -> None:
    """MKT-213: warm caches stay coherent across copy_, load_state_dict, slots, ABA.

    Covers all four buffer-reload mechanisms against a freshly loaded oracle:
    1. In-place ``copy_`` (``load_state_dict`` / safetensors materialization)
       against a real non-aliasing copy entry so a stale cache cannot self-heal
       via CPU storage aliasing.
    2. Slot replacement (``assign=True`` / attribute assignment), bounding the
       cache to one entry per device / (device, dtype).
    3. Deterministic ABA address reuse: a brand-new ``Tensor`` at the exact
       same ``(data_ptr, _version == 0)`` carrying a different schedule must
       miss on object identity (``is``) and serve the post-reload schedule.
    4. The exact field reload mechanism (MKT-218): the harness call is
       ``with torch.no_grad(): module.load_state_dict({...})`` -- not a bare
       ``copy_`` -- and the post-reload forward must serve the new schedule,
       matching a freshly constructed oracle fed the identical state_dict.
    """
    torch.manual_seed(170)
    analysis, _ = _sliding_window_sdpa_analysis()
    assert analysis.local_additive_mask is not None
    fn = BlockSparseSDPAFunction(analysis).eval()
    dev = torch.device("cpu")
    q64 = torch.randn(2, 4, analysis.seq_q, 16, dtype=torch.float64)

    # Warm the cache with real non-aliasing copies for BOTH buffers (matching
    # the CUDA field path where .to(device) allocates separate device storage).
    with torch.no_grad():
        out_warm = fn(q64, q64, q64)
    fn._relocated[dev] = (
        fn.kv_block_indices,
        fn.kv_block_indices._version,
        fn.kv_block_indices.clone(),
    )
    assert fn._relocated[dev][2].data_ptr() != fn.kv_block_indices.data_ptr()
    assert (
        fn._relocated_mask[(dev, torch.float64)][2].data_ptr()
        != fn.local_additive_mask.data_ptr()
    )

    # Phase 1: in-place copy_ reload bumps _version without changing data_ptr.
    idx_ptr_before = fn.kv_block_indices.data_ptr()
    mask_ptr_before = fn.local_additive_mask.data_ptr()
    rolled_idx = torch.roll(fn.kv_block_indices, shifts=1, dims=1)
    shifted_mask = torch.where(
        torch.isfinite(fn.local_additive_mask),
        fn.local_additive_mask - 0.75,
        fn.local_additive_mask,
    )
    fn.kv_block_indices.copy_(rolled_idx)
    fn.local_additive_mask.copy_(shifted_mask)
    assert fn.kv_block_indices.data_ptr() == idx_ptr_before
    assert fn.local_additive_mask.data_ptr() == mask_ptr_before

    oracle1 = BlockSparseSDPAFunction(analysis).eval()
    oracle1.load_state_dict(fn.state_dict())
    with torch.no_grad():
        expected1 = oracle1(q64, q64, q64)
        out_copy = fn(q64, q64, q64)
    assert not torch.allclose(out_warm, expected1, atol=1e-5)
    assert torch.allclose(out_copy, expected1, atol=1e-6)

    # Phase 2: slot replacement replaces the buffer objects and evicts old entry.
    fn.kv_block_indices = torch.roll(fn.kv_block_indices, shifts=1, dims=1)
    fn.local_additive_mask = torch.zeros_like(fn.local_additive_mask)
    oracle2 = BlockSparseSDPAFunction(analysis).eval()
    oracle2.load_state_dict(fn.state_dict())
    with torch.no_grad():
        expected2 = oracle2(q64, q64, q64)
        out_slot = fn(q64, q64, q64)
    assert not torch.allclose(expected1, expected2, atol=1e-5)
    assert torch.allclose(out_slot, expected2, atol=1e-6)
    assert len(fn._relocated) == 1
    assert len(fn._relocated_mask) == 1

    # Phase 3: deterministic ABA address reuse -- two distinct Tensor objects
    # backed by the exact same address P0 with _version == 0 and different
    # schedule contents. An address+version key collides; identity key misses.
    orig_sched = analysis.kv_block_indices.clone()
    aba_sched = (orig_sched + 2) % fn.nkv
    assert not torch.equal(orig_sched, aba_sched)

    backing = bytearray(orig_sched.numpy().tobytes())
    buf_a = torch.frombuffer(backing, dtype=torch.long).view(orig_sched.shape)
    p0 = buf_a.data_ptr()
    assert buf_a._version == 0
    fn.kv_block_indices = buf_a
    # Seed a disjoint copy under buf_a (exact CUDA H2D cache shape).
    stale_copy = orig_sched.clone()
    fn._relocated[dev] = (buf_a, 0, stale_copy)
    with torch.no_grad():
        out_before_aba = fn(q64, q64, q64)

    # Mutate backing memory outside autograd and wrap in a fresh Tensor at P0
    # with _version == 0, simulating free + allocator reuse of P0.
    backing[:] = aba_sched.numpy().tobytes()
    buf_b = torch.frombuffer(backing, dtype=torch.long).view(aba_sched.shape)
    assert buf_b is not buf_a
    assert buf_b.data_ptr() == p0
    assert buf_b._version == 0
    fn.kv_block_indices = buf_b

    oracle3 = BlockSparseSDPAFunction(analysis).eval()
    oracle3.load_state_dict(fn.state_dict())
    with torch.no_grad():
        expected3 = oracle3(q64, q64, q64)
        out_after_aba = fn(q64, q64, q64)
    assert not torch.allclose(out_before_aba, expected3, atol=1e-5)
    assert torch.allclose(out_after_aba, expected3, atol=1e-6)
    assert len(fn._relocated) == 1
    assert fn._relocated[dev][0] is buf_b

    # Phase 4: the exact field reload mechanism (MKT-218) -- the harness call
    # is no_grad + load_state_dict, not a bare copy_. The in-place reload
    # bumps _version without changing data_ptr, so the warm cache must miss
    # on the version bump and serve the reloaded schedule. The reloaded
    # schedule must be observably different: a value shift changes each
    # row's gathered tile multiset (a roll would only permute it -- softmax
    # over the span is permutation-invariant), and the mask bias alternates
    # along the span (a uniform bias cancels exactly in softmax).
    idx_field = (fn.kv_block_indices + 1) % fn.nkv
    span = fn.local_additive_mask.shape[-1]
    field_sd = {
        "kv_block_indices": idx_field,
        "local_additive_mask": fn.local_additive_mask
        - 0.5 * (torch.arange(span) % 2).view(1, 1, 1, 1, span),
    }
    assert not torch.equal(
        idx_field.sort(dim=1).values, fn.kv_block_indices.sort(dim=1).values
    )
    # Capture the pre-reload version: the in-place reload must BUMP it, which
    # is what makes the warm entry's stale-version miss self-evident.
    ver_before = fn.kv_block_indices._version
    with torch.no_grad():
        fn.load_state_dict(field_sd)
    assert fn.kv_block_indices._version > ver_before
    oracle4 = BlockSparseSDPAFunction(analysis).eval()
    oracle4.load_state_dict(fn.state_dict())
    with torch.no_grad():
        expected4 = oracle4(q64, q64, q64)
        out_field = fn(q64, q64, q64)
    assert not torch.allclose(out_after_aba, expected4, atol=1e-5)
    assert torch.allclose(out_field, expected4, atol=1e-6)
    assert len(fn._relocated) == 1 and len(fn._relocated_mask) == 1
    assert fn._relocated[dev][0] is fn.kv_block_indices
    assert fn._relocated[dev][1] == fn.kv_block_indices._version
    assert fn._relocated_mask[(dev, torch.float64)][0] is fn.local_additive_mask


def test_block_sparse_sdpa_function_clone_pickle_and_apply_coherence() -> None:
    """MKT-213 review: transient caches never leak across deepcopy, cow_clone, pickle, or _apply.

    ``Tensor.__deepcopy__`` and pickle reconstruction reset cloned buffer
    ``_version`` counters to ``1``. After ``load_state_dict(sd1)`` (``_version==1``)
    -> warm forward -> ``load_state_dict(sd2)`` (``_version==2``), cloning or
    unpickling the module resets the buffer ``_version`` back to ``1``; omitting
    ``_relocated`` and ``_relocated_mask`` from deepcopy/pickle ensures clones
    start cold and serve ``sd2`` rather than stale ``sd1`` entries. Calling
    ``_apply`` (e.g. ``.cpu()``) also clears warm caches immediately.
    """
    torch.manual_seed(171)
    analysis, _ = _sliding_window_sdpa_analysis()
    assert analysis.local_additive_mask is not None
    fn = BlockSparseSDPAFunction(analysis).eval()
    q64 = torch.randn(2, 4, analysis.seq_q, 16, dtype=torch.float64)

    sd1 = {
        "kv_block_indices": (fn.kv_block_indices + 1) % fn.nkv,
        "local_additive_mask": torch.where(
            torch.isfinite(fn.local_additive_mask),
            fn.local_additive_mask - 0.9,
            fn.local_additive_mask,
        ),
    }
    fn.load_state_dict(sd1)
    with torch.no_grad():
        out_sd1 = fn(q64, q64, q64)
    assert len(fn._relocated) == 1 and len(fn._relocated_mask) == 1

    sd2 = {
        "kv_block_indices": (fn.kv_block_indices + 2) % fn.nkv,
        "local_additive_mask": torch.zeros_like(fn.local_additive_mask),
    }
    fn.load_state_dict(sd2)

    oracle = BlockSparseSDPAFunction(analysis).eval()
    oracle.load_state_dict(fn.state_dict())
    with torch.no_grad():
        expected = oracle(q64, q64, q64)
    assert not torch.allclose(out_sd1, expected, atol=1e-5)

    for variant in (
        own_module(fn),
        copy.deepcopy(fn),
        cow_clone(fn),
        pickle.loads(pickle.dumps(fn)),
    ):
        assert variant._relocated == {}
        assert variant._relocated_mask == {}
        with torch.no_grad():
            out_variant = variant(q64, q64, q64)
        assert torch.allclose(out_variant, expected, atol=1e-6)

    # _apply (.cpu()) clears warm caches immediately.
    assert len(fn._relocated) == 1 and len(fn._relocated_mask) == 1
    fn.cpu()
    assert fn._relocated == {}
    assert fn._relocated_mask == {}


def test_block_sparse_sdpa_function_apply_signature_parity() -> None:
    """MKT-218: ``_apply`` mirrors ``nn.Module._apply(fn, recurse=True)``.

    A future harness call ``module._apply(fn, recurse=...)`` -- keyword or
    positional, as ``nn.Module``'s child recursion spells it -- must not
    raise TypeError, the warm caches must clear for either recursion mode,
    and the ``recurse`` default stays pinned to ``True``.
    """
    torch.manual_seed(173)
    analysis, _ = _sliding_window_sdpa_analysis()
    assert analysis.local_additive_mask is not None
    fn = BlockSparseSDPAFunction(analysis).eval()
    q64 = torch.randn(2, 4, analysis.seq_q, 16, dtype=torch.float64)

    params = inspect.signature(type(fn)._apply).parameters
    assert list(params) == ["self", "fn", "recurse"]
    assert params["recurse"].default is True

    with torch.no_grad():
        fn(q64, q64, q64)
    assert len(fn._relocated) == 1 and len(fn._relocated_mask) == 1

    # Keyword recurse=False: buffers still processed, caches still cleared.
    idx_before = fn.kv_block_indices
    fn._apply(lambda t: t, recurse=False)
    assert fn._relocated == {} and fn._relocated_mask == {}
    assert fn.kv_block_indices is idx_before

    # Positional recurse (nn.Module child-recursion spelling) and the
    # recurse=True default both keep the cache-clearing contract.
    with torch.no_grad():
        fn(q64, q64, q64)
    fn._apply(lambda t: t, False)
    assert fn._relocated == {} and fn._relocated_mask == {}
    with torch.no_grad():
        fn(q64, q64, q64)
    fn._apply(lambda t: t)
    assert fn._relocated == {} and fn._relocated_mask == {}


def test_block_sparse_sdpa_function_shallow_copy_cache_hygiene() -> None:
    """MKT-218: ``copy.copy(module)`` starts with fresh relocation caches.

    ``copy.copy`` transfers ``__dict__`` values by reference, so without the
    ``__copy__`` override a shallow copy of a warmed module would alias the
    original's ``_relocated`` / ``_relocated_mask`` objects and forwards on
    either side would mutate the other's cache state. The caches are the sole
    exception to that by-reference transfer. The override derives its state
    from ``nn.Module.__getstate__`` (torch's own copy-state semantics), so a
    compiled closure installed on the source -- ``_compiled_call_impl``, as
    ``torch.compile`` sets it -- is never carried onto the copy: the copy
    stays eager. Shallow copies still share the registered buffers
    (unchanged semantics); direct shallow copies of the cache objects
    themselves start empty, mirroring ``__deepcopy__`` / pickle.
    """
    torch.manual_seed(174)
    analysis, _ = _sliding_window_sdpa_analysis()
    assert analysis.local_additive_mask is not None
    fn = BlockSparseSDPAFunction(analysis).eval()
    dev = torch.device("cpu")
    q64 = torch.randn(2, 4, analysis.seq_q, 16, dtype=torch.float64)

    with torch.no_grad():
        fn(q64, q64, q64)  # warm
    assert len(fn._relocated) == 1 and len(fn._relocated_mask) == 1

    # Compiled-attr exclusion (review round 1): whatever compiled closure the
    # source may carry (the torch.compile state), the copy must start eager.
    fn._compiled_call_impl = object()
    fn_copy = copy.copy(fn)
    fn._compiled_call_impl = None
    assert fn_copy is not fn
    assert fn_copy._compiled_call_impl is None
    assert fn_copy._relocated is not fn._relocated
    assert fn_copy._relocated_mask is not fn._relocated_mask
    assert fn_copy._relocated == {} and fn_copy._relocated_mask == {}
    # Shallow-copy semantics otherwise unchanged: same buffer objects.
    assert fn_copy.kv_block_indices is fn.kv_block_indices
    assert fn_copy.local_additive_mask is fn.local_additive_mask

    # Forwarding both: identical outputs, each repopulating its OWN cache.
    with torch.no_grad():
        out_orig = fn(q64, q64, q64)
        out_copy = fn_copy(q64, q64, q64)
    assert torch.allclose(out_orig, out_copy, atol=1e-6)
    assert fn._relocated[dev] is not fn_copy._relocated[dev]
    assert (
        fn._relocated_mask[(dev, torch.float64)]
        is not fn_copy._relocated_mask[(dev, torch.float64)]
    )

    # Direct shallow copies of the cache objects start empty as well.
    fresh_idx = copy.copy(fn._relocated)
    fresh_mask = copy.copy(fn._relocated_mask)
    assert isinstance(fresh_idx, _RelocationCache) and fresh_idx == {}
    assert isinstance(fresh_mask, _RelocationCache) and fresh_mask == {}


def test_block_sparse_sdpa_function_inference_mode_coherence() -> None:
    """MKT-213 review: construction and inference-tensor buffers work under torch.inference_mode().

    1. Constructing ``BlockSparseSDPAFunction`` inside ``torch.inference_mode()``
       registers normal version-tracked buffers that populate/reuse the warm
       cache and accept ``load_state_dict`` outside ``inference_mode``.
    2. Manually installed inference-tensor buffers (``is_inference() == True``,
       no version counter, unversioned in-place ``copy_`` inside
       ``inference_mode``) bypass the cache safely without ``RuntimeError`` or
       stale-schedule corruption.
    """
    torch.manual_seed(172)
    idx = torch.arange(192)
    keep = (idx.unsqueeze(1) - idx.unsqueeze(0)).abs() <= 20
    q64 = torch.randn(2, 4, 192, 16, dtype=torch.float64)

    with torch.inference_mode():
        analysis = analyze_attention_mask(
            keep,
            source="sdpa",
            block_size_q=32,
            block_size_kv=32,
            min_block_sparsity=0.25,
        )
        fn = BlockSparseSDPAFunction(analysis).eval()
        assert not fn.kv_block_indices.is_inference()
        assert fn.local_additive_mask is not None
        assert not fn.local_additive_mask.is_inference()
        out_inf1 = fn(q64, q64, q64)
        out_inf2 = fn(q64, q64, q64)
    assert torch.allclose(out_inf1, out_inf2, atol=1e-6)
    assert len(fn._relocated) == 1 and len(fn._relocated_mask) == 1
    # Standard load_state_dict outside inference_mode succeeds on those buffers.
    fn.load_state_dict(fn.state_dict())

    # Install genuine inference-tensor buffers and mutate them via unversioned
    # copy_ inside inference_mode: forward must neither raise on ._version nor
    # serve pre-copy_ values.
    fn._relocated.clear()
    fn._relocated_mask.clear()
    with torch.inference_mode():
        inf_idx = analysis.kv_block_indices.clone()
        assert analysis.local_additive_mask is not None
        inf_mask = analysis.local_additive_mask.clone()
        assert inf_idx.is_inference() and inf_mask.is_inference()
        fn.kv_block_indices = inf_idx
        fn.local_additive_mask = inf_mask
        out_before = fn(q64, q64, q64)
        assert fn._relocated == {} and fn._relocated_mask == {}

        inf_idx.copy_((inf_idx + 2) % fn.nkv)
        inf_mask.copy_(torch.zeros_like(inf_mask))
        out_after = fn(q64, q64, q64)

    oracle = BlockSparseSDPAFunction(analysis).eval()
    oracle.load_state_dict(
        {
            "kv_block_indices": fn.kv_block_indices.detach().clone(),
            "local_additive_mask": fn.local_additive_mask.detach().clone(),
        }
    )
    with torch.no_grad():
        expected = oracle(q64, q64, q64)
    assert not torch.allclose(out_before, expected, atol=1e-5)
    assert torch.allclose(out_after, expected, atol=1e-6)


@pytest.mark.parametrize("device", _device_params())
def test_block_sparse_sdpa_function_exports_through_markat_exporter(device: str) -> None:
    """MKT-213: GraphModule with BlockSparseSDPAFunction exports cleanly cold and warm.

    Pins the field export path through ``export_onnx(..., verify_ort=True)``:
    - export tracing does not populate or mutate runtime relocation caches;
    - only ``(q, k, v)`` appear as ONNX graph inputs (schedule buffers bake as
      ONNX initializers, never runtime inputs);
    - cold and warm exports emit identical graph signatures; and
    - ONNX Runtime execution matches the simplified PyTorch module.
    """
    torch.manual_seed(167)
    dev = torch.device(device)
    seq, block, window = 192, 32, 20
    pos = torch.arange(seq)
    keep = (pos.unsqueeze(1) - pos.unsqueeze(0)).abs() <= window
    mask = torch.where(
        keep, torch.zeros(seq, seq), torch.full((seq, seq), float("-inf"))
    )

    class SlidingWindowSDPA(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("mask", mask)

        def forward(
            self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
        ) -> torch.Tensor:
            return F.scaled_dot_product_attention(q, k, v, attn_mask=self.mask)

    model = SlidingWindowSDPA().eval().to(dev)
    q = torch.randn(2, 4, seq, 16, device=dev)
    config = SimplificationConfig(
        algebraic=AlgebraicConfig(enabled=False),
        structural=StructuralConfig(
            enabled=True,
            block_size_q=block,
            block_size_kv=block,
            min_block_sparsity=0.25,
        ),
        quantization=QuantizationConfig(enabled=False),
    )
    gm, report = markat.simplify(model, example_inputs=(q, q, q), config=config)
    assert "sdpa_to_block_sparse" in [event.rule_name for event in report.rewrites]
    bs_mods = [mod for mod in gm.modules() if isinstance(mod, BlockSparseSDPAFunction)]
    assert len(bs_mods) == 1
    bs_mod = bs_mods[0]

    # Reset caches triggered during simplify's metadata/verification pass to
    # test a genuinely cold export first.
    bs_mod._relocated.clear()
    bs_mod._relocated_mask.clear()
    proto_cold, report_cold = export_onnx(gm, (q, q, q), verify_ort=True)
    assert bs_mod._relocated == {}
    assert bs_mod._relocated_mask == {}
    assert report_cold.onnx_checker_passed
    assert report_cold.total_nodes > 0
    assert report_cold.ort_fidelity is not None
    assert report_cold.ort_fidelity.max_abs_error < 1e-4
    assert [inp.name for inp in proto_cold.graph.input] == ["q", "k", "v"]
    inits = [
        (init.name, init.data_type, list(init.dims))
        for init in proto_cold.graph.initializer
    ]
    # The schedule is baked as ONNX initializers, never runtime graph inputs
    # (MKT-218 pins the provenance): the additive mask keeps the schedule
    # buffer's name -- ``<rewritten-module-path>.local_additive_mask`` -- at
    # its float32 dims (data_type=1); the int64 gather indices (data_type=7)
    # bake under an auto-generated ``val_N`` name in gathered shape
    # [nq, k_max, 1] (trailing 1 for the broadcast Gather), so their dims --
    # not names -- are the stable pin.
    mask_dims = list(bs_mod.local_additive_mask.shape)
    assert any(
        name.endswith("local_additive_mask") and dt == 1 and dims == mask_dims
        for name, dt, dims in inits
    )
    assert any(dt == 7 and dims[:2] == [6, 3] for _, dt, dims in inits)

    # Warm the caches via eager execution, then re-export and assert invariance.
    with torch.no_grad():
        assert torch.allclose(model(q, q, q), gm(q, q, q), atol=1e-5)
    # Cache keys are the field tensors' CONCRETE device -- cuda materializes
    # index 0 (device('cuda') != device('cuda:0')), so assert with q.device.
    assert q.device in bs_mod._relocated
    proto_warm, report_warm = export_onnx(gm, (q, q, q), verify_ort=True)
    assert report_warm.onnx_checker_passed
    assert report_warm.ort_fidelity is not None
    assert report_warm.ort_fidelity.max_abs_error < 1e-4
    assert [inp.name for inp in proto_warm.graph.input] == ["q", "k", "v"]
    # Warm export bakes the same schedule initializer as the cold one.
    assert any(
        init.name.endswith("local_additive_mask")
        and list(init.dims) == mask_dims
        for init in proto_warm.graph.initializer
    )
    assert [n.op_type for n in proto_warm.graph.node] == [
        n.op_type for n in proto_cold.graph.node
    ]


def test_decomposed_fast_attention_causal_traces_with_torchscript_and_legacy_onnx(
    tmp_path,
) -> None:
    """``is_causal`` must stay a Python bool under ``torch.jit.trace`` / legacy ONNX export."""
    torch.manual_seed(301)
    projs = (
        nn.Linear(32, 32),
        nn.Linear(32, 32),
        nn.Linear(32, 32),
        nn.Linear(32, 32),
    )
    mod = DecomposedFastAttention(
        32, 4, True, *projs, batch_first=True, return_tuple=False
    ).eval()
    x = torch.randn(2, 8, 32)
    with torch.no_grad():
        ref = mod(x, x, x)
        traced = torch.jit.trace(mod, (x, x, x))
        assert torch.allclose(traced(x, x, x), ref, atol=1e-5)

        out_path = tmp_path / "causal_sdpa.onnx"
        torch.onnx.export(mod, (x, x, x), str(out_path), opset_version=16, dynamo=False)
        assert out_path.exists() and out_path.stat().st_size > 0
        # Also verify torch.export path with dynamic batch keeps exact parity.
        ep = torch.export.export(mod, (x, x, x))
        assert torch.allclose(ep.module()(x, x, x), ref, atol=1e-5)

