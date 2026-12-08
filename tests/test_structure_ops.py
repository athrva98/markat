"""Tests for block-sparse/decomposed attention kernels and structured Linear operators."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import markat  # registers the markat::block_sparse_attn custom op
from markat.structure.mask_analyzer import analyze_attention_mask
from markat.structure.ops import (
    BlockDiagonalLinear,
    BlockSparseAttention,
    BlockSparseSDPAFunction,
    DecomposedFastAttention,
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
def test_block_sparse_sdpa_function_buffers_follow_query_device(device: str) -> None:
    """MKT-209: the parameterless BlockSparseSDPAFunction follows the runtime device.

    This module has no parameters, so its block-CSR schedule buffers
    materialize on CPU at construction. Executing on another device (field
    runtime: CUDA) used to feed SDPA a cpu ``attn_mask`` against cuda queries
    and crash; the forward must relocate the buffers to the query device.
    """
    torch.manual_seed(166)
    analysis, keep = _sliding_window_sdpa_analysis()
    assert analysis.local_additive_mask is not None
    fn = BlockSparseSDPAFunction(analysis).eval()
    dev = torch.device(device)
    q = torch.randn(2, 4, analysis.seq_q, 16, device=dev)

    # Float additive reference (0 attend, -inf masked); built explicitly in
    # float32 because bool-mask SDPA uses keep semantics (True == attend).
    additive = torch.zeros_like(keep, dtype=torch.float32).masked_fill_(
        ~keep.bool(), float("-inf")
    )
    with torch.no_grad():
        ref = F.scaled_dot_product_attention(q, q, q, attn_mask=additive.to(dev))
        out = fn(q, q, q)
    assert torch.allclose(ref, out, atol=1e-5)
    # After forward, the schedule buffers sit on the executing device.
    assert fn.kv_block_indices.device == q.device
    assert fn.local_additive_mask.device == q.device
