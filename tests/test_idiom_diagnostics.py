"""MKT-1320 slice 1 diagnostics + MKT-1325 slice 2a decomposed-RMSNorm recognizer
+ MKT-1329 slice 2b RoPE slice-write recognizer + MKT-1336 slice 2c eager
attention -> SDPA recognizer (fp32-compute chains only; measured parity pins
per dtype in the slice-2c section below).

The specializer recognizes ``nn.MultiheadAttention``, functional SDPA, and the
decomposed ``baddbmm -> softmax -> bmm`` spelling. Eager HF-style attention
(GQA kv-expand -> fp32 matmuls -> ``where(mask)`` -> softmax), hand-decomposed
RMSNorm (pow/mean/rsqrt chains), and rotate-half RoPE (cat form and paired
slice writes) match none of those, so ``simplify`` used to report zero
structural events on graphs full of them. These tests pin the slice-1
contract: exactly one recorded diagnostic event per idiom present, with the
occurrence count in its description, and zero graph change.

Slice 2a (MKT-1325) teaches the specializer to rewrite a complete decomposed
RMSNorm chain to a fused ``F.rms_norm`` node when the chain's dtype behaviour
matches the fused op exactly (measured: ``aten.rms_norm`` computes in fp32
internally, so a no-cast fp16/bf16 chain changes numerics and must decline).
Rewritten chains emit one ``decomposed_rmsnorm_to_fused_rms_norm`` event and
the slice-1 diagnostic goes silent for them; declined chains stay in the
graph, are recorded with a ``rmsnorm_recognizer_declined`` event carrying the
reason, and keep their diagnostic.

Slice 2b (MKT-1329) teaches the specializer to rewrite paired slice-write
RoPE (complementary halves or interleaved even/odd ``copy_`` writes of
computed values into a fresh destination) to cat form (or stack+flatten for
interleaved), which is an exact assignment: emits one
``rope_slice_writes_to_cat`` / ``rope_interleaved_slice_writes_to_stack_flatten``
event, removes the writes (no ScatterND at export), and the slice-1 diagnostic
goes silent because neither the slice-write form nor the rotate-half cat form
(the rewritten cat's operands are the computed rotated halves, not negated
slices of one base) matches anymore. Declined groups stay in the graph,
recorded with ``rope_slice_write_recognizer_declined``, and keep their
diagnostic whenever the detector counts them.
"""

from __future__ import annotations

import math
import operator
from types import SimpleNamespace
from typing import Literal

import pytest
import torch
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F

import markat
from markat.config import AlgebraicConfig, QuantizationConfig, SimplificationConfig, StructuralConfig
from markat.structure.specializer import (
    _bounds_equal,
    _cast_target_dtype,
    _concrete_last_dim,
    _count_eager_attention_idioms,
    _count_rope_idioms,
    _diagnose_unlowered_idioms,
    _dim_is_last,
    _dims_equal,
    _evaluate_rmsnorm_chain,
    _expand_in_tensor_chain,
    _find_decomposed_rmsnorm_chains,
    _idiom_node_rank,
    _idiom_structural_key,
    _last_two_transpose_input,
    _mean_dim_is_last,
    _node_dtype,
    _node_shape,
    _rmsnorm_weight_mul,
    _slice_info,
)

EAGER_RULE = "eager_attention_idiom_unlowered"
RMSNORM_RULE = "rmsnorm_decomposed_idiom_unlowered"
ROPE_RULE = "rope_rotate_half_idiom_unlowered"
DIAGNOSTIC_RULES = (EAGER_RULE, RMSNORM_RULE, ROPE_RULE)
RMSNORM_REWRITE_RULE = "decomposed_rmsnorm_to_fused_rms_norm"
RMSNORM_DECLINE_RULE = "rmsnorm_recognizer_declined"
ROPE_REWRITE_RULE = "rope_slice_writes_to_cat"
ROPE_INTERLEAVED_RULE = "rope_interleaved_slice_writes_to_stack_flatten"
ROPE_DECLINE_RULE = "rope_slice_write_recognizer_declined"


def _struct_only_config(frontend: Literal["auto", "fx", "export"] = "auto") -> SimplificationConfig:
    return SimplificationConfig(
        frontend=frontend,
        algebraic=AlgebraicConfig(enabled=False),
        structural=StructuralConfig(enabled=True, block_size_q=32, block_size_kv=32),
        quantization=QuantizationConfig(enabled=False),
    )


def _diagnostics(report) -> list:
    return [event for event in report.rewrites if event.rule_name in DIAGNOSTIC_RULES]


def _by_rule(report, rule: str) -> list:
    return [event for event in report.rewrites if event.rule_name == rule]


# ---------------------------------------------------------------------------
# Fixtures mimicking the eager idioms (FX forms verified against ingest)
# ---------------------------------------------------------------------------


class _EagerGQAAttention(nn.Module):
    """HF eager attention: repeat_kv (expand+reshape) -> fp32 matmuls -> where -> softmax."""

    def _repeat_kv(self, x: torch.Tensor) -> torch.Tensor:
        batch, heads, seq, dim = x.shape
        return x[:, :, None, :, :].expand(batch, heads, 2, seq, dim).reshape(batch, heads * 2, seq, dim)

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        k_rep = self._repeat_kv(k)
        v_rep = self._repeat_kv(v)
        scores = torch.matmul(q.float(), k_rep.float().transpose(2, 3)) / math.sqrt(q.shape[-1])
        scores = torch.where(mask, scores, torch.full_like(scores, float("-inf")))
        attn = torch.softmax(scores, dim=-1)
        return torch.matmul(attn.to(v.dtype), v_rep)


class _EagerGQAAttentionNoExpand(nn.Module):
    """Same eager chain minus the kv-expand: explicitly NOT the GQA idiom."""

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        scores = torch.matmul(q.float(), k.float().transpose(2, 3)) / math.sqrt(q.shape[-1])
        scores = torch.where(mask, scores, torch.full_like(scores, float("-inf")))
        attn = torch.softmax(scores, dim=-1)
        return torch.matmul(attn.to(v.dtype), v)


class _EagerGQAAdditivePermute(nn.Module):
    """Additive-mask spelling: permute-K, ``scores + mask``, positive softmax dim, no cast."""

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        batch, heads, seq, dim = k.shape
        k_rep = k[:, :, None, :, :].expand(batch, heads, 2, seq, dim).reshape(batch, heads * 2, seq, dim)
        v_rep = v[:, :, None, :, :].expand(batch, heads, 2, seq, dim).reshape(batch, heads * 2, seq, dim)
        scores = torch.matmul(q.float(), k_rep.float().permute(0, 1, 3, 2))
        attn = torch.softmax(scores + mask, dim=3)
        return torch.matmul(attn, v_rep)


class _EagerAttentionNoAVMatmul(nn.Module):
    """Expand + QK^T + where + softmax, but the weights are returned, not mixed with V."""

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        heads, seq, dim = k.shape[1], k.shape[2], k.shape[3]
        k_rep = k[:, :, None, :, :].expand(k.shape[0], heads, 2, seq, dim).reshape(k.shape[0], heads * 2, seq, dim)
        scores = torch.matmul(q.float(), k_rep.float().transpose(2, 3))
        scores = torch.where(mask, scores, torch.full_like(scores, float("-inf")))
        return torch.softmax(scores, dim=-1)


class _DecomposedRMSNorm(nn.Module):
    """HF GemmaRMSNorm spelling: float pow(2) -> mean -> rsqrt(m + eps) -> mul -> weight."""

    def __init__(self, dim: int = 16) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        mean_square = xf.pow(2).mean(dim=-1, keepdim=True)
        xf = xf * torch.rsqrt(mean_square + 1e-6)
        return (self.weight * xf).to(x.dtype)


class _DecomposedRMSNormInvSqrt(nn.Module):
    """Second spelling: (x * x) mean -> sqrt -> 1/sqrt -> mul."""

    def __init__(self, dim: int = 16) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean_square = (x * x).mean(dim=-1, keepdim=True)
        return x * (1.0 / torch.sqrt(mean_square + 1e-6)) * self.weight


class _DecomposedRMSNormPositiveDim(nn.Module):
    """Same decomposed chain with the mean over explicit dim=2 on a 3-D input."""

    def __init__(self, dim: int = 16) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        mean_square = xf.pow(2).mean(dim=2, keepdim=True)
        return self.weight * (xf * torch.rsqrt(mean_square + 1e-6))


class _ManualLayerNorm(nn.Module):
    """Decomposed LayerNorm: mean-centered squares. NOT the RMSNorm chain."""

    def __init__(self, dim: int = 16) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(dim))
        self.bias = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=-1, keepdim=True)
        centered = x - mean
        var = (centered * centered).mean(dim=-1, keepdim=True)
        return centered * torch.rsqrt(var + 1e-5) * self.weight + self.bias


class _RMSNormChainNoMultiplyBack(nn.Module):
    """mean-of-squares + rsqrt with no multiply by the input: incomplete pattern."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6)


class _DecomposedRMSNormNoWeight(nn.Module):
    """Gemma spelling without the gamma multiply: fused form takes weight=None."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        mean_square = xf.pow(2).mean(dim=-1, keepdim=True)
        return (xf * torch.rsqrt(mean_square + 1e-6)).to(x.dtype)


class _DecomposedRMSNormNoEps(nn.Module):
    """No eps add in the chain: the fused form must use eps=0.0, not a default."""

    def __init__(self, dim: int = 16) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean_square = (x * x).mean(dim=-1, keepdim=True)
        return x * torch.rsqrt(mean_square) * self.weight


class _DecomposedRMSNormMultiConsumer(nn.Module):
    """The normalized tensor feeds both the gamma multiply and a residual add."""

    def __init__(self, dim: int = 16) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        mean_square = xf.pow(2).mean(dim=-1, keepdim=True)
        normalized = xf * torch.rsqrt(mean_square + 1e-6)
        return (normalized * self.weight + normalized).to(x.dtype)


class _DecomposedRMSNormTensorEps(nn.Module):
    """Eps arrives as a 0-dim tensor buffer, not a scalar: recognizer must decline."""

    def __init__(self, dim: int = 16) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(dim))
        self.register_buffer("eps", torch.tensor(1e-6))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean_square = (x * x).mean(dim=-1, keepdim=True)
        return x * torch.rsqrt(mean_square + self.eps) * self.weight


class _NoCastDecomposedRMSNorm(nn.Module):
    """No-cast chain whose weight/input dtypes are set by the fixture caller."""

    def __init__(self, dim: int = 16, dtype: torch.dtype = torch.float32) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(dim, dtype=dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean_square = (x * x).mean(dim=-1, keepdim=True)
        return x * torch.rsqrt(mean_square + 1e-6) * self.weight


class _DecomposedRMSNormBroadcastWeight(nn.Module):
    """Gamma stored as (1, dim): decomposed mul broadcasts, fused rms_norm cannot."""

    def __init__(self, dim: int = 16) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(1, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        mean_square = xf.pow(2).mean(dim=-1, keepdim=True)
        return (self.weight * (xf * torch.rsqrt(mean_square + 1e-6))).to(x.dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


class _RoPECAT(nn.Module):
    """Rotate-half RoPE in cat form: (x * cos) + (rotate_half(x) * sin)."""

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        return (x * cos) + (_rotate_half(x) * sin)


class _RoPESliceWrites(nn.Module):
    """Rotate-half RoPE as paired slice writes into a clone (ScatterND in ONNX)."""

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        out = x.clone()
        half = x.shape[-1] // 2
        x1 = x[..., :half]
        x2 = x[..., half:]
        out[..., :half] = x1 * cos[..., :half] - x2 * sin[..., :half]
        out[..., half:] = x2 * cos[..., half:] + x1 * sin[..., half:]
        return out


class _RoPEInterleavedSliceWrites(nn.Module):
    """Interleaved RoPE as paired strided slice writes into an empty tensor."""

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        out[..., 0::2] = x[..., 0::2] * cos[..., 0::2] - x[..., 1::2] * sin[..., 0::2]
        out[..., 1::2] = x[..., 0::2] * sin[..., 1::2] + x[..., 1::2] * cos[..., 1::2]
        return out


class _RoPEChunkCat(nn.Module):
    """Rotate-half via chunk instead of slices (MKT-1340 chunk-cat form)."""

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=-1)
        rotated = torch.cat((-x2, x1), dim=-1)
        return (x * cos) + (rotated * sin)


class _SingleSliceWrite(nn.Module):
    """One slice write only: incomplete paired-write pattern."""

    def forward(self, x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        out = x.clone()
        half = x.shape[-1] // 2
        out[..., :half] = x[..., :half] * scale[..., :half]
        return out


class _SDPAModule(nn.Module):
    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)


class _LayerNormModule(nn.Module):
    def __init__(self, dim: int = 16) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x)


class _RMSNormModule(nn.Module):
    def __init__(self, dim: int = 16) -> None:
        super().__init__()
        self.norm = nn.RMSNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x)


class _FunctionalRMSNorm(nn.Module):
    """Fused F.rms_norm op: already a single norm op, not the decomposed chain."""

    def __init__(self, dim: int = 16) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, (x.shape[-1],), self.weight, 1e-6)


class _EagerBlock(nn.Module):
    """Combined block: decomposed RMSNorm + eager GQA (RoPE on q/k) in one graph."""

    def __init__(self, dim: int = 16) -> None:
        super().__init__()
        self.norm = _DecomposedRMSNorm(dim)
        self.attn = _EagerGQAAttention()

    def forward(self, x: torch.Tensor, mask: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        h4 = h[:, None, :, :]
        q = (h4 * cos) + (_rotate_half(h4) * sin)
        # kv source: the normalized hidden state broadcast to 2 kv heads, then
        # repeat_kv inside the attention expands them to q's 4 heads.
        k = h4.expand(-1, 2, -1, -1) * 1.0
        v = h4.expand(-1, 2, -1, -1) * 1.0
        q4 = q.expand(-1, 4, -1, -1)
        return self.attn(q4, k, v, mask)


def _attn_inputs():
    q = torch.randn(2, 4, 8, 16)
    k = torch.randn(2, 2, 8, 16)
    v = torch.randn(2, 2, 8, 16)
    mask = torch.rand(2, 1, 8, 8) > 0.5
    return q, k, v, mask


# ---------------------------------------------------------------------------
# Eager attention diagnostic
# ---------------------------------------------------------------------------


def test_eager_gqa_attention_detector_counts_raw_and_simplify_rewrites() -> None:
    """Slice 2c: the raw ingested chain still counts once for the detector;
    simplify now lowers it to SDPA (one rewrite event, diagnostic silent)."""
    from markat.frontend.ingest import ingest_model

    torch.manual_seed(1320)
    model = _EagerGQAAttention().eval()
    inputs = _attn_inputs()
    raw = ingest_model(model, example_inputs=inputs, frontend="auto")
    raw_events = _diagnose_unlowered_idioms(raw)
    assert [event.rule_name for event in raw_events] == [EAGER_RULE]
    assert "1 eager-attention occurrence(s)" in raw_events[0].description
    gm, report = markat.simplify(model, example_inputs=inputs, config=_struct_only_config())
    _assert_eager_sdpa_rewritten(gm, report)
    with torch.no_grad():
        assert _sqnr_db(model(*inputs), gm(*inputs)) >= _SDPA_FP32_SQNR_PIN_DB
    lowered = {"DecomposedFastAttention", "BlockSparseAttention", "BlockSparseSDPAFunction"}
    assert not any(type(mod).__name__ in lowered for mod in gm.modules())


def test_eager_gqa_attention_export_frontend_rewrites_to_sdpa() -> None:
    """The aten (torch.export) spelling of the same idiom rewrites too."""
    torch.manual_seed(1321)
    model = _EagerGQAAttention().eval()
    inputs = _attn_inputs()
    gm, report = markat.simplify(model, example_inputs=inputs, config=_struct_only_config(frontend="export"))
    _assert_eager_sdpa_rewritten(gm, report)
    with torch.no_grad():
        assert _sqnr_db(model(*inputs), gm(*inputs)) >= _SDPA_FP32_SQNR_PIN_DB


def test_eager_gqa_attention_two_occurrences_both_rewrite() -> None:
    torch.manual_seed(1322)

    class _TwoBranches(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.attn = _EagerGQAAttention()

        def forward(self, q, k, v, mask):
            return self.attn(q, k, v, mask) + self.attn(q, k, v, mask)

    model = _TwoBranches().eval()
    inputs = _attn_inputs()
    gm, report = markat.simplify(model, example_inputs=inputs, config=_struct_only_config())
    assert len(_by_rule(report, EAGER_SDPA_RULE)) == 2
    assert _by_rule(report, EAGER_RULE) == []
    assert len(_sdpa_nodes(gm)) == 2
    with torch.no_grad():
        assert _sqnr_db(model(*inputs), gm(*inputs)) >= _SDPA_FP32_SQNR_PIN_DB


def test_eager_gqa_additive_mask_permute_variant_rewrites_to_sdpa() -> None:
    """Additive mask + permute-K + direct softmax->matmul spelling rewrites too."""
    torch.manual_seed(1330)
    model = _EagerGQAAdditivePermute().eval()
    q, k, v, _mask = _attn_inputs()
    raw_mask = torch.rand(2, 1, 8, 8) > 0.5
    additive = torch.where(raw_mask, torch.zeros(2, 1, 8, 8), torch.full((2, 1, 8, 8), float("-inf")))
    inputs = (q, k, v, additive)
    gm, report = markat.simplify(model, example_inputs=inputs, config=_struct_only_config())
    _assert_eager_sdpa_rewritten(gm, report)
    with torch.no_grad():
        assert _sqnr_db(model(*inputs), gm(*inputs)) >= _SDPA_FP32_SQNR_PIN_DB


def test_eager_attention_without_kv_expand_is_not_diagnosed() -> None:
    """Boundary: the masked-manual-softmax spelling (no kv expand) stays silent."""
    model = _EagerGQAAttentionNoExpand().eval()
    q, k, v, mask = _attn_inputs()
    inputs = (q[:, :2], k, v, mask)
    gm, report = markat.simplify(model, example_inputs=inputs, config=_struct_only_config())
    assert _by_rule(report, EAGER_RULE) == []
    with torch.no_grad():
        assert torch.allclose(model(*inputs), gm(*inputs), atol=1e-6)


def test_eager_attention_without_av_matmul_is_not_diagnosed() -> None:
    """Boundary: softmax weights returned directly are not a complete attention idiom."""
    model = _EagerAttentionNoAVMatmul().eval()
    _, report = markat.simplify(model, example_inputs=_attn_inputs(), config=_struct_only_config())
    assert _by_rule(report, EAGER_RULE) == []


def test_sdpa_graph_has_no_eager_attention_diagnostic() -> None:
    """False-positive pin: functional SDPA present -> no eager-attention diagnostic."""
    model = _SDPAModule().eval()
    q, _, _, mask = _attn_inputs()
    gm, report = markat.simplify(model, example_inputs=(q, q, q, mask), config=_struct_only_config())
    assert _by_rule(report, EAGER_RULE) == []
    assert _diagnostics(report) == []


# ---------------------------------------------------------------------------
# Decomposed RMSNorm diagnostic
# ---------------------------------------------------------------------------


def _fused_rmsnorm_nodes(gm) -> list:
    return [
        node
        for node in gm.graph.nodes
        if node.op == "call_function" and getattr(node.target, "__name__", "") == "rms_norm"
    ]


def _chain_nodes_present(gm) -> bool:
    names = {getattr(node.target, "__name__", str(node.target)) for node in gm.graph.nodes}
    return bool(names & {"rsqrt", "pow", "mean", "sqrt", "reciprocal"})


def test_decomposed_rmsnorm_pow_rsqrt_rewrites_to_fused() -> None:
    """MKT-1325: the Gemma pow/rsqrt chain becomes one F.rms_norm node.

    Failing-first pin for slice 2a: pre-recognizer this graph kept the chain
    and emitted the slice-1 diagnostic instead of a rewrite event.
    """
    torch.manual_seed(1323)
    model = _DecomposedRMSNorm().eval()
    x = torch.randn(2, 8, 16)
    gm, report = markat.simplify(model, example_inputs=(x,), config=_struct_only_config())
    rewrites = _by_rule(report, RMSNORM_REWRITE_RULE)
    assert len(rewrites) == 1
    assert _by_rule(report, RMSNORM_RULE) == []
    assert _by_rule(report, RMSNORM_DECLINE_RULE) == []
    fused = _fused_rmsnorm_nodes(gm)
    assert len(fused) == 1
    # eps is carried into the fused call, never replaced by an op default.
    assert fused[0].args[3] == 1e-6
    assert not _chain_nodes_present(gm)
    with torch.no_grad():
        max_abs = float((model(x) - gm(x)).abs().max())
    # Measured on CPU aten.rms_norm (fp32): bitwise 0.0; pin the measured bound.
    assert max_abs <= 1e-6
    # MKT-1312: the gamma Parameter stays reachable under its original name.
    assert torch.equal(gm.state_dict()["weight"], model.state_dict()["weight"])


def test_decomposed_rmsnorm_inv_sqrt_spelling_rewrites_to_fused() -> None:
    """The (x*x) -> mean -> sqrt -> 1/sqrt spelling, auto and export frontends."""
    torch.manual_seed(1324)
    model = _DecomposedRMSNormInvSqrt().eval()
    x = torch.randn(2, 8, 16)
    for frontend in ("auto", "export"):
        gm, report = markat.simplify(model, example_inputs=(x,), config=_struct_only_config(frontend))
        assert len(_by_rule(report, RMSNORM_REWRITE_RULE)) == 1, frontend
        assert _by_rule(report, RMSNORM_RULE) == [], frontend
        assert len(_fused_rmsnorm_nodes(gm)) == 1, frontend
        with torch.no_grad():
            assert torch.allclose(model(x), gm(x), atol=1e-6), frontend


def test_decomposed_rmsnorm_positive_mean_dim_rewrites_to_fused() -> None:
    torch.manual_seed(1331)
    model = _DecomposedRMSNormPositiveDim().eval()
    x = torch.randn(2, 8, 16)
    gm, report = markat.simplify(model, example_inputs=(x,), config=_struct_only_config())
    assert len(_by_rule(report, RMSNORM_REWRITE_RULE)) == 1
    with torch.no_grad():
        assert torch.allclose(model(x), gm(x), atol=1e-6)


def test_decomposed_rmsnorm_no_weight_and_no_eps_rewrite() -> None:
    """Weight-absent chains fuse with weight=None; eps-absent chains fuse with eps=0."""
    torch.manual_seed(1333)
    x = torch.randn(2, 8, 16)

    model = _DecomposedRMSNormNoWeight().eval()
    gm, report = markat.simplify(model, example_inputs=(x,), config=_struct_only_config())
    assert len(_by_rule(report, RMSNORM_REWRITE_RULE)) == 1
    fused = _fused_rmsnorm_nodes(gm)
    assert len(fused) == 1
    assert fused[0].args[2] is None
    with torch.no_grad():
        assert torch.allclose(model(x), gm(x), atol=1e-6)

    model = _DecomposedRMSNormNoEps().eval()
    gm, report = markat.simplify(model, example_inputs=(x,), config=_struct_only_config())
    assert len(_by_rule(report, RMSNORM_REWRITE_RULE)) == 1
    fused = _fused_rmsnorm_nodes(gm)
    assert len(fused) == 1
    assert fused[0].args[3] == 0.0
    with torch.no_grad():
        assert torch.allclose(model(x), gm(x), atol=1e-6)


def test_fused_rmsnorm_semantics_match_decomposed_per_dtype() -> None:
    """Direct torch pin of the slice-2a numerics contract (no simplify involved).

    Measured (torch 2.13 CPU, dim=16, scale-3 inputs): aten.rms_norm computes
    in fp32 internally. Against the fp32-upcast Gemma chain it is bitwise
    equal in fp32, fp16 and bf16; against a no-cast fp16 chain it differs by
    ~1 ulp (max abs 1.953e-03 at scale 3, SQNR ~68 dB) -- which is exactly
    why the recognizer declines no-cast fp16/bf16 chains instead of rewriting
    them.
    """
    dim, eps = 16, 1e-6
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        torch.manual_seed(42)
        x = (torch.randn(2, 8, dim) * 3).to(dtype)
        torch.manual_seed(43)
        w = torch.randn(dim)  # fp32 gamma, as in a Gemma-style fp32 parameter

        def _gemma(t: torch.Tensor) -> torch.Tensor:
            xf = t.float()
            return (w * (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps))).to(t.dtype)

        fused = F.rms_norm(x.float(), (dim,), w, eps).to(dtype)
        assert torch.equal(_gemma(x), fused), dtype

        def _nocast(t: torch.Tensor) -> torch.Tensor:
            xf = t  # noqa: B023 - closure over loop dtype is intentional
            return xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps) * w.to(t.dtype)

        direct = F.rms_norm(x, (dim,), w.to(dtype), eps)
        diff = float((_nocast(x).float() - direct.float()).abs().max())
        if dtype == torch.float32:
            assert diff == 0.0
        else:
            assert 0.0 < diff <= (2**-8 if dtype == torch.float16 else 2**-6), (dtype, diff)


def test_decomposed_rmsnorm_fp16_upcast_chain_rewrites() -> None:
    """Gemma spelling fed fp16: the explicit .float() upcast stays in the graph
    as the fused op's input, so fp32 compute (and the fp16 cast-back) is kept."""
    torch.manual_seed(1334)
    model = _DecomposedRMSNorm().eval()  # fp32 weight parameter
    x = torch.randn(2, 8, 16).half()
    gm, report = markat.simplify(model, example_inputs=(x,), config=_struct_only_config())
    assert len(_by_rule(report, RMSNORM_REWRITE_RULE)) == 1
    assert _by_rule(report, RMSNORM_RULE) == []
    with torch.no_grad():
        assert torch.equal(model(x), gm(x))


def test_nocast_fp16_chain_declines_upcast_mismatch() -> None:
    """No-cast fp16 chain: fused rms_norm would upcast internally and change
    numerics (see the semantics pin), so the recognizer declines, records the
    reason, leaves the chain in place, and the diagnostic keeps firing."""
    torch.manual_seed(1335)
    model = _NoCastDecomposedRMSNorm(dtype=torch.float16).eval()
    x = torch.randn(2, 8, 16).half()
    gm, report = markat.simplify(model, example_inputs=(x,), config=_struct_only_config())
    declines = _by_rule(report, RMSNORM_DECLINE_RULE)
    assert len(declines) == 1
    assert "upcast" in declines[0].description
    assert _by_rule(report, RMSNORM_REWRITE_RULE) == []
    assert len(_by_rule(report, RMSNORM_RULE)) == 1
    assert _chain_nodes_present(gm)
    with torch.no_grad():
        assert torch.equal(model(x), gm(x))


def test_nocast_fp32_chain_rewrites() -> None:
    """Same no-cast spelling in fp32: compute dtype already matches the fused op."""
    torch.manual_seed(1336)
    model = _NoCastDecomposedRMSNorm(dtype=torch.float32).eval()
    x = torch.randn(2, 8, 16)
    gm, report = markat.simplify(model, example_inputs=(x,), config=_struct_only_config())
    assert len(_by_rule(report, RMSNORM_REWRITE_RULE)) == 1
    with torch.no_grad():
        assert torch.allclose(model(x), gm(x), atol=1e-6)


def test_multi_consumer_intermediate_declines() -> None:
    """Extra consumer of the normalized tensor: rewriting would fork semantics."""
    torch.manual_seed(1337)
    model = _DecomposedRMSNormMultiConsumer().eval()
    x = torch.randn(2, 8, 16)
    gm, report = markat.simplify(model, example_inputs=(x,), config=_struct_only_config())
    declines = _by_rule(report, RMSNORM_DECLINE_RULE)
    assert len(declines) == 1
    assert "outside" in declines[0].description
    assert _fused_rmsnorm_nodes(gm) == []
    assert len(_by_rule(report, RMSNORM_RULE)) == 1
    with torch.no_grad():
        assert torch.allclose(model(x), gm(x), atol=1e-6)


def test_tensor_eps_declines() -> None:
    """Eps as a tensor operand is not a scalar constant the fused op can carry."""
    torch.manual_seed(1338)
    model = _DecomposedRMSNormTensorEps().eval()
    x = torch.randn(2, 8, 16)
    gm, report = markat.simplify(model, example_inputs=(x,), config=_struct_only_config())
    declines = _by_rule(report, RMSNORM_DECLINE_RULE)
    assert len(declines) == 1
    assert "eps" in declines[0].description
    assert _fused_rmsnorm_nodes(gm) == []
    with torch.no_grad():
        assert torch.allclose(model(x), gm(x), atol=1e-6)


def test_weight_dtype_and_shape_mismatch_decline() -> None:
    """fp16 gamma under an fp32-upcast chain, and a (1, dim) gamma, both decline."""
    torch.manual_seed(1339)
    x = torch.randn(2, 8, 16)

    model = _DecomposedRMSNorm().eval()
    model.weight = nn.Parameter(model.weight.detach().half())
    gm, report = markat.simplify(model, example_inputs=(x,), config=_struct_only_config())
    declines = _by_rule(report, RMSNORM_DECLINE_RULE)
    assert len(declines) == 1
    assert "weight dtype" in declines[0].description
    assert _fused_rmsnorm_nodes(gm) == []
    with torch.no_grad():
        assert torch.allclose(model(x), gm(x), atol=1e-6)

    model = _DecomposedRMSNormBroadcastWeight().eval()
    gm, report = markat.simplify(model, example_inputs=(x,), config=_struct_only_config())
    declines = _by_rule(report, RMSNORM_DECLINE_RULE)
    assert len(declines) == 1
    assert "weight shape" in declines[0].description
    assert _fused_rmsnorm_nodes(gm) == []
    with torch.no_grad():
        assert torch.allclose(model(x), gm(x), atol=1e-6)


class _DecomposedRMSNormScaledInv(nn.Module):
    """2/sqrt spelling: detector counts it, recognizer declines (scale != 1)."""

    def __init__(self, dim: int = 16) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean_square = (x * x).mean(dim=-1, keepdim=True)
        return x * (2.0 / torch.sqrt(mean_square + 1e-6)) * self.weight


class _DecomposedRMSNormNoKeepdim(nn.Module):
    """Mean without keepdim: inverse-RMS broadcast is not a last-dim norm."""

    def __init__(self, dim: int = 16) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean_square = (x * x).mean(dim=-1)
        return x * torch.rsqrt(mean_square + 1e-6) * self.weight


class _DecomposedRMSNormNegativeEps(nn.Module):
    """Negative scalar eps: fused rms_norm cannot represent the chain."""

    def __init__(self, dim: int = 16) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean_square = (x * x).mean(dim=-1, keepdim=True)
        return x * torch.rsqrt(mean_square + (-1e-7)) * self.weight


class _DecomposedRMSNormComputedWeight(nn.Module):
    """Gamma produced by a runtime multiply: not a parameter/placeholder node."""

    def forward(self, x: torch.Tensor, gamma: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        mean_square = xf.pow(2).mean(dim=-1, keepdim=True)
        return ((gamma * 2.0) * (xf * torch.rsqrt(mean_square + 1e-6))).to(x.dtype)


def test_scaled_inv_no_keepdim_and_negative_eps_decline() -> None:
    """Scale, keepdim, and eps-value gates each decline with their reason recorded."""
    torch.manual_seed(1340)
    x = torch.randn(2, 8, 16)
    cases = (
        (_DecomposedRMSNormScaledInv().eval(), x, "scale is not 1.0"),
        (_DecomposedRMSNormNegativeEps().eval(), x, "eps"),
    )
    for model, example, fragment in cases:
        gm, report = markat.simplify(model, example_inputs=(example,), config=_struct_only_config())
        declines = _by_rule(report, RMSNORM_DECLINE_RULE)
        assert len(declines) == 1, fragment
        assert fragment in declines[0].description, fragment
        assert _fused_rmsnorm_nodes(gm) == []
        with torch.no_grad():
            assert torch.allclose(model(example), gm(example), atol=1e-6)

    # Square input so the no-keepdim broadcast executes in the original model.
    model = _DecomposedRMSNormNoKeepdim().eval()
    square_x = torch.randn(16, 16)
    gm, report = markat.simplify(model, example_inputs=(square_x,), config=_struct_only_config())
    declines = _by_rule(report, RMSNORM_DECLINE_RULE)
    assert len(declines) == 1
    assert "keepdim" in declines[0].description
    assert len(_by_rule(report, RMSNORM_RULE)) == 1
    with torch.no_grad():
        assert torch.allclose(model(square_x), gm(square_x), atol=1e-6)


def test_computed_weight_declines() -> None:
    """A gamma computed at runtime is not a parameter node the fused op can carry."""
    torch.manual_seed(1341)
    model = _DecomposedRMSNormComputedWeight().eval()
    x = torch.randn(2, 8, 16)
    gamma = torch.randn(16)
    gm, report = markat.simplify(model, example_inputs=(x, gamma), config=_struct_only_config())
    declines = _by_rule(report, RMSNORM_DECLINE_RULE)
    assert len(declines) == 1
    assert "computed tensor" in declines[0].description
    assert _fused_rmsnorm_nodes(gm) == []
    with torch.no_grad():
        assert torch.allclose(model(x, gamma), gm(x, gamma), atol=1e-6)


def test_recognizer_entrypoint_declines_unknown_dtype_on_raw_graph() -> None:
    """Standalone specializer entrypoint on a raw traced graph (no propagated
    dtype metadata): a no-cast chain declines as dtype-unknown rather than
    guessing, and the detector diagnostic still fires for it."""
    from markat.frontend.ingest import ingest_model
    from markat.structure.specializer import run_structural_specialization

    torch.manual_seed(1342)
    model = _NoCastDecomposedRMSNorm().eval()
    x = torch.randn(2, 8, 16)
    gm = ingest_model(model, example_inputs=(x,), frontend="auto")
    events = run_structural_specialization(gm, StructuralConfig(enabled=True), {}, {})
    declines = [e for e in events if e.rule_name == RMSNORM_DECLINE_RULE]
    assert len(declines) == 1
    assert "dtype unknown" in declines[0].description
    assert [e.rule_name for e in events if e.rule_name == RMSNORM_RULE] == [RMSNORM_RULE]
    assert _fused_rmsnorm_nodes(gm) == []


class _DecomposedRMSNormCastBeforeGamma(nn.Module):
    """Normalized fp32 tensor cast to fp16 before the fp16 gamma multiply.

    The gamma multiply is reached through casts, so the recognizer must walk
    the cast path (not decline it as a multi-consumer chain) and then decline
    on the cast-before-gamma dtype check, which fires before the gamma dtype
    check (fp16 gamma under fp32 compute)."""

    def __init__(self, dim: int = 16) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(dim, dtype=torch.float16))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        mean_square = xf.pow(2).mean(dim=-1, keepdim=True)
        # Two casts on the path to the gamma multiply: the walk must not
        # lose the first cast and misreport a multi-consumer decline.
        return (xf * torch.rsqrt(mean_square + 1e-6)).half().float() * self.weight


def test_cast_before_gamma_walks_path_then_declines_on_cast_dtype() -> None:
    torch.manual_seed(1343)
    model = _DecomposedRMSNormCastBeforeGamma().eval()
    x = torch.randn(2, 8, 16)
    gm, report = markat.simplify(model, example_inputs=(x,), config=_struct_only_config())
    declines = _by_rule(report, RMSNORM_DECLINE_RULE)
    assert len(declines) == 1
    assert "cast-before-gamma" in declines[0].description
    assert _fused_rmsnorm_nodes(gm) == []
    assert len(_by_rule(report, RMSNORM_RULE)) == 1
    with torch.no_grad():
        assert torch.allclose(model(x), gm(x), atol=1e-6)


class _DecomposedRMSNormLossyCastBeforeGamma(nn.Module):
    """fp32 gamma reached through a lossy ``.half().float()`` cast.

    Regression for the MKT-1325 round-1 review finding: the cast path to the
    gamma multiply was successor-linked but never dtype-checked, so this
    chain rewrote with the rounding silently deleted (max abs diff ~1.3e-03
    on CPU). The cast-before-gamma casts must decline exactly like junction
    casts, leaving the graph bitwise unchanged."""

    def __init__(self, dim: int = 16) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        mean_square = xf.pow(2).mean(dim=-1, keepdim=True)
        return (xf * torch.rsqrt(mean_square + 1e-6)).half().float() * self.weight


def test_lossy_cast_before_fp32_gamma_declines_and_preserves_outputs() -> None:
    torch.manual_seed(1344)
    model = _DecomposedRMSNormLossyCastBeforeGamma().eval()
    x = torch.randn(2, 8, 16)
    gm, report = markat.simplify(model, example_inputs=(x,), config=_struct_only_config())
    declines = _by_rule(report, RMSNORM_DECLINE_RULE)
    assert len(declines) == 1
    assert "cast-before-gamma" in declines[0].description
    assert _by_rule(report, RMSNORM_REWRITE_RULE) == []
    assert _fused_rmsnorm_nodes(gm) == []
    assert len(_by_rule(report, RMSNORM_RULE)) == 1
    with torch.no_grad():
        assert torch.equal(model(x), gm(x))


def test_rewritten_rmsnorm_exports_to_same_onnx_form() -> None:
    """Exporter pin: the rewritten graph exports to the identical decomposed
    ONNX op list as the original decomposed model (the dynamo exporter
    decomposes ``rms_norm``), and ORT execution matches the torch original."""
    import tempfile

    import onnxruntime as ort

    torch.manual_seed(1345)
    model = _DecomposedRMSNorm().eval()
    x = torch.randn(2, 8, 16)
    gm, report = markat.simplify(model, example_inputs=(x,), config=_struct_only_config())
    assert len(_by_rule(report, RMSNORM_REWRITE_RULE)) == 1

    with tempfile.TemporaryDirectory() as tmp:
        orig_proto, _ = markat.export_onnx(model, (x,), output_path=f"{tmp}/orig.onnx", verify_ort=False)
        fused_proto, _ = markat.export_onnx(gm, (x,), output_path=f"{tmp}/fused.onnx", verify_ort=False)
        assert [n.op_type for n in fused_proto.graph.node] == [n.op_type for n in orig_proto.graph.node]
        assert "Pow" in [n.op_type for n in fused_proto.graph.node]
        sess = ort.InferenceSession(f"{tmp}/fused.onnx", providers=["CPUExecutionProvider"])
        ort_out = sess.run(None, {sess.get_inputs()[0].name: x.numpy()})[0]
    with torch.no_grad():
        max_abs = float((torch.from_numpy(ort_out) - model(x)).abs().max())
    assert max_abs <= 1e-5


def test_rmsnorm_decomposition_table_matches_fused_and_rms_ops() -> None:
    """MKT-1333: Markat supplies its own aten decomposition for the fused op.

    The dynamo ONNX exporter on torch 2.11 has no ONNX function or
    decomposition for ``aten._fused_rms_norm`` below opset 23 (upstream
    pytorch/pytorch#168306), so an ExportedProgram whose graph contains that
    node dies with a ConversionError at translation time. Markat therefore
    registers/passes a plain-ops decomposition whose semantics match the
    fused op exactly: fp32 computation (fp16/bf16 upcast, fp64 stays fp64),
    mean of squares over the trailing ``normalized_shape`` dims, ``+ eps``
    (finfo eps when ``eps is None``, matching the aten kernel), ``rsqrt``,
    multiply by the input, multiply by the gamma when present, cast back to
    the input dtype, and the ``(out, inv_rms)`` tuple the aten schema
    returns (``inv_rms`` stays in the computation dtype).
    """
    from markat.exporter.onnx_export import (
        _decompose_fused_rms_norm,
        _decompose_rms_norm,
        _model_contains_rms_norm,
        _rms_norm_decomposition_table,
    )

    table = _rms_norm_decomposition_table()
    assert set(table) == {
        torch.ops.aten._fused_rms_norm.default,
        torch.ops.aten.rms_norm.default,
    }
    assert table[torch.ops.aten._fused_rms_norm.default] is _decompose_fused_rms_norm
    assert table[torch.ops.aten.rms_norm.default] is _decompose_rms_norm

    for dtype in (torch.float32, torch.float16, torch.bfloat16, torch.float64):
        for has_weight in (True, False):
            for eps in (1e-6, None):
                torch.manual_seed(13330)
                x = (torch.randn(2, 3, 16) * 3).to(dtype)
                w = torch.randn(16).to(dtype) if has_weight else None
                expected_out, expected_inv = torch.ops.aten._fused_rms_norm.default(
                    x, [16], w, eps
                )
                out, inv_rms = _decompose_fused_rms_norm(x, [16], w, eps)
                assert torch.equal(out, expected_out), (dtype, has_weight, eps)
                assert torch.equal(inv_rms, expected_inv), (dtype, has_weight, eps)
                assert torch.equal(
                    _decompose_rms_norm(x, [16], w, eps),
                    F.rms_norm(x, (16,), w, eps),
                ), (dtype, has_weight, eps)

    # Multi-dim normalized_shape reduces over the trailing dims.
    torch.manual_seed(13331)
    x = torch.randn(2, 4, 8)
    w = torch.randn(4, 8)
    expected_out, expected_inv = torch.ops.aten._fused_rms_norm.default(
        x, [4, 8], w, 1e-5
    )
    out, inv_rms = _decompose_fused_rms_norm(x, [4, 8], w, 1e-5)
    assert torch.equal(out, expected_out)
    assert torch.equal(inv_rms, expected_inv)

    # Detection gates the pre-decomposition: recognizer output and nn.RMSNorm
    # are detected, unrelated modules are not.
    torch.manual_seed(13332)
    model = _DecomposedRMSNorm().eval()
    gm, _report = markat.simplify(
        model, example_inputs=(torch.randn(2, 8, 16),), config=_struct_only_config()
    )
    assert _model_contains_rms_norm(gm)
    assert _model_contains_rms_norm(nn.RMSNorm(16).eval())
    assert not _model_contains_rms_norm(nn.Linear(4, 4).eval())


def test_rewritten_rmsnorm_export_paths_decompose_fused_op(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MKT-1333 e2e: the recognizer graph exports on both dynamo routes.

    Route 1 is ``markat.export_onnx`` on the simplified FX graph (the
    ``export_hoisted_bundle`` scene/step route delegates to it); a
    call-through spy on ``torch.onnx.export`` pins that the exporter receives
    an ExportedProgram already decomposed by Markat, never a graph carrying
    ``aten.rms_norm``/``aten._fused_rms_norm``. Route 2 is the raw
    ``torch.export.export -> run_decompositions -> torch.onnx.export``
    sequence a bundle consumer performs on an ExportedProgram. Both routes
    must produce the decomposed Pow/ReduceMean/... ONNX form with ORT parity
    against the decomposed original. The Gemma fp32-upcast fixture (the
    firing case) and the no-weight fixture both run.
    """
    import tempfile

    import onnxruntime as ort

    from markat.exporter.onnx_export import _rms_norm_decomposition_table

    seen: list[object] = []
    real_onnx_export = torch.onnx.export

    def _spy(*args: object, **kwargs: object) -> object:
        seen.append(args[0] if args else kwargs.get("model"))
        return real_onnx_export(*args, **kwargs)

    monkeypatch.setattr(torch.onnx, "export", _spy)

    cases: list[tuple[nn.Module, torch.Tensor, object]] = []
    for make in (_DecomposedRMSNorm, _DecomposedRMSNormNoWeight):
        torch.manual_seed(13333)
        model = make().eval()
        x = torch.randn(2, 8, 16)
        gm, report = markat.simplify(
            model, example_inputs=(x,), config=_struct_only_config()
        )
        assert len(_by_rule(report, RMSNORM_REWRITE_RULE)) == 1
        cases.append((model, x, gm))

    with tempfile.TemporaryDirectory() as tmp:
        for idx, (model, x, gm) in enumerate(cases):
            seen.clear()
            proto, _rep = markat.export_onnx(
                gm, (x,), output_path=f"{tmp}/m{idx}.onnx", verify_ort=False
            )
            assert len(seen) == 1
            assert isinstance(seen[0], torch.export.ExportedProgram), type(seen[0])
            ep_targets = [str(node.target) for node in seen[0].graph_module.graph.nodes]
            assert not any("rms_norm" in target for target in ep_targets), ep_targets
            proto_ops = [n.op_type for n in proto.graph.node]
            assert "Pow" in proto_ops and "RMSNorm" not in proto_ops
            sess = ort.InferenceSession(
                f"{tmp}/m{idx}.onnx", providers=["CPUExecutionProvider"]
            )
            ort_out = sess.run(None, {sess.get_inputs()[0].name: x.numpy()})[0]
            with torch.no_grad():
                eager = model(x)
            max_abs = float((torch.from_numpy(ort_out) - eager).abs().max())
            assert max_abs <= 1e-5, max_abs

            ep = torch.export.export(gm, (x,), strict=False)
            decomposed_ep = ep.run_decompositions(_rms_norm_decomposition_table())
            dep_targets = [
                str(node.target)
                for node in decomposed_ep.graph_module.graph.nodes
                if node.op == "call_function"
            ]
            assert not any("rms_norm" in target for target in dep_targets), dep_targets
            assert any("pow" in target for target in dep_targets), dep_targets
            torch.onnx.export(
                decomposed_ep,
                (x,),
                f"{tmp}/ep{idx}.onnx",
                dynamo=True,
                opset_version=19,
                external_data=False,
            )
            sess2 = ort.InferenceSession(
                f"{tmp}/ep{idx}.onnx", providers=["CPUExecutionProvider"]
            )
            ort_out2 = sess2.run(None, {sess2.get_inputs()[0].name: x.numpy()})[0]
            max_abs2 = float((torch.from_numpy(ort_out2) - eager).abs().max())
            assert max_abs2 <= 1e-5, max_abs2


def test_fused_rmsnorm_graph_exports_through_hoisted_bundle(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MKT-1333: ``export_hoisted_bundle`` survives fused RMSNorm step graphs.

    The bundle path is what died on the real model (68 recognizer sites):
    scene/step graphs go through ``export_onnx``, which on torch 2.11
    captured the fused op into an ExportedProgram the dynamo exporter then
    refused below opset 23. Both the post-recognizer ``F.rms_norm`` spelling
    and a literal ``aten._fused_rms_norm`` spelling must export, with ORT
    rollout parity against the torch rollout. A call-through spy on
    ``torch.onnx.export`` also pins the step route directly: per bundle the
    exporter receives the RMSNorm-free scene module plus exactly one
    already-decomposed ExportedProgram for the step.
    """
    import torch.fx as fx

    from markat.exporter.onnx_export import export_hoisted_bundle
    from markat.robotics.loop_hoister import HoistedDiffusionRollout

    seen: list[object] = []
    real_onnx_export = torch.onnx.export

    def _spy(*args: object, **kwargs: object) -> object:
        seen.append(args[0] if args else kwargs.get("model"))
        return real_onnx_export(*args, **kwargs)

    monkeypatch.setattr(torch.onnx, "export", _spy)

    class _RecognizedRMSNormStep(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.randn(4))

        def forward(
            self, x: torch.Tensor, t: torch.Tensor, cache: torch.Tensor
        ) -> torch.Tensor:
            normalized = F.rms_norm(x.float(), (4,), self.weight, 1e-6).to(x.dtype)
            return normalized + cache + t.unsqueeze(1)

    class _FusedRMSNormStep(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.randn(4))

        def forward(
            self, x: torch.Tensor, t: torch.Tensor, cache: torch.Tensor
        ) -> torch.Tensor:
            out, _inv_rms = torch.ops.aten._fused_rms_norm.default(
                x.float(), [4], self.weight, 1e-6
            )
            return out.to(x.dtype) + cache + t.unsqueeze(1)

    for step_cls in (_RecognizedRMSNormStep, _FusedRMSNormStep):
        seen.clear()
        torch.manual_seed(13334)
        rollout = HoistedDiffusionRollout(
            scene_encoder=fx.symbolic_trace(nn.Linear(4, 4).eval()),
            denoise_step=fx.symbolic_trace(step_cls().eval()),
            varying_indices=(0, 1),
            invariant_indices=(2,),
            num_steps=2,
        ).eval()
        report = export_hoisted_bundle(
            rollout,
            torch.randn(2, 4),
            [torch.randn(2, 4)],
            output_dir=tmp_path / step_cls.__name__,
            verify_ort_rollout=True,
        )
        assert report.step_onnx_path.exists()
        assert report.ort_rollout_fidelity is not None
        assert report.ort_rollout_fidelity.max_abs_error <= 1e-5
        step_ops = report.step_export_report.op_histogram
        assert "Pow" in step_ops, step_ops
        assert "RMSNorm" not in step_ops, step_ops
        # Spy pin: scene (no RMSNorm) stays a plain module, step reaches the
        # exporter as exactly one decomposed ExportedProgram.
        assert len(seen) == 2, seen
        step_programs = [
            model for model in seen if isinstance(model, torch.export.ExportedProgram)
        ]
        assert len(step_programs) == 1, seen
        step_targets = [
            str(node.target) for node in step_programs[0].graph_module.graph.nodes
        ]
        assert not any("rms_norm" in target for target in step_targets), step_targets


def test_pre_decompose_rms_norm_fallback_and_clear_fused_error() -> None:
    """MKT-1333 defense in depth for the pre-decomposition helper.

    A capture failure on a graph with no fused RMSNorm returns ``None`` so
    the caller falls back to the plain module export path (the exporter
    tries its own capture strategies). A capture failure on a graph that
    carries ``aten._fused_rms_norm`` raises a RuntimeError naming the op and
    the decomposed-form workaround instead of dying inside the dynamo
    exporter with a ConversionError.
    """
    import torch.fx as fx

    from markat.exporter.onnx_export import _pre_decompose_rms_norm

    class _Boom(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            raise RuntimeError("boom")

    assert _pre_decompose_rms_norm(_Boom().eval(), (torch.randn(2, 4),), None) is None

    class _BadFusedRMSNorm(nn.Module):
        """Gamma shape (8,) under a [16] normalization: capture must fail."""

        def __init__(self) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.randn(8))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out, _inv_rms = torch.ops.aten._fused_rms_norm.default(
                x.float(), [16], self.weight, 1e-6
            )
            return out.to(x.dtype)

    bad_gm = fx.symbolic_trace(_BadFusedRMSNorm().eval())
    with pytest.raises(RuntimeError) as exc_info:
        _pre_decompose_rms_norm(bad_gm, (torch.randn(2, 16),), None)
    message = str(exc_info.value)
    assert "aten._fused_rms_norm" in message
    assert "decomposed" in message


def test_fused_rms_norm_resolution_guards_missing_op(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MKT-1333 review: torch 2.4-2.7 has no ``aten._fused_rms_norm``.

    The op was added in torch 2.8 (absent from native_functions.yaml in
    v2.4.0-v2.7.0 tags) while the declared floor is ``torch>=2.4.0`` and
    ``markat/__init__`` imports the exporter eagerly, so import-time
    resolution must be getattr-guarded. Simulate the missing op by
    monkeypatching the resolver ``_fused_rms_norm_op`` to return ``None``
    (the exact mechanism the guard uses) and pin: registration no-ops,
    the decomposition table omits the fused key but keeps ``rms_norm``,
    and the pre-decompose gate falls back (``None``) instead of raising
    the clear fused error for a fused-looking graph.
    """
    import torch.fx as fx
    from torch._decomp import decomposition_table

    import markat.exporter.onnx_export as onnx_export_mod
    from markat.exporter.onnx_export import (
        _decompose_rms_norm,
        _ensure_fused_rms_norm_decomposition_registered,
        _pre_decompose_rms_norm,
        _rms_norm_decomposition_table,
    )

    real_fused_op = torch.ops.aten._fused_rms_norm.default
    assert onnx_export_mod._fused_rms_norm_op() == real_fused_op

    monkeypatch.setattr(onnx_export_mod, "_fused_rms_norm_op", lambda: None)

    table = _rms_norm_decomposition_table()
    assert real_fused_op not in table
    assert table[torch.ops.aten.rms_norm.default] is _decompose_rms_norm

    saved_entry = decomposition_table.get(real_fused_op)
    assert saved_entry is not None
    try:
        del decomposition_table[real_fused_op]
        _ensure_fused_rms_norm_decomposition_registered()
        assert real_fused_op not in decomposition_table
    finally:
        decomposition_table[real_fused_op] = saved_entry

    class _BadFusedRMSNorm(nn.Module):
        """Gamma shape (8,) under a [16] normalization: capture must fail."""

        def __init__(self) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.randn(8))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out, _inv_rms = torch.ops.aten._fused_rms_norm.default(
                x.float(), [16], self.weight, 1e-6
            )
            return out.to(x.dtype)

    bad_gm = fx.symbolic_trace(_BadFusedRMSNorm().eval())
    assert _pre_decompose_rms_norm(bad_gm, (torch.randn(2, 16),), None) is None


def test_detector_still_counts_raw_decomposed_chain() -> None:
    """Detector standalone (no recognizer run): raw ingested chain still counts."""
    from markat.frontend.ingest import ingest_model

    model = _DecomposedRMSNorm().eval()
    x = torch.randn(2, 8, 16)
    gm = ingest_model(model, example_inputs=(x,), frontend="auto")
    events = _diagnose_unlowered_idioms(gm)
    assert [event.rule_name for event in events] == [RMSNORM_RULE]
    assert "1 decomposed RMSNorm occurrence(s)" in events[0].description


def test_layernorm_module_has_no_rmsnorm_diagnostic() -> None:
    """False-positive pin: nn.LayerNorm call_module is not the decomposed chain."""
    model = _LayerNormModule().eval()
    x = torch.randn(2, 8, 16)
    _, report = markat.simplify(model, example_inputs=(x,), config=_struct_only_config())
    assert _by_rule(report, RMSNORM_RULE) == []


def test_rmsnorm_module_and_fused_op_have_no_diagnostic() -> None:
    """nn.RMSNorm leaf / F.rms_norm single op: fused already, not decomposed."""
    x = torch.randn(2, 8, 16)
    for model in (_RMSNormModule().eval(), _FunctionalRMSNorm().eval()):
        _, report = markat.simplify(model, example_inputs=(x,), config=_struct_only_config())
        assert _by_rule(report, RMSNORM_RULE) == []


def test_manual_layernorm_chain_has_no_rmsnorm_diagnostic() -> None:
    """Boundary: mean-centered decomposed LayerNorm is a different idiom.

    Slice-2a pin: the recognizer also leaves it untouched -- no rewrite and
    no decline record (it is not an RMSNorm chain at all, not a declined one).
    """
    model = _ManualLayerNorm().eval()
    x = torch.randn(2, 8, 16)
    gm, report = markat.simplify(model, example_inputs=(x,), config=_struct_only_config())
    assert _by_rule(report, RMSNORM_RULE) == []
    assert _by_rule(report, RMSNORM_REWRITE_RULE) == []
    assert _by_rule(report, RMSNORM_DECLINE_RULE) == []
    with torch.no_grad():
        assert torch.allclose(model(x), gm(x), atol=1e-6)


def test_rmsnorm_chain_without_multiply_back_is_not_diagnosed() -> None:
    """Boundary: rsqrt(mean(pow)) alone, never multiplied by the input, is incomplete."""
    model = _RMSNormChainNoMultiplyBack().eval()
    x = torch.randn(2, 8, 16)
    _, report = markat.simplify(model, example_inputs=(x,), config=_struct_only_config())
    assert _by_rule(report, RMSNORM_RULE) == []
    assert _by_rule(report, RMSNORM_REWRITE_RULE) == []
    assert _by_rule(report, RMSNORM_DECLINE_RULE) == []


# ---------------------------------------------------------------------------
# RoPE diagnostics
# ---------------------------------------------------------------------------


def test_rope_rotate_half_cat_emits_diagnostic() -> None:
    torch.manual_seed(1325)
    model = _RoPECAT().eval()
    x = torch.randn(2, 4, 8, 16)
    cos = torch.randn_like(x)
    sin = torch.randn_like(x)
    for frontend in ("auto", "export"):
        gm, report = markat.simplify(model, example_inputs=(x, cos, sin), config=_struct_only_config(frontend))
        events = _by_rule(report, ROPE_RULE)
        assert len(events) == 1, frontend
        assert "1 RoPE occurrence(s)" in events[0].description
        assert "1 rotate-half cat" in events[0].description
        with torch.no_grad():
            assert torch.allclose(model(x, cos, sin), gm(x, cos, sin), atol=1e-6)


def test_rope_paired_slice_writes_rewritten_to_cat() -> None:
    """Slice 2b: paired half slice-writes become one cat; writes removed.

    Failing-first pins: the raw ingested graph counts ``(0, 1)`` (slice-write
    present) and simplify rewrites it -- afterwards no ``copy_`` nodes remain,
    outputs are bitwise equal (exact assignment semantics), and the detector
    counts ``(0, 0)``: neither the slice-write form nor the rotate-half cat
    form (whose operands are negated/plain slices of one base, unlike the
    computed rotated halves this cat joins) matches, so no diagnostic fires.
    """
    from markat.frontend.ingest import ingest_model

    torch.manual_seed(1326)
    model = _RoPESliceWrites().eval()
    x = torch.randn(2, 4, 8, 16)
    cos = torch.randn_like(x)
    sin = torch.randn_like(x)
    raw = ingest_model(model, example_inputs=(x, cos, sin), frontend="export")
    assert _count_rope_idioms(list(raw.graph.nodes)) == (0, 1)
    assert any("copy_" in str(node.target) for node in raw.graph.nodes)
    for frontend in ("auto", "export"):
        gm, report = markat.simplify(
            model, example_inputs=(x, cos, sin), config=_struct_only_config(frontend=frontend)
        )
        assert len(_by_rule(report, ROPE_REWRITE_RULE)) == 1, frontend
        assert _by_rule(report, ROPE_RULE) == [], frontend
        assert _by_rule(report, ROPE_DECLINE_RULE) == [], frontend
        assert not any("copy_" in str(node.target) for node in gm.graph.nodes), frontend
        assert _count_rope_idioms(list(gm.graph.nodes)) == (0, 0), frontend
        with torch.no_grad():
            assert torch.equal(model(x, cos, sin), gm(x, cos, sin)), frontend


def test_rope_interleaved_slice_writes_rewritten_to_stack_flatten() -> None:
    """Slice 2b: interleaved even/odd writes become stack+flatten, exactly."""
    torch.manual_seed(1327)
    model = _RoPEInterleavedSliceWrites().eval()
    x = torch.randn(2, 4, 8, 16)
    cos = torch.randn_like(x)
    sin = torch.randn_like(x)
    gm, report = markat.simplify(
        model, example_inputs=(x, cos, sin), config=_struct_only_config(frontend="export")
    )
    assert len(_by_rule(report, ROPE_INTERLEAVED_RULE)) == 1
    assert _by_rule(report, ROPE_RULE) == []
    assert _by_rule(report, ROPE_DECLINE_RULE) == []
    assert not any("copy_" in str(node.target) for node in gm.graph.nodes)
    assert any("stack" in str(node.target) for node in gm.graph.nodes)
    assert any("flatten" in str(node.target) for node in gm.graph.nodes)
    assert _count_rope_idioms(list(gm.graph.nodes)) == (0, 0)
    with torch.no_grad():
        assert torch.equal(model(x, cos, sin), gm(x, cos, sin))


def test_rope_chunk_spelling_rewrites_and_is_not_diagnosed() -> None:
    """MKT-1340: chunk-based rotate-half now counts in the cat bucket when
    raw, rewrites to computed-halves cat in simplify, and goes silent."""
    model = _RoPEChunkCat().eval()
    x = torch.randn(2, 4, 8, 16)
    cos = torch.randn_like(x)
    sin = torch.randn_like(x)
    gm, report = markat.simplify(model, example_inputs=(x, cos, sin), config=_struct_only_config())
    assert len(_by_rule(report, "rope_chunk_cat_to_computed_cat")) == 1
    assert _by_rule(report, "rope_chunk_recognizer_declined") == []
    assert _by_rule(report, ROPE_RULE) == []
    assert _count_rope_idioms(list(gm.graph.nodes)) == (0, 0)
    with torch.no_grad():
        assert torch.equal(model(x, cos, sin), gm(x, cos, sin))


def test_single_slice_write_is_not_diagnosed() -> None:
    """Boundary: one unpaired slice write is not the RoPE idiom."""
    model = _SingleSliceWrite().eval()
    x = torch.randn(2, 4, 8, 16)
    scale = torch.randn_like(x)
    _, report = markat.simplify(
        model, example_inputs=(x, scale), config=_struct_only_config(frontend="export")
    )
    assert _by_rule(report, ROPE_RULE) == []


# ---------------------------------------------------------------------------
# Combined graph, placement gates, and zero-change pins
# ---------------------------------------------------------------------------


def test_combined_block_emits_one_event_per_idiom() -> None:
    """Slice 2a/2c: the RMSNorm and eager-attention halves of the combined
    block are now lowered (rewrite events, diagnostics silent for them);
    only the rotate-half RoPE cat form remains diagnosed."""
    torch.manual_seed(1328)
    model = _EagerBlock().eval()
    x = torch.randn(2, 8, 16)
    mask = torch.rand(2, 1, 8, 8) > 0.5
    cos = torch.randn(2, 1, 8, 16)
    sin = torch.randn_like(cos)
    inputs = (x, mask, cos, sin)
    gm, report = markat.simplify(model, example_inputs=inputs, config=_struct_only_config())
    assert len(_by_rule(report, RMSNORM_REWRITE_RULE)) == 1
    assert _by_rule(report, RMSNORM_RULE) == []
    assert len(_by_rule(report, EAGER_SDPA_RULE)) == 1
    assert _by_rule(report, EAGER_RULE) == []
    assert len(_diagnostics(report)) == 1
    assert len(_by_rule(report, ROPE_RULE)) == 1
    with torch.no_grad():
        assert _sqnr_db(model(*inputs), gm(*inputs)) >= _SDPA_FP32_SQNR_PIN_DB


def test_diagnostics_absent_when_structural_specialization_disabled() -> None:
    """Placement pin: diagnostics ride the specializer phase, nowhere else."""
    model = _EagerGQAAttention().eval()
    config = SimplificationConfig(
        algebraic=AlgebraicConfig(enabled=False),
        structural=StructuralConfig(enabled=False),
        quantization=QuantizationConfig(enabled=False),
    )
    _, report = markat.simplify(model, example_inputs=_attn_inputs(), config=config)
    assert _diagnostics(report) == []

    config_no_attn = SimplificationConfig(
        algebraic=AlgebraicConfig(enabled=False),
        structural=StructuralConfig(enabled=True, specialize_attention=False),
        quantization=QuantizationConfig(enabled=False),
    )
    _, report = markat.simplify(model, example_inputs=_attn_inputs(), config=config_no_attn)
    assert _diagnostics(report) == []


def test_detector_leaves_graph_byte_identical() -> None:
    """Direct pin: running the detector mutates no node, target, or submodule."""
    from markat.frontend.ingest import ingest_model

    model = _EagerGQAAttention().eval()
    gm = ingest_model(model, example_inputs=_attn_inputs(), frontend="auto")
    before = str(gm.graph)
    modules_before = [type(mod).__name__ for mod in gm.modules()]
    events = _diagnose_unlowered_idioms(gm)
    assert [event.rule_name for event in events] == [EAGER_RULE]
    assert str(gm.graph) == before
    assert [type(mod).__name__ for mod in gm.modules()] == modules_before


def test_detector_on_raw_export_graph_without_propagated_shapes() -> None:
    """Direct scan of a freshly exported graph (no markat_shape metadata yet)."""
    from markat.frontend.ingest import ingest_model

    model = _EagerGQAAttention().eval()
    gm = ingest_model(model, example_inputs=_attn_inputs(), frontend="export")
    events = _diagnose_unlowered_idioms(gm)
    assert [event.rule_name for event in events] == [EAGER_RULE]


def test_run_structural_specialization_returns_diagnostic_events() -> None:
    """The standalone specializer entrypoint surfaces the same diagnostics."""
    from markat.config import StructuralConfig
    from markat.frontend.ingest import ingest_model
    from markat.structure.specializer import run_structural_specialization

    torch.manual_seed(1332)
    model = _EagerGQAAttention().eval()
    gm = ingest_model(model, example_inputs=_attn_inputs(), frontend="auto")
    events = run_structural_specialization(gm, StructuralConfig(enabled=True), {}, {})
    diagnostics = [event for event in events if event.rule_name == EAGER_RULE]
    assert len(diagnostics) == 1
    assert "1 eager-attention occurrence(s)" in diagnostics[0].description


def test_eager_attention_also_rewrites_under_default_config() -> None:
    """The full default pipeline lowers the chain before e-graph work."""
    torch.manual_seed(1329)
    model = _EagerGQAAttention().eval()
    inputs = _attn_inputs()
    gm, report = markat.simplify(model, example_inputs=inputs)
    assert len(_by_rule(report, EAGER_SDPA_RULE)) == 1
    assert _by_rule(report, EAGER_RULE) == []
    with torch.no_grad():
        assert _sqnr_db(model(*inputs), gm(*inputs)) >= 100.0


# ---------------------------------------------------------------------------
# MKT-1326 coverage pins: detector boundary/helper branches and the
# remaining recognizer decline gates. Each test asserts the detector's
# count, the recognizer's event (rewrite/decline reason), or the helper's
# exact return value for the boundary input -- never mere reachability.
# ---------------------------------------------------------------------------


def _fx_placeholder(graph: fx.Graph, name: str, meta: dict | None = None) -> fx.Node:
    node = graph.create_node("placeholder", name, args=(), name=name)
    if meta:
        node.meta.update(meta)
    return node


def _fx_method(graph: fx.Graph, name: str, args, kwargs: dict | None = None) -> fx.Node:
    return graph.create_node("call_method", name, args=args, kwargs=kwargs or {})


def _fx_function(graph: fx.Graph, target, args, kwargs: dict | None = None) -> fx.Node:
    return graph.create_node("call_function", target, args=args, kwargs=kwargs or {})


class _EagerTransposeKwargsAttention(nn.Module):
    """Eager GQA chain whose K transpose is spelled with dim0/dim1 kwargs."""

    def _repeat_kv(self, x: torch.Tensor) -> torch.Tensor:
        batch, heads, seq, dim = x.shape
        return x[:, :, None, :, :].expand(batch, heads, 2, seq, dim).reshape(batch, heads * 2, seq, dim)

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        k_rep = self._repeat_kv(k)
        v_rep = self._repeat_kv(v)
        scores = torch.matmul(q.float(), k_rep.float().transpose(dim0=2, dim1=3)) / math.sqrt(q.shape[-1])
        scores = torch.where(mask, scores, torch.full_like(scores, float("-inf")))
        attn = torch.softmax(scores, dim=-1)
        return torch.matmul(attn.to(v.dtype), v_rep)


class _EagerPermuteWhereAttention(nn.Module):
    """Eager chain with permute-K but a where mask and softmax dim=-1 (raw scan)."""

    def _repeat_kv(self, x: torch.Tensor) -> torch.Tensor:
        batch, heads, seq, dim = x.shape
        return x[:, :, None, :, :].expand(batch, heads, 2, seq, dim).reshape(batch, heads * 2, seq, dim)

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        k_rep = self._repeat_kv(k)
        v_rep = self._repeat_kv(v)
        scores = torch.matmul(q.float(), k_rep.float().permute(0, 1, 3, 2))
        scores = torch.where(mask, scores, torch.full_like(scores, float("-inf")))
        attn = torch.softmax(scores, dim=-1)
        return torch.matmul(attn.to(v.dtype), v_rep)


class _EagerWrongTransposeAttention(nn.Module):
    """QK matmul whose K layout op swaps batch/heads, not the last two axes."""

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        batch, heads, seq, dim = k.shape
        k_rep = k[:, :, None, :, :].expand(batch, heads, 2, seq, dim).reshape(batch, heads * 2, seq, dim)
        scores = torch.matmul(q.float(), k_rep.float().transpose(0, 1)) / math.sqrt(q.shape[-1])
        scores = torch.where(mask, scores, torch.full_like(scores, float("-inf")))
        attn = torch.softmax(scores, dim=-1)
        return torch.matmul(attn.to(v.dtype), v)


class _EagerSoftmaxNodeDimAttention(nn.Module):
    """Eager chain whose softmax dim is a computed (node) value, not a constant."""

    def _repeat_kv(self, x: torch.Tensor) -> torch.Tensor:
        batch, heads, seq, dim = x.shape
        return x[:, :, None, :, :].expand(batch, heads, 2, seq, dim).reshape(batch, heads * 2, seq, dim)

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        k_rep = self._repeat_kv(k)
        v_rep = self._repeat_kv(v)
        scores = torch.matmul(q.float(), k_rep.float().transpose(2, 3)) / math.sqrt(q.shape[-1])
        scores = torch.where(mask, scores, torch.full_like(scores, float("-inf")))
        attn = torch.softmax(scores, dim=q.shape[0])
        return torch.matmul(attn.to(v.dtype), v_rep)


def test_transpose_kwargs_and_raw_permute_spellings_count_eager_attention() -> None:
    """Kwargs transpose and (shape-metadata-free) permute spellings still count.

    The kwargs form exercises the dim0/dim1-kwargs unpacking; the raw permute
    scan has no propagated rank, so the matcher must fall back to the literal
    (0, 1, 3, 2) dims. Both are complete eager chains and count exactly once.
    """
    from markat.frontend.ingest import ingest_model

    torch.manual_seed(1400)
    for model in (_EagerTransposeKwargsAttention().eval(), _EagerPermuteWhereAttention().eval()):
        inputs = _attn_inputs()
        gm = ingest_model(model, example_inputs=inputs, frontend="auto")
        events = _diagnose_unlowered_idioms(gm)
        assert [event.rule_name for event in events] == [EAGER_RULE], type(model).__name__
        assert "1 eager-attention occurrence(s)" in events[0].description, type(model).__name__
        with torch.no_grad():
            assert torch.allclose(model(*inputs), gm(*inputs), atol=1e-6)


def test_last_two_transpose_input_accepts_only_last_two_axis_swaps() -> None:
    """Boundary pins for the transpose/permute input matcher (node identity)."""
    graph = fx.Graph()
    ranked = _fx_placeholder(graph, "ranked", {"markat_shape": (2, 4, 8, 16)})
    plain = _fx_placeholder(graph, "plain")

    # Kwargs spelling and tuple-dims permute spelling both resolve to the input.
    kw_transpose = _fx_method(graph, "transpose", (ranked,), {"dim0": -2, "dim1": -1})
    assert _last_two_transpose_input(kw_transpose) is ranked
    tuple_permute = _fx_method(graph, "permute", (plain, (0, 1, -1, -2)))
    assert _last_two_transpose_input(tuple_permute) is plain
    flat_permute = _fx_method(graph, "permute", (plain, 0, 1, 3, 2))
    assert _last_two_transpose_input(flat_permute) is plain

    # Invalid operand shapes/dims are rejected, never guessed.
    assert _last_two_transpose_input(42) is None
    assert _last_two_transpose_input(_fx_method(graph, "transpose", ())) is None
    assert _last_two_transpose_input(_fx_method(graph, "transpose", (ranked, "2", 3))) is None
    assert _last_two_transpose_input(_fx_method(graph, "transpose", (ranked, True, 3))) is None
    assert _last_two_transpose_input(_fx_method(graph, "permute", ())) is None
    assert _last_two_transpose_input(_fx_method(graph, "permute", (ranked, 0, 1, "bad", 2))) is None

    # A swap of any other pair (rank known or unknown) is not a last-two swap.
    assert _last_two_transpose_input(_fx_method(graph, "permute", (ranked, 0, 1, 2, 3))) is None
    assert _last_two_transpose_input(_fx_method(graph, "permute", (plain, 0, 2, 1, 3))) is None
    assert _last_two_transpose_input(_fx_method(graph, "transpose", (ranked, 0, 1))) is None


def test_idiom_metadata_falls_back_to_tensor_meta_then_val() -> None:
    """Rank/dtype/shape readers use markat_shape, then tensor_meta, then val."""
    graph = fx.Graph()
    val_node = _fx_placeholder(graph, "val_node", {"val": torch.randn(2, 8, 16).half()})
    assert _idiom_node_rank(val_node) == 3
    assert _node_dtype(val_node) == torch.float16
    assert _node_shape(val_node) == (2, 8, 16)
    assert _concrete_last_dim(val_node) == 16

    meta_node = _fx_placeholder(
        graph,
        "meta_node",
        {"tensor_meta": SimpleNamespace(shape=(4, 5), dtype=torch.float64)},
    )
    assert _idiom_node_rank(meta_node) == 2
    assert _node_dtype(meta_node) == torch.float64
    assert _node_shape(meta_node) == (4, 5)
    assert _concrete_last_dim(meta_node) == 5

    bare_node = _fx_placeholder(graph, "bare_node")
    assert _idiom_node_rank(bare_node) is None
    assert _node_dtype(bare_node) is None
    assert _node_shape(bare_node) is None
    assert _concrete_last_dim(bare_node) is None


def test_cast_target_dtype_reads_each_to_spelling() -> None:
    """Static cast dtype: simple methods, positional dtype, dtype kwarg, fallback."""
    graph = fx.Graph()
    x = _fx_placeholder(graph, "x")
    assert _cast_target_dtype(_fx_method(graph, "float", (x,))) == torch.float32
    assert _cast_target_dtype(_fx_method(graph, "to", (x, torch.float32))) == torch.float32
    assert _cast_target_dtype(_fx_method(graph, "to", (x,), {"dtype": torch.float64})) == torch.float64
    # Serialized _to_copy-style node carrying its dtype among the kwargs values.
    fallback = _fx_method(graph, "_to_copy", (x,), {"dtype": None, "target_dtype": torch.float16})
    assert _cast_target_dtype(fallback) == torch.float16
    # A device-only cast proves no dtype statically.
    assert _cast_target_dtype(_fx_method(graph, "to", (x, "cpu"), {"device": "cpu"})) is None


def test_expand_chain_walks_layouts_and_ignores_repeated_operands() -> None:
    """kv-expand detection sees through layouts/cats and tolerates reused nodes."""
    graph = fx.Graph()
    x = _fx_placeholder(graph, "x")
    expanded = _fx_method(graph, "expand", (x, (2, 4, 8, 16)))
    reshaped = _fx_method(graph, "reshape", (expanded, (32, 8, 16)))
    assert _expand_in_tensor_chain(reshaped) is True

    plain = _fx_method(graph, "reshape", (x, (32, 16)))
    cat = _fx_function(graph, torch.cat, ([plain, plain],), {"dim": 0})
    assert _expand_in_tensor_chain(cat) is False
    assert _expand_in_tensor_chain(42) is False


def test_slice_info_and_dim_helpers_reject_malformed_slices() -> None:
    """Slice geometry helpers return None/False for non-slice and non-last forms."""
    graph = fx.Graph()
    x = _fx_placeholder(graph, "x", {"markat_shape": (2, 4, 8, 16)})
    assert _slice_info(None) is None
    assert _slice_info(x) is None
    assert _slice_info(_fx_function(graph, operator.add, (x, x))) is None

    indexed = _fx_function(graph, operator.getitem, (x, (Ellipsis, 0, slice(None, 8))))
    assert _slice_info(indexed) is None
    valid = _fx_function(graph, operator.getitem, (x, (Ellipsis, slice(0, 8))))
    info = _slice_info(valid)
    assert info is not None
    assert info.base is x and info.start == 0 and info.end == 8 and info.step == 1

    assert _dim_is_last(0, x) is False
    assert _dim_is_last(3, x) is True
    assert _dim_is_last(-1, x) is True
    assert _dim_is_last(None, x) is False
    assert _dim_is_last(x, x) is False
    assert _dims_equal(None, None, x) is True
    assert _dims_equal(None, -1, x) is False
    assert _dims_equal(x, x, x) is True


def test_structural_key_equates_recomputed_bounds_at_any_depth() -> None:
    """Distinct-but-identical bound expressions compare equal; different ones do not."""
    graph = fx.Graph()
    x = _fx_placeholder(graph, "x")

    def bound(end: int) -> fx.Node:
        sliced = _fx_function(graph, operator.getitem, (x, (Ellipsis, slice(None, end))))
        return _fx_function(graph, operator.add, (sliced, 0))

    left, right, other = bound(8), bound(8), bound(9)
    assert _bounds_equal(left, right) is True
    assert _idiom_structural_key(left) == _idiom_structural_key(right)
    assert _bounds_equal(left, other) is False
    assert _idiom_structural_key(left) != _idiom_structural_key(other)
    assert _bounds_equal(left, 8) is False
    assert _bounds_equal(8, 8) is True

    def deep_bound() -> fx.Node:
        node = bound(8)
        for _ in range(12):
            node = _fx_function(graph, operator.add, (node, 0))
        return node

    assert _bounds_equal(deep_bound(), deep_bound()) is True


def test_eager_attention_rejects_wrong_transpose_and_node_softmax_dim() -> None:
    """Near-miss eager chains (wrong K axes / non-constant softmax dim) count zero."""
    from markat.frontend.ingest import ingest_model

    torch.manual_seed(1401)
    wrong_t = _EagerWrongTransposeAttention().eval()
    square_inputs = (
        torch.randn(2, 2, 16, 16),
        torch.randn(2, 1, 16, 16),
        torch.randn(2, 1, 16, 16),
        torch.rand(2, 2, 16, 16) > 0.5,
    )
    gm = ingest_model(wrong_t, example_inputs=square_inputs, frontend="auto")
    assert _count_eager_attention_idioms(list(gm.graph.nodes)) == 0
    assert _diagnose_unlowered_idioms(gm) == []
    with torch.no_grad():
        assert torch.allclose(wrong_t(*square_inputs), gm(*square_inputs), atol=1e-6)

    node_dim = _EagerSoftmaxNodeDimAttention().eval()
    inputs = _attn_inputs()
    gm = ingest_model(node_dim, example_inputs=inputs, frontend="auto")
    assert _count_eager_attention_idioms(list(gm.graph.nodes)) == 0
    assert _diagnose_unlowered_idioms(gm) == []
    with torch.no_grad():
        assert torch.allclose(node_dim(*inputs), gm(*inputs), atol=1e-6)


def test_eager_softmax_without_tensor_input_is_not_counted() -> None:
    """A softmax node whose input is not a tensor node cannot complete a chain."""
    from markat.frontend.ingest import ingest_model

    model = _EagerGQAAttention().eval()
    gm = ingest_model(model, example_inputs=_attn_inputs(), frontend="auto")
    assert _count_eager_attention_idioms(list(gm.graph.nodes)) == 1
    softmax_node = next(node for node in gm.graph.nodes if _idiom_softmax_name(node))
    softmax_node.args = (2.0, -1)
    assert _count_eager_attention_idioms(list(gm.graph.nodes)) == 0
    assert _diagnose_unlowered_idioms(gm) == []


def _idiom_softmax_name(node: fx.Node) -> bool:
    return getattr(node.target, "__name__", str(node.target)) == "softmax"


class _RMSNormToDtypeArgs(nn.Module):
    """Gemma chain with the fp32 upcast spelled ``x.to(torch.float32)``."""

    def __init__(self, dim: int = 16) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.to(torch.float32)
        mean_square = xf.pow(2).mean(dim=-1, keepdim=True)
        return (self.weight * (xf * torch.rsqrt(mean_square + 1e-6))).to(x.dtype)


class _RMSNormToDtypeKwarg(nn.Module):
    """Same chain with the upcast spelled ``x.to(dtype=torch.float32)``."""

    def __init__(self, dim: int = 16) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.to(dtype=torch.float32)
        mean_square = xf.pow(2).mean(dim=-1, keepdim=True)
        return (self.weight * (xf * torch.rsqrt(mean_square + 1e-6))).to(x.dtype)


class _RMSNormTensorScaleReciprocal(nn.Module):
    """``x * (scale_tensor * reciprocal(sqrt(...)))``: inverse scale is a tensor."""

    def __init__(self, dim: int = 16) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(dim))

    def forward(self, x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        mean_square = (x * x).mean(dim=-1, keepdim=True)
        return x * (scale * torch.reciprocal(torch.sqrt(mean_square + 1e-6))) * self.weight


class _RMSNormScalarReciprocalMul(nn.Module):
    """``x * (1.0 * reciprocal(sqrt(...)))``: scalar-wrapped reciprocal spelling."""

    def __init__(self, dim: int = 16) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean_square = (x * x).mean(dim=-1, keepdim=True)
        return x * (1.0 * torch.reciprocal(torch.sqrt(mean_square + 1e-6))) * self.weight


class _RMSNormScalarDownstream(nn.Module):
    """Normalized tensor scaled by a scalar afterwards: not a gamma multiply."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        mean_square = xf.pow(2).mean(dim=-1, keepdim=True)
        return ((xf * torch.rsqrt(mean_square + 1e-6)) * 2.0).to(x.dtype)


class _RMSNormBaseAgainDownstream(nn.Module):
    """Normalized tensor multiplied by the base again before the gamma multiply."""

    def __init__(self, dim: int = 16) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        mean_square = xf.pow(2).mean(dim=-1, keepdim=True)
        return (((xf * torch.rsqrt(mean_square + 1e-6)) * xf) * self.weight).to(x.dtype)


class _RMSNormDeepCastPath(nn.Module):
    """Five fp32 casts between the multiply-back and the gamma multiply."""

    def __init__(self, dim: int = 16) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        mean_square = xf.pow(2).mean(dim=-1, keepdim=True)
        normalized = xf * torch.rsqrt(mean_square + 1e-6)
        return normalized.float().float().float().float().float() * self.weight


class _RMSNormTwoGammas(nn.Module):
    """Normalized tensor feeds two different gamma multiplies."""

    def __init__(self, dim: int = 16) -> None:
        super().__init__()
        self.weight_a = nn.Parameter(torch.randn(dim))
        self.weight_b = nn.Parameter(torch.randn(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        mean_square = xf.pow(2).mean(dim=-1, keepdim=True)
        normalized = xf * torch.rsqrt(mean_square + 1e-6)
        return (normalized * self.weight_a + normalized * self.weight_b).to(x.dtype)


class _RMSNormMeanExtraConsumer(nn.Module):
    """Mean-of-squares also feeds the output add, outside the chain."""

    def __init__(self, dim: int = 16) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        mean_square = xf.pow(2).mean(dim=-1, keepdim=True)
        normalized = xf * torch.rsqrt(mean_square + 1e-6)
        return (normalized * self.weight + mean_square).to(x.dtype)


class _RMSNormMixedCastBase(nn.Module):
    """Base cast chain ``double().float()``: mixed cast dtypes along one chain."""

    def __init__(self, dim: int = 16) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.double().float()
        mean_square = xf.pow(2).mean(dim=-1, keepdim=True)
        return (self.weight * (xf * torch.rsqrt(mean_square + 1e-6))).to(x.dtype)


class _RMSNormDoubleBase(nn.Module):
    """Chain explicitly computing in fp64 via a ``.double()`` base cast."""

    def __init__(self, dim: int = 16) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(dim, dtype=torch.float64))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.double()
        mean_square = xf.pow(2).mean(dim=-1, keepdim=True)
        return (self.weight * (xf * torch.rsqrt(mean_square + 1e-6))).to(x.dtype)


class _RMSNormJunctionCast(nn.Module):
    """Lossy ``half().float()`` junction cast between the square and the mean."""

    def __init__(self, dim: int = 16) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        mean_square = xf.pow(2).half().float().mean(dim=-1, keepdim=True)
        return (self.weight * (xf * torch.rsqrt(mean_square + 1e-6))).to(x.dtype)


class _RMSNormSquareHalfCast(nn.Module):
    """Squared operand cast to fp16 while the multiply-back operand is fp32."""

    def __init__(self, dim: int = 16) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        mean_square = x.half().pow(2).mean(dim=-1, keepdim=True)
        return (self.weight * (xf * torch.rsqrt(mean_square + 1e-6))).to(x.dtype)


class _RMSNormSquareRaw(nn.Module):
    """Square over the raw input; multiply-back over the fp32 cast of it."""

    def __init__(self, dim: int = 16) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        mean_square = (x * x).mean(dim=-1, keepdim=True)
        return (self.weight * (xf * torch.rsqrt(mean_square + 1e-6))).to(x.dtype)


class _RMSNormDirectGamma(nn.Module):
    """Gamma supplied directly as an input tensor (placeholder node)."""

    def forward(self, x: torch.Tensor, gamma: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        mean_square = xf.pow(2).mean(dim=-1, keepdim=True)
        return (gamma * (xf * torch.rsqrt(mean_square + 1e-6))).to(x.dtype)


class _RMSNormGammaHalfCast(nn.Module):
    """Gamma operand cast to fp16 before the multiply."""

    def forward(self, x: torch.Tensor, gamma: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        mean_square = xf.pow(2).mean(dim=-1, keepdim=True)
        return ((xf * torch.rsqrt(mean_square + 1e-6)) * gamma.half()).to(x.dtype)


class _RMSNormUnitGamma(nn.Module):
    """Gamma stored with shape (1,): broadcasts, but is not a last-dim gamma."""

    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        mean_square = xf.pow(2).mean(dim=-1, keepdim=True)
        return (self.weight * (xf * torch.rsqrt(mean_square + 1e-6))).to(x.dtype)


class _RMSNormMeanTupleDim(nn.Module):
    """Mean over a dim tuple: not a single last-dim reduction."""

    def __init__(self, dim: int = 16) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean_square = (x * x).mean(dim=(0, -1), keepdim=True)
        return x * torch.rsqrt(mean_square + 1e-6) * self.weight


class _RMSNormMeanNodeDim(nn.Module):
    """Mean dim computed from the input shape: not a provable constant."""

    def __init__(self, dim: int = 16) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean_square = (x * x).mean(dim=x.shape[0], keepdim=True)
        return x * torch.rsqrt(mean_square + 1e-6) * self.weight


class _RMSNormDistinctSquare(nn.Module):
    """Mean of a product of two different tensors: not a square."""

    def __init__(self, dim: int = 16) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(dim))

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        mean_square = (x.abs() * y).mean(dim=-1, keepdim=True)
        return x * torch.rsqrt(mean_square + 1e-6) * self.weight


class _RMSNormTensorEpsScaledMean(nn.Module):
    """Tensor eps added to a scaled mean: neither add operand strips to the mean."""

    def __init__(self, dim: int = 16) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(dim))
        self.register_buffer("eps", torch.tensor(1e-6))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean_square = (x * x).mean(dim=-1, keepdim=True) * 2.0
        return x * torch.rsqrt(mean_square + self.eps) * self.weight


class _RMSNormBoolEps(nn.Module):
    """Bool eps addend: not a scalar-constant eps the fused op can carry."""

    def __init__(self, dim: int = 16) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean_square = (x * x).mean(dim=-1, keepdim=True)
        return x * torch.rsqrt(mean_square + True) * self.weight


def _assert_rmsnorm_declined(report, fragment: str) -> None:
    declines = _by_rule(report, RMSNORM_DECLINE_RULE)
    assert len(declines) == 1, fragment
    assert fragment in declines[0].description, fragment
    assert _by_rule(report, RMSNORM_REWRITE_RULE) == [], fragment
    assert len(_by_rule(report, RMSNORM_RULE)) == 1, fragment


def test_rmsnorm_to_dtype_spellings_rewrite_to_fused() -> None:
    """``.to(dtype)`` upcasts (positional, kwarg, export) rewrite like ``.float()``."""
    torch.manual_seed(1402)
    x = torch.randn(2, 8, 16)
    cases = (
        (_RMSNormToDtypeArgs().eval(), "auto"),
        (_RMSNormToDtypeKwarg().eval(), "auto"),
        (_RMSNormToDtypeArgs().eval(), "export"),
    )
    for model, frontend in cases:
        gm, report = markat.simplify(model, example_inputs=(x,), config=_struct_only_config(frontend))
        assert len(_by_rule(report, RMSNORM_REWRITE_RULE)) == 1, frontend
        assert _by_rule(report, RMSNORM_RULE) == [], frontend
        assert len(_fused_rmsnorm_nodes(gm)) == 1, frontend
        with torch.no_grad():
            assert torch.allclose(model(x), gm(x), atol=1e-6), frontend


def test_rmsnorm_reciprocal_mul_spellings_scale_gate() -> None:
    """Tensor inverse scale declines; a scalar 1.0 reciprocal-mul rewrites."""
    torch.manual_seed(1403)
    x = torch.randn(2, 8, 16)

    model = _RMSNormTensorScaleReciprocal().eval()
    scale = torch.tensor(2.0)
    gm, report = markat.simplify(model, example_inputs=(x, scale), config=_struct_only_config())
    _assert_rmsnorm_declined(report, "inverse-RMS scale is not 1.0")
    assert _fused_rmsnorm_nodes(gm) == []
    with torch.no_grad():
        assert torch.equal(model(x, scale), gm(x, scale))

    model = _RMSNormScalarReciprocalMul().eval()
    gm, report = markat.simplify(model, example_inputs=(x,), config=_struct_only_config())
    assert len(_by_rule(report, RMSNORM_REWRITE_RULE)) == 1
    assert len(_fused_rmsnorm_nodes(gm)) == 1
    with torch.no_grad():
        assert torch.allclose(model(x), gm(x), atol=1e-6)


def test_rmsnorm_scalar_and_base_downstream_multiplies_stay_weightless() -> None:
    """Scalar/base downstream multiplies are not gammas: fused weight stays None."""
    torch.manual_seed(1404)
    x = torch.randn(2, 8, 16)
    for model in (_RMSNormScalarDownstream().eval(), _RMSNormBaseAgainDownstream().eval()):
        gm, report = markat.simplify(model, example_inputs=(x,), config=_struct_only_config())
        assert len(_by_rule(report, RMSNORM_REWRITE_RULE)) == 1, type(model).__name__
        fused = _fused_rmsnorm_nodes(gm)
        assert len(fused) == 1, type(model).__name__
        assert fused[0].args[2] is None, type(model).__name__
        with torch.no_grad():
            assert torch.allclose(model(x), gm(x), atol=1e-6), type(model).__name__


def test_rmsnorm_deep_cast_path_rewrites_with_weight_none() -> None:
    """A cast path longer than the gamma search depth leaves the gamma downstream."""
    torch.manual_seed(1405)
    model = _RMSNormDeepCastPath().eval()
    x = torch.randn(2, 8, 16)
    gm, report = markat.simplify(model, example_inputs=(x,), config=_struct_only_config())
    assert len(_by_rule(report, RMSNORM_REWRITE_RULE)) == 1
    fused = _fused_rmsnorm_nodes(gm)
    assert len(fused) == 1
    assert fused[0].args[2] is None
    with torch.no_grad():
        assert torch.allclose(model(x), gm(x), atol=1e-6)


def test_rmsnorm_multiple_gamma_candidates_decline() -> None:
    """Two gamma multiplies of one normalized tensor: ambiguous, must decline."""
    torch.manual_seed(1406)
    model = _RMSNormTwoGammas().eval()
    x = torch.randn(2, 8, 16)
    gm, report = markat.simplify(model, example_inputs=(x,), config=_struct_only_config())
    _assert_rmsnorm_declined(report, "multiple candidate gamma multiplies")
    assert _fused_rmsnorm_nodes(gm) == []
    with torch.no_grad():
        assert torch.equal(model(x), gm(x))


def test_rmsnorm_mean_extra_consumer_declines() -> None:
    """An internal chain node (the mean) with an outside consumer declines."""
    torch.manual_seed(1407)
    model = _RMSNormMeanExtraConsumer().eval()
    x = torch.randn(2, 8, 16)
    gm, report = markat.simplify(model, example_inputs=(x,), config=_struct_only_config())
    _assert_rmsnorm_declined(report, "intermediate node mean has consumers outside")
    assert _fused_rmsnorm_nodes(gm) == []
    with torch.no_grad():
        assert torch.equal(model(x), gm(x))


def test_rmsnorm_cast_chain_gates_decline() -> None:
    """Mixed base casts, fp64 compute, and a lossy junction cast each decline."""
    torch.manual_seed(1408)
    mixed = _RMSNormMixedCastBase().eval()
    double = _RMSNormDoubleBase().eval()
    junction = _RMSNormJunctionCast().eval()
    cases = (
        (mixed, torch.randn(2, 8, 16), "not provably constant"),
        (double, torch.randn(2, 8, 16, dtype=torch.float64), "explicitly computes in torch.float64"),
        (junction, torch.randn(2, 8, 16), "junction cast"),
    )
    for model, example, fragment in cases:
        gm, report = markat.simplify(model, example_inputs=(example,), config=_struct_only_config())
        _assert_rmsnorm_declined(report, fragment)
        assert _fused_rmsnorm_nodes(gm) == [], fragment
        with torch.no_grad():
            assert torch.equal(model(example), gm(example)), fragment


def test_rmsnorm_squared_operand_dtype_gates_decline() -> None:
    """Squared-operand cast/metadata dtype must match the multiply-back dtype."""
    from markat.frontend.ingest import ingest_model
    from markat.structure.specializer import run_structural_specialization

    torch.manual_seed(1409)
    x32 = torch.randn(2, 8, 16)

    model = _RMSNormSquareHalfCast().eval()
    gm, report = markat.simplify(model, example_inputs=(x32,), config=_struct_only_config())
    _assert_rmsnorm_declined(report, "squared operand cast dtype differs")
    assert _fused_rmsnorm_nodes(gm) == []
    with torch.no_grad():
        assert torch.equal(model(x32), gm(x32))

    model = _RMSNormSquareRaw().eval()
    x16 = x32.half()
    gm, report = markat.simplify(model, example_inputs=(x16,), config=_struct_only_config())
    _assert_rmsnorm_declined(report, "squared operand computes in torch.float16")
    assert _fused_rmsnorm_nodes(gm) == []
    with torch.no_grad():
        assert torch.equal(model(x16), gm(x16))

    # Raw ingested graph (no dtype metadata): the same chain declines as unknown.
    model = _RMSNormSquareRaw().eval()
    gm = ingest_model(model, example_inputs=(x32,), frontend="auto")
    events = run_structural_specialization(gm, StructuralConfig(enabled=True), {}, {})
    declines = [event for event in events if event.rule_name == RMSNORM_DECLINE_RULE]
    assert len(declines) == 1
    assert "squared operand has no cast and no dtype metadata" in declines[0].description
    assert _fused_rmsnorm_nodes(gm) == []


def test_rmsnorm_gamma_cast_and_unit_gamma_gates_decline() -> None:
    """A cast gamma declines; a unit gamma declines against a known last dim."""
    torch.manual_seed(1410)
    x = torch.randn(2, 8, 16)

    model = _RMSNormGammaHalfCast().eval()
    gamma = torch.randn(16)
    gm, report = markat.simplify(model, example_inputs=(x, gamma), config=_struct_only_config())
    _assert_rmsnorm_declined(report, "gamma cast targets a dtype other than the compute dtype")
    assert _fused_rmsnorm_nodes(gm) == []
    with torch.no_grad():
        assert torch.equal(model(x, gamma), gm(x, gamma))

    model = _RMSNormUnitGamma().eval()
    gm, report = markat.simplify(model, example_inputs=(x,), config=_struct_only_config())
    _assert_rmsnorm_declined(report, "weight shape (1,) mismatch: normalized last dim is 16")
    assert _fused_rmsnorm_nodes(gm) == []
    with torch.no_grad():
        assert torch.equal(model(x), gm(x))


def test_rmsnorm_mean_and_eps_shape_gates_never_match() -> None:
    """Non-last/non-constant means, a non-square product, and bad eps adds never match."""
    torch.manual_seed(1411)
    x = torch.randn(2, 8, 16)
    cases = (
        (_RMSNormMeanTupleDim().eval(), (x,)),
        (_RMSNormMeanNodeDim().eval(), (x,)),
        (_RMSNormDistinctSquare().eval(), (x, torch.rand(2, 8, 16))),
        (_RMSNormTensorEpsScaledMean().eval(), (x,)),
        (_RMSNormBoolEps().eval(), (x,)),
    )
    for model, inputs in cases:
        gm, report = markat.simplify(model, example_inputs=inputs, config=_struct_only_config())
        assert _by_rule(report, RMSNORM_RULE) == [], type(model).__name__
        assert _by_rule(report, RMSNORM_REWRITE_RULE) == [], type(model).__name__
        assert _by_rule(report, RMSNORM_DECLINE_RULE) == [], type(model).__name__
        with torch.no_grad():
            assert torch.allclose(model(*inputs), gm(*inputs), atol=1e-6), type(model).__name__


def test_rmsnorm_mean_without_args_cannot_match() -> None:
    """A mean node with no tensor argument is rejected by the chain matcher."""
    from markat.frontend.ingest import ingest_model

    model = _DecomposedRMSNorm().eval()
    gm = ingest_model(model, example_inputs=(torch.randn(2, 8, 16),), frontend="auto")
    assert len(_find_decomposed_rmsnorm_chains(list(gm.graph.nodes))) == 1
    mean_node = next(node for node in gm.graph.nodes if str(node.target) == "mean")
    mean_node.args = ()
    assert _mean_dim_is_last(mean_node) is True
    assert _find_decomposed_rmsnorm_chains(list(gm.graph.nodes)) == []


def test_rmsnorm_nested_mul_user_is_not_a_multiply_back() -> None:
    """A mul user holding the inverse only inside a nested arg is not a multiply-back."""
    from markat.frontend.ingest import ingest_model

    model = _RMSNormChainNoMultiplyBack().eval()
    gm = ingest_model(model, example_inputs=(torch.randn(2, 8, 16),), frontend="auto")
    assert _find_decomposed_rmsnorm_chains(list(gm.graph.nodes)) == []
    rsqrt_node = next(
        node for node in gm.graph.nodes if getattr(node.target, "__name__", str(node.target)) == "rsqrt"
    )
    x_node = next(node for node in gm.graph.nodes if node.op == "placeholder")
    gm.graph.create_node("call_function", torch.mul, args=((rsqrt_node, x_node), 1.0), name="nested_mul")
    assert _find_decomposed_rmsnorm_chains(list(gm.graph.nodes)) == []


def _raw_rmsnorm_events(model: nn.Module, inputs) -> list:
    from markat.frontend.ingest import ingest_model
    from markat.structure.specializer import run_structural_specialization

    gm = ingest_model(model, example_inputs=inputs, frontend="auto")
    events = run_structural_specialization(gm, StructuralConfig(enabled=True), {}, {})
    return gm, events


def test_rmsnorm_unit_gamma_without_last_dim_metadata_declines() -> None:
    """Raw graph: unit gamma with no concrete last-dim metadata declines."""
    torch.manual_seed(1412)
    gm, events = _raw_rmsnorm_events(_RMSNormUnitGamma().eval(), (torch.randn(2, 8, 16),))
    declines = [event for event in events if event.rule_name == RMSNORM_DECLINE_RULE]
    assert len(declines) == 1
    assert "unit gamma with no concrete last-dim metadata" in declines[0].description
    assert _fused_rmsnorm_nodes(gm) == []


def test_rmsnorm_no_gamma_without_last_dim_metadata_declines() -> None:
    """Raw no-gamma chain: no concrete last dim, so the fused shape is unknown."""
    torch.manual_seed(1413)
    gm, events = _raw_rmsnorm_events(_DecomposedRMSNormNoWeight().eval(), (torch.randn(2, 8, 16),))
    declines = [event for event in events if event.rule_name == RMSNORM_DECLINE_RULE]
    assert len(declines) == 1
    assert "no gamma and no concrete last-dim metadata" in declines[0].description
    assert [event.rule_name for event in events if event.rule_name == RMSNORM_RULE] == [RMSNORM_RULE]
    assert _fused_rmsnorm_nodes(gm) == []


def test_rmsnorm_placeholder_gamma_shape_then_dtype_gates_decline() -> None:
    """Raw placeholder gamma: shape unknown first, then dtype unknown once shaped."""
    torch.manual_seed(1414)
    x = torch.randn(2, 8, 16)
    gamma = torch.randn(16)

    # With propagated metadata the same placeholder gamma rewrites (control).
    model = _RMSNormDirectGamma().eval()
    gm, report = markat.simplify(model, example_inputs=(x, gamma), config=_struct_only_config())
    assert len(_by_rule(report, RMSNORM_REWRITE_RULE)) == 1
    with torch.no_grad():
        assert torch.allclose(model(x, gamma), gm(x, gamma), atol=1e-6)

    gm, events = _raw_rmsnorm_events(_RMSNormDirectGamma().eval(), (x, gamma))
    declines = [event for event in events if event.rule_name == RMSNORM_DECLINE_RULE]
    assert len(declines) == 1
    assert "weight shape unknown" in declines[0].description

    gm, events = _raw_rmsnorm_events(_RMSNormDirectGamma().eval(), (x, gamma))
    gamma_node = next(node for node in gm.graph.nodes if node.name == "gamma")
    gamma_node.meta["markat_shape"] = (16,)
    from markat.structure.specializer import run_structural_specialization

    events = run_structural_specialization(gm, StructuralConfig(enabled=True), {}, {})
    declines = [event for event in events if event.rule_name == RMSNORM_DECLINE_RULE]
    assert len(declines) == 1
    assert "weight dtype unknown" in declines[0].description
    assert _fused_rmsnorm_nodes(gm) == []


def test_rmsnorm_missing_gamma_attribute_declines() -> None:
    """An unresolvable gamma get_attr declines as weight-shape-unknown, graph intact."""
    from markat.frontend.ingest import ingest_model

    model = _DecomposedRMSNorm().eval()
    gm = ingest_model(model, example_inputs=(torch.randn(2, 8, 16),), frontend="auto")
    chains = _find_decomposed_rmsnorm_chains(list(gm.graph.nodes))
    assert len(chains) == 1
    weight_node = next(node for node in gm.graph.nodes if node.op == "get_attr" and str(node.target) == "weight")
    weight_node.target = "missing_weight"
    weight_node.meta.clear()
    reason, dim, _eps, _weight, _terminal = _evaluate_rmsnorm_chain(gm, chains[0])
    assert dim is None
    assert reason is not None and "weight shape unknown" in reason
    assert _fused_rmsnorm_nodes(gm) == []


def _assert_tensor_metadata(value) -> None:
    """Stand-in assert-node target for the weight-mul user walk (name matters)."""
    return None


def test_rmsnorm_weight_mul_walks_past_assert_and_nested_users() -> None:
    """Assert users are ignored and nested-arg mul users are not gamma candidates."""
    from markat.frontend.ingest import ingest_model

    model = _DecomposedRMSNorm().eval()
    gm = ingest_model(model, example_inputs=(torch.randn(2, 8, 16),), frontend="auto")
    chain = _find_decomposed_rmsnorm_chains(list(gm.graph.nodes))[0]
    gm.graph.create_node("call_function", _assert_tensor_metadata, args=(chain.mulback_node,), name="assert_user")
    candidates, _path = _rmsnorm_weight_mul(chain)
    assert len(candidates) == 1
    assert candidates[0][0].name != chain.mulback_node.name
    reason, dim, _eps, weight_operand, _terminal = _evaluate_rmsnorm_chain(gm, chain)
    assert reason is None and dim == 16 and weight_operand is not None

    model = _DecomposedRMSNormNoWeight().eval()
    gm = ingest_model(model, example_inputs=(torch.randn(2, 8, 16),), frontend="auto")
    chain = _find_decomposed_rmsnorm_chains(list(gm.graph.nodes))[0]
    x_node = next(node for node in gm.graph.nodes if node.op == "placeholder")
    gm.graph.create_node(
        "call_function", torch.mul, args=((chain.mulback_node, x_node), 1.0), name="nested_mul_user"
    )
    # A ternary mul user (two tensor operands plus a scalar) is not a gamma either.
    gm.graph.create_node(
        "call_function", torch.mul, args=(chain.mulback_node, x_node, 2.0), name="scalar_mul_user"
    )
    candidates, _path = _rmsnorm_weight_mul(chain)
    assert candidates == []


class _RecomputedHalfRoPE(nn.Module):
    """Rotate-half cat with the half bound recomputed inline at each slice."""

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        rotated = torch.cat((-x[..., x.shape[-1] // 2 :], x[..., : x.shape[-1] // 2]), dim=-1)
        return (x * cos) + (rotated * sin)


class _RoPECATDim0(nn.Module):
    """Rotate-half slices concatenated on dim 0 instead of the last dim."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat((-x[..., 8:], x[..., :8]), dim=0)


class _RoPECATStepped(nn.Module):
    """Stepped (strided) slices: not complementary halves at step 1."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat((-x[..., 1::2], x[..., ::2]), dim=-1)


class _RoPECATBoundedHi(nn.Module):
    """High slice with a finite end: not the open-ended second half."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat((-x[..., 8:10], x[..., :8]), dim=-1)


class _RoPECATFullLo(nn.Module):
    """Low slice spanning the whole last dim: bounds cannot complement."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat((-x[..., 8:], x[..., :]), dim=-1)


class _RoPECATFirstAxisSlices(nn.Module):
    """Rotate-half slices taken on the first axis (export slice dim 0)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat((-x[1:, :], x[:1, :]), dim=0)


class _RoPECATReturned(nn.Module):
    """Rotate-half cat returned directly, never multiplied by sin."""

    def forward(self, x: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        return torch.cat((-x[..., 8:], x[..., :8]), dim=-1)


class _RoPECATMulOnly(nn.Module):
    """Rotate-half cat multiplied by sin but never added to ``x * cos``."""

    def forward(self, x: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        rotated = torch.cat((-x[..., 8:], x[..., :8]), dim=-1)
        return rotated * sin


class _RoPEPlainSliceWrites(nn.Module):
    """Paired slice writes of plain slices (no computed rotation values)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = x.clone()
        half = x.shape[-1] // 2
        out[..., :half] = x[..., half:]
        out[..., half:] = x[..., :half]
        return out


class _RoPEWholeCopy(nn.Module):
    """Whole-tensor copy_ write: not a slice write on the last dim."""

    def forward(self, x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        out = x.clone()
        out.copy_(x * scale)
        return out


def test_rope_recomputed_half_bounds_count_once() -> None:
    """Separately recomputed (but structurally equal) half bounds still count."""
    from markat.frontend.ingest import ingest_model

    torch.manual_seed(1415)
    model = _RecomputedHalfRoPE().eval()
    x = torch.randn(2, 4, 8, 16)
    inputs = (x, torch.randn_like(x), torch.randn_like(x))
    gm = ingest_model(model, example_inputs=inputs, frontend="auto")
    assert _count_rope_idioms(list(gm.graph.nodes)) == (1, 0)
    events = _diagnose_unlowered_idioms(gm)
    assert [event.rule_name for event in events] == [ROPE_RULE]
    assert "1 rotate-half cat" in events[0].description
    with torch.no_grad():
        assert torch.allclose(model(*inputs), gm(*inputs), atol=1e-6)


def test_rope_cat_near_miss_gates_do_not_count() -> None:
    """Each near-miss rotate-half cat fails exactly one completion gate: count 0."""
    from markat.frontend.ingest import ingest_model

    torch.manual_seed(1416)
    x = torch.randn(2, 8, 16)
    sin = torch.randn_like(x)
    cases = (
        (_RoPECATDim0().eval(), (x,)),
        (_RoPECATStepped().eval(), (x,)),
        (_RoPECATBoundedHi().eval(), (x,)),
        (_RoPECATFullLo().eval(), (x,)),
        (_RoPECATReturned().eval(), (x, sin)),
        (_RoPECATMulOnly().eval(), (x, sin)),
    )
    for model, inputs in cases:
        gm = ingest_model(model, example_inputs=inputs, frontend="auto")
        assert _count_rope_idioms(list(gm.graph.nodes)) == (0, 0), type(model).__name__
        assert _diagnose_unlowered_idioms(gm) == [], type(model).__name__
        with torch.no_grad():
            assert torch.allclose(model(*inputs), gm(*inputs), atol=1e-6), type(model).__name__

    # Export spelling carries an explicit slice dim: first-axis slices are not last-dim.
    first_axis = _RoPECATFirstAxisSlices().eval()
    square = torch.randn(4, 16)
    gm = ingest_model(first_axis, example_inputs=(square,), frontend="export")
    assert _count_rope_idioms(list(gm.graph.nodes)) == (0, 0)
    assert _diagnose_unlowered_idioms(gm) == []
    with torch.no_grad():
        assert torch.allclose(first_axis(square), gm(square), atol=1e-6)


def test_rope_non_list_cat_and_nested_operands_do_not_complete() -> None:
    """Non-list cat operands and nested (non-direct) mul/add operands never count."""
    from markat.frontend.ingest import ingest_model

    graph = fx.Graph()
    x_node = _fx_placeholder(graph, "x")
    _fx_function(graph, torch.cat, (x_node, -1))
    assert _count_rope_idioms(list(graph.nodes)) == (0, 0)

    torch.manual_seed(1417)
    x = torch.randn(2, 4, 8, 16)
    inputs = (x, torch.randn_like(x), torch.randn_like(x))
    gm = ingest_model(_RoPECAT().eval(), example_inputs=inputs, frontend="auto")
    assert _count_rope_idioms(list(gm.graph.nodes)) == (1, 0)

    # Nested mul operand: the cat is inside a tuple arg, not a direct mul operand.
    model = _RoPECATReturned().eval()
    gm = ingest_model(model, example_inputs=(x, inputs[2]), frontend="auto")
    cat_node = next(node for node in gm.graph.nodes if "cat" in str(node.target))
    sin_node = [node for node in gm.graph.nodes if node.op == "placeholder"][1]
    gm.graph.create_node("call_function", torch.mul, args=((cat_node, sin_node),), name="nested_mul")
    assert _count_rope_idioms(list(gm.graph.nodes)) == (0, 0)

    # Nested add operand: the mul(cat, sin) result is inside a tuple arg.
    model = _RoPECATMulOnly().eval()
    gm = ingest_model(model, example_inputs=(x, inputs[2]), frontend="auto")
    mul_node = next(
        node
        for node in gm.graph.nodes
        if "mul" in str(node.target) and any("cat" in str(arg.target) for arg in node.args if isinstance(arg, fx.Node))
    )
    x_node = next(node for node in gm.graph.nodes if node.op == "placeholder")
    gm.graph.create_node("call_function", torch.add, args=((mul_node, x_node), sin_node), name="nested_add")
    assert _count_rope_idioms(list(gm.graph.nodes)) == (0, 0)


def test_rope_plain_and_whole_tensor_copies_are_not_slice_writes() -> None:
    """Plain-slice copy values and whole-tensor copies are not paired RoPE writes."""
    from markat.frontend.ingest import ingest_model

    torch.manual_seed(1418)
    x = torch.randn(2, 4, 8, 16)
    plain = _RoPEPlainSliceWrites().eval()
    gm = ingest_model(plain, example_inputs=(x,), frontend="export")
    assert _count_rope_idioms(list(gm.graph.nodes)) == (0, 0)
    assert _diagnose_unlowered_idioms(gm) == []
    with torch.no_grad():
        assert torch.allclose(plain(x), gm(x), atol=1e-6)

    whole = _RoPEWholeCopy().eval()
    inputs = (x, torch.randn_like(x))
    gm = ingest_model(whole, example_inputs=inputs, frontend="export")
    assert _count_rope_idioms(list(gm.graph.nodes)) == (0, 0)
    assert _diagnose_unlowered_idioms(gm) == []
    with torch.no_grad():
        assert torch.allclose(whole(*inputs), gm(*inputs), atol=1e-6)


# ---------------------------------------------------------------------------
# MKT-1329 slice 2b: RoPE slice-write -> cat recognizer (rewrite + declines)
# ---------------------------------------------------------------------------


class _RoPESliceWritesHiFirst(nn.Module):
    """Paired half writes in reverse graph order (high half written first)."""

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        out = x.clone()
        half = x.shape[-1] // 2
        x1 = x[..., :half]
        x2 = x[..., half:]
        out[..., half:] = x2 * cos[..., half:] + x1 * sin[..., half:]
        out[..., :half] = x1 * cos[..., :half] - x2 * sin[..., :half]
        return out


class _RoPEDoubleSliceWrites(nn.Module):
    """Two independent paired-write destinations lowered in one graph."""

    def forward(
        self, x: torch.Tensor, y: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        half = x.shape[-1] // 2
        out_x = x.clone()
        x1, x2 = x[..., :half], x[..., half:]
        out_x[..., :half] = x1 * cos[..., :half] - x2 * sin[..., :half]
        out_x[..., half:] = x2 * cos[..., half:] + x1 * sin[..., half:]
        out_y = y.clone()
        y1, y2 = y[..., :half], y[..., half:]
        out_y[..., :half] = y1 * cos[..., :half] - y2 * sin[..., :half]
        out_y[..., half:] = y2 * cos[..., half:] + y1 * sin[..., half:]
        return out_x + out_y


class _RoPEGappedSliceWrites(nn.Module):
    """Computed writes leaving a coverage gap in the last dim."""

    def forward(self, x: torch.Tensor, cos: torch.Tensor) -> torch.Tensor:
        out = x.clone()
        out[..., :4] = x[..., :4] * cos[..., :4]
        out[..., 6:] = x[..., 6:] * cos[..., 6:]
        return out


class _RoPEOverlappingSliceWrites(nn.Module):
    """Computed writes overlapping in the last dim."""

    def forward(self, x: torch.Tensor, cos: torch.Tensor) -> torch.Tensor:
        out = x.clone()
        out[..., :10] = x[..., :10] * cos[..., :10]
        out[..., 8:] = x[..., 8:] * cos[..., 8:]
        return out


class _RoPEThreeSliceWrites(nn.Module):
    """Three computed writes tiling the last dim in thirds."""

    def forward(self, x: torch.Tensor, cos: torch.Tensor) -> torch.Tensor:
        out = x.clone()
        out[..., :4] = x[..., :4] * cos[..., :4]
        out[..., 4:8] = x[..., 4:8] * cos[..., 4:8]
        out[..., 8:] = x[..., 8:] * cos[..., 8:]
        return out


class _RoPEAliasedDestSliceWrites(nn.Module):
    """Paired writes into the input placeholder itself (aliasing destination)."""

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        half = x.shape[-1] // 2
        x1, x2 = x[..., :half].clone(), x[..., half:].clone()
        x[..., :half] = x1 * cos[..., :half] - x2 * sin[..., :half]
        x[..., half:] = x2 * cos[..., half:] + x1 * sin[..., half:]
        return x


class _RoPEExtraPlainWrite(nn.Module):
    """Paired computed writes plus a later plain write mutating the destination."""

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        out = x.clone()
        half = x.shape[-1] // 2
        x1, x2 = x[..., :half], x[..., half:]
        out[..., :half] = x1 * cos[..., :half] - x2 * sin[..., :half]
        out[..., half:] = x2 * cos[..., half:] + x1 * sin[..., half:]
        out[..., :2] = x[..., :2]
        return out


class _RoPEInPlaceAfterWrites(nn.Module):
    """Paired computed writes followed by an in-place add on the destination."""

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        out = x.clone()
        half = x.shape[-1] // 2
        x1, x2 = x[..., :half], x[..., half:]
        out[..., :half] = x1 * cos[..., :half] - x2 * sin[..., :half]
        out[..., half:] = x2 * cos[..., half:] + x1 * sin[..., half:]
        out.add_(1.0)
        return out


class _RoPESharedValueSliceWrites(nn.Module):
    """First computed value also feeds the second write (not single-use)."""

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        out = x.clone()
        half = x.shape[-1] // 2
        x1, x2 = x[..., :half], x[..., half:]
        first = x1 * cos[..., :half] - x2 * sin[..., :half]
        out[..., :half] = first
        out[..., half:] = x2 * cos[..., half:] + first * sin[..., half:]
        return out


class _RoPEIntermediateReadSliceWrites(nn.Module):
    """Destination slice read between the writes sees a partial destination."""

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        out = x.clone()
        half = x.shape[-1] // 2
        x1, x2 = x[..., :half], x[..., half:]
        out[..., :half] = x1 * cos[..., :half] - x2 * sin[..., :half]
        mid = out[..., :half] * 2.0
        out[..., half:] = x2 * cos[..., half:] + x1 * sin[..., half:]
        return out + torch.cat((mid, mid), dim=-1)


class _RoPEBroadcastSliceWrites(nn.Module):
    """First value broadcasts into its slice instead of tiling it exactly.

    Eager/canonicalized form only (the broadcast test below pins the decline
    on a manual graph: ingest materializes the broadcast as expand+copy_, so
    the eager form never reaches the recognizer as a computed write).
    """

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        out = x.clone()
        half = x.shape[-1] // 2
        x1, x2 = x[..., :half], x[..., half:]
        narrow = x[..., :1] * cos[..., :1] - x[..., 1:2] * sin[..., :1]
        out[..., :half] = narrow
        out[..., half:] = x2 * cos[..., half:] + x1 * sin[..., half:]
        return out


class _RoPEDtypeMismatchSliceWrites(nn.Module):
    """Computed values in float64 written into a float32 destination."""

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        out = x.clone()
        half = x.shape[-1] // 2
        x1, x2 = x[..., :half], x[..., half:]
        out[..., :half] = x1.double() * cos[..., :half].double() - x2.double() * sin[..., :half].double()
        out[..., half:] = x2.double() * cos[..., half:].double() + x1.double() * sin[..., half:].double()
        return out


class _RoPEInterleavedOddDim(nn.Module):
    """Interleaved writes on an odd last dim: even/odd values differ in size."""

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        out[..., 0::2] = x[..., 0::2] * cos[..., 0::2] - x[..., 0::2] * sin[..., 0::2]
        out[..., 1::2] = x[..., 1::2] * cos[..., 1::2] + x[..., 1::2] * sin[..., 1::2]
        return out


def _rope_inputs(seed: int, shape: tuple[int, ...] = (2, 4, 8, 16)):
    torch.manual_seed(seed)
    x = torch.randn(*shape)
    return x, torch.randn_like(x), torch.randn_like(x)


def _assert_rope_decline(model: nn.Module, inputs: tuple, reason_fragment: str) -> None:
    gm, report = markat.simplify(
        model, example_inputs=inputs, config=_struct_only_config(frontend="export")
    )
    declines = _by_rule(report, ROPE_DECLINE_RULE)
    assert len(declines) == 1, [event.rule_name for event in report.rewrites]
    assert reason_fragment in declines[0].description, declines[0].description
    assert _by_rule(report, ROPE_REWRITE_RULE) == []
    assert _by_rule(report, ROPE_INTERLEAVED_RULE) == []
    assert any("copy_" in str(node.target) for node in gm.graph.nodes)
    with torch.no_grad():
        assert torch.equal(model(*[t.clone() for t in inputs]), gm(*inputs))


def test_rope_slice_writes_hi_first_rewritten_to_cat() -> None:
    model = _RoPESliceWritesHiFirst().eval()
    inputs = _rope_inputs(1501)
    gm, report = markat.simplify(model, example_inputs=inputs, config=_struct_only_config())
    assert len(_by_rule(report, ROPE_REWRITE_RULE)) == 1
    assert not any("copy_" in str(node.target) for node in gm.graph.nodes)
    with torch.no_grad():
        assert torch.equal(model(*inputs), gm(*inputs))


def test_rope_double_slice_writes_both_rewritten() -> None:
    torch.manual_seed(1502)
    model = _RoPEDoubleSliceWrites().eval()
    x, cos, sin = _rope_inputs(1502)
    y = torch.randn_like(x)
    inputs = (x, y, cos, sin)
    gm, report = markat.simplify(model, example_inputs=inputs, config=_struct_only_config(frontend="export"))
    assert len(_by_rule(report, ROPE_REWRITE_RULE)) == 2
    assert not any("copy_" in str(node.target) for node in gm.graph.nodes)
    with torch.no_grad():
        assert torch.equal(model(*inputs), gm(*inputs))


def test_rope_gap_and_overlap_writes_decline_partition() -> None:
    x, cos, _sin = _rope_inputs(1503)
    for model in (_RoPEGappedSliceWrites().eval(), _RoPEOverlappingSliceWrites().eval()):
        _assert_rope_decline(model, (x, cos), "do not partition")


def test_rope_three_writes_decline_exactly_two() -> None:
    x, cos, _sin = _rope_inputs(1504)
    _assert_rope_decline(_RoPEThreeSliceWrites().eval(), (x, cos), "exactly 2")


def test_rope_aliased_placeholder_dest_declines_fresh() -> None:
    inputs = _rope_inputs(1505)
    _assert_rope_decline(_RoPEAliasedDestSliceWrites().eval(), inputs, "fresh")


def test_rope_extra_mutations_decline_destination_mutated_elsewhere() -> None:
    inputs = _rope_inputs(1506)
    for model in (_RoPEExtraPlainWrite().eval(), _RoPEInPlaceAfterWrites().eval()):
        _assert_rope_decline(model, inputs, "mutated elsewhere")


def test_rope_shared_value_declines_single_use() -> None:
    _assert_rope_decline(_RoPESharedValueSliceWrites().eval(), _rope_inputs(1507), "single-use")


def test_rope_intermediate_read_declines() -> None:
    _assert_rope_decline(
        _RoPEIntermediateReadSliceWrites().eval(), _rope_inputs(1508), "before all paired writes"
    )


def test_rope_broadcast_value_declines_shape_tiling() -> None:
    """Manual pin: a value whose shape cannot tile its slice declines.

    The eager broadcast form (``_RoPEBroadcastSliceWrites``) is materialized
    by ingest as flatten+expand into the ``copy_``, so it never forms a
    computed-write group; the recognizer's shape gate is pinned here on a
    hand-built graph whose first value provably has the wrong last dim.
    """
    from markat.structure.specializer import _try_rewrite_rope_slice_writes

    gm = _manual_rope_graph(with_shape_meta=True, first_value_shape=(2, 1))
    events, declines = _try_rewrite_rope_slice_writes(gm, {})
    assert events == []
    assert len(declines) == 1
    assert "do not tile" in declines[0].description

    # Rank-mismatched value shapes decline on the shape-mismatch gate too.
    gm = _manual_rope_graph(with_shape_meta=True, first_value_shape=(8,))
    events, declines = _try_rewrite_rope_slice_writes(gm, {})
    assert events == []
    assert len(declines) == 1
    assert "against destination shape" in declines[0].description


def test_rope_dtype_mismatch_value_declines_dtype_proof() -> None:
    _assert_rope_decline(_RoPEDtypeMismatchSliceWrites().eval(), _rope_inputs(1510), "dtype")


def test_rope_interleaved_odd_dim_declines_shape_tiling() -> None:
    _assert_rope_decline(_RoPEInterleavedOddDim().eval(), _rope_inputs(1511, (2, 4, 8, 15)), "interleave")


def test_rope_plain_paired_writes_stay_silent_through_simplify() -> None:
    """Plain (non-computed) paired writes are not candidates: no events."""
    torch.manual_seed(1512)
    model = _RoPEPlainSliceWrites().eval()
    x = torch.randn(2, 4, 8, 16)
    gm, report = markat.simplify(model, example_inputs=(x,), config=_struct_only_config(frontend="export"))
    assert _by_rule(report, ROPE_REWRITE_RULE) == []
    assert _by_rule(report, ROPE_INTERLEAVED_RULE) == []
    assert _by_rule(report, ROPE_DECLINE_RULE) == []
    assert _by_rule(report, ROPE_RULE) == []
    with torch.no_grad():
        assert torch.equal(model(x), gm(x))


def test_rope_rewritten_graph_exports_without_scatternd() -> None:
    """Export census pin: rewritten half/interleaved graphs have no ScatterND."""
    import tempfile

    import onnxruntime as ort

    for model, seed in ((_RoPESliceWrites().eval(), 1513), (_RoPEInterleavedSliceWrites().eval(), 1514)):
        inputs = _rope_inputs(seed)
        gm, _report = markat.simplify(model, example_inputs=inputs, config=_struct_only_config())
        with tempfile.TemporaryDirectory() as tmp:
            proto, _ = markat.export_onnx(gm, inputs, output_path=f"{tmp}/rope.onnx", verify_ort=False)
            op_types = [node.op_type for node in proto.graph.node]
            assert "ScatterND" not in op_types, (type(model).__name__, op_types)
            assert "Concat" in op_types, op_types
            sess = ort.InferenceSession(f"{tmp}/rope.onnx", providers=["CPUExecutionProvider"])
            feed = {
                sess.get_inputs()[i].name: inputs[i].numpy() for i in range(len(inputs))
            }
            ort_out = sess.run(None, feed)[0]
        with torch.no_grad():
            max_abs = float((torch.from_numpy(ort_out) - model(*inputs)).abs().max())
        assert max_abs <= 1e-5, type(model).__name__


def _assert_rope_leaf(tensor: torch.Tensor) -> torch.Tensor:
    """Fake assert consumer: name starts with ``_assert`` (detector convention)."""
    return tensor


def _manual_rope_meta(shape: tuple[int, ...] | None, with_dtype: bool = True) -> dict:
    meta: dict = {}
    if shape is not None:
        meta["markat_shape"] = shape
    if with_dtype:
        meta["tensor_meta"] = SimpleNamespace(dtype=torch.float32, shape=shape)
    return meta


def _manual_rope_graph(
    *,
    with_shape_meta: bool,
    with_dtype_meta: bool = True,
    copy_result_user: bool = False,
    slice_also_read: bool = False,
    traced_spelling: bool = False,
    first_value_shape: tuple[int, ...] | None = None,
    assert_users: bool = False,
) -> fx.GraphModule:
    """Hand-built paired half-write graph for branch pins the eager forms miss."""
    graph = fx.Graph()
    x = _fx_placeholder(graph, "x")
    dest_shape = (2, 16)
    value_shape = (2, 8)
    if traced_spelling:
        dest = _fx_method(graph, "clone", (x,))
    else:
        dest = _fx_function(graph, torch.ops.aten.clone.default, (x,))
    dest.meta.update(_manual_rope_meta(dest_shape if with_shape_meta else None, with_dtype_meta))
    writes = []
    for lo in (True, False):
        if traced_spelling:
            sl = slice(0, 8) if lo else slice(8, None)
            dest_slice = _fx_function(graph, operator.getitem, (dest, (Ellipsis, sl)))
            value_slice = _fx_function(graph, operator.getitem, (x, (Ellipsis, sl)))
        else:
            start, end = (0, 8) if lo else (8, 2**63 - 1)
            dest_slice = _fx_function(graph, torch.ops.aten.slice.Tensor, (dest, -1, start, end))
            value_slice = _fx_function(graph, torch.ops.aten.slice.Tensor, (x, -1, start, end))
        dest_slice.meta.update(_manual_rope_meta(value_shape if with_shape_meta else None, with_dtype_meta))
        if assert_users and lo:
            _fx_function(graph, _assert_rope_leaf, (dest_slice,))
        value_fn = operator.mul if traced_spelling else torch.ops.aten.mul.Tensor
        value = _fx_function(graph, value_fn, (value_slice, value_slice))
        write_value_shape = first_value_shape if (lo and first_value_shape is not None) else value_shape
        value.meta.update(_manual_rope_meta(write_value_shape if with_shape_meta else None, with_dtype_meta))
        if traced_spelling:
            copy_node = _fx_method(graph, "copy_", (dest_slice, value))
        else:
            copy_node = _fx_function(graph, torch.ops.aten.copy_.default, (dest_slice, value))
        writes.append((dest_slice, copy_node))
        if assert_users and lo:
            _fx_function(graph, _assert_rope_leaf, (copy_node,))
        if slice_also_read and lo:
            _fx_function(graph, value_fn, (dest_slice, value_slice))
        if copy_result_user and lo:
            extra_fn = operator.add if traced_spelling else torch.ops.aten.add.Tensor
            _fx_function(graph, extra_fn, (copy_node, value))
    graph.output(dest)
    gm = fx.GraphModule(nn.Module(), graph)
    gm.recompile()
    return gm


def test_rope_manual_graph_unknown_shapes_decline() -> None:
    """Manual pin: dtype-known but shape-unknown groups decline on shape proof."""
    from markat.structure.specializer import _try_rewrite_rope_slice_writes

    gm = _manual_rope_graph(with_shape_meta=False, with_dtype_meta=True)
    events, declines = _try_rewrite_rope_slice_writes(gm, {})
    assert events == []
    assert len(declines) == 1
    assert declines[0].rule_name == ROPE_DECLINE_RULE
    assert "concrete" in declines[0].description


def test_rope_manual_graph_copy_result_and_slice_read_decline() -> None:
    """Manual pins: consumed copy_ results and also-read dest slices decline."""
    from markat.structure.specializer import _try_rewrite_rope_slice_writes

    gm = _manual_rope_graph(with_shape_meta=True, copy_result_user=True)
    events, declines = _try_rewrite_rope_slice_writes(gm, {})
    assert events == []
    assert len(declines) == 1
    assert "copy_ result" in declines[0].description

    gm = _manual_rope_graph(with_shape_meta=True, slice_also_read=True)
    events, declines = _try_rewrite_rope_slice_writes(gm, {})
    assert events == []
    assert len(declines) == 1
    assert "also read" in declines[0].description


def test_rope_manual_graph_assert_users_erased_on_rewrite() -> None:
    """Leaf assert consumers of the copy_/dest-slice are erased with them."""
    from markat.structure.specializer import _try_rewrite_rope_slice_writes

    gm = _manual_rope_graph(with_shape_meta=True, assert_users=True)
    events, declines = _try_rewrite_rope_slice_writes(gm, {})
    assert declines == []
    assert [event.rule_name for event in events] == [ROPE_REWRITE_RULE]
    assert not any("copy_" in str(node.target) for node in gm.graph.nodes)
    assert not any("_assert_rope_leaf" in str(node.target) for node in gm.graph.nodes)


def test_rope_manual_traced_spelling_graph_rewrites_to_cat() -> None:
    """Traced spellings (getitem/call_method) rewrite to an aten cat node."""
    from markat.structure.specializer import _try_rewrite_rope_slice_writes

    gm = _manual_rope_graph(with_shape_meta=True, traced_spelling=True)
    events, declines = _try_rewrite_rope_slice_writes(gm, {})
    assert declines == []
    assert [event.rule_name for event in events] == [ROPE_REWRITE_RULE]
    assert not any("copy_" in str(node.target) for node in gm.graph.nodes)
    assert any("aten.cat" in str(node.target) for node in gm.graph.nodes)


# ---------------------------------------------------------------------------
# MKT-1336 slice 2c: eager GQA attention -> SDPA recognizer.
#
# Parity pins measured on this host (torch 2.13 CPU, eager reference vs the
# fp32-preserved SDPA construction, randn*2 GQA shapes incl. chunked
# L=50/S=241): fp32 SQNR ~130 dB, fp16-with-fp32-upcast ~69-71 dB, bf16-with-
# fp32-upcast ~51-53 dB, stable across input scales 1x-8x. No-cast fp16/bf16
# chains measure 58.9/40.6 dB against native SDPA because SDPA kernels upcast
# the softmax internally while the eager chain rounds scores/weights in the
# low-precision dtype, so those chains decline. Pins below sit under the
# measured values with cross-host margin, not at them.
# ---------------------------------------------------------------------------

EAGER_SDPA_RULE = "eager_attention_to_sdpa"
EAGER_SDPA_DECLINE_RULE = "eager_attention_to_sdpa_declined"
_SDPA_FP32_SQNR_PIN_DB = 115.0
_SDPA_FP16_SQNR_PIN_DB = 62.0
_SDPA_BF16_SQNR_PIN_DB = 46.0


def _sqnr_db(reference: torch.Tensor, candidate: torch.Tensor) -> float:
    ref = reference.detach().float().reshape(-1)
    cand = candidate.detach().float().reshape(-1)
    noise = float(((ref - cand) ** 2).sum())
    if noise == 0.0:
        return float("inf")
    return 10.0 * math.log10(float((ref**2).sum()) / noise)


def _sdpa_nodes(gm) -> list:
    return [
        node
        for node in gm.graph.nodes
        if node.op == "call_function" and node.target is F.scaled_dot_product_attention
    ]


def _assert_eager_sdpa_rewritten(gm, report) -> None:
    assert len(_by_rule(report, EAGER_SDPA_RULE)) == 1
    assert _by_rule(report, EAGER_SDPA_DECLINE_RULE) == []
    assert _by_rule(report, EAGER_RULE) == []
    assert len(_sdpa_nodes(gm)) == 1
    assert not any(
        str(getattr(node.target, "__name__", node.target)).split(".")[0] == "softmax"
        for node in gm.graph.nodes
    )
    assert _count_eager_attention_idioms(list(gm.graph.nodes)) == 0


def _assert_eager_sdpa_declined(gm, report, fragment: str) -> None:
    declines = _by_rule(report, EAGER_SDPA_DECLINE_RULE)
    assert len(declines) == 1, [event.rule_name for event in report.rewrites]
    assert fragment in declines[0].description, declines[0].description
    assert _by_rule(report, EAGER_SDPA_RULE) == []
    assert len(_by_rule(report, EAGER_RULE)) == 1
    assert _sdpa_nodes(gm) == []
    assert any(
        str(getattr(node.target, "__name__", node.target)).split(".")[0] == "softmax"
        for node in gm.graph.nodes
    )


class _NoCastEagerAttention(nn.Module):
    """Manual softmax attention in the input dtype (no fp32 upcast anywhere)."""

    def _repeat_kv(self, x: torch.Tensor) -> torch.Tensor:
        batch, heads, seq, dim = x.shape
        return x[:, :, None, :, :].expand(batch, heads, 2, seq, dim).reshape(batch, heads * 2, seq, dim)

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        k_rep = self._repeat_kv(k)
        v_rep = self._repeat_kv(v)
        scores = torch.matmul(q, k_rep.transpose(2, 3)) / math.sqrt(q.shape[-1])
        scores = torch.where(mask, scores, torch.full_like(scores, float("-inf")))
        attn = torch.softmax(scores, dim=-1)
        return torch.matmul(attn, v_rep)


class _EagerWhereInvertedAttention(nn.Module):
    """``where(mask, -inf, scores)``: mask True means masked OUT (MHA-style)."""

    def _repeat_kv(self, x: torch.Tensor) -> torch.Tensor:
        batch, heads, seq, dim = x.shape
        return x[:, :, None, :, :].expand(batch, heads, 2, seq, dim).reshape(batch, heads * 2, seq, dim)

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        scores = torch.matmul(q.float(), self._repeat_kv(k).float().transpose(2, 3)) / math.sqrt(q.shape[-1])
        scores = torch.where(mask, torch.full_like(scores, float("-inf")), scores)
        attn = torch.softmax(scores, dim=-1)
        return torch.matmul(attn.to(v.dtype), self._repeat_kv(v))


class _EagerWhereFiniteFillerAttention(nn.Module):
    """``where(mask, scores, finfo.min)``: finite filler, not -inf."""

    def _repeat_kv(self, x: torch.Tensor) -> torch.Tensor:
        batch, heads, seq, dim = x.shape
        return x[:, :, None, :, :].expand(batch, heads, 2, seq, dim).reshape(batch, heads * 2, seq, dim)

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        scores = torch.matmul(q.float(), self._repeat_kv(k).float().transpose(2, 3)) / math.sqrt(q.shape[-1])
        scores = torch.where(mask, scores, torch.full_like(scores, torch.finfo(torch.float32).min))
        attn = torch.softmax(scores, dim=-1)
        return torch.matmul(attn.to(v.dtype), self._repeat_kv(v))


class _EagerScaleAfterAdditiveAttention(nn.Module):
    """Scale divides the already-masked scores: ``(scores + bias) / sqrt(d)``."""

    def _repeat_kv(self, x: torch.Tensor) -> torch.Tensor:
        batch, heads, seq, dim = x.shape
        return x[:, :, None, :, :].expand(batch, heads, 2, seq, dim).reshape(batch, heads * 2, seq, dim)

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        scores = torch.matmul(q, self._repeat_kv(k).transpose(2, 3))
        attn = torch.softmax((scores + mask) / math.sqrt(q.shape[-1]), dim=-1)
        return torch.matmul(attn, self._repeat_kv(v))


class _EagerSoftmaxMultiConsumerAttention(nn.Module):
    """Softmax weights feed both the AV matmul and a downstream mean."""

    def _repeat_kv(self, x: torch.Tensor) -> torch.Tensor:
        batch, heads, seq, dim = x.shape
        return x[:, :, None, :, :].expand(batch, heads, 2, seq, dim).reshape(batch, heads * 2, seq, dim)

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        scores = torch.matmul(q.float(), self._repeat_kv(k).float().transpose(2, 3)) / math.sqrt(q.shape[-1])
        scores = torch.where(mask, scores, torch.full_like(scores, float("-inf")))
        attn = torch.softmax(scores, dim=-1)
        return torch.matmul(attn.to(v.dtype), self._repeat_kv(v)) + attn.mean(dim=-1, keepdim=True)


class _EagerDropoutAttention(nn.Module):
    """Attn dropout between softmax and the AV matmul (eval p=0 identity)."""

    def _repeat_kv(self, x: torch.Tensor) -> torch.Tensor:
        batch, heads, seq, dim = x.shape
        return x[:, :, None, :, :].expand(batch, heads, 2, seq, dim).reshape(batch, heads * 2, seq, dim)

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        scores = torch.matmul(q.float(), self._repeat_kv(k).float().transpose(2, 3)) / math.sqrt(q.shape[-1])
        scores = torch.where(mask, scores, torch.full_like(scores, float("-inf")))
        attn = F.dropout(torch.softmax(scores, dim=-1), p=0.0)
        return torch.matmul(attn.to(v.dtype), self._repeat_kv(v))


def test_eager_gqa_rewrites_to_sdpa_auto_and_export() -> None:
    """Slice 2c failing-first pin: detector-complete fp32 chain -> one SDPA node.

    Pre-fix this emitted the slice-1 diagnostic and kept the matmul/where/
    softmax chain. Auto spelling folds scale to the sqrt(shape) node (SDPA
    default scale carries it); export folds it to the scalar 4.0 (explicit).
    """
    from markat.frontend.ingest import ingest_model

    torch.manual_seed(1600)
    model = _EagerGQAAttention().eval()
    inputs = _attn_inputs()
    raw = ingest_model(model, example_inputs=inputs, frontend="auto")
    assert _count_eager_attention_idioms(list(raw.graph.nodes)) == 1
    for frontend, expected_scale in (("auto", None), ("export", 0.25)):
        gm, report = markat.simplify(model, example_inputs=inputs, config=_struct_only_config(frontend))
        _assert_eager_sdpa_rewritten(gm, report)
        node = _sdpa_nodes(gm)[0]
        assert node.kwargs.get("scale") == expected_scale, (frontend, node.kwargs)
        assert node.kwargs.get("enable_gqa", False) is False
        with torch.no_grad():
            out = gm(*inputs)
            ref = model(*inputs)
        assert _sqnr_db(ref, out) >= _SDPA_FP32_SQNR_PIN_DB, frontend


def test_eager_gqa_fp16_bf16_upcast_chains_rewrite_within_measured_pins() -> None:
    """fp16/bf16 inputs with explicit .float() upcast keep fp32 SDPA compute."""
    torch.manual_seed(1601)
    model = _EagerGQAAttention().eval()
    q, k, v, mask = _attn_inputs()
    for dtype, pin in ((torch.float16, _SDPA_FP16_SQNR_PIN_DB), (torch.bfloat16, _SDPA_BF16_SQNR_PIN_DB)):
        inputs = (q.to(dtype), k.to(dtype), v.to(dtype), mask)
        gm, report = markat.simplify(model, example_inputs=inputs, config=_struct_only_config())
        _assert_eager_sdpa_rewritten(gm, report)
        with torch.no_grad():
            out = gm(*inputs)
            ref = model(*inputs)
        assert out.dtype == dtype
        assert _sqnr_db(ref, out) >= pin, (dtype, _sqnr_db(ref, out))


def test_sdpa_semantics_match_eager_per_dtype() -> None:
    """Direct torch pin of the slice-2c numerics contract (no simplify).

    The fp32-preserved SDPA construction (cast Q/K/V to fp32, bool mask,
    explicit scale, cast output back) tracks the fp32-upcast eager chain at
    SQNR >= the pins on GQA-chunked shapes; the no-cast low-precision chains
    fall below the same pins against native SDPA, which is exactly why the
    recognizer declines them.
    """
    for dtype, pin in (
        (torch.float32, _SDPA_FP32_SQNR_PIN_DB),
        (torch.float16, _SDPA_FP16_SQNR_PIN_DB),
        (torch.bfloat16, _SDPA_BF16_SQNR_PIN_DB),
    ):
        torch.manual_seed(1602)
        q = (torch.randn(2, 8, 50, 16) * 2).to(dtype)
        k0 = (torch.randn(2, 2, 241, 16) * 2).to(dtype)
        v0 = (torch.randn(2, 2, 241, 16) * 2).to(dtype)
        k = k0[:, :, None, :, :].expand(2, 2, 4, 241, 16).reshape(2, 8, 241, 16)
        v = v0[:, :, None, :, :].expand(2, 2, 4, 241, 16).reshape(2, 8, 241, 16)
        mask = torch.rand(2, 1, 50, 241) > 0.3
        mask[..., 0] = True
        scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) / 4.0
        scores = torch.where(mask, scores, torch.full_like(scores, float("-inf")))
        eager = torch.matmul(torch.softmax(scores, dim=-1).to(dtype), v)
        preserved = F.scaled_dot_product_attention(
            q.float(), k.float(), v.float(), attn_mask=mask, scale=0.25
        ).to(dtype)
        assert _sqnr_db(eager, preserved) >= pin, (dtype, _sqnr_db(eager, preserved))

        low_scores = torch.matmul(q, k.transpose(-2, -1)) / 4.0
        low_scores = torch.where(mask, low_scores, torch.full_like(low_scores, float("-inf")))
        low_eager = torch.matmul(torch.softmax(low_scores, dim=-1), v)
        native = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=0.25)
        if dtype == torch.float32:
            assert torch.equal(low_eager.float(), eager.float())
        else:
            assert _sqnr_db(low_eager, native) < pin, (dtype, _sqnr_db(low_eager, native))


def test_nocast_fp16_bf16_chains_decline_upcast_mismatch() -> None:
    torch.manual_seed(1603)
    model = _NoCastEagerAttention().eval()
    q, k, v, mask = _attn_inputs()
    for dtype in (torch.float16, torch.bfloat16):
        inputs = (q.to(dtype), k.to(dtype), v.to(dtype), mask)
        gm, report = markat.simplify(model, example_inputs=inputs, config=_struct_only_config())
        _assert_eager_sdpa_declined(gm, report, "no-cast")
        with torch.no_grad():
            assert torch.equal(model(*inputs), gm(*inputs)), dtype


def test_eager_where_inverted_mask_rewrites_with_logical_not() -> None:
    torch.manual_seed(1604)
    model = _EagerWhereInvertedAttention().eval()
    q, k, v, _keep = _attn_inputs()
    masked_out = torch.rand(2, 1, 8, 8) > 0.5
    masked_out[..., 0] = False  # keep column 0 so no row is fully masked out
    inputs = (q, k, v, masked_out)
    gm, report = markat.simplify(model, example_inputs=inputs, config=_struct_only_config())
    _assert_eager_sdpa_rewritten(gm, report)
    node = _sdpa_nodes(gm)[0]
    mask_arg = node.kwargs.get("attn_mask")
    assert mask_arg is not None and "logical_not" in str(mask_arg.target)
    with torch.no_grad():
        assert _sqnr_db(model(*inputs), gm(*inputs)) >= _SDPA_FP32_SQNR_PIN_DB


def test_eager_where_finite_filler_declines() -> None:
    torch.manual_seed(1605)
    model = _EagerWhereFiniteFillerAttention().eval()
    inputs = _attn_inputs()
    gm, report = markat.simplify(model, example_inputs=inputs, config=_struct_only_config())
    _assert_eager_sdpa_declined(gm, report, "filler")
    with torch.no_grad():
        assert torch.equal(model(*inputs), gm(*inputs))


def test_eager_scale_after_additive_mask_rewrites_scaled_mask() -> None:
    """``(scores + bias) / sqrt(d)``: the SDPA mask must carry the scale too."""
    torch.manual_seed(1606)
    model = _EagerScaleAfterAdditiveAttention().eval()
    q, k, v, _mask = _attn_inputs()
    bias = torch.randn(2, 1, 8, 8) * 0.5
    keep = torch.rand(2, 1, 8, 8) > 0.4
    bias = torch.where(keep, bias, torch.full_like(bias, float("-inf")))
    bias[..., 0] = 0.0
    inputs = (q, k, v, bias)
    gm, report = markat.simplify(model, example_inputs=inputs, config=_struct_only_config())
    _assert_eager_sdpa_rewritten(gm, report)
    node = _sdpa_nodes(gm)[0]
    # Auto spelling: /sqrt(shape) node -> SDPA default scale (omitted kwarg);
    # the additive mask still carries the explicit above-mask factor 0.25.
    assert node.kwargs.get("scale") is None
    mask_arg = node.kwargs.get("attn_mask")
    assert mask_arg is not None and "mul" in str(mask_arg.target)
    with torch.no_grad():
        assert _sqnr_db(model(*inputs), gm(*inputs)) >= _SDPA_FP32_SQNR_PIN_DB


def test_eager_softmax_multi_consumer_declines() -> None:
    torch.manual_seed(1607)
    model = _EagerSoftmaxMultiConsumerAttention().eval()
    inputs = _attn_inputs()
    gm, report = markat.simplify(model, example_inputs=inputs, config=_struct_only_config())
    _assert_eager_sdpa_declined(gm, report, "consumers outside")
    with torch.no_grad():
        assert torch.equal(model(*inputs), gm(*inputs))


def test_eager_dropout_chain_declines_and_is_diagnosed() -> None:
    torch.manual_seed(1608)
    model = _EagerDropoutAttention().eval()
    inputs = _attn_inputs()
    gm, report = markat.simplify(model, example_inputs=inputs, config=_struct_only_config())
    _assert_eager_sdpa_declined(gm, report, "dropout")
    with torch.no_grad():
        assert torch.equal(model(*inputs), gm(*inputs))


class _EagerAttentionAnyRepeat(nn.Module):
    """Eager attention whose kv repeat factor is ``q_heads // kv_heads``."""

    def _repeat_kv(self, x: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        batch, heads, seq, dim = x.shape
        repeat = q.shape[1] // heads
        return x[:, :, None, :, :].expand(batch, heads, repeat, seq, dim).reshape(
            batch, heads * repeat, seq, dim
        )

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        scores = torch.matmul(q.float(), self._repeat_kv(k, q).float().transpose(2, 3)) / math.sqrt(q.shape[-1])
        scores = torch.where(mask, scores, torch.full_like(scores, float("-inf")))
        attn = torch.softmax(scores, dim=-1)
        return torch.matmul(attn.to(v.dtype), self._repeat_kv(v, q))


def test_eager_gqa_chunked_and_equal_head_shapes_rewrite() -> None:
    """GQA 8q/2kv chunked (L=50 vs S=241) and MHA 8q/8kv shapes rewrite."""
    torch.manual_seed(1609)
    model = _EagerAttentionAnyRepeat().eval()
    for hkv in (2, 8):
        q = torch.randn(2, 8, 50, 16) * 2
        k = torch.randn(2, hkv, 241, 16) * 2
        v = torch.randn(2, hkv, 241, 16) * 2
        mask = torch.rand(2, 1, 50, 241) > 0.7
        mask[..., 0] = True
        inputs = (q, k, v, mask)
        gm, report = markat.simplify(model, example_inputs=inputs, config=_struct_only_config())
        _assert_eager_sdpa_rewritten(gm, report)
        with torch.no_grad():
            assert _sqnr_db(model(*inputs), gm(*inputs)) >= _SDPA_FP32_SQNR_PIN_DB, hkv


def test_eager_attention_raw_graph_declines_dtype_unknown() -> None:
    """Raw ingested graph (no propagated metadata): decline, diagnostic stays."""
    from markat.frontend.ingest import ingest_model
    from markat.structure.specializer import run_structural_specialization

    torch.manual_seed(1610)
    model = _EagerGQAAttention().eval()
    gm = ingest_model(model, example_inputs=_attn_inputs(), frontend="auto")
    events = run_structural_specialization(gm, StructuralConfig(enabled=True), {}, {})
    declines = [event for event in events if event.rule_name == EAGER_SDPA_DECLINE_RULE]
    assert len(declines) == 1
    assert "dtype unknown" in declines[0].description
    assert [event.rule_name for event in events if event.rule_name == EAGER_RULE] == [EAGER_RULE]
    assert _sdpa_nodes(gm) == []


def test_eager_sdpa_rewritten_graph_exports_and_ort_matches() -> None:
    """Export probe: rewritten graph exports (dynamo) and ORT tracks eager."""
    import tempfile

    import onnxruntime as ort

    torch.manual_seed(1611)
    model = _EagerGQAAttention().eval()
    inputs = _attn_inputs()
    gm, report = markat.simplify(model, example_inputs=inputs, config=_struct_only_config())
    _assert_eager_sdpa_rewritten(gm, report)
    with tempfile.TemporaryDirectory() as tmp:
        proto, export_report = markat.export_onnx(
            gm, inputs, output_path=f"{tmp}/sdpa.onnx", verify_ort=False
        )
        assert export_report.onnx_checker_passed
        assert [n.op_type for n in proto.graph.node]
        sess = ort.InferenceSession(f"{tmp}/sdpa.onnx", providers=["CPUExecutionProvider"])
        feed = {sess.get_inputs()[i].name: inputs[i].numpy() for i in range(len(inputs))}
        ort_out = torch.from_numpy(sess.run(None, feed)[0])
    with torch.no_grad():
        ref = model(*inputs)
    assert _sqnr_db(ref, ort_out) >= 100.0, _sqnr_db(ref, ort_out)


# ---------------------------------------------------------------------------
# MKT-1336 slice 2c: branch pins for the recognizer's decline gates and
# scale/mask spellings. Each integration case drives one evaluator branch;
# the manual-graph cases pin branches eager fixtures cannot execute (dtype
# or shape mismatches the eager chain itself would reject at runtime).
# ---------------------------------------------------------------------------


def _repeat_kv_factor(x: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    batch, heads, seq, dim = x.shape
    repeat = q.shape[1] // heads
    return x[:, :, None, :, :].expand(batch, heads, repeat, seq, dim).reshape(
        batch, heads * repeat, seq, dim
    )


class _EagerSoftmaxDtypeAttention(nn.Module):
    """Low-precision scores with a ``softmax(dtype=float32)`` override."""

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        scores = torch.matmul(q, _repeat_kv_factor(k, q).transpose(2, 3)) / math.sqrt(q.shape[-1])
        scores = torch.where(mask, scores, torch.full_like(scores, float("-inf")))
        attn = torch.softmax(scores, dim=-1, dtype=torch.float32)
        return torch.matmul(attn.to(v.dtype), _repeat_kv_factor(v, q))


class _EagerJunctionHalfCastAttention(nn.Module):
    """Lossy half junction cast between the scaled scores and the mask."""

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        scores = torch.matmul(q, _repeat_kv_factor(k, q).transpose(2, 3)) / math.sqrt(q.shape[-1])
        scores = scores.half().float()
        scores = torch.where(mask, scores, torch.full_like(scores, float("-inf")))
        attn = torch.softmax(scores, dim=-1)
        return torch.matmul(attn, _repeat_kv_factor(v, q))


class _EagerDoubleComputeAttention(nn.Module):
    """Explicit fp64 compute chain (outside the measured parity set)."""

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        scores = torch.matmul(q.double(), _repeat_kv_factor(k, q).double().transpose(2, 3)) / math.sqrt(q.shape[-1])
        scores = torch.where(mask, scores, torch.full_like(scores, float("-inf")))
        attn = torch.softmax(scores, dim=-1)
        return torch.matmul(attn.to(v.dtype), _repeat_kv_factor(v, q))


class _EagerHalfComputeAttention(nn.Module):
    """Explicit fp16 compute chain under fp32 inputs."""

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        scores = torch.matmul(q.half(), _repeat_kv_factor(k, q).half().transpose(2, 3)) / math.sqrt(q.shape[-1])
        scores = torch.where(mask, scores, torch.full_like(scores, float("-inf")))
        attn = torch.softmax(scores, dim=-1)
        return torch.matmul(attn.to(v.dtype), _repeat_kv_factor(v, q))


class _EagerTensorScaleAttention(nn.Module):
    """Scale arrives as a runtime tensor, not a scalar constant."""

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor, scale_t: torch.Tensor) -> torch.Tensor:
        scores = torch.matmul(q, _repeat_kv_factor(k, q).transpose(2, 3)) * scale_t
        scores = torch.where(mask, scores, torch.full_like(scores, float("-inf")))
        attn = torch.softmax(scores, dim=-1)
        return torch.matmul(attn, _repeat_kv_factor(v, q))


class _EagerNegativeScaleAttention(nn.Module):
    """Negative explicit scale: masked -inf entries would flip sign."""

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        scores = torch.matmul(q, _repeat_kv_factor(k, q).transpose(2, 3)) * (-0.25)
        scores = torch.where(mask, scores, torch.full_like(scores, float("-inf")))
        attn = torch.softmax(scores, dim=-1)
        return torch.matmul(attn, _repeat_kv_factor(v, q))


class _EagerZeroScaleAttention(nn.Module):
    """Division by a zero scalar scale."""

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        scores = torch.matmul(q, _repeat_kv_factor(k, q).transpose(2, 3)) / 0.0
        scores = torch.where(mask, scores, torch.full_like(scores, float("-inf")))
        attn = torch.softmax(scores, dim=-1)
        return torch.matmul(attn, _repeat_kv_factor(v, q))


class _EagerDenominatorScaleAttention(nn.Module):
    """Scores tensor in the denominator of the scale division."""

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        scores = 4.0 / torch.matmul(q, _repeat_kv_factor(k, q).transpose(2, 3))
        scores = torch.where(mask, scores, torch.full_like(scores, float("-inf")))
        attn = torch.softmax(scores, dim=-1)
        return torch.matmul(attn, _repeat_kv_factor(v, q))


class _EagerDoubleMaskAttention(nn.Module):
    """Additive mask followed by a where mask: two mask applications."""

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, add_mask: torch.Tensor, bool_mask: torch.Tensor) -> torch.Tensor:
        scores = torch.matmul(q, _repeat_kv_factor(k, q).transpose(2, 3)) + add_mask
        scores = torch.where(bool_mask, scores, torch.full_like(scores, float("-inf")))
        scores = scores / math.sqrt(q.shape[-1])
        attn = torch.softmax(scores, dim=-1)
        return torch.matmul(attn, _repeat_kv_factor(v, q))


class _EagerBoolAdditiveAttention(nn.Module):
    """Bool tensor added to the scores (promotes to 0/1 in eager)."""

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        scores = torch.matmul(q, _repeat_kv_factor(k, q).transpose(2, 3)) / math.sqrt(q.shape[-1])
        attn = torch.softmax(scores + mask, dim=-1)
        return torch.matmul(attn, _repeat_kv_factor(v, q))


class _EagerAttnLossyCastAttention(nn.Module):
    """``attn.half().float()`` between softmax and AV loses attn rounding."""

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        scores = torch.matmul(q.float(), _repeat_kv_factor(k, q).float().transpose(2, 3)) / math.sqrt(q.shape[-1])
        scores = torch.where(mask, scores, torch.full_like(scores, float("-inf")))
        attn = torch.softmax(scores, dim=-1).half().float()
        return torch.matmul(attn, _repeat_kv_factor(v, q))


class _EagerMixedQCastAttention(nn.Module):
    """Q operand cast ``double().float()``: mixed cast-chain targets."""

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        scores = torch.matmul(q.double().float(), _repeat_kv_factor(k, q).float().transpose(2, 3)) / math.sqrt(q.shape[-1])
        scores = torch.where(mask, scores, torch.full_like(scores, float("-inf")))
        attn = torch.softmax(scores, dim=-1)
        return torch.matmul(attn.to(v.dtype), _repeat_kv_factor(v, q))


class _EagerQScaledAttention(nn.Module):
    """Query pre-scaled by a scalar: peel factor folds into the SDPA scale."""

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        scores = torch.matmul(q.float() * 0.25, _repeat_kv_factor(k, q).float().transpose(2, 3)) / math.sqrt(q.shape[-1])
        scores = torch.where(mask, scores, torch.full_like(scores, float("-inf")))
        attn = torch.softmax(scores, dim=-1)
        return torch.matmul(attn.to(v.dtype), _repeat_kv_factor(v, q))


class _EagerExplicitInverseSqrtScaleAttention(nn.Module):
    """Scale spelled ``scores * (1.0 / sqrt(E))`` scalar mul."""

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        scores = torch.matmul(q.float(), _repeat_kv_factor(k, q).float().transpose(2, 3))
        scores = scores * (1.0 / math.sqrt(q.shape[-1]))
        scores = torch.where(mask, scores, torch.full_like(scores, float("-inf")))
        attn = torch.softmax(scores, dim=-1)
        return torch.matmul(attn.to(v.dtype), _repeat_kv_factor(v, q))


class _EagerScaleAfterWhereAttention(nn.Module):
    """Scale divides the where output: ``where(...) / sqrt(d)``."""

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        scores = torch.matmul(q, _repeat_kv_factor(k, q).transpose(2, 3))
        scores = torch.where(mask, scores, torch.full_like(scores, float("-inf"))) / math.sqrt(q.shape[-1])
        attn = torch.softmax(scores, dim=-1)
        return torch.matmul(attn, _repeat_kv_factor(v, q))


class _EagerWhereBothScoresAttention(nn.Module):
    """Both where branches derive from the scores matmul: ambiguous mask."""

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        scores = torch.matmul(q, _repeat_kv_factor(k, q).transpose(2, 3)) / math.sqrt(q.shape[-1])
        scores = torch.where(mask, scores, scores * 0.0)
        attn = torch.softmax(scores, dim=-1)
        return torch.matmul(attn, _repeat_kv_factor(v, q))


def _assert_eager_variant_declined(model: nn.Module, inputs: tuple, fragment: str) -> None:
    gm, report = markat.simplify(model, example_inputs=inputs, config=_struct_only_config())
    _assert_eager_sdpa_declined(gm, report, fragment)
    with torch.no_grad():
        assert torch.equal(model(*inputs), gm(*inputs)), fragment


def test_eager_softmax_dtype_override_and_junction_cast_decline() -> None:
    torch.manual_seed(1700)
    q, k, v, mask = _attn_inputs()
    low = (q.to(torch.bfloat16), k.to(torch.bfloat16), v.to(torch.bfloat16), mask)
    _assert_eager_variant_declined(_EagerSoftmaxDtypeAttention().eval(), low, "softmax dtype override")
    _assert_eager_variant_declined(_EagerJunctionHalfCastAttention().eval(), (q, k, v, mask), "junction cast")


def test_eager_non_fp32_compute_chains_decline() -> None:
    torch.manual_seed(1701)
    q, k, v, mask = _attn_inputs()
    doubled = (q.double(), k.double(), v.double(), mask)
    _assert_eager_variant_declined(_EagerDoubleComputeAttention().eval(), doubled, "torch.float64")
    _assert_eager_variant_declined(_EagerHalfComputeAttention().eval(), (q, k, v, mask), "explicitly computes in torch.float16")


def test_eager_tensor_negative_and_zero_scales_decline() -> None:
    torch.manual_seed(1702)
    q, k, v, mask = _attn_inputs()
    scale_t = torch.tensor(0.25)
    _assert_eager_variant_declined(
        _EagerTensorScaleAttention().eval(), (q, k, v, mask, scale_t), "computed tensor"
    )
    _assert_eager_variant_declined(_EagerNegativeScaleAttention().eval(), (q, k, v, mask), "not finite and positive")
    model = _EagerZeroScaleAttention().eval()
    gm, report = markat.simplify(model, example_inputs=(q, k, v, mask), config=_struct_only_config())
    declines = _by_rule(report, EAGER_SDPA_DECLINE_RULE)
    assert len(declines) == 1
    assert "scale division by zero" in declines[0].description
    assert _sdpa_nodes(gm) == []


def test_eager_denominator_double_mask_and_both_scores_where_decline() -> None:
    torch.manual_seed(1703)
    q, k, v, mask = _attn_inputs()
    _assert_eager_variant_declined(_EagerDenominatorScaleAttention().eval(), (q, k, v, mask), "denominator")
    add_mask = torch.where(mask, torch.zeros(2, 1, 8, 8), torch.full((2, 1, 8, 8), float("-inf")))
    _assert_eager_variant_declined(
        _EagerDoubleMaskAttention().eval(), (q, k, v, add_mask, mask), "multiple mask"
    )
    _assert_eager_variant_declined(_EagerWhereBothScoresAttention().eval(), (q, k, v, mask), "does not isolate")


def test_eager_bool_and_int_additive_masks_decline() -> None:
    torch.manual_seed(1704)
    q, k, v, mask = _attn_inputs()
    _assert_eager_variant_declined(_EagerBoolAdditiveAttention().eval(), (q, k, v, mask), "torch.bool")
    int_mask = torch.where(mask, torch.zeros(2, 1, 8, 8, dtype=torch.int64), torch.full((2, 1, 8, 8), -10**9, dtype=torch.int64))
    _assert_eager_variant_declined(
        _EagerGQAAdditivePermute().eval(), (q, k, v, int_mask), "does not match SDPA compute dtype"
    )


def test_eager_lossy_attn_cast_and_mixed_q_cast_decline() -> None:
    torch.manual_seed(1705)
    inputs = _attn_inputs()
    _assert_eager_variant_declined(_EagerAttnLossyCastAttention().eval(), inputs, "lossy cast chain")
    _assert_eager_variant_declined(_EagerMixedQCastAttention().eval(), inputs, "mixed dtypes")


def test_eager_q_scaled_and_explicit_inverse_sqrt_scales_rewrite() -> None:
    torch.manual_seed(1706)
    inputs = _attn_inputs()
    gm, report = markat.simplify(
        _EagerQScaledAttention().eval(), example_inputs=inputs, config=_struct_only_config()
    )
    _assert_eager_sdpa_rewritten(gm, report)
    assert _sdpa_nodes(gm)[0].kwargs.get("scale") == 0.0625
    with torch.no_grad():
        assert _sqnr_db(_EagerQScaledAttention()(*inputs), gm(*inputs)) >= _SDPA_FP32_SQNR_PIN_DB

    gm, report = markat.simplify(
        _EagerExplicitInverseSqrtScaleAttention().eval(), example_inputs=inputs, config=_struct_only_config()
    )
    _assert_eager_sdpa_rewritten(gm, report)
    # ``1.0 / sqrt(E)`` resolves to the SDPA default scale (omitted kwarg).
    assert _sdpa_nodes(gm)[0].kwargs.get("scale") is None


def test_eager_scale_after_where_rewrites() -> None:
    torch.manual_seed(1707)
    model = _EagerScaleAfterWhereAttention().eval()
    inputs = _attn_inputs()
    gm, report = markat.simplify(model, example_inputs=inputs, config=_struct_only_config())
    _assert_eager_sdpa_rewritten(gm, report)
    assert _sdpa_nodes(gm)[0].kwargs.get("scale") is None
    with torch.no_grad():
        assert _sqnr_db(model(*inputs), gm(*inputs)) >= _SDPA_FP32_SQNR_PIN_DB


def test_eager_fp16_additive_mask_widens_to_compute() -> None:
    torch.manual_seed(1708)
    model = _EagerGQAAdditivePermute().eval()
    q, k, v, _mask = _attn_inputs()
    additive = torch.where(
        torch.rand(2, 1, 8, 8) > 0.5,
        torch.zeros(2, 1, 8, 8),
        torch.full((2, 1, 8, 8), float("-inf")),
    ).half()
    additive[..., 0] = 0
    inputs = (q, k, v, additive)
    gm, report = markat.simplify(model, example_inputs=inputs, config=_struct_only_config())
    _assert_eager_sdpa_rewritten(gm, report)
    mask_arg = _sdpa_nodes(gm)[0].kwargs.get("attn_mask")
    assert mask_arg is not None and "_to_copy" in str(mask_arg.target)
    with torch.no_grad():
        assert _sqnr_db(model(*inputs), gm(*inputs)) >= _SDPA_FP32_SQNR_PIN_DB


def _propagated_eager_gm(model: nn.Module, inputs: tuple, frontend: str = "auto"):
    from markat.frontend.ingest import ingest_model
    from markat.frontend.metadata import propagate_metadata

    gm = ingest_model(model, example_inputs=inputs, frontend=frontend)
    propagate_metadata(gm, inputs)
    return gm


def _evaluate_first_chain(gm):
    from markat.structure.specializer import (
        _evaluate_eager_attention_chain,
        _find_eager_attention_chains,
    )

    chains = _find_eager_attention_chains(list(gm.graph.nodes))
    assert len(chains) == 1
    return _evaluate_eager_attention_chain(gm, chains[0])


def _placeholder_named(gm, name: str):
    return next(node for node in gm.graph.nodes if node.op == "placeholder" and node.name == name)


def test_eager_manual_graph_shape_and_dtype_gates_decline() -> None:
    """Tampered-metadata pins: head counts, mask broadcast, Q/K mixed dtype,
    unknown operand shape, and softmax metadata dtype each decline."""
    torch.manual_seed(1709)
    inputs = _attn_inputs()

    gm = _propagated_eager_gm(_EagerGQAAttention().eval(), inputs)
    _placeholder_named(gm, "q").meta["markat_shape"] = (2, 7, 8, 16)
    reason, plan = _evaluate_first_chain(gm)
    assert plan is None and reason is not None and "head counts differ" in reason

    gm = _propagated_eager_gm(_EagerGQAAttention().eval(), inputs)
    _placeholder_named(gm, "mask").meta["markat_shape"] = (2, 1, 8, 7)
    reason, plan = _evaluate_first_chain(gm)
    assert plan is None and reason is not None and "not broadcastable" in reason

    gm = _propagated_eager_gm(_EagerGQAAttention().eval(), inputs)
    reason, plan = _evaluate_first_chain(gm)
    assert reason is None and plan is not None  # control: untouched graph rewrites

    gm = _propagated_eager_gm(_EagerGQAAttention().eval(), inputs)
    q_node = _placeholder_named(gm, "q")
    q_node.meta.pop("markat_shape", None)
    q_node.meta["tensor_meta"] = SimpleNamespace(dtype=torch.float32, shape=None)
    reason, plan = _evaluate_first_chain(gm)
    assert plan is None and reason is not None and "operand shape unknown" in reason

    gm = _propagated_eager_gm(_EagerGQAAttention().eval(), inputs)
    softmax_node = next(
        n for n in gm.graph.nodes if str(getattr(n.target, "__name__", n.target)).split(".")[0] == "softmax"
    )
    shape = softmax_node.meta.get("markat_shape")
    softmax_node.meta["tensor_meta"] = SimpleNamespace(dtype=torch.float16, shape=shape)
    reason, plan = _evaluate_first_chain(gm)
    assert plan is None and reason is not None and "softmax dtype" in reason


def test_eager_manual_graph_operand_and_condition_gates_decline() -> None:
    """Tampered-operand pins: scalar Q operand and scalar/non-bool where
    conditions decline with their reasons recorded by the evaluator."""
    torch.manual_seed(1710)
    inputs = _attn_inputs()

    gm = _propagated_eager_gm(_EagerGQAAttention().eval(), inputs)
    qk = next(
        n
        for n in gm.graph.nodes
        if "matmul" in str(getattr(n.target, "__name__", n.target)) and n.name == "matmul"
    )
    qk.args = (2.0, qk.args[1])
    reason, plan = _evaluate_first_chain(gm)
    assert plan is None and reason is not None and "Q operand" in reason

    gm = _propagated_eager_gm(_EagerGQAAttention().eval(), inputs)
    where_node = next(n for n in gm.graph.nodes if "where" in str(getattr(n.target, "__name__", n.target)))
    where_node.args = (True, where_node.args[1], where_node.args[2])
    reason, plan = _evaluate_first_chain(gm)
    assert plan is None and reason is not None and "where condition is not a tensor node" in reason

    gm = _propagated_eager_gm(_EagerGQAAttention().eval(), inputs)
    mask_node = _placeholder_named(gm, "mask")
    mask_node.meta["tensor_meta"] = SimpleNamespace(dtype=torch.float32, shape=(2, 1, 8, 8))
    reason, plan = _evaluate_first_chain(gm)
    assert plan is None and reason is not None and "is not bool" in reason

    q2, k2, v2, _m = _attn_inputs()
    additive = torch.where(
        torch.rand(2, 1, 8, 8) > 0.5,
        torch.zeros(2, 1, 8, 8),
        torch.full((2, 1, 8, 8), float("-inf")),
    )
    gm = _propagated_eager_gm(_EagerGQAAdditivePermute().eval(), (q2, k2, v2, additive))
    mask_node = _placeholder_named(gm, "mask")
    mask_node.meta["tensor_meta"] = SimpleNamespace(dtype=None, shape=(2, 1, 8, 8))
    reason, plan = _evaluate_first_chain(gm)
    assert plan is None and reason is not None and "additive mask dtype unknown" in reason


def test_eager_peel_and_shape_helpers_return_exact_values() -> None:
    """Direct pins for operand peeling and shape[-1] pattern helpers."""
    from markat.structure.specializer import (
        _is_inverse_sqrt_last_dim,
        _is_sqrt_of_last_dim,
        _peel_attention_operand,
        _shape_last_index_node,
    )

    graph = fx.Graph()
    x = _fx_placeholder(graph, "x", {"markat_shape": (2, 4, 8, 16)})
    assert _peel_attention_operand(42, allow_scale=True)[3] == "operand is not a tensor node"
    empty_cast = _fx_method(graph, "float", ())
    assert "has no tensor operand" in (_peel_attention_operand(empty_cast, allow_scale=True)[3] or "")
    floated = _fx_method(graph, "float", (x,))
    core, targets, scale, reason = _peel_attention_operand(floated, allow_scale=True)
    assert core is x and targets == [torch.float32] and scale is None and reason is None
    scaled_right = _fx_function(graph, torch.mul, (floated, 0.5))
    core, _t, scale, _r = _peel_attention_operand(scaled_right, allow_scale=True)
    assert core is x and scale == 0.5
    scaled_left = _fx_function(graph, torch.mul, (2.0, floated))
    core, _t, scale, _r = _peel_attention_operand(scaled_left, allow_scale=True)
    assert core is x and scale == 2.0
    div_zero = _fx_function(graph, torch.div, (floated, 0.0))
    assert "division by zero" in (_peel_attention_operand(div_zero, allow_scale=True)[3] or "")
    tensor_mul = _fx_function(graph, torch.mul, (floated, floated))
    core, _t, scale, _r = _peel_attention_operand(tensor_mul, allow_scale=True)
    assert core is tensor_mul and scale is None

    shape_node = _fx_function(graph, getattr, (x, "shape"))
    get_last = _fx_function(graph, operator.getitem, (shape_node, -1))
    get_rank_last = _fx_function(graph, operator.getitem, (shape_node, 3))
    get_bad = _fx_function(graph, operator.getitem, (shape_node, True))
    get_str = _fx_function(graph, operator.getitem, (shape_node, "bad"))
    assert _shape_last_index_node(get_last, (x,)) is True
    assert _shape_last_index_node(get_rank_last, (x,)) is True
    assert _shape_last_index_node(get_bad, (x,)) is False
    assert _shape_last_index_node(get_str, (x,)) is False
    assert _shape_last_index_node(42, (x,)) is False
    assert _shape_last_index_node(get_last, ()) is False
    assert _is_sqrt_of_last_dim(_fx_function(graph, torch.sqrt, (get_last,)), (x,)) is True
    assert _is_sqrt_of_last_dim("nope", (x,)) is False
    rsqrt_node = _fx_function(graph, torch.rsqrt, (get_last,))
    assert _is_sqrt_of_last_dim(rsqrt_node, (x,)) is False
    assert _is_inverse_sqrt_last_dim(rsqrt_node, (x,)) is True
    recip = _fx_function(graph, torch.reciprocal, (_fx_function(graph, torch.sqrt, (get_last,)),))
    assert _is_inverse_sqrt_last_dim(recip, (x,)) is True
    one_over = _fx_function(graph, torch.div, (1.0, _fx_function(graph, torch.sqrt, (get_last,))))
    assert _is_inverse_sqrt_last_dim(one_over, (x,)) is True
    plain = _fx_function(graph, torch.reciprocal, (x,))
    assert _is_inverse_sqrt_last_dim(plain, (x,)) is False
    assert _is_inverse_sqrt_last_dim("nope", (x,)) is False


def test_eager_filler_and_scale_combo_helpers_return_exact_values() -> None:
    """Direct pins for where-filler proof and scale-factor combination."""
    from markat.structure.specializer import _combine_scale_factors, _where_filler_is_neg_inf

    graph = fx.Graph()
    x = _fx_placeholder(graph, "x")
    graph.output(x)
    gm = fx.GraphModule(nn.Module(), graph)
    gm.register_buffer("neginf_buf", torch.full((2, 2), float("-inf")))
    gm.register_buffer("mixed_buf", torch.tensor([[float("-inf"), 0.0], [0.0, float("-inf")]]))
    gm.register_buffer("int_buf", torch.tensor([1, 2]))
    assert _where_filler_is_neg_inf(gm, float("-inf")) is True
    assert _where_filler_is_neg_inf(gm, -1e30) is False
    assert _where_filler_is_neg_inf(gm, 42) is False
    assert _where_filler_is_neg_inf(gm, "nope") is False
    full_like = _fx_function(graph, torch.full_like, (x, float("-inf")))
    assert _where_filler_is_neg_inf(gm, full_like) is True
    full = _fx_function(graph, torch.full, ((2, 2), float("-inf")))
    assert _where_filler_is_neg_inf(gm, full) is True
    for target, expected in (
        ("neginf_buf", True),
        ("mixed_buf", False),
        ("int_buf", False),
        ("missing_buf", False),
    ):
        node = graph.create_node("get_attr", target, args=())
        assert _where_filler_is_neg_inf(gm, node) is expected, target

    assert _combine_scale_factors([], None) == (1.0, None)
    assert _combine_scale_factors([("explicit", 0.5)], None) == (0.5, None)
    assert _combine_scale_factors([("default", 1.0)], None) == (None, None)
    value, reason = _combine_scale_factors([("default", 1.0), ("explicit", 2.0)], 16)
    assert reason is None and value == 0.5
    value, reason = _combine_scale_factors([("default", 1.0), ("explicit", 2.0)], None)
    assert value is None and reason is not None and "not concrete" in reason
    value, reason = _combine_scale_factors([("default", 1.0), ("default", 1.0)], 16)
    assert reason is None and value == 0.0625


# ---------------------------------------------------------------------------
# MKT-1336 fix round 1: operand cast chains must be preserved exactly.
#
# Regression for the reviewer probe: feeding SDPA from peeled cores dropped
# a lossy AV V-cast (fp32 V core downcast to fp16/bf16 at the AV matmul).
# The fix feeds cast(as-written operand, compute_dtype) for Q/K/V, so the
# widening to fp32 is exact and the cast rounding survives bit-for-bit.
# ---------------------------------------------------------------------------


class _EagerVDowncastAttention(nn.Module):
    """fp32 chain whose AV operands downcast: ``attn.to(dt) @ v_rep.to(dt)``."""

    def __init__(self, dtype: torch.dtype = torch.float16) -> None:
        super().__init__()
        self.dtype = dtype

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        scores = torch.matmul(q.float(), _repeat_kv_factor(k, q).float().transpose(2, 3)) / math.sqrt(q.shape[-1])
        scores = torch.where(mask, scores, torch.full_like(scores, float("-inf")))
        attn = torch.softmax(scores, dim=-1)
        return torch.matmul(attn.to(self.dtype), _repeat_kv_factor(v, q).to(self.dtype))


class _EagerLossyQCastAttention(nn.Module):
    """Q operand cast ``float().half().float()`` at the scores matmul."""

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        scores = torch.matmul(
            q.float().half().float(), _repeat_kv_factor(k, q).float().transpose(2, 3)
        ) / math.sqrt(q.shape[-1])
        scores = torch.where(mask, scores, torch.full_like(scores, float("-inf")))
        attn = torch.softmax(scores, dim=-1)
        return torch.matmul(attn.to(v.dtype), _repeat_kv_factor(v, q))


class _EagerScaleInsideCastAttention(nn.Module):
    """Q operand ``(q * 0.5).float()``: scalar scale inside the cast layer."""

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        scores = torch.matmul(
            (q * 0.5).float(), _repeat_kv_factor(k, q).float().transpose(2, 3)
        ) / math.sqrt(q.shape[-1])
        scores = torch.where(mask, scores, torch.full_like(scores, float("-inf")))
        attn = torch.softmax(scores, dim=-1)
        return torch.matmul(attn.to(v.dtype), _repeat_kv_factor(v, q))


def test_eager_v_downcast_at_av_rewrites_preserving_cast() -> None:
    """fp32 inputs with a lossy V downcast at AV: SDPA must be fed the
    as-written (already-rounded) V operand widened to fp32, not the fp32
    core. Asserts the feed wiring plus the measured parity pins."""
    torch.manual_seed(1800)
    q, k, v, mask = _attn_inputs()
    mask = mask.clone()
    mask[..., 0] = True
    inputs = (q, k, v, mask)
    for dtype, pin in ((torch.float16, _SDPA_FP16_SQNR_PIN_DB), (torch.bfloat16, _SDPA_BF16_SQNR_PIN_DB)):
        model = _EagerVDowncastAttention(dtype).eval()
        gm, report = markat.simplify(model, example_inputs=inputs, config=_struct_only_config())
        _assert_eager_sdpa_rewritten(gm, report)
        node = _sdpa_nodes(gm)[0]
        # Q feed is the as-written .float() cast node, not the placeholder core.
        assert "float" in str(node.args[0].target), node.args[0].target
        # V feed is cast(as-written V operand): a _to_copy widening whose
        # input is the original .to(dtype) AV cast node.
        v_feed = node.args[2]
        assert "_to_copy" in str(v_feed.target), v_feed.target
        assert "to" in str(v_feed.args[0].target), v_feed.args[0].target
        with torch.no_grad():
            out = gm(*inputs)
            ref = model(*inputs)
        assert out.dtype == dtype
        assert _sqnr_db(ref, out) >= pin, (dtype, _sqnr_db(ref, out))


def test_eager_lossy_q_cast_and_scale_inside_cast_decline() -> None:
    """Symmetric Q/K audit: a lossy Q cast chain declines as mixed targets,
    and a scalar scale inside a cast layer declines instead of peeling the
    scale through the cast's rounding."""
    torch.manual_seed(1801)
    inputs = _attn_inputs()
    _assert_eager_variant_declined(_EagerLossyQCastAttention().eval(), inputs, "mixed dtypes")
    _assert_eager_variant_declined(_EagerScaleInsideCastAttention().eval(), inputs, "inside a cast")


def test_eager_peel_scalar_inside_cast_returns_reason() -> None:
    """Direct pin: peeling ``(x * 0.5).float()`` declines; ``x.float() * 0.5``
    peels the scalar and keeps the cast for the SDPA feed."""
    from markat.structure.specializer import _leading_scalar_stripped_operand, _peel_attention_operand

    graph = fx.Graph()
    x = _fx_placeholder(graph, "x")
    scaled = _fx_function(graph, torch.mul, (x, 0.5))
    cast_outside = _fx_method(graph, "float", (scaled,))
    core, _targets, _scale, reason = _peel_attention_operand(cast_outside, allow_scale=True)
    assert core is None and reason is not None and "inside a cast" in reason
    floated = _fx_method(graph, "float", (x,))
    scaled_outside = _fx_function(graph, torch.mul, (floated, 0.5))
    core, _targets, scale, reason = _peel_attention_operand(scaled_outside, allow_scale=True)
    assert core is x and scale == 0.5 and reason is None
    assert _leading_scalar_stripped_operand(scaled_outside) is floated
    assert _leading_scalar_stripped_operand(floated) is floated


# ---------------------------------------------------------------------------
# MKT-1340 (#255 extensions): repeat_interleave KV replication + chunk-spelling
# RoPE. Census on torch 2.13 (auto + export ingests): pure
# ``k.repeat_interleave(n_rep, dim=1)`` eager GQA chains counted 0 (the
# expand-only evidence helper missed them), and chunk rotate-half RoPE
# counted 0 (only slice operands completed the cat form). Parity measured
# before rewriting (eager repeat_interleave reference vs fp32-preserved
# SDPA): as-written repeat_interleave K/V and ``enable_gqa=True`` with
# unexpanded K/V measure identically (fp32 142.6/130.1 dB small/chunked,
# fp16 70.4/69.6 dB, bf16 52.8/51.8 dB) -- both clear the MKT-1336 pins
# (115/62/46 dB), so the rewrite feeds the as-written tensors exactly like
# the expand form and ``enable_gqa`` stays off. Chunk-cat RoPE rewritten to
# computed-halves cat is bitwise equal (torch.equal) across dtypes.
# ---------------------------------------------------------------------------

ROPE_CHUNK_REWRITE_RULE = "rope_chunk_cat_to_computed_cat"
ROPE_CHUNK_DECLINE_RULE = "rope_chunk_recognizer_declined"


class _EagerGQARITAttention(nn.Module):
    """HF eager GQA with repeat_interleave kv replication instead of expand."""

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        k_rep = k.repeat_interleave(2, dim=1)
        v_rep = v.repeat_interleave(2, dim=1)
        scores = torch.matmul(q.float(), k_rep.float().transpose(2, 3)) / math.sqrt(q.shape[-1])
        scores = torch.where(mask, scores, torch.full_like(scores, float("-inf")))
        attn = torch.softmax(scores, dim=-1)
        return torch.matmul(attn.to(v.dtype), v_rep)


class _NoCastEagerRITAttention(nn.Module):
    """repeat_interleave chain computing in the input dtype (no fp32 upcast)."""

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        k_rep = k.repeat_interleave(2, dim=1)
        v_rep = v.repeat_interleave(2, dim=1)
        scores = torch.matmul(q, k_rep.transpose(2, 3)) / math.sqrt(q.shape[-1])
        scores = torch.where(mask, scores, torch.full_like(scores, float("-inf")))
        attn = torch.softmax(scores, dim=-1)
        return torch.matmul(attn, v_rep)


class _EagerRIMismatchHeadsAttention(nn.Module):
    """repeat_interleave K/V heads (4) do not match Q heads (1, broadcast): decline."""

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        k_rep = k.repeat_interleave(2, dim=1)
        v_rep = v.repeat_interleave(2, dim=1)
        scores = torch.matmul(q.float(), k_rep.float().transpose(2, 3)) / math.sqrt(q.shape[-1])
        scores = torch.where(mask, scores, torch.full_like(scores, float("-inf")))
        attn = torch.softmax(scores, dim=-1)
        return torch.matmul(attn.to(v.dtype), v_rep)


class _EagerRINoAVAttention(nn.Module):
    """repeat_interleave + QK^T + where + softmax, but no AV matmul: partial."""

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        k_rep = k.repeat_interleave(2, dim=1)
        scores = torch.matmul(q.float(), k_rep.float().transpose(2, 3))
        scores = torch.where(mask, scores, torch.full_like(scores, float("-inf")))
        return torch.softmax(scores, dim=-1)


class _RoPEChunkReversedCat(nn.Module):
    """chunk rotate-half with reversed cat order cat((x1, -x2)): counted, declined."""

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=-1)
        rotated = torch.cat((x1, -x2), dim=-1)
        return (x * cos) + (rotated * sin)


class _RoPEChunkMultiConsumer(nn.Module):
    """The chunk cat feeds the RoPE completion and a second mul: decline."""

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=-1)
        rotated = torch.cat((-x2, x1), dim=-1)
        return (x * cos) + (rotated * sin) + rotated * 0


class _RoPEChunkIncomplete(nn.Module):
    """chunk cat multiplied by sin but never added to x*cos: partial, silent."""

    def forward(self, x: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=-1)
        rotated = torch.cat((-x2, x1), dim=-1)
        return rotated * sin


def test_repeat_interleave_eager_detector_counts_auto_and_export() -> None:
    """Failing-first pin: raw repeat_interleave chains count once per frontend."""
    from markat.frontend.ingest import ingest_model

    torch.manual_seed(1700)
    model = _EagerGQARITAttention().eval()
    inputs = _attn_inputs()
    for frontend in ("auto", "export"):
        raw = ingest_model(model, example_inputs=inputs, frontend=frontend)
        assert _count_eager_attention_idioms(list(raw.graph.nodes)) == 1, frontend
        events = _diagnose_unlowered_idioms(raw)
        assert [event.rule_name for event in events] == [EAGER_RULE], frontend


def test_repeat_interleave_eager_rewrites_to_sdpa_auto_and_export() -> None:
    """Pure repeat_interleave chains rewrite to SDPA fed as-written K/V."""
    from markat.structure.specializer import _idiom_op_name, _strip_idiom_cast

    torch.manual_seed(1701)
    model = _EagerGQARITAttention().eval()
    inputs = _attn_inputs()
    for frontend in ("auto", "export"):
        gm, report = markat.simplify(model, example_inputs=inputs, config=_struct_only_config(frontend))
        _assert_eager_sdpa_rewritten(gm, report)
        node = _sdpa_nodes(gm)[0]
        assert node.kwargs.get("enable_gqa", False) is False
        assert _idiom_op_name(_strip_idiom_cast(node.args[1])) == "repeat_interleave", frontend
        assert _idiom_op_name(_strip_idiom_cast(node.args[2])) == "repeat_interleave", frontend
        with torch.no_grad():
            assert _sqnr_db(model(*inputs), gm(*inputs)) >= _SDPA_FP32_SQNR_PIN_DB, frontend


def test_repeat_interleave_fp16_bf16_upcast_within_1336_pins() -> None:
    """fp16/bf16 repeat_interleave upcast chains keep fp32 SDPA compute (1336 pins)."""
    torch.manual_seed(1702)
    model = _EagerGQARITAttention().eval()
    q, k, v, mask = _attn_inputs()
    for dtype, pin in ((torch.float16, _SDPA_FP16_SQNR_PIN_DB), (torch.bfloat16, _SDPA_BF16_SQNR_PIN_DB)):
        inputs = (q.to(dtype), k.to(dtype), v.to(dtype), mask)
        gm, report = markat.simplify(model, example_inputs=inputs, config=_struct_only_config())
        _assert_eager_sdpa_rewritten(gm, report)
        with torch.no_grad():
            out = gm(*inputs)
            ref = model(*inputs)
        assert out.dtype == dtype
        assert _sqnr_db(ref, out) >= pin, (dtype, _sqnr_db(ref, out))


def test_repeat_interleave_nocast_fp16_declines_and_diagnoses() -> None:
    """No-cast fp16 repeat_interleave chain: counted, declined, diagnosed, exact."""
    torch.manual_seed(1703)
    model = _NoCastEagerRITAttention().eval()
    q, k, v, mask = _attn_inputs()
    inputs = (q.half(), k.half(), v.half(), mask)
    gm, report = markat.simplify(model, example_inputs=inputs, config=_struct_only_config())
    _assert_eager_sdpa_declined(gm, report, "no-cast")
    with torch.no_grad():
        assert torch.equal(model(*inputs), gm(*inputs))


def test_repeat_interleave_head_mismatch_declines_and_diagnoses() -> None:
    """repeat_interleave evidence counts the chain; head mismatch declines it."""
    torch.manual_seed(1704)
    model = _EagerRIMismatchHeadsAttention().eval()
    q, k, v, mask = _attn_inputs()
    inputs = (q[:, :1], k, v, mask)
    gm, report = markat.simplify(model, example_inputs=inputs, config=_struct_only_config())
    _assert_eager_sdpa_declined(gm, report, "head counts differ")
    with torch.no_grad():
        assert torch.allclose(model(*inputs), gm(*inputs), atol=1e-6)


def test_repeat_interleave_partial_chain_is_silent() -> None:
    """repeat_interleave + softmax without the AV matmul is not a complete chain."""
    from markat.frontend.ingest import ingest_model

    torch.manual_seed(1705)
    model = _EagerRINoAVAttention().eval()
    inputs = _attn_inputs()
    raw = ingest_model(model, example_inputs=inputs, frontend="auto")
    assert _count_eager_attention_idioms(list(raw.graph.nodes)) == 0
    _gm, report = markat.simplify(model, example_inputs=inputs, config=_struct_only_config())
    assert _by_rule(report, EAGER_RULE) == []
    assert _by_rule(report, EAGER_SDPA_RULE) == []
    assert _by_rule(report, EAGER_SDPA_DECLINE_RULE) == []


def test_expand_chain_helper_treats_repeat_interleave_as_kv_materialization() -> None:
    """Shared evidence helper: repeat_interleave (method and function) counts."""
    graph = fx.Graph()
    x = _fx_placeholder(graph, "x")
    repeated = _fx_method(graph, "repeat_interleave", (x, 2), {"dim": 1})
    reshaped = _fx_method(graph, "reshape", (repeated, (2, 4, 8, 16)))
    assert _expand_in_tensor_chain(reshaped) is True
    fn_repeated = _fx_function(graph, torch.repeat_interleave, (x, 2, 1))
    assert _expand_in_tensor_chain(fn_repeated) is True


def test_rope_chunk_detector_counts_auto_and_export() -> None:
    """Failing-first pin: raw chunk rotate-half completions count (1, 0)."""
    from markat.frontend.ingest import ingest_model

    torch.manual_seed(1706)
    model = _RoPEChunkCat().eval()
    x = torch.randn(2, 4, 8, 16)
    inputs = (x, torch.randn_like(x), torch.randn_like(x))
    for frontend in ("auto", "export"):
        raw = ingest_model(model, example_inputs=inputs, frontend=frontend)
        assert _count_rope_idioms(list(raw.graph.nodes)) == (1, 0), frontend
        events = _diagnose_unlowered_idioms(raw)
        assert [event.rule_name for event in events] == [ROPE_RULE], frontend
        assert "1 rotate-half cat" in events[0].description, frontend


def test_rope_chunk_cat_rewrites_to_computed_cat_auto_and_export() -> None:
    """Chunk-cat completion -> cat of computed halves: silent, bitwise equal."""
    torch.manual_seed(1707)
    model = _RoPEChunkCat().eval()
    x = torch.randn(2, 4, 8, 16)
    cos = torch.randn_like(x)
    sin = torch.randn_like(x)
    inputs = (x, cos, sin)
    for frontend in ("auto", "export"):
        gm, report = markat.simplify(model, example_inputs=inputs, config=_struct_only_config(frontend))
        assert len(_by_rule(report, ROPE_CHUNK_REWRITE_RULE)) == 1, frontend
        assert _by_rule(report, ROPE_CHUNK_DECLINE_RULE) == [], frontend
        assert _by_rule(report, ROPE_RULE) == [], frontend
        assert _count_rope_idioms(list(gm.graph.nodes)) == (0, 0), frontend
        assert any("aten.cat" in str(node.target) for node in gm.graph.nodes), frontend
        assert any("aten.sub" in str(node.target) for node in gm.graph.nodes), frontend
        with torch.no_grad():
            assert torch.equal(model(*inputs), gm(*inputs)), frontend


def test_rope_chunk_broadcast_cos_sin_rewrites() -> None:
    """cos/sin broadcast over leading dims (trailing-only shapes) still rewrite."""
    torch.manual_seed(1708)
    model = _RoPEChunkCat().eval()
    x = torch.randn(2, 4, 8, 16)
    inputs = (x, torch.randn(8, 16), torch.randn(8, 16))
    gm, report = markat.simplify(model, example_inputs=inputs, config=_struct_only_config())
    assert len(_by_rule(report, ROPE_CHUNK_REWRITE_RULE)) == 1
    assert _by_rule(report, ROPE_RULE) == []
    with torch.no_grad():
        assert torch.equal(model(*inputs), gm(*inputs))


def test_rope_chunk_odd_last_dim_declines_and_diagnoses() -> None:
    """Odd last dim: chunk parts are unequal, computed halves cannot tile."""
    torch.manual_seed(1709)
    model = _RoPEChunkCat().eval()
    x = torch.randn(2, 4, 8, 15)
    inputs = (x, torch.randn_like(x), torch.randn_like(x))
    gm, report = markat.simplify(model, example_inputs=inputs, config=_struct_only_config())
    declines = _by_rule(report, ROPE_CHUNK_DECLINE_RULE)
    assert len(declines) == 1
    assert "shape mismatch" in declines[0].description
    assert _by_rule(report, ROPE_CHUNK_REWRITE_RULE) == []
    assert len(_by_rule(report, ROPE_RULE)) == 1
    with torch.no_grad():
        assert torch.equal(model(*inputs), gm(*inputs))


def test_rope_chunk_reversed_cat_declines_and_diagnoses() -> None:
    """cat((x1, -x2)) counts as a cat idiom but is not rotate-half order."""
    torch.manual_seed(1710)
    model = _RoPEChunkReversedCat().eval()
    x = torch.randn(2, 4, 8, 16)
    inputs = (x, torch.randn_like(x), torch.randn_like(x))
    gm, report = markat.simplify(model, example_inputs=inputs, config=_struct_only_config())
    declines = _by_rule(report, ROPE_CHUNK_DECLINE_RULE)
    assert len(declines) == 1
    assert "operand order" in declines[0].description
    assert _by_rule(report, ROPE_CHUNK_REWRITE_RULE) == []
    assert len(_by_rule(report, ROPE_RULE)) == 1
    with torch.no_grad():
        assert torch.equal(model(*inputs), gm(*inputs))


def test_rope_chunk_multi_consumer_declines_and_diagnoses() -> None:
    """A second consumer of the chunk cat declines the rewrite (single-use gate)."""
    torch.manual_seed(1711)
    model = _RoPEChunkMultiConsumer().eval()
    x = torch.randn(2, 4, 8, 16)
    inputs = (x, torch.randn_like(x), torch.randn_like(x))
    gm, report = markat.simplify(model, example_inputs=inputs, config=_struct_only_config())
    declines = _by_rule(report, ROPE_CHUNK_DECLINE_RULE)
    assert len(declines) == 1
    assert "consumed by" in declines[0].description
    assert _by_rule(report, ROPE_CHUNK_REWRITE_RULE) == []
    assert len(_by_rule(report, ROPE_RULE)) == 1
    with torch.no_grad():
        assert torch.equal(model(*inputs), gm(*inputs))


def test_rope_chunk_dtype_mismatch_declines_and_diagnoses() -> None:
    """Mixed dtypes in the chunk completion decline (copy_/cat exactness gate)."""
    torch.manual_seed(1712)
    model = _RoPEChunkCat().eval()
    x = torch.randn(2, 4, 8, 16)
    inputs = (x, torch.randn_like(x).half(), torch.randn_like(x).half())
    gm, report = markat.simplify(model, example_inputs=inputs, config=_struct_only_config())
    declines = _by_rule(report, ROPE_CHUNK_DECLINE_RULE)
    assert len(declines) == 1
    assert "dtype" in declines[0].description
    assert len(_by_rule(report, ROPE_RULE)) == 1
    with torch.no_grad():
        assert torch.equal(model(*inputs), gm(*inputs))


def test_rope_chunk_incomplete_completion_is_silent() -> None:
    """chunk cat * sin without the x*cos add never completes: no count, no event."""
    torch.manual_seed(1713)
    model = _RoPEChunkIncomplete().eval()
    x = torch.randn(2, 4, 8, 16)
    inputs = (x, torch.randn_like(x))
    gm, report = markat.simplify(model, example_inputs=inputs, config=_struct_only_config())
    assert _by_rule(report, ROPE_RULE) == []
    assert _by_rule(report, ROPE_CHUNK_REWRITE_RULE) == []
    assert _by_rule(report, ROPE_CHUNK_DECLINE_RULE) == []
    with torch.no_grad():
        assert torch.equal(model(*inputs), gm(*inputs))


def _manual_rope_chunk_meta(shape: tuple[int, ...] | None) -> dict:
    return {"tensor_meta": SimpleNamespace(shape=shape, dtype=torch.float32)}


def _manual_rope_chunk_graph(
    with_shape_meta: bool = True,
    assert_users: bool = False,
    cos_shape: tuple[int, ...] = (2, 16),
    producer_sections: tuple[int, ...] | int | None = None,
    swap_part_indexes: bool = False,
    sin_is_cat: bool = False,
    mul_sin_extra_arg: bool = False,
    mul_cos_extra_arg: bool = False,
    add_extra_scalar: bool = False,
    shape_override: tuple[int, ...] | None = None,
) -> fx.GraphModule:
    """Hand-built traced chunk-cat completion for recognizer branch pins."""
    graph = fx.Graph()
    full = (2, 16)
    half_shape = (2, 8)

    def _meta(default: tuple[int, ...]) -> dict:
        shape = shape_override if shape_override is not None else (default if with_shape_meta else None)
        return _manual_rope_chunk_meta(shape)

    x = _fx_placeholder(graph, "x", _meta(full))
    cos = _fx_placeholder(graph, "cos", _meta(cos_shape))
    sin = _fx_placeholder(graph, "sin", _meta(full))
    if producer_sections is None:
        chunk_node = _fx_method(graph, "chunk", (x, 2), {"dim": -1})
    else:
        chunk_node = _fx_function(graph, torch.split, (x, producer_sections, -1))
    part_meta = _meta(half_shape)
    lo_index, hi_index = (1, 0) if swap_part_indexes else (0, 1)
    lo_part = _fx_function(graph, operator.getitem, (chunk_node, lo_index))
    lo_part.meta.update(part_meta)
    hi_part = _fx_function(graph, operator.getitem, (chunk_node, hi_index))
    hi_part.meta.update(part_meta)
    neg_node = _fx_function(graph, torch.neg, (hi_part,))
    neg_node.meta.update(part_meta)
    cat_node = _fx_function(graph, torch.cat, ([neg_node, lo_part],), {"dim": -1})
    cat_node.meta.update(_meta(full))
    if sin_is_cat:
        mul_sin_args = (cat_node, cat_node)
    elif mul_sin_extra_arg:
        mul_sin_args = (cat_node, sin, sin)
    else:
        mul_sin_args = (cat_node, sin)
    mul_sin = _fx_function(graph, operator.mul, mul_sin_args)
    mul_sin.meta.update(_meta(full))
    mul_cos_args = (x, cos, cos) if mul_cos_extra_arg else (x, cos)
    mul_cos = _fx_function(graph, operator.mul, mul_cos_args)
    mul_cos.meta.update(_meta(full))
    add_args = (mul_cos, mul_sin, 1.0) if add_extra_scalar else (mul_cos, mul_sin)
    add_node = _fx_function(graph, operator.add, add_args)
    add_node.meta.update(_meta(full))
    if assert_users:
        _fx_function(graph, _assert_rope_leaf, (cat_node,))
        _fx_function(graph, _assert_rope_leaf, (add_node,))
    graph.output(add_node)
    gm = fx.GraphModule(nn.Module(), graph)
    gm.recompile()
    return gm


def test_rope_chunk_manual_unknown_shapes_decline() -> None:
    """Manual pin: dtype-known but shape-unknown chunk completions decline."""
    from markat.structure.specializer import _try_rewrite_rope_chunk_cat

    gm = _manual_rope_chunk_graph(with_shape_meta=False)
    assert _count_rope_idioms(list(gm.graph.nodes)) == (1, 0)
    events, declines = _try_rewrite_rope_chunk_cat(gm, {})
    assert events == []
    assert len(declines) == 1
    assert declines[0].rule_name == ROPE_CHUNK_DECLINE_RULE
    assert "concrete" in declines[0].description


def test_rope_chunk_manual_cos_shape_mismatch_declines() -> None:
    """Manual pin: a cos shape that cannot tile the halves declines."""
    from markat.structure.specializer import _try_rewrite_rope_chunk_cat

    gm = _manual_rope_chunk_graph(cos_shape=(2, 15))
    events, declines = _try_rewrite_rope_chunk_cat(gm, {})
    assert events == []
    assert len(declines) == 1
    assert "shape mismatch" in declines[0].description


def test_rope_chunk_manual_assert_users_erased_on_rewrite() -> None:
    """Leaf assert consumers of the dead chunk chain are erased on rewrite."""
    from markat.structure.specializer import _try_rewrite_rope_chunk_cat

    gm = _manual_rope_chunk_graph(assert_users=True)
    events, declines = _try_rewrite_rope_chunk_cat(gm, {})
    assert declines == []
    assert [event.rule_name for event in events] == [ROPE_CHUNK_REWRITE_RULE]
    assert not any("_assert_rope_leaf" in str(node.target) for node in gm.graph.nodes)
    assert any("aten.cat" in str(node.target) for node in gm.graph.nodes)


def test_rope_chunk_part_info_rejects_malformed_parts() -> None:
    """Direct pin: only getitem(chunk) parts with literal index 0/1 have info."""
    from markat.structure.specializer import _rope_chunk_part_info

    graph = fx.Graph()
    x = _fx_placeholder(graph, "x")
    assert _rope_chunk_part_info(x) is None
    assert _rope_chunk_part_info(42) is None
    chunk_node = _fx_method(graph, "chunk", (x, 2), {"dim": -1})
    first = _fx_function(graph, operator.getitem, (chunk_node, 0))
    info = _rope_chunk_part_info(first)
    assert info is not None and info.base is x and info.index == 0 and info.chunk_node is chunk_node
    second = _fx_function(graph, operator.getitem, (chunk_node, 1))
    info = _rope_chunk_part_info(second)
    assert info is not None and info.index == 1
    third = _fx_function(graph, operator.getitem, (chunk_node, 2))
    assert _rope_chunk_part_info(third) is None
    plain = _fx_function(graph, operator.getitem, (x, 0))
    assert _rope_chunk_part_info(plain) is None
    argless = _fx_method(graph, "chunk", (x,))
    argless_part = _fx_function(graph, operator.getitem, (argless, 0))
    assert _rope_chunk_part_info(argless_part) is None
    # Canonicalized twin: simplify rewrites chunk(2) to split(x, (8, 8), dim)
    # before the structural phase, so split parts carry the same geometry.
    split_node = _fx_function(graph, torch.split, (x, (8, 8), -1))
    split_part = _fx_function(graph, operator.getitem, (split_node, 1))
    split_info = _rope_chunk_part_info(split_part)
    assert split_info is not None and split_info.index == 1 and split_info.chunks == (8, 8)


def test_rope_chunk_near_miss_counts_are_silent() -> None:
    """chunk(3) parts and non-last-dim chunk completions never count."""
    graph = fx.Graph()
    x = _fx_placeholder(graph, "x")
    cos = _fx_placeholder(graph, "cos")
    sin = _fx_placeholder(graph, "sin")

    def _completion(chunks: int, dim: int) -> None:
        chunk_node = _fx_method(graph, "chunk", (x, chunks), {"dim": dim})
        lo_part = _fx_function(graph, operator.getitem, (chunk_node, 0))
        hi_part = _fx_function(graph, operator.getitem, (chunk_node, 1))
        neg_node = _fx_function(graph, torch.neg, (hi_part,))
        cat_node = _fx_function(graph, torch.cat, ([neg_node, lo_part],), {"dim": -1})
        mul_sin = _fx_function(graph, operator.mul, (cat_node, sin))
        mul_cos = _fx_function(graph, operator.mul, (x, cos))
        _fx_function(graph, operator.add, (mul_cos, mul_sin))

    _completion(3, -1)
    _completion(2, 0)
    assert _count_rope_idioms(list(graph.nodes)) == (0, 0)


def test_rope_chunk_rewritten_graph_exports_and_ort_matches(tmp_path) -> None:
    """Export pin: rewritten chunk graph is narrow/mul/sub/cat ONNX, ORT-exact."""
    import onnxruntime as ort

    torch.manual_seed(1714)
    model = _RoPEChunkCat().eval()
    x = torch.randn(2, 4, 8, 16)
    inputs = (x, torch.randn_like(x), torch.randn_like(x))
    gm, report = markat.simplify(model, example_inputs=inputs, config=_struct_only_config())
    assert len(_by_rule(report, ROPE_CHUNK_REWRITE_RULE)) == 1
    out_path = str(tmp_path / "rope_chunk.onnx")
    proto, _export_report = markat.export_onnx(gm, inputs, output_path=out_path, verify_ort=False)
    op_types = [node.op_type for node in proto.graph.node]
    assert "Concat" in op_types and "Sub" in op_types, op_types
    assert "ScatterND" not in op_types, op_types
    sess = ort.InferenceSession(out_path, providers=["CPUExecutionProvider"])
    feed = {sess.get_inputs()[i].name: inputs[i].numpy() for i in range(len(inputs))}
    ort_out = sess.run(None, feed)[0]
    with torch.no_grad():
        assert torch.equal(torch.from_numpy(ort_out), model(*inputs))


def test_rope_chunk_manual_malformed_completions_decline_or_stay_silent() -> None:
    """Manual pins: malformed chunk completions decline recorded or never count."""
    from markat.structure.specializer import _try_rewrite_rope_chunk_cat

    def _decline_fragment(gm: fx.GraphModule) -> str:
        events, declines = _try_rewrite_rope_chunk_cat(gm, {})
        assert events == []
        assert len(declines) == 1
        assert declines[0].rule_name == ROPE_CHUNK_DECLINE_RULE
        return declines[0].description

    # Swapped part indexes / split producers without exactly two parts: silent.
    for kwargs in (
        {"swap_part_indexes": True},
        {"producer_sections": (5, 5, 6)},
        {"producer_sections": 8},
    ):
        gm = _manual_rope_chunk_graph(**kwargs)
        assert _count_rope_idioms(list(gm.graph.nodes)) == (0, 0), kwargs
        events, declines = _try_rewrite_rope_chunk_cat(gm, {})
        assert events == [] and declines == [], kwargs

    # Non-binary completion operands: counted, declined on exactness.
    for kwargs in (
        {"sin_is_cat": True},
        {"mul_sin_extra_arg": True},
        {"mul_cos_extra_arg": True},
        {"add_extra_scalar": True},
    ):
        gm = _manual_rope_chunk_graph(**kwargs)
        assert _count_rope_idioms(list(gm.graph.nodes)) == (1, 0), kwargs
        assert "not exactly" in _decline_fragment(gm), kwargs

    # Scalar (0-dim) shapes cannot be chunk halves.
    gm = _manual_rope_chunk_graph(shape_override=())
    assert _count_rope_idioms(list(gm.graph.nodes)) == (1, 0)
    assert "scalar shapes" in _decline_fragment(gm)

    # cos rank above base rank cannot broadcast-tile the halves.
    gm = _manual_rope_chunk_graph(cos_shape=(3, 2, 16))
    assert _count_rope_idioms(list(gm.graph.nodes)) == (1, 0)
    assert "shape mismatch" in _decline_fragment(gm)


# ---------------------------------------------------------------------------
# MKT-1343: coverage pins for the remaining eager-SDPA finder/evaluator
# branches. Integration cases drive real eager modules through simplify and
# assert the recorded decline fragment (plus exact output when declined, or
# the rewrite event plus SQNR when rewritten). Manual cases tamper a
# propagated graph after the finder has produced its chain -- the same
# pattern as the tampered-metadata pins above -- for gates eager fixtures
# cannot execute (dtype/shape combinations the eager chain itself rejects).
# ---------------------------------------------------------------------------


def _keep_first_column_inputs():
    q, k, v, mask = _attn_inputs()
    mask = mask.clone()
    mask[..., 0] = True
    return q, k, v, mask


def _clear_node_dtype(node) -> None:
    shape = getattr(node.meta.get("tensor_meta"), "shape", None)
    node.meta["tensor_meta"] = SimpleNamespace(dtype=None, shape=shape)
    node.meta.pop("val", None)


def _set_node_dtype(node, dtype: torch.dtype) -> None:
    shape = getattr(node.meta.get("tensor_meta"), "shape", None)
    node.meta["tensor_meta"] = SimpleNamespace(dtype=dtype, shape=shape)
    node.meta.pop("val", None)


def _finder_chain(gm):
    from markat.structure.specializer import _find_eager_attention_chains

    chains = _find_eager_attention_chains(list(gm.graph.nodes))
    assert len(chains) == 1
    return chains[0]


def _evaluate_chain(gm, chain):
    from markat.structure.specializer import _evaluate_eager_attention_chain

    return _evaluate_eager_attention_chain(gm, chain)


def _peel_core(operand: fx.Node) -> fx.Node:
    from markat.structure.specializer import _peel_attention_operand

    core, _targets, _scale, reason = _peel_attention_operand(operand, allow_scale=True)
    assert core is not None and reason is None, reason
    return core


class _EagerWhereWhereMaskAttention(nn.Module):
    """Two where masks in a row on the scores path."""

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        scores = torch.matmul(q.float(), _repeat_kv_factor(k, q).float().transpose(2, 3)) / math.sqrt(q.shape[-1])
        scores = torch.where(mask, scores, torch.full_like(scores, float("-inf")))
        scores = torch.where(mask, scores, torch.full_like(scores, float("-inf")))
        attn = torch.softmax(scores, dim=-1)
        return torch.matmul(attn.to(v.dtype), _repeat_kv_factor(v, q))


class _EagerAddBothScoresAttention(nn.Module):
    """``scores + scores * 0``: both add operands derive from the QK matmul."""

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        scores = torch.matmul(q.float(), _repeat_kv_factor(k, q).float().transpose(2, 3))
        attn = torch.softmax(scores + scores * 0.0, dim=-1)
        return torch.matmul(attn.to(v.dtype), _repeat_kv_factor(v, q))


class _EagerScaleBothScoresAttention(nn.Module):
    """``scores * (scores * 0 + 2)``: both mul operands derive from QK."""

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        scores = torch.matmul(q.float(), _repeat_kv_factor(k, q).float().transpose(2, 3))
        scaled = scores * (scores * 0.0 + 2.0)
        scores = torch.where(mask, scaled, torch.full_like(scaled, float("-inf")))
        attn = torch.softmax(scores, dim=-1)
        return torch.matmul(attn.to(v.dtype), _repeat_kv_factor(v, q))


class _EagerKScaleInsideCastAttention(nn.Module):
    """K operand ``(k_rep * 0.5).float()``: scalar scale inside the cast."""

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        scores = torch.matmul(
            q.float(), (_repeat_kv_factor(k, q) * 0.5).float().transpose(2, 3)
        ) / math.sqrt(q.shape[-1])
        scores = torch.where(mask, scores, torch.full_like(scores, float("-inf")))
        attn = torch.softmax(scores, dim=-1)
        return torch.matmul(attn.to(v.dtype), _repeat_kv_factor(v, q))


class _EagerScalarAdditiveMaskAttention(nn.Module):
    """``scores + 1.0``: the additive operand is a scalar, not a mask tensor."""

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        scores = torch.matmul(q.float(), _repeat_kv_factor(k, q).float().transpose(2, 3)) / math.sqrt(q.shape[-1])
        attn = torch.softmax(scores + 1.0, dim=-1)
        return torch.matmul(attn.to(v.dtype), _repeat_kv_factor(v, q))


class _EagerWhereTensorFillerAttention(nn.Module):
    """Where filler is a runtime tensor input, not a provable -inf fill."""

    def forward(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor, fill: torch.Tensor
    ) -> torch.Tensor:
        scores = torch.matmul(q.float(), _repeat_kv_factor(k, q).float().transpose(2, 3)) / math.sqrt(q.shape[-1])
        scores = torch.where(mask, scores, fill)
        attn = torch.softmax(scores, dim=-1)
        return torch.matmul(attn.to(v.dtype), _repeat_kv_factor(v, q))


class _EagerScalarLeftQAttention(nn.Module):
    """Q operand ``0.5 * q.float()``: scalar-left mul folds into SDPA scale."""

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        scores = torch.matmul(0.5 * q.float(), _repeat_kv_factor(k, q).float().transpose(2, 3)) / math.sqrt(
            q.shape[-1]
        )
        scores = torch.where(mask, scores, torch.full_like(scores, float("-inf")))
        attn = torch.softmax(scores, dim=-1)
        return torch.matmul(attn.to(v.dtype), _repeat_kv_factor(v, q))


class _EagerTensorMulQAttention(nn.Module):
    """Q operand ``q.float() * scale_t``: tensor mul stays as the SDPA feed."""

    def forward(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor, scale_t: torch.Tensor
    ) -> torch.Tensor:
        scores = torch.matmul(q.float() * scale_t, _repeat_kv_factor(k, q).float().transpose(2, 3)) / 4.0
        scores = torch.where(mask, scores, torch.full_like(scores, float("-inf")))
        attn = torch.softmax(scores, dim=-1)
        return torch.matmul(attn.to(v.dtype), _repeat_kv_factor(v, q))


class _EagerSizesSqrtScaleAttention(nn.Module):
    """Scale ``rsqrt(sizes[-1])`` over a runtime sizes tensor, not q.shape."""

    def forward(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor, sizes: torch.Tensor
    ) -> torch.Tensor:
        scores = torch.matmul(q.float(), _repeat_kv_factor(k, q).float().transpose(2, 3))
        scores = scores * torch.rsqrt(sizes[-1])
        scores = torch.where(mask, scores, torch.full_like(scores, float("-inf")))
        attn = torch.softmax(scores, dim=-1)
        return torch.matmul(attn.to(v.dtype), _repeat_kv_factor(v, q))


class _EagerAboveBelowNegativeScalesAttention(nn.Module):
    """Below-mask ``* -2`` and above-mask ``* -0.5``: total +1, above negative."""

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        scores = torch.matmul(q.float(), _repeat_kv_factor(k, q).float().transpose(2, 3)) * -2.0
        scores = torch.where(mask, scores, torch.full_like(scores, float("-inf")))
        scores = scores * -0.5
        attn = torch.softmax(scores, dim=-1)
        return torch.matmul(attn.to(v.dtype), _repeat_kv_factor(v, q))


class _EagerQCastOnlyAttention(nn.Module):
    """Q cast to float, K operand bare (no cast)."""

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        scores = torch.matmul(q.float(), _repeat_kv_factor(k, q).transpose(2, 3)) / math.sqrt(q.shape[-1])
        scores = torch.where(mask, scores, torch.full_like(scores, float("-inf")))
        attn = torch.softmax(scores, dim=-1)
        return torch.matmul(attn.to(v.dtype), _repeat_kv_factor(v, q))


class _EagerKCastOnlyAttention(nn.Module):
    """K cast to float, Q operand bare (no cast)."""

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        scores = torch.matmul(q, _repeat_kv_factor(k, q).float().transpose(2, 3)) / math.sqrt(q.shape[-1])
        scores = torch.where(mask, scores, torch.full_like(scores, float("-inf")))
        attn = torch.softmax(scores, dim=-1)
        return torch.matmul(attn.to(v.dtype), _repeat_kv_factor(v, q))


class _EagerKToDeviceAttention(nn.Module):
    """K cast spelled with a device-only ``.to`` (dtype not provable from it)."""

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        scores = torch.matmul(
            q.float(), _repeat_kv_factor(k, q).to(torch.device("cpu")).transpose(2, 3)
        ) / math.sqrt(q.shape[-1])
        scores = torch.where(mask, scores, torch.full_like(scores, float("-inf")))
        attn = torch.softmax(scores, dim=-1)
        return torch.matmul(attn.to(v.dtype), _repeat_kv_factor(v, q))


class _EagerVToDeviceAttention(nn.Module):
    """V operand spelled with a device-only ``.to`` at the AV matmul."""

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        scores = torch.matmul(q.float(), _repeat_kv_factor(k, q).float().transpose(2, 3)) / math.sqrt(q.shape[-1])
        scores = torch.where(mask, scores, torch.full_like(scores, float("-inf")))
        attn = torch.softmax(scores, dim=-1)
        return torch.matmul(attn.to(v.dtype), _repeat_kv_factor(v, q).to(torch.device("cpu")))


class _EagerJunctionToDeviceAttention(nn.Module):
    """Junction cast spelled with a device-only ``.to`` on the scores path."""

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        scores = torch.matmul(q.float(), _repeat_kv_factor(k, q).float().transpose(2, 3)) / math.sqrt(q.shape[-1])
        scores = scores.to(torch.device("cpu"))
        scores = torch.where(mask, scores, torch.full_like(scores, float("-inf")))
        attn = torch.softmax(scores, dim=-1)
        return torch.matmul(attn.to(v.dtype), _repeat_kv_factor(v, q))


class _EagerDefaultPlusExplicitScaleAttention(nn.Module):
    """Symbolic ``/ sqrt(E)`` scale plus an explicit ``* 0.5`` scale layer."""

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        scores = torch.matmul(q.float(), _repeat_kv_factor(k, q).float().transpose(2, 3)) / math.sqrt(
            q.shape[-1]
        ) * 0.5
        scores = torch.where(mask, scores, torch.full_like(scores, float("-inf")))
        attn = torch.softmax(scores, dim=-1)
        return torch.matmul(attn.to(v.dtype), _repeat_kv_factor(v, q))


class _EagerAdditiveMaskFloatAttention(nn.Module):
    """Additive mask fed through an explicit ``.float()`` cast node."""

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        scores = torch.matmul(q.float(), _repeat_kv_factor(k, q).float().permute(0, 1, 3, 2))
        attn = torch.softmax(scores + mask.float(), dim=-1)
        return torch.matmul(attn, _repeat_kv_factor(v, q))


def test_eager_finder_multiple_mask_and_both_scores_operands_decline() -> None:
    """Finder extraction: double where, both-scores add, both-scores scale."""
    torch.manual_seed(1900)
    inputs = _keep_first_column_inputs()
    _assert_eager_variant_declined(_EagerWhereWhereMaskAttention().eval(), inputs, "multiple mask")
    _assert_eager_variant_declined(
        _EagerAddBothScoresAttention().eval(), inputs, "additive mask application does not isolate"
    )
    _assert_eager_variant_declined(
        _EagerScaleBothScoresAttention().eval(), inputs, "scale layer does not isolate"
    )


def test_eager_finder_unsupported_op_on_one_arg_scale_declines() -> None:
    """Manual pin: a one-operand scale node is detector-found but extraction
    records it as an unsupported op (binary eager ops always carry two)."""
    torch.manual_seed(1901)
    gm = _propagated_eager_gm(_EagerGQAAttention().eval(), _attn_inputs())
    scale_node = _finder_chain(gm).scale_layers[0][0]
    scale_node.args = (scale_node.args[0],)
    assert _count_eager_attention_idioms(list(gm.graph.nodes)) == 1
    reason, plan = _evaluate_first_chain(gm)
    assert plan is None and reason is not None and "unsupported op" in reason, reason


def test_av_matmul_search_tolerates_self_consumer_dropout() -> None:
    """Manual pin: the dropout-aware AV search skips a node that consumes
    itself and still returns the real AV matmul through the dropout."""
    from markat.structure.specializer import _av_matmul_through_passthrough, _matmul_consuming

    graph = fx.Graph()
    x = graph.create_node("placeholder", "x")
    v = graph.create_node("placeholder", "v")
    softmax_node = graph.create_node("call_function", torch.softmax, (x, -1))
    dropout_node = graph.create_node("call_function", F.dropout, (softmax_node,), {"p": 0.0})
    dropout_node.args = (softmax_node, dropout_node)
    av_node = graph.create_node("call_function", torch.matmul, (dropout_node, v))
    assert _matmul_consuming(softmax_node) is None
    found, casts, via_dropout = _av_matmul_through_passthrough(softmax_node)
    assert found is av_node and casts == () and via_dropout is True


def test_eager_k_scale_inside_cast_and_scalar_additive_decline() -> None:
    """K-operand peel decline (scale inside cast) and scalar additive mask."""
    torch.manual_seed(1902)
    inputs = _keep_first_column_inputs()
    _assert_eager_variant_declined(_EagerKScaleInsideCastAttention().eval(), inputs, "K operand")
    _assert_eager_variant_declined(
        _EagerScalarAdditiveMaskAttention().eval(), inputs, "additive mask operand is not a tensor node"
    )


def test_eager_where_tensor_filler_declines() -> None:
    """A runtime tensor filler is not provably -inf: decline, exact output."""
    torch.manual_seed(1903)
    q, k, v, mask = _keep_first_column_inputs()
    fill = torch.full((2, 1, 8, 8), float("-inf"))
    _assert_eager_variant_declined(
        _EagerWhereTensorFillerAttention().eval(), (q, k, v, mask, fill), "not provably -inf"
    )


def test_eager_scalar_left_and_tensor_mul_q_operands_rewrite() -> None:
    """Leading-scalar stripping: scalar-left mul folds to SDPA scale; a
    tensor-mul Q operand stays as the feed node itself."""
    torch.manual_seed(1904)
    inputs = _keep_first_column_inputs()

    model = _EagerScalarLeftQAttention().eval()
    gm, report = markat.simplify(model, example_inputs=inputs, config=_struct_only_config())
    _assert_eager_sdpa_rewritten(gm, report)
    assert _sdpa_nodes(gm)[0].kwargs.get("scale") == 0.125
    with torch.no_grad():
        assert _sqnr_db(model(*inputs), gm(*inputs)) >= _SDPA_FP32_SQNR_PIN_DB

    q, k, v, mask = inputs
    scale_t = torch.rand_like(q) + 0.5
    model = _EagerTensorMulQAttention().eval()
    gm, report = markat.simplify(
        model, example_inputs=(q, k, v, mask, scale_t), config=_struct_only_config()
    )
    _assert_eager_sdpa_rewritten(gm, report)
    q_feed = _sdpa_nodes(gm)[0].args[0]
    assert "mul" in str(getattr(q_feed.target, "__name__", q_feed.target))
    with torch.no_grad():
        assert _sqnr_db(model(q, k, v, mask, scale_t), gm(q, k, v, mask, scale_t)) >= _SDPA_FP32_SQNR_PIN_DB


def test_eager_sizes_sqrt_scale_declines_computed_tensor() -> None:
    """``rsqrt(sizes[-1])`` is not ``q.shape[-1]``: computed-tensor decline."""
    torch.manual_seed(1905)
    q, k, v, mask = _keep_first_column_inputs()
    sizes = torch.tensor([16.0])
    _assert_eager_variant_declined(
        _EagerSizesSqrtScaleAttention().eval(), (q, k, v, mask, sizes), "computed tensor"
    )


def test_eager_above_negative_scale_with_positive_total_declines() -> None:
    """Below ``*-2`` times above ``*-0.5`` totals +1 (passes the total gate)
    but the above-mask factor itself is negative and must decline."""
    torch.manual_seed(1906)
    q, k, v, _mask = _attn_inputs()
    inputs = (q, k, v, torch.ones(2, 1, 8, 8, dtype=torch.bool))
    _assert_eager_variant_declined(
        _EagerAboveBelowNegativeScalesAttention().eval(), inputs, "above-mask scale factor"
    )


def test_shape_last_index_node_rejects_non_shape_and_argless_getattr() -> None:
    """Direct pin: ``getattr(x, 'stride')[-1]`` and a one-arg getattr are
    not shape-last-index patterns; the shape spelling still is."""
    from markat.structure.specializer import _shape_last_index_node

    graph = fx.Graph()
    x = _fx_placeholder(graph, "x", {"markat_shape": (2, 4, 8, 16)})
    stride_attr = _fx_function(graph, getattr, (x, "stride"))
    stride_last = _fx_function(graph, operator.getitem, (stride_attr, -1))
    assert _shape_last_index_node(stride_last, (x,)) is False
    argless_attr = _fx_function(graph, getattr, (x,))
    argless_last = _fx_function(graph, operator.getitem, (argless_attr, -1))
    assert _shape_last_index_node(argless_last, (x,)) is False
    shape_attr = _fx_function(graph, getattr, (x, "shape"))
    shape_last = _fx_function(graph, operator.getitem, (shape_attr, -1))
    assert _shape_last_index_node(shape_last, (x,)) is True


def test_where_filler_rejects_empty_and_non_tensor_buffers() -> None:
    """Direct pin: get_attr fillers that resolve to an empty tensor or a
    plain python float are not provable -inf fills; a placeholder node
    filler is not one either, while the -inf buffer still proves."""
    from markat.structure.specializer import _where_filler_is_neg_inf

    graph = fx.Graph()
    x = _fx_placeholder(graph, "x")
    graph.output(x)
    gm = fx.GraphModule(nn.Module(), graph)
    gm.register_buffer("neginf_buf", torch.full((2, 2), float("-inf")))
    gm.register_buffer("empty_buf", torch.empty(0))
    gm.scalar_fill = float("-inf")
    for target, expected in (("neginf_buf", True), ("empty_buf", False), ("scalar_fill", False)):
        node = graph.create_node("get_attr", target, args=())
        assert _where_filler_is_neg_inf(gm, node) is expected, target
    assert _where_filler_is_neg_inf(gm, x) is False


def test_eager_manual_v_operand_and_cast_dtype_unknown_gates() -> None:
    """Manual pins: scalar V operand declines at peel; K/V cast chains whose
    target dtype is not provable decline with their labels."""
    torch.manual_seed(1907)
    inputs = _attn_inputs()

    gm = _propagated_eager_gm(_EagerGQAAttention().eval(), inputs)
    chain = _finder_chain(gm)
    # The finder only records Node V operands, so pin the peel gate on the
    # chain field directly (the Q twin tampers the graph pre-finder).
    reason, plan = _evaluate_chain(gm, chain._replace(v_operand=2.0))
    assert plan is None and reason is not None and "V operand" in reason, reason

    gm = _propagated_eager_gm(_EagerKToDeviceAttention().eval(), inputs)
    chain = _finder_chain(gm)
    _clear_node_dtype(chain.k_operand)
    reason, plan = _evaluate_chain(gm, chain)
    assert plan is None and reason is not None and "K cast dtype unknown" in reason, reason

    gm = _propagated_eager_gm(_EagerVToDeviceAttention().eval(), inputs)
    chain = _finder_chain(gm)
    _clear_node_dtype(chain.v_operand)
    reason, plan = _evaluate_chain(gm, chain)
    assert plan is None and reason is not None and "V cast dtype unknown" in reason, reason


def test_eager_manual_qk_compute_dtype_gates() -> None:
    """Manual pins for every Q/K compute-dtype resolution branch: both-cast
    mismatch, no-cast unknown, no-cast mismatch, and each one-cast branch
    (uncast side unknown, then uncast side mismatched)."""
    torch.manual_seed(1908)
    inputs = _attn_inputs()

    # Both cast, targets differ (Q cast node retargeted float -> half).
    gm = _propagated_eager_gm(_EagerGQAAttention().eval(), inputs)
    chain = _finder_chain(gm)
    chain.q_operand.target = "half"
    reason, plan = _evaluate_chain(gm, chain)
    assert plan is None and reason is not None and "Q/K compute dtypes differ" in reason, reason

    # Neither cast, Q core dtype metadata removed.
    gm = _propagated_eager_gm(_NoCastEagerAttention().eval(), inputs)
    chain = _finder_chain(gm)
    _clear_node_dtype(_peel_core(chain.q_operand))
    reason, plan = _evaluate_chain(gm, chain)
    assert plan is None and reason is not None and "no cast and no dtype metadata" in reason, reason

    # Neither cast, K core dtype disagrees with Q.
    gm = _propagated_eager_gm(_NoCastEagerAttention().eval(), inputs)
    chain = _finder_chain(gm)
    _set_node_dtype(_peel_core(chain.k_operand), torch.float16)
    reason, plan = _evaluate_chain(gm, chain)
    assert plan is None and reason is not None and "Q/K dtypes differ without casts" in reason, reason

    # Q cast only: uncast K core dtype unknown, then mismatched.
    gm = _propagated_eager_gm(_EagerQCastOnlyAttention().eval(), inputs)
    chain = _finder_chain(gm)
    _clear_node_dtype(_peel_core(chain.k_operand))
    reason, plan = _evaluate_chain(gm, chain)
    assert plan is None and reason is not None and "uncast Q/K operand has no dtype metadata" in reason, reason

    gm = _propagated_eager_gm(_EagerQCastOnlyAttention().eval(), inputs)
    chain = _finder_chain(gm)
    _set_node_dtype(_peel_core(chain.k_operand), torch.float16)
    reason, plan = _evaluate_chain(gm, chain)
    assert plan is None and reason is not None and "mixed Q/K compute" in reason, reason

    # K cast only: uncast Q core dtype unknown, then mismatched.
    gm = _propagated_eager_gm(_EagerKCastOnlyAttention().eval(), inputs)
    chain = _finder_chain(gm)
    _clear_node_dtype(_peel_core(chain.q_operand))
    reason, plan = _evaluate_chain(gm, chain)
    assert plan is None and reason is not None and "uncast Q/K operand has no dtype metadata" in reason, reason

    gm = _propagated_eager_gm(_EagerKCastOnlyAttention().eval(), inputs)
    chain = _finder_chain(gm)
    _set_node_dtype(_peel_core(chain.q_operand), torch.float16)
    reason, plan = _evaluate_chain(gm, chain)
    assert plan is None and reason is not None and "mixed Q/K compute" in reason, reason


def test_eager_manual_junction_and_attn_cast_gates() -> None:
    """Manual pins: junction cast with unprovable dtype, attn cast with
    unprovable dtype, and attn dtype disagreeing with the V dtype."""
    from markat.structure.specializer import _idiom_op_name

    torch.manual_seed(1909)
    inputs = _attn_inputs()

    gm = _propagated_eager_gm(_EagerJunctionToDeviceAttention().eval(), inputs)
    chain = _finder_chain(gm)
    junction = next(n for n in chain.walk_nodes if _idiom_op_name(n) == "to")
    _clear_node_dtype(junction)
    reason, plan = _evaluate_chain(gm, chain)
    assert plan is None and reason is not None and "junction cast" in reason and "dtype unknown" in reason, reason

    gm = _propagated_eager_gm(_EagerGQAAttention().eval(), inputs)
    chain = _finder_chain(gm)
    assert len(chain.attn_cast_nodes) == 1
    _clear_node_dtype(chain.attn_cast_nodes[0])
    reason, plan = _evaluate_chain(gm, chain)
    assert plan is None and reason is not None and "attn cast" in reason and "dtype unknown" in reason, reason

    gm = _propagated_eager_gm(_EagerGQAAttention().eval(), inputs)
    chain = _finder_chain(gm)
    attn_cast = chain.attn_cast_nodes[0]
    attn_cast.target = "half"
    attn_cast.args = (chain.softmax_node,)
    reason, plan = _evaluate_chain(gm, chain)
    assert plan is None and reason is not None and "!= V dtype" in reason, reason


def test_eager_manual_softmax_positional_dtype_arg() -> None:
    """Manual pin: a positional softmax dtype arg agreeing with the compute
    dtype still rewrites; a non-static positional dtype declines."""
    torch.manual_seed(1910)
    inputs = _attn_inputs()

    gm = _propagated_eager_gm(_EagerGQAAttention().eval(), inputs)
    chain = _finder_chain(gm)
    softmax_node = chain.softmax_node
    softmax_node.args = (softmax_node.args[0], -1, torch.float32)
    softmax_node.kwargs = {}
    reason, plan = _evaluate_chain(gm, chain)
    assert reason is None and plan is not None and plan.compute_dtype == torch.float32, reason

    gm = _propagated_eager_gm(_EagerGQAAttention().eval(), inputs)
    chain = _finder_chain(gm)
    softmax_node = chain.softmax_node
    softmax_node.args = (softmax_node.args[0], -1, "float32")
    softmax_node.kwargs = {}
    reason, plan = _evaluate_chain(gm, chain)
    assert plan is None and reason is not None and "not a static dtype" in reason, reason


def test_eager_manual_where_condition_and_additive_cast_gates() -> None:
    """Manual pins: where condition with no dtype metadata declines; an
    additive mask whose dtype comes only from its cast chain still routes
    (mask dtype resolves to the compute dtype)."""
    torch.manual_seed(1911)
    inputs = _attn_inputs()

    gm = _propagated_eager_gm(_EagerGQAAttention().eval(), inputs)
    chain = _finder_chain(gm)
    _clear_node_dtype(chain.mask_info[2])
    reason, plan = _evaluate_chain(gm, chain)
    assert plan is None and reason is not None and "where condition dtype unknown" in reason, reason

    gm = _propagated_eager_gm(_EagerAdditiveMaskFloatAttention().eval(), inputs)
    chain = _finder_chain(gm)
    additive = chain.mask_info[2]
    assert additive is not None
    _clear_node_dtype(additive)
    reason, plan = _evaluate_chain(gm, chain)
    assert reason is None and plan is not None and plan.mask_kind == "add", reason
    assert plan.mask_cast_to_compute is False


def test_eager_manual_scale_operand_and_combine_gates() -> None:
    """Manual pins: a scale operand that is neither scalar nor tensor
    declines; a default+explicit scale mix at unknown head dim declines in
    the total combine; a sole above-mask sqrt(E) at unknown head dim
    declines for additive masks."""
    torch.manual_seed(1912)
    inputs = _attn_inputs()

    gm = _propagated_eager_gm(_EagerGQAAttention().eval(), inputs)
    chain = _finder_chain(gm)
    scale_node = chain.scale_layers[0][0]
    scale_node.args = (scale_node.args[0], "scale")
    reason, plan = _evaluate_chain(gm, chain)
    assert plan is None and reason is not None and "neither a scalar constant nor a tensor node" in reason, reason

    gm = _propagated_eager_gm(_EagerDefaultPlusExplicitScaleAttention().eval(), inputs)
    chain = _finder_chain(gm)
    _peel_core(chain.q_operand).meta["markat_shape"] = (2, 4, 8, "E")
    _peel_core(chain.k_operand).meta["markat_shape"] = (2, 4, 8, "E")
    reason, plan = _evaluate_chain(gm, chain)
    assert plan is None and reason is not None and "scale combines 1/sqrt(E)" in reason, reason

    q, k, v, _mask = inputs
    additive = torch.randn(2, 1, 8, 8)
    gm = _propagated_eager_gm(_EagerScaleAfterAdditiveAttention().eval(), (q, k, v, additive))
    chain = _finder_chain(gm)
    _peel_core(chain.q_operand).meta["markat_shape"] = (2, 4, 8, "E")
    _peel_core(chain.k_operand).meta["markat_shape"] = (2, 4, 8, "E")
    reason, plan = _evaluate_chain(gm, chain)
    assert plan is None and reason is not None and "above-mask scale is 1/sqrt(E)" in reason, reason


def test_eager_manual_shape_gate_reasons() -> None:
    """Manual pins for the operand/mask shape gates, in evaluator order:
    rank below the SDPA form, non-concrete trailing dims, Q/K head-dim
    mismatch, K/V seq mismatch, and unknown mask shape."""
    torch.manual_seed(1913)
    inputs = _attn_inputs()

    def _decline_with(tamper, fragment: str) -> None:
        gm = _propagated_eager_gm(_EagerGQAAttention().eval(), inputs)
        chain = _finder_chain(gm)
        tamper(gm, chain)
        reason, plan = _evaluate_chain(gm, chain)
        assert plan is None and reason is not None and fragment in reason, (fragment, reason)

    _decline_with(
        lambda gm, ch: _peel_core(ch.q_operand).meta.__setitem__("markat_shape", (8, 16)),
        "operand ranks differ",
    )
    _decline_with(
        lambda gm, ch: _peel_core(ch.q_operand).meta.__setitem__("markat_shape", (2, 4, 8, "E")),
        "head/seq/head-dim shape is not concrete",
    )
    _decline_with(
        lambda gm, ch: _peel_core(ch.q_operand).meta.__setitem__("markat_shape", (2, 4, 8, 32)),
        "Q/K head dims differ",
    )
    _decline_with(
        lambda gm, ch: _peel_core(ch.k_operand).meta.__setitem__("markat_shape", (2, 4, 7, 16)),
        "K/V seq lens differ",
    )

    def _unknown_mask_shape(gm, ch) -> None:
        mask_node = ch.mask_info[2]
        mask_node.meta.pop("markat_shape", None)
        mask_node.meta["tensor_meta"] = SimpleNamespace(dtype=torch.bool, shape=None)
        mask_node.meta.pop("val", None)

    _decline_with(_unknown_mask_shape, "mask shape unknown")


def test_eager_evaluator_isolation_mask_and_dropout_gates() -> None:
    """Evaluator-isolation pins: the finder normally guarantees a recorded
    mask layer and marks scores-path dropout unsupported before evaluation.
    These pins assert the evaluator still declines both states on its own,
    so a future finder change cannot silently rewrite either one."""
    torch.manual_seed(1914)
    inputs = _attn_inputs()

    gm = _propagated_eager_gm(_EagerGQAAttention().eval(), inputs)
    chain = _finder_chain(gm)
    reason, plan = _evaluate_chain(gm, chain._replace(mask_info=None))
    assert plan is None and reason is not None and "no mask application found" in reason, reason

    gm = _propagated_eager_gm(_EagerGQAAttention().eval(), inputs)
    chain = _finder_chain(gm)
    where_node = chain.mask_info[1]
    dropout_node = gm.graph.create_node("call_function", F.dropout, (where_node,), {"p": 0.0})
    chain.softmax_node.args = (dropout_node,) + tuple(chain.softmax_node.args[1:])
    chain = chain._replace(walk_nodes=(*chain.walk_nodes, dropout_node))
    reason, plan = _evaluate_chain(gm, chain)
    assert plan is None and reason is not None and "dropout node" in reason, reason
    assert "in the eager-attention chain" in reason, reason


# ---------------------------------------------------------------------------
# MKT-1360: patch-coverage pins for the MKT-1346 shared-finder helpers
# (still-present validators, shared-group rebuild, chunk/RMS re-resolvers,
# and the standalone eager/RMSNorm wrapper entrypoints). Integration cases
# drive real modules through simplify-equivalent propagated graphs; manual
# cases tamper one live link of a finder-produced chain/completion/group --
# the same pattern as the tampered-metadata pins above -- simulating what
# an earlier recognizer in the fused sweep does to a later recognizer's
# shared results (erasing a pivotal node, or rewiring its operand to a
# replacement). The contract under test is the documented one: shared
# diagnostics count a chain exactly when its pivotal links are still live
# and agree with a fresh finder run on rewired (non-erased) graphs, while
# re-resolvers return None for erased chains and re-read rewired endpoint
# operands by identity.
# ---------------------------------------------------------------------------


def _shared_diagnostic_events(gm, **overrides):
    from markat.structure.specializer import _SharedIdiomResults, _diagnose_unlowered_idioms

    fields = {
        "eager_chains": [],
        "rms_chains": [],
        "rope_groups": [],
        "rope_completions": [],
        "rewrote_eager_av_ids": frozenset(),
        "rewrote_rms_mulback_ids": frozenset(),
        "rewrote_rope_base_ids": frozenset(),
        "rewrote_chunk_add_ids": frozenset(),
    }
    fields.update(overrides)
    return _diagnose_unlowered_idioms(gm, shared=_SharedIdiomResults(**fields))


def _fresh_eager_chain():
    model = _EagerGQAAttention().eval()
    inputs = _attn_inputs()
    gm = _propagated_eager_gm(model, inputs)
    return model, inputs, gm, _finder_chain(gm)


def _fresh_rms_chain():
    from markat.structure.specializer import _find_decomposed_rmsnorm_chains

    model = _DecomposedRMSNorm().eval()
    x = torch.randn(2, 8, 16)
    gm = _propagated_eager_gm(model, (x,))
    chains = _find_decomposed_rmsnorm_chains(list(gm.graph.nodes))
    assert len(chains) == 1
    return model, x, gm, chains[0]


def _fresh_chunk_completion():
    from markat.structure.specializer import _find_rope_cat_completions

    gm = _manual_rope_chunk_graph()
    completions = _find_rope_cat_completions(list(gm.graph.nodes))
    assert len(completions) == 1 and completions[0].form == "chunk"
    return gm, completions[0]


def test_eager_chain_still_present_tamper_pins() -> None:
    """MKT-1360: erased pivotal, missing/scalar softmax input, and a maskless
    scores rewire each make the shared eager chain vanish from diagnostics,
    exactly as a fresh finder counts the rewired graphs (erased-flag case
    excluded: a real predecessor erase also drops the node from the graph,
    which the flag alone does not simulate)."""
    from markat.structure.specializer import _eager_chain_still_present

    torch.manual_seed(1360)
    model, inputs, gm, chain = _fresh_eager_chain()
    assert _eager_chain_still_present(chain)
    control = _shared_diagnostic_events(gm, eager_chains=[chain])
    assert [event.rule_name for event in control] == [EAGER_RULE]
    assert "1 eager-attention occurrence(s)" in control[0].description
    with torch.no_grad():
        assert torch.allclose(model(*inputs), gm(*inputs), atol=1e-6)

    def _assert_gone(tamper, *, fresh_agrees: bool) -> None:
        _model, _inputs, tampered_gm, fresh_chain = _fresh_eager_chain()
        tamper(fresh_chain)
        assert not _eager_chain_still_present(fresh_chain)
        assert _shared_diagnostic_events(tampered_gm, eager_chains=[fresh_chain]) == []
        if fresh_agrees:
            assert _diagnose_unlowered_idioms(tampered_gm) == []

    _assert_gone(lambda ch: setattr(ch.walk_nodes[0], "_erased", True), fresh_agrees=False)
    _assert_gone(lambda ch: setattr(ch.softmax_node, "args", ()), fresh_agrees=True)
    _assert_gone(lambda ch: setattr(ch.softmax_node, "args", (1.0,)), fresh_agrees=True)
    _assert_gone(lambda ch: setattr(ch.softmax_node, "args", (ch.qk_matmul,)), fresh_agrees=True)


def test_rms_chain_still_present_tamper_pins() -> None:
    """MKT-1360: an erased internal node, a missing/rewired mean input, a
    missing square input, and a multiply-back missing its inverse operand
    each drop the shared RMSNorm chain from diagnostics."""
    from markat.structure.specializer import _rms_chain_still_present

    torch.manual_seed(1361)
    model, x, gm, chain = _fresh_rms_chain()
    assert _rms_chain_still_present(chain)
    control = _shared_diagnostic_events(gm, rms_chains=[chain])
    assert [event.rule_name for event in control] == [RMSNORM_RULE]
    assert "1 decomposed RMSNorm occurrence(s)" in control[0].description
    with torch.no_grad():
        assert torch.allclose(model(x), gm(x), atol=1e-6)

    def _assert_gone(tamper, *, fresh_agrees: bool) -> None:
        _model, _x, tampered_gm, fresh_chain = _fresh_rms_chain()
        tamper(fresh_chain)
        assert not _rms_chain_still_present(fresh_chain)
        assert _shared_diagnostic_events(tampered_gm, rms_chains=[fresh_chain]) == []
        if fresh_agrees:
            assert _diagnose_unlowered_idioms(tampered_gm) == []

    _assert_gone(lambda ch: setattr(ch.inv_node, "_erased", True), fresh_agrees=False)
    _assert_gone(lambda ch: setattr(ch.mean_node, "args", ()), fresh_agrees=True)
    _assert_gone(lambda ch: setattr(ch.mean_node, "args", (ch.base_operand,)), fresh_agrees=True)
    _assert_gone(lambda ch: setattr(ch.square_node, "args", ()), fresh_agrees=True)

    _model, _x, tampered_gm, fresh_chain = _fresh_rms_chain()
    fresh_chain.mulback_node.args = (fresh_chain.base_operand, fresh_chain.base_operand)
    assert not _rms_chain_still_present(fresh_chain)
    assert _shared_diagnostic_events(tampered_gm, rms_chains=[fresh_chain]) == []
    assert _diagnose_unlowered_idioms(tampered_gm) == []


def test_rope_completion_still_present_and_live_base_pins() -> None:
    """MKT-1360: each broken link of a shared chunk completion (erased
    pivotal, non-list cat operands, neg missing from the cat, cat missing
    from the sin multiply, either add operand missing, no live base) drops
    it from shared diagnostics; the live-base fallback returns the stored
    base only while that base itself is live."""
    from markat.structure.specializer import (
        _rope_completion_live_base,
        _rope_completion_still_present,
    )

    torch.manual_seed(1362)
    gm, completion = _fresh_chunk_completion()
    assert _rope_completion_still_present(completion)
    assert _rope_completion_live_base(completion) is completion.base
    control = _shared_diagnostic_events(gm, rope_completions=[completion])
    assert [event.rule_name for event in control] == [ROPE_RULE]
    assert "1 RoPE occurrence(s) (1 rotate-half cat, 0 paired slice-write)" in control[0].description

    def _assert_gone(tamper, *, fresh_agrees: bool) -> None:
        tampered_gm, fresh_completion = _fresh_chunk_completion()
        tamper(fresh_completion)
        assert not _rope_completion_still_present(fresh_completion)
        assert _shared_diagnostic_events(tampered_gm, rope_completions=[fresh_completion]) == []
        if fresh_agrees:
            assert _diagnose_unlowered_idioms(tampered_gm) == []

    _assert_gone(lambda c: setattr(c.neg_node, "_erased", True), fresh_agrees=False)
    _assert_gone(lambda c: setattr(c.cat_node, "args", (c.neg_node, -1)), fresh_agrees=True)
    _assert_gone(
        lambda c: setattr(c.cat_node, "args", ([c.lo_part, c.hi_part], -1)), fresh_agrees=True
    )
    _assert_gone(lambda c: setattr(c.mul_sin_node, "args", (c.base, c.base)), fresh_agrees=True)
    _assert_gone(
        lambda c: setattr(c.add_node, "args", (c.mul_cos_node, c.mul_cos_node)), fresh_agrees=True
    )
    _assert_gone(
        lambda c: setattr(c.add_node, "args", (c.mul_sin_node, c.mul_sin_node)), fresh_agrees=True
    )

    tampered_gm, dead_base = _fresh_chunk_completion()
    dead_base.lo_part.args = (dead_base.base, 0)
    dead_base.base._erased = True
    assert _rope_completion_live_base(dead_base) is None
    assert not _rope_completion_still_present(dead_base)
    assert _shared_diagnostic_events(tampered_gm, rope_completions=[dead_base]) == []

    _gm, plain_part = _fresh_chunk_completion()
    stored = plain_part._replace(lo_part=plain_part.base)
    assert _rope_completion_live_base(stored) is plain_part.base
    plain_part.base._erased = True
    assert _rope_completion_live_base(stored) is None


def test_rebuild_rope_groups_from_shared_tamper_pins() -> None:
    """MKT-1360: a shared slice-write whose live copy_ value became a scalar
    or a non-computed node, whose destination stopped being a last-dim
    slice, is dropped by the rebuild while its surviving paired write is
    kept by identity -- and the pair no longer counts as a detector group."""
    from markat.structure.specializer import (
        _dim_is_last,
        _find_rope_slice_write_groups,
        _rebuild_rope_groups_from_shared,
        _rope_group_detector_complete,
    )

    torch.manual_seed(1363)

    def _fresh_group():
        manual_gm = _manual_rope_graph(with_shape_meta=True)
        groups = _find_rope_slice_write_groups(list(manual_gm.graph.nodes))
        assert len(groups) == 1 and len(groups[0].writes) == 2
        return manual_gm, groups[0]

    gm, group = _fresh_group()
    rebuilt = _rebuild_rope_groups_from_shared([group])
    assert len(rebuilt) == 1 and rebuilt[0].base is group.base
    assert [write.copy_node for write in rebuilt[0].writes] == [
        write.copy_node for write in group.writes
    ]
    assert _rope_group_detector_complete(rebuilt[0])
    control = _shared_diagnostic_events(gm, rope_groups=[group])
    assert [event.rule_name for event in control] == [ROPE_RULE]
    assert "(0 rotate-half cat, 1 paired slice-write)" in control[0].description
    assert _count_rope_idioms(list(gm.graph.nodes)) == (0, 1)

    def _assert_write_dropped(tamper) -> None:
        tampered_gm, fresh_group = _fresh_group()
        survivor = fresh_group.writes[1]
        tamper(fresh_group.writes[0])
        rebuilt_group = _rebuild_rope_groups_from_shared([fresh_group])
        assert len(rebuilt_group) == 1 and rebuilt_group[0].base is fresh_group.base
        assert [write.copy_node for write in rebuilt_group[0].writes] == [survivor.copy_node]
        assert rebuilt_group[0].writes[0].value is survivor.value
        assert not _rope_group_detector_complete(rebuilt_group[0])
        assert _shared_diagnostic_events(tampered_gm, rope_groups=[fresh_group]) == []
        assert _count_rope_idioms(list(tampered_gm.graph.nodes)) == (0, 0)

    _assert_write_dropped(lambda w: setattr(w.copy_node, "args", (w.dest_slice, 1.0)))
    _assert_write_dropped(
        lambda w: setattr(w.copy_node, "args", (w.dest_slice, w.info.base))
    )
    _assert_write_dropped(lambda w: setattr(w.copy_node, "args", (w.info.base, w.value)))

    def _dim_zero(write) -> None:
        assert not _dim_is_last(0, write.info.base)
        write.dest_slice.args = (write.dest_slice.args[0], 0) + tuple(write.dest_slice.args[2:])

    _assert_write_dropped(_dim_zero)


def test_reresolve_rope_chunk_completion_pins() -> None:
    """MKT-1360: erased or baseless shared chunk completions re-resolve to
    None (the chunk recognizer then skips them silently, graph untouched);
    a completion whose chunk source was rewired re-resolves to the live
    base by identity with every other feed unchanged."""
    from markat.structure.specializer import (
        _rope_completion_live_base,
        _reresolve_rope_chunk_completion,
        _try_rewrite_rope_chunk_cat_impl,
    )

    torch.manual_seed(1364)
    gm, completion = _fresh_chunk_completion()
    assert _reresolve_rope_chunk_completion(completion) is completion

    erased_gm, erased = _fresh_chunk_completion()
    erased.neg_node._erased = True
    assert _reresolve_rope_chunk_completion(erased) is None
    targets_before = [str(node.target) for node in erased_gm.graph.nodes]
    events, declines, rewrote = _try_rewrite_rope_chunk_cat_impl(erased_gm, {}, completions=[erased])
    assert events == [] and declines == [] and rewrote == set()
    assert [str(node.target) for node in erased_gm.graph.nodes] == targets_before

    baseless_gm, baseless = _fresh_chunk_completion()
    baseless.lo_part.args = (baseless.base, 0)
    baseless.base._erased = True
    assert _reresolve_rope_chunk_completion(baseless) is None
    events, declines, rewrote = _try_rewrite_rope_chunk_cat_impl(
        baseless_gm, {}, completions=[baseless]
    )
    assert events == [] and declines == [] and rewrote == set()

    rewired_gm, rewired = _fresh_chunk_completion()
    new_base = rewired_gm.graph.placeholder("rewired_base")
    rewired.chunk_node.args = (new_base,) + tuple(rewired.chunk_node.args[1:])
    resolved = _reresolve_rope_chunk_completion(rewired)
    assert resolved is not None and resolved is not rewired
    assert resolved.base is new_base
    assert _rope_completion_live_base(resolved) is new_base
    assert resolved.cat_node is rewired.cat_node and resolved.add_node is rewired.add_node
    assert resolved.mul_cos_node is rewired.mul_cos_node


def test_reresolve_rmsnorm_chain_pins() -> None:
    """MKT-1360: erased, multiply-back-rewired, and square-input-less shared
    RMSNorm chains re-resolve to None (the recognizer then skips them
    silently, graph untouched); a chain whose base operands were rewired
    to a replacement node re-resolves with exactly those feeds replaced."""
    from markat.structure.specializer import (
        _reresolve_rmsnorm_chain,
        _try_rewrite_decomposed_rmsnorm_impl,
    )

    torch.manual_seed(1365)
    _model, _x, _gm, chain = _fresh_rms_chain()
    assert _reresolve_rmsnorm_chain(chain) is chain

    erased_gm, erased = _fresh_rms_chain()[2:]
    erased.inv_node._erased = True
    assert _reresolve_rmsnorm_chain(erased) is None
    targets_before = [str(node.target) for node in erased_gm.graph.nodes]
    events, declines, rewrote = _try_rewrite_decomposed_rmsnorm_impl(
        erased_gm, {}, chains=[erased]
    )
    assert events == [] and declines == [] and rewrote == set()
    assert [str(node.target) for node in erased_gm.graph.nodes] == targets_before

    _m, _x, _g, no_base = _fresh_rms_chain()
    no_base.mulback_node.args = (no_base.effective_inv, no_base.effective_inv)
    assert _reresolve_rmsnorm_chain(no_base) is None

    _m, _x, _g, no_square = _fresh_rms_chain()
    no_square.square_node.args = (2,)
    assert _reresolve_rmsnorm_chain(no_square) is None

    _m, _x, rewired_gm, rewired = _fresh_rms_chain()
    placeholder = next(node for node in rewired_gm.graph.nodes if node.op == "placeholder")
    rewired.mulback_node.args = tuple(
        placeholder if arg is rewired.base_operand else arg for arg in rewired.mulback_node.args
    )
    rewired.square_node.args = (placeholder,)
    resolved = _reresolve_rmsnorm_chain(rewired)
    assert resolved is not None and resolved is not rewired
    assert resolved.base_operand is placeholder
    assert resolved.square_base_operand is placeholder
    assert resolved.base_core is placeholder
    assert resolved.mulback_node is rewired.mulback_node
    assert resolved.mean_node is rewired.mean_node


def test_standalone_eager_and_rmsnorm_wrappers_rewrite() -> None:
    """MKT-1360: the standalone (non-shared) eager/RMSNorm wrapper
    entrypoints rewrite exactly like their impl counterparts -- one SDPA /
    fused rms_norm event, no declines, outputs preserved."""
    from markat.structure.specializer import (
        _try_rewrite_decomposed_rmsnorm,
        _try_rewrite_eager_attention_to_sdpa,
    )

    torch.manual_seed(1366)
    model, inputs, gm, _chain = _fresh_eager_chain()
    events, declines = _try_rewrite_eager_attention_to_sdpa(gm, {})
    assert [event.rule_name for event in events] == [EAGER_SDPA_RULE]
    assert declines == []
    assert len(_sdpa_nodes(gm)) == 1
    with torch.no_grad():
        assert _sqnr_db(model(*inputs), gm(*inputs)) >= _SDPA_FP32_SQNR_PIN_DB

    rms_model, x, rms_gm, _rms_chain = _fresh_rms_chain()
    events, declines = _try_rewrite_decomposed_rmsnorm(rms_gm, {})
    assert [event.rule_name for event in events] == [RMSNORM_REWRITE_RULE]
    assert declines == []
    fused = _fused_rmsnorm_nodes(rms_gm)
    assert len(fused) == 1 and fused[0].args[3] == 1e-6
    with torch.no_grad():
        assert torch.equal(rms_model(x), rms_gm(x))
