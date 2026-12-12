"""MKT-1320 slice 1 diagnostics + MKT-1325 slice 2a decomposed-RMSNorm recognizer
+ MKT-1329 slice 2b RoPE slice-write recognizer.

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
    """Rotate-half via chunk instead of slices: not a slice-1 form (later slice)."""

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


def test_eager_gqa_attention_emits_one_diagnostic_with_count() -> None:
    torch.manual_seed(1320)
    model = _EagerGQAAttention().eval()
    inputs = _attn_inputs()
    gm, report = markat.simplify(model, example_inputs=inputs, config=_struct_only_config())
    events = _by_rule(report, EAGER_RULE)
    assert len(events) == 1
    assert "1 eager-attention occurrence(s)" in events[0].description
    # Zero graph change: outputs identical and the eager chain is still present.
    with torch.no_grad():
        assert torch.allclose(model(*inputs), gm(*inputs), atol=1e-6)
    lowered = {"DecomposedFastAttention", "BlockSparseAttention", "BlockSparseSDPAFunction"}
    assert not any(type(mod).__name__ in lowered for mod in gm.modules())
    assert any("softmax" in str(node.target) for node in gm.graph.nodes)


def test_eager_gqa_attention_export_frontend_emits_diagnostic() -> None:
    """The aten (torch.export) spelling of the same idiom is diagnosed too."""
    torch.manual_seed(1321)
    model = _EagerGQAAttention().eval()
    inputs = _attn_inputs()
    _, report = markat.simplify(model, example_inputs=inputs, config=_struct_only_config(frontend="export"))
    events = _by_rule(report, EAGER_RULE)
    assert len(events) == 1
    assert "1 eager-attention occurrence(s)" in events[0].description


def test_eager_gqa_attention_count_two_occurrences() -> None:
    torch.manual_seed(1322)

    class _TwoBranches(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.attn = _EagerGQAAttention()

        def forward(self, q, k, v, mask):
            return self.attn(q, k, v, mask) + self.attn(q, k, v, mask)

    model = _TwoBranches().eval()
    _, report = markat.simplify(model, example_inputs=_attn_inputs(), config=_struct_only_config())
    events = _by_rule(report, EAGER_RULE)
    assert len(events) == 1
    assert "2 eager-attention occurrence(s)" in events[0].description


def test_eager_gqa_additive_mask_permute_variant_emits_diagnostic() -> None:
    """Additive mask + permute-K + direct softmax->matmul spelling is the same idiom."""
    torch.manual_seed(1330)
    model = _EagerGQAAdditivePermute().eval()
    q, k, v, _mask = _attn_inputs()
    raw_mask = torch.rand(2, 1, 8, 8) > 0.5
    additive = torch.where(raw_mask, torch.zeros(2, 1, 8, 8), torch.full((2, 1, 8, 8), float("-inf")))
    inputs = (q, k, v, additive)
    gm, report = markat.simplify(model, example_inputs=inputs, config=_struct_only_config())
    events = _by_rule(report, EAGER_RULE)
    assert len(events) == 1
    assert "1 eager-attention occurrence(s)" in events[0].description
    with torch.no_grad():
        assert torch.allclose(model(*inputs), gm(*inputs), atol=1e-6)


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


def test_fused_rmsnorm_graph_exports_through_hoisted_bundle(tmp_path) -> None:
    """MKT-1333: ``export_hoisted_bundle`` survives fused RMSNorm step graphs.

    The bundle path is what died on the real model (68 recognizer sites):
    scene/step graphs go through ``export_onnx``, which on torch 2.11
    captured the fused op into an ExportedProgram the dynamo exporter then
    refused below opset 23. Both the post-recognizer ``F.rms_norm`` spelling
    and a literal ``aten._fused_rms_norm`` spelling must export, with ORT
    rollout parity against the torch rollout.
    """
    import torch.fx as fx

    from markat.exporter.onnx_export import export_hoisted_bundle
    from markat.robotics.loop_hoister import HoistedDiffusionRollout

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


def test_rope_chunk_spelling_is_not_diagnosed() -> None:
    """Boundary: chunk-based rotate-half is not among the slice-1 slice/cat forms."""
    model = _RoPEChunkCat().eval()
    x = torch.randn(2, 4, 8, 16)
    cos = torch.randn_like(x)
    sin = torch.randn_like(x)
    _, report = markat.simplify(model, example_inputs=(x, cos, sin), config=_struct_only_config())
    assert _by_rule(report, ROPE_RULE) == []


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
    """Slice 2a: the RMSNorm half of the combined block is now lowered (rewrite
    event, diagnostic silent for it); eager attention and RoPE remain diagnosed."""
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
    assert len(_diagnostics(report)) == 2
    for rule in (EAGER_RULE, ROPE_RULE):
        assert len(_by_rule(report, rule)) == 1, rule
    with torch.no_grad():
        assert torch.allclose(model(*inputs), gm(*inputs), atol=1e-6)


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


def test_diagnostics_also_fire_under_default_config() -> None:
    """The full default pipeline reports the idiom diagnostics before e-graph work."""
    torch.manual_seed(1329)
    model = _EagerGQAAttention().eval()
    inputs = _attn_inputs()
    gm, report = markat.simplify(model, example_inputs=inputs)
    assert len(_by_rule(report, EAGER_RULE)) == 1
    with torch.no_grad():
        assert torch.allclose(model(*inputs), gm(*inputs), atol=1e-5)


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
