"""MKT-1320 slice 1: diagnostics for eager-attention / decomposed-RMSNorm / RoPE idioms.

The specializer recognizes ``nn.MultiheadAttention``, functional SDPA, and the
decomposed ``baddbmm -> softmax -> bmm`` spelling. Eager HF-style attention
(GQA kv-expand -> fp32 matmuls -> ``where(mask)`` -> softmax), hand-decomposed
RMSNorm (pow/mean/rsqrt chains), and rotate-half RoPE (cat form and paired
slice writes) match none of those, so ``simplify`` used to report zero
structural events on graphs full of them. These tests pin the slice-1
contract: exactly one recorded diagnostic event per idiom present, with the
occurrence count in its description, and zero graph change.
"""

from __future__ import annotations

import math
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

import markat
from markat.config import AlgebraicConfig, QuantizationConfig, SimplificationConfig, StructuralConfig
from markat.structure.specializer import _diagnose_unlowered_idioms

EAGER_RULE = "eager_attention_idiom_unlowered"
RMSNORM_RULE = "rmsnorm_decomposed_idiom_unlowered"
ROPE_RULE = "rope_rotate_half_idiom_unlowered"
DIAGNOSTIC_RULES = (EAGER_RULE, RMSNORM_RULE, ROPE_RULE)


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


def test_decomposed_rmsnorm_pow_rsqrt_emits_diagnostic() -> None:
    torch.manual_seed(1323)
    model = _DecomposedRMSNorm().eval()
    x = torch.randn(2, 8, 16)
    gm, report = markat.simplify(model, example_inputs=(x,), config=_struct_only_config())
    events = _by_rule(report, RMSNORM_RULE)
    assert len(events) == 1
    assert "1 decomposed RMSNorm occurrence(s)" in events[0].description
    with torch.no_grad():
        assert torch.allclose(model(x), gm(x), atol=1e-6)


def test_decomposed_rmsnorm_inv_sqrt_spelling_emits_diagnostic() -> None:
    """The (x*x) -> mean -> sqrt -> 1/sqrt spelling, auto and export frontends."""
    torch.manual_seed(1324)
    model = _DecomposedRMSNormInvSqrt().eval()
    x = torch.randn(2, 8, 16)
    for frontend in ("auto", "export"):
        _, report = markat.simplify(model, example_inputs=(x,), config=_struct_only_config(frontend))
        events = _by_rule(report, RMSNORM_RULE)
        assert len(events) == 1, frontend
        assert "1 decomposed RMSNorm occurrence(s)" in events[0].description


def test_decomposed_rmsnorm_positive_mean_dim_emits_diagnostic() -> None:
    torch.manual_seed(1331)
    model = _DecomposedRMSNormPositiveDim().eval()
    x = torch.randn(2, 8, 16)
    _, report = markat.simplify(model, example_inputs=(x,), config=_struct_only_config())
    assert len(_by_rule(report, RMSNORM_RULE)) == 1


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
    """Boundary: mean-centered decomposed LayerNorm is a different idiom."""
    model = _ManualLayerNorm().eval()
    x = torch.randn(2, 8, 16)
    gm, report = markat.simplify(model, example_inputs=(x,), config=_struct_only_config())
    assert _by_rule(report, RMSNORM_RULE) == []
    with torch.no_grad():
        assert torch.allclose(model(x), gm(x), atol=1e-6)


def test_rmsnorm_chain_without_multiply_back_is_not_diagnosed() -> None:
    """Boundary: rsqrt(mean(pow)) alone, never multiplied by the input, is incomplete."""
    model = _RMSNormChainNoMultiplyBack().eval()
    x = torch.randn(2, 8, 16)
    _, report = markat.simplify(model, example_inputs=(x,), config=_struct_only_config())
    assert _by_rule(report, RMSNORM_RULE) == []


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


def test_rope_paired_slice_writes_emit_diagnostic() -> None:
    torch.manual_seed(1326)
    model = _RoPESliceWrites().eval()
    x = torch.randn(2, 4, 8, 16)
    cos = torch.randn_like(x)
    sin = torch.randn_like(x)
    gm, report = markat.simplify(
        model, example_inputs=(x, cos, sin), config=_struct_only_config(frontend="export")
    )
    events = _by_rule(report, ROPE_RULE)
    assert len(events) == 1
    assert "1 RoPE occurrence(s)" in events[0].description
    assert "1 paired slice-write" in events[0].description
    with torch.no_grad():
        assert torch.allclose(model(x, cos, sin), gm(x, cos, sin), atol=1e-6)


def test_rope_interleaved_slice_writes_emit_diagnostic() -> None:
    torch.manual_seed(1327)
    model = _RoPEInterleavedSliceWrites().eval()
    x = torch.randn(2, 4, 8, 16)
    cos = torch.randn_like(x)
    sin = torch.randn_like(x)
    _, report = markat.simplify(
        model, example_inputs=(x, cos, sin), config=_struct_only_config(frontend="export")
    )
    events = _by_rule(report, ROPE_RULE)
    assert len(events) == 1
    assert "1 RoPE occurrence(s)" in events[0].description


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
    torch.manual_seed(1328)
    model = _EagerBlock().eval()
    x = torch.randn(2, 8, 16)
    mask = torch.rand(2, 1, 8, 8) > 0.5
    cos = torch.randn(2, 1, 8, 16)
    sin = torch.randn_like(cos)
    inputs = (x, mask, cos, sin)
    gm, report = markat.simplify(model, example_inputs=inputs, config=_struct_only_config())
    assert len(_diagnostics(report)) == 3
    for rule in DIAGNOSTIC_RULES:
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
