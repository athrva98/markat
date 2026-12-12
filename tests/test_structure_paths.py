"""Tests for attention mask analysis, MHA/SDPA specialization variants, and ATen attention."""

from __future__ import annotations

import math

import pytest
import torch
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F

import markat
from markat.config import AlgebraicConfig, QuantizationConfig, SimplificationConfig, StructuralConfig
from markat.structure.mask_analyzer import (
    MaskKind,
    _choose_tile_size,
    analyze_attention_mask,
    normalize_to_keep_bool_and_additive,
)
from markat.structure.ops import BlockSparseSDPAFunction, DecomposedFastAttention
from markat.structure.specializer import _try_specialize_functional_sdpa


def _struct_config(block: int = 16, min_sparsity: float = 0.25) -> SimplificationConfig:
    return SimplificationConfig(
        algebraic=AlgebraicConfig(enabled=False),
        structural=StructuralConfig(
            enabled=True,
            block_size_q=block,
            block_size_kv=block,
            min_block_sparsity=min_sparsity,
        ),
        quantization=QuantizationConfig(enabled=False),
    )


def _rewrite_names(report: markat.SimplificationReport) -> list[str]:
    return [event.rule_name for event in report.rewrites]


def _sdpa_node(gm: fx.GraphModule) -> fx.Node:
    return next(
        n
        for n in gm.graph.nodes
        if n.op == "call_function" and n.target is F.scaled_dot_product_attention
    )


def _sdpa_arg(node: fx.Node, name: str, index: int):
    """Effective SDPA argument whether the node carries it positionally or by keyword."""
    if name in node.kwargs:
        return node.kwargs[name]
    if len(node.args) > index:
        return node.args[index]
    return None


def _direct_sdpa_gm(sdpa_args, sdpa_kwargs=None, *, with_scale_input: bool = False):
    """Hand-built FX graph whose SDPA call takes placeholder names as string operands."""
    root = nn.Module()
    graph = fx.Graph()
    placeholders = {name: graph.placeholder(name) for name in ("q", "k", "v", "m")}
    if with_scale_input:
        placeholders["scale"] = graph.placeholder("scale")

    def _resolve(value):
        return placeholders[value] if isinstance(value, str) and value in placeholders else value

    node = graph.call_function(
        F.scaled_dot_product_attention,
        tuple(_resolve(arg) for arg in sdpa_args),
        {name: _resolve(value) for name, value in (sdpa_kwargs or {}).items()},
    )
    graph.output(node)
    return fx.GraphModule(root, graph), node


# ---------------------------------------------------------------------------
# Mask analysis
# ---------------------------------------------------------------------------


def test_mask_conventions_and_bias_detection() -> None:
    keep = torch.tensor([[True, False], [True, True]])
    keep_mha, additive_mha, soft_mha = normalize_to_keep_bool_and_additive(keep, source="mha")
    assert not soft_mha
    assert not bool(keep_mha[0, 0])  # MHA bool semantics: True == masked out
    assert additive_mha[0, 0] == float("-inf")
    assert bool(keep_mha[0, 1])

    keep_sdpa, _, _ = normalize_to_keep_bool_and_additive(keep, source="sdpa")
    assert bool(keep_sdpa[0, 0])  # SDPA bool semantics: True == keep
    assert not bool(keep_sdpa[0, 1])

    biased = torch.tensor([[0.0, 0.5], [0.0, 0.0]])
    _, _, has_soft_bias = normalize_to_keep_bool_and_additive(biased, source="sdpa")
    assert has_soft_bias

    zeros = torch.zeros(4, 4)
    _, _, no_bias = normalize_to_keep_bool_and_additive(zeros, source="sdpa")
    assert not no_bias


def test_mask_batch_and_head_reduction() -> None:
    uniform = torch.zeros(1, 3, 8, 8)
    keep, _, _ = normalize_to_keep_bool_and_additive(uniform, source="sdpa")
    assert keep.shape == (8, 8)

    repeated = torch.zeros(4, 8, 8)
    keep, _, _ = normalize_to_keep_bool_and_additive(repeated, source="sdpa")
    assert keep.shape == (8, 8)

    varying = torch.zeros(2, 8, 8)
    varying[1].fill_(1.0)
    with pytest.raises(ValueError, match="varying"):
        normalize_to_keep_bool_and_additive(varying, source="sdpa")

    with pytest.raises(ValueError, match="2D reducible"):
        normalize_to_keep_bool_and_additive(torch.zeros(8), source="sdpa")


def test_choose_tile_size_branches() -> None:
    assert _choose_tile_size(16, 32) == 8
    assert _choose_tile_size(5, 32) == 5
    assert _choose_tile_size(64, 32) == 32
    assert _choose_tile_size(100, 32) == 32
    assert _choose_tile_size(80, 32) == 16
    assert _choose_tile_size(192, 32) == 32


def test_analyze_unmasked_causal_and_dense_masks() -> None:
    unmasked = analyze_attention_mask(torch.zeros(32, 32), source="sdpa")
    assert unmasked.kind == MaskKind.UNMASKED
    assert unmasked.is_pure_full_blocks

    causal = torch.triu(torch.full((32, 32), float("-inf")), diagonal=1)
    analysis = analyze_attention_mask(causal, source="sdpa")
    assert analysis.kind == MaskKind.CAUSAL
    assert analysis.block_sparsity > 0.0

    # A single masked element leaves every tile active -> dense masked.
    nearly_dense = torch.zeros(32, 32)
    nearly_dense[0, 31] = float("-inf")
    dense = analyze_attention_mask(nearly_dense, source="sdpa")
    assert dense.kind == MaskKind.DENSE_MASKED
    assert dense.block_sparsity == 0.0

    all_masked = torch.full((32, 32), float("-inf"))
    empty = analyze_attention_mask(all_masked, source="sdpa")
    assert empty.kind == MaskKind.DENSE_MASKED
    assert empty.block_sparsity == 1.0


def test_analyze_padded_block_sparse_mask() -> None:
    seq = 70
    idx = torch.arange(seq) // 32
    keep = idx.unsqueeze(1) == idx.unsqueeze(0)
    analysis = analyze_attention_mask(keep, source="sdpa", block_size_q=32, block_size_kv=32)
    assert analysis.kind == MaskKind.BLOCK_SPARSE
    assert analysis.block_q == 32 and analysis.block_kv == 32
    assert analysis.is_pure_full_blocks is False  # padding prevents the pure-block fast path
    assert analysis.local_additive_mask is not None
    assert analysis.active_counts is not None and analysis.active_counts.tolist() == [1, 1, 1]


def test_analyze_soft_biased_block_sparse_mask() -> None:
    seq = 64
    idx = torch.arange(seq) // 16
    keep = idx.unsqueeze(1) == idx.unsqueeze(0)
    bias = torch.arange(seq, dtype=torch.float32).unsqueeze(1) * 0.01
    mask = torch.where(keep, bias, torch.full((seq, seq), float("-inf")))
    analysis = analyze_attention_mask(mask, source="sdpa", block_size_q=16, block_size_kv=16)
    assert analysis.kind == MaskKind.BLOCK_SPARSE
    assert analysis.is_pure_full_blocks is False
    assert analysis.local_additive_mask is not None
    assert analysis.local_additive_mask.shape == (1, 1, 4, 16, 16)


def test_analyze_mask_with_empty_query_block() -> None:
    seq = 48
    idx = torch.arange(seq) // 16
    keep = idx.unsqueeze(1) == idx.unsqueeze(0)
    keep[16:32, :] = False  # second query tile attends nowhere
    analysis = analyze_attention_mask(keep, source="sdpa", block_size_q=16, block_size_kv=16)
    assert analysis.kind == MaskKind.BLOCK_SPARSE
    assert analysis.active_counts is not None
    assert analysis.active_counts.tolist() == [1, 0, 1]
    assert analysis.local_additive_mask is not None


# ---------------------------------------------------------------------------
# MHA specialization variants
# ---------------------------------------------------------------------------


def test_unmasked_mha_without_bias_uses_fast_sdpa() -> None:
    torch.manual_seed(80)

    class M(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.mha = nn.MultiheadAttention(64, 4, batch_first=True, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out, _ = self.mha(x, x, x, need_weights=False)
            return out

    model = M().eval()
    x = torch.randn(2, 16, 64)
    gm, report = markat.simplify(model, example_inputs=x, config=_struct_config())
    assert "mha_to_fast_sdpa" in _rewrite_names(report)
    assert any(isinstance(mod, DecomposedFastAttention) for mod in gm.modules())
    with torch.no_grad():
        assert torch.allclose(model(x), gm(x), atol=1e-5)


def test_mha_with_separate_qkv_projections() -> None:
    torch.manual_seed(81)

    class M(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.mha = nn.MultiheadAttention(64, 4, kdim=48, vdim=48, batch_first=True)

        def forward(
            self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
        ) -> torch.Tensor:
            out, _ = self.mha(q, k, v, need_weights=False)
            return out

    model = M().eval()
    q = torch.randn(2, 16, 64)
    k = torch.randn(2, 16, 48)
    v = torch.randn(2, 16, 48)
    gm, report = markat.simplify(model, example_inputs=(q, k, v), config=_struct_config())
    assert "mha_to_fast_sdpa" in _rewrite_names(report)
    assert any(isinstance(mod, DecomposedFastAttention) for mod in gm.modules())
    with torch.no_grad():
        assert torch.allclose(model(q, k, v), gm(q, k, v), atol=1e-5)


def test_mha_skips_unsupported_variants() -> None:
    torch.manual_seed(82)

    class Weighted(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.mha = nn.MultiheadAttention(32, 4, batch_first=True)

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            out, weights = self.mha(x, x, x, need_weights=True)
            return out, weights

    class Padded(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.mha = nn.MultiheadAttention(32, 4, batch_first=True)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out, _ = self.mha(
                x,
                x,
                x,
                key_padding_mask=torch.zeros(x.shape[0], x.shape[1], dtype=torch.bool),
                need_weights=False,
            )
            return out

    class ZeroAttn(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.mha = nn.MultiheadAttention(32, 4, batch_first=True, add_zero_attn=True)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out, _ = self.mha(x, x, x, need_weights=False)
            return out

    x = torch.randn(2, 8, 32)
    for model in (Weighted(), Padded(), ZeroAttn()):
        # MKT-1307 F1: Padded's positional ``torch.zeros`` defeats symbolic
        # tracing, so only that variant takes the (warned) export fallback.
        if isinstance(model, Padded):
            with pytest.warns(RuntimeWarning, match="falling back to torch.export"):
                gm, report = markat.simplify(
                    model.eval(), example_inputs=x, config=_struct_config()
                )
        else:
            gm, report = markat.simplify(
                model.eval(), example_inputs=x, config=_struct_config()
            )
        assert not any(isinstance(mod, DecomposedFastAttention) for mod in gm.modules())
        assert not any(isinstance(mod, markat.BlockSparseAttention) for mod in gm.modules())


# ---------------------------------------------------------------------------
# Functional SDPA specialization
# ---------------------------------------------------------------------------


def test_functional_sdpa_causal_mask_rewrite() -> None:
    torch.manual_seed(83)
    seq = 32

    class M(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer(
                "mask", torch.triu(torch.full((seq, seq), float("-inf")), diagonal=1)
            )

        def forward(
            self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
        ) -> torch.Tensor:
            return F.scaled_dot_product_attention(q, k, v, attn_mask=self.mask)

    model = M().eval()
    q = torch.randn(2, 4, seq, 16)
    gm, report = markat.simplify(model, example_inputs=(q, q, q), config=_struct_config())
    assert "sdpa_mask_to_causal" in _rewrite_names(report)
    assert "mask" not in dict(gm.named_buffers())
    with torch.no_grad():
        assert torch.allclose(model(q, q, q), gm(q, q, q), atol=1e-5)


def test_functional_sdpa_unmasked_tensor_is_elided() -> None:
    torch.manual_seed(84)
    seq = 32

    class M(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("mask", torch.zeros(seq, seq))

        def forward(
            self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
        ) -> torch.Tensor:
            return F.scaled_dot_product_attention(q, k, v, attn_mask=self.mask)

    model = M().eval()
    q = torch.randn(2, 4, seq, 16)
    gm, report = markat.simplify(model, example_inputs=(q, q, q), config=_struct_config())
    assert "sdpa_remove_unmasked_tensor" in _rewrite_names(report)
    assert "mask" not in dict(gm.named_buffers())
    with torch.no_grad():
        assert torch.allclose(model(q, q, q), gm(q, q, q), atol=1e-5)


def test_functional_sdpa_unmasked_mask_preserves_is_causal_kwarg() -> None:
    """MKT-1305: an all-true mask is a no-op, but a sibling ``is_causal=True`` is not."""
    torch.manual_seed(186)
    seq = 16

    class M(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("mask", torch.ones(seq, seq, dtype=torch.bool))

        def forward(
            self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
        ) -> torch.Tensor:
            return F.scaled_dot_product_attention(q, k, v, attn_mask=self.mask, is_causal=True)

    model = M().eval()
    q = torch.randn(2, 4, seq, 16)
    gm, report = markat.simplify(model, example_inputs=(q, q, q), config=_struct_config())
    assert "sdpa_remove_unmasked_tensor" in _rewrite_names(report)
    assert "mask" not in dict(gm.named_buffers())
    assert _sdpa_arg(_sdpa_node(gm), "is_causal", 5) is True
    with torch.no_grad():
        assert torch.allclose(model(q, q, q), gm(q, q, q), atol=1e-5)


def test_functional_sdpa_unmasked_mask_preserves_false_scale_and_dropout_kwargs() -> None:
    """Explicit ``is_causal=False`` and sibling kwargs survive unmasked-mask removal verbatim."""
    torch.manual_seed(187)
    seq = 16

    class M(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("mask", torch.zeros(seq, seq))

        def forward(
            self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
        ) -> torch.Tensor:
            return F.scaled_dot_product_attention(
                q, k, v, attn_mask=self.mask, is_causal=False, scale=0.5, dropout_p=0.0
            )

    model = M().eval()
    q = torch.randn(2, 4, seq, 16)
    gm, report = markat.simplify(model, example_inputs=(q, q, q), config=_struct_config())
    assert "sdpa_remove_unmasked_tensor" in _rewrite_names(report)
    node = _sdpa_node(gm)
    assert _sdpa_arg(node, "is_causal", 5) is False
    assert _sdpa_arg(node, "scale", 6) == 0.5
    assert _sdpa_arg(node, "dropout_p", 4) == 0.0
    with torch.no_grad():
        assert torch.allclose(model(q, q, q), gm(q, q, q), atol=1e-5)


def test_functional_sdpa_unmasked_mask_preserves_enable_gqa() -> None:
    """``enable_gqa=True`` (fewer KV heads than query heads) survives mask removal."""
    torch.manual_seed(188)
    seq = 16

    class M(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("mask", torch.ones(seq, seq, dtype=torch.bool))

        def forward(
            self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
        ) -> torch.Tensor:
            return F.scaled_dot_product_attention(q, k, v, attn_mask=self.mask, enable_gqa=True)

    model = M().eval()
    q = torch.randn(2, 4, seq, 16)
    k = torch.randn(2, 2, seq, 16)
    gm, report = markat.simplify(model, example_inputs=(q, k, k), config=_struct_config())
    assert "sdpa_remove_unmasked_tensor" in _rewrite_names(report)
    assert _sdpa_arg(_sdpa_node(gm), "enable_gqa", 7) is True
    with torch.no_grad():
        assert torch.allclose(model(q, k, k), gm(q, k, k), atol=1e-5)


def test_functional_sdpa_positional_is_causal_preserved_when_unmasked_mask_removed() -> None:
    """Positional SDPA args ``(..., attn_mask, dropout_p, is_causal)`` keep index 5 verbatim."""
    torch.manual_seed(189)
    seq = 8
    mask = torch.ones(seq, seq, dtype=torch.bool)
    for is_causal in (True, False):
        gm, sdpa = _direct_sdpa_gm(("q", "k", "v", "m", 0.0, is_causal))
        events = _try_specialize_functional_sdpa(
            gm, _struct_config().structural, {sdpa.name: mask}, {}
        )
        assert [event.rule_name for event in events] == ["sdpa_remove_unmasked_tensor"]
        node = _sdpa_node(gm)
        assert _sdpa_arg(node, "is_causal", 5) is is_causal
        assert _sdpa_arg(node, "dropout_p", 4) == 0.0
        gm.graph.lint()
        gm.recompile()
        q, k, v = torch.randn(1, 2, seq, 8), torch.randn(1, 2, seq, 8), torch.randn(1, 2, seq, 8)
        expected = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=is_causal)
        with torch.no_grad():
            assert torch.allclose(gm(q, k, v, mask), expected, atol=1e-5)


def test_functional_sdpa_causal_mask_rewrite_preserves_scale() -> None:
    """The causal-mask rebuild also keeps a sibling ``scale`` instead of reverting to the default."""
    torch.manual_seed(190)
    seq = 32

    class M(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer(
                "mask", torch.triu(torch.full((seq, seq), float("-inf")), diagonal=1)
            )

        def forward(
            self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
        ) -> torch.Tensor:
            return F.scaled_dot_product_attention(q, k, v, attn_mask=self.mask, scale=0.5)

    model = M().eval()
    q = torch.randn(2, 4, seq, 16)
    gm, report = markat.simplify(model, example_inputs=(q, q, q), config=_struct_config())
    assert "sdpa_mask_to_causal" in _rewrite_names(report)
    node = _sdpa_node(gm)
    assert _sdpa_arg(node, "is_causal", 5) is True
    assert _sdpa_arg(node, "scale", 6) == 0.5
    with torch.no_grad():
        assert torch.allclose(model(q, q, q), gm(q, q, q), atol=1e-5)


def test_functional_sdpa_block_sparse_rewrite_preserves_only_representable_args() -> None:
    """Block-sparse lowering keeps a static ``scale`` and refuses args it cannot represent."""
    torch.manual_seed(191)
    seq = 32
    idx = torch.arange(seq) // 8
    keep = idx.unsqueeze(1) == idx.unsqueeze(0)
    mask = torch.where(keep, torch.zeros(seq, seq), torch.full((seq, seq), float("-inf")))
    config = _struct_config().structural

    # A static scale is representable: it is baked into the replacement module.
    gm, sdpa = _direct_sdpa_gm(("q", "k", "v", "m"), {"scale": 0.5})
    events = _try_specialize_functional_sdpa(gm, config, {sdpa.name: mask}, {})
    assert [event.rule_name for event in events] == ["sdpa_to_block_sparse"]
    (bs_mod,) = [mod for mod in gm.modules() if isinstance(mod, BlockSparseSDPAFunction)]
    assert bs_mod.scale == 0.5
    gm.graph.lint()
    gm.recompile()
    q, k, v = torch.randn(1, 2, seq, 8), torch.randn(1, 2, seq, 8), torch.randn(1, 2, seq, 8)
    expected = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=0.5)
    with torch.no_grad():
        assert torch.allclose(gm(q, k, v, mask), expected, atol=1e-5)

    # is_causal / dropout / GQA / dynamic scale cannot be represented by the
    # block-sparse module, so the original SDPA node must be left untouched.
    unrepresentable = [
        (("q", "k", "v", "m"), {"is_causal": True}, False),
        (("q", "k", "v", "m"), {"dropout_p": 0.25}, False),
        (("q", "k", "v", "m"), {"enable_gqa": True}, False),
        (("q", "k", "v", "m"), {"scale": "scale"}, True),
    ]
    for sdpa_args, sdpa_kwargs, with_scale_input in unrepresentable:
        gm, sdpa = _direct_sdpa_gm(
            sdpa_args, sdpa_kwargs, with_scale_input=with_scale_input
        )
        assert _try_specialize_functional_sdpa(gm, config, {sdpa.name: mask}, {}) == []
        assert _sdpa_node(gm) is sdpa


# ---------------------------------------------------------------------------
# Decomposed ATen baddbmm attention
# ---------------------------------------------------------------------------


def test_decomposed_baddbmm_attention_becomes_block_sparse() -> None:
    torch.manual_seed(85)
    batch, heads, seq, head_dim = 2, 4, 32, 8
    block = 8
    idx = torch.arange(seq) // block
    keep = idx.unsqueeze(1) == idx.unsqueeze(0)
    additive = torch.where(
        keep, torch.zeros(seq, seq), torch.full((seq, seq), float("-inf"))
    )

    class AtenAttention(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("mask", additive.repeat(batch * heads, 1, 1))
            self.scale = 1.0 / math.sqrt(head_dim)

        def forward(
            self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
        ) -> torch.Tensor:
            qf = (q * self.scale).reshape(batch * heads, seq, head_dim)
            kf = k.reshape(batch * heads, seq, head_dim)
            vf = v.reshape(batch * heads, seq, head_dim)
            scores = torch.baddbmm(self.mask, qf, torch.transpose(kf, -2, -1))
            attn = torch.softmax(scores, -1)
            return torch.bmm(attn, vf).reshape(batch, heads, seq, head_dim)

    model = AtenAttention().eval()
    q = torch.randn(batch, heads, seq, head_dim)
    k = torch.randn(batch, heads, seq, head_dim)
    v = torch.randn(batch, heads, seq, head_dim)
    gm, report = markat.simplify(
        model, example_inputs=(q, k, v), config=_struct_config(block=block)
    )
    assert "aten_baddbmm_to_block_sparse_sdpa" in _rewrite_names(report)
    assert any(isinstance(mod, BlockSparseSDPAFunction) for mod in gm.modules())
    with torch.no_grad():
        assert torch.allclose(model(q, k, v), gm(q, k, v), atol=1e-5)
