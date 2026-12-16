# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Optimization-corpus model builders (MKT-206).

Every builder constructs a randomly initialized ``nn.Module`` standing in for a
model family the compiler claims to serve. Builders are deliberately small
(channels in the 8-64 range) so the whole corpus can gate every CI run, but
each one carries the *structure* its real counterpart needs to trigger the
pinned passes: Conv/BN pairs for folding, repeated module stacks for block
templates, ``cat``-``matmul`` spellings for the horizontal rules, tick-invariant
scene conditioning for loop hoisting, and so on.

A builder never trains and never downloads: the runner seeds the global RNG
before each construction, so two runs of the same entry build identical
weights. All randomness is therefore a function of the entry's seed.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.export import Dim

from markat.config import SimplificationConfig


# ---------------------------------------------------------------------------
# Per-entry configuration kinds
# ---------------------------------------------------------------------------


def fp32_config() -> SimplificationConfig:
    """Golden-suite setting: no quantization, no weight-value structure passes.

    Block-diagonal and low-rank SVD detection depend on weight *values*, so
    random zero-initialized heads can trigger degenerate structure detection;
    the corpus pins architecture-driven passes. MHA/SDPA specialization and the
    e-graph phase stay enabled because the corpus pins their events.
    """
    from markat.config import QuantizationConfig, StructuralConfig

    return SimplificationConfig(
        quantization=QuantizationConfig(enabled=False),
        structural=StructuralConfig(
            enabled=True,
            enable_block_diagonal_linear=False,
            enable_low_rank_svd=False,
        ),
    )


def int8_orin_config(min_sqnr_db: float = 24.0) -> SimplificationConfig:
    """Static INT8 QDQ planning on the TensorRT Orin profile."""
    from markat.backends.profiles import TargetBackendProfile
    from markat.config import QuantizationConfig

    return SimplificationConfig(
        target_backend=TargetBackendProfile.tensorrt_orin(),
        quantization=QuantizationConfig(min_sqnr_db=min_sqnr_db),
    )


def smoothquant_orin_config(min_sqnr_db: float = 20.0) -> SimplificationConfig:
    """INT8 planning with SmoothQuant outlier migration on the Orin profile."""
    from markat.backends.profiles import TargetBackendProfile
    from markat.config import QuantizationConfig

    return SimplificationConfig(
        target_backend=TargetBackendProfile.tensorrt_orin(),
        quantization=QuantizationConfig(min_sqnr_db=min_sqnr_db, enable_smoothquant=True),
    )


def awq_orin_config(min_sqnr_db: float = 20.0) -> SimplificationConfig:
    """INT8 planning with grid-searched AWQ scaling (SmoothQuant off) on Orin.

    MKT-303 pin config: on the SmoothQuant-outlier fixture the searched scales
    are compared against the identical pipeline with AWQ disabled, isolating
    the scaling gain from the fixed-alpha migration.
    """
    from markat.backends.profiles import TargetBackendProfile
    from markat.config import QuantizationConfig

    return SimplificationConfig(
        target_backend=TargetBackendProfile.tensorrt_orin(),
        quantization=QuantizationConfig(
            min_sqnr_db=min_sqnr_db, enable_smoothquant=False, enable_awq_scaling=True
        ),
    )


def rotations_fp32_config() -> SimplificationConfig:
    """MKT-301 rotation pre-pass on FP32 candidates (exact-invariance fixture).

    The e-graph stays off: its extraction can splice equivalent residual-add
    spellings the slice-1 matcher reports as skips, and this fixture pins the
    conjugation itself.
    """
    from markat.config import AlgebraicConfig, QuantScheme, QuantizationConfig

    return SimplificationConfig(
        algebraic=AlgebraicConfig(enable_egraph=False, enable_block_templates=False),
        quantization=QuantizationConfig(
            candidate_schemes=[QuantScheme.FP32], enable_residual_rotation=True
        ),
    )


def rotations_fwht_fp32_config() -> SimplificationConfig:
    """MKT-301 slice 2: FWHT counter-rotation insertion on FP32 candidates.

    Same shape as :func:`rotations_fp32_config` with the insertion flag on:
    the nonlinear-stream fixture's component is conjugated with measured,
    gate-approved ``(FWHT, FWHT)`` pairs instead of being skipped.
    """
    from markat.config import AlgebraicConfig, QuantScheme, QuantizationConfig

    return SimplificationConfig(
        algebraic=AlgebraicConfig(enable_egraph=False, enable_block_templates=False),
        quantization=QuantizationConfig(
            candidate_schemes=[QuantScheme.FP32],
            enable_residual_rotation=True,
            enable_residual_fwht_insertion=True,
        ),
    )


def gptq_config() -> SimplificationConfig:
    """MKT-302: INT8 weight-only planning with GPTQ Hessian compensation on."""
    from markat.config import QuantScheme, QuantizationConfig

    return SimplificationConfig(
        quantization=QuantizationConfig(
            candidate_schemes=[QuantScheme.FP32, QuantScheme.INT8_WEIGHT_ONLY],
            min_sqnr_db=15.0,
            enable_gptq=True,
        )
    )


def int8_orin_tight_config(min_sqnr_db: float = 33.0) -> SimplificationConfig:
    """INT8 planning under a tight SQNR budget: the knapsack cannot afford
    INT8 everywhere and must leave layers at higher precision."""
    return int8_orin_config(min_sqnr_db=min_sqnr_db)


# ---------------------------------------------------------------------------
# Family: vision CNNs
# ---------------------------------------------------------------------------


class _ResNetBasicBlock(nn.Module):
    def __init__(self, channels: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.downsample = (
            nn.Sequential(
                nn.Conv2d(channels, channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(channels),
            )
            if stride != 1
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.downsample(x)
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + identity)


class _ResNetLike(nn.Module):
    """A ResNet-18-shaped trunk: stem, two stacked basic blocks, head."""

    def __init__(self, channels: int = 16) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
        )
        self.blocks = nn.ModuleList(
            [_ResNetBasicBlock(channels), _ResNetBasicBlock(channels)]
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Linear(channels, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        for block in self.blocks:
            x = block(x)
        return self.head(self.pool(x).flatten(1))


class _MobileNetDWSE(nn.Module):
    """Depthwise-separable stem plus a squeeze-and-excite recalibration."""

    def __init__(self, channels: int = 16) -> None:
        super().__init__()
        self.pointwise = nn.Conv2d(3, channels, 1, bias=False)
        self.pointwise_bn = nn.BatchNorm2d(channels)
        self.depthwise = nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False)
        self.depthwise_bn = nn.BatchNorm2d(channels)
        # Squeeze-and-excite: global context -> channel gate.
        self.se_pool = nn.AdaptiveAvgPool2d(1)
        self.se_reduce = nn.Linear(channels, channels // 4)
        self.se_expand = nn.Linear(channels // 4, channels)
        self.head = nn.Linear(channels, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.pointwise_bn(self.pointwise(x)))
        x = F.relu(self.depthwise_bn(self.depthwise(x)))
        squeeze = self.se_pool(x).flatten(1)
        gate = torch.sigmoid(self.se_expand(F.relu(self.se_reduce(squeeze))))
        x = x * gate.unsqueeze(-1).unsqueeze(-1)
        return self.head(self.se_pool(x).flatten(1))


class _ConvNeXtLike(nn.Module):
    """ConvNeXt-shaped block: depthwise 7x7 -> LN -> pointwise Linear -> GELU.

    The LayerNorm feeds the pointwise ``nn.Linear`` directly, exactly the
    spelling the affine-absorption pass requires (``norm(LN(x)) = LN_raw(x) *
    gamma + beta`` absorbed into the Linear weights).
    """

    def __init__(self, channels: int = 16) -> None:
        super().__init__()
        self.stem = nn.Conv2d(3, channels, 3, padding=1)
        self.depthwise = nn.Conv2d(channels, channels, 7, padding=3, groups=channels)
        self.norm = nn.LayerNorm(channels)
        self.pointwise1 = nn.Linear(channels, channels * 2)
        self.pointwise2 = nn.Linear(channels * 2, channels)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Linear(channels, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        tokens = self.norm(self.depthwise(x).permute(0, 2, 3, 1))
        # The LayerNorm output feeds exactly one Linear consumer (the affine
        # absorption guard requires all-Linear consumers); the block output is
        # the pointwise projection, not a residual around `tokens`.
        tokens = self.pointwise2(F.gelu(self.pointwise1(tokens)))
        return self.head(self.pool(tokens.permute(0, 3, 1, 2)).flatten(1))


class _VGGLike(nn.Module):
    """A plain VGG-style Conv/BN/ReLU stack with one classifier Linear."""

    def __init__(self, channels: int = 16) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, channels, 3, padding=1),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
            nn.Conv2d(channels, channels * 2, 3, padding=1),
            nn.BatchNorm2d(channels * 2),
            nn.ReLU(),
            nn.Conv2d(channels * 2, channels * 2, 3, padding=1),
            nn.BatchNorm2d(channels * 2),
            nn.ReLU(),
            nn.Conv2d(channels * 2, channels * 2, 3, padding=1),
            nn.BatchNorm2d(channels * 2),
            nn.ReLU(),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(channels * 2, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.pool(self.features(x)).flatten(1))


class _UNetLike(nn.Module):
    """Contract/expand stem: Conv+BN down, ConvTranspose2d+BN up, fusion head."""

    def __init__(self, channels: int = 8) -> None:
        super().__init__()
        self.down_conv = nn.Conv2d(3, channels, 3, padding=1)
        self.down_bn = nn.BatchNorm2d(channels)
        self.bottleneck_pool = nn.AvgPool2d(2)
        self.up_conv = nn.ConvTranspose2d(
            channels, channels, 3, stride=2, padding=1, output_padding=1
        )
        self.up_bn = nn.BatchNorm2d(channels)
        self.fuse_conv = nn.Conv2d(channels * 2, channels, 3, padding=1)
        self.fuse_bn = nn.BatchNorm2d(channels)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Linear(channels, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skip = F.relu(self.down_bn(self.down_conv(x)))
        up = F.relu(self.up_bn(self.up_conv(self.bottleneck_pool(skip))))
        fused = F.relu(self.fuse_bn(self.fuse_conv(torch.cat([up, skip], dim=1))))
        return self.head(self.pool(fused).flatten(1))


# ---------------------------------------------------------------------------
# Family: ViT / attention stacks
# ---------------------------------------------------------------------------


class _ViTBlock(nn.Module):
    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim * 2)
        self.fc2 = nn.Linear(dim * 2, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        attended, _ = self.attn(h, h, h)
        x = x + attended
        x = x + self.fc2(F.gelu(self.fc1(self.norm2(x))))
        return x


class _ViTLike(nn.Module):
    """Patch-embed conv plus a repeated MHA/FFN transformer stack."""

    def __init__(self, dim: int = 32, heads: int = 4, blocks: int = 3, seq: int = 16) -> None:
        super().__init__()
        self.seq = seq
        self.patch = nn.Conv2d(3, dim, kernel_size=4, stride=4)
        self.pos = nn.Parameter(torch.zeros(1, seq, dim))
        self.blocks = nn.ModuleList([_ViTBlock(dim, heads) for _ in range(blocks)])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.patch(x).flatten(2).transpose(1, 2) + self.pos
        for block in self.blocks:
            tokens = block(tokens)
        return self.head(self.norm(tokens).mean(dim=1))


class _BERTBlock(nn.Module):
    """Explicit-QKV encoder block: LayerNorm -> Q/K/V Linears -> bmm attention -> GELU FFN."""

    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.ln1 = nn.LayerNorm(dim)
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.attn_scale = dim**-0.5
        self.out_proj = nn.Linear(dim, dim)
        self.ln2 = nn.LayerNorm(dim)
        self.ffn1 = nn.Linear(dim, dim * 2)
        self.ffn2 = nn.Linear(dim * 2, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.ln1(x)
        q = self._split_heads(self.q_proj(h))
        k = self._split_heads(self.k_proj(h))
        v = self._split_heads(self.v_proj(h))
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.attn_scale
        context = torch.matmul(F.softmax(scores, dim=-1), v)
        x = x + self.out_proj(context.transpose(1, 2).flatten(2))
        x = x + self.ffn2(F.gelu(self.ffn1(self.ln2(x))))
        return x

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        batch, seq, _ = x.shape
        return x.view(batch, seq, self.heads, self.head_dim).transpose(1, 2)


class _BERTLike(nn.Module):
    def __init__(self, dim: int = 32, heads: int = 4, blocks: int = 2, seq: int = 16) -> None:
        super().__init__()
        self.embed = nn.Linear(8, dim)
        self.blocks = nn.ModuleList([_BERTBlock(dim, heads) for _ in range(blocks)])
        self.head = nn.Linear(dim, 6)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.embed(x)
        for block in self.blocks:
            tokens = block(tokens)
        return self.head(tokens.mean(dim=1))


class _GPTBlock(nn.Module):
    """Causal SDPA block: fused QKV projection -> causal attention -> SiLU FFN."""

    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.out = nn.Linear(dim, dim)
        self.ln = nn.LayerNorm(dim)
        self.ffn1 = nn.Linear(dim, dim * 2)
        self.ffn2 = nn.Linear(dim * 2, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        qkv = self.qkv(self.ln(x))
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(x.shape[0], x.shape[1], self.heads, self.head_dim).transpose(1, 2)
        k = k.view(x.shape[0], x.shape[1], self.heads, self.head_dim).transpose(1, 2)
        v = v.view(x.shape[0], x.shape[1], self.heads, self.head_dim).transpose(1, 2)
        attended = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + attended.transpose(1, 2).flatten(2)
        x = x + self.ffn2(F.silu(self.ffn1(x)))
        return x


class _GPTLike(nn.Module):
    def __init__(self, dim: int = 32, heads: int = 4, blocks: int = 2, seq: int = 16) -> None:
        super().__init__()
        self.embed = nn.Linear(8, dim)
        self.blocks = nn.ModuleList([_GPTBlock(dim, heads) for _ in range(blocks)])
        self.head = nn.Linear(dim, 6)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.embed(x)
        for block in self.blocks:
            tokens = block(tokens)
        return self.head(tokens[:, -1])


class _EinsumAttention(nn.Module):
    """Einsum-spelled QKV attention (MKT-205 lifted contractions)."""

    def __init__(self, dim: int = 16, heads: int = 2, seq: int = 16) -> None:
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.out_proj = nn.Linear(dim, dim)
        self.scale = dim**-0.5

    def _heads(self, x: torch.Tensor) -> torch.Tensor:
        batch, seq, _ = x.shape
        return x.view(batch, seq, self.heads, self.head_dim).transpose(1, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q = self._heads(self.q_proj(x))
        k = self._heads(self.k_proj(x))
        v = self._heads(self.v_proj(x))
        scores = torch.einsum("bqhd,bkhd->bhqk", q, k) * self.scale
        weights = F.softmax(scores, dim=-1)
        mixed = torch.einsum("bhqk,bkhd->bqhd", weights, v)
        batch, _, seq, _ = mixed.shape
        return self.out_proj(mixed.permute(0, 2, 1, 3).reshape(batch, seq, -1))


class _MaskedAttentionSoftmax(nn.Module):
    """Explicit masked attention: chunked QKV, additive causal mask, softmax.

    MKT-236 witness: canonicalisation rewrites ``chunk`` to ``split`` and the
    e-graph splices the ``split`` + ``getitem`` selections back as static
    slices. The manifest pins the exact estimated-memory delta so the splice
    can never again print higher traffic than the chain it replaced.
    """

    def __init__(self, dim: int = 32, heads: int = 4, seq: int = 16) -> None:
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.dim = dim
        self.qkv = nn.Linear(dim, dim * 3)
        self.out = nn.Linear(dim, dim)
        additive = torch.triu(torch.full((seq, seq), float("-inf")), diagonal=1)
        self.register_buffer("attn_mask", additive)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        batch, seq, _ = x.shape
        q = q.view(batch, seq, self.heads, self.head_dim).transpose(1, 2)
        k = k.view(batch, seq, self.heads, self.head_dim).transpose(1, 2)
        v = v.view(batch, seq, self.heads, self.head_dim).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) * (self.head_dim**-0.5)
        weights = F.softmax(scores + self.attn_mask, dim=-1)
        context = torch.matmul(weights, v)
        return self.out(context.transpose(1, 2).reshape(batch, seq, self.dim))


# ---------------------------------------------------------------------------
# Family: sequence / 1D
# ---------------------------------------------------------------------------


class _AudioConv1D(nn.Module):
    """Conv1d + BatchNorm1d audio front-end (MKT-405 target family)."""

    def __init__(self, channels: int = 8) -> None:
        super().__init__()
        self.block1_conv = nn.Conv1d(3, channels, 3, padding=1)
        self.block1_bn = nn.BatchNorm1d(channels)
        self.block2_conv = nn.Conv1d(channels, channels * 2, 3, padding=1)
        self.block2_bn = nn.BatchNorm1d(channels * 2)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Linear(channels * 2, 6)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.block1_bn(self.block1_conv(x)))
        x = F.relu(self.block2_bn(self.block2_conv(x)))
        return self.head(self.pool(x).flatten(1))


class _TCNBlock(nn.Module):
    """Dilated temporal-conv block with a SiLU residual."""

    def __init__(self, channels: int, dilation: int) -> None:
        super().__init__()
        self.conv = nn.Conv1d(channels, channels, 3, padding=dilation, dilation=dilation)
        self.norm = nn.GroupNorm(1, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.silu(x + self.norm(self.conv(x)))


class _TCNNet(nn.Module):
    def __init__(self, channels: int = 8) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            [_TCNBlock(channels, dilation) for dilation in (1, 2, 4)]
        )
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Linear(channels, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            x = block(x)
        return self.head(self.pool(x).flatten(1))


# ---------------------------------------------------------------------------
# Family: MLP-Mixer / concat-matmul / shared-QKV DAG
# ---------------------------------------------------------------------------


class _MixerBlock(nn.Module):
    def __init__(self, tokens: int, dim: int) -> None:
        super().__init__()
        self.norm_tokens = nn.LayerNorm(dim)
        self.token_mix = nn.Linear(tokens, tokens)
        self.norm_channels = nn.LayerNorm(dim)
        self.channel_mix1 = nn.Linear(dim, dim * 2)
        self.channel_mix2 = nn.Linear(dim * 2, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mixed = x + self.token_mix(self.norm_tokens(x).transpose(1, 2)).transpose(1, 2)
        return mixed + self.channel_mix2(F.gelu(self.channel_mix1(self.norm_channels(mixed))))


class _MLPMixer(nn.Module):
    def __init__(self, tokens: int = 8, dim: int = 16, blocks: int = 2) -> None:
        super().__init__()
        self.stem = nn.Linear(8, dim)
        self.blocks = nn.ModuleList([_MixerBlock(tokens, dim) for _ in range(blocks)])
        self.head = nn.Linear(dim, 6)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.stem(x)
        for block in self.blocks:
            tokens = block(tokens)
        return self.head(tokens.mean(dim=1))


class _ConcatMatmulHorizontal(nn.Module):
    """``cat([X @ W1, X @ W2], -1)`` — MatMul-Concat horizontal fusion target."""

    def __init__(self, in_features: int = 16, branch: int = 8) -> None:
        super().__init__()
        self.w1 = nn.Parameter(torch.randn(in_features, branch) * 0.02)
        self.w2 = nn.Parameter(torch.randn(in_features, branch) * 0.02)
        self.head = nn.Linear(branch * 2, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(torch.cat([x @ self.w1, x @ self.w2], dim=-1))


class _ConcatMatmulSplit(nn.Module):
    """``X @ Wx + Y @ Wy`` — the split spelling ``concat_matmul_split`` matches.

    The weight operands stay separate ``get_attr`` constants: a spelled-out
    ``cat([Wx; Wy])`` would be folded at compile time before the e-graph runs,
    removing the pattern's second cat.
    """

    def __init__(self, in_features: int = 16, out_features: int = 8) -> None:
        super().__init__()
        self.wx = nn.Parameter(torch.randn(in_features, out_features) * 0.02)
        self.wy = nn.Parameter(torch.randn(in_features, out_features) * 0.02)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return x @ self.wx + y @ self.wy


class _SharedQKV(nn.Module):
    """One QKV projection consumed by q/k/v (single-payment DAG target)."""

    def __init__(self, dim: int = 16, heads: int = 2, seq: int = 16) -> None:
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.out = nn.Linear(dim, dim)
        self.scale = dim**-0.5

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(x.shape[0], x.shape[1], self.heads, self.head_dim).transpose(1, 2)
        k = k.view(x.shape[0], x.shape[1], self.heads, self.head_dim).transpose(1, 2)
        v = v.view(x.shape[0], x.shape[1], self.heads, self.head_dim).transpose(1, 2)
        attended = torch.matmul(F.softmax(torch.matmul(q, k.transpose(-2, -1)) * self.scale, dim=-1), v)
        return self.out(attended.transpose(1, 2).flatten(2))


# ---------------------------------------------------------------------------
# Family: robotics fixtures
# ---------------------------------------------------------------------------


class _CameraStem(nn.Module):
    def __init__(self, channels: int = 8) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, channels, 3, stride=2, padding=1)
        self.bn = nn.BatchNorm2d(channels)
        self.pool = nn.AdaptiveAvgPool2d(1)

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        return self.pool(F.relu(self.bn(self.conv(img)))).flatten(1)


class _MultiCamStems(nn.Module):
    """Three isomorphic camera stems (zipper-vectorization target)."""

    def __init__(self, channels: int = 8) -> None:
        super().__init__()
        self.stems = nn.ModuleList([_CameraStem(channels) for _ in range(3)])
        self.head = nn.Linear(channels * 3, 6)

    def forward(self, *cams: torch.Tensor) -> torch.Tensor:
        return self.head(torch.cat([stem(cam) for stem, cam in zip(self.stems, cams)], dim=-1))


class _DiTBlock(nn.Module):
    """adaLN-modulated attention block (Diffusion Transformer)."""

    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.adaln = nn.Linear(dim, dim * 2)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.ffn1 = nn.Linear(dim, dim * 2)
        self.ffn2 = nn.Linear(dim * 2, dim)

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        scale, shift = self.adaln(t_emb).unsqueeze(1).chunk(2, dim=-1)
        modulated = x * (1.0 + scale) + shift
        attended, _ = self.attn(modulated, x, x)
        x = x + attended
        return x + self.ffn2(F.gelu(self.ffn1(x)))


class _MultiCamDiT(nn.Module):
    """Shared 3-camera Conv/BN stem feeding a small DiT action stack."""

    def __init__(self, dim: int = 32, action_dim: int = 7) -> None:
        super().__init__()
        self.cam_conv1 = nn.Conv2d(3, 16, 3, stride=2, padding=1)
        self.cam_bn1 = nn.BatchNorm2d(16)
        self.cam_conv2 = nn.Conv2d(16, dim, 3, stride=2, padding=1)
        self.cam_bn2 = nn.BatchNorm2d(dim)
        self.scene_proj = nn.Linear(dim, dim)
        self.time_mlp = nn.Linear(1, dim)
        self.action_in = nn.Linear(action_dim, dim)
        self.blocks = nn.ModuleList([_DiTBlock(dim, 4) for _ in range(2)])
        self.action_head = nn.Linear(dim, action_dim)

    def _encode_single_cam(self, img: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.cam_bn1(self.cam_conv1(img)))
        h = F.relu(self.cam_bn2(self.cam_conv2(h)))
        return self.scene_proj(h.flatten(2).transpose(1, 2))

    def forward(
        self, noisy_action: torch.Tensor, timestep: torch.Tensor,
        cam0: torch.Tensor, cam1: torch.Tensor, cam2: torch.Tensor,
    ) -> torch.Tensor:
        tokens = torch.cat(
            [self._encode_single_cam(cam) for cam in (cam0, cam1, cam2)], dim=1
        )
        t_emb = F.silu(self.time_mlp(timestep.unsqueeze(-1)))
        action = self.action_in(noisy_action) + tokens.mean(dim=1, keepdim=True)
        for block in self.blocks:
            action = block(action, t_emb)
        return self.action_head(action)


class _GridSampleStreams(nn.Module):
    """Two independent grid_sample camera-rectification streams."""

    def __init__(self, channels: int = 4) -> None:
        super().__init__()
        self.conv_a = nn.Conv2d(3, channels, 3, padding=1)
        self.conv_b = nn.Conv2d(3, channels, 3, padding=1)
        self.head = nn.Linear(channels * 8 * 8, 6)

    def _rectify(self, img: torch.Tensor, grid: torch.Tensor, conv: nn.Conv2d) -> torch.Tensor:
        return F.grid_sample(conv(img), grid, align_corners=False)

    def forward(
        self, img_a: torch.Tensor, grid_a: torch.Tensor, img_b: torch.Tensor, grid_b: torch.Tensor
    ) -> torch.Tensor:
        warped = self._rectify(img_a, grid_a, self.conv_a) + self._rectify(img_b, grid_b, self.conv_b)
        return self.head(F.relu(warped).flatten(1))


class _TinySceneEncoder(nn.Module):
    """Tick-invariant conditioning encoder for the diffusion fixture."""

    def __init__(self, dim: int = 16) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, dim, 3, stride=2, padding=1)
        self.bn = nn.BatchNorm2d(dim)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.proj = nn.Linear(dim, dim)

    def forward(self, scene_img: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.bn(self.conv(scene_img)))
        return self.proj(self.pool(x).flatten(1))


class _TinyDenoiseStep(nn.Module):
    """Step-varying denoiser consuming invariant scene tokens (hoist target)."""

    def __init__(self, dim: int = 16, action_dim: int = 4) -> None:
        super().__init__()
        self.action_in = nn.Linear(action_dim, dim)
        self.time_mlp = nn.Linear(1, dim)
        self.film = nn.Linear(dim, dim * 2)
        self.mlp1 = nn.Linear(dim, dim)
        self.mlp2 = nn.Linear(dim, action_dim)

    def forward(
        self, noisy_action: torch.Tensor, timestep: torch.Tensor, scene_tokens: torch.Tensor
    ) -> torch.Tensor:
        cond = F.silu(self.time_mlp(timestep.unsqueeze(-1))) + scene_tokens
        scale, shift = self.film(cond).chunk(2, dim=-1)
        hidden = self.action_in(noisy_action) * (1.0 + scale) + shift
        return self.mlp2(F.silu(self.mlp1(hidden)))


class _TinyDiffusionPolicy(nn.Module):
    """Unsplit K-step-instantiate-able policy: the loop-hoisting fixture."""

    def __init__(self, dim: int = 16, action_dim: int = 4) -> None:
        super().__init__()
        self.scene_encoder = _TinySceneEncoder(dim)
        self.denoise_step = _TinyDenoiseStep(dim, action_dim)

    def forward(
        self, noisy_action: torch.Tensor, timestep: torch.Tensor, scene_img: torch.Tensor
    ) -> torch.Tensor:
        scene_tokens = self.scene_encoder(scene_img)
        return self.denoise_step(noisy_action, timestep, scene_tokens)


# ---------------------------------------------------------------------------
# Family: multicam flow-matching expert (MKT-1366)
# ---------------------------------------------------------------------------


class _DecomposedRMSNorm(nn.Module):
    """Hand-decomposed RMSNorm: fp32 pow/mean/rsqrt chain times gamma.

    The spelling the field flow-matching models ship (``x.float()`` ->
    ``pow(2).mean(-1)`` -> ``rsqrt(mean + eps)`` -> gamma multiply ->
    cast back), which the decomposed-RMSNorm recognizer rewrites to the
    fused form. ``nn.RMSNorm`` would not exercise that recognizer.
    """

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        mean_square = xf.pow(2).mean(dim=-1, keepdim=True)
        xf = xf * torch.rsqrt(mean_square + 1e-6)
        return (self.weight * xf).to(x.dtype)


class _VisionTowerBlock(nn.Module):
    """SigLIP-style tower block: explicit Q/K/V Linears + functional SDPA.

    The real vision tower spells attention with separate q/k/v
    projections and ``F.scaled_dot_product_attention`` (not an
    ``nn.MultiheadAttention`` module), so the block does the same.
    """

    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.norm1 = nn.LayerNorm(dim)
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim * 2)
        self.fc2 = nn.Linear(dim * 2, dim)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        batch, seq, _ = x.shape
        return x.view(batch, seq, self.heads, self.head_dim).transpose(1, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        q = self._split_heads(self.q_proj(h))
        k = self._split_heads(self.k_proj(h))
        v = self._split_heads(self.v_proj(h))
        attended = F.scaled_dot_product_attention(q, k, v)
        x = x + self.out_proj(attended.transpose(1, 2).flatten(2))
        return x + self.fc2(F.gelu(self.fc1(self.norm2(x))))


class _SharedCameraVisionTower(nn.Module):
    """One vision tower shared across cameras: conv stem -> 2 blocks -> connector.

    Conv+BN stem (foldable), adaptive pooling to 8 tokens per camera,
    two transformer blocks, then the connector projection into the
    expert width. The same module instance is called once per camera
    slice by the owning model.
    """

    def __init__(self, vision_dim: int = 16, d_model: int = 32, tokens: int = 8) -> None:
        super().__init__()
        self.stem_conv = nn.Conv2d(3, vision_dim, 3, stride=2, padding=1)
        self.stem_bn = nn.BatchNorm2d(vision_dim)
        self.pool = nn.AdaptiveAvgPool2d((2, 4))
        self.pos = nn.Parameter(torch.randn(1, tokens, vision_dim) * 0.02)
        self.blocks = nn.ModuleList([_VisionTowerBlock(vision_dim, 2) for _ in range(2)])
        self.connector = nn.Linear(vision_dim, d_model)

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.stem_bn(self.stem_conv(img)))
        tokens = self.pool(h).flatten(2).transpose(1, 2) + self.pos
        for block in self.blocks:
            tokens = block(tokens)
        return self.connector(tokens)


class _FlowExpertBlock(nn.Module):
    """One flow-matching expert block over (action tokens, prefix tokens).

    Queries and the action-side keys/values are step-varying; the prefix
    keys/values are tick-invariant, so a hoist cuts exactly those (plus
    the per-block RoPE tables, recomputed from the shared inverse-
    frequency buffer in every block -- the duplicate constant cuts the
    hoist boundary dedupe/promotion must collapse). Attention is the
    eager GQA spelling: kv-expand/repeat, fp32-upcast scores, a bool
    mask applied with ``where``, softmax, then the AV matmul. RoPE is
    the chunk(2) rotate-half cat form. The MLP is SwiGLU with separate
    gate/up Linears.
    """

    def __init__(self, d_model: int, prefix_len: int, chunk: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.q_heads = 4
        self.kv_heads = 2
        self.head_dim = d_model // self.q_heads
        self.chunk = chunk
        self.prefix_len = prefix_len
        self.norm_attn = _DecomposedRMSNorm(d_model)
        self.norm_prefix = _DecomposedRMSNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, self.kv_heads * self.head_dim)
        self.v_proj = nn.Linear(d_model, self.kv_heads * self.head_dim)
        self.k_prefix_proj = nn.Linear(d_model, self.kv_heads * self.head_dim)
        self.v_prefix_proj = nn.Linear(d_model, self.kv_heads * self.head_dim)
        self.out_proj = nn.Linear(d_model, d_model)
        self.norm_mlp = _DecomposedRMSNorm(d_model)
        self.gate_proj = nn.Linear(d_model, d_model * 2)
        self.up_proj = nn.Linear(d_model, d_model * 2)
        self.down_proj = nn.Linear(d_model * 2, d_model)
        inv_freq = 10000.0 ** (
            -torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim
        )
        self.register_buffer("inv_freq", inv_freq)
        self.register_buffer("pos_action", torch.arange(chunk))
        self.register_buffer("pos_prefix", torch.arange(prefix_len))
        # Action tokens attend to every prefix/action token except the
        # final (padding) camera token of each camera slice: prefix
        # layout is [state, cam0 x8, cam1 x8, cam2 x8], so the masked
        # columns are 8, 16, 24 of the joint sequence.
        mask = torch.ones(1, 1, chunk, prefix_len + chunk, dtype=torch.bool)
        for column in (8, 16, 24):
            mask[..., column] = False
        self.register_buffer("attn_mask", mask)

    def _rope_tables(self, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        freqs = positions.float().unsqueeze(1) * self.inv_freq.unsqueeze(0)
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos().reshape(1, 1, positions.shape[0], self.head_dim)
        sin = emb.sin().reshape(1, 1, positions.shape[0], self.head_dim)
        return cos, sin

    @staticmethod
    def _apply_rope(
        x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=-1)
        rotated = torch.cat((-x2, x1), dim=-1)
        return (x * cos) + (rotated * sin)

    def _repeat_kv(self, x: torch.Tensor) -> torch.Tensor:
        batch, heads, seq, dim = x.shape
        repeats = self.q_heads // self.kv_heads
        return x[:, :, None, :, :].expand(batch, heads, repeats, seq, dim).reshape(
            batch, heads * repeats, seq, dim
        )

    def _split_heads(self, x: torch.Tensor, heads: int) -> torch.Tensor:
        batch, seq, _ = x.shape
        return x.view(batch, seq, heads, self.head_dim).transpose(1, 2)

    def forward(self, x: torch.Tensor, prefix: torch.Tensor) -> torch.Tensor:
        batch = x.shape[0]
        h = self.norm_attn(x)
        q = self._split_heads(self.q_proj(h), self.q_heads)
        k_act = self._split_heads(self.k_proj(h), self.kv_heads)
        v_act = self._split_heads(self.v_proj(h), self.kv_heads)
        h_prefix = self.norm_prefix(prefix)
        k_prefix = self._split_heads(self.k_prefix_proj(h_prefix), self.kv_heads)
        v_prefix = self._split_heads(self.v_prefix_proj(h_prefix), self.kv_heads)
        cos_q, sin_q = self._rope_tables(self.pos_action)
        cos_prefix, sin_prefix = self._rope_tables(self.pos_prefix)
        q = self._apply_rope(q, cos_q, sin_q)
        k_act = self._apply_rope(k_act, cos_q, sin_q)
        k_prefix = self._apply_rope(k_prefix, cos_prefix, sin_prefix)
        k_full = self._repeat_kv(torch.cat([k_prefix, k_act], dim=2))
        v_full = self._repeat_kv(torch.cat([v_prefix, v_act], dim=2))
        scores = torch.matmul(q.float(), k_full.float().transpose(2, 3)) * (
            self.head_dim**-0.5
        )
        scores = torch.where(
            self.attn_mask, scores, torch.full_like(scores, float("-inf"))
        )
        attn = torch.softmax(scores, dim=-1)
        context = torch.matmul(attn.to(v_full.dtype), v_full)
        x = x + self.out_proj(
            context.transpose(1, 2).reshape(batch, self.chunk, self.d_model)
        )
        h_mlp = self.norm_mlp(x)
        x = x + self.down_proj(F.silu(self.gate_proj(h_mlp)) * self.up_proj(h_mlp))
        return x


class _MulticamFlowExpert(nn.Module):
    """Reduced-scale multicam flow-matching step (joint unsplit step model).

    Three camera slices of one stacked input run through the shared
    vision tower; the prefix sequence is the state token followed by
    the 24 camera tokens; the flow expert consumes the noisy action
    chunk (conditioned on a sinusoidal time embedding through an MLP)
    and the prefix, and emits the velocity prediction. Forward
    signature ``(noisy_actions, timestep, camera_images,
    proprio_state)`` matches the hoist API's varying ``(0, 1)`` /
    invariant ``(2, 3)`` split used by the robotics fixtures.
    """

    def __init__(
        self,
        d_model: int = 32,
        action_dim: int = 6,
        chunk: int = 8,
        cameras: int = 3,
        tokens_per_camera: int = 8,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.chunk = chunk
        self.cameras = cameras
        self.prefix_len = 1 + cameras * tokens_per_camera
        self.vision_tower = _SharedCameraVisionTower(d_model=d_model, tokens=tokens_per_camera)
        self.state_proj = nn.Linear(action_dim, d_model)
        self.action_in = nn.Linear(action_dim, d_model)
        time_freqs = 10000.0 ** (
            -torch.arange(0, 16, 2, dtype=torch.float32) / 16.0
        )
        self.register_buffer("time_inv_freq", time_freqs)
        self.time_mlp_in = nn.Linear(16, d_model)
        self.time_mlp_out = nn.Linear(d_model, d_model)
        self.blocks = nn.ModuleList(
            [_FlowExpertBlock(d_model, self.prefix_len, chunk) for _ in range(2)]
        )
        self.final_norm = _DecomposedRMSNorm(d_model)
        self.action_head = nn.Linear(d_model, action_dim)

    def forward(
        self,
        noisy_actions: torch.Tensor,
        timestep: torch.Tensor,
        camera_images: torch.Tensor,
        proprio_state: torch.Tensor,
    ) -> torch.Tensor:
        camera_tokens = torch.cat(
            [
                self.vision_tower(camera_images[:, camera])
                for camera in range(self.cameras)
            ],
            dim=1,
        )
        state_token = self.state_proj(proprio_state).unsqueeze(1)
        prefix = torch.cat([state_token, camera_tokens], dim=1)
        angles = timestep.float().unsqueeze(1) * self.time_inv_freq.unsqueeze(0)
        time_emb = torch.cat((angles.sin(), angles.cos()), dim=-1)
        time_emb = self.time_mlp_out(F.silu(self.time_mlp_in(time_emb)))
        x = self.action_in(noisy_actions) + time_emb.unsqueeze(1)
        for block in self.blocks:
            x = block(x, prefix)
        return self.action_head(self.final_norm(x))


# ---------------------------------------------------------------------------
# Family: optimization-target shapes
# ---------------------------------------------------------------------------


class _SliceOfMatmul(nn.Module):
    """Dead-output-channel pruning target: ``(X @ W)[:, :32]``, one consumer."""

    def __init__(self, in_features: int = 64, out_features: int = 256, keep: int = 32) -> None:
        super().__init__()
        self.w = nn.Parameter(torch.randn(in_features, out_features) * 0.05)
        self.keep = keep

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x @ self.w)[:, : self.keep]


class _WideFanoutResidual(nn.Module):
    """One shared projection fanning out to four residual consumers (DAG)."""

    def __init__(self, dim: int = 16) -> None:
        super().__init__()
        self.shared = nn.Linear(dim, dim)
        self.branches = nn.ModuleList([nn.Linear(dim, dim) for _ in range(4)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        projection = self.shared(x)
        out = projection
        for branch in self.branches:
            out = out + branch(x) + projection
        return out


class _SmoothQuantOutlier(nn.Module):
    """ReLU -> two parallel Linears with a heavy per-channel activation outlier.

    The outlier is planted on one ``up`` output-channel weight row, so it
    survives every compile-time pass (no LayerNorm in the path to normalize it
    away) and the calibration profiler measures an ``outlier_ratio`` far above
    the migration threshold on the Linears' shared input. This is the spelling
    ``apply_smoothquant_migration`` handles: the scales are migrated into the
    upstream ``up`` Linear.
    """

    def __init__(self, dim: int = 32) -> None:
        super().__init__()
        self.up = nn.Linear(dim, dim)
        self.head_a = nn.Linear(dim, dim)
        self.head_b = nn.Linear(dim, dim)
        self.out = nn.Linear(dim * 2, 4)
        # One outlier output channel on `up`: relu passes it, so the Linears'
        # shared input activation carries a per-channel max ~64x the median —
        # far above the profiler's 3.5x migration threshold, deterministically
        # for the seeded init.
        with torch.no_grad():
            self.up.weight[7] *= 64.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.up(x))
        return self.out(torch.cat([self.head_a(h), self.head_b(h)], dim=-1))


class _RotationViT(nn.Module):
    """Outlier-heavy ViT-like residual stack for the MKT-301 rotation pre-pass.

    PatchEmbed conv -> ``[LayerNorm -> explicit Q/K/V attention -> ResidualAdd
    -> LayerNorm -> MLP -> ResidualAdd] * 3`` -> final LayerNorm -> head, with
    planted per-channel activation outliers on stream channels 3 and 11 of the
    patch projection (the exact outlier shape the Hadamard conjugation exists
    to spread). Positional embeddings are omitted: folding a parameter add into
    the rotated stream is deferred, and this fixture pins the component the
    pre-pass conjugates end to end.
    """

    def __init__(self, dim: int = 32, heads: int = 4, blocks: int = 3, seq: int = 16) -> None:
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.seq = seq
        self.patch = nn.Conv2d(3, dim, kernel_size=4, stride=4)
        self.blocks = nn.ModuleList([_RotationViTBlock(dim, heads) for _ in range(blocks)])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, 10)
        with torch.no_grad():
            self.patch.weight[3] *= 48.0
            self.patch.weight[11] *= 32.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.patch(x).flatten(2).transpose(1, 2)
        for block in self.blocks:
            tokens = block(tokens)
        return self.head(self.norm(tokens).mean(dim=1))


class _RotationViTBlock(nn.Module):
    def __init__(self, dim: int, heads: int = 4) -> None:
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.ln1 = nn.LayerNorm(dim)
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.out = nn.Linear(dim, dim)
        self.ln2 = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim * 2)
        self.fc2 = nn.Linear(dim * 2, dim)
        with torch.no_grad():
            self.fc1.weight[:, 3] *= 24.0
            self.fc1.weight[:, 11] *= 16.0

    def _heads(self, x: torch.Tensor) -> torch.Tensor:
        batch, seq, _ = x.shape
        return x.view(batch, seq, self.heads, self.head_dim).transpose(1, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.ln1(x)
        q, k, v = self._heads(self.q(h)), self._heads(self.k(h)), self._heads(self.v(h))
        att = torch.matmul(F.softmax(torch.matmul(q, k.transpose(-2, -1)), dim=-1), v)
        x = x + self.out(att.transpose(1, 2).flatten(2))
        return x + self.fc2(F.gelu(self.fc1(self.ln2(x))))


# ---------------------------------------------------------------------------
# Family: MKT-228 corpus wave 1
# ---------------------------------------------------------------------------


class _RotationNonlinearBlock(nn.Module):
    """RMSNorm attention + MLP block; the net appends the stream activation itself."""

    def __init__(self, dim: int, heads: int = 4) -> None:
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.ln1 = nn.RMSNorm(dim)
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.out = nn.Linear(dim, dim)
        self.ln2 = nn.RMSNorm(dim)
        self.fc1 = nn.Linear(dim, dim * 2)
        self.fc2 = nn.Linear(dim * 2, dim)

    def _heads(self, x: torch.Tensor) -> torch.Tensor:
        batch, seq, _ = x.shape
        return x.view(batch, seq, self.heads, self.head_dim).transpose(1, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.ln1(x)
        q, k, v = self._heads(self.q(h)), self._heads(self.k(h)), self._heads(self.v(h))
        att = torch.matmul(F.softmax(torch.matmul(q, k.transpose(-2, -1)), dim=-1), v)
        x = x + self.out(att.transpose(1, 2).flatten(2))
        return x + self.fc2(F.gelu(self.fc1(self.ln2(x))))


class _RotationNonlinearStreamNet(nn.Module):
    """MKT-301 slice 2: outlier-heavy residual stream crossing F.gelu between blocks.

    Embedding-row outliers (x100/x70 on channels 3/11) tax the per-tensor output
    grid of the folded embed, and a moderate x3 RMSNorm gain outlier survives
    normalization into every reader's input grid — the measured static-INT8
    SQNR gain of conjugating this stream is 5-15 dB across seeds, so the
    insertion gate approves at its 3 dB default. Positional embeddings are
    omitted like ``_RotationViT``.
    """

    def __init__(self, dim: int = 32, heads: int = 4, blocks: int = 3, seq: int = 16) -> None:
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.seq = seq
        self.embed = nn.Linear(8, dim)
        self.blocks = nn.ModuleList(_RotationNonlinearBlock(dim, heads) for _ in range(blocks))
        self.norm = nn.RMSNorm(dim)
        self.head = nn.Linear(dim, 10)
        with torch.no_grad():
            self.embed.weight[3] *= 100.0
            self.embed.weight[11] *= 70.0
            for block in self.blocks:
                block.ln1.weight[3] *= 3.0
            self.norm.weight[3] *= 3.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.embed(x)
        for block in self.blocks:
            tokens = block(tokens)
            tokens = F.gelu(tokens)  # the stream nonlinearity blocking static absorption
        return self.head(self.norm(tokens).mean(dim=1))


class _SlicePruneConv1x1(nn.Module):
    """Slice-of-matmul pruning + 1x1-conv lowering + a lift-refused dynamic slice.

    Three independent islands share one artifact:

    - ``x @ W`` then a static last-axis slice: the ``slice_matmul`` rule prunes
      the weight to the selected columns (the weight slice constant-folds).
    - ``F.conv2d`` with a 1x1 kernel and bias: the ``conv2d_1x1_bias_to_matmul``
      rule adds the channel-matmul equivalence inside saturation.
    - a rank-2 input whose batch axis is declared symbolic: its slice cannot be
      normalised (``static_slice_bounds`` refuses non-integer extents), so the
      lift keeps it opaque and ``slice_matmul`` must never fire on it — the
      manifest pins that refusal as a named skip.
    """

    def __init__(self, in_features: int = 64, out_features: int = 256, keep: int = 32) -> None:
        super().__init__()
        self.w = nn.Parameter(torch.randn(in_features, out_features) * 0.05)
        self.keep = keep
        self.conv_w = nn.Parameter(torch.randn(8, 4, 1, 1))
        self.conv_b = nn.Parameter(torch.randn(8))
        self.wy = nn.Parameter(torch.randn(in_features, 128) * 0.05)
        self.keep_y = 16

    def forward(self, x: torch.Tensor, y: torch.Tensor, img: torch.Tensor) -> tuple[torch.Tensor, ...]:
        pruned = (x @ self.w)[:, : self.keep]
        lowered = F.conv2d(img, self.conv_w, self.conv_b)
        dynamic = (y @ self.wy)[:, : self.keep_y]
        return pruned, dynamic, lowered.mean(dim=(2, 3))


class _DenseLayoutChain(nn.Module):
    """Dense layout chains of 3 / 8 / 16 transpose units with elementwise ops.

    Every unit is transpose -> activation -> broadcast add -> transpose ->
    broadcast mul, and every fourth unit wraps a reshape round-trip. The
    canonicalize and slot-algebra layout rule counts are therefore linear in
    the chain depth (2 transposes per unit, one reshape pair per fourth unit),
    which is what the manifest pins at each depth.
    """

    def __init__(self, dim: int = 16, tokens: int = 8) -> None:
        super().__init__()
        self.stem = nn.Linear(8, dim)
        self.tok_scales = nn.ParameterList(
            [nn.Parameter(torch.randn(tokens) * 0.02) for _ in range(27)]
        )
        self.ch_scales = nn.ParameterList(
            [nn.Parameter(torch.randn(dim) * 0.02) for _ in range(27)]
        )
        self.head = nn.Linear(dim, 4)

    def _chain(self, x: torch.Tensor, units: int, pidx: int) -> torch.Tensor:
        h = x
        for i in range(units):
            h = h.transpose(1, 2)
            if i % 3 == 0:
                h = F.gelu(h)
            elif i % 3 == 1:
                h = F.silu(h)
            else:
                h = F.relu(h)
            h = h + self.tok_scales[pidx + i]
            h = h.transpose(1, 2)
            h = h * self.ch_scales[pidx + i]
            if i % 4 == 2:
                batch, tokens, dim = h.shape
                h = h.reshape(batch * tokens, dim).reshape(batch, tokens, dim)
        return h

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.stem(x)
        a = self._chain(tokens, 3, 0)
        b = self._chain(tokens, 8, 3)
        c = self._chain(tokens, 16, 11)
        return self.head(a.mean(dim=1) + b.mean(dim=1) + c.mean(dim=1))


class _PlainResidualBlock(nn.Module):
    """Deliberately non-isomorphic residual block (no attention, no LayerNorm)."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, dim)
        self.fc2 = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.fc2(F.silu(self.fc1(x)))


class _TemplateViT24(nn.Module):
    """24 identical ViT-style blocks plus one non-isomorphic residual block.

    The identical stack forms exactly one structural template that saturates
    once and remaps across all 24 instances; the odd block keeps the template
    discovery from degenerating (it is not isomorphic to anything, so it never
    joins a template).
    """

    def __init__(self, dim: int = 16, heads: int = 2, blocks: int = 24, seq: int = 4) -> None:
        super().__init__()
        self.patch = nn.Conv2d(3, dim, kernel_size=4, stride=4)
        self.pos = nn.Parameter(torch.zeros(1, seq, dim))
        self.blocks = nn.ModuleList(
            [_ViTBlock(dim, heads) for _ in range(blocks)] + [_PlainResidualBlock(dim)]
        )
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.patch(x).flatten(2).transpose(1, 2) + self.pos
        for block in self.blocks:
            tokens = block(tokens)
        return self.head(self.norm(tokens).mean(dim=1))


class _SharedQKVDeep(nn.Module):
    """One shared QKV projection fanning out to 8 attention sites + residuals.

    The deep DAG keeps the projection's cost a single payment: every site reads
    the same chunked q/k/v values, so the artifact must keep exactly one QKV
    Linear call no matter how many consumers it has.
    """

    def __init__(self, dim: int = 16, heads: int = 2, consumers: int = 8) -> None:
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.site_scale = nn.ParameterList(
            [nn.Parameter(torch.randn(dim) * 0.02) for _ in range(consumers)]
        )
        self.site_out = nn.ModuleList([nn.Linear(dim, dim) for _ in range(consumers)])
        self.head = nn.Linear(dim, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)
        out = x
        for proj, scale in zip(self.site_out, self.site_scale):
            qs = q * scale
            att = torch.matmul(F.softmax(torch.matmul(qs, k.transpose(-2, -1)), dim=-1), v)
            out = out + proj(att)
        return self.head(out)


class _K8SceneEncoder(nn.Module):
    """Tick-invariant scene encoder for the K8 diffusion fixture."""

    def __init__(self, dim: int = 32) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, dim, 3, stride=2, padding=1)
        self.bn = nn.BatchNorm2d(dim)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.proj = nn.Linear(dim, dim)

    def forward(self, scene_img: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.bn(self.conv(scene_img)))
        return self.proj(self.pool(x).flatten(1))


class _K8DenoiseStep(nn.Module):
    """Step-varying denoiser ending in a safety-critical action head.

    The head's module name matches the default protection policy
    (``action_head``), which locks its precision assignment to FP32/FP16/BF16
    even when the rest of the graph plans INT8.
    """

    def __init__(self, dim: int = 32, action_dim: int = 8) -> None:
        super().__init__()
        self.action_in = nn.Linear(action_dim, dim)
        self.time_mlp = nn.Linear(1, dim)
        self.film = nn.Linear(dim, dim * 2)
        self.mlp1 = nn.Linear(dim, dim)
        self.mlp2 = nn.Linear(dim, dim)
        self.action_head = nn.Linear(dim, action_dim)

    def forward(
        self, noisy_action: torch.Tensor, timestep: torch.Tensor, scene_tokens: torch.Tensor
    ) -> torch.Tensor:
        cond = F.silu(self.time_mlp(timestep.unsqueeze(-1))) + scene_tokens
        scale, shift = self.film(cond).chunk(2, dim=-1)
        hidden = self.action_in(noisy_action) * (1.0 + scale) + shift
        return self.action_head(self.mlp2(F.silu(self.mlp1(hidden))))


class _K8DiffusionPolicy(nn.Module):
    """Unsplit K-step policy (K=8) whose action head is precision-protected."""

    def __init__(self, dim: int = 32, action_dim: int = 8) -> None:
        super().__init__()
        self.scene_encoder = _K8SceneEncoder(dim)
        self.denoise_step = _K8DenoiseStep(dim, action_dim)

    def forward(
        self, noisy_action: torch.Tensor, timestep: torch.Tensor, scene_img: torch.Tensor
    ) -> torch.Tensor:
        scene_tokens = self.scene_encoder(scene_img)
        return self.denoise_step(noisy_action, timestep, scene_tokens)


class _TinyMLP(nn.Module):
    def __init__(self, feat: int = 16, hidden: int = 32, out: int = 4) -> None:
        super().__init__()
        self.fc1 = nn.Linear(feat, hidden)
        self.fc2 = nn.Linear(hidden, out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


class _TinyViTBlock(nn.Module):
    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim * 2)
        self.fc2 = nn.Linear(dim * 2, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        attended, _ = self.attn(h, h, h)
        x = x + attended
        x = x + self.fc2(F.gelu(self.fc1(self.norm2(x))))
        return x


class _TokenViT(nn.Module):
    """Small ViT over pre-embedded tokens: symbolic batch and sequence axes."""

    def __init__(self, dim: int = 16, heads: int = 2, blocks: int = 2, out: int = 4) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([_TinyViTBlock(dim, heads) for _ in range(blocks)])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, out)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        h = tokens
        for block in self.blocks:
            h = block(h)
        return self.head(self.norm(h).mean(dim=1))


class _DynamicMLPViT(nn.Module):
    """An MLP and a token-sequence ViT sharing symbolic batch/seq extents."""

    def __init__(self, dim: int = 16, feat: int = 16, out: int = 4) -> None:
        super().__init__()
        self.mlp = _TinyMLP(feat=feat, out=out)
        self.vit = _TokenViT(dim=dim, out=out)
        self.fuse = nn.Linear(out * 2, 4)

    def forward(self, x: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        return self.fuse(torch.cat([self.mlp(x), self.vit(tokens)], dim=-1))


class _KnapsackStress(nn.Module):
    """17 plan-sensitive Linears under a tight SQNR budget, two heads protected.

    Twelve encoder, one mid, and two decoder Linears compete for the distortion
    budget; ``action_head`` and ``pose_head`` match the default protection
    patterns and may only leave FP32/FP16/BF16. The heads consume *different*
    feature transforms, so sibling Linear fusion cannot merge them into a
    module whose name no longer matches the protection policy.
    """

    def __init__(self, dim: int = 32) -> None:
        super().__init__()
        self.enc = nn.ModuleList([nn.Linear(dim, dim) for _ in range(12)])
        self.mid = nn.Linear(dim, dim)
        self.dec = nn.ModuleList([nn.Linear(dim, dim) for _ in range(2)])
        self.pose_shift = nn.Parameter(torch.randn(dim) * 0.02)
        self.action_head = nn.Linear(dim, 8)
        self.pose_head = nn.Linear(dim, 8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for lin in self.enc:
            h = F.relu(lin(h))
        h = F.relu(self.mid(h))
        for lin in self.dec:
            h = F.relu(lin(h))
        return torch.cat([self.action_head(h), self.pose_head(h + self.pose_shift)], dim=-1)


class _GptqLowRankMLP(nn.Module):
    """Rank-3 input projection feeding a 32-wide MLP (MKT-302 GPTQ fixture).

    ``fc_in``'s weight is a rank-3 product by construction, so the
    activations ``fc1`` calibrates on concentrate near a low-dimensional
    subspace: its profiler Hessian is singular and GPTQ error feedback
    into the near-nullspace is worth the most there. The corpus pins the
    compensation event, the compensated-layer count, and the measured
    whole-model SQNR gain over the same pipeline with GPTQ off.
    """

    def __init__(self, in_features: int = 16, hidden: int = 32, out_features: int = 4) -> None:
        super().__init__()
        self.fc_in = nn.Linear(in_features, hidden, bias=False)
        self.fc1 = nn.Linear(hidden, hidden)
        self.head = nn.Linear(hidden, out_features)
        with torch.no_grad():
            basis = torch.randn(3, in_features) * 0.4
            mixing = torch.randn(hidden, 3) * 0.4
            self.fc_in.weight.copy_(mixing @ basis)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(F.gelu(self.fc1(F.relu(self.fc_in(x)))))


class _ProtectedSiblingFusion(nn.Module):
    """The MKT-230 shape: two protected heads sharing ONE input.

    ``action_head`` and ``pose_head`` take the same feature tensor, inviting
    sibling Linear fusion to merge them into ``fused_horizontal_linear_N`` — a
    generated name matching no protection pattern, which let the planner
    assign INT8 to precision-locked weights (issue #151). The fix refuses to
    merge protected modules; the corpus pins that both heads survive under
    their own names in an allowed scheme (measured: everything FP16 under the
    re-plan's distortion budget, pre-fix the fused pair was planned
    ``int8_static_qdq``).
    """

    def __init__(self, dim: int = 32) -> None:
        super().__init__()
        self.enc = nn.Linear(dim, dim)
        self.mid = nn.Linear(dim, dim)
        self.action_head = nn.Linear(dim, 8)
        self.pose_head = nn.Linear(dim, 8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.relu(self.mid(torch.relu(self.enc(x))))
        return torch.cat([self.action_head(h), self.pose_head(h)], dim=-1)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CorpusEntry:
    """One corpus model: builder, family, input shapes, and pipeline config."""

    name: str
    family: str
    build: Callable[[], nn.Module]
    #: Shapes of the forward inputs (a bare tuple is a single tensor input).
    input_shapes: tuple[tuple[int, ...], ...]
    config_kind: str = "fp32"
    seed: int = 20260
    #: Optional loop-hoisting specification for the diffusion fixture.
    hoist: dict[str, Any] = field(default_factory=dict)
    #: Number of Linear call sites the unoptimized builder graph invokes, for
    #: manifests that pin consolidation against the baseline topology.
    baseline_linear_calls: int | None = None
    #: Optional ``torch.export.Dim`` declaration keyed by forward-argument name,
    #: threaded through simplify, export, and the artifact measurements.
    dynamic_shapes: dict[str, dict[int, Any]] | None = None
    #: Capture the extractor's Solution provenance (mode / exact / expansions)
    #: on the reference engine during the full measurement.
    extract_stats: bool = False
    #: Re-plan the entry's model under INT8 planning and pin the assignment:
    #: the precision-lock behavior (protection-pattern matches may only leave
    #: FP32/FP16/BF16). Value: keyword overrides for ``int8_orin_config``.
    precision_lock: dict[str, Any] | None = None


def _entries() -> dict[str, CorpusEntry]:
    CAM = (2, 3, 32, 32)
    grid = (2, 8, 8, 2)
    return {
        # --- vision CNNs -------------------------------------------------
        "vision_resnet_like": CorpusEntry(
            name="vision_resnet_like",
            family="vision_cnn",
            build=lambda: _ResNetLike().eval(),
            input_shapes=((2, 3, 32, 32),),
            config_kind="int8_orin",
            seed=20601,
        ),
        "vision_mobilenet_dw_se": CorpusEntry(
            name="vision_mobilenet_dw_se",
            family="vision_cnn",
            build=lambda: _MobileNetDWSE().eval(),
            input_shapes=((2, 3, 32, 32),),
            seed=20602,
        ),
        "vision_convnext_like": CorpusEntry(
            name="vision_convnext_like",
            family="vision_cnn",
            build=lambda: _ConvNeXtLike().eval(),
            input_shapes=((2, 3, 16, 16),),
            seed=20603,
        ),
        "vision_vgg_like": CorpusEntry(
            name="vision_vgg_like",
            family="vision_cnn",
            build=lambda: _VGGLike().eval(),
            input_shapes=((2, 3, 16, 16),),
            config_kind="int8_orin",
            seed=20604,
        ),
        "vision_unet_convtranspose": CorpusEntry(
            name="vision_unet_convtranspose",
            family="vision_cnn",
            build=lambda: _UNetLike().eval(),
            input_shapes=((2, 3, 16, 16),),
            seed=20605,
        ),
        # --- ViT / attention ---------------------------------------------
        "attention_vit_mha_stack": CorpusEntry(
            name="attention_vit_mha_stack",
            family="attention",
            build=lambda: _ViTLike().eval(),
            input_shapes=((2, 3, 16, 16),),
            seed=20611,
        ),
        "attention_bert_manual_mha": CorpusEntry(
            name="attention_bert_manual_mha",
            family="attention",
            build=lambda: _BERTLike().eval(),
            input_shapes=((2, 16, 8),),
            seed=20612,
        ),
        "attention_gpt_causal_sdpa": CorpusEntry(
            name="attention_gpt_causal_sdpa",
            family="attention",
            build=lambda: _GPTLike().eval(),
            input_shapes=((2, 16, 8),),
            seed=20613,
        ),
        "attention_einsum_variant": CorpusEntry(
            name="attention_einsum_variant",
            family="attention",
            build=lambda: _EinsumAttention().eval(),
            input_shapes=((2, 16, 16),),
            seed=20614,
        ),
        "attention_masked_manual_softmax": CorpusEntry(
            name="attention_masked_manual_softmax",
            family="attention",
            build=lambda: _MaskedAttentionSoftmax().eval(),
            input_shapes=((2, 16, 32),),
            seed=20677,
        ),
        # --- sequence / 1D ------------------------------------------------
        "sequence_conv1d_audio": CorpusEntry(
            name="sequence_conv1d_audio",
            family="sequence_1d",
            build=lambda: _AudioConv1D().eval(),
            input_shapes=((2, 3, 64),),
            seed=20621,
        ),
        "sequence_tcn_temporal": CorpusEntry(
            name="sequence_tcn_temporal",
            family="sequence_1d",
            build=lambda: _TCNNet().eval(),
            input_shapes=((2, 8, 32),),
            seed=20622,
        ),
        # --- MLP-Mixer / concat-matmul / DAG ------------------------------
        "mixer_mlp_tokens_channels": CorpusEntry(
            name="mixer_mlp_tokens_channels",
            family="mixer_concat",
            build=lambda: _MLPMixer().eval(),
            input_shapes=((2, 8, 8),),
            seed=20631,
        ),
        "mixer_concat_matmul_horizontal": CorpusEntry(
            name="mixer_concat_matmul_horizontal",
            family="mixer_concat",
            build=lambda: _ConcatMatmulHorizontal().eval(),
            input_shapes=((4, 16),),
            seed=20632,
        ),
        "mixer_concat_matmul_split": CorpusEntry(
            name="mixer_concat_matmul_split",
            family="mixer_concat",
            build=lambda: _ConcatMatmulSplit().eval(),
            input_shapes=((4, 16), (4, 16)),
            seed=20633,
        ),
        "mixer_shared_qkv_dag": CorpusEntry(
            name="mixer_shared_qkv_dag",
            family="mixer_concat",
            build=lambda: _SharedQKV().eval(),
            input_shapes=((2, 16, 16),),
            seed=20634,
        ),
        # --- robotics -----------------------------------------------------
        "robotics_multicam_stems": CorpusEntry(
            name="robotics_multicam_stems",
            family="robotics",
            build=lambda: _MultiCamStems().eval(),
            input_shapes=(CAM, CAM, CAM),
            seed=20641,
        ),
        "robotics_multicam_dit": CorpusEntry(
            name="robotics_multicam_dit",
            family="robotics",
            build=lambda: _MultiCamDiT().eval(),
            input_shapes=((2, 4, 7), (2,), CAM, CAM, CAM),
            seed=20642,
        ),
        "robotics_grid_sample_streams": CorpusEntry(
            name="robotics_grid_sample_streams",
            family="robotics",
            build=lambda: _GridSampleStreams().eval(),
            input_shapes=(CAM, grid, CAM, grid),
            seed=20643,
        ),
        "robotics_diffusion_hoist": CorpusEntry(
            name="robotics_diffusion_hoist",
            family="robotics",
            build=lambda: _TinyDiffusionPolicy().eval(),
            input_shapes=((2, 4), (2,), CAM),
            config_kind="fp32",
            seed=20644,
            hoist={"varying": (0, 1), "invariant": (2,), "num_steps": 4},
        ),
        "robotics_vla_flow_step": CorpusEntry(
            name="robotics_vla_flow_step",
            family="robotics",
            build=lambda: _MulticamFlowExpert().eval(),
            input_shapes=((2, 8, 6), (2,), (2, 3, 3, 16, 16), (2, 6)),
            config_kind="fp32",
            seed=20681,
            # Export-frontend hoisting: buffer-derived RoPE tables stay
            # graph cuts (the FX tracer folds them step-side), so the
            # boundary dedupe/promotion counts are the field-path ones.
            hoist={
                "varying": (0, 1),
                "invariant": (2, 3),
                "num_steps": 4,
                "frontend": "export",
            },
            # The velocity (action) head is precision-locked under INT8
            # re-planning, as on the K8 fixture; the rollout pipeline
            # itself runs FP32.
            precision_lock={"min_sqnr_db": 24.0},
        ),
        # --- optimization-target shapes ------------------------------------
        "optimization_slice_of_matmul": CorpusEntry(
            name="optimization_slice_of_matmul",
            family="optimization_targets",
            build=lambda: _SliceOfMatmul().eval(),
            input_shapes=((4, 64),),
            seed=20651,
        ),
        "optimization_wide_fanout": CorpusEntry(
            name="optimization_wide_fanout",
            family="optimization_targets",
            build=lambda: _WideFanoutResidual().eval(),
            input_shapes=((2, 16),),
            seed=20652,
            # 1 shared projection + 4 branch Linears in the baseline graph.
            baseline_linear_calls=5,
        ),
        "optimization_smoothquant_outlier": CorpusEntry(
            name="optimization_smoothquant_outlier",
            family="optimization_targets",
            build=lambda: _outlier_model(),
            input_shapes=((2, 32),),
            config_kind="smoothquant",
            seed=20653,
        ),
        "rotation_outlier_vit": CorpusEntry(
            name="rotation_outlier_vit",
            family="attention",
            build=lambda: _RotationViT().eval(),
            input_shapes=((2, 3, 16, 16),),
            config_kind="rotations",
            seed=20654,
        ),
        "rotation_fwht_nonlinear": CorpusEntry(
            name="rotation_fwht_nonlinear",
            family="attention",
            build=lambda: _RotationNonlinearStreamNet().eval(),
            input_shapes=((2, 16, 8),),
            config_kind="rotations_fwht",
            seed=30206,
        ),
        # --- MKT-228 corpus wave 1 ------------------------------------------
        "egraph_slice_prune_1x1_conv": CorpusEntry(
            name="egraph_slice_prune_1x1_conv",
            family="optimization_targets",
            build=lambda: _SlicePruneConv1x1().eval(),
            input_shapes=((4, 64), (4, 64), (2, 4, 6, 5)),
            seed=20661,
            # torch.export requires every forward argument as a key; an empty
            # axis map declares the argument fully static.
            dynamic_shapes={
                "x": {},
                "y": {0: Dim("sliced_batch", min=1, max=8)},
                "img": {},
            },
        ),
        "egraph_layout_dense_chain": CorpusEntry(
            name="egraph_layout_dense_chain",
            family="optimization_targets",
            build=lambda: _DenseLayoutChain().eval(),
            input_shapes=((2, 8, 8),),
            seed=20662,
        ),
        "template_24block_vit": CorpusEntry(
            name="template_24block_vit",
            family="attention",
            build=lambda: _TemplateViT24().eval(),
            input_shapes=((2, 3, 8, 8),),
            seed=20671,
        ),
        "shared_qkv_deep_dag": CorpusEntry(
            name="shared_qkv_deep_dag",
            family="mixer_concat",
            build=lambda: _SharedQKVDeep().eval(),
            input_shapes=((2, 8, 16),),
            seed=20672,
            # 1 shared QKV projection + 8 site outputs + 1 head in the baseline.
            baseline_linear_calls=10,
            extract_stats=True,
        ),
        "diffusion_hoist_k8": CorpusEntry(
            name="diffusion_hoist_k8",
            family="robotics",
            build=lambda: _K8DiffusionPolicy().eval(),
            input_shapes=((2, 8), (2,), (2, 3, 16, 16)),
            seed=20673,
            hoist={"varying": (0, 1), "invariant": (2,), "num_steps": 8},
            # The safety-critical action head is precision-locked under INT8
            # planning even though the rollout pipeline itself runs FP32.
            precision_lock={"min_sqnr_db": 24.0},
        ),
        "dynamic_shapes_mlp_vit": CorpusEntry(
            name="dynamic_shapes_mlp_vit",
            family="optimization_targets",
            build=lambda: _DynamicMLPViT().eval(),
            input_shapes=((4, 16), (4, 8, 16)),
            seed=20674,
            dynamic_shapes={
                "x": {0: Dim("batch", min=1, max=8)},
                "tokens": {0: Dim("batch", min=1, max=8), 1: Dim("seq", min=4, max=16)},
            },
        ),
        "mixed_precision_knapsack_stress": CorpusEntry(
            name="mixed_precision_knapsack_stress",
            family="optimization_targets",
            build=lambda: _KnapsackStress().eval(),
            input_shapes=((2, 32),),
            config_kind="int8_orin_tight",
            seed=20675,
        ),
        "gptq_lowrank_mlp": CorpusEntry(
            name="gptq_lowrank_mlp",
            family="optimization_targets",
            build=lambda: _GptqLowRankMLP().eval(),
            input_shapes=((16, 16),),
            config_kind="gptq",
            seed=20680,
        ),
        "precision_lock_sibling_fusion": CorpusEntry(
            name="precision_lock_sibling_fusion",
            family="optimization_targets",
            build=lambda: _ProtectedSiblingFusion().eval(),
            input_shapes=((2, 32),),
            seed=20676,
            # The MKT-230 witness: under INT8 re-planning the sibling heads
            # sharing one input must keep their own (protected) names and an
            # allowed scheme — never a fused module planned INT8.
            precision_lock={"min_sqnr_db": 24.0},
        ),
    }


def _all_entries() -> dict[str, CorpusEntry]:
    from corpus.wave1_101 import wave1_entries
    from corpus.wave2_101 import wave2_entries
    from corpus.wave3_101 import wave3_entries
    from corpus.wave4_101 import wave4_entries
    from corpus.wave5_101 import wave5_entries

    merged = _entries()
    merged.update(wave1_entries())
    merged.update(wave2_entries())
    merged.update(wave3_entries())
    merged.update(wave4_entries())
    merged.update(wave5_entries())
    return merged


def _outlier_model() -> nn.Module:
    return _SmoothQuantOutlier().eval()


#: ``name -> entry`` for the whole corpus. Sorted for deterministic parametrization.
CORPUS: dict[str, CorpusEntry] = dict(sorted(_all_entries().items()))


def entry(name: str) -> CorpusEntry:
    return CORPUS[name]
