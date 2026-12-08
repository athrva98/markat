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
    }


def _outlier_model() -> nn.Module:
    return _SmoothQuantOutlier().eval()


#: ``name -> entry`` for the whole corpus. Sorted for deterministic parametrization.
CORPUS: dict[str, CorpusEntry] = dict(sorted(_entries().items()))


def entry(name: str) -> CorpusEntry:
    return CORPUS[name]
