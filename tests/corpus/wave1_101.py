# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Wave 1 of the 101 named model architectures & compiler-stress patterns."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from corpus.builders import CorpusEntry


class _RepVGGBlock(nn.Module):
    def __init__(self, c: int = 16) -> None:
        super().__init__()
        self.conv3 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.bn3 = nn.BatchNorm2d(c)
        self.conv1 = nn.Conv2d(c, c, 1, padding=0, bias=False)
        self.bn1 = nn.BatchNorm2d(c)
        self.bn_id = nn.BatchNorm2d(c)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.bn3(self.conv3(x)) + self.bn1(self.conv1(x)) + self.bn_id(x))


class _Arch01RepVGG(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stem = _RepVGGBlock(16)
        self.stage = _RepVGGBlock(16)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.stage(self.stem(x))


class _Arch02ShuffleNetV2(nn.Module):
    def __init__(self, c: int = 16) -> None:
        super().__init__()
        half = c // 2
        self.branch = nn.Sequential(
            nn.Conv2d(half, half, 1, bias=False),
            nn.BatchNorm2d(half),
            nn.ReLU(),
            nn.Conv2d(half, half, 3, padding=1, groups=half, bias=False),
            nn.BatchNorm2d(half),
            nn.Conv2d(half, half, 1, bias=False),
            nn.BatchNorm2d(half),
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=1)
        out = torch.cat((x1, self.branch(x2)), dim=1)
        b, c, h, w = out.shape
        return out.view(b, 2, c // 2, h, w).transpose(1, 2).contiguous().view(b, c, h, w)


class _Arch03SwinWindow(nn.Module):
    def __init__(self, dim: int = 32, num_heads: int = 4, ws: int = 4) -> None:
        super().__init__()
        self.dim = dim
        self.nh = num_heads
        self.ws = ws
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.rel_bias = nn.Parameter(torch.randn(num_heads, ws * ws, ws * ws))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, h, w, c = x.shape
        x_in = x
        x = self.norm1(x)
        x = torch.roll(x, shifts=(-2, -2), dims=(1, 2))
        x = (
            x.view(b, h // self.ws, self.ws, w // self.ws, self.ws, c)
            .permute(0, 1, 3, 2, 4, 5)
            .reshape(-1, self.ws * self.ws, c)
        )
        qkv = self.qkv(x).reshape(-1, self.ws * self.ws, 3, self.nh, c // self.nh).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) * ((c // self.nh) ** -0.5) + self.rel_bias.unsqueeze(0)
        attn = F.softmax(attn, dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(-1, self.ws * self.ws, c)
        out = self.proj(out)
        out = (
            out.view(b, h // self.ws, w // self.ws, self.ws, self.ws, c)
            .permute(0, 1, 3, 2, 4, 5)
            .reshape(b, h, w, c)
        )
        out = torch.roll(out, shifts=(2, 2), dims=(1, 2))
        return x_in + out


class _Arch04DINOv2LayerScale(nn.Module):
    def __init__(self, dim: int = 32) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim * 2)
        self.fc2 = nn.Linear(dim * 2, dim)
        self.ls = nn.Parameter(torch.ones(dim) * 0.1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.fc2(F.gelu(self.fc1(self.norm(x)))) * self.ls


class _Arch05EVA02SwiGLU(nn.Module):
    def __init__(self, dim: int = 32, hidden: int = 64) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim, bias=False)
        self.v = nn.Linear(dim, dim)
        self.subln_attn = nn.LayerNorm(dim)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.w_gate = nn.Linear(dim, hidden)
        self.w_up = nn.Linear(dim, hidden)
        self.subln_mlp = nn.LayerNorm(hidden)
        self.w_down = nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        b, t, c = h.shape
        q = self.q(h).view(b, t, 4, c // 4).transpose(1, 2)
        k = self.k(h).view(b, t, 4, c // 4).transpose(1, 2)
        v = self.v(h).view(b, t, 4, c // 4).transpose(1, 2)
        a = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, t, c)
        x = x + self.proj(self.subln_attn(a))
        m = self.norm2(x)
        return x + self.w_down(self.subln_mlp(F.silu(self.w_gate(m)) * self.w_up(m)))


class _Arch06YOLOv8C2fSPPF(nn.Module):
    def __init__(self, c: int = 16) -> None:
        super().__init__()
        self.cv1 = nn.Sequential(nn.Conv2d(c, c, 1, bias=False), nn.BatchNorm2d(c), nn.SiLU())
        self.m1 = nn.Sequential(nn.Conv2d(c // 2, c // 2, 3, padding=1, bias=False), nn.BatchNorm2d(c // 2), nn.SiLU())
        self.cv2 = nn.Sequential(nn.Conv2d(3 * (c // 2), c, 1, bias=False), nn.BatchNorm2d(c), nn.SiLU())
        self.pool = nn.MaxPool2d(5, stride=1, padding=2)
        self.sppf_cv = nn.Sequential(nn.Conv2d(c * 4, c, 1, bias=False), nn.BatchNorm2d(c), nn.SiLU())
        self.bbox_head = nn.Conv2d(c, 4, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.cv1(x)
        y1, y2 = y.chunk(2, dim=1)
        c2f = self.cv2(torch.cat((y1, y2, self.m1(y2)), dim=1))
        p1 = self.pool(c2f)
        p2 = self.pool(p1)
        p3 = self.pool(p2)
        sppf = self.sppf_cv(torch.cat((c2f, p1, p2, p3), dim=1))
        return self.bbox_head(sppf)


class _Arch07DiTAdaLNZero(nn.Module):
    def __init__(self, dim: int = 32) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.ada(c).chunk(6, dim=-1)
        h = self.norm1(x) * (1.0 + scale_msa.unsqueeze(1)) + shift_msa.unsqueeze(1)
        qkv = self.qkv(h).reshape(x.shape[0], x.shape[1], 3, 4, 8).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(x.shape[0], x.shape[1], 32)
        x = x + gate_msa.unsqueeze(1) * self.proj(attn)
        h2 = self.norm2(x) * (1.0 + scale_mlp.unsqueeze(1)) + shift_mlp.unsqueeze(1)
        return x + gate_mlp.unsqueeze(1) * self.mlp(h2)


class _Arch08Qwen25GQABias(nn.Module):
    def __init__(self, dim: int = 32, n_heads: int = 4, n_kv_heads: int = 2) -> None:
        super().__init__()
        self.nh = n_heads
        self.n_kv = n_kv_heads
        self.hd = dim // n_heads
        self.norm = nn.RMSNorm(dim)
        self.q_proj = nn.Linear(dim, n_heads * self.hd, bias=True)
        self.k_proj = nn.Linear(dim, n_kv_heads * self.hd, bias=True)
        self.v_proj = nn.Linear(dim, n_kv_heads * self.hd, bias=True)
        self.o_proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, c = x.shape
        h = self.norm(x)
        q = self.q_proj(h).view(b, t, self.nh, self.hd).transpose(1, 2)
        k = self.k_proj(h).view(b, t, self.n_kv, self.hd).transpose(1, 2).repeat_interleave(self.nh // self.n_kv, dim=1)
        v = self.v_proj(h).view(b, t, self.n_kv, self.hd).transpose(1, 2).repeat_interleave(self.nh // self.n_kv, dim=1)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return x + self.o_proj(out.transpose(1, 2).reshape(b, t, c))


class _Arch09Gemma2Softcap(nn.Module):
    def __init__(self, dim: int = 32) -> None:
        super().__init__()
        self.norm = nn.RMSNorm(dim)
        self.fc1 = nn.Linear(dim, dim * 2, bias=False)
        self.fc2 = nn.Linear(dim * 2, dim, bias=False)
        self.cap = 30.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.fc2(F.gelu(self.fc1(self.norm(x))))
        return torch.tanh(h / self.cap) * self.cap


class _Arch10CondEarlyExit(nn.Module):
    def __init__(self, dim: int = 16) -> None:
        super().__init__()
        self.stem = nn.Linear(dim, dim)
        self.fast_head = nn.Linear(dim, 4)
        self.deep = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, 4))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.relu(self.stem(x))
        return torch.cond(
            h.mean() > 0.0,
            lambda t: self.fast_head(t),
            lambda t: self.deep(t),
            (h,),
        )


def wave1_entries() -> dict[str, CorpusEntry]:
    return {
        "arch01_repvgg_block": CorpusEntry(
            name="arch01_repvgg_block",
            family="vision_cnn",
            build=lambda: _Arch01RepVGG().eval(),
            input_shapes=((1, 16, 16, 16),),
            seed=21001,
        ),
        "arch02_shufflenetv2": CorpusEntry(
            name="arch02_shufflenetv2",
            family="vision_cnn",
            build=lambda: _Arch02ShuffleNetV2().eval(),
            input_shapes=((1, 16, 8, 8),),
            seed=21002,
        ),
        "arch03_swin_window": CorpusEntry(
            name="arch03_swin_window",
            family="attention",
            build=lambda: _Arch03SwinWindow().eval(),
            input_shapes=((1, 8, 8, 32),),
            seed=21003,
        ),
        "arch04_dinov2_layerscale": CorpusEntry(
            name="arch04_dinov2_layerscale",
            family="attention",
            build=lambda: _Arch04DINOv2LayerScale().eval(),
            input_shapes=((1, 8, 32),),
            seed=21004,
        ),
        "arch05_eva02_swiglu": CorpusEntry(
            name="arch05_eva02_swiglu",
            family="attention",
            build=lambda: _Arch05EVA02SwiGLU().eval(),
            input_shapes=((1, 8, 32),),
            seed=21005,
        ),
        "arch06_yolov8_c2f_sppf": CorpusEntry(
            name="arch06_yolov8_c2f_sppf",
            family="vision_cnn",
            build=lambda: _Arch06YOLOv8C2fSPPF().eval(),
            input_shapes=((1, 16, 16, 16),),
            seed=21006,
        ),
        "arch07_dit_adaln_zero": CorpusEntry(
            name="arch07_dit_adaln_zero",
            family="robotics",
            build=lambda: _Arch07DiTAdaLNZero().eval(),
            input_shapes=((1, 8, 32), (1, 32)),
            seed=21007,
        ),
        "arch08_qwen25_gqa_bias": CorpusEntry(
            name="arch08_qwen25_gqa_bias",
            family="attention",
            build=lambda: _Arch08Qwen25GQABias().eval(),
            input_shapes=((1, 8, 32),),
            seed=21008,
        ),
        "arch09_gemma2_rmsnorm_softcap": CorpusEntry(
            name="arch09_gemma2_rmsnorm_softcap",
            family="attention",
            build=lambda: _Arch09Gemma2Softcap().eval(),
            input_shapes=((1, 8, 32),),
            seed=21009,
        ),
        "arch10_cond_early_exit": CorpusEntry(
            name="arch10_cond_early_exit",
            family="optimization_targets",
            build=lambda: _Arch10CondEarlyExit().eval(),
            input_shapes=((1, 16),),
            seed=21010,
        ),
    }
