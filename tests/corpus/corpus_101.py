# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""101 named model architectures and compiler-stress patterns."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.export import Dim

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

class _Arch11MobileNetV3SE(nn.Module):
    def __init__(self, c: int = 16) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(c, c * 2, 1, bias=False),
            nn.BatchNorm2d(c * 2),
            nn.Hardswish(),
            nn.Conv2d(c * 2, c * 2, 3, padding=1, groups=c * 2, bias=False),
            nn.BatchNorm2d(c * 2),
            nn.Hardswish(),
        )
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c * 2, c // 2, 1),
            nn.ReLU(),
            nn.Conv2d(c // 2, c * 2, 1),
            nn.Hardsigmoid(),
        )
        self.proj = nn.Sequential(nn.Conv2d(c * 2, c, 1, bias=False), nn.BatchNorm2d(c))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv(x)
        return x + self.proj(h * self.se(h))


class _GRN(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(1, 1, 1, dim))
        self.beta = nn.Parameter(torch.zeros(1, 1, 1, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gx = torch.norm(x, p=2, dim=(1, 2), keepdim=True)
        nx = gx / (gx.mean(dim=-1, keepdim=True) + 1e-6)
        return self.gamma * (x * nx) + self.beta + x


class _Arch12ConvNeXtV2GRN(nn.Module):
    def __init__(self, c: int = 16) -> None:
        super().__init__()
        self.dw = nn.Conv2d(c, c, 7, padding=3, groups=c)
        self.norm = nn.LayerNorm(c)
        self.pw1 = nn.Linear(c, c * 2)
        self.grn = _GRN(c * 2)
        self.pw2 = nn.Linear(c * 2, c)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.dw(x).permute(0, 2, 3, 1)
        h = self.norm(h)
        h = self.grn(F.gelu(self.pw1(h)))
        h = self.pw2(h).permute(0, 3, 1, 2)
        return x + h


class _ConvMixerLayer(nn.Module):
    def __init__(self, c: int = 16) -> None:
        super().__init__()
        self.dw = nn.Sequential(nn.Conv2d(c, c, 5, padding=2, groups=c), nn.GELU(), nn.BatchNorm2d(c))
        self.pw = nn.Sequential(nn.Conv2d(c, c, 1), nn.GELU(), nn.BatchNorm2d(c))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pw(x + self.dw(x))


class _Arch13ConvMixer(nn.Module):
    def __init__(self, c: int = 16) -> None:
        super().__init__()
        self.blocks = nn.Sequential(_ConvMixerLayer(c), _ConvMixerLayer(c), _ConvMixerLayer(c))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.blocks(x).mean(dim=(2, 3))


class _Arch14MaxViTBlockGrid(nn.Module):
    def __init__(self, c: int = 16, ws: int = 4) -> None:
        super().__init__()
        self.ws = ws
        self.norm1 = nn.LayerNorm(c)
        self.qkv_blk = nn.Linear(c, c * 3)
        self.proj_blk = nn.Linear(c, c)
        self.norm2 = nn.LayerNorm(c)
        self.qkv_grd = nn.Linear(c, c * 3)
        self.proj_grd = nn.Linear(c, c)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, h, w, c = x.shape
        p = self.ws
        hb, wb = h // p, w // p
        xb = self.norm1(x).view(b, hb, p, wb, p, c).permute(0, 1, 3, 2, 4, 5).reshape(-1, p * p, c)
        qkv = self.qkv_blk(xb).reshape(-1, p * p, 3, 2, c // 2).permute(2, 0, 3, 1, 4)
        ab = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2]).transpose(1, 2).reshape(-1, p * p, c)
        x = x + self.proj_blk(ab).view(b, hb, wb, p, p, c).permute(0, 1, 3, 2, 4, 5).reshape(b, h, w, c)

        xg = self.norm2(x).view(b, p, hb, p, wb, c).permute(0, 2, 4, 1, 3, 5).reshape(-1, p * p, c)
        qkvg = self.qkv_grd(xg).reshape(-1, p * p, 3, 2, c // 2).permute(2, 0, 3, 1, 4)
        ag = F.scaled_dot_product_attention(qkvg[0], qkvg[1], qkvg[2]).transpose(1, 2).reshape(-1, p * p, c)
        return x + self.proj_grd(ag).view(b, hb, wb, p, p, c).permute(0, 3, 1, 4, 2, 5).reshape(b, h, w, c)


class _Arch15SegFormerMixFFN(nn.Module):
    def __init__(self, c: int = 16) -> None:
        super().__init__()
        self.fc1 = nn.Linear(c, c * 2)
        self.dw = nn.Conv2d(c * 2, c * 2, 3, padding=1, groups=c * 2)
        self.fc2 = nn.Linear(c * 2, c)
        self.head = nn.Conv2d(c, 4, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        t = x.flatten(2).transpose(1, 2)
        t = self.fc1(t).transpose(1, 2).view(b, c * 2, h, w)
        t = F.gelu(self.dw(t)).flatten(2).transpose(1, 2)
        t = self.fc2(t).transpose(1, 2).view(b, c, h, w)
        return F.interpolate(self.head(x + t), scale_factor=2.0, mode="bilinear", align_corners=False)


class _Arch16BEVFormerMulticam(nn.Module):
    def __init__(self, c: int = 16) -> None:
        super().__init__()
        self.cams = nn.ModuleList(
            [nn.Sequential(nn.Conv2d(3, c, 3, padding=1, bias=False), nn.GroupNorm(4, c), nn.SiLU()) for _ in range(4)]
        )
        self.register_buffer("grid", torch.zeros(1, 4, 4, 2))
        self.pose_head = nn.Linear(c, 6)

    def forward(self, c0: torch.Tensor, c1: torch.Tensor, c2: torch.Tensor, c3: torch.Tensor) -> torch.Tensor:
        feats = [cam(ci) for cam, ci in zip(self.cams, (c0, c1, c2, c3))]
        sampled = sum(F.grid_sample(f, self.grid, align_corners=False) for f in feats)
        return self.pose_head(sampled.mean(dim=(2, 3)))


class _Arch17PSMNetStereo(nn.Module):
    def __init__(self, c: int = 8) -> None:
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU())
        self.cost3d = nn.Sequential(nn.Conv3d(c * 2, c, 3, padding=1, bias=False), nn.BatchNorm3d(c), nn.ReLU())
        self.disp = nn.Conv3d(c, 1, 1)

    def forward(self, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        fl = self.stem(left)
        fr = self.stem(right)
        vol = torch.stack([torch.cat((fl, fr), dim=1) for _ in range(4)], dim=2)
        return self.disp(self.cost3d(vol)).squeeze(1)


class _Arch18RAFTConvGRU(nn.Module):
    def __init__(self, c: int = 8) -> None:
        super().__init__()
        self.enc = nn.Sequential(nn.Conv2d(3, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU())
        self.gru_z = nn.Conv2d(c * 2, c, 3, padding=1)
        self.gru_h = nn.Conv2d(c * 2, c, 3, padding=1)
        self.flow_head = nn.Conv2d(c, 2, 1)

    def forward(self, img1: torch.Tensor, img2: torch.Tensor) -> torch.Tensor:
        f1 = self.enc(img1)
        f2 = self.enc(img2)
        h = f1
        for _ in range(3):
            cat = torch.cat((h, f2), dim=1)
            z = torch.sigmoid(self.gru_z(cat))
            h_tilde = torch.tanh(self.gru_h(cat))
            h = (1.0 - z) * h + z * h_tilde
        return self.flow_head(h)


class _Arch19MambaSSM(nn.Module):
    def __init__(self, d: int = 16) -> None:
        super().__init__()
        self.norm = nn.RMSNorm(d)
        self.in_proj = nn.Linear(d, d * 2, bias=False)
        self.conv1d = nn.Conv1d(d, d, 3, padding=2, groups=d)
        self.dt_proj = nn.Linear(d, d)
        self.out_proj = nn.Linear(d, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        x_b, z = self.in_proj(h).chunk(2, dim=-1)
        x_c = F.silu(self.conv1d(x_b.transpose(1, 2))[:, :, :4].transpose(1, 2))
        dt = F.softplus(self.dt_proj(x_c))
        state = torch.zeros((1, 16), dtype=x_c.dtype, device=x_c.device)
        outs = []
        for t in range(4):
            state = torch.exp(-dt[:, t]) * state + x_c[:, t]
            outs.append(state)
        return x + self.out_proj(torch.stack(outs, dim=1) * F.silu(z))


class _Arch20Phi35PreFused(nn.Module):
    def __init__(self, d: int = 32, h: int = 64) -> None:
        super().__init__()
        self.norm1 = nn.RMSNorm(d)
        self.qkv_proj = nn.Linear(d, d * 3, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)
        self.norm2 = nn.RMSNorm(d)
        self.gate_up_proj = nn.Linear(d, h * 2, bias=False)
        self.down_proj = nn.Linear(h, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, c = x.shape
        q, k, v = self.qkv_proj(self.norm1(x)).chunk(3, dim=-1)
        q = q.view(b, t, 4, c // 4).transpose(1, 2)
        k = k.view(b, t, 4, c // 4).transpose(1, 2)
        v = v.view(b, t, 4, c // 4).transpose(1, 2)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(b, t, c)
        x = x + self.o_proj(a)
        gate, up = self.gate_up_proj(self.norm2(x)).chunk(2, dim=-1)
        return x + self.down_proj(F.silu(gate) * up)


class _Arch21ConformerASR(nn.Module):
    def __init__(self, d: int = 16) -> None:
        super().__init__()
        self.ffn1 = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d * 2), nn.SiLU(), nn.Linear(d * 2, d))
        self.attn_norm = nn.LayerNorm(d)
        self.mha = nn.MultiheadAttention(d, 4, batch_first=True)
        self.conv_norm = nn.LayerNorm(d)
        self.pw1 = nn.Conv1d(d, d * 2, 1)
        self.dw = nn.Conv1d(d, d, 3, padding=1, groups=d, bias=False)
        self.bn = nn.BatchNorm1d(d)
        self.pw2 = nn.Conv1d(d, d, 1)
        self.ffn2 = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d * 2), nn.SiLU(), nn.Linear(d * 2, d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + 0.5 * self.ffn1(x)
        h = self.attn_norm(x)
        x = x + self.mha(h, h, h, need_weights=False)[0]
        c = self.conv_norm(x).transpose(1, 2)
        c = F.glu(self.pw1(c), dim=1)
        c = self.pw2(F.silu(self.bn(self.dw(c)))).transpose(1, 2)
        x = x + c
        return x + 0.5 * self.ffn2(x)


class _Arch22AlphaFoldTriMul(nn.Module):
    def __init__(self, c: int = 16) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(c)
        self.a_proj = nn.Linear(c, c)
        self.b_proj = nn.Linear(c, c)
        self.g_proj = nn.Linear(c, c)
        self.out_norm = nn.LayerNorm(c)
        self.out_proj = nn.Linear(c, c)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        z_in = z
        z = self.norm(z)
        a = self.a_proj(z) * torch.sigmoid(self.g_proj(z))
        b = self.b_proj(z) * torch.sigmoid(self.g_proj(z))
        out = torch.einsum("bikc,bjkc->bijc", a, b)
        return z_in + self.out_proj(self.out_norm(out))


class _Arch23WhileLoopACT(nn.Module):
    def __init__(self, d: int = 16) -> None:
        super().__init__()
        self.step_net = nn.Sequential(nn.Linear(d, d), nn.Tanh())
        self.head = nn.Linear(d, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        i0 = torch.tensor(0)

        def cond(i: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
            return i < 3

        def body(i: torch.Tensor, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            return i + 1, h + 0.1 * self.step_net(h)

        _, h_final = torch.while_loop(cond, body, (i0, x))
        return self.head(h_final)


class _Arch24OutlierSmoothQuant(nn.Module):
    def __init__(self, d: int = 32) -> None:
        super().__init__()
        self.fc1 = nn.Linear(d, d)
        self.fc2 = nn.Linear(d, d)
        with torch.no_grad():
            self.fc1.weight[:, 0] *= 32.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


class _Arch25NonTileAlignedQDQ(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(13, 27, 3, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(27)
        self.fc = nn.Linear(27, 37)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.bn(self.conv(x))).mean(dim=(2, 3))
        return self.fc(h)


def wave2_entries() -> dict[str, CorpusEntry]:
    return {
        "arch11_mobilenetv3_se": CorpusEntry(
            name="arch11_mobilenetv3_se",
            family="vision_cnn",
            build=lambda: _Arch11MobileNetV3SE().eval(),
            input_shapes=((1, 16, 8, 8),),
            seed=21011,
        ),
        "arch12_convnextv2_grn": CorpusEntry(
            name="arch12_convnextv2_grn",
            family="vision_cnn",
            build=lambda: _Arch12ConvNeXtV2GRN().eval(),
            input_shapes=((1, 16, 8, 8),),
            seed=21012,
        ),
        "arch13_convmixer": CorpusEntry(
            name="arch13_convmixer",
            family="vision_cnn",
            build=lambda: _Arch13ConvMixer().eval(),
            input_shapes=((1, 16, 8, 8),),
            seed=21013,
        ),
        "arch14_maxvit_block_grid": CorpusEntry(
            name="arch14_maxvit_block_grid",
            family="attention",
            build=lambda: _Arch14MaxViTBlockGrid().eval(),
            input_shapes=((1, 8, 8, 16),),
            seed=21014,
        ),
        "arch15_segformer_mixffn": CorpusEntry(
            name="arch15_segformer_mixffn",
            family="vision_cnn",
            build=lambda: _Arch15SegFormerMixFFN().eval(),
            input_shapes=((1, 16, 8, 8),),
            seed=21015,
        ),
        "arch16_bevformer_multicam": CorpusEntry(
            name="arch16_bevformer_multicam",
            family="robotics",
            build=lambda: _Arch16BEVFormerMulticam().eval(),
            input_shapes=((1, 3, 8, 8),) * 4,
            seed=21016,
        ),
        "arch17_psmnet_stereo": CorpusEntry(
            name="arch17_psmnet_stereo",
            family="vision_cnn",
            build=lambda: _Arch17PSMNetStereo().eval(),
            input_shapes=((1, 3, 8, 8), (1, 3, 8, 8)),
            seed=21017,
        ),
        "arch18_raft_convgru": CorpusEntry(
            name="arch18_raft_convgru",
            family="robotics",
            build=lambda: _Arch18RAFTConvGRU().eval(),
            input_shapes=((1, 3, 8, 8), (1, 3, 8, 8)),
            seed=21018,
        ),
        "arch19_mamba_ssm_scan": CorpusEntry(
            name="arch19_mamba_ssm_scan",
            family="sequence_1d",
            build=lambda: _Arch19MambaSSM().eval(),
            input_shapes=((1, 4, 16),),
            seed=21019,
        ),
        "arch20_phi35_prefused_qkv": CorpusEntry(
            name="arch20_phi35_prefused_qkv",
            family="attention",
            build=lambda: _Arch20Phi35PreFused().eval(),
            input_shapes=((1, 8, 32),),
            seed=21020,
        ),
        "arch21_conformer_asr": CorpusEntry(
            name="arch21_conformer_asr",
            family="sequence_1d",
            build=lambda: _Arch21ConformerASR().eval(),
            input_shapes=((1, 8, 16),),
            seed=21021,
        ),
        "arch22_alphafold_tri_mul": CorpusEntry(
            name="arch22_alphafold_tri_mul",
            family="optimization_targets",
            build=lambda: _Arch22AlphaFoldTriMul().eval(),
            input_shapes=((1, 6, 6, 16),),
            seed=21022,
        ),
        "arch23_while_loop_act": CorpusEntry(
            name="arch23_while_loop_act",
            family="optimization_targets",
            build=lambda: _Arch23WhileLoopACT().eval(),
            input_shapes=((1, 16),),
            seed=21023,
        ),
        "arch24_outlier_smoothquant_int8": CorpusEntry(
            name="arch24_outlier_smoothquant_int8",
            family="optimization_targets",
            build=lambda: _Arch24OutlierSmoothQuant().eval(),
            input_shapes=((4, 32),),
            config_kind="smoothquant",
            seed=21024,
        ),
        "arch25_non_tile_aligned_qdq": CorpusEntry(
            name="arch25_non_tile_aligned_qdq",
            family="optimization_targets",
            build=lambda: _Arch25NonTileAlignedQDQ().eval(),
            input_shapes=((2, 13, 8, 8),),
            seed=21025,
        ),
    }

class _Arch26GhostNet(nn.Module):
    def __init__(self, c: int = 16) -> None:
        super().__init__()
        self.primary = nn.Sequential(nn.Conv2d(c, c // 2, 1, bias=False), nn.BatchNorm2d(c // 2), nn.ReLU())
        self.cheap = nn.Sequential(
            nn.Conv2d(c // 2, c // 2, 3, padding=1, groups=c // 2, bias=False),
            nn.BatchNorm2d(c // 2),
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        p = self.primary(x)
        return torch.cat((p, self.cheap(p)), dim=1)


class _Arch27ResNeXtGrouped(nn.Module):
    def __init__(self, c: int = 32) -> None:
        super().__init__()
        self.c1 = nn.Sequential(nn.Conv2d(c, c, 1, bias=False), nn.BatchNorm2d(c), nn.ReLU())
        self.c2 = nn.Sequential(nn.Conv2d(c, c, 3, padding=1, groups=8, bias=False), nn.BatchNorm2d(c), nn.ReLU())
        self.c3 = nn.Sequential(nn.Conv2d(c, c, 1, bias=False), nn.BatchNorm2d(c))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(x + self.c3(self.c2(self.c1(x))))


class _Arch28DenseNetConcat(nn.Module):
    def __init__(self, c: int = 8) -> None:
        super().__init__()
        self.l1 = nn.Sequential(nn.BatchNorm2d(c), nn.ReLU(), nn.Conv2d(c, c, 3, padding=1, bias=False))
        self.l2 = nn.Sequential(nn.BatchNorm2d(c * 2), nn.ReLU(), nn.Conv2d(c * 2, c, 3, padding=1, bias=False))
        self.l3 = nn.Sequential(nn.BatchNorm2d(c * 3), nn.ReLU(), nn.Conv2d(c * 3, c, 3, padding=1, bias=False))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = torch.cat((x, self.l1(x)), dim=1)
        x2 = torch.cat((x1, self.l2(x1)), dim=1)
        return torch.cat((x2, self.l3(x2)), dim=1)


class _Arch29HRNetMultiScale(nn.Module):
    def __init__(self, c: int = 16) -> None:
        super().__init__()
        self.hi = nn.Sequential(nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU())
        self.lo = nn.Sequential(nn.Conv2d(c, c, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU())
        self.lo_to_hi = nn.Sequential(nn.Conv2d(c, c, 1, bias=False), nn.BatchNorm2d(c))
        self.hi_to_lo = nn.Sequential(nn.Conv2d(c, c, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(c))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.hi(x)
        l = self.lo(x)
        h_out = F.relu(h + F.interpolate(self.lo_to_hi(l), size=h.shape[-2:], mode="bilinear", align_corners=False))
        l_out = F.relu(l + self.hi_to_lo(h))
        return h_out, l_out


class _Arch30NFNetWSConv(nn.Module):
    def __init__(self, c: int = 16) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(c, c, 3, padding=1)
        self.conv2 = nn.Conv2d(c, c, 3, padding=1)
        self.alpha = 0.2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.conv1(x)) * 1.7015
        return x + self.alpha * F.gelu(self.conv2(h))


class _Arch31DeiTDistilled(nn.Module):
    def __init__(self, d: int = 32) -> None:
        super().__init__()
        self.cls_tok = nn.Parameter(torch.randn(1, 1, d))
        self.dist_tok = nn.Parameter(torch.randn(1, 1, d))
        self.norm = nn.LayerNorm(d)
        self.mha = nn.MultiheadAttention(d, 4, batch_first=True)
        self.head = nn.Linear(d, 10)
        self.head_dist = nn.Linear(d, 10)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b = x.shape[0]
        tokens = torch.cat((self.cls_tok.expand(b, -1, -1), self.dist_tok.expand(b, -1, -1), x), dim=1)
        h = self.norm(tokens)
        out = tokens + self.mha(h, h, h, need_weights=False)[0]
        return self.head(out[:, 0]), self.head_dist(out[:, 1])


class _Arch32PVTv2SRA(nn.Module):
    def __init__(self, c: int = 32) -> None:
        super().__init__()
        self.sr = nn.Conv2d(c, c, 2, stride=2)
        self.norm = nn.LayerNorm(c)
        self.q = nn.Linear(c, c)
        self.kv = nn.Linear(c, c * 2)
        self.proj = nn.Linear(c, c)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        q_in = x.flatten(2).transpose(1, 2)
        kv_in = self.norm(self.sr(x).flatten(2).transpose(1, 2))
        q = self.q(q_in).view(b, h * w, 4, c // 4).transpose(1, 2)
        kv = self.kv(kv_in).view(b, -1, 2, 4, c // 4).permute(2, 0, 3, 1, 4)
        out = F.scaled_dot_product_attention(q, kv[0], kv[1]).transpose(1, 2).reshape(b, h * w, c)
        return (q_in + self.proj(out)).transpose(1, 2).view(b, c, h, w)


class _Arch33CoAtNetHybrid(nn.Module):
    def __init__(self, c: int = 16) -> None:
        super().__init__()
        self.mbconv = nn.Sequential(
            nn.Conv2d(c, c * 2, 1, bias=False),
            nn.BatchNorm2d(c * 2),
            nn.GELU(),
            nn.Conv2d(c * 2, c, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c),
        )
        self.norm = nn.LayerNorm(c)
        self.mha = nn.MultiheadAttention(c, 4, batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.mbconv(x).flatten(2).transpose(1, 2)
        hn = self.norm(h)
        return h + self.mha(hn, hn, hn, need_weights=False)[0]


class _Arch34PoolFormer(nn.Module):
    def __init__(self, c: int = 16) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(1, c)
        self.pool = nn.AvgPool2d(3, stride=1, padding=1, count_include_pad=False)
        self.norm2 = nn.GroupNorm(1, c)
        self.mlp = nn.Sequential(nn.Conv2d(c, c * 2, 1), nn.GELU(), nn.Conv2d(c * 2, c, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + (self.pool(self.norm1(x)) - x)
        return x + self.mlp(self.norm2(x))


class _Arch35CrossViTDual(nn.Module):
    def __init__(self, d: int = 16) -> None:
        super().__init__()
        self.q_s = nn.Linear(d, d)
        self.k_l = nn.Linear(d, d)
        self.v_l = nn.Linear(d, d)
        self.proj = nn.Linear(d, d)

    def forward(self, x_small: torch.Tensor, x_large: torch.Tensor) -> torch.Tensor:
        b, _, c = x_small.shape
        q = self.q_s(x_small[:, :1]).view(b, 1, 2, c // 2).transpose(1, 2)
        k = self.k_l(x_large).view(b, -1, 2, c // 2).transpose(1, 2)
        v = self.v_l(x_large).view(b, -1, 2, c // 2).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, 1, c)
        return x_small[:, :1] + self.proj(out)


class _Arch36DaViTDual(nn.Module):
    def __init__(self, d: int = 16) -> None:
        super().__init__()
        self.qkv_s = nn.Linear(d, d * 3)
        self.qkv_c = nn.Linear(d, d * 3)
        self.proj = nn.Linear(d, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        qs, ks, vs = self.qkv_s(x).chunk(3, dim=-1)
        x = x + F.scaled_dot_product_attention(
            qs.view(b, n, 2, c // 2).transpose(1, 2),
            ks.view(b, n, 2, c // 2).transpose(1, 2),
            vs.view(b, n, 2, c // 2).transpose(1, 2),
        ).transpose(1, 2).reshape(b, n, c)
        qc, kc, vc = self.qkv_c(x).chunk(3, dim=-1)
        # Channel-group transpose attention: attend over N instead of C
        ac = F.scaled_dot_product_attention(
            qc.transpose(1, 2).view(b, 2, c // 2, n),
            kc.transpose(1, 2).view(b, 2, c // 2, n),
            vc.transpose(1, 2).view(b, 2, c // 2, n),
        ).reshape(b, c, n).transpose(1, 2)
        return x + self.proj(ac)


class _Arch37RTDETRHybrid(nn.Module):
    def __init__(self, c: int = 16) -> None:
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.SiLU())
        self.aifi = nn.MultiheadAttention(c, 4, batch_first=True)
        self.lat = nn.Conv2d(c, c, 1)
        self.bbox_head = nn.Linear(c, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.stem(x)
        b, c, h, w = f.shape
        seq = f.flatten(2).transpose(1, 2)
        enc = seq + self.aifi(seq, seq, seq, need_weights=False)[0]
        feat = self.lat(enc.transpose(1, 2).view(b, c, h, w))
        return self.bbox_head(feat.mean(dim=(2, 3)))


class _Arch38DETRQueries(nn.Module):
    def __init__(self, d: int = 16, n_q: int = 6) -> None:
        super().__init__()
        self.queries = nn.Parameter(torch.randn(1, n_q, d))
        self.cross = nn.MultiheadAttention(d, 4, batch_first=True)
        self.bbox_head = nn.Linear(d, 4)

    def forward(self, mem: torch.Tensor) -> torch.Tensor:
        q = self.queries.expand(mem.shape[0], -1, -1)
        out = q + self.cross(q, mem, mem, need_weights=False)[0]
        return self.bbox_head(out)


class _Arch39Mask2FormerDynMask(nn.Module):
    def __init__(self, d: int = 16) -> None:
        super().__init__()
        self.q_proj = nn.Linear(d, d)
        self.k_proj = nn.Linear(d, d)
        self.v_proj = nn.Linear(d, d)
        self.mask_head = nn.Linear(d, 12)

    def forward(self, q: torch.Tensor, mem: torch.Tensor) -> torch.Tensor:
        # Dynamic attention mask predicted from queries
        attn_mask = (self.mask_head(q) > 0.0).unsqueeze(1)  # (B, 1, Q, K)
        b, nq, c = q.shape
        qh = self.q_proj(q).view(b, nq, 2, c // 2).transpose(1, 2)
        kh = self.k_proj(mem).view(b, -1, 2, c // 2).transpose(1, 2)
        vh = self.v_proj(mem).view(b, -1, 2, c // 2).transpose(1, 2)
        return F.scaled_dot_product_attention(qh, kh, vh, attn_mask=attn_mask).transpose(1, 2).reshape(b, nq, c)


class _Arch40SAMTwoWay(nn.Module):
    def __init__(self, d: int = 16) -> None:
        super().__init__()
        self.p2i = nn.MultiheadAttention(d, 4, batch_first=True)
        self.i2p = nn.MultiheadAttention(d, 4, batch_first=True)
        self.up = nn.Sequential(nn.ConvTranspose2d(d, d, 2, stride=2, bias=False), nn.BatchNorm2d(d), nn.GELU())

    def forward(self, prompt: torch.Tensor, img: torch.Tensor) -> torch.Tensor:
        b, c, h, w = img.shape
        iseq = img.flatten(2).transpose(1, 2)
        p = prompt + self.p2i(prompt, iseq, iseq, need_weights=False)[0]
        iseq = iseq + self.i2p(iseq, p, p, need_weights=False)[0]
        return self.up(iseq.transpose(1, 2).view(b, c, h, w))


class _Arch41DeepLabV3ASPP(nn.Module):
    def __init__(self, c: int = 16) -> None:
        super().__init__()
        self.b0 = nn.Sequential(nn.Conv2d(c, c, 1, bias=False), nn.BatchNorm2d(c), nn.ReLU())
        self.b1 = nn.Sequential(nn.Conv2d(c, c, 3, padding=2, dilation=2, bias=False), nn.BatchNorm2d(c), nn.ReLU())
        self.b2 = nn.Sequential(nn.Conv2d(c, c, 3, padding=4, dilation=4, bias=False), nn.BatchNorm2d(c), nn.ReLU())
        self.proj = nn.Sequential(nn.Conv2d(c * 3, c, 1, bias=False), nn.BatchNorm2d(c), nn.ReLU())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(torch.cat((self.b0(x), self.b1(x), self.b2(x)), dim=1))


class _Arch42PointPillarsScatter(nn.Module):
    def __init__(self, c: int = 16) -> None:
        super().__init__()
        self.pfn = nn.Sequential(nn.Linear(4, c, bias=False), nn.BatchNorm1d(c), nn.ReLU())
        self.backbone = nn.Sequential(nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU())
        self.bbox_head = nn.Conv2d(c, 7, 1)

    def forward(self, pts: torch.Tensor) -> torch.Tensor:
        # pts: (N, 4) -> hash coords to flat indices into 4x4 BEV grid
        idx = (pts[:, 0].abs() * 3.0).long() % 16
        feat = self.pfn(pts)
        bev = torch.zeros(16, feat.shape[1], dtype=feat.dtype, device=feat.device)
        bev = bev.index_add(0, idx, feat)
        bev_img = bev.t().view(1, feat.shape[1], 4, 4)
        return self.bbox_head(self.backbone(bev_img))


class _Arch43BEVDetLSS(nn.Module):
    def __init__(self, c: int = 8, d_bins: int = 4) -> None:
        super().__init__()
        self.c = c
        self.d_bins = d_bins
        self.net = nn.Conv2d(3, c + d_bins, 3, padding=1)
        self.bev_conv = nn.Conv2d(c * d_bins, c, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.net(x)
        depth = F.softmax(out[:, : self.d_bins], dim=1)
        feat = out[:, self.d_bins :]
        frustum = torch.einsum("bdhw,bchw->bcdhw", depth, feat).flatten(1, 2)
        return self.bev_conv(frustum)


class _Arch44FlashOccBEV(nn.Module):
    def __init__(self, c: int = 16, z_bins: int = 4, classes: int = 3) -> None:
        super().__init__()
        self.z_bins = z_bins
        self.classes = classes
        self.conv = nn.Sequential(nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU())
        self.occ_head = nn.Conv2d(c, z_bins * classes, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, _, h, w = x.shape
        out = self.occ_head(self.conv(x))
        return out.view(b, self.classes, self.z_bins, h, w).permute(0, 3, 4, 2, 1)


class _Arch45DepthAnythingDPT(nn.Module):
    def __init__(self, d: int = 16) -> None:
        super().__init__()
        self.up = nn.Sequential(nn.ConvTranspose2d(d, d, 2, stride=2, bias=False), nn.BatchNorm2d(d), nn.ReLU())
        self.depth_head = nn.Conv2d(d, 1, 3, padding=1)

    def forward(self, f1: torch.Tensor, f2: torch.Tensor) -> torch.Tensor:
        h = self.up(f1) + F.interpolate(f2, scale_factor=2.0, mode="bilinear", align_corners=False)
        return F.relu(self.depth_head(h))


def wave3_entries() -> dict[str, CorpusEntry]:
    return {
        "arch26_ghostnet_branch": CorpusEntry(
            name="arch26_ghostnet_branch",
            family="vision_cnn",
            build=lambda: _Arch26GhostNet().eval(),
            input_shapes=((1, 16, 8, 8),),
            seed=21026,
        ),
        "arch27_resnext_grouped": CorpusEntry(
            name="arch27_resnext_grouped",
            family="vision_cnn",
            build=lambda: _Arch27ResNeXtGrouped().eval(),
            input_shapes=((1, 32, 8, 8),),
            seed=21027,
        ),
        "arch28_densenet_concat": CorpusEntry(
            name="arch28_densenet_concat",
            family="vision_cnn",
            build=lambda: _Arch28DenseNetConcat().eval(),
            input_shapes=((1, 8, 8, 8),),
            seed=21028,
        ),
        "arch29_hrnet_multiscale": CorpusEntry(
            name="arch29_hrnet_multiscale",
            family="vision_cnn",
            build=lambda: _Arch29HRNetMultiScale().eval(),
            input_shapes=((1, 16, 8, 8),),
            seed=21029,
        ),
        "arch30_nfnet_wsconv": CorpusEntry(
            name="arch30_nfnet_wsconv",
            family="vision_cnn",
            build=lambda: _Arch30NFNetWSConv().eval(),
            input_shapes=((1, 16, 8, 8),),
            seed=21030,
        ),
        "arch31_deit_distilled": CorpusEntry(
            name="arch31_deit_distilled",
            family="attention",
            build=lambda: _Arch31DeiTDistilled().eval(),
            input_shapes=((1, 8, 32),),
            seed=21031,
        ),
        "arch32_pvtv2_sra": CorpusEntry(
            name="arch32_pvtv2_sra",
            family="attention",
            build=lambda: _Arch32PVTv2SRA().eval(),
            input_shapes=((1, 32, 8, 8),),
            seed=21032,
        ),
        "arch33_coatnet_hybrid": CorpusEntry(
            name="arch33_coatnet_hybrid",
            family="attention",
            build=lambda: _Arch33CoAtNetHybrid().eval(),
            input_shapes=((1, 16, 8, 8),),
            seed=21033,
        ),
        "arch34_poolformer_meta": CorpusEntry(
            name="arch34_poolformer_meta",
            family="vision_cnn",
            build=lambda: _Arch34PoolFormer().eval(),
            input_shapes=((1, 16, 8, 8),),
            seed=21034,
        ),
        "arch35_crossvit_dual": CorpusEntry(
            name="arch35_crossvit_dual",
            family="attention",
            build=lambda: _Arch35CrossViTDual().eval(),
            input_shapes=((1, 4, 16), (1, 8, 16)),
            seed=21035,
        ),
        "arch36_davit_dual": CorpusEntry(
            name="arch36_davit_dual",
            family="attention",
            build=lambda: _Arch36DaViTDual().eval(),
            input_shapes=((1, 8, 16),),
            seed=21036,
        ),
        "arch37_rtdetr_hybrid": CorpusEntry(
            name="arch37_rtdetr_hybrid",
            family="robotics",
            build=lambda: _Arch37RTDETRHybrid().eval(),
            input_shapes=((1, 3, 8, 8),),
            seed=21037,
        ),
        "arch38_detr_queries": CorpusEntry(
            name="arch38_detr_queries",
            family="attention",
            build=lambda: _Arch38DETRQueries().eval(),
            input_shapes=((1, 12, 16),),
            seed=21038,
        ),
        "arch39_mask2former_dynmask": CorpusEntry(
            name="arch39_mask2former_dynmask",
            family="attention",
            build=lambda: _Arch39Mask2FormerDynMask().eval(),
            input_shapes=((1, 6, 16), (1, 12, 16)),
            seed=21039,
        ),
        "arch40_sam_twoway": CorpusEntry(
            name="arch40_sam_twoway",
            family="attention",
            build=lambda: _Arch40SAMTwoWay().eval(),
            input_shapes=((1, 4, 16), (1, 16, 4, 4)),
            seed=21040,
        ),
        "arch41_deeplabv3_aspp": CorpusEntry(
            name="arch41_deeplabv3_aspp",
            family="vision_cnn",
            build=lambda: _Arch41DeepLabV3ASPP().eval(),
            input_shapes=((1, 16, 8, 8),),
            seed=21041,
        ),
        "arch42_pointpillars_scatter": CorpusEntry(
            name="arch42_pointpillars_scatter",
            family="robotics",
            build=lambda: _Arch42PointPillarsScatter().eval(),
            input_shapes=((12, 4),),
            seed=21042,
        ),
        "arch43_bevdet_lss": CorpusEntry(
            name="arch43_bevdet_lss",
            family="robotics",
            build=lambda: _Arch43BEVDetLSS().eval(),
            input_shapes=((1, 3, 8, 8),),
            seed=21043,
        ),
        "arch44_flashocc_bev": CorpusEntry(
            name="arch44_flashocc_bev",
            family="robotics",
            build=lambda: _Arch44FlashOccBEV().eval(),
            input_shapes=((1, 16, 4, 4),),
            seed=21044,
        ),
        "arch45_depth_anything_dpt": CorpusEntry(
            name="arch45_depth_anything_dpt",
            family="robotics",
            build=lambda: _Arch45DepthAnythingDPT().eval(),
            input_shapes=((1, 16, 4, 4), (1, 16, 4, 4)),
            seed=21045,
        ),
    }

class _Arch46MiDaSInvDepth(nn.Module):
    def __init__(self, c: int = 16) -> None:
        super().__init__()
        self.s1 = nn.Conv2d(c, c, 3, padding=1)
        self.s2 = nn.Conv2d(c, c, 3, padding=1)
        self.depth_head = nn.Sequential(nn.Conv2d(c, c // 2, 3, padding=1), nn.ReLU(), nn.Conv2d(c // 2, 1, 1))

    def forward(self, f1: torch.Tensor, f2: torch.Tensor) -> torch.Tensor:
        h = self.s1(f1) + F.interpolate(self.s2(f2), size=f1.shape[-2:], mode="bilinear", align_corners=False)
        return F.relu(self.depth_head(h))


class _Arch47UniMatchCross(nn.Module):
    def __init__(self, d: int = 16) -> None:
        super().__init__()
        self.enc = nn.Sequential(nn.Conv2d(3, d, 3, padding=1, bias=False), nn.BatchNorm2d(d), nn.ReLU())
        self.q_proj = nn.Linear(d, d)
        self.k_proj = nn.Linear(d, d)
        self.v_proj = nn.Linear(d, d)

    def forward(self, img1: torch.Tensor, img2: torch.Tensor) -> torch.Tensor:
        f1 = self.enc(img1).flatten(2).transpose(1, 2)
        f2 = self.enc(img2).flatten(2).transpose(1, 2)
        b, n, c = f1.shape
        q = self.q_proj(f1).view(b, n, 2, c // 2).transpose(1, 2)
        k = self.k_proj(f2).view(b, n, 2, c // 2).transpose(1, 2)
        v = self.v_proj(f2).view(b, n, 2, c // 2).transpose(1, 2)
        return F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, c)


class _Arch48InstantNGPMLP(nn.Module):
    def __init__(self, table_size: int = 64, feat_dim: int = 8) -> None:
        super().__init__()
        self.table = nn.Parameter(torch.randn(table_size, feat_dim))
        self.mlp = nn.Sequential(nn.Linear(feat_dim, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 4))

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        idx = (coords.abs().sum(dim=-1) * 7.0).long() % self.table.shape[0]
        feats = F.embedding(idx, self.table)
        return self.mlp(feats)


class _Arch49MipNeRFIPE(nn.Module):
    def __init__(self, d_in: int = 3, hidden: int = 32) -> None:
        super().__init__()
        enc_dim = d_in * 4
        self.l1 = nn.Linear(enc_dim, hidden)
        self.l2 = nn.Linear(hidden, hidden)
        self.l3 = nn.Linear(hidden + enc_dim, hidden)
        self.rgb_head = nn.Linear(hidden, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pe = torch.cat((torch.sin(x), torch.cos(x), torch.sin(2.0 * x), torch.cos(2.0 * x)), dim=-1)
        h = F.relu(self.l2(F.relu(self.l1(pe))))
        h = F.relu(self.l3(torch.cat((h, pe), dim=-1)))
        return torch.sigmoid(self.rgb_head(h))


class _Arch50DUSt3RSiamese(nn.Module):
    def __init__(self, d: int = 16) -> None:
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
        self.cross = nn.MultiheadAttention(d, 4, batch_first=True)
        self.pts3d = nn.Linear(d, 3)

    def forward(self, v1: torch.Tensor, v2: torch.Tensor) -> torch.Tensor:
        f1 = self.enc(v1)
        f2 = self.enc(v2)
        out = f1 + self.cross(f1, f2, f2, need_weights=False)[0]
        return self.pts3d(out)


class _Arch51DiffusionPolicyCNN(nn.Module):
    def __init__(self, c: int = 16) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(4, c, 3, padding=1)
        self.gn = nn.GroupNorm(4, c)
        self.film = nn.Linear(c, c * 2)
        self.conv2 = nn.Conv1d(c, c, 3, padding=1)
        self.action_head = nn.Conv1d(c, 4, 1)

    def forward(self, noisy_action: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = F.mish(self.gn(self.conv1(noisy_action)))
        scale, shift = self.film(cond).chunk(2, dim=-1)
        h = h * (1.0 + scale.unsqueeze(-1)) + shift.unsqueeze(-1)
        return self.action_head(F.mish(self.conv2(h)))


class _Arch52DiffusionPolicyXfmr(nn.Module):
    def __init__(self, d: int = 16) -> None:
        super().__init__()
        self.act_in = nn.Linear(7, d)
        self.t_emb = nn.Linear(1, d)
        self.cross = nn.MultiheadAttention(d, 4, batch_first=True)
        self.action_head = nn.Linear(d, 7)

    def forward(self, noisy_act: torch.Tensor, t: torch.Tensor, scene: torch.Tensor) -> torch.Tensor:
        q = self.act_in(noisy_act) + self.t_emb(t).unsqueeze(1)
        out = q + self.cross(q, scene, scene, need_weights=False)[0]
        return self.action_head(out)


class _Arch53FlowVLAHoist(nn.Module):
    def __init__(self, d: int = 16) -> None:
        super().__init__()
        self.scene_proj = nn.Linear(d, d)
        self.kv_proj = nn.Linear(d, d * 2)
        self.q_proj = nn.Linear(7, d)
        self.action_head = nn.Linear(d, 7)

    def forward(self, x: torch.Tensor, t: torch.Tensor, scene: torch.Tensor) -> torch.Tensor:
        kv = self.kv_proj(F.gelu(self.scene_proj(scene)))
        k, v = kv.chunk(2, dim=-1)
        q = self.q_proj(x) + t.unsqueeze(1)
        attn = F.softmax((q @ k.transpose(-2, -1)) * (q.shape[-1] ** -0.5), dim=-1) @ v
        return self.action_head(q + attn)


class _Arch54ACTCVAE(nn.Module):
    def __init__(self, c: int = 16) -> None:
        super().__init__()
        self.cam = nn.Sequential(nn.Conv2d(3, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU())
        self.queries = nn.Parameter(torch.randn(1, 6, c))
        self.dec = nn.MultiheadAttention(c, 4, batch_first=True)
        self.action_head = nn.Linear(c, 7)

    def forward(self, c0: torch.Tensor, c1: torch.Tensor) -> torch.Tensor:
        f0 = self.cam(c0).flatten(2).transpose(1, 2)
        f1 = self.cam(c1).flatten(2).transpose(1, 2)
        mem = torch.cat((f0, f1), dim=1)
        q = self.queries.expand(mem.shape[0], -1, -1)
        return self.action_head(self.dec(q, mem, mem, need_weights=False)[0])


class _Arch55OctoBlockMask(nn.Module):
    def __init__(self, d: int = 16) -> None:
        super().__init__()
        self.qkv = nn.Linear(d, d * 3)
        self.proj = nn.Linear(d, d)
        mask = torch.tril(torch.ones(8, 8, dtype=torch.bool))
        self.register_buffer("mask", mask)
        self.action_head = nn.Linear(d, 7)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        b, t, c = tokens.shape
        q, k, v = self.qkv(tokens).chunk(3, dim=-1)
        qh = q.view(b, t, 2, c // 2).transpose(1, 2)
        kh = k.view(b, t, 2, c // 2).transpose(1, 2)
        vh = v.view(b, t, 2, c // 2).transpose(1, 2)
        out = F.scaled_dot_product_attention(qh, kh, vh, attn_mask=self.mask).transpose(1, 2).reshape(b, t, c)
        return self.action_head(self.proj(out[:, -2:]))


class _Arch56RT1TokenLearner(nn.Module):
    def __init__(self, c: int = 16, n_tok: int = 4) -> None:
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(3, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU())
        self.tl = nn.Conv2d(c, n_tok, 1)
        self.action_head = nn.Linear(c, 7)

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        f = self.conv(img)  # (B, C, H, W)
        w = F.softmax(self.tl(f).flatten(2), dim=-1)  # (B, K, HW)
        tokens = torch.einsum("bkh,bch->bkc", w, f.flatten(2))
        return self.action_head(tokens.mean(dim=1))


class _Arch57SDUNetCrossAttn(nn.Module):
    def __init__(self, c: int = 16) -> None:
        super().__init__()
        self.gn = nn.GroupNorm(4, c)
        self.conv = nn.Conv2d(c, c, 3, padding=1)
        self.q = nn.Linear(c, c)
        self.k = nn.Linear(c, c)
        self.v = nn.Linear(c, c)
        self.out = nn.Linear(c, c)

    def forward(self, x: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        f = self.conv(F.silu(self.gn(x)))
        seq = f.flatten(2).transpose(1, 2)
        qh = self.q(seq).view(b, h * w, 2, c // 2).transpose(1, 2)
        kh = self.k(ctx).view(b, -1, 2, c // 2).transpose(1, 2)
        vh = self.v(ctx).view(b, -1, 2, c // 2).transpose(1, 2)
        a = F.scaled_dot_product_attention(qh, kh, vh).transpose(1, 2).reshape(b, h * w, c)
        return x + self.out(a).transpose(1, 2).view(b, c, h, w)


class _Arch58ConsistencyCSkip(nn.Module):
    def __init__(self, d: int = 16) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d + 1, d), nn.SiLU(), nn.Linear(d, d))

    def forward(self, x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        c_skip = 0.25 / (sigma * sigma + 0.25)
        c_out = 0.5 * sigma / torch.sqrt(sigma * sigma + 0.25)
        f_x = self.net(torch.cat((x, sigma), dim=-1))
        return c_skip * x + c_out * f_x


class _Arch59DreamerV3Symlog(nn.Module):
    def __init__(self, d: int = 16) -> None:
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d, d), nn.LayerNorm(d), nn.SiLU())
        self.logits = nn.Linear(d, 8)
        self.action_head = nn.Linear(8, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        symlog_x = torch.sign(x) * torch.log1p(torch.abs(x))
        probs = F.softmax(self.logits(self.enc(symlog_x)), dim=-1)
        return self.action_head(probs)


class _Arch60DecisionTransformer(nn.Module):
    def __init__(self, d: int = 16) -> None:
        super().__init__()
        self.r_emb = nn.Linear(1, d)
        self.s_emb = nn.Linear(4, d)
        self.a_emb = nn.Linear(2, d)
        self.qkv = nn.Linear(d, d * 3)
        self.proj = nn.Linear(d, d)
        self.action_head = nn.Linear(d, 2)

    def forward(self, r: torch.Tensor, s: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        b, t, _ = s.shape
        toks = torch.stack((self.r_emb(r), self.s_emb(s), self.a_emb(a)), dim=2).reshape(b, t * 3, -1)
        q, k, v = self.qkv(toks).chunk(3, dim=-1)
        qh = q.view(b, t * 3, 2, -1).transpose(1, 2)
        kh = k.view(b, t * 3, 2, -1).transpose(1, 2)
        vh = v.view(b, t * 3, 2, -1).transpose(1, 2)
        out = F.scaled_dot_product_attention(qh, kh, vh, is_causal=True).transpose(1, 2).reshape(b, t * 3, -1)
        return self.action_head(self.proj(out)[:, 1::3])


class _Arch61Llama3RoPEGQA(nn.Module):
    def __init__(self, d: int = 32, nh: int = 4, nkv: int = 2) -> None:
        super().__init__()
        self.nh = nh
        self.nkv = nkv
        self.hd = d // nh
        self.norm1 = nn.RMSNorm(d)
        self.q = nn.Linear(d, nh * self.hd, bias=False)
        self.k = nn.Linear(d, nkv * self.hd, bias=False)
        self.v = nn.Linear(d, nkv * self.hd, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.norm2 = nn.RMSNorm(d)
        self.gate = nn.Linear(d, d * 2, bias=False)
        self.up = nn.Linear(d, d * 2, bias=False)
        self.down = nn.Linear(d * 2, d, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        b, t, c = x.shape
        h = self.norm1(x)
        q = self.q(h).view(b, t, self.nh, self.hd).transpose(1, 2)
        k = self.k(h).view(b, t, self.nkv, self.hd).transpose(1, 2)
        v = self.v(h).view(b, t, self.nkv, self.hd).transpose(1, 2)
        # Rotate half
        q1, q2 = q.chunk(2, dim=-1)
        q = torch.cat((q1 * cos - q2 * sin, q2 * cos + q1 * sin), dim=-1)
        k1, k2 = k.chunk(2, dim=-1)
        k = torch.cat((k1 * cos - k2 * sin, k2 * cos + k1 * sin), dim=-1)
        k = k.repeat_interleave(self.nh // self.nkv, dim=1)
        v = v.repeat_interleave(self.nh // self.nkv, dim=1)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(b, t, c)
        x = x + self.o(a)
        m = self.norm2(x)
        return x + self.down(F.silu(self.gate(m)) * self.up(m))


class _Arch62MixtralMoE(nn.Module):
    def __init__(self, d: int = 16, n_exp: int = 4) -> None:
        super().__init__()
        self.router = nn.Linear(d, n_exp, bias=False)
        self.experts = nn.ModuleList([nn.Sequential(nn.Linear(d, d * 2), nn.SiLU(), nn.Linear(d * 2, d)) for _ in range(n_exp)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = F.softmax(self.router(x), dim=-1)
        vals, idx = torch.topk(w, k=2, dim=-1)
        vals = vals / vals.sum(dim=-1, keepdim=True)
        # Dense weighted combination over experts for static exportability
        exp_outs = torch.stack([e(x) for e in self.experts], dim=-2)  # (B, T, E, D)
        one_hot = F.one_hot(idx, num_classes=len(self.experts)).to(x.dtype)  # (B, T, 2, E)
        weights = (one_hot * vals.unsqueeze(-1)).sum(dim=-2).unsqueeze(-1)  # (B, T, E, 1)
        return (exp_outs * weights).sum(dim=-2)


class _Arch63DeepSeekMLA(nn.Module):
    def __init__(self, d: int = 32, r: int = 8) -> None:
        super().__init__()
        self.norm = nn.RMSNorm(d)
        self.kv_down = nn.Linear(d, r, bias=False)
        self.k_up = nn.Linear(r, d, bias=False)
        self.v_up = nn.Linear(r, d, bias=False)
        self.q_proj = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, c = x.shape
        h = self.norm(x)
        c_kv = self.kv_down(h)
        q = self.q_proj(h).view(b, t, 4, c // 4).transpose(1, 2)
        k = self.k_up(c_kv).view(b, t, 4, c // 4).transpose(1, 2)
        v = self.v_up(c_kv).view(b, t, 4, c // 4).transpose(1, 2)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(b, t, c)
        return x + self.o_proj(a)


class _Arch64RWKV6WKV(nn.Module):
    def __init__(self, d: int = 16) -> None:
        super().__init__()
        self.r_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.w_proj = nn.Linear(d, d)
        self.o_proj = nn.Linear(d, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Token shift with 1-step zero pad
        prev = F.pad(x[:, :-1], (0, 0, 1, 0))
        xm = 0.5 * x + 0.5 * prev
        r = torch.sigmoid(self.r_proj(xm))
        k = self.k_proj(xm)
        v = self.v_proj(xm)
        w = torch.exp(-torch.exp(self.w_proj(xm)))
        return x + self.o_proj(r * (w * k * v))


class _Arch65RetNetDecay(nn.Module):
    def __init__(self, d: int = 16) -> None:
        super().__init__()
        self.qkv = nn.Linear(d, d * 3, bias=False)
        self.gn = nn.GroupNorm(2, d)
        self.o = nn.Linear(d, d, bias=False)
        idx = torch.arange(8).unsqueeze(1) - torch.arange(8).unsqueeze(0)
        decay = torch.where(idx >= 0, (0.9 ** idx.float()), torch.zeros_like(idx, dtype=torch.float32))
        self.register_buffer("decay", decay.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, c = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        attn = ((q @ k.transpose(-2, -1)) * self.decay) @ v
        attn = self.gn(attn.transpose(1, 2)).transpose(1, 2)
        return x + self.o(attn)


class _Arch66GriffinRGLRU(nn.Module):
    def __init__(self, d: int = 16) -> None:
        super().__init__()
        self.a_proj = nn.Linear(d, d)
        self.x_proj = nn.Linear(d, d)
        self.o_proj = nn.Linear(d, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = torch.sigmoid(self.a_proj(x))
        vx = self.x_proj(x)
        h = torch.zeros_like(x[:, 0])
        outs = []
        for t in range(x.shape[1]):
            h = a[:, t] * h + (1.0 - a[:, t]) * vx[:, t]
            outs.append(h)
        return x + self.o_proj(torch.stack(outs, dim=1))


class _Arch67WhisperEncDec(nn.Module):
    def __init__(self, d: int = 16) -> None:
        super().__init__()
        self.mel_conv = nn.Sequential(nn.Conv1d(8, d, 3, padding=1), nn.GELU(), nn.Conv1d(d, d, 3, stride=2, padding=1), nn.GELU())
        self.enc_mha = nn.MultiheadAttention(d, 4, batch_first=True)
        self.dec_cross = nn.MultiheadAttention(d, 4, batch_first=True)
        self.lm_head = nn.Linear(d, 32)

    def forward(self, mel: torch.Tensor, dec_in: torch.Tensor) -> torch.Tensor:
        enc = self.mel_conv(mel).transpose(1, 2)
        enc = enc + self.enc_mha(enc, enc, enc, need_weights=False)[0]
        dec = dec_in + self.dec_cross(dec_in, enc, enc, need_weights=False)[0]
        return self.lm_head(dec)


class _Arch68SigLIPMAPHead(nn.Module):
    def __init__(self, d: int = 16) -> None:
        super().__init__()
        self.probe = nn.Parameter(torch.randn(1, 1, d))
        self.mha = nn.MultiheadAttention(d, 4, batch_first=True)
        self.norm = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, d * 2), nn.GELU(), nn.Linear(d * 2, d))

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        q = self.probe.expand(tokens.shape[0], -1, -1)
        x = self.mha(q, tokens, tokens, need_weights=False)[0]
        return (x + self.mlp(self.norm(x))).squeeze(1)


class _Arch69PaliGemmaVLM(nn.Module):
    def __init__(self, d: int = 16) -> None:
        super().__init__()
        self.vis_proj = nn.Linear(d, d)
        self.norm = nn.RMSNorm(d)
        self.qkv = nn.Linear(d, d * 3, bias=False)
        self.lm_head = nn.Linear(d, 32, bias=False)

    def forward(self, img_tok: torch.Tensor, txt_tok: torch.Tensor) -> torch.Tensor:
        mm = torch.cat((self.vis_proj(img_tok), txt_tok), dim=1)
        b, t, c = mm.shape
        q, k, v = self.qkv(self.norm(mm)).chunk(3, dim=-1)
        a = F.scaled_dot_product_attention(
            q.view(b, t, 2, c // 2).transpose(1, 2),
            k.view(b, t, 2, c // 2).transpose(1, 2),
            v.view(b, t, 2, c // 2).transpose(1, 2),
        ).transpose(1, 2).reshape(b, t, c)
        return self.lm_head(mm + a)


class _Arch70PerceiverIO(nn.Module):
    def __init__(self, d: int = 16, n_lat: int = 4) -> None:
        super().__init__()
        self.latents = nn.Parameter(torch.randn(1, n_lat, d))
        self.in_cross = nn.MultiheadAttention(d, 4, batch_first=True)
        self.lat_self = nn.MultiheadAttention(d, 4, batch_first=True)
        self.out_cross = nn.MultiheadAttention(d, 4, batch_first=True)

    def forward(self, inputs: torch.Tensor, out_q: torch.Tensor) -> torch.Tensor:
        lat = self.latents.expand(inputs.shape[0], -1, -1)
        lat = lat + self.in_cross(lat, inputs, inputs, need_weights=False)[0]
        lat = lat + self.lat_self(lat, lat, lat, need_weights=False)[0]
        return self.out_cross(out_q, lat, lat, need_weights=False)[0]


def wave4_entries() -> dict[str, CorpusEntry]:
    return {
        "arch46_midas_invdepth": CorpusEntry(
            name="arch46_midas_invdepth",
            family="robotics",
            build=lambda: _Arch46MiDaSInvDepth().eval(),
            input_shapes=((1, 16, 8, 8), (1, 16, 4, 4)),
            seed=21046,
        ),
        "arch47_unimatch_cross": CorpusEntry(
            name="arch47_unimatch_cross",
            family="vision_cnn",
            build=lambda: _Arch47UniMatchCross().eval(),
            input_shapes=((1, 3, 4, 4), (1, 3, 4, 4)),
            seed=21047,
        ),
        "arch48_instant_ngp_mlp": CorpusEntry(
            name="arch48_instant_ngp_mlp",
            family="optimization_targets",
            build=lambda: _Arch48InstantNGPMLP().eval(),
            input_shapes=((8, 3),),
            seed=21048,
        ),
        "arch49_mipnerf_ipe": CorpusEntry(
            name="arch49_mipnerf_ipe",
            family="optimization_targets",
            build=lambda: _Arch49MipNeRFIPE().eval(),
            input_shapes=((8, 3),),
            seed=21049,
        ),
        "arch50_dust3r_siamese": CorpusEntry(
            name="arch50_dust3r_siamese",
            family="attention",
            build=lambda: _Arch50DUSt3RSiamese().eval(),
            input_shapes=((1, 6, 16), (1, 6, 16)),
            seed=21050,
        ),
        "arch51_diffusion_policy_cnn": CorpusEntry(
            name="arch51_diffusion_policy_cnn",
            family="robotics",
            build=lambda: _Arch51DiffusionPolicyCNN().eval(),
            input_shapes=((1, 4, 8), (1, 16)),
            seed=21051,
        ),
        "arch52_diffusion_policy_xfmr": CorpusEntry(
            name="arch52_diffusion_policy_xfmr",
            family="robotics",
            build=lambda: _Arch52DiffusionPolicyXfmr().eval(),
            input_shapes=((1, 4, 7), (1, 1), (1, 6, 16)),
            seed=21052,
        ),
        "arch53_flow_vla_hoist": CorpusEntry(
            name="arch53_flow_vla_hoist",
            family="robotics",
            build=lambda: _Arch53FlowVLAHoist().eval(),
            input_shapes=((1, 4, 7), (1, 1), (1, 6, 16)),
            seed=21053,
        ),
        "arch54_act_cvae_chunk": CorpusEntry(
            name="arch54_act_cvae_chunk",
            family="robotics",
            build=lambda: _Arch54ACTCVAE().eval(),
            input_shapes=((1, 3, 4, 4), (1, 3, 4, 4)),
            seed=21054,
        ),
        "arch55_octo_block_mask": CorpusEntry(
            name="arch55_octo_block_mask",
            family="robotics",
            build=lambda: _Arch55OctoBlockMask().eval(),
            input_shapes=((1, 8, 16),),
            seed=21055,
        ),
        "arch56_rt1_tokenlearner": CorpusEntry(
            name="arch56_rt1_tokenlearner",
            family="robotics",
            build=lambda: _Arch56RT1TokenLearner().eval(),
            input_shapes=((1, 3, 8, 8),),
            seed=21056,
        ),
        "arch57_sd_unet_crossattn": CorpusEntry(
            name="arch57_sd_unet_crossattn",
            family="robotics",
            build=lambda: _Arch57SDUNetCrossAttn().eval(),
            input_shapes=((1, 16, 4, 4), (1, 6, 16)),
            seed=21057,
        ),
        "arch58_consistency_cskip": CorpusEntry(
            name="arch58_consistency_cskip",
            family="robotics",
            build=lambda: _Arch58ConsistencyCSkip().eval(),
            input_shapes=((1, 16), (1, 1)),
            seed=21058,
        ),
        "arch59_dreamerv3_symlog": CorpusEntry(
            name="arch59_dreamerv3_symlog",
            family="robotics",
            build=lambda: _Arch59DreamerV3Symlog().eval(),
            input_shapes=((1, 16),),
            seed=21059,
        ),
        "arch60_decision_transformer": CorpusEntry(
            name="arch60_decision_transformer",
            family="robotics",
            build=lambda: _Arch60DecisionTransformer().eval(),
            input_shapes=((1, 4, 1), (1, 4, 4), (1, 4, 2)),
            seed=21060,
        ),
        "arch61_llama3_rope_gqa": CorpusEntry(
            name="arch61_llama3_rope_gqa",
            family="attention",
            build=lambda: _Arch61Llama3RoPEGQA().eval(),
            input_shapes=((1, 6, 32), (1, 1, 6, 4), (1, 1, 6, 4)),
            seed=21061,
        ),
        "arch62_mixtral_moe": CorpusEntry(
            name="arch62_mixtral_moe",
            family="attention",
            build=lambda: _Arch62MixtralMoE().eval(),
            input_shapes=((1, 4, 16),),
            seed=21062,
        ),
        "arch63_deepseek_mla": CorpusEntry(
            name="arch63_deepseek_mla",
            family="attention",
            build=lambda: _Arch63DeepSeekMLA().eval(),
            input_shapes=((1, 6, 32),),
            seed=21063,
        ),
        "arch64_rwkv6_wkv": CorpusEntry(
            name="arch64_rwkv6_wkv",
            family="sequence_1d",
            build=lambda: _Arch64RWKV6WKV().eval(),
            input_shapes=((1, 6, 16),),
            seed=21064,
        ),
        "arch65_retnet_decay": CorpusEntry(
            name="arch65_retnet_decay",
            family="attention",
            build=lambda: _Arch65RetNetDecay().eval(),
            input_shapes=((1, 8, 16),),
            seed=21065,
        ),
        "arch66_griffin_rglru": CorpusEntry(
            name="arch66_griffin_rglru",
            family="sequence_1d",
            build=lambda: _Arch66GriffinRGLRU().eval(),
            input_shapes=((1, 4, 16),),
            seed=21066,
        ),
        "arch67_whisper_encdec": CorpusEntry(
            name="arch67_whisper_encdec",
            family="sequence_1d",
            build=lambda: _Arch67WhisperEncDec().eval(),
            input_shapes=((1, 8, 8), (1, 4, 16)),
            seed=21067,
        ),
        "arch68_siglip_map_head": CorpusEntry(
            name="arch68_siglip_map_head",
            family="attention",
            build=lambda: _Arch68SigLIPMAPHead().eval(),
            input_shapes=((1, 6, 16),),
            seed=21068,
        ),
        "arch69_paligemma_vlm": CorpusEntry(
            name="arch69_paligemma_vlm",
            family="attention",
            build=lambda: _Arch69PaliGemmaVLM().eval(),
            input_shapes=((1, 4, 16), (1, 4, 16)),
            seed=21069,
        ),
        "arch70_perceiver_io": CorpusEntry(
            name="arch70_perceiver_io",
            family="attention",
            build=lambda: _Arch70PerceiverIO().eval(),
            input_shapes=((1, 10, 16), (1, 3, 16)),
            seed=21070,
        ),
    }

class _Arch71EfficientNetV2(nn.Module):
    def __init__(self, c: int = 16) -> None:
        super().__init__()
        self.fused_mb = nn.Sequential(nn.Conv2d(c, c * 2, 3, padding=1, bias=False), nn.BatchNorm2d(c * 2), nn.SiLU())
        self.se = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(c * 2, c // 2, 1), nn.SiLU(), nn.Conv2d(c // 2, c * 2, 1), nn.Sigmoid())
        self.proj = nn.Sequential(nn.Conv2d(c * 2, c, 1, bias=False), nn.BatchNorm2d(c))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.fused_mb(x)
        return x + self.proj(h * self.se(h))


class _Arch72RegNetSE(nn.Module):
    def __init__(self, c: int = 24) -> None:
        super().__init__()
        self.c1 = nn.Sequential(nn.Conv2d(c, c, 1, bias=False), nn.BatchNorm2d(c), nn.ReLU())
        self.c2 = nn.Sequential(nn.Conv2d(c, c, 3, padding=1, groups=4, bias=False), nn.BatchNorm2d(c), nn.ReLU())
        self.se = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(c, 6, 1), nn.ReLU(), nn.Conv2d(6, c, 1), nn.Sigmoid())
        self.c3 = nn.Sequential(nn.Conv2d(c, c, 1, bias=False), nn.BatchNorm2d(c))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.c2(self.c1(x))
        return F.relu(x + self.c3(h * self.se(h)))


class _Arch73InceptionAsymmetric(nn.Module):
    def __init__(self, c: int = 16) -> None:
        super().__init__()
        self.b1 = nn.Sequential(nn.Conv2d(c, c // 2, 1, bias=False), nn.BatchNorm2d(c // 2), nn.ReLU())
        self.b2 = nn.Sequential(
            nn.Conv2d(c, c // 2, (1, 3), padding=(0, 1), bias=False),
            nn.BatchNorm2d(c // 2),
            nn.ReLU(),
            nn.Conv2d(c // 2, c // 2, (3, 1), padding=(1, 0), bias=False),
            nn.BatchNorm2d(c // 2),
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat((self.b1(x), self.b2(x)), dim=1)


class _Arch74InternImageModConv(nn.Module):
    def __init__(self, c: int = 16) -> None:
        super().__init__()
        self.dw = nn.Conv2d(c, c, 3, padding=1, groups=c)
        self.mod = nn.Conv2d(c, c, 1)
        self.pw = nn.Conv2d(c, c, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        m = F.softmax(self.mod(x), dim=1)
        return x + self.pw(self.dw(x) * m)


class _Arch75MobileViTUnfold(nn.Module):
    def __init__(self, c: int = 16) -> None:
        super().__init__()
        self.local = nn.Sequential(nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.SiLU())
        self.mha = nn.MultiheadAttention(c, 4, batch_first=True)
        self.fuse = nn.Sequential(nn.Conv2d(c * 2, c, 1, bias=False), nn.BatchNorm2d(c), nn.SiLU())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        y = self.local(x)
        t = y.flatten(2).transpose(1, 2)
        t = self.mha(t, t, t, need_weights=False)[0].transpose(1, 2).view(b, c, h, w)
        return self.fuse(torch.cat((x, t), dim=1))


class _Arch76FastViTRepMixer(nn.Module):
    def __init__(self, c: int = 16) -> None:
        super().__init__()
        self.dw3 = nn.Conv2d(c, c, 3, padding=1, groups=c, bias=False)
        self.bn3 = nn.BatchNorm2d(c)
        self.dw1 = nn.Conv2d(c, c, 1, groups=c, bias=False)
        self.bn1 = nn.BatchNorm2d(c)
        self.pw = nn.Conv2d(c, c, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.bn3(self.dw3(x)) + self.bn1(self.dw1(x)) + x
        return x + self.pw(F.gelu(h))


class _Arch77TwinsSVT(nn.Module):
    def __init__(self, d: int = 16) -> None:
        super().__init__()
        self.lsa = nn.MultiheadAttention(d, 4, batch_first=True)
        self.gsa_kv = nn.Conv2d(d, d, 2, stride=2)
        self.gsa = nn.MultiheadAttention(d, 4, batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        seq = x.flatten(2).transpose(1, 2)
        seq = seq + self.lsa(seq, seq, seq, need_weights=False)[0]
        kv = self.gsa_kv(seq.transpose(1, 2).view(b, c, h, w)).flatten(2).transpose(1, 2)
        return seq + self.gsa(seq, kv, kv, need_weights=False)[0]


class _Arch78DeformableDETR(nn.Module):
    def __init__(self, d: int = 16) -> None:
        super().__init__()
        self.offset = nn.Linear(d, 2)
        self.attn_w = nn.Linear(d, 2)
        self.bbox_head = nn.Linear(d, 4)

    def forward(self, q: torch.Tensor, f1: torch.Tensor, f2: torch.Tensor) -> torch.Tensor:
        b, nq, _ = q.shape
        grid = torch.tanh(self.offset(q)).view(b, nq, 1, 2)
        s1 = F.grid_sample(f1, grid, align_corners=False).squeeze(-1).transpose(1, 2)
        s2 = F.grid_sample(f2, grid, align_corners=False).squeeze(-1).transpose(1, 2)
        w = F.softmax(self.attn_w(q), dim=-1)
        out = s1 * w[..., :1] + s2 * w[..., 1:]
        return self.bbox_head(q + out)


class _Arch79UNetConvTranspose(nn.Module):
    def __init__(self, c: int = 16) -> None:
        super().__init__()
        self.enc = nn.Sequential(nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU())
        self.down = nn.Conv2d(c, c * 2, 2, stride=2)
        self.up = nn.Sequential(nn.ConvTranspose2d(c * 2, c, 2, stride=2, bias=False), nn.BatchNorm2d(c), nn.ReLU())
        self.dec = nn.Conv2d(c * 2, c, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e = self.enc(x)
        u = self.up(self.down(e))
        return self.dec(torch.cat((e, u), dim=1))


class _Arch80PointNet2KNN(nn.Module):
    def __init__(self, d: int = 16) -> None:
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(3, d), nn.ReLU(), nn.Linear(d, d))

    def forward(self, pts: torch.Tensor) -> torch.Tensor:
        # pts: (B, N, 3) -> pairwise squared dist kNN=4 gather + maxpool
        diff = pts.unsqueeze(2) - pts.unsqueeze(1)
        dist = (diff * diff).sum(dim=-1)
        _, idx = torch.topk(-dist, k=4, dim=-1)  # (B, N, 4)
        b, n, k = idx.shape
        flat = pts.gather(1, idx.view(b, n * k, 1).expand(-1, -1, 3)).view(b, n, k, 3)
        return self.mlp(flat).max(dim=2).values


class _Arch81CenterPointHeads(nn.Module):
    def __init__(self, c: int = 16) -> None:
        super().__init__()
        self.bev = nn.Sequential(nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU())
        self.heatmap = nn.Conv2d(c, 3, 1)
        self.pose_head = nn.Conv2d(c, 6, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.bev(x)
        return torch.sigmoid(self.heatmap(h)), self.pose_head(h)


class _Arch82UniADMultiTask(nn.Module):
    def __init__(self, d: int = 16) -> None:
        super().__init__()
        self.bev = nn.Linear(d, d)
        self.track = nn.Linear(d, 4)
        self.bbox_head = nn.Linear(d, 7)
        self.steer = nn.Linear(d, 2)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = F.relu(self.bev(x))
        return self.track(h), self.bbox_head(h), self.steer(h)


class _Arch83NeRFDensityColor(nn.Module):
    def __init__(self, d: int = 16) -> None:
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(6, d), nn.ReLU(), nn.Linear(d, d), nn.ReLU())
        self.sigma = nn.Linear(d, 1)
        self.rgb = nn.Linear(d, 3)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pe = torch.cat((torch.sin(x), torch.cos(x)), dim=-1)
        h = self.trunk(pe)
        return F.relu(self.sigma(h)), torch.sigmoid(self.rgb(h))


class _Arch84OpenVLAProjector(nn.Module):
    def __init__(self, d: int = 16) -> None:
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(d * 2, d), nn.GELU(), nn.Linear(d, d))
        self.norm = nn.RMSNorm(d)
        self.action_head = nn.Linear(d, 256)

    def forward(self, siglip_f: torch.Tensor, dino_f: torch.Tensor) -> torch.Tensor:
        h = self.norm(self.proj(torch.cat((siglip_f, dino_f), dim=-1)))
        return self.action_head(h)


class _Arch85GATv2Graph(nn.Module):
    def __init__(self, d: int = 16) -> None:
        super().__init__()
        self.w = nn.Linear(d * 2, d)
        self.a = nn.Linear(d, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Dense/fully-connected 6-node graph attention proxy
        n = x.shape[0]
        xi = x.unsqueeze(1).expand(n, n, -1)
        xj = x.unsqueeze(0).expand(n, n, -1)
        e = self.a(F.leaky_relu(self.w(torch.cat((xi, xj), dim=-1)), 0.2)).squeeze(-1)
        alpha = F.softmax(e, dim=-1)
        return alpha @ x


class _Arch86PointTransformerV3(nn.Module):
    def __init__(self, d: int = 16) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, d * 3)
        self.proj = nn.Linear(d, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Serialized 1D local window attention (window=4)
        b, n, c = x.shape
        xw = self.norm(x).view(b, n // 4, 4, c)
        q, k, v = self.qkv(xw).chunk(3, dim=-1)
        a = F.scaled_dot_product_attention(q, k, v).reshape(b, n, c)
        return x + self.proj(a)


class _Arch87EnCodecRVQ(nn.Module):
    def __init__(self, c: int = 16, n_codes: int = 32) -> None:
        super().__init__()
        self.enc = nn.Sequential(nn.Conv1d(1, c, 4, stride=2, padding=1), nn.ELU())
        self.codebook = nn.Parameter(torch.randn(n_codes, c))
        self.dec = nn.ConvTranspose1d(c, 1, 4, stride=2, padding=1)

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        z = self.enc(wav).transpose(1, 2)  # (B, T', C)
        dist = torch.cdist(z, self.codebook.unsqueeze(0).expand(z.shape[0], -1, -1))
        idx = dist.argmin(dim=-1)
        zq = F.embedding(idx, self.codebook).transpose(1, 2)
        return self.dec(zq)


class _Arch88NeuralODERK4(nn.Module):
    def __init__(self, d: int = 16) -> None:
        super().__init__()
        self.f = nn.Sequential(nn.Linear(d, d), nn.Tanh(), nn.Linear(d, d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = 0.25
        for _ in range(2):
            k1 = self.f(x)
            k2 = self.f(x + 0.5 * h * k1)
            k3 = self.f(x + 0.5 * h * k2)
            k4 = self.f(x + h * k3)
            x = x + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        return x


class _Arch89FNO2DSpectral(nn.Module):
    def __init__(self, c: int = 8) -> None:
        super().__init__()
        self.w_real = nn.Parameter(torch.randn(c, c, 4, 4) * 0.1)
        self.w_imag = nn.Parameter(torch.randn(c, c, 4, 4) * 0.1)
        self.bypass = nn.Conv2d(c, c, 1)
        angles = torch.arange(8, dtype=torch.float32).unsqueeze(1) * torch.arange(4, dtype=torch.float32).unsqueeze(0) * (2.0 * 3.14159265 / 8.0)
        self.register_buffer("dft_cos", torch.cos(angles))  # (8, 4)
        self.register_buffer("dft_sin", torch.sin(angles))  # (8, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Real-arithmetic 2D DFT spectral conv -> 100% exportable to standard ONNX
        xr = torch.einsum("bcxy,xm,yn->bcmn", x, self.dft_cos, self.dft_cos)
        xi = -torch.einsum("bcxy,xm,yn->bcmn", x, self.dft_sin, self.dft_cos)
        yr = torch.einsum("bimn,iomn->bomn", xr, self.w_real) - torch.einsum("bimn,iomn->bomn", xi, self.w_imag)
        yi = torch.einsum("bimn,iomn->bomn", xr, self.w_imag) + torch.einsum("bimn,iomn->bomn", xi, self.w_real)
        out = torch.einsum("bomn,xm,yn->boxy", yr, self.dft_cos, self.dft_cos) - torch.einsum("bomn,xm,yn->boxy", yi, self.dft_sin, self.dft_cos)
        return F.gelu(out * (1.0 / 64.0) + self.bypass(x))


class _Arch90KalmanNetGain(nn.Module):
    def __init__(self, d: int = 4) -> None:
        super().__init__()
        self.gain_net = nn.Sequential(nn.Linear(d * 2, 16), nn.ReLU(), nn.Linear(16, d * d))
        self.d = d

    def forward(self, x_pred: torch.Tensor, z_obs: torch.Tensor) -> torch.Tensor:
        innov = z_obs - x_pred
        k_gain = self.gain_net(torch.cat((x_pred, innov), dim=-1)).view(-1, self.d, self.d)
        return x_pred + torch.bmm(k_gain, innov.unsqueeze(-1)).squeeze(-1)


class _Arch91MulticamGridSample(nn.Module):
    def __init__(self, c: int = 8) -> None:
        super().__init__()
        self.stems = nn.ModuleList(
            [nn.Sequential(nn.Conv2d(3, c, 3, padding=1, bias=False), nn.GroupNorm(2, c), nn.SiLU()) for _ in range(4)]
        )
        self.register_buffer("grid", torch.zeros(1, 4, 4, 2))

    def forward(self, c0: torch.Tensor, c1: torch.Tensor, c2: torch.Tensor, c3: torch.Tensor) -> torch.Tensor:
        outs = [F.grid_sample(F.interpolate(s(ci), scale_factor=2.0, mode="bilinear", align_corners=False), self.grid, align_corners=False) for s, ci in zip(self.stems, (c0, c1, c2, c3))]
        return sum(outs)


class _Arch92MixedDtypeBoundary(nn.Module):
    def __init__(self, d: int = 32) -> None:
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, d))
        self.action_head = nn.Linear(d, 7)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.action_head(self.trunk(x))


class _Arch93WeightTiedSiamese(nn.Module):
    def __init__(self, d: int = 16) -> None:
        super().__init__()
        self.shared = nn.Linear(d, d)

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return F.cosine_similarity(self.shared(a), self.shared(b), dim=-1)


class _Arch94EinsumChain(nn.Module):
    def __init__(self, d: int = 8) -> None:
        super().__init__()
        self.w1 = nn.Parameter(torch.randn(d, d))
        self.w2 = nn.Parameter(torch.randn(d, d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = torch.einsum("bik,kj->bij", x, self.w1)
        return torch.einsum("bij,jm->bim", a, self.w2)


class _Arch95DecomposedBaddbmmMHA(nn.Module):
    def __init__(self, d: int = 16) -> None:
        super().__init__()
        self.q = nn.Linear(d, d)
        self.k = nn.Linear(d, d)
        self.v = nn.Linear(d, d)
        mask = torch.triu(torch.full((6, 6), float("-inf")), diagonal=1)
        self.register_buffer("mask", mask)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, c = x.shape
        qh = self.q(x).view(b, t, 2, c // 2).transpose(1, 2).reshape(b * 2, t, c // 2)
        kh = self.k(x).view(b, t, 2, c // 2).transpose(1, 2).reshape(b * 2, t, c // 2)
        vh = self.v(x).view(b, t, 2, c // 2).transpose(1, 2).reshape(b * 2, t, c // 2)
        scores = torch.baddbmm(self.mask.unsqueeze(0), qh, kh.transpose(-2, -1), beta=1.0, alpha=(c // 2) ** -0.5)
        return torch.bmm(F.softmax(scores, dim=-1), vh).view(b, 2, t, c // 2).transpose(1, 2).reshape(b, t, c)


class _Arch96BlockDiagLowRank(nn.Module):
    def __init__(self, d: int = 16) -> None:
        super().__init__()
        self.bd = nn.Linear(d, d)
        with torch.no_grad():
            self.bd.weight.zero_()
            self.bd.weight[:8, :8] = torch.randn(8, 8)
            self.bd.weight[8:, 8:] = torch.randn(8, 8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.bd(x))


class _Arch97AtenIdentityNegZero(nn.Module):
    def __init__(self, d: int = 16) -> None:
        super().__init__()
        self.fc = nn.Linear(d, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = (x + (-0.0)) * 1.0
        y = y.detach().contiguous().view(x.shape[0], -1)
        return self.fc(y)


class _Arch98MultiOutputProtected(nn.Module):
    def __init__(self, d: int = 16) -> None:
        super().__init__()
        self.trunk = nn.Linear(d, d)
        self.steer = nn.Linear(d, 1)
        self.throttle = nn.Linear(d, 1)
        self.bbox_head = nn.Linear(d, 4)
        self.depth_head = nn.Linear(d, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h = F.relu(self.trunk(x))
        return self.steer(h), self.throttle(h), self.bbox_head(h), self.depth_head(h)


class _Arch99FP8ThorMatmul(nn.Module):
    def __init__(self, d: int = 64) -> None:
        super().__init__()
        self.l1 = nn.Linear(d, d)
        self.l2 = nn.Linear(d, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.l2(F.gelu(self.l1(x)))


class _Arch100SymbolicDynShapes(nn.Module):
    def __init__(self, d: int = 16) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, d * 3)
        self.proj = nn.Linear(d, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, c = x.shape
        q, k, v = self.qkv(self.norm(x)).chunk(3, dim=-1)
        a = F.scaled_dot_product_attention(
            q.view(b, t, 2, c // 2).transpose(1, 2),
            k.view(b, t, 2, c // 2).transpose(1, 2),
            v.view(b, t, 2, c // 2).transpose(1, 2),
        ).transpose(1, 2).reshape(b, t, c)
        return x + self.proj(a)


class _Arch101CrossTargetDialect(nn.Module):
    def __init__(self, c: int = 16) -> None:
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(3, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU())
        self.fc = nn.Linear(c, 8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.conv(x).mean(dim=(2, 3)))


def wave5_entries() -> dict[str, CorpusEntry]:
    return {
        "arch71_efficientnetv2_fused": CorpusEntry(
            name="arch71_efficientnetv2_fused",
            family="vision_cnn",
            build=lambda: _Arch71EfficientNetV2().eval(),
            input_shapes=((1, 16, 8, 8),),
            seed=21071,
        ),
        "arch72_regnet_se": CorpusEntry(
            name="arch72_regnet_se",
            family="vision_cnn",
            build=lambda: _Arch72RegNetSE().eval(),
            input_shapes=((1, 24, 8, 8),),
            seed=21072,
        ),
        "arch73_inception_asymmetric": CorpusEntry(
            name="arch73_inception_asymmetric",
            family="vision_cnn",
            build=lambda: _Arch73InceptionAsymmetric().eval(),
            input_shapes=((1, 16, 8, 8),),
            seed=21073,
        ),
        "arch74_internimage_dcn": CorpusEntry(
            name="arch74_internimage_dcn",
            family="vision_cnn",
            build=lambda: _Arch74InternImageModConv().eval(),
            input_shapes=((1, 16, 8, 8),),
            seed=21074,
        ),
        "arch75_mobilevit_unfold": CorpusEntry(
            name="arch75_mobilevit_unfold",
            family="attention",
            build=lambda: _Arch75MobileViTUnfold().eval(),
            input_shapes=((1, 16, 4, 4),),
            seed=21075,
        ),
        "arch76_fastvit_repmixer": CorpusEntry(
            name="arch76_fastvit_repmixer",
            family="vision_cnn",
            build=lambda: _Arch76FastViTRepMixer().eval(),
            input_shapes=((1, 16, 8, 8),),
            seed=21076,
        ),
        "arch77_twins_svt": CorpusEntry(
            name="arch77_twins_svt",
            family="attention",
            build=lambda: _Arch77TwinsSVT().eval(),
            input_shapes=((1, 16, 4, 4),),
            seed=21077,
        ),
        "arch78_deformable_detr": CorpusEntry(
            name="arch78_deformable_detr",
            family="robotics",
            build=lambda: _Arch78DeformableDETR().eval(),
            input_shapes=((1, 6, 16), (1, 16, 4, 4), (1, 16, 4, 4)),
            seed=21078,
        ),
        "arch79_unet_convtranspose": CorpusEntry(
            name="arch79_unet_convtranspose",
            family="vision_cnn",
            build=lambda: _Arch79UNetConvTranspose().eval(),
            input_shapes=((1, 16, 8, 8),),
            seed=21079,
        ),
        "arch80_pointnet2_knn": CorpusEntry(
            name="arch80_pointnet2_knn",
            family="robotics",
            build=lambda: _Arch80PointNet2KNN().eval(),
            input_shapes=((1, 8, 3),),
            seed=21080,
        ),
        "arch81_centerpoint_heads": CorpusEntry(
            name="arch81_centerpoint_heads",
            family="robotics",
            build=lambda: _Arch81CenterPointHeads().eval(),
            input_shapes=((1, 16, 8, 8),),
            seed=21081,
        ),
        "arch82_uniad_multitask": CorpusEntry(
            name="arch82_uniad_multitask",
            family="robotics",
            build=lambda: _Arch82UniADMultiTask().eval(),
            input_shapes=((2, 16),),
            seed=21082,
        ),
        "arch83_nerf_density_color": CorpusEntry(
            name="arch83_nerf_density_color",
            family="optimization_targets",
            build=lambda: _Arch83NeRFDensityColor().eval(),
            input_shapes=((8, 3),),
            seed=21083,
        ),
        "arch84_openvla_projector": CorpusEntry(
            name="arch84_openvla_projector",
            family="robotics",
            build=lambda: _Arch84OpenVLAProjector().eval(),
            input_shapes=((1, 4, 16), (1, 4, 16)),
            seed=21084,
        ),
        "arch85_gatv2_graph": CorpusEntry(
            name="arch85_gatv2_graph",
            family="optimization_targets",
            build=lambda: _Arch85GATv2Graph().eval(),
            input_shapes=((6, 16),),
            seed=21085,
        ),
        "arch86_point_transformer_v3": CorpusEntry(
            name="arch86_point_transformer_v3",
            family="robotics",
            build=lambda: _Arch86PointTransformerV3().eval(),
            input_shapes=((1, 8, 16),),
            seed=21086,
        ),
        "arch87_encodec_rvq": CorpusEntry(
            name="arch87_encodec_rvq",
            family="sequence_1d",
            build=lambda: _Arch87EnCodecRVQ().eval(),
            input_shapes=((1, 1, 16),),
            seed=21087,
        ),
        "arch88_neural_ode_rk4": CorpusEntry(
            name="arch88_neural_ode_rk4",
            family="optimization_targets",
            build=lambda: _Arch88NeuralODERK4().eval(),
            input_shapes=((2, 16),),
            seed=21088,
        ),
        "arch89_fno2d_spectral": CorpusEntry(
            name="arch89_fno2d_spectral",
            family="optimization_targets",
            build=lambda: _Arch89FNO2DSpectral().eval(),
            input_shapes=((1, 8, 8, 8),),
            seed=21089,
        ),
        "arch90_kalmannet_gain": CorpusEntry(
            name="arch90_kalmannet_gain",
            family="robotics",
            build=lambda: _Arch90KalmanNetGain().eval(),
            input_shapes=((2, 4), (2, 4)),
            seed=21090,
        ),
        "arch91_multicam_grid_sample": CorpusEntry(
            name="arch91_multicam_grid_sample",
            family="robotics",
            build=lambda: _Arch91MulticamGridSample().eval(),
            input_shapes=((1, 3, 4, 4),) * 4,
            seed=21091,
        ),
        "arch92_mixed_dtype_boundary": CorpusEntry(
            name="arch92_mixed_dtype_boundary",
            family="optimization_targets",
            build=lambda: _Arch92MixedDtypeBoundary().eval(),
            input_shapes=((4, 32),),
            config_kind="int8_orin",
            seed=21092,
        ),
        "arch93_weight_tied_siamese": CorpusEntry(
            name="arch93_weight_tied_siamese",
            family="optimization_targets",
            build=lambda: _Arch93WeightTiedSiamese().eval(),
            input_shapes=((2, 16), (2, 16)),
            seed=21093,
        ),
        "arch94_einsum_contraction_chain": CorpusEntry(
            name="arch94_einsum_contraction_chain",
            family="optimization_targets",
            build=lambda: _Arch94EinsumChain().eval(),
            input_shapes=((2, 4, 8),),
            seed=21094,
        ),
        "arch95_decomposed_baddbmm_mha": CorpusEntry(
            name="arch95_decomposed_baddbmm_mha",
            family="attention",
            build=lambda: _Arch95DecomposedBaddbmmMHA().eval(),
            input_shapes=((1, 6, 16),),
            seed=21095,
        ),
        "arch96_blockdiag_lowrank_mix": CorpusEntry(
            name="arch96_blockdiag_lowrank_mix",
            family="optimization_targets",
            build=lambda: _Arch96BlockDiagLowRank().eval(),
            input_shapes=((2, 16),),
            seed=21096,
        ),
        "arch97_aten_identity_negzero": CorpusEntry(
            name="arch97_aten_identity_negzero",
            family="optimization_targets",
            build=lambda: _Arch97AtenIdentityNegZero().eval(),
            input_shapes=((2, 16),),
            seed=21097,
        ),
        "arch98_multioutput_protected_heads": CorpusEntry(
            name="arch98_multioutput_protected_heads",
            family="robotics",
            build=lambda: _Arch98MultiOutputProtected().eval(),
            input_shapes=((2, 16),),
            config_kind="int8_orin",
            seed=21098,
        ),
        "arch99_fp8_thor_matmul": CorpusEntry(
            name="arch99_fp8_thor_matmul",
            family="optimization_targets",
            build=lambda: _Arch99FP8ThorMatmul().eval(),
            input_shapes=((4, 64),),
            config_kind="int8_orin",
            seed=21099,
        ),
        "arch100_symbolic_dyn_shapes": CorpusEntry(
            name="arch100_symbolic_dyn_shapes",
            family="optimization_targets",
            build=lambda: _Arch100SymbolicDynShapes().eval(),
            input_shapes=((4, 8, 16),),
            seed=21100,
            dynamic_shapes={
                "x": {0: Dim("batch", min=1, max=8), 1: Dim("seq", min=4, max=16)},
            },
        ),
        "arch101_cross_target_dialect": CorpusEntry(
            name="arch101_cross_target_dialect",
            family="optimization_targets",
            build=lambda: _Arch101CrossTargetDialect().eval(),
            input_shapes=((2, 3, 8, 8),),
            seed=21101,
        ),
    }

def entries_101() -> dict[str, CorpusEntry]:
    merged: dict[str, CorpusEntry] = {}
    for fn in (wave1_entries, wave2_entries, wave3_entries, wave4_entries, wave5_entries):
        merged.update(fn())
    return merged
