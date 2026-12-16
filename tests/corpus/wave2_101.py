# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Wave 2 of the 101 named model architectures & compiler-stress patterns."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from corpus.builders import CorpusEntry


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
            config_kind="int8_orin",
            seed=21025,
        ),
    }
