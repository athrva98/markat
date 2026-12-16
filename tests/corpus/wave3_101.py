# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Wave 3 of the 101 named model architectures & compiler-stress patterns."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from corpus.builders import CorpusEntry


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
