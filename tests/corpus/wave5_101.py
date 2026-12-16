# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Wave 5 of the 101 named model architectures & compiler-stress patterns (arch71-arch101)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.export import Dim

from corpus.builders import CorpusEntry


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
            config_kind="int8_orin",
            seed=21101,
        ),
    }
