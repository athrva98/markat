# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Wave 4 of the 101 named model architectures & compiler-stress patterns."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from corpus.builders import CorpusEntry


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
