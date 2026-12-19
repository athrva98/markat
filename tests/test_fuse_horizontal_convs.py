# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Unit and behavioral tests for MKT-1706: fuse_horizontal_convs."""

from __future__ import annotations

import torch
import torch.fx as fx
import torch.nn as nn

import markat
from markat.config import QuantizationConfig, SimplificationConfig
from markat.passes.fusion import fuse_horizontal_convs


def test_fuse_horizontal_conv2d_and_conv1d_mixed_bias_and_chained() -> None:
    """Happy path: Conv2d & Conv1d siblings (including mixed bias=True/False) fuse cleanly."""
    class _SiblingConvs2d(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.c1 = nn.Conv2d(3, 4, kernel_size=3, padding=1, bias=True)
            self.c2 = nn.Conv2d(3, 5, kernel_size=3, padding=1, bias=False)
            self.c3 = nn.Conv2d(3, 2, kernel_size=3, padding=1, bias=True)

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            return self.c1(x), self.c2(x), self.c3(x)

    x2 = torch.randn(2, 3, 8, 8)
    m2 = _SiblingConvs2d().eval()
    with torch.no_grad():
        ref2 = m2(x2)
    gm2, rep2 = markat.simplify(
        m2, example_inputs=x2, config=SimplificationConfig(unified_egraph_mode=False)
    )
    with torch.no_grad():
        out2 = gm2(x2)
    assert any(r.rule_name == "sibling_conv_fusion" for r in rep2.rewrites)
    for o, r in zip(out2, ref2):
        assert torch.allclose(o, r, atol=1e-5, rtol=1e-5)
    assert sum(1 for n in gm2.graph.nodes if n.op == "call_module") == 1

    class _SiblingConvs1d(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.a = nn.Conv1d(4, 3, kernel_size=3, padding=1, bias=False)
            self.b = nn.Conv1d(4, 5, kernel_size=3, padding=1, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.cat([self.a(x), self.b(x)], dim=1)

    x1 = torch.randn(2, 4, 10)
    m1 = _SiblingConvs1d().eval()
    with torch.no_grad():
        ref1 = m1(x1)
    gm1, rep1 = markat.simplify(
        m1, example_inputs=x1, config=SimplificationConfig(unified_egraph_mode=False)
    )
    with torch.no_grad():
        out1 = gm1(x1)
    assert any(r.rule_name == "sibling_conv_fusion" for r in rep1.rewrites)
    assert torch.allclose(out1, ref1, atol=1e-5, rtol=1e-5)
    assert sum(1 for n in gm1.graph.nodes if n.op == "call_module") == 1

    # Chained two-stage fusion: second stage's input is an output of the first fused conv.
    class _ChainedSiblingConvs(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.a1 = nn.Conv2d(3, 4, 1)
            self.a2 = nn.Conv2d(3, 4, 1)
            self.b1 = nn.Conv2d(4, 2, 1)
            self.b2 = nn.Conv2d(4, 2, 1)

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            y1 = self.a1(x)
            y2 = self.a2(x)
            return self.b1(y1), self.b2(y1), y2

    mc = _ChainedSiblingConvs().eval()
    with torch.no_grad():
        refc = mc(x2)
    gmc = fx.symbolic_trace(mc)
    evc = fuse_horizontal_convs(gmc)
    with torch.no_grad():
        outc = gmc(x2)
    assert len(evc) == 2
    for o, r in zip(outc, refc):
        assert torch.allclose(o, r, atol=1e-5, rtol=1e-5)


def test_fuse_horizontal_convs_declines_on_guards_and_mismatches() -> None:
    """Safety guards: mismatched geometry, groups!=1, protected, shared weights, meta, skip_rewrites."""
    class _MismatchedAndShared(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.k3 = nn.Conv2d(4, 4, kernel_size=3, padding=1)
            self.k1 = nn.Conv2d(4, 4, kernel_size=1)
            self.g2a = nn.Conv2d(4, 4, kernel_size=3, padding=1, groups=2)
            self.g2b = nn.Conv2d(4, 4, kernel_size=3, padding=1, groups=2)
            self.shared = nn.Conv2d(4, 4, kernel_size=5, padding=2)

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
            return (
                self.k3(x),
                self.k1(x),
                self.g2a(x),
                self.g2b(x),
                self.shared(x),
                self.shared(x),
            )

    x = torch.randn(1, 4, 6, 6)
    gm = fx.symbolic_trace(_MismatchedAndShared().eval())
    assert fuse_horizontal_convs(gm) == []

    # Protected module pattern excludes matching siblings; skip_rewrites skips rewrite.
    class _ProtectedPair(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.head_a = nn.Conv2d(3, 4, kernel_size=1)
            self.head_b = nn.Conv2d(3, 4, kernel_size=1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.head_a(x) + self.head_b(x)

    mp = _ProtectedPair().eval()
    x_p = torch.randn(1, 3, 4, 4)
    with torch.no_grad():
        ref_p = mp(x_p)
    cfg = SimplificationConfig(
        unified_egraph_mode=False,
        quantization=QuantizationConfig(protected_module_patterns=("head_",)),
    )
    gm_p, rep_p = markat.simplify(mp, example_inputs=x_p, config=cfg)
    with torch.no_grad():
        out_p = gm_p(x_p)
    assert not any(r.rule_name == "sibling_conv_fusion" for r in rep_p.rewrites)
    assert torch.allclose(out_p, ref_p, atol=1e-5, rtol=1e-5)

    gm_skip = fx.symbolic_trace(_ProtectedPair().eval())
    assert (
        fuse_horizontal_convs(
            gm_skip, skip_rewrites={"horizontal_fusion:sibling_conv_fusion:0"}
        )
        == []
    )

    # Meta tensor / non-finite weight / mismatched bias dtype decline cleanly.
    class _InvalidConvs(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.meta_c = nn.Conv2d(3, 4, 1, device="meta")
            self.nan_c = nn.Conv2d(3, 4, 1)
            with torch.no_grad():
                self.nan_c.weight.fill_(float("nan"))
            self.bad_bias = nn.Conv2d(3, 4, 1)
            self.bad_bias.bias = nn.Parameter(torch.zeros(4, dtype=torch.float64))

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
            return self.meta_c(x), self.nan_c(x), self.bad_bias(x)

    gm_inv = fx.symbolic_trace(_InvalidConvs().eval())
    assert fuse_horizontal_convs(gm_inv) == []
