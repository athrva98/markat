"""Tests for local E-Graph equality saturation, affine norm folding, and sibling fusion."""

from __future__ import annotations

import torch
import torch.nn as nn

import markat
from markat.config import QuantizationConfig, SimplificationConfig, StructuralConfig


def _algebra_only_config(horizontal_fusion: bool = True) -> SimplificationConfig:
    cfg = SimplificationConfig(
        structural=StructuralConfig(enabled=False),
        quantization=QuantizationConfig(enabled=False),
    )
    cfg.algebraic.enable_horizontal_fusion = horizontal_fusion
    return cfg


def test_egraph_collapses_dense_linear_chain() -> None:
    torch.manual_seed(1)

    class DenseChain(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.l1 = nn.Linear(128, 128)
            self.l2 = nn.Linear(128, 128)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.l2(self.l1(x))

    m = DenseChain().eval()
    x = torch.randn(4, 16, 128)
    gm, report = markat.simplify(m, example_inputs=x, config=_algebra_only_config())

    with torch.no_grad():
        ref = m(x)
        out = gm(x)

    assert torch.allclose(ref, out, atol=1e-4)
    # Two sequential 128x128 Linears should collapse into a single Linear!
    lin_layers = [mod for mod in gm.modules() if type(mod) is nn.Linear]
    assert len(lin_layers) == 1
    assert report.flop_reduction_ratio > 0.45


def test_egraph_preserves_low_rank_bottleneck_chain() -> None:
    torch.manual_seed(2)

    class BottleneckChain(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.down = nn.Linear(256, 8, bias=False)
            self.up = nn.Linear(8, 256, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.up(self.down(x))

    m = BottleneckChain().eval()
    x = torch.randn(4, 32, 256)
    gm, report = markat.simplify(m, example_inputs=x, config=_algebra_only_config())

    with torch.no_grad():
        assert torch.allclose(m(x), gm(x), atol=1e-5)

    # Cost model must NOT collapse (256->8->256) into dense (256->256), which would increase FLOPs 16x!
    assert report.after.estimated_flops <= report.before.estimated_flops * 1.01


def test_egraph_merges_lora_adapter_branch_into_single_linear() -> None:
    torch.manual_seed(3)

    class LoRALinearBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.base = nn.Linear(128, 128, bias=True)
            self.lora_a = nn.Linear(128, 16, bias=False)
            self.lora_b = nn.Linear(16, 128, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.base(x) + self.lora_b(self.lora_a(x))

    m = LoRALinearBlock().eval()
    x = torch.randn(2, 32, 128)
    gm, report = markat.simplify(
        m, example_inputs=x, config=_algebra_only_config(horizontal_fusion=False)
    )

    with torch.no_grad():
        assert torch.allclose(m(x), gm(x), atol=1e-4)

    # Base + LoRA_B(LoRA_A(x)) merged via associativity + distributivity + constant folding into ONE Linear!
    lin_layers = [mod for mod in gm.modules() if type(mod) is nn.Linear]
    assert len(lin_layers) == 1
    assert report.after.estimated_flops < report.before.estimated_flops


def test_egraph_merges_lora_adapter_branch_into_single_linear_unified() -> None:
    torch.manual_seed(3)

    class LoRALinearBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.base = nn.Linear(128, 128, bias=True)
            self.lora_a = nn.Linear(128, 16, bias=False)
            self.lora_b = nn.Linear(16, 128, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.base(x) + self.lora_b(self.lora_a(x))

    m = LoRALinearBlock().eval()
    x = torch.randn(2, 32, 128)
    cfg = _algebra_only_config(horizontal_fusion=False)
    cfg.unified_egraph_mode = True
    cfg.algebraic.unified_egraph_mode = True
    gm, report = markat.simplify(m, example_inputs=x, config=cfg)

    with torch.no_grad():
        assert torch.allclose(m(x), gm(x), atol=1e-4)

    lin_layers = [mod for mod in gm.modules() if type(mod) is nn.Linear]
    assert len(lin_layers) == 1
    assert report.after.estimated_flops < report.before.estimated_flops


def test_layout_involution_and_scale_absorption() -> None:
    torch.manual_seed(4)

    class RedundantLayoutAndScale(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(64, 64, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            y = x.transpose(1, 2).transpose(1, 2)
            y = y.permute(0, 2, 1).permute(0, 2, 1)
            # ``- 0.0`` is the exact zero spelling (MKT-1306): ``+ 0.0``
            # would flip a -0.0 input and must be kept, not absorbed away.
            y = (y / 4.0) * 1.0 - 0.0
            return self.proj(y)

    m = RedundantLayoutAndScale().eval()
    x = torch.randn(2, 16, 64)
    gm, report = markat.simplify(m, example_inputs=x, config=_algebra_only_config())

    with torch.no_grad():
        assert torch.allclose(m(x), gm(x), atol=1e-5)
    assert report.after.num_call_ops == 1


def test_conv_bn_layernorm_folding_and_horizontal_fusion() -> None:
    torch.manual_seed(5)

    class NormAndParallelProj(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv2d(16, 32, kernel_size=3, padding=1)
            self.bn = nn.BatchNorm2d(32)
            self.ln = nn.LayerNorm(32)
            self.q = nn.Linear(32, 32)
            self.k = nn.Linear(32, 32)
            self.v = nn.Linear(32, 32)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = torch.relu(self.bn(self.conv(x)))
            # [B, C, H, W] -> [B, H*W, C]
            tokens = h.flatten(2).transpose(1, 2)
            normed = self.ln(tokens)
            return self.q(normed) + self.k(normed) + self.v(normed)

    m = NormAndParallelProj().eval()
    # Perturb BN running stats so fusion is non-trivial
    m.bn.running_mean.uniform_(-0.5, 0.5)
    m.bn.running_var.uniform_(0.5, 2.0)
    m.ln.weight.data.uniform_(0.5, 1.5)
    m.ln.bias.data.uniform_(-0.3, 0.3)

    x = torch.randn(2, 16, 8, 8)
    cfg = _algebra_only_config()
    gm, _ = markat.simplify(m, example_inputs=x, config=cfg)

    with torch.no_grad():
        assert torch.allclose(m(x), gm(x), atol=1e-4)

    # BatchNorm2d must be completely folded away, and LN affine parameters absorbed!
    assert not any(isinstance(mod, nn.BatchNorm2d) for mod in gm.modules())
    lns = [mod for mod in gm.modules() if isinstance(mod, nn.LayerNorm)]
    assert (
        (len(lns) == 1 and not lns[0].elementwise_affine)
        or any(
            n.op == "call_function"
            and n.target
            in (
                torch.nn.functional.layer_norm,
                torch.layer_norm,
                torch.ops.aten.layer_norm.default,
            )
            for n in gm.graph.nodes
        )
    )
