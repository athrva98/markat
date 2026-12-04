"""Tests for structured Linear weight specialization (BlockDiagonalLinear and LowRankLinear)."""

from __future__ import annotations

import torch
import torch.nn as nn

import markat
from markat.config import AlgebraicConfig, QuantizationConfig, SimplificationConfig, StructuralConfig
from markat.structure.ops import BlockDiagonalLinear, LowRankLinear


def test_block_diagonal_linear_detection_and_parity() -> None:
    torch.manual_seed(20)

    class BlockDiagNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc = nn.Linear(256, 256, bias=True)
            with torch.no_grad():
                self.fc.weight.zero_()
                for b in range(4):
                    self.fc.weight[b * 64 : (b + 1) * 64, b * 64 : (b + 1) * 64].normal_(0, 0.2)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.fc(x)

    m = BlockDiagNet().eval()
    x = torch.randn(3, 16, 256)
    cfg = SimplificationConfig(
        algebraic=AlgebraicConfig(enabled=False),
        structural=StructuralConfig(enabled=True),
        quantization=QuantizationConfig(enabled=False),
    )
    gm, report = markat.simplify(m, example_inputs=x, config=cfg)

    with torch.no_grad():
        assert torch.allclose(m(x), gm(x), atol=1e-5)

    bd_mods = [mod for mod in gm.modules() if isinstance(mod, BlockDiagonalLinear)]
    assert len(bd_mods) == 1
    assert bd_mods[0].num_blocks == 4
    assert report.flop_reduction_ratio >= 0.74


def test_low_rank_svd_linear_factorization() -> None:
    torch.manual_seed(21)

    class LowRankNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc = nn.Linear(256, 256, bias=True)
            with torch.no_grad():
                u = torch.randn(256, 12) * 0.2
                v = torch.randn(12, 256) * 0.2
                self.fc.weight.copy_(u @ v)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.fc(x)

    m = LowRankNet().eval()
    x = torch.randn(4, 16, 256)
    cfg = SimplificationConfig(
        algebraic=AlgebraicConfig(enabled=False),
        structural=StructuralConfig(enabled=True, svd_max_rel_error=1e-3),
        quantization=QuantizationConfig(enabled=False),
    )
    gm, report = markat.simplify(m, example_inputs=x, config=cfg)

    with torch.no_grad():
        assert torch.allclose(m(x), gm(x), atol=1e-4)

    lr_mods = [mod for mod in gm.modules() if isinstance(mod, LowRankLinear)]
    assert len(lr_mods) == 1
    assert lr_mods[0].rank == 12
    assert report.flop_reduction_ratio >= 0.85
