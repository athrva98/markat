# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Regression tests verifying e-graph lifting never strips custom nn.* subclass forwards."""

from __future__ import annotations

import torch
import torch.nn as nn

from markat.config import SimplificationConfig
from markat.simplifier import MarkatSimplifier


def test_conv_and_linear_subclasses_keep_custom_forward() -> None:
    class ScaledLinear(nn.Linear):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return super().forward(x) * 2.0

    class ScaledConv2d(nn.Conv2d):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return super().forward(x) + 1.0

    class Net(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = ScaledConv2d(3, 4, 3, padding=1)
            self.lin = ScaledLinear(4, 2)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.lin(self.conv(x).mean(dim=(-2, -1)))

    torch.manual_seed(0)
    m = Net().eval()
    x = torch.randn(1, 3, 8, 8)
    cfg = SimplificationConfig()
    cfg.algebraic.enable_egraph = True
    cfg.quantization.enabled = False
    gm, _ = MarkatSimplifier(cfg).simplify(m, (x,))
    with torch.no_grad():
        assert torch.allclose(gm(x), m(x), rtol=1e-5, atol=1e-5)
