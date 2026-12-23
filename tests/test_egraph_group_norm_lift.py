# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for whole-block GroupNorm e-graph lifting and extraction."""

from __future__ import annotations

import torch
import torch.nn as nn

from markat.config import SimplificationConfig
from markat.simplifier import MarkatSimplifier


def test_group_norm_module_round_trips_with_parity() -> None:
    class GNBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gn_affine = nn.GroupNorm(4, 16, eps=1e-5, affine=True)
            self.gn_plain = nn.GroupNorm(4, 16, eps=1e-5, affine=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.gn_plain(self.gn_affine(x))

    torch.manual_seed(0)
    model = GNBlock().eval()
    x = torch.randn(2, 16, 4, 4)
    cfg = SimplificationConfig()
    cfg.algebraic.enable_egraph = True
    cfg.quantization.enabled = False
    gm, _report = MarkatSimplifier(cfg).simplify(model, (x,))
    with torch.no_grad():
        assert torch.allclose(gm(x), model(x), rtol=1e-5, atol=1e-5)
