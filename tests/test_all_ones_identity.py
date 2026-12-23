# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for constant all-ones tensor identity elision in Rust e-graph."""

from __future__ import annotations

import torch
import torch.nn as nn

from markat.config import SimplificationConfig
from markat.egraph.pass_runner import _tensor_const_interval
from markat.simplifier import MarkatSimplifier


def test_tensor_const_interval_cases() -> None:
    assert _tensor_const_interval(torch.ones(4)) == (1.0, 1.0)
    assert _tensor_const_interval(torch.tensor([-1.0, 1.0])) is None
    nan_iv = _tensor_const_interval(torch.tensor([1.0, float("nan")]))
    assert nan_iv is not None and torch.isnan(torch.tensor(nan_iv[0])).item()
    assert _tensor_const_interval(torch.empty(0)) is None
    assert _tensor_const_interval(torch.ones(2, dtype=torch.complex64)) is None
    assert _tensor_const_interval("not-a-tensor") is None

    class BrokenTensor(torch.Tensor):
        def detach(self) -> torch.Tensor:
            raise RuntimeError("detach failed")

    broken = BrokenTensor()
    assert _tensor_const_interval(broken) is None


def test_all_ones_buffer_mul_is_elided_by_egraph() -> None:
    class AllOnesScale(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("scale", torch.ones(8))
            self.register_buffer("mixed", torch.tensor([1.0, -1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return (x * self.scale) * self.mixed

    model = AllOnesScale().eval()
    x = torch.randn(2, 8)
    cfg = SimplificationConfig()
    cfg.algebraic.enable_egraph = True
    cfg.quantization.enabled = False
    gm, _report = MarkatSimplifier(cfg).simplify(model, (x,))
    mul_ops = [n for n in gm.graph.nodes if "mul" in str(n.target)]
    assert len(mul_ops) == 1
    assert torch.allclose(gm(x), model(x))
