# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for whole-block GroupNorm e-graph lifting and extraction."""

from __future__ import annotations

import torch
import torch.fx as fx
import torch.nn as nn

from markat.config import SimplificationConfig
from markat.egraph.pass_runner import _is_unified_liftable_module, run_egraph_simplification
from markat.frontend.metadata import propagate_metadata


def test_group_norm_module_round_trips_with_parity() -> None:
    class GNBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gn_affine = nn.GroupNorm(4, 16, eps=1e-5, affine=True)
            self.gn_plain = nn.GroupNorm(4, 16, eps=1e-5, affine=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.gn_plain(self.gn_affine(torch.relu(torch.relu(x))))

    torch.manual_seed(0)
    model = GNBlock().eval()
    assert _is_unified_liftable_module(model.gn_affine)
    assert _is_unified_liftable_module(model.gn_plain)

    x = torch.randn(2, 16, 4, 4)
    gm = fx.symbolic_trace(model)
    propagate_metadata(gm, (x,))

    cfg = SimplificationConfig()
    cfg.algebraic.enable_egraph = True
    cfg.algebraic.unified_egraph_mode = True
    events = run_egraph_simplification(gm, cfg.algebraic, cfg.hardware, example_inputs=(x,))
    assert len(events) >= 1
    gn_calls = [
        n
        for n in gm.graph.nodes
        if n.op == "call_function" and n.target is torch.nn.functional.group_norm
    ]
    assert len(gn_calls) == 2
    with torch.no_grad():
        assert torch.allclose(gm(x), model(x), rtol=1e-5, atol=1e-5)
