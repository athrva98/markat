# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for deterministic FLOP/byte RooflineCostModel and removal of uncalibrated latency priors."""

from __future__ import annotations

import torch
import torch.fx as fx
import torch.nn as nn

import markat.cost_model as cost_model_mod
from markat.cost_model import RooflineCostModel
from markat.frontend.ingest import ingest_model
from markat.frontend.metadata import propagate_metadata


def test_dead_latency_prior_helpers_removed() -> None:
    for removed in (
        "BACKEND_ROOFLINE_PRESETS",
        "HardwareRooflineParams",
        "get_backend_roofline_params",
        "calibrate_cost_model_from_proof",
    ):
        assert not hasattr(cost_model_mod, removed)
    assert not hasattr(RooflineCostModel, "estimate_latency_ms")


def test_cost_model_evaluate_graph_work_units() -> None:
    model = nn.Sequential(nn.Linear(16, 32), nn.ReLU()).eval()
    x = (torch.randn(2, 16),)
    gm = ingest_model(model, x)
    propagate_metadata(gm, x)
    cost_model = RooflineCostModel()
    stats = cost_model.evaluate_graph(gm)
    assert stats.num_call_ops == 2
    assert stats.estimated_flops > 0.0
    assert stats.estimated_mem_bytes > 0.0
    assert stats.parameter_bytes == (16 * 32 + 32) * 4


def test_cost_model_matmul_batch_b_and_custom_estimate_flops() -> None:
    cost_model = RooflineCostModel()
    assert cost_model.matmul_flops((4, 8), (2, 3, 8, 16)) == float(2 * 6 * 4 * 16 * 8)

    class _CustomMod(nn.Module):
        def estimate_flops(self, in_shapes: list[tuple[int, ...]]) -> float:
            return 1234.0

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x

    gm = fx.symbolic_trace(_CustomMod())
    for node in gm.graph.nodes:
        if node.op == "call_module":
            flops, _ = cost_model.estimate_node_cost(node, dict(gm.named_modules()))
            assert flops == 1234.0
