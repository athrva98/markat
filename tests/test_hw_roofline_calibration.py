# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for hardware-calibrated roofline parameters and proof calibration."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from markat.cost_model import (
    BACKEND_ROOFLINE_PRESETS,
    HardwareRooflineParams,
    RooflineCostModel,
    calibrate_cost_model_from_proof,
    get_backend_roofline_params,
)
from markat.frontend.ingest import ingest_model
from markat.frontend.metadata import propagate_metadata


def test_backend_roofline_presets_and_latency_estimation() -> None:
    for backend in ("cpu_mlas", "cpu_openvino", "gpu_cuda", "gpu_trt", "tpu_xla"):
        params = get_backend_roofline_params(backend)
        assert params is BACKEND_ROOFLINE_PRESETS[backend]
        assert params.ridge_flops_per_byte > 0.0
        # Memory-bound vs compute-bound check + launch + layout-copy penalty
        lat_zero = params.estimate_latency_ms(0.0, 0.0, op_launches=0.0, layout_copies=0.0)
        assert lat_zero == 0.0
        lat = params.estimate_latency_ms(1e6, 1e6, op_launches=2.0, layout_copies=1.0)
        assert lat > 2.0 * params.launch_overhead_ms + params.layout_copy_penalty_ms

    model = nn.Sequential(nn.Linear(16, 16), nn.ReLU()).eval()
    x = (torch.randn(2, 16),)
    gm = ingest_model(model, x)
    propagate_metadata(gm, x)
    cost_model = RooflineCostModel()
    est_cpu = cost_model.estimate_latency_ms(gm, backend="cpu_mlas")
    est_gpu = cost_model.estimate_latency_ms(
        gm,
        params=get_backend_roofline_params("gpu_cuda"),
        layout_copies=1.0,
    )
    assert est_cpu > 0.0
    assert est_gpu > 0.0


def test_roofline_params_validation_and_proof_calibration() -> None:
    with pytest.raises(ValueError, match="peak_gflops"):
        HardwareRooflineParams("x", 0.0, 10.0, 0.01, 0.01)
    with pytest.raises(ValueError, match="mem_bandwidth_gbps"):
        HardwareRooflineParams("x", 10.0, 0.0, 0.01, 0.01)
    with pytest.raises(ValueError, match="launch_overhead_ms"):
        HardwareRooflineParams("x", 10.0, 10.0, -0.01, 0.01)
    with pytest.raises(ValueError, match="layout_copy_penalty_ms"):
        HardwareRooflineParams("x", 10.0, 10.0, 0.01, -0.01)
    with pytest.raises(ValueError, match="Unknown backend"):
        get_backend_roofline_params("nonexistent_backend")

    proof = {
        "results": [
            {
                "backend": "gpu_cuda",
                "baseline": {"p50_ms": 0.80},
                "resolved": {"p50_ms": 0.60},
                "vs_baseline": {"speedup": 0.80 / 0.60},
            },
            {
                "backend": "gpu_cuda",
                "baseline": {"p50_ms": 0.0},
                "resolved": {"p50_ms": 0.15},
                "vs_baseline": {"speedup": 1.0},
            },
        ]
    }
    cal = calibrate_cost_model_from_proof(proof, backend="gpu_cuda")
    assert cal["backend"] == "gpu_cuda"
    assert cal["sample_count"] == 2
    assert cal["mean_speedup_vs_baseline"] > 1.0
    assert cal["calibrated_params"].launch_overhead_ms < get_backend_roofline_params("gpu_cuda").launch_overhead_ms
    assert len(cal["surrogate_weights"]) == 5

    cal_auto = calibrate_cost_model_from_proof(
        proof,
        base_params=get_backend_roofline_params("gpu_cuda"),
    )
    assert cal_auto["backend"] == "gpu_cuda"

    with pytest.raises(ValueError, match="non-empty 'results'"):
        calibrate_cost_model_from_proof({"results": []})
    with pytest.raises(ValueError, match="No matching results"):
        calibrate_cost_model_from_proof(proof, backend="tpu_xla")


def test_cost_model_matmul_batch_b_and_custom_estimate_flops() -> None:
    import torch.fx as fx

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
