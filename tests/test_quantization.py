"""Tests for sensitivity-aware mixed-precision quantization and SQNR guardrails."""

from __future__ import annotations

import torch
import torch.nn as nn

import markat
from markat.config import (
    AlgebraicConfig,
    QuantScheme,
    QuantizationConfig,
    SimplificationConfig,
    StructuralConfig,
)
from markat.quantization.ops import INT4GroupwiseLinear


def test_int4_groupwise_true_bit_packing() -> None:
    torch.manual_seed(30)
    lin = nn.Linear(256, 128, bias=False).eval()
    q4 = INT4GroupwiseLinear(lin, group_size=64)

    # Original FP32 bytes = 256 * 128 * 4 = 131,072 bytes
    # Packed INT4 = 128 * 128 * 1 (16,384) + 128 * 4 * 2 (1,024) = 17,408 bytes (~7.5x smaller!)
    assert q4.packed_weight.dtype == torch.uint8
    assert q4.effective_parameter_bytes() == 17_408

    x = torch.randn(8, 256)
    with torch.no_grad():
        ref = lin(x)
        out = q4(x)
    fid = markat.FidelityMetrics.compute(ref, out)
    assert fid.sqnr_db > 16.0


def test_mixed_precision_respects_tight_vs_relaxed_sqnr_budgets() -> None:
    torch.manual_seed(31)

    class MultiLayerMLP(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.l1 = nn.Linear(128, 256)
            self.l2 = nn.Linear(256, 256)
            self.l3 = nn.Linear(256, 128)
            # Amplify downstream sensitivity of l1 via large l3 gain
            with torch.no_grad():
                self.l3.weight.mul_(4.0)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = torch.nn.functional.gelu(self.l1(x))
            x = torch.nn.functional.gelu(self.l2(x))
            return self.l3(x)

    m = MultiLayerMLP().eval()
    cal = [torch.randn(16, 128) for _ in range(4)]

    # 1. Relaxed budget (20 dB): allows aggressive INT4 / INT8 compression
    cfg_relaxed = SimplificationConfig(
        algebraic=AlgebraicConfig(enabled=False),
        structural=StructuralConfig(enabled=False),
        quantization=QuantizationConfig(min_sqnr_db=20.0, max_relative_l2_error=0.15),
    )
    _, rep_relaxed = markat.simplify(m, example_inputs=cal[0], calibration_data=cal, config=cfg_relaxed)
    assert rep_relaxed.fidelity is not None
    assert rep_relaxed.fidelity.sqnr_db >= 19.75
    assert rep_relaxed.memory_compression_ratio > 3.5

    # 2. Strict budget (38 dB): planner + guardrail upgrades sensitive layers to INT8 / BF16 / FP32
    cfg_strict = SimplificationConfig(
        algebraic=AlgebraicConfig(enabled=False),
        structural=StructuralConfig(enabled=False),
        quantization=QuantizationConfig(min_sqnr_db=38.0, max_relative_l2_error=0.02),
    )
    _, rep_strict = markat.simplify(m, example_inputs=cal[0], calibration_data=cal, config=cfg_strict)
    assert rep_strict.fidelity is not None
    assert rep_strict.fidelity.sqnr_db >= 37.75
    assert rep_strict.after.parameter_bytes >= rep_relaxed.after.parameter_bytes


def test_activation_outlier_steers_away_from_w8a8_dynamic() -> None:
    torch.manual_seed(32)

    class OutlierModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.outlier_proj = nn.Linear(128, 128, bias=False)
            self.smooth_proj = nn.Linear(128, 128, bias=False)

        def forward(self, x_outlier: torch.Tensor, x_smooth: torch.Tensor) -> torch.Tensor:
            return self.outlier_proj(x_outlier) + self.smooth_proj(x_smooth)

    m = OutlierModel().eval()
    # Realistic SmoothQuant-style scenario: channel 0 has huge activation spike (250.0)
    # paired with small weight column, so per-token W8A8 crushes informative channels 1..127!
    with torch.no_grad():
        m.outlier_proj.weight[:, 0] *= 0.005
    cal = []
    for _ in range(4):
        xo = torch.randn(32, 128) * 0.1
        # Massive activation spike on channel 0 degrades per-token W8A8 dynamic quantization!
        xo[:, 0] = 250.0
        xs = torch.randn(32, 128)
        cal.append((xo, xs))

    cfg = SimplificationConfig(
        algebraic=AlgebraicConfig(enabled=False),
        structural=StructuralConfig(enabled=False),
        quantization=QuantizationConfig(
            candidate_schemes=[
                QuantScheme.FP32,
                QuantScheme.INT8_WEIGHT_ONLY,
                QuantScheme.INT8_DYNAMIC,
            ],
            min_sqnr_db=32.0,
        ),
    )
    _, report = markat.simplify(m, example_inputs=cal[0], calibration_data=cal, config=cfg)

    assert report.fidelity is not None
    assert report.fidelity.sqnr_db >= 31.75
    # `outlier_proj` should NOT be assigned W8A8 INT8_DYNAMIC because channel-0 spike crushes W8A8 SQNR!
    assert report.quantization_map["outlier_proj"].scheme != QuantScheme.INT8_DYNAMIC
