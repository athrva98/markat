"""Unit tests for Walsh-Hadamard rotations and SmoothQuant channel migration."""

from __future__ import annotations

import torch
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F

from markat.calibration.profiler import CalibrationProfile, LayerActivationStats
from markat.config import QuantizationConfig
from markat.quantization.smoothing import (
    apply_hadamard_lowrank_smoothing,
    apply_smoothquant_migration,
    build_block_hadamard,
)
from markat.structure.ops import LowRankLinear


def _config(**kwargs) -> QuantizationConfig:
    defaults = dict(enable_smoothquant=True, smoothquant_alpha=0.5)
    defaults.update(kwargs)
    return QuantizationConfig(**defaults)


def _linear_stats(sample: torch.Tensor, outlier_ratio: float = 8.0) -> LayerActivationStats:
    sample = sample.detach()
    return LayerActivationStats(
        sample_inputs=sample,
        output_energy=1.0,
        max_abs_activation=float(sample.abs().max()),
        percentile_999_abs=float(torch.quantile(sample.abs().reshape(-1), 0.999)),
        min_activation=float(sample.min()),
        max_activation=float(sample.max()),
        outlier_ratio=outlier_ratio,
    )


def test_build_block_hadamard_is_orthonormal_and_block_diagonal() -> None:
    for dim in (4, 8, 12, 64):
        h = build_block_hadamard(dim, device=torch.device("cpu"))
        assert h is not None and h.shape == (dim, dim)
        assert torch.allclose(h @ h.t(), torch.eye(dim), atol=1e-6)
        # Off-block entries are exactly zero when kron blocks are used.
        if dim == 12:
            assert torch.count_nonzero(h[0:4, 4:]) == 0

    assert build_block_hadamard(1, device=torch.device("cpu")) is None
    assert build_block_hadamard(2, device=torch.device("cpu")) is None
    assert build_block_hadamard(6, device=torch.device("cpu")) is None

    h16 = build_block_hadamard(8, device=torch.device("cpu"), dtype=torch.float16)
    assert h16 is not None and h16.dtype == torch.float16


def test_hadamard_rotation_preserves_low_rank_output() -> None:
    torch.manual_seed(60)
    in_features, rank, out_features = 24, 8, 16
    mod = LowRankLinear(
        in_features,
        rank,
        out_features,
        w_down=torch.randn(rank, in_features),
        w_up=torch.randn(out_features, rank),
        bias=torch.randn(out_features),
    )
    x = torch.randn(5, in_features)
    with torch.no_grad():
        ref = mod(x)
    events = apply_hadamard_lowrank_smoothing(mod)  # type: ignore[arg-type]
    assert [e.rule_name for e in events] == ["hadamard_bottleneck_rotation"]
    with torch.no_grad():
        assert torch.allclose(ref, mod(x), atol=1e-5)


def test_hadamard_rotation_skips_non_power_of_two_rank() -> None:
    mod = LowRankLinear(
        12,
        3,
        8,
        w_down=torch.randn(3, 12),
        w_up=torch.randn(8, 3),
    )
    assert apply_hadamard_lowrank_smoothing(mod) == []  # type: ignore[arg-type]


def test_smoothquant_migrates_layernorm_outlier_channels() -> None:
    torch.manual_seed(61)

    class ViTBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.ln = nn.LayerNorm(64)
            self.fc = nn.Linear(64, 32)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.fc(self.ln(x))

    model = ViTBlock().eval()
    with torch.no_grad():
        model.ln.weight[0] = 40.0
        model.fc.weight[:, 0] *= 0.01
    cal = torch.randn(8, 16, 64)
    cal[:, :, 0] = 60.0
    gm = fx.symbolic_trace(model)
    with torch.no_grad():
        ref = gm(cal)
        before_gamma = gm.ln.weight.detach().clone()

    profile = CalibrationProfile(
        layer_stats={"fc": _linear_stats(cal.reshape(-1, 64), outlier_ratio=8.0)}
    )
    events = apply_smoothquant_migration(gm, profile, _config())
    assert [e.rule_name for e in events] == ["smoothquant_channel_migration"]
    assert not torch.allclose(before_gamma, gm.ln.weight)
    with torch.no_grad():
        assert torch.allclose(ref, gm(cal), atol=1e-5)


def test_smoothquant_migrates_relu_upstream_without_affine_layernorm() -> None:
    torch.manual_seed(62)

    class Head(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.up = nn.Linear(64, 64)
            self.head_a = nn.Linear(64, 16)
            self.head_b = nn.Linear(64, 16)

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            h = F.relu(self.up(x))
            return self.head_a(h), self.head_b(h)

    model = Head().eval()
    with torch.no_grad():
        model.up.weight[0] *= 0.01
    cal = torch.randn(8, 64)
    cal[:, 0] = 50.0
    gm = fx.symbolic_trace(model)
    with torch.no_grad():
        ref_a, ref_b = gm(cal)
        up_out = F.relu(gm.up(cal))

    profile = CalibrationProfile(
        layer_stats={
            "head_a": _linear_stats(up_out, outlier_ratio=9.0),
            "head_b": _linear_stats(up_out, outlier_ratio=9.0),
        }
    )
    events = apply_smoothquant_migration(gm, profile, _config())
    assert [e.rule_name for e in events] == ["smoothquant_channel_migration"]
    with torch.no_grad():
        out_a, out_b = gm(cal)
    assert torch.allclose(ref_a, out_a, atol=1e-5)
    assert torch.allclose(ref_b, out_b, atol=1e-5)


def test_smoothquant_layernorm_without_affine_parameters() -> None:
    torch.manual_seed(63)

    class NoAffineBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.ln = nn.LayerNorm(32, elementwise_affine=False)
            self.fc = nn.Linear(32, 16)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.fc(self.ln(x))

    model = NoAffineBlock().eval()
    cal = torch.randn(8, 32)
    cal[:, 0] = 40.0
    gm = fx.symbolic_trace(model)
    with torch.no_grad():
        ref = gm(cal)

    profile = CalibrationProfile(layer_stats={"fc": _linear_stats(cal, outlier_ratio=8.0)})
    events = apply_smoothquant_migration(gm, profile, _config())
    assert events
    assert gm.ln.elementwise_affine is True
    assert gm.ln.bias is not None
    assert torch.allclose(gm.ln.bias, torch.zeros(32))
    with torch.no_grad():
        assert torch.allclose(ref, gm(cal), atol=1e-5)


def test_smoothquant_skips_non_candidate_graphs() -> None:
    class LNBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.ln = nn.LayerNorm(64)
            self.fc = nn.Linear(64, 32)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.fc(self.ln(x))

    model = LNBlock().eval()
    cal = torch.randn(4, 64)
    gm = fx.symbolic_trace(model)

    # Disabled by config and missing profile both short-circuit.
    assert apply_smoothquant_migration(gm, CalibrationProfile(), _config(enable_smoothquant=False)) == []
    assert apply_smoothquant_migration(gm, None, _config()) == []

    # No per-layer stats / empty samples / low outlier ratio all skip migration.
    assert apply_smoothquant_migration(gm, CalibrationProfile(), _config()) == []
    empty = LayerActivationStats(sample_inputs=torch.empty(0), output_energy=1.0, outlier_ratio=8.0)
    assert apply_smoothquant_migration(gm, CalibrationProfile(layer_stats={"fc": empty}), _config()) == []
    tame = _linear_stats(cal, outlier_ratio=1.0)
    assert apply_smoothquant_migration(gm, CalibrationProfile(layer_stats={"fc": tame}), _config()) == []


def test_smoothquant_skips_shared_and_multiply_called_linears() -> None:
    class SharedConsumer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.ln = nn.LayerNorm(32)
            self.fc = nn.Linear(32, 16)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.ln(x)
            return self.fc(h) + h

    model = SharedConsumer().eval()
    cal = torch.randn(8, 32)
    gm = fx.symbolic_trace(model)
    stats = CalibrationProfile(layer_stats={"fc": _linear_stats(cal, outlier_ratio=8.0)})
    assert apply_smoothquant_migration(gm, stats, _config()) == []

    class RepeatedLinear(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.ln = nn.LayerNorm(32)
            self.fc = nn.Linear(32, 16)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.ln(x)
            return self.fc(h) * self.fc(h)

    repeated = RepeatedLinear().eval()
    rgm = fx.symbolic_trace(repeated)
    stats = CalibrationProfile(layer_stats={"fc": _linear_stats(cal, outlier_ratio=8.0)})
    assert apply_smoothquant_migration(rgm, stats, _config()) == []


def test_smoothquant_skips_shape_mismatched_layernorm() -> None:
    class TwoDimNorm(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.ln = nn.LayerNorm((2, 16))
            self.fc = nn.Linear(16, 8)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.fc(self.ln(x))

    model = TwoDimNorm().eval()
    cal = torch.randn(8, 2, 16)
    gm = fx.symbolic_trace(model)
    stats = CalibrationProfile(layer_stats={"fc": _linear_stats(cal, outlier_ratio=8.0)})
    assert apply_smoothquant_migration(gm, stats, _config()) == []
