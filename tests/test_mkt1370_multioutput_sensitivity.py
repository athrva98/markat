"""MKT-1370: quantization sensitivity must cover every graph output.

The calibration profiler, planner distortion budget, and end-to-end
guardrail historically measured only the *primary* (first) output tensor
of a graph. For a multi-output graph (e.g. a hoisted scene encoder whose
outputs are the per-layer cache tensors consumed downstream), layers that
feed only later outputs measured amplification_factor at the 1e-6 floor,
priced at ~zero distortion, and were freely assigned FP8 even when the
output they actually feed collapsed below the SQNR floor -- while the
primary output passed verification untouched.

Fixture: a two-head model. ``trunk_a`` feeds output 0 only; a three-Linear
``branch_b`` chain with downstream gain feeds output 1 only. Pre-fix the
planner assigns FP8 to every branch_b layer (distortion ~1e-13) and the
all-output SQNR lands below the 26 dB floor; post-fix branch_b sensitivity
is measured against output 1 and the selection respects the floor.
"""

from __future__ import annotations

import copy

import torch
import torch.fx as fx
import torch.nn as nn

from markat.calibration.profiler import (
    CalibrationProfiler,
    _extract_output_tensors,
    _output_reference_tensor,
)
from markat.config import QuantScheme, QuantizationConfig
from markat.quantization.ops import build_quantized_module
from markat.quantization.planner import (
    _measure_end_to_end_fidelity,
    run_mixed_precision_quantization,
)
from markat.report import FidelityMetrics


class _TwoHead(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.trunk_a = nn.Linear(32, 32)
        self.branch_b1 = nn.Linear(32, 32)
        self.branch_b2 = nn.Linear(32, 32)
        self.branch_b3 = nn.Linear(32, 32)
        with torch.no_grad():
            self.branch_b2.weight.mul_(2.0)
            self.branch_b3.weight.mul_(2.0)

    def forward(self, x: torch.Tensor):
        a = self.trunk_a(x)
        b = self.branch_b3(self.branch_b2(self.branch_b1(x))) * 4.0
        return a, b


def _fixture():
    torch.manual_seed(1370)
    return _TwoHead().eval(), torch.randn(4, 32)


def _all_output_sqnr(ref, approx) -> FidelityMetrics:
    r = torch.cat([t.detach().float().reshape(-1) for t in ref])
    a = torch.cat([t.detach().float().reshape(-1) for t in approx])
    return FidelityMetrics.compute(r, a)


def _planner_config(schemes) -> QuantizationConfig:
    return QuantizationConfig(
        candidate_schemes=schemes,
        min_weight_elements=0,
        protected_module_patterns=[],
        enable_smoothquant=False,
        verify_end_to_end=True,
        min_sqnr_db=26.0,
        max_relative_l2_error=0.05,
    )


# --- output extraction helpers: happy / fallback / boundary paths -----------

def test_extract_output_tensors_depth_first_and_skips_non_tensors() -> None:
    t1 = torch.randn(2, 3)
    t2 = torch.randn(2, 4)
    assert _extract_output_tensors(t1) == [t1]
    assert _extract_output_tensors((None, 42, t1, (t2,))) == [t1, t2]
    assert _extract_output_tensors({"a": t1, "b": {"c": t2}}) == [t1, t2]
    assert _extract_output_tensors((None, 42, "tag")) == []
    assert _extract_output_tensors(None) == []


def test_output_reference_tensor_batch_concat_and_boundaries() -> None:
    t1 = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    t2 = torch.arange(6, 14, dtype=torch.float32).reshape(2, 4)
    ref = _output_reference_tensor((t1, t2))
    assert ref is not None and ref.shape == (2, 7)
    assert torch.equal(ref[:, :3], t1)
    assert torch.equal(ref[:, 3:], t2)
    # Single tensor: identical to the legacy per-batch flattening.
    single = _output_reference_tensor(t1)
    assert single is not None and torch.equal(single, t1.reshape(2, -1))
    # Scalar output beside a batched tensor broadcasts on the batch dim.
    mixed = _output_reference_tensor((t1, torch.tensor(9.0)))
    assert mixed is not None and mixed.shape == (2, 4)
    assert torch.equal(mixed[:, 3], torch.full((2,), 9.0))
    # No tensor outputs at all: no reference (callers keep their fallbacks).
    assert _output_reference_tensor((None, 42)) is None
    assert _output_reference_tensor(None) is None


# --- profiler sensitivity covers every output -------------------------------

def test_profiler_amplification_sees_second_output() -> None:
    model, x = _fixture()
    gm = fx.symbolic_trace(copy.deepcopy(model))
    profile = CalibrationProfiler().collect_layer_activations_and_sensitivity(
        gm, [(x.clone(),)]
    )
    # branch_b layers feed only output 1, downstream of a gain product:
    # their amplification must reflect that, not the 1e-6 floor.
    assert profile.layer_stats["branch_b1"].amplification_factor > 1.0
    assert profile.layer_stats["branch_b2"].amplification_factor > 1.0
    # trunk_a feeds output 0 through identity downstream: amp ~= 1.
    assert 0.5 < profile.layer_stats["trunk_a"].amplification_factor < 2.0
    # Reference energy covers both outputs: (batch, 32 + 32) per sample.
    (ref,) = profile.reference_outputs
    assert ref.shape == (4, 64)
    with torch.no_grad():
        expected = torch.cat(
            [t.reshape(4, -1) for t in model(x)], dim=1
        )
    assert torch.equal(ref.float(), expected)


def test_profiler_hutchinson_amplification_sees_second_output() -> None:
    model, x = _fixture()
    gm = fx.symbolic_trace(copy.deepcopy(model))
    profile = CalibrationProfiler(
        sensitivity_estimator="hutchinson", hutchinson_probes=4
    ).collect_layer_activations_and_sensitivity(
        gm, [(x.clone(),)], output_channel_weights=[1.0] * 32
    )
    assert profile.layer_stats["branch_b1"].amplification_factor > 0.1


def test_measure_fidelity_returns_none_on_reference_mismatch() -> None:
    model, x = _fixture()
    gm = fx.symbolic_trace(copy.deepcopy(model))
    # A stale single-output reference (numel 128) cannot certify a
    # two-output graph (numel 256): measurement declines instead of
    # comparing misaligned vectors.
    fid = _measure_end_to_end_fidelity(
        gm, [(x.clone(),)], [torch.zeros(4, 32)]
    )
    assert fid is None


def test_profiler_channel_weights_apply_per_output() -> None:
    model, x = _fixture()
    gm = fx.symbolic_trace(copy.deepcopy(model))
    profile = CalibrationProfiler().collect_layer_activations_and_sensitivity(
        gm, [(x.clone(),)], output_channel_weights=[1.0] * 32
    )
    # Unit weights are the identity weighting: gain must still register.
    assert profile.layer_stats["branch_b1"].amplification_factor > 1.0


# --- planner selection + guardrail respect output 1 --------------------------

def test_planner_does_not_assign_fp8_to_second_output_branch() -> None:
    model, x = _fixture()
    profile = CalibrationProfiler().collect_layer_activations_and_sensitivity(
        fx.symbolic_trace(copy.deepcopy(model)), [(x.clone(),)]
    )
    gm = fx.symbolic_trace(copy.deepcopy(model))
    qmap: dict = {}
    run_mixed_precision_quantization(
        gm,
        _planner_config(
            [QuantScheme.FP32, QuantScheme.FP16, QuantScheme.FP8_E4M3_QDQ]
        ),
        profile=profile,
        verification_batches=[(x.clone(),)],
        quantization_map=qmap,
    )
    for name in ("branch_b1", "branch_b2", "branch_b3"):
        assert qmap[name].scheme != QuantScheme.FP8_E4M3_QDQ, (
            name,
            qmap[name].scheme,
        )
        # Priced distortion must be the measured one, not the 1e-6-amp floor.
        assert qmap[name].estimated_error > 1e-8
    with torch.no_grad():
        fid = _all_output_sqnr(model(x), gm(x))
    assert fid.sqnr_db >= 26.0
    assert fid.relative_l2_error <= 0.05


def test_end_to_end_fidelity_measures_all_outputs() -> None:
    model, x = _fixture()
    profile = CalibrationProfiler().collect_layer_activations_and_sensitivity(
        fx.symbolic_trace(copy.deepcopy(model)), [(x.clone(),)]
    )
    gm = fx.symbolic_trace(copy.deepcopy(model))
    # Force FP8 onto the second-output branch only: output 1 collapses
    # while output 0 stays exact; the guardrail measurement must see it.
    for name in ("branch_b1", "branch_b2", "branch_b3"):
        parent = gm.get_submodule(name.rsplit(".", 1)[0]) if "." in name else gm
        setattr(
            parent,
            name.rsplit(".", 1)[-1],
            build_quantized_module(
                dict(gm.named_modules())[name],
                QuantScheme.FP8_E4M3_QDQ,
                stats=profile.layer_stats[name],
            ),
        )
    fid = _measure_end_to_end_fidelity(
        gm, [(x.clone(),)], profile.reference_outputs
    )
    assert fid is not None
    assert fid.sqnr_db < 26.0


def test_planner_guardrail_upgrades_second_output_branch() -> None:
    model, x = _fixture()
    profile = CalibrationProfiler().collect_layer_activations_and_sensitivity(
        fx.symbolic_trace(copy.deepcopy(model)), [(x.clone(),)]
    )
    gm = fx.symbolic_trace(copy.deepcopy(model))
    qmap: dict = {}
    run_mixed_precision_quantization(
        gm,
        _planner_config([QuantScheme.FP32, QuantScheme.FP8_E4M3_QDQ]),
        profile=profile,
        verification_batches=[(x.clone(),)],
        quantization_map=qmap,
    )
    with torch.no_grad():
        fid = _all_output_sqnr(model(x), gm(x))
    assert fid.sqnr_db >= 26.0
    assert fid.relative_l2_error <= 0.05


# --- fallbacks: non-tensor outputs and single-output graphs ------------------

def test_planner_survives_graph_without_tensor_reference() -> None:
    class _Tagged(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(8, 8)

        def forward(self, x: torch.Tensor):
            return self.lin(x), "tagged"

    torch.manual_seed(1370)
    model = _Tagged().eval()
    x = torch.randn(2, 8)
    gm = fx.symbolic_trace(copy.deepcopy(model))
    profile = CalibrationProfiler().collect_layer_activations_and_sensitivity(
        gm, [(x.clone(),)]
    )
    # The tensor output still forms the reference; the tag is ignored.
    (ref,) = profile.reference_outputs
    assert ref.shape == (2, 8)
    qmap: dict = {}
    run_mixed_precision_quantization(
        gm,
        _planner_config([QuantScheme.FP32, QuantScheme.FP16]),
        profile=profile,
        verification_batches=[(x.clone(),)],
        quantization_map=qmap,
    )
    assert qmap["lin"].scheme in {QuantScheme.FP32, QuantScheme.FP16}


def test_single_output_graph_reference_and_amp_unchanged() -> None:
    class _Single(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc1 = nn.Linear(16, 16)
            self.fc2 = nn.Linear(16, 16)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.fc2(self.fc1(x))

    torch.manual_seed(1370)
    model = _Single().eval()
    x = torch.randn(3, 16)
    gm = fx.symbolic_trace(copy.deepcopy(model))
    profile = CalibrationProfiler().collect_layer_activations_and_sensitivity(
        gm, [(x.clone(),)]
    )
    (ref,) = profile.reference_outputs
    with torch.no_grad():
        assert torch.equal(ref.float(), model(x).float().reshape(3, -1))
    # fc2 perturbation reaches the output through identity: amp ~= 1.
    assert 0.5 < profile.layer_stats["fc2"].amplification_factor < 2.0
