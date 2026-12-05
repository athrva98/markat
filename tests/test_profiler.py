"""Tests for mask observation, activation capture, and sensitivity amplification."""

from __future__ import annotations

import pytest
import torch
import torch.fx as fx
import torch.nn as nn

from markat.calibration.profiler import (
    CalibrationProfiler,
    _extract_primary_tensor,
    _MaskObservingInterpreter,
    _sample_activation_stats,
)


def test_sample_activation_stats_empty_and_bounded() -> None:
    assert _sample_activation_stats([]) == (None, 0.0, 0.0, 0.0, 0.0)

    sample = torch.tensor([[-3.0, 1.0], [2.0, -4.0]])
    merged, max_abs, p999, min_v, max_v = _sample_activation_stats([sample])
    assert merged is not None and torch.equal(merged, sample)
    assert max_abs == 4.0
    assert 3.99 < p999 <= 4.0
    assert min_v == -4.0
    assert max_v == 2.0


def test_extract_primary_tensor_variants() -> None:
    t = torch.randn(2, 3)
    assert _extract_primary_tensor(t) is t
    assert _extract_primary_tensor((None, t)) is t
    assert _extract_primary_tensor([None, (t,)]) is t
    assert _extract_primary_tensor({"a": None, "b": {"c": t}}) is t
    assert _extract_primary_tensor(42) is None
    assert _extract_primary_tensor(None) is None


class _MaskedMHA(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.mha = nn.MultiheadAttention(16, 4, batch_first=True)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        out, _ = self.mha(x, x, x, attn_mask=mask, need_weights=False)
        return out


def test_collect_masks_empty_failing_and_invariant() -> None:
    profiler = CalibrationProfiler()
    gm = fx.symbolic_trace(_MaskedMHA().eval())
    x = torch.randn(1, 8, 16)
    mask = torch.zeros(8, 8)

    assert profiler.collect_masks(gm, []) == {}

    bad = fx.symbolic_trace(nn.Sequential(nn.Linear(4, 4)))
    assert profiler.collect_masks(bad, [(torch.randn(2, 8),)]) == {}

    invariant = profiler.collect_masks(gm, [(x, mask), (x, mask)])
    assert len(invariant) == 1
    assert invariant[next(iter(invariant))].shape == (8, 8)

    varying = torch.ones(8, 8)
    assert profiler.collect_masks(gm, [(x, mask), (x, varying)]) == {}


def test_mask_interpreter_records_baddbmm() -> None:
    root = nn.Module()
    root.register_buffer("mask", torch.zeros(1, 8, 8))
    graph = fx.Graph()
    x = graph.placeholder("x")
    mask = graph.get_attr("mask")
    q = graph.call_function(torch.reshape, (x, (1, 8, 2)))
    kt = graph.call_function(torch.transpose, (q, 1, 2))
    scores = graph.call_function(torch.baddbmm, (mask, q, kt))
    graph.output(scores)
    gm = fx.GraphModule(root, graph)

    interp = _MaskObservingInterpreter(gm)
    with torch.no_grad():
        interp.run(torch.randn(1, 8, 2))
    assert interp.seen_masks
    assert len(next(iter(interp.seen_masks.values()))) == 1


class _Encoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 8, 3)
        self.unused = nn.Linear(8, 8)
        self.fc = nn.Linear(8 * 6 * 6, 4)

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        return self.fc(self.conv(img).flatten(1))


def test_collect_activations_linear_and_conv() -> None:
    torch.manual_seed(150)
    gm = fx.symbolic_trace(_Encoder().eval())
    batches = [(torch.randn(2, 3, 8, 8),) for _ in range(2)]
    profiler = CalibrationProfiler()

    profile = profiler.collect_layer_activations_and_sensitivity(
        gm, batches, output_channel_weights=[1.0, 2.0, 0.5, 1.0]
    )
    assert set(profile.layer_stats) == {"conv", "fc"}
    assert "unused" not in profile.layer_stats
    assert profile.layer_stats["conv"].sample_inputs.shape[1:] == (3, 8, 8)
    assert profile.layer_stats["fc"].sample_inputs.shape[-1] == 8 * 6 * 6
    assert profile.layer_stats["fc"].amplification_factor >= 1e-6
    assert profile.reference_outputs and profile.mean_output_energy > 0

    empty = profiler.collect_layer_activations_and_sensitivity(gm, [])
    assert empty.layer_stats == {} and empty.reference_outputs == []


def test_collect_activations_captures_bounded_output_statistics() -> None:
    torch.manual_seed(152)
    gm = fx.symbolic_trace(_Encoder().eval())
    batches = [(torch.randn(2, 3, 8, 8),) for _ in range(2)]
    profile = CalibrationProfiler(
        max_tokens_per_layer=5, max_conv_samples=2
    ).collect_layer_activations_and_sensitivity(gm, batches)

    conv = profile.layer_stats["conv"]
    assert conv.out_sample_inputs is not None
    # Bounded by max_conv_samples.
    assert conv.out_sample_inputs.shape == (2, 8, 6, 6)
    assert conv.out_max_abs_activation > 0.0
    assert conv.out_max_abs_activation == pytest.approx(
        float(conv.out_sample_inputs.abs().max())
    )
    assert conv.out_min_activation <= conv.out_max_activation
    assert 0.0 < conv.out_percentile_999_abs <= conv.out_max_abs_activation

    fc = profile.layer_stats["fc"]
    assert fc.out_sample_inputs is not None
    # Bounded by max_tokens_per_layer, flattened like the input samples.
    assert fc.out_sample_inputs.shape == (4, 4)
    assert fc.out_max_abs_activation == pytest.approx(
        float(fc.out_sample_inputs.abs().max())
    )
    assert fc.out_min_activation <= fc.out_max_activation


def test_collect_activations_without_tensor_output() -> None:
    root = nn.Module()
    root.add_module("fc", nn.Linear(4, 4))
    graph = fx.Graph()
    x = graph.placeholder("x")
    graph.call_module("fc", (x,))
    graph.output(42)
    gm = fx.GraphModule(root, graph)

    profile = CalibrationProfiler().collect_layer_activations_and_sensitivity(
        gm, [(torch.randn(2, 4),)]
    )
    assert profile.reference_outputs == []
    assert profile.layer_stats["fc"].amplification_factor == 1.0


def test_sensitivity_hook_exception_falls_back_to_unit_amplification() -> None:
    torch.manual_seed(151)
    gm = fx.symbolic_trace(nn.Sequential(nn.Linear(8, 8)))
    batches = [(torch.randn(2, 8),) for _ in range(2)]
    original_forward = gm.get_submodule("0").forward
    calls = {"n": 0}

    def flaky(x: torch.Tensor) -> torch.Tensor:
        calls["n"] += 1
        if calls["n"] > len(batches):
            raise RuntimeError("perturbation probe failure")
        return original_forward(x)

    gm.get_submodule("0").forward = flaky  # type: ignore[method-assign]
    profile = CalibrationProfiler().collect_layer_activations_and_sensitivity(gm, batches)
    assert profile.layer_stats["0"].amplification_factor == 1.0
