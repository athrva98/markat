# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Hardware-free CI proof suite for AOT candidate numerical fidelity gate (MKT-1811)."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
import onnx
from onnx import TensorProto, helper
import pytest
import torch
import torch.nn as nn

from markat.egraph import (
    FidelityDropEvent,
    FidelityGateReport,
    FidelityTolerances,
    filter_frontier_by_fidelity,
)


def _make_onnx_linear(weight_val: float, bias_val: float = 0.0, *, two_inputs: bool = False) -> onnx.ModelProto:
    """Build a minimal deterministic ONNX model for CPU ORT evaluation."""
    if two_inputs:
        x_info = helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 4])
        y_info = helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 4])
        out_info = helper.make_tensor_value_info("out", TensorProto.FLOAT, [2, 4])
        scale_init = helper.make_tensor("scale", TensorProto.FLOAT, [1], [weight_val])
        add_node = helper.make_node("Add", ["x", "y"], ["sum_xy"])
        mul_node = helper.make_node("Mul", ["sum_xy", "scale"], ["out"])
        graph = helper.make_graph(
            [add_node, mul_node],
            "two_input_linear",
            [x_info, y_info],
            [out_info],
            initializer=[scale_init],
        )
    else:
        x_info = helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 4])
        out_info = helper.make_tensor_value_info("out", TensorProto.FLOAT, [2, 4])
        scale_init = helper.make_tensor("scale", TensorProto.FLOAT, [1], [weight_val])
        bias_init = helper.make_tensor("bias", TensorProto.FLOAT, [1], [bias_val])
        mul_node = helper.make_node("Mul", ["x", "scale"], ["scaled"])
        add_node = helper.make_node("Add", ["scaled", "bias"], ["out"])
        graph = helper.make_graph(
            [mul_node, add_node],
            "affine",
            [x_info],
            [out_info],
            initializer=[scale_init, bias_init],
        )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    return model


class _TinyMLP(nn.Module):
    def __init__(self, pert: float = 0.0) -> None:
        super().__init__()
        self.fc1 = nn.Linear(4, 8, bias=False)
        self.fc2 = nn.Linear(8, 4, bias=False)
        with torch.no_grad():
            self.fc1.weight.copy_(torch.eye(8, 4))
            self.fc2.weight.copy_(torch.eye(4, 8) + pert)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(torch.relu(self.fc1(x)))


@dataclass(frozen=True)
class _SyntheticCandidate:
    name: str
    scale: float
    bias: float = 0.0
    negate: bool = False
    bad_shape: bool = False
    emit_nan: bool = False


def test_option_zero_pinned_and_non_equivalent_pruned_pytorch() -> None:
    torch.manual_seed(0)
    calib = [torch.randn(3, 4), torch.randn(3, 4)]

    # Candidate 0: baseline MLP
    # Candidate 1: numerically identical (1e-6 perturbation, well within default tolerances)
    # Candidate 2: moderate drift -> violates max_abs_err & sqnr_db
    # Candidate 3: large sign-flip -> violates cosine_sim, sqnr_db, max_abs_err
    candidates = [
        _TinyMLP(pert=0.0),
        _TinyMLP(pert=1e-6),
        _TinyMLP(pert=0.15),
        _TinyMLP(pert=-2.0),
    ]

    kept, report = filter_frontier_by_fidelity(candidates, None, calib)
    assert isinstance(report, FidelityGateReport)
    assert report.frontier_size == 4
    assert 1 <= len(kept) <= len(candidates)
    assert kept[0] is candidates[0]
    assert kept[1] is candidates[1]
    assert report.kept_indices == (0, 1)
    assert len(report.dropped_events) == 2

    ev2, ev3 = report.dropped_events
    assert isinstance(ev2, FidelityDropEvent)
    assert ev2.candidate_idx == 2
    assert "sqnr_db=" in ev2.reason
    assert "max_abs_err=" in ev2.reason

    assert ev3.candidate_idx == 3
    assert "cosine_sim=" in ev3.reason
    assert ev3.cosine_sim < 0.999


def test_all_other_candidates_pruned_preserves_option_zero_invariant() -> None:
    calib = [torch.ones(2, 4)]
    candidates = [
        _SyntheticCandidate("opt0", scale=1.0),
        _SyntheticCandidate("bad_bias", scale=1.0, bias=0.5),
        _SyntheticCandidate("bad_nan", scale=1.0, emit_nan=True),
        _SyntheticCandidate("bad_shape", scale=1.0, bad_shape=True),
    ]

    def build(c: _SyntheticCandidate) -> Any:
        def fn(x: torch.Tensor) -> torch.Tensor:
            if c.bad_shape:
                return x[:, :2]
            if c.emit_nan:
                return torch.full_like(x, float("nan"))
            return x * c.scale + c.bias

        return fn

    kept, report = filter_frontier_by_fidelity(candidates, build, calib)
    assert len(kept) == 1
    assert kept[0].name == "opt0"
    assert report.kept_indices == (0,)
    assert [e.candidate_idx for e in report.dropped_events] == [1, 2, 3]
    assert "max_abs_err=" in report.dropped_events[0].reason
    assert math.isnan(report.dropped_events[1].max_abs_err)
    assert report.dropped_events[2].reason.startswith("output_shape_mismatch:")


def test_onnx_ort_cpu_evaluation_single_and_multi_input() -> None:
    rng = np.random.default_rng(42)
    calib_single = [torch.from_numpy(rng.standard_normal((2, 4)).astype(np.float32))]

    onnx_candidates = [
        _make_onnx_linear(2.0, 0.0),
        _make_onnx_linear(2.0 + 1e-6, 0.0),
        _make_onnx_linear(2.5, 0.5),
    ]
    kept, report = filter_frontier_by_fidelity(onnx_candidates, lambda m: m, calib_single)
    assert report.kept_indices == (0, 1)
    assert len(kept) == 2
    assert len(report.dropped_events) == 1
    assert report.dropped_events[0].candidate_idx == 2

    # Multi-input ONNX via tuple and dict batches
    x = rng.standard_normal((2, 4)).astype(np.float32)
    y = rng.standard_normal((2, 4)).astype(np.float32)
    two_in_cands = [
        _make_onnx_linear(1.0, two_inputs=True),
        _make_onnx_linear(1.0 + 1e-6, two_inputs=True),
        _make_onnx_linear(3.0, two_inputs=True),
    ]
    kept_t, rep_t = filter_frontier_by_fidelity(two_in_cands, None, [(x, y)])
    assert rep_t.kept_indices == (0, 1)
    assert len(kept_t) == 2

    kept_d, rep_d = filter_frontier_by_fidelity(two_in_cands, None, [{"x": x, "y": y}])
    assert rep_d.kept_indices == (0, 1)
    assert len(kept_d) == 2


def test_mapping_tuple_numpy_and_scalar_outputs() -> None:
    calib_dict = [{"a": torch.ones(2, 3), "b": torch.full((2, 3), 2.0)}]
    calib_tuple = [(torch.ones(2, 3), torch.full((2, 3), 2.0))]

    def fn_dict(a: torch.Tensor, b: torch.Tensor) -> dict[str, Any]:
        return {"sum": a + b, "np": (a * 2.0).numpy(), "scalar": 1.5, "empty": ()}

    def fn_tuple(a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, float]:
        return (a + b, 1.5)

    kept_d, rep_d = filter_frontier_by_fidelity([fn_dict, fn_dict], None, calib_dict)
    assert rep_d.kept_indices == (0, 1)
    assert len(kept_d) == 2

    kept_t, rep_t = filter_frontier_by_fidelity([fn_tuple, fn_tuple], None, calib_tuple)
    assert rep_t.kept_indices == (0, 1)
    assert len(kept_t) == 2


def test_evaluation_error_on_candidate_records_drop_event() -> None:
    calib = [torch.ones(2, 4)]

    def ok(x: torch.Tensor) -> torch.Tensor:
        return x

    def crashes(x: torch.Tensor) -> torch.Tensor:
        raise RuntimeError("boom")

    def bad_leaf(x: torch.Tensor) -> Any:
        return "not_a_tensor"

    kept, report = filter_frontier_by_fidelity(
        [ok, crashes, bad_leaf, "not_callable"],
        None,
        calib,
    )
    assert len(kept) == 1
    assert report.kept_indices == (0,)
    assert len(report.dropped_events) == 3
    for ev in report.dropped_events:
        assert ev.reason.startswith("evaluation_error:")
        assert ev.sqnr_db == float("-inf")
        assert ev.max_abs_err == float("inf")
        assert ev.cosine_sim == 0.0


def test_invalid_inputs_and_tolerances_raise() -> None:
    calib = [torch.ones(2, 4)]

    with pytest.raises(ValueError, match="candidates must be non-empty"):
        filter_frontier_by_fidelity([], None, calib)

    bad_evaluator: Any = 123
    with pytest.raises(TypeError, match="evaluator must be callable or None"):
        filter_frontier_by_fidelity([lambda x: x], bad_evaluator, calib)

    with pytest.raises(ValueError, match="calibration_inputs must be non-empty"):
        filter_frontier_by_fidelity([lambda x: x], None, [])

    with pytest.raises(TypeError, match="Evaluated candidate must be callable"):
        filter_frontier_by_fidelity([42], None, calib)

    with pytest.raises(TypeError, match="Unsupported model output leaf type"):
        filter_frontier_by_fidelity([lambda x: "bad"], None, calib)

    with pytest.raises(ValueError, match="min_sqnr_db must not be NaN"):
        FidelityTolerances(min_sqnr_db=float("nan"))

    with pytest.raises(ValueError, match="max_abs_err must be non-negative"):
        FidelityTolerances(max_abs_err=-1e-3)

    with pytest.raises(ValueError, match="min_cosine must be in"):
        FidelityTolerances(min_cosine=1.5)

    # ONNX input arity mismatch on baseline raises ValueError
    two_in = _make_onnx_linear(1.0, two_inputs=True)
    with pytest.raises(ValueError, match="ONNX input arity mismatch"):
        filter_frontier_by_fidelity([two_in], None, [(torch.ones(2, 4),)])

    with pytest.raises(ValueError, match="ONNX model expects 2 inputs"):
        filter_frontier_by_fidelity([two_in], None, [torch.ones(2, 4)])
