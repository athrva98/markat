# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Tests for NaN/Inf and optional SQNR/cosine parity safety gates in resolve_ponnx."""

from __future__ import annotations

import numpy as np
import onnx
from onnx import TensorProto, helper
import pytest

from markat.benchmark.oracle import LatencyStats
from markat.ponnx.schema import (
    PONNX_DOMAIN,
    PONNX_OPSET_VERSION,
    make_choice_site_node,
)
from markat.resolve.screener import Stage1ScreeningResult
from markat.resolve.stage2 import _outputs_pass_parity_gate, _run_ort_outputs, resolve_whole_graph


class _FakeFasterNonBaselineOracle:
    """Reports candidate 1 as much faster than baseline candidate 0."""

    ep_name = "CPUExecutionProvider"

    def benchmark(self, model: onnx.ModelProto, input_feed: object, *, enable_profiling: bool = False) -> LatencyStats:
        is_bad = any(n.op_type == "Div" for n in model.graph.node)
        p50 = 1.0 if is_bad else 10.0
        return LatencyStats(
            p50_ms=p50,
            p95_ms=p50,
            p99_ms=p50,
            mean_ms=p50,
            std_ms=0.0,
            ci_low_ms=p50,
            ci_high_ms=p50,
            num_samples=3,
            samples_ms=(p50, p50, p50),
        )


def _make_nan_candidate_ponnx() -> onnx.ModelProto:
    x_vi = helper.make_tensor_value_info("x", TensorProto.FLOAT, [4])
    y_vi = helper.make_tensor_value_info("y", TensorProto.FLOAT, [4])
    zero_init = helper.make_tensor("zero", TensorProto.FLOAT, [4], [0.0, 0.0, 0.0, 0.0])

    # Candidate 0 (baseline): Identity(x) -> finite
    g0 = helper.make_graph(
        [helper.make_node("Identity", ["x"], ["y"], name="base_id")],
        "cand_0",
        [x_vi],
        [y_vi],
    )
    # Candidate 1 (faster according to oracle, but produces NaN via 0 / 0)
    g1 = helper.make_graph(
        [helper.make_node("Div", ["zero", "zero"], ["y"], name="bad_div")],
        "cand_1",
        [x_vi],
        [y_vi],
    )
    site = make_choice_site_node(
        site_id="site_0",
        choice_group_id="g0",
        candidates=[g0, g1],
        candidate_meta=[{"precision": "fp32"}, {"precision": "fp16"}],
        inputs=["x"],
        outputs=["y"],
    )
    graph = helper.make_graph([site], "root", [x_vi], [y_vi], [zero_init])
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid(PONNX_DOMAIN, PONNX_OPSET_VERSION)],
    )
    model.ir_version = 10
    return model


def test_outputs_pass_parity_gate_cases() -> None:
    ref = [np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)]
    assert _outputs_pass_parity_gate(ref, ref)
    assert not _outputs_pass_parity_gate(ref, [np.array([np.nan, 2.0, 3.0, 4.0], dtype=np.float32)])
    assert not _outputs_pass_parity_gate(ref, [np.array([np.inf, 2.0, 3.0, 4.0], dtype=np.float32)])
    assert not _outputs_pass_parity_gate(ref, [])
    noisy = [np.array([1.0, 2.0, 3.0, 4.5], dtype=np.float32)]
    assert _outputs_pass_parity_gate(ref, noisy, min_sqnr_db=10.0, min_cosine=0.99)
    assert not _outputs_pass_parity_gate(ref, noisy, min_sqnr_db=40.0)
    assert not _outputs_pass_parity_gate(ref, [np.array([-1.0, -2.0, -3.0, -4.0], dtype=np.float32)], min_cosine=0.9)
    ints = [np.array([1, 2, 3], dtype=np.int64)]
    assert _outputs_pass_parity_gate(ints, ints, min_sqnr_db=50.0)


def test_resolve_whole_graph_rejects_faster_nan_candidate() -> None:
    ponnx = _make_nan_candidate_ponnx()
    stage1 = Stage1ScreeningResult(
        rankings={"g0": [1, 0]},
        winner_choices={"g0": 1},
        relative_latency_shares={"g0": 1.0},
    )
    feed = {"x": np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)}
    res = resolve_whole_graph(
        ponnx,
        stage1,
        _FakeFasterNonBaselineOracle(),
        feed,
        max_evaluations=5,
        check_output_finite=True,
    )
    assert res.winning_choices == {"g0": 0}
    assert res.fell_back_to_baseline is True
    assert res.rejected_for_parity >= 1


def test_parity_gate_edge_cases_and_ort_helper() -> None:
    # _run_ort_outputs invalid / empty / missing input / broken model paths
    model = helper.make_model(
        helper.make_graph(
            [helper.make_node("Identity", ["x"], ["y"])],
            "id_g",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2])],
        ),
        opset_imports=[helper.make_opsetid("", 17)],
    )
    model.ir_version = 10
    assert _run_ort_outputs(model, {}) is None
    assert _run_ort_outputs(model, "not_a_mapping") is None
    assert _run_ort_outputs(model, {"wrong_name": np.ones(2, dtype=np.float32)}) is None
    broken = onnx.ModelProto()
    assert _run_ort_outputs(broken, {"x": np.ones(2, dtype=np.float32)}) is None

    # _outputs_pass_parity_gate size mismatch and zero-norm cosine mismatch
    ref = [np.array([1.0, 2.0], dtype=np.float32)]
    assert not _outputs_pass_parity_gate(
        ref, [np.array([1.0, 2.0, 3.0], dtype=np.float32)], min_sqnr_db=10.0
    )
    zeros = [np.zeros(2, dtype=np.float32)]
    assert not _outputs_pass_parity_gate(zeros, ref, min_cosine=0.5)
    assert _outputs_pass_parity_gate(zeros, zeros, min_cosine=0.5)

    # Wrapper oracle with _oracle.providers and non-matching feed (cand_outputs is None)
    class _WrappedOracle:
        def __init__(self) -> None:
            self._oracle = _FakeFasterNonBaselineOracle()
            self._oracle.providers = ("CPUExecutionProvider",)  # type: ignore[attr-defined]

        def benchmark(self, m: onnx.ModelProto, f: object, *, enable_profiling: bool = False) -> LatencyStats:
            return self._oracle.benchmark(m, f, enable_profiling=enable_profiling)

    ponnx = _make_nan_candidate_ponnx()
    stage1 = Stage1ScreeningResult(
        rankings={"g0": [1, 0]},
        winner_choices={"g0": 1},
        relative_latency_shares={"g0": 1.0},
    )
    with pytest.raises(RuntimeError, match="Baseline parity input mismatch"):
        resolve_whole_graph(
            ponnx, stage1, _WrappedOracle(), {"other": np.ones(4, dtype=np.float32)}, max_evaluations=5
        )

    # Parity disabled path
    res_disabled = resolve_whole_graph(
        ponnx,
        stage1,
        _FakeFasterNonBaselineOracle(),
        {"x": np.ones(4, dtype=np.float32)},
        max_evaluations=5,
        check_output_finite=False,
    )
    assert res_disabled.rejected_for_parity == 0
