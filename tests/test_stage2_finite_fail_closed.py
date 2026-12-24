# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for Stage-2 fail-closed finiteness gate and CachedRuntimeOracle unwrapping."""

from __future__ import annotations

from unittest.mock import patch

import numpy as np
import onnx
from onnx import TensorProto, helper
import onnxruntime as ort

from markat.benchmark.oracle import LatencyStats
from markat.ponnx.schema import CHOICE_SITE_OP, PONNX_DOMAIN, PONNX_VERSION
from markat.resolve.cache import CachedRuntimeOracle, HardwareFingerprint, TimingCache
from markat.resolve.screener import Stage1ScreeningResult
import markat.resolve.stage2 as stage2_mod
from markat.resolve.stage2 import resolve_whole_graph


def _make_nan_choice_ponnx() -> onnx.ModelProto:
    """Build a single-site .ponnx model where candidate 0 is finite and candidate 1 emits NaN."""
    x_vi = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])
    y_vi = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])

    c0_graph = helper.make_graph(
        [helper.make_node("Identity", ["in0"], ["out0"], name="id_finite")],
        "cand0",
        [helper.make_tensor_value_info("in0", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("out0", TensorProto.FLOAT, [1, 4])],
    )
    nan_const = helper.make_tensor("nan_val", TensorProto.FLOAT, [1, 4], [float("nan")] * 4)
    c1_graph = helper.make_graph(
        [helper.make_node("Add", ["in0", "nan_val"], ["out0"], name="add_nan")],
        "cand1",
        [helper.make_tensor_value_info("in0", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("out0", TensorProto.FLOAT, [1, 4])],
        initializer=[nan_const],
    )
    site = helper.make_node(
        CHOICE_SITE_OP,
        ["x"],
        ["y"],
        domain=PONNX_DOMAIN,
        name="site_0",
        site_id="site_0",
        choice_group_id="g0",
        candidates=[c0_graph, c1_graph],
    )
    graph = helper.make_graph([site], "finite_gate_test", [x_vi], [y_vi])
    model = helper.make_model(
        graph,
        opset_imports=[
            helper.make_opsetid("", 17),
            helper.make_opsetid(PONNX_DOMAIN, 1),
        ],
    )
    model.ir_version = 10
    model.metadata_props.add(key="markat.ponnx_version", value=PONNX_VERSION)
    return model


def _stats(p50_ms: float) -> LatencyStats:
    return LatencyStats(
        p50_ms=p50_ms,
        p95_ms=p50_ms,
        p99_ms=p50_ms,
        mean_ms=p50_ms,
        std_ms=0.0,
        ci_low_ms=p50_ms,
        ci_high_ms=p50_ms,
        num_samples=5,
        samples_ms=(p50_ms,) * 5,
    )


class _FakeOracle:
    """Deterministic oracle returning faster latency for graphs containing Add (NaN candidate)."""

    def __init__(self, providers: tuple[str, ...] = ("CPUExecutionProvider",)) -> None:
        self.providers = providers

    def benchmark(
        self,
        model: onnx.ModelProto,
        input_feed: object,
        warmup_iters: int = 10,
        timed_iters: int = 50,
        enable_profiling: bool = False,
    ) -> LatencyStats:
        proto = model if isinstance(model, onnx.ModelProto) else onnx.load_from_string(model)
        has_add = any(n.op_type == "Add" for n in proto.graph.node)
        return _stats(1.0 if has_add else 5.0)


def _make_stage1() -> Stage1ScreeningResult:
    return Stage1ScreeningResult(
        winner_choices={"g0": 1},
        rankings={"g0": [1, 0]},
        relative_latency_shares={"g0": 1.0},
        candidate_stats={"g0": {0: _stats(5.0), 1: _stats(1.0)}},
    )


def test_stage2_rejects_nan_candidate_even_when_baseline_ref_is_none(tmp_path) -> None:
    ponnx = _make_nan_choice_ponnx()
    feed = {"x": np.ones((1, 4), dtype=np.float32)}
    real_run = stage2_mod._run_ort_outputs
    call_count = 0

    def _fail_first_call(model, inp, providers=None):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return None
        return real_run(model, inp, providers=providers)

    cache = TimingCache(cache_dir=tmp_path)
    fp = HardwareFingerprint(
        os_name="Test",
        arch="x86_64",
        cpu_model="test-cpu",
        ep_name="CPUExecutionProvider",
        ep_version="1.0",
    )
    wrapped = CachedRuntimeOracle(_FakeOracle(), cache, fingerprint=fp)

    with patch.object(stage2_mod, "_run_ort_outputs", side_effect=_fail_first_call):
        result = resolve_whole_graph(
            ponnx,
            _make_stage1(),
            wrapped,
            feed,
            max_evaluations=5,
            check_output_finite=True,
        )

    assert result.winning_choices == {"g0": 0}
    assert result.fell_back_to_baseline is True
    assert result.rejected_for_parity >= 1
    assert call_count >= 2

    sess = ort.InferenceSession(
        result.winning_model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    out = sess.run(None, feed)[0]
    assert np.isfinite(out).all()
    np.testing.assert_allclose(out, feed["x"])


def test_stage2_rejects_candidate_when_baseline_ref_none_and_sqnr_required() -> None:
    ponnx = _make_nan_choice_ponnx()
    feed = {"x": np.ones((1, 4), dtype=np.float32)}
    real_run = stage2_mod._run_ort_outputs
    call_count = 0

    def _fail_first_call(model, inp, providers=None):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return None
        return real_run(model, inp, providers=providers)

    with patch.object(stage2_mod, "_run_ort_outputs", side_effect=_fail_first_call):
        result = resolve_whole_graph(
            ponnx,
            _make_stage1(),
            _FakeOracle(),
            feed,
            max_evaluations=5,
            check_output_finite=False,
            min_sqnr_db=20.0,
        )

    assert result.winning_choices == {"g0": 0}
    assert result.fell_back_to_baseline is True
    assert result.rejected_for_parity >= 1


def test_stage2_unwraps_cached_runtime_oracle_providers(tmp_path) -> None:
    ponnx = _make_nan_choice_ponnx()
    feed = {"x": np.ones((1, 4), dtype=np.float32)}
    seen_providers: list[object] = []
    real_run = stage2_mod._run_ort_outputs

    def _record_providers(model, inp, providers=None):
        seen_providers.append(providers)
        return real_run(model, inp, providers=providers)

    cache = TimingCache(cache_dir=tmp_path)
    fp = HardwareFingerprint(
        os_name="Test",
        arch="x86_64",
        cpu_model="test-cpu",
        ep_name="CPUExecutionProvider",
        ep_version="1.0",
    )
    custom_eps = ("CPUExecutionProvider",)
    wrapped = CachedRuntimeOracle(_FakeOracle(providers=custom_eps), cache, fingerprint=fp)

    with patch.object(stage2_mod, "_run_ort_outputs", side_effect=_record_providers):
        result = resolve_whole_graph(
            ponnx,
            _make_stage1(),
            wrapped,
            feed,
            max_evaluations=5,
            check_output_finite=True,
        )

    assert seen_providers
    assert all(p == custom_eps for p in seen_providers)
    assert result.winning_choices == {"g0": 0}
    assert result.rejected_for_parity >= 1


def test_stage2_allows_finite_candidate_when_baseline_ref_none_and_no_sqnr() -> None:
    x_vi = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])
    y_vi = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])

    c0_graph = helper.make_graph(
        [helper.make_node("Identity", ["in0"], ["out0"], name="id0")],
        "cand0",
        [helper.make_tensor_value_info("in0", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("out0", TensorProto.FLOAT, [1, 4])],
    )
    one = helper.make_tensor("one_val", TensorProto.FLOAT, [1, 4], [1.0] * 4)
    c1_graph = helper.make_graph(
        [helper.make_node("Add", ["in0", "one_val"], ["out0"], name="add_one")],
        "cand1",
        [helper.make_tensor_value_info("in0", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("out0", TensorProto.FLOAT, [1, 4])],
        initializer=[one],
    )
    site = helper.make_node(
        CHOICE_SITE_OP,
        ["x"],
        ["y"],
        domain=PONNX_DOMAIN,
        name="site_0",
        site_id="site_0",
        choice_group_id="g0",
        candidates=[c0_graph, c1_graph],
    )
    graph = helper.make_graph([site], "finite_ok_test", [x_vi], [y_vi])
    ponnx = helper.make_model(
        graph,
        opset_imports=[
            helper.make_opsetid("", 17),
            helper.make_opsetid(PONNX_DOMAIN, 1),
        ],
    )
    ponnx.ir_version = 10
    ponnx.metadata_props.add(key="markat.ponnx_version", value=PONNX_VERSION)

    feed = {"x": np.ones((1, 4), dtype=np.float32)}
    real_run = stage2_mod._run_ort_outputs
    call_count = 0

    def _fail_first_call(model, inp, providers=None):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return None
        return real_run(model, inp, providers=providers)

    with patch.object(stage2_mod, "_run_ort_outputs", side_effect=_fail_first_call):
        result = resolve_whole_graph(
            ponnx,
            _make_stage1(),
            _FakeOracle(),
            feed,
            max_evaluations=5,
            check_output_finite=True,
        )

    assert result.winning_choices == {"g0": 1}
    assert result.rejected_for_parity == 0
    assert result.fell_back_to_baseline is False
