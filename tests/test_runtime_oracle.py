# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for markat.benchmark.oracle."""

from __future__ import annotations

import gc
import json
from pathlib import Path
import subprocess
from typing import Any

import numpy as np
import onnx
from onnx import TensorProto, helper
import pytest
import torch

from markat.benchmark import (
    ORACLE_PRESETS,
    JaxXlaOracle,
    LatencyComparison,
    LatencyStats,
    MockRuntimeOracle,
    OrtEpOracle,
    RemoteHilOracle,
    RuntimeOracle,
    TrtexecOracle,
    compare_latencies,
    compute_latency_stats,
    create_oracle,
)


def _make_identity_onnx_proto() -> onnx.ModelProto:
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])
    node = helper.make_node("Identity", inputs=["x"], outputs=["y"])
    graph = helper.make_graph([node], "identity_graph", [x], [y])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    return model


def test_runtime_oracle_protocol_conformance() -> None:
    assert isinstance(MockRuntimeOracle(), RuntimeOracle)
    assert isinstance(OrtEpOracle(), RuntimeOracle)
    assert isinstance(TrtexecOracle(), RuntimeOracle)
    assert isinstance(RemoteHilOracle(transport=lambda req: {}), RuntimeOracle)


def test_compute_latency_stats_happy_and_boundary() -> None:
    samples = [10.0, 12.0, 11.0, 13.0, 9.0]
    stats = compute_latency_stats(samples, profile_trace_opt={"k": "v"})
    assert stats.num_samples == 5
    assert stats.p50_ms == pytest.approx(11.0)
    assert stats.p50_ms <= stats.p95_ms <= stats.p99_ms
    assert stats.mean_ms == pytest.approx(11.0)
    assert stats.std_ms > 0.0
    assert stats.ci_low_ms <= stats.mean_ms <= stats.ci_high_ms
    assert stats.profile_trace_opt == {"k": "v"}
    assert len(stats.samples_ms) == 5

    single = compute_latency_stats([7.5])
    assert single.num_samples == 1
    assert single.std_ms == 0.0
    assert single.ci_low_ms == 7.5
    assert single.ci_high_ms == 7.5

    constant = compute_latency_stats([4.0, 4.0, 4.0])
    assert constant.std_ms == 0.0
    assert constant.ci_low_ms == 4.0
    assert constant.ci_high_ms == 4.0


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"samples_ms": []}, "non-empty 1D"),
        ({"samples_ms": [[1.0, 2.0]]}, "non-empty 1D"),
        ({"samples_ms": [1.0], "alpha": 0.0}, "alpha"),
        ({"samples_ms": [1.0], "alpha": 1.0}, "alpha"),
        ({"samples_ms": [1.0], "bootstrap_resamples": 0}, "bootstrap_resamples"),
    ],
)
def test_compute_latency_stats_invalid_inputs(
    kwargs: dict[str, Any], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        compute_latency_stats(**kwargs)


def test_mock_runtime_oracle_deterministic_and_profiling() -> None:
    oracle = MockRuntimeOracle(base_latency_ms=20.0, jitter_ms=1.0, seed=123)
    proto = _make_identity_onnx_proto()
    feed = {"x": np.zeros((1, 4), dtype=np.float32)}

    s1 = oracle.benchmark(proto, feed, warmup_iters=2, timed_iters=30)
    s2 = oracle.benchmark(proto, feed, warmup_iters=2, timed_iters=30)
    assert s1 == s2
    assert s1.num_samples == 30
    assert s1.profile_trace_opt is None

    s_prof = oracle.benchmark(
        proto, feed, warmup_iters=3, timed_iters=15, enable_profiling=True
    )
    assert s_prof.profile_trace_opt == {
        "oracle": "mock",
        "warmup_iters": 3,
        "timed_iters": 15,
    }

    const_oracle = MockRuntimeOracle(
        base_latency_ms=5.0, jitter_ms=0.0, profile_trace="custom-trace"
    )
    s_const = const_oracle.benchmark(
        proto, feed, warmup_iters=0, timed_iters=4, enable_profiling=True
    )
    assert s_const.std_ms == 0.0
    assert s_const.profile_trace_opt == "custom-trace"


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"base_latency_ms": 0.0}, "base_latency_ms"),
        ({"jitter_ms": -0.1}, "jitter_ms"),
        ({"alpha": 1.5}, "alpha"),
    ],
)
def test_mock_runtime_oracle_invalid_init(
    kwargs: dict[str, Any], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        MockRuntimeOracle(**kwargs)


def test_mock_runtime_oracle_invalid_iters() -> None:
    oracle = MockRuntimeOracle()
    with pytest.raises(ValueError, match="warmup_iters"):
        oracle.benchmark(_make_identity_onnx_proto(), {}, warmup_iters=-1)
    with pytest.raises(ValueError, match="timed_iters"):
        oracle.benchmark(_make_identity_onnx_proto(), {}, timed_iters=0)


def test_compare_latencies_distinguishes_speedup_from_noise() -> None:
    slow = MockRuntimeOracle(base_latency_ms=20.0, jitter_ms=0.4, seed=1).benchmark(
        "unused", {}, timed_iters=60
    )
    fast = MockRuntimeOracle(base_latency_ms=12.0, jitter_ms=0.4, seed=2).benchmark(
        "unused", {}, timed_iters=60
    )
    cmp_fast = compare_latencies(slow, fast, alpha=0.05)
    assert isinstance(cmp_fast, LatencyComparison)
    assert cmp_fast.is_significant is True
    assert cmp_fast.is_faster is True
    assert cmp_fast.diff_ms < 0.0
    assert cmp_fast.speedup > 1.5
    assert cmp_fast.p_value < 0.001
    assert cmp_fast.ci_high_ms < 0.0
    assert cmp_fast.method == "welch_t+bootstrap"

    # Identical distributions with different seeds should not be significant.
    noise_a = MockRuntimeOracle(base_latency_ms=15.0, jitter_ms=1.0, seed=10).benchmark(
        "unused", {}, timed_iters=40
    )
    noise_b = MockRuntimeOracle(base_latency_ms=15.0, jitter_ms=1.0, seed=11).benchmark(
        "unused", {}, timed_iters=40
    )
    cmp_noise = compare_latencies(noise_a, noise_b, alpha=0.05)
    assert cmp_noise.is_significant is False
    assert cmp_noise.is_faster is False
    assert cmp_noise.ci_low_ms <= 0.0 <= cmp_noise.ci_high_ms


def test_compare_latencies_summary_only_and_zero_variance_edge_cases() -> None:
    base_summary = LatencyStats(
        p50_ms=10.0,
        p95_ms=11.0,
        p99_ms=12.0,
        mean_ms=10.0,
        std_ms=1.0,
        ci_low_ms=9.5,
        ci_high_ms=10.5,
        num_samples=30,
    )
    cand_summary = LatencyStats(
        p50_ms=6.0,
        p95_ms=7.0,
        p99_ms=8.0,
        mean_ms=6.0,
        std_ms=1.0,
        ci_low_ms=5.5,
        ci_high_ms=6.5,
        num_samples=30,
    )
    cmp_summary = compare_latencies(base_summary, cand_summary)
    assert cmp_summary.method == "welch_t"
    assert cmp_summary.is_significant is True
    assert cmp_summary.is_faster is True
    assert cmp_summary.ci_low_ms < cmp_summary.diff_ms < cmp_summary.ci_high_ms

    zero_a = compute_latency_stats([5.0, 5.0, 5.0])
    zero_b = compute_latency_stats([5.0, 5.0, 5.0])
    cmp_eq = compare_latencies(zero_a, zero_b)
    assert cmp_eq.t_statistic == 0.0
    assert cmp_eq.p_value == 1.0
    assert cmp_eq.is_significant is False

    zero_fast = compute_latency_stats([3.0, 3.0, 3.0])
    cmp_zf = compare_latencies(zero_a, zero_fast)
    assert cmp_zf.t_statistic == float("-inf")
    assert cmp_zf.p_value == 0.0
    assert cmp_zf.is_faster is True

    zero_origin = compute_latency_stats([0.0])
    assert compare_latencies(zero_a, zero_origin).speedup == float("inf")
    assert compare_latencies(zero_origin, zero_origin).speedup == 1.0
    assert compare_latencies(zero_a, cand_summary).is_faster is False
    assert compare_latencies(zero_a, cand_summary).is_significant is True
    assert compare_latencies(base_summary, zero_fast).is_faster is True

    with pytest.raises(ValueError, match="num_samples >= 1"):
        compare_latencies(
            LatencyStats(0, 0, 0, 0, 0, 0, 0, num_samples=0),
            zero_a,
        )
    with pytest.raises(ValueError, match="bootstrap_resamples"):
        compare_latencies(zero_a, zero_b, bootstrap_resamples=0)


def test_ort_ep_oracle_cpu_and_profiling(tmp_path: Path) -> None:
    proto = _make_identity_onnx_proto()
    feed = {"x": np.ones((1, 4), dtype=np.float32)}

    oracle = OrtEpOracle(
        providers=[("cpu", {"intra_op_num_threads": 1})],
        adaptive_warmup=True,
        max_warmup_iters=4,
        warmup_cv_threshold=10.0,
        profile_dir=tmp_path / "profiles",
    )
    gc_before = gc.isenabled()
    stats = oracle.benchmark(
        proto, feed, warmup_iters=2, timed_iters=5, enable_profiling=True
    )
    assert gc.isenabled() == gc_before
    assert stats.num_samples == 5
    assert stats.p50_ms <= stats.p95_ms <= stats.p99_ms
    assert stats.profile_trace_opt is not None
    assert Path(stats.profile_trace_opt).exists()

    # Non-adaptive warmup with zero warmup iters and temp profile dir.
    onnx_path = tmp_path / "id.onnx"
    onnx.save(proto, onnx_path)
    oracle_plain = OrtEpOracle(providers=["CPUExecutionProvider"], adaptive_warmup=False)
    stats_plain = oracle_plain.benchmark(
        onnx_path, feed, warmup_iters=0, timed_iters=3, enable_profiling=False
    )
    assert stats_plain.num_samples == 3
    assert stats_plain.profile_trace_opt is None

    # Fixed warmup without adaptive early stop.
    stats_fixed = oracle_plain.benchmark(
        onnx_path, feed, warmup_iters=2, timed_iters=2, enable_profiling=True
    )
    assert stats_fixed.num_samples == 2
    assert stats_fixed.profile_trace_opt is not None

    # Adaptive warmup with tight threshold and custom SessionOptions.
    import onnxruntime as ort

    oracle_tight = OrtEpOracle(
        session_options=ort.SessionOptions(),
        adaptive_warmup=True,
        max_warmup_iters=7,
        warmup_cv_threshold=1e-9,
    )
    stats_tight = oracle_tight.benchmark(
        onnx_path, feed, warmup_iters=6, timed_iters=2, enable_profiling=True
    )
    assert stats_tight.num_samples == 2
    assert stats_tight.profile_trace_opt is not None

    with pytest.raises(ValueError, match="at least one execution provider"):
        OrtEpOracle(providers=[])
    with pytest.raises(ValueError, match="warmup_cv_threshold"):
        OrtEpOracle(warmup_cv_threshold=0.0)


def test_trtexec_oracle_subprocess_json_and_stdout_fallback(tmp_path: Path) -> None:
    proto = _make_identity_onnx_proto()
    recorded_cmds: list[list[str]] = []

    def _fake_runner_json(
        cmd: list[str], **kwargs: Any
    ) -> subprocess.CompletedProcess[str]:
        recorded_cmds.append(cmd)
        times_arg = next(a for a in cmd if a.startswith("--exportTimes="))
        times_path = Path(times_arg.split("=", 1)[1])
        times_path.write_text(
            json.dumps(
                [
                    {"computeMs": 2.0},
                    {"computeMs": 2.2},
                    {"latencyMs": 2.4},
                ]
            ),
            encoding="utf-8",
        )
        prof_arg = [a for a in cmd if a.startswith("--exportProfile=")]
        if prof_arg:
            Path(prof_arg[0].split("=", 1)[1]).write_text(
                json.dumps([{"name": "conv", "averageMs": 1.1}]),
                encoding="utf-8",
            )
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    oracle = TrtexecOracle(
        trtexec_bin="/usr/bin/trtexec",
        timing_cache_file=tmp_path / "cache.bin",
        extra_args=["--fp16"],
        runner=_fake_runner_json,
    )
    stats = oracle.benchmark(
        proto,
        {"x": torch.zeros((1, 4), dtype=torch.float32)},
        warmup_iters=2,
        timed_iters=3,
        enable_profiling=True,
    )
    assert stats.num_samples == 3
    assert stats.mean_ms == pytest.approx(2.2)
    assert stats.profile_trace_opt == [{"name": "conv", "averageMs": 1.1}]
    joined = " ".join(recorded_cmds[0])
    assert "--loadInputs=x:" in joined
    assert "--timingCacheFile=" in joined
    assert "--dumpProfile" in joined
    assert "--fp16" in joined

    # Fallback to stdout parsing when times.json is absent.
    onnx_path = tmp_path / "model.onnx"
    onnx.save(proto, onnx_path)

    def _fake_runner_stdout(
        cmd: list[str], **kwargs: Any
    ) -> subprocess.CompletedProcess[str]:
        stdout = (
            "[I] GPU Compute Time: min = 1.0 ms, max = 3.0 ms, "
            "mean = 1.5 ms, median = 1.4 ms, percentile(95%) = 2.5 ms, "
            "percentile(99%) = 2.9 ms\n"
        )
        return subprocess.CompletedProcess(cmd, 0, stdout=stdout, stderr="")

    oracle_stdout = TrtexecOracle(runner=_fake_runner_stdout)
    stats_out = oracle_stdout.benchmark(onnx_path, "x:input.bin")
    assert stats_out.mean_ms == pytest.approx(1.5)
    assert stats_out.p50_ms == pytest.approx(1.4)
    assert stats_out.p95_ms == pytest.approx(2.5)
    assert stats_out.p99_ms == pytest.approx(2.9)

    # Error paths: missing model, non-zero exit, unparseable stdout, bad input_feed.
    with pytest.raises(FileNotFoundError, match="ONNX artifact not found"):
        oracle_stdout.benchmark(tmp_path / "missing.onnx", None)
    with pytest.raises(TypeError, match="input_feed"):
        oracle_stdout.benchmark(onnx_path, [1, 2, 3])

    def _fake_fail(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(cmd, 2, stdout="", stderr="boom")

    with pytest.raises(RuntimeError, match="exit code 2"):
        TrtexecOracle(runner=_fake_fail).benchmark(onnx_path, None)

    def _fake_bad_stdout(
        cmd: list[str], **kwargs: Any
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(cmd, 0, stdout="no metrics", stderr="")

    with pytest.raises(ValueError, match="failed to parse"):
        TrtexecOracle(runner=_fake_bad_stdout).benchmark(onnx_path, None)


def test_remote_hil_oracle_transport_modes(tmp_path: Path) -> None:
    proto = _make_identity_onnx_proto()
    seen_requests: list[dict[str, Any]] = []

    def _transport_samples(req: dict[str, Any]) -> dict[str, Any]:
        seen_requests.append(req)
        return {
            "samples_ms": [4.0, 4.2, 4.4],
            "profile_trace_opt": {"target": req["target"]},
        }

    hil = RemoteHilOracle(transport=_transport_samples, target="orin-agx")
    stats = hil.benchmark(proto, {"x": np.zeros((1, 4))}, enable_profiling=True)
    assert stats.num_samples == 3
    assert stats.mean_ms == pytest.approx(4.2)
    assert stats.profile_trace_opt == {"target": "orin-agx"}
    assert "model_bytes" in seen_requests[0]

    onnx_path = tmp_path / "hil.onnx"
    onnx.save(proto, onnx_path)
    summary_hil = RemoteHilOracle(
        transport=lambda req: {
            "p50_ms": 5.0,
            "p95_ms": 6.0,
            "p99_ms": 7.0,
            "mean_ms": 5.2,
            "std_ms": 0.3,
            "ci_low_ms": 5.0,
            "ci_high_ms": 5.4,
            "num_samples": 10,
        }
    )
    assert summary_hil.benchmark(onnx_path, None).mean_ms == pytest.approx(5.2)

    direct_stats = compute_latency_stats([1.0, 2.0])
    assert RemoteHilOracle(transport=lambda req: direct_stats).benchmark(
        onnx_path, None
    ) == direct_stats

    with pytest.raises(FileNotFoundError, match="ONNX artifact not found"):
        hil.benchmark(tmp_path / "missing.onnx", None)
    with pytest.raises(TypeError, match="LatencyStats or dict"):
        RemoteHilOracle(transport=lambda req: "bad").benchmark(onnx_path, None)  # type: ignore[arg-type,return-value]
    with pytest.raises(ValueError, match="missing required keys"):
        RemoteHilOracle(transport=lambda req: {"mean_ms": 1.0}).benchmark(
            onnx_path, None
        )


def test_oracle_stat_helpers_and_fallback_branches(tmp_path: Path) -> None:
    from markat.benchmark.oracle import (
        _betacf,
        _betainc,
        _t_critical,
        _welch_two_sided_p,
    )

    assert _betainc(2.0, 3.0, 0.0) == 0.0
    assert _betainc(2.0, 3.0, 1.0) == 1.0
    assert _welch_two_sided_p(float("inf"), 5.0) == 0.0
    assert _t_critical(1e-12, 1.0) > 1.0e6
    # Large a, b forces _betacf to exhaust max_iter=200 without early break (170->183)
    cf_val = _betacf(5000.0, 5000.0, 0.5)
    assert cf_val > 0.0

    # OrtEpOracle with GC already disabled before benchmark (443->446)
    proto = _make_identity_onnx_proto()
    ort_oracle = OrtEpOracle(providers=["CPUExecutionProvider"])
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        stats = ort_oracle.benchmark(
            proto, {"x": np.ones((1, 4), dtype=np.float32)}, warmup_iters=1, timed_iters=2
        )
        assert stats.num_samples == 2
        assert not gc.isenabled()
    finally:
        if was_enabled:
            gc.enable()

    # TrtexecOracle falls back to stdout when exportTimes JSON has empty/unmatched entries (635->642)
    onnx_path = tmp_path / "trt_fallback.onnx"
    onnx.save(proto, onnx_path)

    def _fake_trtexec_empty_times(
        cmd: list[str], **_kwargs: Any
    ) -> subprocess.CompletedProcess[str]:
        times_arg = next(a for a in cmd if a.startswith("--exportTimes="))
        Path(times_arg.split("=", 1)[1]).write_text(json.dumps([{"other": 1.0}]), encoding="utf-8")
        return subprocess.CompletedProcess(
            cmd,
            0,
            stdout="[I] GPU Compute Time: min = 1.0 ms, max = 2.0 ms, mean = 1.5 ms, median = 1.4 ms, percentile(95%) = 1.9 ms, percentile(99%) = 2.0 ms\n",
            stderr="",
        )

    trt_stats = TrtexecOracle(runner=_fake_trtexec_empty_times).benchmark(onnx_path, None)
    assert trt_stats.mean_ms == pytest.approx(1.5)
    assert trt_stats.p50_ms == pytest.approx(1.4)


class _FakeJaxArray:
    def __init__(self, data: np.ndarray, tracker: list[str]) -> None:
        self.data = data
        self._tracker = tracker

    def block_until_ready(self) -> _FakeJaxArray:
        self._tracker.append("block")
        return self


class _FakeTreeUtil:
    def tree_map(self, fn: Any, tree: Any) -> Any:
        if isinstance(tree, tuple):
            return tuple(self.tree_map(fn, x) for x in tree)
        if isinstance(tree, list):
            return [self.tree_map(fn, x) for x in tree]
        if isinstance(tree, dict):
            return {k: self.tree_map(fn, v) for k, v in tree.items()}
        return fn(tree)


class _FakeJaxProfiler:
    def __init__(self) -> None:
        self.started: list[str] = []
        self.stopped: int = 0

    def start_trace(self, trace_dir: str) -> None:
        self.started.append(trace_dir)

    def stop_trace(self) -> None:
        self.stopped += 1


class _FakeJaxModule:
    def __init__(
        self,
        *,
        available_devices: dict[str, list[str]] | None = None,
        with_tree_util: bool = True,
        with_device_put: bool = True,
        with_profiler: bool = True,
        raise_on_devices: bool = False,
    ) -> None:
        self._available_devices = (
            {"tpu": ["TPU:0"], "cpu": ["CPU:0"]}
            if available_devices is None
            else available_devices
        )
        self._raise_on_devices = raise_on_devices
        self.block_calls: list[str] = []
        self.jit_calls: int = 0
        self.exec_calls: int = 0
        self.put_devices: list[Any] = []
        if with_tree_util:
            self.tree_util = _FakeTreeUtil()
        if with_device_put:
            self.device_put = self._device_put
        if with_profiler:
            self.profiler = _FakeJaxProfiler()

    def devices(self, backend: str) -> list[str]:
        if self._raise_on_devices:
            raise RuntimeError("no TPU runtime")
        return list(self._available_devices.get(backend, []))

    def _device_put(self, arr: np.ndarray, device: Any = None) -> _FakeJaxArray:
        self.put_devices.append(device)
        return _FakeJaxArray(np.asarray(arr), self.block_calls)

    def asarray(self, arr: np.ndarray) -> _FakeJaxArray:
        return _FakeJaxArray(np.asarray(arr), self.block_calls)

    def jit(self, fn: Any) -> Any:
        self.jit_calls += 1

        def _wrapped(*args: Any) -> Any:
            self.exec_calls += 1
            return fn(*args)

        return _wrapped


def test_jax_xla_oracle_onnx2jax_and_jaxonnxruntime_happy_paths(tmp_path: Path) -> None:
    proto = _make_identity_onnx_proto()
    onnx_path = tmp_path / "id.onnx"
    onnx.save(proto, onnx_path)
    feed = {"x": torch.ones((1, 4), dtype=torch.float32)}

    # 1. onnx2jax callable return + tree_util + profiler with profile_dir
    jax_mod = _FakeJaxModule()

    class _FakeOnnx2JaxCallable:
        def convert(self, model: onnx.ModelProto) -> Any:
            assert isinstance(model, onnx.ModelProto)
            return lambda x: _FakeJaxArray(x.data, jax_mod.block_calls)

    oracle = JaxXlaOracle(
        backend="tpu",
        jax_module=jax_mod,
        converter_module=_FakeOnnx2JaxCallable(),
        profile_dir=tmp_path / "jax_prof",
    )
    assert isinstance(oracle, RuntimeOracle)
    stats = oracle.benchmark(
        onnx_path, feed, warmup_iters=2, timed_iters=4, enable_profiling=True
    )
    assert stats.num_samples == 4
    assert jax_mod.jit_calls == 1
    assert jax_mod.exec_calls == 6
    assert len(jax_mod.block_calls) == 6
    assert jax_mod.put_devices == ["TPU:0"]
    assert jax_mod.profiler.stopped == 1
    assert stats.profile_trace_opt["oracle"] == "jax_xla"
    assert stats.profile_trace_opt["converter"] == "onnx2jax"
    assert Path(stats.profile_trace_opt["trace_dir"]) == tmp_path / "jax_prof"

    # 2. onnx2jax (fn, params) tuple return + temp trace dir + array input
    jax_mod2 = _FakeJaxModule()

    class _FakeOnnx2JaxTuple:
        def convert(self, model: onnx.ModelProto) -> Any:
            return (lambda params, x: _FakeJaxArray(x.data + params["bias"], jax_mod2.block_calls), {"bias": 1.0})

    oracle2 = JaxXlaOracle(
        backend="tpu",
        converter="onnx2jax",
        jax_module=jax_mod2,
        converter_module=_FakeOnnx2JaxTuple(),
    )
    stats2 = oracle2.benchmark(
        proto, np.ones((1, 4), dtype=np.float32), warmup_iters=1, timed_iters=3, enable_profiling=True
    )
    assert stats2.num_samples == 3
    assert jax_mod2.exec_calls == 4
    assert len(jax_mod2.block_calls) == 4

    # 3. jaxonnxruntime call_onnx_model + no tree_util / no device_put / no profiler
    for out_kind in ("single", "tuple", "dict"):
        jax_mod3 = _FakeJaxModule(
            with_tree_util=False, with_device_put=False, with_profiler=False
        )

        class _FakeJort:
            def call_onnx_model(self, model: onnx.ModelProto, args: list[Any]) -> Any:
                def _run(params: dict[str, Any], inputs: list[Any]) -> Any:
                    arr = _FakeJaxArray(inputs[0].data, jax_mod3.block_calls)
                    if out_kind == "tuple":
                        return (arr,)
                    if out_kind == "dict":
                        return {"y": arr}
                    return arr

                return _run, {}

        oracle3 = JaxXlaOracle(
            backend=None,
            jax_module=jax_mod3,
            converter_module=_FakeJort(),
        )
        stats3 = oracle3.benchmark(
            proto, [np.ones((1, 4), dtype=np.float32)], warmup_iters=1, timed_iters=2, enable_profiling=True
        )
        assert stats3.num_samples == 2
        assert len(jax_mod3.block_calls) == 3
        assert stats3.profile_trace_opt["converter"] == "jaxonnxruntime"


def test_jax_xla_oracle_missing_deps_and_boundary_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    proto = _make_identity_onnx_proto()
    feed = {"x": np.ones((1, 4), dtype=np.float32)}

    with pytest.raises(ValueError, match="converter"):
        JaxXlaOracle(converter="invalid")
    with pytest.raises(ValueError, match="alpha"):
        JaxXlaOracle(alpha=0.0)

    # Missing jax
    monkeypatch.setitem(__import__("sys").modules, "jax", None)
    with pytest.raises(ImportError, match="pip install jax"):
        JaxXlaOracle().benchmark(proto, feed)

    # Missing converters for auto, onnx2jax, jaxonnxruntime
    fake_jax = _FakeJaxModule()
    monkeypatch.setitem(__import__("sys").modules, "onnx2jax", None)
    monkeypatch.setitem(__import__("sys").modules, "jaxonnxruntime", None)
    with pytest.raises(ImportError, match="onnx2jax"):
        JaxXlaOracle(converter="onnx2jax", jax_module=fake_jax).benchmark(proto, feed)
    with pytest.raises(ImportError, match="jaxonnxruntime"):
        JaxXlaOracle(converter="jaxonnxruntime", jax_module=fake_jax).benchmark(proto, feed)
    with pytest.raises(ImportError, match="onnx2jax.*jaxonnxruntime"):
        JaxXlaOracle(converter="auto", jax_module=fake_jax).benchmark(proto, feed)

    # Bad injected converter module & bad convert return
    with pytest.raises(TypeError, match="Injected converter_module"):
        JaxXlaOracle(jax_module=fake_jax, converter_module=object()).benchmark(proto, feed)

    class _BadConvert:
        def convert(self, model: onnx.ModelProto) -> int:
            return 42

    with pytest.raises(TypeError, match="unsupported object"):
        JaxXlaOracle(jax_module=fake_jax, converter_module=_BadConvert()).benchmark(proto, feed)

    # Missing file
    class _OkConvert:
        def convert(self, model: onnx.ModelProto) -> Any:
            return lambda x: x

    with pytest.raises(FileNotFoundError, match="ONNX artifact not found"):
        JaxXlaOracle(jax_module=fake_jax, converter_module=_OkConvert()).benchmark(
            tmp_path / "missing.onnx", feed
        )

    # Unavailable backend (empty devices and raising devices)
    with pytest.raises(RuntimeError, match="No JAX devices found"):
        JaxXlaOracle(
            backend="tpu",
            jax_module=_FakeJaxModule(available_devices={"tpu": []}),
            converter_module=_OkConvert(),
        ).benchmark(proto, feed)

    with pytest.raises(RuntimeError, match="unavailable"):
        JaxXlaOracle(
            backend="tpu",
            jax_module=_FakeJaxModule(raise_on_devices=True),
            converter_module=_OkConvert(),
        ).benchmark(proto, feed)

    # Mismatched positional input count
    with pytest.raises(ValueError, match="received 2 input"):
        JaxXlaOracle(
            backend="tpu",
            jax_module=fake_jax,
            converter_module=_OkConvert(),
        ).benchmark(proto, [np.ones((1, 4)), np.ones((1, 4))])


def test_oracle_matrix_presets_and_provider_diagnostics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expected_presets = {"cpu_mlas", "cpu_openvino", "gpu_cuda", "gpu_trt", "tpu_xla"}
    assert set(ORACLE_PRESETS) == expected_presets

    cpu_oracle = create_oracle("cpu_mlas")
    assert isinstance(cpu_oracle, OrtEpOracle)
    assert cpu_oracle.providers == ["CPUExecutionProvider"]
    assert cpu_oracle.require_provider is False

    ov_oracle = create_oracle("cpu_openvino")
    assert isinstance(ov_oracle, OrtEpOracle)
    assert ov_oracle.providers == ["OpenVINOExecutionProvider"]
    assert ov_oracle.require_provider is True

    cuda_oracle = create_oracle("gpu_cuda")
    assert isinstance(cuda_oracle, OrtEpOracle)
    assert cuda_oracle.providers == ["CUDAExecutionProvider"]
    assert cuda_oracle.require_provider is True

    for alias in ("cuda", "openvino", "trt", "tensorrt", "qnn"):
        non_cpu = create_oracle(alias)
        assert isinstance(non_cpu, OrtEpOracle)
        assert non_cpu.require_provider is True

    assert isinstance(create_oracle("cpu"), OrtEpOracle)
    assert create_oracle("cpu").require_provider is False
    assert OrtEpOracle(providers=["CUDAExecutionProvider"], require_provider=False).require_provider is True

    with pytest.raises(ValueError, match="fallback_to_cpu=True is forbidden"):
        create_oracle("gpu_cuda", fallback_to_cpu=True)
    with pytest.raises(ValueError, match="fallback_to_cpu=True is forbidden"):
        create_oracle("cpu", fallback_to_cpu=True)

    trt_oracle = create_oracle("gpu_trt")
    assert isinstance(trt_oracle, OrtEpOracle)
    assert trt_oracle.providers == ["TensorrtExecutionProvider"]
    assert trt_oracle.require_provider is True

    tpu_oracle = create_oracle("tpu_xla")
    assert isinstance(tpu_oracle, JaxXlaOracle)
    assert tpu_oracle.backend == "tpu"

    assert isinstance(create_oracle("tpu"), JaxXlaOracle)
    with pytest.raises(ValueError, match="non-empty"):
        create_oracle("   ")

    # Unavailable ORT provider gives actionable install hint (and handles providers without hints)
    monkeypatch.setattr(
        "markat.benchmark.oracle.ort.get_available_providers",
        lambda: ["CPUExecutionProvider"],
    )
    with pytest.raises(RuntimeError, match="onnxruntime-openvino"):
        ov_oracle.benchmark(_make_identity_onnx_proto(), {"x": np.ones((1, 4), dtype=np.float32)})
    with pytest.raises(RuntimeError, match="tensorrt"):
        trt_oracle.benchmark(_make_identity_onnx_proto(), {"x": np.ones((1, 4), dtype=np.float32)})
    with pytest.raises(RuntimeError, match="onnxruntime-qnn"):
        create_oracle("qnn").benchmark(
            _make_identity_onnx_proto(), {"x": np.ones((1, 4), dtype=np.float32)}
        )
    with pytest.raises(RuntimeError, match="CustomExecutionProvider") as exc_info:
        create_oracle("CustomExecutionProvider").benchmark(
            _make_identity_onnx_proto(), {"x": np.ones((1, 4), dtype=np.float32)}
        )
    assert "Install with:" not in str(exc_info.value)

    # Even if a fallback provider (CPU) is listed, missing primary EP still fails loudly
    with pytest.raises(RuntimeError, match="CUDAExecutionProvider"):
        OrtEpOracle(
            providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
        ).benchmark(_make_identity_onnx_proto(), {"x": np.ones((1, 4), dtype=np.float32)})

    # EP inference & canonicalization for JaxXlaOracle and presets
    from markat.resolve.cache import _infer_ep_from_oracle, canonical_ep_name

    assert canonical_ep_name("cpu_mlas") == "CPUExecutionProvider"
    assert canonical_ep_name("cpu_openvino") == "OpenVINOExecutionProvider"
    assert canonical_ep_name("gpu_cuda") == "CUDAExecutionProvider"
    assert canonical_ep_name("gpu_trt") == "TensorrtExecutionProvider"
    assert canonical_ep_name("tpu_xla") == "JaxXlaExecutionProvider"
    assert _infer_ep_from_oracle(JaxXlaOracle()) == "JaxXlaExecutionProvider"


def test_jax_xla_oracle_resolves_jaxonnxruntime_submodules(monkeypatch: pytest.MonkeyPatch) -> None:
    import types
    from markat.benchmark.oracle import _block_until_ready, _resolve_jaxonnxruntime_call, create_oracle

    submod = types.SimpleNamespace(call_onnx_model=lambda m, x: (lambda p, a: a, {}))
    top_with_sub = types.SimpleNamespace(call_onnx=submod)
    assert _resolve_jaxonnxruntime_call(top_with_sub) is submod.call_onnx_model

    # Injected converter_module with .call_onnx.call_onnx_model under converter='auto'
    jax_mod = _FakeJaxModule()
    proto = _make_identity_onnx_proto()
    feed = {"x": np.ones((1, 4), dtype=np.float32)}
    oracle_sub = JaxXlaOracle(jax_module=jax_mod, converter_module=top_with_sub)
    stats_sub = oracle_sub.benchmark(proto, feed, warmup_iters=1, timed_iters=2)
    assert stats_sub.num_samples == 2

    # Import-path coverage for jax, onnx2jax, jaxonnxruntime, and create_oracle fallback
    monkeypatch.setitem(__import__("sys").modules, "jax", jax_mod)
    fake_o2j = types.SimpleNamespace(convert=lambda m: lambda x: x)
    monkeypatch.setitem(__import__("sys").modules, "onnx2jax", fake_o2j)
    stats_o2j = JaxXlaOracle(converter="onnx2jax").benchmark(proto, feed, warmup_iters=0, timed_iters=1)
    assert stats_o2j.num_samples == 1

    monkeypatch.setitem(__import__("sys").modules, "onnx2jax", None)
    monkeypatch.setitem(__import__("sys").modules, "jaxonnxruntime", top_with_sub)
    stats_jox = JaxXlaOracle(converter="auto").benchmark(proto, feed, warmup_iters=0, timed_iters=1)
    assert stats_jox.num_samples == 1

    core_mod = types.SimpleNamespace(call_onnx_model=lambda m, x: (lambda p, a: a, {}))
    monkeypatch.setitem(__import__("sys").modules, "jaxonnxruntime.call_onnx", types.SimpleNamespace())
    monkeypatch.setitem(__import__("sys").modules, "jaxonnxruntime.core.call_onnx", core_mod)
    assert _resolve_jaxonnxruntime_call(types.SimpleNamespace()) is core_mod.call_onnx_model

    monkeypatch.delitem(__import__("sys").modules, "jaxonnxruntime.call_onnx", raising=False)
    monkeypatch.delitem(__import__("sys").modules, "jaxonnxruntime.core.call_onnx", raising=False)
    with pytest.raises(AttributeError, match="does not expose 'call_onnx_model'"):
        _resolve_jaxonnxruntime_call(types.SimpleNamespace())

    # _block_until_ready list/dict/scalar branches without tree_util
    _block_until_ready([123, _FakeJaxArray(np.ones(1), [])], object())
    _block_until_ready({"a": 123, "b": _FakeJaxArray(np.ones(1), [])}, object())
    _block_until_ready(42, object())

    # create_oracle rejects fallback_to_cpu=True for non-preset alias too
    with pytest.raises(ValueError, match="fallback_to_cpu=True is forbidden"):
        create_oracle("cuda", fallback_to_cpu=True)


class _FakeOrtInput:
    def __init__(self, name: str) -> None:
        self.name = name


class _FakeOrtSession:
    def __init__(self, active_providers: list[str]) -> None:
        self._active_providers = active_providers

    def get_providers(self) -> list[str]:
        return list(self._active_providers)

    def get_inputs(self) -> list[_FakeOrtInput]:
        return [_FakeOrtInput("x")]

    def run(self, _outputs: Any, _feeds: dict[str, Any]) -> list[np.ndarray]:
        return [np.zeros((1, 4), dtype=np.float32)]


def test_ort_ep_oracle_rejects_dropped_primary_ep_and_strips_fallback_providers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    proto = _make_identity_onnx_proto()
    feed = {"x": np.ones((1, 4), dtype=np.float32)}
    recorded_providers: list[list[Any]] = []

    monkeypatch.setattr(
        "markat.benchmark.oracle.ort.get_available_providers",
        lambda: [
            "TensorrtExecutionProvider",
            "CUDAExecutionProvider",
            "CPUExecutionProvider",
        ],
    )

    def _session_dropped_ep(
        _source: Any,
        *,
        sess_options: Any = None,
        providers: list[Any] | None = None,
    ) -> _FakeOrtSession:
        recorded_providers.append(list(providers or []))
        return _FakeOrtSession(["CPUExecutionProvider"])

    monkeypatch.setattr(
        "markat.benchmark.oracle.ort.InferenceSession",
        _session_dropped_ep,
    )
    trt_with_cuda_fallback = OrtEpOracle(
        providers=["TensorrtExecutionProvider", "CUDAExecutionProvider"]
    )
    with pytest.raises(
        RuntimeError,
        match=r"TensorrtExecutionProvider.*CPUExecutionProvider",
    ):
        trt_with_cuda_fallback.benchmark(proto, feed, warmup_iters=0, timed_iters=1)
    assert recorded_providers == [["TensorrtExecutionProvider"]]

    def _session_active_ep(
        _source: Any,
        *,
        sess_options: Any = None,
        providers: list[Any] | None = None,
    ) -> _FakeOrtSession:
        recorded_providers.append(list(providers or []))
        return _FakeOrtSession(["CUDAExecutionProvider", "CPUExecutionProvider"])

    monkeypatch.setattr(
        "markat.benchmark.oracle.ort.InferenceSession",
        _session_active_ep,
    )
    stats = create_oracle("cuda").benchmark(proto, feed, warmup_iters=0, timed_iters=2)
    assert stats.num_samples == 2
    assert recorded_providers[-1] == ["CUDAExecutionProvider"]


def test_ort_ep_oracle_windows_openvino_lib_helper(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys
    import types

    proto = _make_identity_onnx_proto()
    feed = {"x": np.ones((1, 4), dtype=np.float32)}
    events: list[str] = []

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(
        "markat.benchmark.oracle.ort.get_available_providers",
        lambda: (events.append("get_available_providers") or ["CPUExecutionProvider"]),
    )

    fake_ov_libs = types.SimpleNamespace(
        add_openvino_libs_to_path=lambda: events.append("add_openvino_libs_to_path")
    )
    fake_tools = types.SimpleNamespace(add_openvino_win_libs=fake_ov_libs)
    monkeypatch.setitem(sys.modules, "onnxruntime.tools", fake_tools)
    monkeypatch.setitem(sys.modules, "onnxruntime.tools.add_openvino_win_libs", fake_ov_libs)

    ov_oracle = create_oracle("openvino")
    with pytest.raises(RuntimeError, match="OpenVINOExecutionProvider"):
        ov_oracle.benchmark(proto, feed, warmup_iters=0, timed_iters=1)
    assert events == ["add_openvino_libs_to_path", "get_available_providers"]

    # Missing helper module warns loudly (no silent swallow) and still raises RuntimeError
    events.clear()
    monkeypatch.setitem(sys.modules, "onnxruntime.tools", types.SimpleNamespace())
    monkeypatch.setitem(sys.modules, "onnxruntime.tools.add_openvino_win_libs", None)
    with pytest.warns(RuntimeWarning, match="add_openvino_win_libs"):
        with pytest.raises(RuntimeError, match="OpenVINOExecutionProvider"):
            ov_oracle.benchmark(proto, feed, warmup_iters=0, timed_iters=1)
    assert events == ["get_available_providers"]

    # Non-Windows platforms do not invoke the Windows helper
    events.clear()
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setitem(sys.modules, "onnxruntime.tools.add_openvino_win_libs", fake_ov_libs)
    with pytest.raises(RuntimeError, match="OpenVINOExecutionProvider"):
        ov_oracle.benchmark(proto, feed, warmup_iters=0, timed_iters=1)
    assert events == ["get_available_providers"]


