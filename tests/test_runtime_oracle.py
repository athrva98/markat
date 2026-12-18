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
    LatencyComparison,
    LatencyStats,
    MockRuntimeOracle,
    OrtEpOracle,
    RemoteHilOracle,
    RuntimeOracle,
    TrtexecOracle,
    compare_latencies,
    compute_latency_stats,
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
