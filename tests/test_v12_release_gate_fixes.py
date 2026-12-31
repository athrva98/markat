# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for v1.2.0 release-registry gate timing, Stage-2 budgets, and TRT fallback."""

from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import onnx
import pytest
import torch
import torch.nn as nn

from markat.benchmark.oracle import LatencyStats, compute_latency_stats
from markat.ponnx import export_ponnx
from markat.resolve.screener import Stage1ScreeningResult, screen_choice_groups
from markat.resolve.stage2 import resolve_whole_graph

ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location(
    "markat_release_registry_gate_v12_test",
    ROOT / "scripts" / "release_registry_gate.py",
)
assert _SPEC is not None and _SPEC.loader is not None
gate = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = gate
_SPEC.loader.exec_module(gate)


class _StepClock:
    """Deterministic fake clock advancing by *step* on every call (MKT-217)."""

    def __init__(self, start: float = 0.0, step: float = 1.0) -> None:
        self.now = float(start)
        self.step = float(step)

    def __call__(self) -> float:
        val = self.now
        self.now += self.step
        return val


def _two_cand_ponnx() -> onnx.ModelProto:
    mod = nn.Sequential(nn.Linear(4, 4), nn.ReLU(), nn.Linear(4, 4)).eval()
    x = torch.randn(1, 4)
    pm, _ = export_ponnx(mod, x, portable=True, max_k=2, num_workers=1)
    return pm


def _write_single_model_fixture(tmp_path: Path, key: str = "tiny_lin") -> tuple[Path, Path, dict[str, np.ndarray]]:
    manifest_path = tmp_path / "m.yaml"
    manifest_path.write_text(
        "schema: markat-registry-manifest/v1\n"
        "models:\n"
        f"  - key: {key}\n"
        "    repo: dummy/tiny\n"
        "    domain: vision_backbone\n"
        "    loader: timm\n"
        "    input_shape: [1, 4]\n"
        "    min_sqnr_db: 35.0\n"
        "    min_cosine: 0.999\n"
        "    required_backends: [cpu]\n"
        "    colab_gpu: T4\n"
        "    notes: v1.2 regression fixture\n",
        encoding="utf-8",
    )
    ponnx_dir = tmp_path / "ponnx"
    ponnx_dir.mkdir()
    torch.manual_seed(0)
    mod = nn.Sequential(nn.Linear(4, 4)).eval()
    x = torch.randn(1, 4)
    pm, _ = export_ponnx(mod, x, portable=True, max_k=2, num_workers=1)
    (ponnx_dir / f"{key}.ponnx").write_bytes(pm.SerializeToString())
    feed = {"input_1": x.numpy()}
    np.savez(ponnx_dir / f"{key}_feed.npz", **feed)
    return manifest_path, ponnx_dir, feed


def test_resolve_whole_graph_paired_confirm_pairs_and_validation() -> None:
    pm = _two_cand_ponnx()
    group_ids = [
        next(a.s.decode("utf-8") for a in n.attribute if a.name == "choice_group_id")
        for n in pm.graph.node
        if n.op_type == "ChoiceSite"
    ]
    assert group_ids

    class _FasterSecondOracle:
        ep_name = "CPUExecutionProvider"

        def __init__(self) -> None:
            self.calls = 0

        def benchmark(self, model: Any, feed: Any, warmup_iters: int = 0, timed_iters: int = 1, enable_profiling: bool = False) -> LatencyStats:
            self.calls += 1
            if self.calls == 1:
                self._base_key = model.SerializeToString()
                lat = 10.0
            else:
                lat = 10.0 if model.SerializeToString() == self._base_key else 2.0
            return compute_latency_stats([lat] * max(1, timed_iters))

    s1_pick = Stage1ScreeningResult(
        winner_choices={gid: (1 if i == 0 else 0) for i, gid in enumerate(group_ids)},
        rankings={gid: [0] for gid in group_ids},
        relative_latency_shares={gid: 1.0 / len(group_ids) for gid in group_ids},
    )
    feed = {"input_1": np.ones((1, 4), dtype=np.float32)}
    raw = _FasterSecondOracle()
    res = resolve_whole_graph(
        pm,
        s1_pick,
        raw,
        feed,
        max_evaluations=2,
        warmup_iters=0,
        timed_iters=2,
        check_output_finite=False,
        paired_confirm_pairs=5,
    )
    assert res.evaluations_used == 2
    assert res.winning_choices == s1_pick.winner_choices
    # 2 budgeted evals + 5 interleaved pairs (10 fresh calls) = 12 oracle calls.
    assert raw.calls == 12

    for bad_pairs in (0, -1, True):
        with pytest.raises(ValueError, match="paired_confirm_pairs"):
            resolve_whole_graph(pm, s1_pick, raw, feed, paired_confirm_pairs=bad_pairs)


def test_cmd_local_identical_baseline_avoids_jitter_regression(tmp_path: Path) -> None:
    """When winning_choices == base_choices (no overrides), speedup must be exactly 1.0."""
    manifest_path, ponnx_dir, _feed = _write_single_model_fixture(tmp_path)
    pm = onnx.load(str(ponnx_dir / "tiny_lin.ponnx"), load_external_data=False)
    base_choices = gate._collect_base_choices(pm)
    from markat.ponnx import materialize_onnx

    base_onnx, _ = materialize_onnx(pm, base_choices, base_dir=ponnx_dir)

    seen_paired_calls = 0

    def _forbidden_paired(*_args: Any, **_kwargs: Any) -> tuple[float, float]:
        nonlocal seen_paired_calls
        seen_paired_calls += 1
        return (10.0, 12.0)

    class _FakeLiveOracle:
        providers = ["CPUExecutionProvider"]

        def __init__(self) -> None:
            self.calls = 0

        def benchmark(self, *_a: Any, **_k: Any) -> LatencyStats:
            self.calls += 1
            return compute_latency_stats([10.0 + 0.1 * self.calls] * 5)

    fake_oracle = _FakeLiveOracle()

    def _fake_resolve(*_a: Any, **kwargs: Any) -> Any:
        assert kwargs.get("budget") == 12
        assert kwargs.get("paired_confirm_pairs") == 5
        assert kwargs.get("time_budget_s") == 45.0
        return types.SimpleNamespace(
            winning_model=base_onnx,
            stage2_result=types.SimpleNamespace(
                winning_choices=dict(base_choices),
                winning_site_overrides={},
                fell_back_to_baseline=True,
            ),
        )

    out_json = tmp_path / "shard.json"
    with (
        patch("markat.resolve.resolve_ponnx", side_effect=_fake_resolve),
        patch("markat.benchmark.oracle.create_oracle", return_value=fake_oracle),
        patch.object(gate, "_paired_interleaved_p50", side_effect=_forbidden_paired),
    ):
        rc = gate._cmd_local(
            gate._parse_args(
                [
                    "--mode",
                    "local",
                    "--manifest",
                    str(manifest_path),
                    "--ponnx-dir",
                    str(ponnx_dir),
                    "--backends",
                    "cpu",
                    "--budget",
                    "12",
                    "--time-budget-s",
                    "45.0",
                    "--out",
                    str(out_json),
                ]
            )
        )
    assert rc == 0
    assert seen_paired_calls == 0
    assert fake_oracle.calls == 5
    row = json.loads(out_json.read_text(encoding="utf-8"))["results"][0]
    assert row["status"] == "ok"
    assert row["speedup"] == 1.0
    assert row["baseline_p50_ms"] == row["resolved_p50_ms"]


def test_stage2_and_screener_respect_deterministic_step_clock_time_budget() -> None:
    pm = _two_cand_ponnx()
    group_ids = [
        next(a.s.decode("utf-8") for a in n.attribute if a.name == "choice_group_id")
        for n in pm.graph.node
        if n.op_type == "ChoiceSite"
    ]
    assert group_ids

    class _CpuMockOracle:
        ep_name = "CPUExecutionProvider"

        def __init__(self) -> None:
            self.calls = 0

        def benchmark(self, _m: Any, _f: Any, warmup_iters: int = 0, timed_iters: int = 1, enable_profiling: bool = False) -> LatencyStats:
            self.calls += 1
            return compute_latency_stats([10.0] * max(1, timed_iters))

    # Stage-1: budget expires immediately after first tick, leaving remaining groups unscreened with choice 0.
    s1_oracle = _CpuMockOracle()
    with pytest.warns(RuntimeWarning, match="time budget expired"):
        s1 = screen_choice_groups(
            pm,
            s1_oracle,
            None,
            initial_iters=1,
            max_iters=2,
            warmup_iters=0,
            time_budget_s=0.5,
            _clock=_StepClock(start=0.0, step=1.0),
        )
    assert s1.winner_choices[group_ids[0]] == 0
    assert s1_oracle.calls == 0

    # Stage-1 streaming_disk preserves all candidate indices (not truncated to [0]) and warns.
    from markat.ponnx.external_data import DiskBackedWorkspace

    with DiskBackedWorkspace() as ws:
        s1_disk_oracle = _CpuMockOracle()
        with pytest.warns(RuntimeWarning, match="time budget expired"):
            s1_disk = screen_choice_groups(
                pm,
                s1_disk_oracle,
                None,
                initial_iters=1,
                max_iters=2,
                warmup_iters=0,
                time_budget_s=0.5,
                disk_workspace=ws,
                _clock=_StepClock(start=0.0, step=1.0),
            )
    assert s1_disk.rankings[group_ids[0]] == s1.rankings[group_ids[0]]
    assert len(s1_disk.rankings[group_ids[0]]) > 1
    assert s1_disk.rankings[group_ids[0]] == list(range(len(s1.rankings[group_ids[0]])))
    assert s1_disk_oracle.calls == 0

    # Stage-2: budget expires before evaluating non-baseline candidates; returns baseline cleanly.
    s1_fake = Stage1ScreeningResult(
        winner_choices={gid: 0 for gid in group_ids},
        rankings={gid: [0] for gid in group_ids},
        relative_latency_shares={gid: 1.0 / len(group_ids) for gid in group_ids},
    )
    s2_oracle = _CpuMockOracle()
    feed = {"input_1": np.ones((1, 4), dtype=np.float32)}
    s2 = resolve_whole_graph(
        pm,
        s1_fake,
        s2_oracle,
        feed,
        max_evaluations=20,
        warmup_iters=0,
        timed_iters=1,
        check_output_finite=False,
        time_budget_s=0.5,
        _clock=_StepClock(start=0.0, step=1.0),
    )
    assert s2.winning_choices == {gid: 0 for gid in group_ids}
    assert s2.evaluations_used == 1

    # Invalid time_budget_s / budget CLI args rejected cleanly.
    for bad in (0.0, -1.0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="time_budget_s"):
            resolve_whole_graph(pm, s1_fake, s2_oracle, feed, time_budget_s=bad)
        with pytest.raises(ValueError, match="time_budget_s"):
            screen_choice_groups(pm, s1_oracle, None, time_budget_s=bad)


def test_cmd_local_trt_fp16_parity_failure_retries_native_trt_fp32(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When TRT FP16 fails parity, _cmd_local must retry strictly on TRT FP32 (never CPU/CUDA)."""
    import onnxruntime as ort

    manifest_path = tmp_path / "m_trt.yaml"
    manifest_path.write_text(
        "schema: markat-registry-manifest/v1\n"
        "models:\n"
        "  - key: tiny_trt\n"
        "    repo: dummy/trt\n"
        "    domain: vision_backbone\n"
        "    loader: timm\n"
        "    input_shape: [1, 4]\n"
        "    min_sqnr_db: 35.0\n"
        "    min_cosine: 0.999\n"
        "    required_backends: [trt]\n"
        "    colab_gpu: T4\n"
        "    notes: trt fp32 parity-safe native fallback test\n",
        encoding="utf-8",
    )
    ponnx_dir = tmp_path / "ponnx"
    ponnx_dir.mkdir()
    torch.manual_seed(0)
    mod = nn.Sequential(nn.Linear(4, 4)).eval()
    x = torch.randn(1, 4)
    pm, _ = export_ponnx(mod, x, portable=True, max_k=2, num_workers=1)
    (ponnx_dir / "tiny_trt.ponnx").write_bytes(pm.SerializeToString())
    feed = {"input_1": x.numpy()}
    np.savez(ponnx_dir / "tiny_trt_feed.npz", **feed)
    base_choices = gate._collect_base_choices(pm)
    from markat.ponnx import materialize_onnx

    base_onnx, _ = materialize_onnx(pm, base_choices, base_dir=ponnx_dir)
    real_cpu_sess = ort.InferenceSession(base_onnx.SerializeToString(), providers=["CPUExecutionProvider"])
    ref_out = real_cpu_sess.run(None, feed)[0]

    def _run_case(case_name: str, fp16_mode: str, fp32_mode: str) -> tuple[int, dict[str, Any], list[dict[str, Any]]]:
        attempts: list[dict[str, Any]] = []
        active_fp16: list[bool] = []

        def _fake_create_oracle(preset: str, **kw: Any) -> Any:
            assert preset == "gpu_trt"
            assert kw.get("fallback_to_cpu") is False
            fp16 = bool(kw.get("trt_fp16_enable", True))
            active_fp16.append(fp16)
            attempts.append({"fp16": fp16, "cache": str(kw.get("trt_cache_dir"))})
            return types.SimpleNamespace(
                providers=[("TensorrtExecutionProvider", {"trt_fp16_enable": fp16})],
                benchmark=lambda *_a, **_k: compute_latency_stats([5.0] * 5),
            )

        def _fake_resolve(*_a: Any, **kw: Any) -> Any:
            assert kw.get("backend") == "gpu_trt"
            assert kw.get("fallback_to_cpu") is False
            assert bool(kw.get("trt_fp16_enable", True)) == active_fp16[-1]
            return types.SimpleNamespace(
                winning_model=base_onnx,
                stage2_result=types.SimpleNamespace(
                    winning_choices=dict(base_choices),
                    winning_site_overrides={},
                    fell_back_to_baseline=True,
                ),
            )

        real_ort_session = ort.InferenceSession

        class _FakeTrtSession:
            def __init__(self, src: Any, sess_options: Any = None, providers: Any = None) -> None:
                assert providers is not None and len(providers) == 1
                prov = providers[0]
                assert isinstance(prov, tuple) and prov[0] == "TensorrtExecutionProvider"
                self._fp16 = bool(prov[1]["trt_fp16_enable"])
                self._prof_path = tmp_path / f"prof_{case_name}_{self._fp16}.json"

            def get_providers(self) -> list[str]:
                return ["TensorrtExecutionProvider", "CPUExecutionProvider"]

            def run(self, *_a: Any, **_k: Any) -> list[np.ndarray]:
                mode = fp16_mode if self._fp16 else fp32_mode
                if mode == "ok":
                    return [ref_out.copy()]
                if mode == "nan":
                    bad = ref_out.copy()
                    bad[0, 0] = float("inf")
                    return [bad]
                return [ref_out * 0.5]  # ~6 dB SQNR

            def end_profiling(self) -> str:
                self._prof_path.write_text(
                    json.dumps([{"cat": "Node", "args": {"provider": "TensorrtExecutionProvider"}}]),
                    encoding="utf-8",
                )
                return str(self._prof_path)

        def _session_dispatch(src: Any, sess_options: Any = None, providers: Any = None) -> Any:
            if providers == ["CPUExecutionProvider"]:
                return real_ort_session(src, sess_options=sess_options, providers=providers)
            return _FakeTrtSession(src, sess_options=sess_options, providers=providers)

        out_json = tmp_path / f"trt_{case_name}.json"
        with (
            patch("markat.benchmark.oracle.create_oracle", side_effect=_fake_create_oracle),
            patch("markat.resolve.resolve_ponnx", side_effect=_fake_resolve),
            patch.object(ort, "InferenceSession", side_effect=_session_dispatch),
        ):
            rc = gate._cmd_local(
                gate._parse_args(
                    [
                        "--mode",
                        "local",
                        "--manifest",
                        str(manifest_path),
                        "--ponnx-dir",
                        str(ponnx_dir),
                        "--backends",
                        "trt",
                        "--out",
                        str(out_json),
                    ]
                )
            )
        row = json.loads(out_json.read_text(encoding="utf-8"))["results"][0]
        return rc, row, attempts

    # 1. Happy path: FP16 passes -> single attempt.
    rc1, row1, att1 = _run_case("happy", "ok", "ok")
    assert rc1 == 0
    assert [a["fp16"] for a in att1] == [True]
    assert row1["status"] == "ok"
    assert row1["eps_active"][0] == "TensorrtExecutionProvider"
    assert row1["trt_fp16_enable"] is True

    # 2. FP16 collapses (-inf / low SQNR) -> retries strictly on native TRT FP32 with distinct cache dir.
    rc2, row2, att2 = _run_case("fallback", "nan", "ok")
    assert rc2 == 0
    assert [a["fp16"] for a in att2] == [True, False]
    assert att2[0]["cache"] != att2[1]["cache"]
    assert row2["status"] == "ok"
    assert row2["eps_active"][0] == "TensorrtExecutionProvider"
    assert row2["trt_fp16_enable"] is False
    assert row2["finite"] is True

    # 3. Both FP16 and FP32 fail parity -> strict failure recorded (rc=1).
    rc3, row3, att3 = _run_case("both_bad", "low_sqnr", "low_sqnr")
    assert rc3 == 1
    assert [a["fp16"] for a in att3] == [True, False]
    assert row3["status"] == "failed"
    assert row3["trt_fp16_enable"] is False


def test_resolve_ponnx_time_budget_in_memory_and_disk_backed(tmp_path: Path) -> None:
    """Cover resolve_ponnx time_budget_s validation, in-memory, and disk-backed paths."""
    from markat.ponnx.external_data import DiskBackedWorkspace
    from markat.resolve.pipeline import resolve_ponnx

    pm = _two_cand_ponnx()
    group_ids = [
        next(a.s.decode("utf-8") for a in n.attribute if a.name == "choice_group_id")
        for n in pm.graph.node
        if n.op_type == "ChoiceSite"
    ]
    assert group_ids
    feed = {"input_1": np.ones((1, 4), dtype=np.float32)}

    class _CpuCountOracle:
        ep_name = "CPUExecutionProvider"

        def __init__(self) -> None:
            self.calls = 0

        def benchmark(self, _m: Any, _f: Any, warmup_iters: int = 0, timed_iters: int = 1, enable_profiling: bool = False) -> LatencyStats:
            self.calls += 1
            return compute_latency_stats([10.0] * max(1, timed_iters))

    for bad in (0.0, -1.0, True, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="time_budget_s"):
            resolve_ponnx(pm, backend="cpu", input_feed=feed, oracle=_CpuCountOracle(), time_budget_s=bad)

    # In-memory path with expired budget after start
    mem_oracle = _CpuCountOracle()
    res_mem = resolve_ponnx(
        pm,
        backend="cpu",
        input_feed=feed,
        oracle=mem_oracle,
        budget=20,
        warmup_iters=0,
        initial_iters=1,
        max_iters=1,
        check_output_finite=False,
        time_budget_s=0.5,
        _clock=_StepClock(start=0.0, step=1.0),
    )
    assert res_mem.stage2_result.winning_choices == {gid: 0 for gid in group_ids}
    assert res_mem.stage2_result.evaluations_used == 1

    # Disk-backed path with expired budget
    disk_oracle = _CpuCountOracle()
    res_disk = resolve_ponnx(
        pm,
        backend="cpu",
        input_feed=feed,
        oracle=disk_oracle,
        budget=20,
        warmup_iters=0,
        initial_iters=1,
        max_iters=1,
        check_output_finite=False,
        disk_backed_threshold_bytes=1,
        output_path=tmp_path / "disk_win.onnx",
        time_budget_s=0.5,
        _clock=_StepClock(start=0.0, step=1.0),
    )
    assert res_disk.stage2_result.winning_choices == {gid: 0 for gid in group_ids}
    assert res_disk.stage2_result.evaluations_used == 1

    # Screener mid-group budget expiry (clock expires after group entry check, before first round)
    s1_mid_oracle = _CpuCountOracle()
    s1_mid = screen_choice_groups(
        pm,
        s1_mid_oracle,
        None,
        initial_iters=1,
        max_iters=2,
        warmup_iters=0,
        time_budget_s=1.5,
        _clock=_StepClock(start=0.0, step=1.0),
    )
    assert s1_mid.winner_choices[group_ids[0]] == 0
    assert s1_mid_oracle.calls == 0

    # Screener streaming_disk budget expiry
    with DiskBackedWorkspace(base_dir=tmp_path) as ws:
        spilled = ws.spill_inline_model(pm)
        s1_disk_oracle = _CpuCountOracle()
        s1_disk = screen_choice_groups(
            spilled,
            s1_disk_oracle,
            None,
            initial_iters=1,
            max_iters=2,
            warmup_iters=0,
            disk_workspace=ws,
            time_budget_s=0.5,
            _clock=_StepClock(start=0.0, step=1.0),
        )
        assert s1_disk.winner_choices[group_ids[0]] == 0
        assert s1_disk_oracle.calls == 0

    # _cmd_local rejects invalid --budget and --time-budget-s
    manifest_path, ponnx_dir, _ = _write_single_model_fixture(tmp_path, key="bad_args")
    with pytest.raises(ValueError, match="--budget/--max-evaluations"):
        gate._cmd_local(
            gate._parse_args(
                ["--mode", "local", "--manifest", str(manifest_path), "--ponnx-dir", str(ponnx_dir), "--backends", "cpu", "--budget", "0"]
            )
        )
    with pytest.raises(ValueError, match="--time-budget-s"):
        gate._cmd_local(
            gate._parse_args(
                ["--mode", "local", "--manifest", str(manifest_path), "--ponnx-dir", str(ponnx_dir), "--backends", "cpu", "--time-budget-s", "0"]
            )
        )


def test_cmd_local_skips_backends_not_in_required_backends(tmp_path: Path) -> None:
    """_cmd_local must skip backends omitted from entry['required_backends']."""
    manifest_path, ponnx_dir, _ = _write_single_model_fixture(tmp_path, key="cpu_only")
    called_backends: list[str] = []

    def _spy_resolve(*_a: Any, **kwargs: Any) -> Any:
        called_backends.append(str(kwargs.get("backend")))
        pm = onnx.load(str(ponnx_dir / "cpu_only.ponnx"), load_external_data=False)
        bc = gate._collect_base_choices(pm)
        from markat.ponnx import materialize_onnx

        base_m, _ = materialize_onnx(pm, bc, base_dir=ponnx_dir)
        return types.SimpleNamespace(
            winning_model=base_m,
            stage2_result=types.SimpleNamespace(
                winning_choices=dict(bc),
                winning_site_overrides={},
                fell_back_to_baseline=True,
            ),
        )

    out_json = tmp_path / "req_filter.json"
    with patch("markat.resolve.resolve_ponnx", side_effect=_spy_resolve):
        rc = gate._cmd_local(
            gate._parse_args(
                [
                    "--mode",
                    "local",
                    "--manifest",
                    str(manifest_path),
                    "--ponnx-dir",
                    str(ponnx_dir),
                    "--backends",
                    "trt",
                    "openvino",
                    "cpu",
                    "--out",
                    str(out_json),
                ]
            )
        )
    assert rc == 0
    assert called_backends == ["cpu_mlas"]
    rows = json.loads(out_json.read_text(encoding="utf-8"))["results"]
    assert [r["backend"] for r in rows] == ["cpu"]


def test_colab_runner_imports_rust_ext_from_rs_bridge_and_installs_lerobot_when_needed() -> None:
    """Colab runner must import rust_extension_available from _rs_bridge and install lerobot conditionally."""
    from markat.egraph import _rs_bridge

    assert callable(_rs_bridge.rust_extension_available)
    gpu_script = gate._render_colab_runner_script(
        "gpu",
        ["python", "scripts/release_registry_gate.py", "--mode", "local"],
        export_cmd=["python", "scripts/release_registry_gate.py", "--mode", "export"],
    )
    assert "from markat.egraph._rs_bridge import rust_extension_available" in gpu_script
    assert "'safetensors'" in gpu_script
    assert "'lerobot'" not in gpu_script
    assert "subprocess.Popen(" in gpu_script
    assert "flush=True" in gpu_script

    lerobot_script = gate._render_colab_runner_script(
        "gpu",
        ["python", "scripts/release_registry_gate.py", "--mode", "local"],
        extra_pip_packages=("lerobot", "num2words"),
    )
    assert "'lerobot'" in lerobot_script
    assert "'num2words'" in lerobot_script


def test_cmd_local_records_error_row_and_flushes_incrementally(tmp_path: Path) -> None:
    """A per-model exception in _cmd_local records an error row and does not abort later models."""
    m1_dir = tmp_path / "m1"
    m1_dir.mkdir()
    manifest_path, ponnx_dir, _ = _write_single_model_fixture(m1_dir, key="boom_model")
    # Duplicate the fixture under a second model key in the same manifest and ponnx_dir.
    import shutil
    import yaml

    shutil.copy2(ponnx_dir / "boom_model.ponnx", ponnx_dir / "ok_model.ponnx")
    shutil.copy2(ponnx_dir / "boom_model_feed.npz", ponnx_dir / "ok_model_feed.npz")
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    ok_entry = dict(manifest["models"][0])
    ok_entry["key"] = "ok_model"
    manifest["models"].append(ok_entry)
    manifest_path.write_text(yaml.safe_dump(manifest), encoding="utf-8")

    def _spy_resolve(path: Path, **_kwargs: Any) -> Any:
        if "boom_model" in str(path):
            raise RuntimeError("simulated runtime failure")
        assert out_json.is_file(), "boom_model error row must be flushed before ok_model starts"
        flushed = json.loads(out_json.read_text(encoding="utf-8"))["results"]
        assert [(r["model"], r["status"]) for r in flushed] == [("boom_model", "error")]
        assert "simulated runtime failure" in flushed[0]["error"]
        pm = onnx.load(str(path), load_external_data=False)
        bc = gate._collect_base_choices(pm)
        from markat.ponnx import materialize_onnx

        base_m, _ = materialize_onnx(pm, bc, base_dir=ponnx_dir)
        return types.SimpleNamespace(
            winning_model=base_m,
            stage2_result=types.SimpleNamespace(
                winning_choices=dict(bc),
                winning_site_overrides={},
                fell_back_to_baseline=True,
            ),
        )

    out_json = tmp_path / "out.json"
    with patch("markat.resolve.resolve_ponnx", side_effect=_spy_resolve):
        rc = gate._cmd_local(
            gate._parse_args(
                [
                    "--mode",
                    "local",
                    "--manifest",
                    str(manifest_path),
                    "--ponnx-dir",
                    str(ponnx_dir),
                    "--backends",
                    "cpu",
                    "--out",
                    str(out_json),
                ]
            )
        )
    assert rc == 1
    rows = json.loads(out_json.read_text(encoding="utf-8"))["results"]
    assert [(r["model"], r["status"]) for r in rows] == [("boom_model", "error"), ("ok_model", "ok")]
    assert "simulated runtime failure" in rows[0]["error"]


def test_cmd_export_moves_nn_module_to_cpu_before_export_ponnx(tmp_path: Path) -> None:
    """_cmd_export must move PyTorch modules to CPU so Colab-loaded CUDA policies match CPU inputs."""
    import torch
    import torch.nn as nn

    manifest_path, ponnx_dir, _ = _write_single_model_fixture(tmp_path, key="tiny_mod")

    class _TrackingMod(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.moved_to_cpu = False

        def cpu(self) -> "_TrackingMod":
            self.moved_to_cpu = True
            return super().cpu()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x

    mod = _TrackingMod()
    saw_cpu: list[bool] = []
    sample_ponnx = onnx.load(str(ponnx_dir / "tiny_mod.ponnx"), load_external_data=False)

    def _fake_export(m: Any, inputs: Any, **_kwargs: Any) -> Any:
        saw_cpu.append(bool(m.moved_to_cpu))
        return sample_ponnx, {}

    with (
        patch.object(gate, "_load_real_model_and_inputs", return_value=(mod, (torch.randn(1, 4),))),
        patch("markat.ponnx.export_ponnx", side_effect=_fake_export),
        patch(
            "markat.ponnx.validate_ponnx",
            return_value=types.SimpleNamespace(valid=True, issues=[]),
        ),
    ):
        rc = gate._cmd_export(
            gate._parse_args(
                [
                    "--mode",
                    "export",
                    "--manifest",
                    str(manifest_path),
                    "--out-dir",
                    str(tmp_path / "out"),
                ]
            )
        )
    assert rc == 0
    assert saw_cpu == [True]

