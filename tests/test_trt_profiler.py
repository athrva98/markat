# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for TensorRT 10 IEngineInspector/IProfiler + CUPTI profiler attribution."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import sqlite3
import sys
import types
from unittest.mock import patch

import numpy as np
import pytest

from markat.benchmark.trt_profiler import (
    TRT_PROFILE_SCHEMA,
    TrtLayerProfile,
    TrtModelProfileReport,
    classify_trt_bottlenecks,
    collect_cupti_activity,
    diff_trt_profiles,
    merge_layer_profiles,
    parse_engine_inspector_json,
    parse_kineto_events,
    parse_nsys_sqlite,
)

ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location(
    "markat_profile_trt_corpus_test",
    ROOT / "scripts" / "profile_trt_corpus.py",
)
assert _SPEC is not None and _SPEC.loader is not None
corpus = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = corpus
_SPEC.loader.exec_module(corpus)


def test_parse_engine_inspector_json_and_merge_profiles() -> None:
    raw = {
        "Layers": [
            {
                "Name": "Reformat_in_0",
                "LayerType": "Reformat",
                "ParameterType": "FP16",
                "TacticName": "Reformat_linear_to_chw32",
                "Inputs": [{"Format/Datatype": "Row major FP32"}],
                "Outputs": [{"Format/Datatype": "CHW32 FP16"}],
                "Metadata": "Transpose_0",
            },
            {
                "Name": "{ForeignNode[MatMul_1 + Softmax_1 + MatMul_2]}",
                "LayerType": "Myelin",
                "ParameterType": "FP16",
                "TacticName": "myelin_graph_0",
                "Inputs": [{"Format/Datatype": "Row major FP16"}],
                "Outputs": [{"Format/Datatype": "Row major FP16"}],
                "Metadata": ["MatMul_1", "Softmax_1", "MatMul_2"],
            },
            {"Name": "", "LayerType": "NoOp"},
        ]
    }
    layers = parse_engine_inspector_json(json.dumps(raw))
    assert len(layers) == 2
    assert layers[0].is_reformat is True
    assert layers[0].is_myelin_foreign_node is False
    assert layers[1].is_myelin_foreign_node is True
    assert layers[1].metadata_ops == ("MatMul_1", "Softmax_1", "MatMul_2")

    merged, total_ms = merge_layer_profiles(
        layers,
        {
            "Reformat_in_0": 1.0,
            "{ForeignNode[MatMul_1 + Softmax_1 + MatMul_2]}": 4.0,
            "extra_profiler_layer": 5.0,
        },
    )
    assert total_ms == pytest.approx(10.0)
    assert [layer.name for layer in merged] == [
        "extra_profiler_layer",
        "{ForeignNode[MatMul_1 + Softmax_1 + MatMul_2]}",
        "Reformat_in_0",
    ]
    assert merged[0].pct_total == pytest.approx(50.0)
    assert merged[2].pct_total == pytest.approx(10.0)

    with pytest.raises(ValueError, match="empty"):
        parse_engine_inspector_json("   ")
    with pytest.raises(TypeError, match="Expected JSON str"):
        parse_engine_inspector_json(123)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="root must be an object"):
        parse_engine_inspector_json("[]")
    with pytest.raises(ValueError, match="missing 'Layers' list"):
        parse_engine_inspector_json("{}")


def test_parse_nsys_sqlite_and_kineto_events(tmp_path: Path) -> None:
    db_path = tmp_path / "trace.sqlite"
    conn = sqlite3.connect(str(db_path))
    conn.execute("CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT)")
    conn.execute("CREATE TABLE NVTX_EVENTS (start INTEGER, end INTEGER, text TEXT, textId INTEGER)")
    conn.execute(
        "CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL "
        "(start INTEGER, end INTEGER, shortName INTEGER, demangledName INTEGER)"
    )
    conn.execute(
        "CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY "
        "(start INTEGER, end INTEGER, copyKind INTEGER, bytes INTEGER)"
    )
    conn.executemany(
        "INSERT INTO StringIds VALUES (?, ?)",
        [(1, "myelin_kernel_a"), (2, "demangled_myelin_a"), (3, "trt_layer_0")],
    )
    conn.execute("INSERT INTO NVTX_EVENTS VALUES (100, 500, NULL, 3)")
    conn.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (150, 350, 1, 2)")
    conn.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (360, 460, 1, 2)")
    conn.execute("INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (470, 570, 1, 4096)")
    conn.commit()
    conn.close()

    records = parse_nsys_sqlite(db_path)
    assert len(records) == 2
    assert records[0].name == "demangled_myelin_a"
    assert records[0].count == 2
    assert records[0].total_ns == pytest.approx(300.0)
    assert records[0].nvtx_range == "trt_layer_0"
    assert records[0].is_memcpy is False
    assert records[1].is_memcpy is True
    assert records[1].memcpy_bytes == 4096
    assert records[1].pct_gpu == pytest.approx(25.0)

    with pytest.raises(FileNotFoundError):
        parse_nsys_sqlite(tmp_path / "missing.sqlite")

    k_records = parse_kineto_events(
        [
            {"key": "void gemm_kernel()", "device_time_total": 200.0, "count": 4},
            types.SimpleNamespace(
                key="Memcpy DtoD", device_time_total=50.0, count=2, bytes=1024
            ),
            {"key": "zero_time_op", "device_time_total": 0.0, "count": 1},
        ]
    )
    assert len(k_records) == 2
    assert k_records[0].total_ns == pytest.approx(200_000.0)
    assert k_records[0].avg_ns == pytest.approx(50_000.0)
    assert k_records[1].is_memcpy is True
    assert k_records[1].memcpy_bytes == 1024


def test_classify_trt_bottlenecks_and_diff_profiles() -> None:
    layers = [
        TrtLayerProfile(
            name="Reformat_0",
            layer_type="Reformat",
            precision="FP16",
            input_formats=("FP32",),
            output_formats=("FP16",),
            time_ms=1.0,
            is_reformat=True,
        ),
        TrtLayerProfile(
            name="Attention_block_0",
            layer_type="Myelin",
            precision="FP16",
            tactic_name="myelin_unfused",
            metadata_ops=("MatMul", "Softmax", "MatMul"),
            time_ms=2.0,
            is_myelin_foreign_node=True,
        ),
        TrtLayerProfile(
            name="MatMul_q",
            layer_type="CaskGemm",
            precision="FP16",
            tactic_name="cask_gemm_fp16",
            time_ms=1.5,
        ),
        TrtLayerProfile(
            name="MatMul_k",
            layer_type="CaskGemm",
            precision="FP16",
            tactic_name="cask_gemm_fp16",
            time_ms=1.5,
        ),
        TrtLayerProfile(
            name="RMSNorm_0",
            layer_type="PointWise",
            precision="FP32",
            metadata_ops=("ReduceMean",),
            time_ms=1.0,
        ),
        TrtLayerProfile(
            name="Transpose_rope_0",
            layer_type="Shuffle",
            precision="FP16",
            metadata_ops=("Transpose",),
            time_ms=1.0,
        ),
        TrtLayerProfile(
            name="Conv_heavy_0",
            layer_type="CaskConvolution",
            precision="FP16",
            tactic_name="sm75_xmma_fp16",
            time_ms=2.0,
        ),
    ]
    kernels = parse_kineto_events(
        [
            {"key": "small_op", "device_time_total": 100.0, "count": 150},
            {"key": "Memcpy HtoD", "device_time_total": 500.0, "count": 2, "bytes": 2048},
        ]
    )
    findings = classify_trt_bottlenecks(layers, kernels, fp16_enabled=True)
    cats = {f.category for f in findings}
    assert cats == {
        "REFORMAT_THRASH",
        "CAST_FUSION_BARRIER",
        "UNFUSED_ATTENTION",
        "UNFUSED_HORIZONTAL_GEMM",
        "NORM_BARRIER",
        "UNFUSED_POINTWISE_OR_SHAPE",
        "INT8_ELIGIBLE_COMPUTE_BOUND",
    }

    before = TrtModelProfileReport(
        model_key="demo",
        total_layer_ms=10.0,
        reformat_ms=1.0,
        memcpy_bytes=2048,
        kernel_launch_count=150,
        layers=tuple(layers),
        kernels=tuple(kernels),
        findings=tuple(findings),
    )
    after = TrtModelProfileReport(
        model_key="demo",
        total_layer_ms=6.0,
        reformat_ms=0.2,
        memcpy_bytes=512,
        kernel_launch_count=80,
        findings=(),
    )
    delta = diff_trt_profiles(before, after)
    assert delta["delta_total_layer_ms"] == pytest.approx(-4.0)
    assert delta["layer_speedup"] == pytest.approx(10.0 / 6.0)
    assert delta["delta_reformat_ms"] == pytest.approx(-0.8)
    assert delta["delta_memcpy_bytes"] == -1536
    assert delta["delta_kernel_launches"] == -70


def test_collect_cupti_activity_fallback_and_corpus_cli(tmp_path: Path, capsys: Any) -> None:
    called = []
    with patch("torch.cuda.is_available", return_value=False):
        recs, collector, notes = collect_cupti_activity(lambda: called.append(1))
    assert called == [1]
    assert recs == []
    assert collector == "none"
    assert notes

    p1 = tmp_path / "m1.json"
    p2 = tmp_path / "m2.json"
    r1 = TrtModelProfileReport(
        model_key="m1",
        total_layer_ms=8.0,
        reformat_ms=1.0,
        reformat_pct=12.5,
        findings=(
            classify_trt_bottlenecks(
                [TrtLayerProfile(name="Reformat_0", layer_type="Reformat", time_ms=1.0, is_reformat=True)]
            )[0],
        ),
    )
    r2 = TrtModelProfileReport(model_key="m2", total_layer_ms=4.0, reformat_ms=0.0)
    r1.write_json(p1)
    r2.write_json(p2)

    out_json = tmp_path / "ledger.json"
    out_md = tmp_path / "ledger.md"
    rc = corpus.main(
        [
            "--mode",
            "aggregate",
            "--in-dir",
            str(tmp_path),
            "--out-json",
            str(out_json),
            "--out-md",
            str(out_md),
        ]
    )
    assert rc == 0
    ledger = json.loads(out_json.read_text(encoding="utf-8"))
    assert ledger["models_profiled"] == 2
    assert ledger["ranked_categories"][0]["category"] == "REFORMAT_THRASH"
    assert "REFORMAT_THRASH" in out_md.read_text(encoding="utf-8")

    rc_diff = corpus.main(["--mode", "diff", "--before", str(p1), "--after", str(p2)])
    assert rc_diff == 0
    diff_out = json.loads(capsys.readouterr().out.split("\n\n")[-1])
    assert diff_out["delta_total_layer_ms"] == pytest.approx(-4.0)

    # Error paths for missing inputs
    assert corpus.main(["--mode", "diff"]) == 2
    assert corpus.main(["--mode", "aggregate", "--in-dir", str(tmp_path / "nope")]) == 2
    assert corpus.main(["--mode", "local", "--onnx-dir", str(tmp_path / "nope")]) == 2


def test_profile_onnx_trt_with_mocked_tensorrt_and_cuda(tmp_path: Path) -> None:
    from markat.benchmark.trt_profiler import profile_onnx_trt

    from onnx import TensorProto, helper

    onnx_path = tmp_path / "tiny.onnx"
    onnx_path.write_bytes(
        helper.make_model(
            helper.make_graph(
                [helper.make_node("Relu", ["x"], ["y"])],
                "tiny",
                [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
                [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
            ),
            ir_version=10,
            opset_imports=[helper.make_opsetid("", 18)],
        ).SerializeToString()
    )
    with pytest.raises(FileNotFoundError):
        profile_onnx_trt(tmp_path / "missing.onnx", {})

    class _FakeLogger:
        WARNING = 2

        def __init__(self, _lvl: int) -> None:
            pass

    class _FakeNetFlag:
        EXPLICIT_BATCH = 0

    class _FakeBuilderFlag:
        FP16 = 0
        OBEY_PRECISION_CONSTRAINTS = 1
        INT8 = 2

    class _FakeVerbosity:
        DETAILED = 2

    class _FakeFmt:
        JSON = 1

    class _FakeIOMode:
        INPUT = 0
        OUTPUT = 1

    class _FakeIProfiler:
        def __init__(self) -> None:
            pass

    class _FakeTensor:
        def __init__(self, name: str) -> None:
            self.name = name

    class _FakeNetwork:
        num_inputs = 1

        def get_input(self, _idx: int) -> _FakeTensor:
            return _FakeTensor("x")

    class _FakeParser:
        num_errors = 0

        def __init__(self, _net: Any, _log: Any) -> None:
            pass

        def parse_from_file(self, _path: str) -> bool:
            return True

        def get_error(self, _i: int) -> str:
            return ""

    class _FakeProfile:
        def set_shape(self, *_args: Any) -> None:
            pass

    class _FakeConfig:
        def __init__(self) -> None:
            self.profiling_verbosity = None
            self.flags: list[int] = []

        def set_flag(self, flag: int) -> None:
            self.flags.append(flag)

        def add_optimization_profile(self, _prof: Any) -> None:
            pass

    class _FakeBuilder:
        platform_has_fast_fp16 = True
        platform_has_fast_int8 = True

        def __init__(self, _log: Any) -> None:
            pass

        def create_network(self, _flags: int) -> _FakeNetwork:
            return _FakeNetwork()

        def create_builder_config(self) -> _FakeConfig:
            return _FakeConfig()

        def create_optimization_profile(self) -> _FakeProfile:
            return _FakeProfile()

        def build_serialized_network(self, _net: Any, _cfg: Any) -> bytes:
            return b"engine"

    class _FakeInspector:
        def get_engine_information(self, _fmt: int) -> str:
            return json.dumps(
                {
                    "Layers": [
                        {
                            "Name": "Reformat_0",
                            "LayerType": "Reformat",
                            "ParameterType": "FP16",
                            "TacticName": "Reformat_tactic",
                            "Inputs": [{"Format/Datatype": "FP32"}],
                            "Outputs": [{"Format/Datatype": "FP16"}],
                            "Metadata": "Transpose_0",
                        },
                        {
                            "Name": "Conv_0",
                            "LayerType": "CaskConvolution",
                            "ParameterType": "FP16",
                            "TacticName": "cask_conv_fp16",
                            "Inputs": [{"Format/Datatype": "FP16"}],
                            "Outputs": [{"Format/Datatype": "FP16"}],
                        },
                    ]
                }
            )

    class _FakeContext:
        def __init__(self) -> None:
            self.profiler: Any = None
            self.addrs: dict[str, int] = {}

        def set_input_shape(self, _name: str, _shape: tuple[int, ...]) -> None:
            pass

        def get_tensor_shape(self, _name: str) -> tuple[int, ...]:
            return (1, 4)

        def set_tensor_address(self, name: str, ptr: int) -> None:
            self.addrs[name] = ptr

        def execute_async_v3(self, stream_handle: int = 0) -> None:
            _ = stream_handle
            if self.profiler is not None:
                self.profiler.report_layer_time("Reformat_0", 0.5)
                self.profiler.report_layer_time("Conv_0", 4.5)

    class _FakeEngine:
        num_io_tensors = 2

        def create_engine_inspector(self) -> _FakeInspector:
            return _FakeInspector()

        def create_execution_context(self) -> _FakeContext:
            return _FakeContext()

        def get_tensor_name(self, idx: int) -> str:
            return "x" if idx == 0 else "y"

        def get_tensor_mode(self, name: str) -> int:
            return _FakeIOMode.INPUT if name == "x" else _FakeIOMode.OUTPUT

        def get_tensor_dtype(self, _name: str) -> Any:
            return np.float32

    class _FakeRuntime:
        def __init__(self, _log: Any) -> None:
            pass

        def deserialize_cuda_engine(self, _raw: bytes) -> _FakeEngine:
            return _FakeEngine()

    fake_trt = types.SimpleNamespace(
        __version__="10.16.0",
        Logger=_FakeLogger,
        NetworkDefinitionCreationFlag=_FakeNetFlag,
        BuilderFlag=_FakeBuilderFlag,
        ProfilingVerbosity=_FakeVerbosity,
        LayerInformationFormat=_FakeFmt,
        TensorIOMode=_FakeIOMode,
        IProfiler=_FakeIProfiler,
        Builder=_FakeBuilder,
        OnnxParser=_FakeParser,
        Runtime=_FakeRuntime,
        nptype=lambda dt: dt,
    )

    class _FakeStream:
        cuda_stream = 1

        def synchronize(self) -> None:
            pass

    class _FakeTorchBuf:
        dtype = "float32"

        def __init__(self, shape: tuple[int, ...]) -> None:
            self.shape = shape

        def to(self, _dev: str) -> "_FakeTorchBuf":
            return self

        def data_ptr(self) -> int:
            return 42

    class _FakeProfCtx:
        def __enter__(self) -> "_FakeProfCtx":
            return self

        def __exit__(self, *_exc: Any) -> None:
            pass

        def key_averages(self) -> list[dict[str, Any]]:
            return [{"key": "cask_conv_fp16", "device_time_total": 4500.0, "count": 1}]

    with (
        patch.dict(sys.modules, {"tensorrt": fake_trt}),
        patch("torch.from_numpy", side_effect=lambda a: _FakeTorchBuf(tuple(a.shape))),
        patch("torch.zeros", side_effect=lambda s, **_kw: _FakeTorchBuf(tuple(s))),
        patch("torch.cuda.Stream", return_value=_FakeStream()),
        patch("torch.cuda.is_available", return_value=True),
        patch("torch.cuda.synchronize"),
        patch("torch.cuda.get_device_name", return_value="Mock T4"),
        patch("torch.cuda.get_device_capability", return_value=(7, 5)),
        patch("torch.profiler.profile", return_value=_FakeProfCtx()),
    ):
        report = profile_onnx_trt(
            onnx_path,
            {"x": np.zeros((1, 4), dtype=np.float32)},
            model_key="tiny_mock",
            fp16_enable=True,
            warmup_iters=2,
            profile_iters=3,
        )

    assert report.schema == TRT_PROFILE_SCHEMA
    assert report.gpu_name == "Mock T4"
    assert report.compute_capability == "7.5"
    assert report.tensorrt_version == "10.16.0"
    assert report.cupti_collector == "kineto_cuda"
    assert report.total_layer_ms == pytest.approx(5.0)
    assert report.reformat_ms == pytest.approx(0.5)
    assert report.reformat_pct == pytest.approx(10.0)
    assert report.kernel_launch_count == 1
    cats = {f.category for f in report.findings}
    assert {"REFORMAT_THRASH", "CAST_FUSION_BARRIER", "INT8_ELIGIBLE_COMPUTE_BOUND"}.issubset(cats)

    # Verify explicit nsys_sqlite_path collector branch in collect_cupti_activity.
    db_path = tmp_path / "nsys.sqlite"
    conn = sqlite3.connect(str(db_path))
    conn.execute("CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT)")
    conn.execute(
        "CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL "
        "(start INTEGER, end INTEGER, shortName INTEGER, demangledName INTEGER)"
    )
    conn.execute("INSERT INTO StringIds VALUES (1, 'k0')")
    conn.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (0, 1000, 1, NULL)")
    conn.commit()
    conn.close()
    recs, col, _notes = collect_cupti_activity(lambda: None, nsys_sqlite_path=db_path)
    assert col == "nsys_sqlite"
    assert recs[0].name == "k0"

    # Verify serialization helpers + edge-case branches in collect_cupti_activity / parsers.
    assert report.to_dict()["schema"] == TRT_PROFILE_SCHEMA
    assert report.layers[0].to_dict()["name"] == "Conv_0"
    assert report.layers[1].to_dict()["name"] == "Reformat_0"
    assert report.kernels[0].to_dict()["name"] == "cask_conv_fp16"
    assert report.findings[0].to_dict()["category"] in {
        "REFORMAT_THRASH",
        "CAST_FUSION_BARRIER",
        "INT8_ELIGIBLE_COMPUTE_BOUND",
    }
    assert parse_engine_inspector_json({"Layers": ["not-a-dict"]}) == []
    parsed_str_fmt = parse_engine_inspector_json(
        {
            "Layers": [
                {
                    "Name": "Custom_0",
                    "LayerType": "PointWise",
                    "Inputs": ["FP16"],
                    "Outputs": "not-a-list",
                }
            ]
        }
    )
    assert parsed_str_fmt[0].input_formats == ("FP16",)
    assert parsed_str_fmt[0].output_formats == ()
    with (
        patch("torch.cuda.is_available", return_value=True),
        patch("torch.profiler.profile", side_effect=RuntimeError("cupti busy")),
    ):
        recs_err, col_err, notes_err = collect_cupti_activity(lambda: None)
    assert recs_err == []
    assert col_err == "none"
    assert any("cupti busy" in n for n in notes_err)

    # Parse/build failure paths in profile_onnx_trt
    class _FailParser(_FakeParser):
        num_errors = 1

        def parse_from_file(self, _path: str) -> bool:
            return False

        def get_error(self, _i: int) -> str:
            return "bad node"

    fail_parse_trt = types.SimpleNamespace(**{**fake_trt.__dict__, "OnnxParser": _FailParser})
    with (
        patch.dict(sys.modules, {"tensorrt": fail_parse_trt}),
        pytest.raises(RuntimeError, match="parse failed"),
    ):
        profile_onnx_trt(onnx_path, {"x": np.zeros((1, 4), dtype=np.float32)})

    class _FailBuilder(_FakeBuilder):
        def build_serialized_network(self, _net: Any, _cfg: Any) -> None:
            return None

    fail_build_trt = types.SimpleNamespace(**{**fake_trt.__dict__, "Builder": _FailBuilder})
    with (
        patch.dict(sys.modules, {"tensorrt": fail_build_trt}),
        patch("torch.from_numpy", side_effect=lambda a: _FakeTorchBuf(tuple(a.shape))),
        pytest.raises(RuntimeError, match="failed to build serialized engine"),
    ):
        profile_onnx_trt(onnx_path, {"x": np.zeros((1, 4), dtype=np.float32)})


def test_dispatch_colab_profiler_and_manifest_mode(tmp_path: Path) -> None:
    import subprocess
    import torch
    import torch.nn as nn

    calls: list[list[str]] = []

    def _ok_run(cmd: Any) -> subprocess.CompletedProcess[str]:
        cl = [str(c) for c in cmd]
        calls.append(cl)
        return subprocess.CompletedProcess(cl, 0, stdout="ok", stderr="")

    manifest_path = tmp_path / "m.yaml"
    manifest_path.write_text(
        "schema: markat-registry-manifest/v1\n"
        "models:\n"
        "  - key: tiny_pol\n"
        "    repo: lerobot/act_test\n"
        "    domain: robotics_policy\n"
        "    loader: lerobot\n"
        "    input_shape: [1, 4]\n"
        "    min_sqnr_db: 35.0\n"
        "    min_cosine: 0.999\n"
        "    required_backends: [trt]\n"
        "    colab_gpu: T4\n"
        "    notes: test\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "out"
    plan = corpus.dispatch_colab_profiler(
        gpu="T4",
        models=["tiny_pol"],
        out_dir=out_dir,
        include_ort_p50=True,
        manifest_path=manifest_path,
        runner=_ok_run,
    )
    assert "--include-ort-p50" in plan["prof_cmd"]
    assert [c[:2] for c in calls] == [
        ["colab", "usage"],
        ["colab", "new"],
        ["colab", "upload"],
        ["colab", "exec"],
        ["colab", "download"],
        ["colab", "stop"],
    ]

    # When exec raises, colab stop MUST still run.
    fail_calls: list[list[str]] = []

    def _exec_boom(cmd: Any) -> subprocess.CompletedProcess[str]:
        cl = [str(c) for c in cmd]
        fail_calls.append(cl)
        if cl[:2] == ["colab", "exec"]:
            raise RuntimeError("boom")
        return subprocess.CompletedProcess(cl, 0, stdout="ok", stderr="")

    with pytest.raises(RuntimeError, match="boom"):
        corpus.dispatch_colab_profiler(
            gpu="T4",
            models=["tiny_pol"],
            out_dir=out_dir,
            manifest_path=manifest_path,
            runner=_exec_boom,
        )
    assert [c[:2] for c in fail_calls] == [
        ["colab", "usage"],
        ["colab", "new"],
        ["colab", "upload"],
        ["colab", "exec"],
        ["colab", "stop"],
    ]

    # Manifest mode end-to-end with mocked loader, exporter & profiler.
    import onnx
    from onnx import TensorProto, helper

    tiny_onnx = onnx.helper.make_model(
        helper.make_graph(
            [helper.make_node("Identity", ["x"], ["y"])],
            "tiny",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
        ),
        opset_imports=[helper.make_opsetid("", 18)],
    )
    fake_gate = types.SimpleNamespace(
        load_manifest=lambda _p: {"models": [{"key": "tiny_lin", "input_shape": [1, 4]}]},
        select_models=lambda m, models=None, shard=None: m["models"],
        _load_real_model_and_inputs=lambda _e: (nn.Linear(4, 4).eval(), (torch.randn(1, 4),)),
        _collect_base_choices=lambda _pm: {},
    )
    fake_report = TrtModelProfileReport(
        model_key="tiny_lin",
        gpu_name="Mock T4",
        tensorrt_version="10.16",
        total_layer_ms=2.0,
        ort_trt_p50_ms=2.1,
    )
    with (
        patch.object(corpus, "_load_release_gate", return_value=fake_gate),
        patch("markat.ponnx.export_ponnx", return_value=(tiny_onnx, {})),
        patch("markat.ponnx.materialize_onnx", return_value=(tiny_onnx, {})),
        patch.object(corpus, "profile_onnx_trt", return_value=fake_report),
    ):
        rc = corpus.main(
            [
                "--mode",
                "manifest",
                "--manifest",
                str(manifest_path),
                "--out-dir",
                str(tmp_path / "prof_out"),
            ]
        )
    assert rc == 0
    saved = json.loads((tmp_path / "prof_out" / "tiny_lin.json").read_text(encoding="utf-8"))
    assert saved["ort_trt_p50_ms"] == pytest.approx(2.1)


def test_profiler_int8_auto_detect_and_gelu_fp32_conv_classifiers(tmp_path: Path) -> None:
    import onnx
    from onnx import TensorProto, helper
    from markat.benchmark.trt_profiler import _onnx_file_has_qdq, profile_onnx_trt

    # 1. GELU_ERF_CAST_BARRIER & FP32_FALLBACK_CONV classification
    layers = [
        TrtLayerProfile(
            name="__myl_FcMulCastErfCastAddMulMul_myl13_22",
            layer_type="fusion",
            precision="",
            tactic_name="sm75_xmma_gemm_f16f16_f16f32_f32_nn",
            input_formats=("Half",),
            output_formats=("Half",),
            time_ms=2.0,
        ),
        TrtLayerProfile(
            name="site_0015_conv",
            layer_type="CaskConvolution",
            precision="Convolution",
            tactic_name="sm70_xmma_fprop_implicit_gemm_f32f32_f32_nchw",
            input_formats=("Float",),
            output_formats=("Float",),
            time_ms=6.0,
        ),
        TrtLayerProfile(
            name="MatMul_a",
            layer_type="gemm",
            precision="FP16",
            input_formats=("Half",),
            output_formats=("Half",),
            time_ms=1.0,
        ),
        TrtLayerProfile(
            name="MatMul_b",
            layer_type="gemm",
            precision="FP16",
            input_formats=("Half",),
            output_formats=("Half",),
            time_ms=1.0,
        ),
    ]
    findings = classify_trt_bottlenecks(layers, (), fp16_enabled=True)
    by_cat = {f.category: f for f in findings}
    assert "GELU_ERF_CAST_BARRIER" in by_cat
    assert "FP32_FALLBACK_CONV" in by_cat
    assert "UNFUSED_HORIZONTAL_GEMM" in by_cat
    assert "2 share precision/layout signatures" in by_cat["UNFUSED_HORIZONTAL_GEMM"].evidence

    # When FP16 is disabled, FP32_FALLBACK_CONV must not fire.
    fp32_cats = {f.category for f in classify_trt_bottlenecks(layers, (), fp16_enabled=False)}
    assert "FP32_FALLBACK_CONV" not in fp32_cats

    # 2. QDQ auto-detection (requires BOTH Q and DQ) + int8_enabled round-trip through JSON & _report_from_dict
    qdq_path = tmp_path / "qdq.onnx"
    qdq_model = helper.make_model(
        helper.make_graph(
            [
                helper.make_node("QuantizeLinear", ["x", "s", "zp"], ["xq"]),
                helper.make_node("DequantizeLinear", ["xq", "s", "zp"], ["y"]),
            ],
            "q",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
        ),
        opset_imports=[helper.make_opsetid("", 18)],
    )
    qdq_path.write_bytes(qdq_model.SerializeToString())
    assert _onnx_file_has_qdq(qdq_path) is True

    rep = TrtModelProfileReport(model_key="qdq", fp16_enabled=True, int8_enabled=True, total_layer_ms=1.0)
    rep_dict = rep.to_dict()
    assert rep_dict["int8_enabled"] is True
    loaded = corpus._report_from_dict(rep_dict)
    assert loaded.int8_enabled is True
    # Backward compatibility when int8_enabled is absent in older JSONs.
    del rep_dict["int8_enabled"]
    assert corpus._report_from_dict(rep_dict).int8_enabled is False

    # 3. profile_onnx_trt auto-enables BuilderFlag.INT8 on QDQ models
    captured_flags: list[int] = []

    class _MockLogger:
        WARNING = 2

        def __init__(self, _lvl: int) -> None:
            pass

    class _MockNetFlag:
        EXPLICIT_BATCH = 0

    class _MockBuilderFlag:
        FP16 = 1
        INT8 = 2
        OBEY_PRECISION_CONSTRAINTS = 4

    class _MockConfig:
        def __init__(self) -> None:
            self.profiling_verbosity = None

        def set_flag(self, flag: int) -> None:
            captured_flags.append(flag)

        def add_optimization_profile(self, _p: Any) -> None:
            pass

    class _MockNet:
        num_inputs = 1

        def get_input(self, _i: int) -> Any:
            return types.SimpleNamespace(name="x")

    class _MockBuilder:
        platform_has_fast_fp16 = True
        platform_has_fast_int8 = True

        def __init__(self, _l: Any) -> None:
            pass

        def create_network(self, _f: int) -> Any:
            return _MockNet()

        def create_builder_config(self) -> Any:
            return _MockConfig()

        def create_optimization_profile(self) -> Any:
            return types.SimpleNamespace(set_shape=lambda *_a: None)

        def build_serialized_network(self, _n: Any, _c: Any) -> bytes:
            return b"eng"

    class _MockCtx:
        def __init__(self) -> None:
            self.profiler: Any = None

        def set_input_shape(self, *_a: Any) -> None:
            pass

        def get_tensor_shape(self, _n: str) -> tuple[int, ...]:
            return (1, 4)

        def set_tensor_address(self, *_a: Any) -> None:
            pass

        def execute_async_v3(self, stream_handle: int = 0) -> None:
            _ = stream_handle

    class _MockEng:
        num_io_tensors = 1

        def create_engine_inspector(self) -> Any:
            return types.SimpleNamespace(get_engine_information=lambda _f: json.dumps({"Layers": []}))

        def create_execution_context(self) -> Any:
            return _MockCtx()

        def get_tensor_name(self, _i: int) -> str:
            return "x"

        def get_tensor_mode(self, _n: str) -> int:
            return 0

        def get_tensor_dtype(self, _n: str) -> Any:
            return np.float32

    fake_trt = types.SimpleNamespace(
        __version__="10.16.0",
        Logger=_MockLogger,
        NetworkDefinitionCreationFlag=_MockNetFlag,
        BuilderFlag=_MockBuilderFlag,
        ProfilingVerbosity=types.SimpleNamespace(DETAILED=2),
        LayerInformationFormat=types.SimpleNamespace(JSON=1),
        TensorIOMode=types.SimpleNamespace(INPUT=0, OUTPUT=1),
        IProfiler=type("_P", (), {}),
        Builder=_MockBuilder,
        OnnxParser=lambda _n, _l: types.SimpleNamespace(parse_from_file=lambda _p: True, num_errors=0),
        Runtime=lambda _l: types.SimpleNamespace(deserialize_cuda_engine=lambda _b: _MockEng()),
        nptype=lambda dt: dt,
    )
    fake_buf = types.SimpleNamespace(shape=(1, 4), to=lambda _d: fake_buf, data_ptr=lambda: 1)
    with (
        patch.dict(sys.modules, {"tensorrt": fake_trt}),
        patch("torch.from_numpy", return_value=fake_buf),
        patch("torch.cuda.Stream", return_value=types.SimpleNamespace(cuda_stream=0, synchronize=lambda: None)),
        patch("torch.cuda.is_available", return_value=False),
    ):
        qdq_rep = profile_onnx_trt(
            qdq_path,
            {"x": np.zeros((1, 4), dtype=np.float32)},
            extra_notes=("ort note",),
        )
    assert qdq_rep.int8_enabled is True
    assert _MockBuilderFlag.INT8 in captured_flags
    assert "ort note" in qdq_rep.notes


def test_profile_onnx_trt_auto_detects_qdq_when_int8_enable_none(tmp_path: Path) -> None:
    """Calling profile_onnx_trt with int8_enable=None auto-enables INT8 for QDQ models."""
    import contextlib
    from onnx import TensorProto, helper, numpy_helper
    from markat.benchmark.trt_profiler import profile_onnx_trt

    qdq_path = tmp_path / "auto_qdq.onnx"
    qdq_path.write_bytes(
        helper.make_model(
            helper.make_graph(
                [
                    helper.make_node("QuantizeLinear", ["x", "s", "z"], ["q"]),
                    helper.make_node("DequantizeLinear", ["q", "s", "z"], ["y"]),
                ],
                "auto_qdq",
                [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
                [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
                initializer=[
                    numpy_helper.from_array(np.array(0.1, dtype=np.float32), name="s"),
                    numpy_helper.from_array(np.array(0, dtype=np.int8), name="z"),
                ],
            ),
            ir_version=10,
            opset_imports=[helper.make_opsetid("", 18)],
        ).SerializeToString()
    )
    captured_flags: list[int] = []

    class _MockBuilderFlag:
        FP16 = 0
        INT8 = 2

    class _MockConfig:
        def __init__(self) -> None:
            self.profiling_verbosity = None

        def set_flag(self, flag: int) -> None:
            captured_flags.append(flag)

        def add_optimization_profile(self, _prof: Any) -> None:
            pass

    class _MockNetwork:
        num_inputs = 1

        def get_input(self, _idx: int) -> Any:
            return types.SimpleNamespace(name="x")

    class _MockParser:
        num_errors = 0

        def __init__(self, _net: Any, _log: Any) -> None:
            pass

        def parse_from_file(self, _path: str) -> bool:
            return True

        def get_error(self, _i: int) -> str:
            return ""

    class _MockBuilder:
        platform_has_fast_fp16 = True
        platform_has_fast_int8 = True

        def __init__(self, _log: Any) -> None:
            pass

        def create_network(self, _flags: int) -> _MockNetwork:
            return _MockNetwork()

        def create_builder_config(self) -> _MockConfig:
            return _MockConfig()

        def create_optimization_profile(self) -> Any:
            return types.SimpleNamespace(set_shape=lambda *_a: None)

        def build_serialized_network(self, _net: Any, _cfg: Any) -> bytes:
            return b"eng"

    class _MockEngine:
        num_io_tensors = 2

        def get_tensor_name(self, idx: int) -> str:
            return "x" if idx == 0 else "y"

        def get_tensor_mode(self, name: str) -> int:
            return 0 if name == "x" else 1

        def get_tensor_shape(self, _name: str) -> tuple[int, ...]:
            return (1, 4)

        def get_tensor_dtype(self, _name: str) -> Any:
            return np.float32

        def create_execution_context(self) -> Any:
            return types.SimpleNamespace(
                profiler=None,
                set_input_shape=lambda *_a: None,
                get_tensor_shape=lambda _n: (1, 4),
                set_tensor_address=lambda *_a: None,
                execute_async_v3=lambda *_a, **_kw: True,
            )

        def create_engine_inspector(self) -> Any:
            return types.SimpleNamespace(
                get_engine_information=lambda _fmt: json.dumps({"Layers": []})
            )

    class _MockRuntime:
        def __init__(self, _log: Any) -> None:
            pass

        def deserialize_cuda_engine(self, _blob: bytes) -> _MockEngine:
            return _MockEngine()

    class _MockLogger:
        WARNING = 2

        def __init__(self, _lvl: int) -> None:
            pass

    fake_trt = types.SimpleNamespace(
        __version__="10.16.0",
        Logger=_MockLogger,
        NetworkDefinitionCreationFlag=types.SimpleNamespace(EXPLICIT_BATCH=0),
        BuilderFlag=_MockBuilderFlag,
        ProfilingVerbosity=types.SimpleNamespace(DETAILED=2),
        LayerInformationFormat=types.SimpleNamespace(JSON=1),
        TensorIOMode=types.SimpleNamespace(INPUT=0, OUTPUT=1),
        IProfiler=object,
        Builder=_MockBuilder,
        OnnxParser=_MockParser,
        Runtime=_MockRuntime,
        nptype=lambda dt: dt,
    )
    fake_stream = types.SimpleNamespace(cuda_stream=0, synchronize=lambda: None)
    fake_torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(
            is_available=lambda: False,
            Stream=lambda: fake_stream,
            stream=lambda _s: contextlib.nullcontext(),
            synchronize=lambda: None,
        ),
        from_numpy=lambda arr: types.SimpleNamespace(
            shape=arr.shape,
            dtype=arr.dtype,
            to=lambda *_a, **_kw: types.SimpleNamespace(
                shape=arr.shape,
                dtype=arr.dtype,
                data_ptr=lambda: 0,
                contiguous=lambda: types.SimpleNamespace(shape=arr.shape, dtype=arr.dtype, data_ptr=lambda: 0),
            ),
        ),
        empty=lambda shape, **_kw: types.SimpleNamespace(shape=tuple(shape), data_ptr=lambda: 0),
        zeros=lambda shape, **_kw: types.SimpleNamespace(shape=tuple(shape), data_ptr=lambda: 0),
        float32=np.float32,
        float16=np.float16,
        int32=np.int32,
        int64=np.int64,
        int8=np.int8,
        uint8=np.uint8,
        bool=np.bool_,
        from_dtype=lambda dt: dt,
        device=lambda d: d,
        tensor=lambda arr, **_kw: types.SimpleNamespace(
            contiguous=lambda: types.SimpleNamespace(data_ptr=lambda: 0)
        ),
        as_tensor=lambda arr, **_kw: types.SimpleNamespace(
            contiguous=lambda: types.SimpleNamespace(data_ptr=lambda: 0)
        ),
    )
    fake_torch.Tensor = object
    fake_torch.dtype = object
    fake_torch.float64 = np.float64

    with patch.dict(sys.modules, {"tensorrt": fake_trt, "torch": fake_torch}):
        rep = profile_onnx_trt(
            qdq_path,
            {"x": np.zeros((1, 4), dtype=np.float32)},
            int8_enable=None,
            warmup_iters=1,
            profile_iters=1,
        )
    assert rep.int8_enabled is True
    assert _MockBuilderFlag.INT8 in captured_flags

    captured_flags.clear()
    with patch.dict(sys.modules, {"tensorrt": fake_trt, "torch": fake_torch}):
        rep_off = profile_onnx_trt(
            qdq_path,
            {"x": np.zeros((1, 4), dtype=np.float32)},
            int8_enable=False,
            warmup_iters=1,
            profile_iters=1,
        )
    assert rep_off.int8_enabled is False
    assert _MockBuilderFlag.INT8 not in captured_flags


def test_load_nsys_strings_without_string_ids_table() -> None:
    import sqlite3
    from markat.benchmark.trt_profiler import _load_nsys_strings

    conn = sqlite3.connect(":memory:")
    try:
        assert _load_nsys_strings(conn) == {}
    finally:
        conn.close()


def test_profile_corpus_safe_extract_tar_and_colab_exit_and_ort_provider(tmp_path: Path) -> None:
    import io
    import tarfile
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "prof_corpus_mod", Path(__file__).resolve().parents[1] / "scripts" / "profile_trt_corpus.py"
    )
    assert spec is not None and spec.loader is not None
    pc = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = pc
    spec.loader.exec_module(pc)

    # 1. _safe_extract_tar extracts regular files and rejects tar-slip & symlinks.
    good_tar = tmp_path / "good.tar.gz"
    with tarfile.open(good_tar, "w:gz") as tf:
        data = b'{"ok": true}'
        info = tarfile.TarInfo("sub/m.json")
        info.size = len(data)
        tf.addfile(info, io.BytesIO(data))
    out_ok = tmp_path / "out_ok"
    pc._safe_extract_tar(good_tar, out_ok)
    assert (out_ok / "sub" / "m.json").read_bytes() == b'{"ok": true}'

    slip_tar = tmp_path / "slip.tar.gz"
    with tarfile.open(slip_tar, "w:gz") as tf:
        info = tarfile.TarInfo("../escape.json")
        info.size = 2
        tf.addfile(info, io.BytesIO(b"{}"))
    with pytest.raises(ValueError, match="escapes output directory"):
        pc._safe_extract_tar(slip_tar, tmp_path / "out_slip")

    link_tar = tmp_path / "link.tar.gz"
    with tarfile.open(link_tar, "w:gz") as tf:
        info = tarfile.TarInfo("bad_link")
        info.type = tarfile.SYMTYPE
        info.linkname = "/etc/passwd"
        tf.addfile(info)
    with pytest.raises(ValueError, match="Unsafe tar member"):
        pc._safe_extract_tar(link_tar, tmp_path / "out_link")

    # 2. Rendered Colab script propagates non-zero exit code via sys.exit(rc).
    rendered = pc._render_colab_profiler_script(["python", "scripts/profile_trt_corpus.py"])
    assert "sys.exit(rc)" in rendered

    # 3. _measure_ort_trt_p50_ms asserts TensorrtExecutionProvider first and restores LD_LIBRARY_PATH.
    class _BadEpSess:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            pass

        def get_providers(self) -> list[str]:
            return ["CPUExecutionProvider"]

    fake_ort = types.SimpleNamespace(
        SessionOptions=lambda: types.SimpleNamespace(add_session_config_entry=lambda *_a: None),
        InferenceSession=_BadEpSess,
    )
    prev_ld = os.environ.get("LD_LIBRARY_PATH")
    with patch.dict(sys.modules, {"onnxruntime": fake_ort}):
        with pytest.raises(RuntimeError, match="Expected TensorrtExecutionProvider"):
            pc._measure_ort_trt_p50_ms(
                tmp_path / "dummy.onnx",
                {"x": np.zeros((1, 4), dtype=np.float32)},
                fp16_enable=True,
                warmup_iters=1,
                timed_iters=1,
            )
    assert os.environ.get("LD_LIBRARY_PATH") == prev_ld



