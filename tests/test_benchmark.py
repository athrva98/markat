# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Measured benchmark harness: fields, ordering, input plumbing, and CLI.

These tests assert structure and invariants, never absolute latency bounds:
the harness must measure whatever machine it runs on. Two runs of the same
artifact are required to agree on every structural field while their timings
are free to differ.
"""

from __future__ import annotations

import sys

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch
import torch.nn as nn

import markat
from markat.benchmark import (
    BenchmarkResult,
    benchmark_onnx_artifact,
    benchmark_simplified,
)
from markat.config import QuantizationConfig, SimplificationConfig
from markat.exporter.onnx_export import export_onnx


class _MLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(16, 32)
        self.act = nn.ReLU()
        self.fc2 = nn.Linear(32, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


def _quantization_off_config() -> SimplificationConfig:
    return SimplificationConfig(quantization=QuantizationConfig(enabled=False))


def _write_mlp(tmp_path, *, external_data: bool = False):
    torch.manual_seed(0)
    model = _MLP().eval()
    example = torch.randn(2, 16)
    artifact = tmp_path / "mlp.onnx"
    proto, _report = export_onnx(
        model,
        example,
        output_path=artifact,
        external_data=external_data,
    )
    return model, example, artifact, proto


def _assert_ordered(result: BenchmarkResult) -> None:
    for value in (
        result.latency_ms_p50,
        result.latency_ms_p95,
        result.latency_ms_p99,
        result.latency_ms_mean,
    ):
        assert value >= 0.0
    assert result.latency_ms_p50 <= result.latency_ms_p95 <= result.latency_ms_p99


def test_benchmark_result_fields_and_environment(tmp_path) -> None:
    _model, example, artifact, _proto = _write_mlp(tmp_path)

    result = benchmark_onnx_artifact(artifact, example, warmup=2, iters=4)

    assert isinstance(result, BenchmarkResult)
    assert result.provider == "CPUExecutionProvider"
    assert result.warmup_iters == 2
    assert result.timed_iters == 4
    _assert_ordered(result)

    assert set(result.device_meta) >= {
        "platform",
        "system",
        "machine",
        "processor",
        "cpu_capability",
        "torch_threads",
        "python",
    }
    assert all(isinstance(value, str) for value in result.device_meta.values())
    assert result.device_meta["processor"]

    assert result.artifact_bytes == artifact.stat().st_size
    assert result.fusion_audit is None
    assert result.timestamp.endswith("+00:00")
    assert result.markat_version == markat.__version__
    assert result.torch_version == torch.__version__
    assert result.ort_version == ort.__version__


def test_two_runs_of_one_artifact_agree_on_structure_not_timings(tmp_path) -> None:
    _model, example, artifact, _proto = _write_mlp(tmp_path)

    first = benchmark_onnx_artifact(artifact, example, warmup=1, iters=3)
    second = benchmark_onnx_artifact(artifact, example, warmup=1, iters=3)

    for field in (
        "provider",
        "device_meta",
        "warmup_iters",
        "timed_iters",
        "fusion_audit",
        "artifact_bytes",
        "markat_version",
        "torch_version",
        "ort_version",
    ):
        assert getattr(first, field) == getattr(second, field)
    _assert_ordered(first)
    _assert_ordered(second)


def test_in_memory_proto_benchmarks_with_inline_weights(tmp_path) -> None:
    _model, example, artifact, proto = _write_mlp(tmp_path)
    loaded = onnx.load(str(artifact))

    result = benchmark_onnx_artifact(loaded, example, warmup=0, iters=2)

    assert result.timed_iters == 2
    assert result.artifact_bytes == len(loaded.SerializeToString())
    assert result.artifact_bytes > 0
    # The on-disk artifact and the in-memory proto describe the same graph.
    assert len(proto.graph.node) == len(loaded.graph.node)


@pytest.mark.parametrize("input_kind", ["tensor", "tuple", "dict"])
def test_input_forms_map_onto_session_inputs(tmp_path, input_kind: str) -> None:
    _model, example, artifact, proto = _write_mlp(tmp_path)
    input_name = proto.graph.input[0].name

    if input_kind == "tensor":
        inputs = example
    elif input_kind == "tuple":
        inputs = (example,)
    else:
        inputs = {input_name: example}

    result = benchmark_onnx_artifact(artifact, inputs, warmup=0, iters=1)
    assert result.timed_iters == 1
    _assert_ordered(result)


def test_session_options_are_forwarded(tmp_path) -> None:
    _model, example, artifact, _proto = _write_mlp(tmp_path)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1

    result = benchmark_onnx_artifact(
        artifact, example, warmup=0, iters=1, session_options=options
    )
    assert result.provider == "CPUExecutionProvider"


def test_wrong_input_count_is_rejected(tmp_path) -> None:
    _model, example, artifact, _proto = _write_mlp(tmp_path)

    with pytest.raises(ValueError, match="example input"):
        benchmark_onnx_artifact(artifact, (example, example), warmup=0, iters=1)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"warmup": -1, "iters": 1}, "warmup"),
        ({"warmup": 0, "iters": 0}, "iters"),
        ({"warmup": 0, "iters": 1, "providers": ()}, "provider"),
    ],
)
def test_invalid_benchmark_arguments_are_rejected(tmp_path, kwargs, match) -> None:
    _model, example, artifact, _proto = _write_mlp(tmp_path)

    with pytest.raises(ValueError, match=match):
        benchmark_onnx_artifact(artifact, example, **kwargs)


def test_missing_artifact_raises_file_not_found(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="not found"):
        benchmark_onnx_artifact(
            tmp_path / "missing.onnx", np.zeros((1, 16), np.float32), iters=1
        )


def test_external_data_artifact_benchmarks_from_its_path(tmp_path) -> None:
    _model, example, artifact, proto = _write_mlp(tmp_path, external_data=True)
    sidecar = artifact.with_name(f"{artifact.name}.data")
    assert sidecar.exists()
    assert all(
        tensor.data_location == onnx.TensorProto.EXTERNAL
        for tensor in proto.graph.initializer
    )

    result = benchmark_onnx_artifact(artifact, example, warmup=1, iters=2)

    assert result.artifact_bytes == (
        artifact.stat().st_size + sidecar.stat().st_size
    )
    _assert_ordered(result)

    # An in-memory proto cannot carry the sidecar bytes, so it must be refused
    # rather than silently benchmark a weightless graph.
    with pytest.raises(ValueError, match="external data"):
        benchmark_onnx_artifact(proto, example, warmup=0, iters=1)


def test_benchmark_simplified_exports_with_default_settings() -> None:
    torch.manual_seed(1)
    model = _MLP().eval()
    example = torch.randn(2, 16)
    gm, _report = markat.simplify(
        model, example_inputs=example, config=_quantization_off_config()
    )

    result = benchmark_simplified(gm, example, warmup=1, iters=2)

    assert result.provider == "CPUExecutionProvider"
    assert result.warmup_iters == 1
    assert result.timed_iters == 2
    # FP32 export emits no QuantizeLinear nodes, so there is no fusion audit.
    assert result.fusion_audit is None
    _assert_ordered(result)


def test_cli_benchmark_prints_measured_table(
    tmp_path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _model, _example, artifact, _proto = _write_mlp(tmp_path)
    from markat.cli import main

    monkeypatch.setattr(
        sys,
        "argv",
        ["markat", "benchmark", str(artifact), "--warmup", "1", "--iters", "2"],
    )
    main()

    out = capsys.readouterr().out
    assert "CPUExecutionProvider" in out
    assert "p50" in out
    assert "p95" in out
    assert "p99" in out
    assert markat.__version__ in out


def test_cli_benchmark_requires_an_artifact(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from markat.cli import main

    monkeypatch.setattr(sys, "argv", ["markat", "benchmark"])
    with pytest.raises(SystemExit):
        main()


def test_cli_benchmark_reports_missing_artifact(
    tmp_path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A missing path must be a clean CLI error, not an uncaught ORT exception."""
    from markat.cli import main

    missing = tmp_path / "missing.onnx"
    monkeypatch.setattr(sys, "argv", ["markat", "benchmark", str(missing)])
    with pytest.raises(SystemExit) as excinfo:
        main()

    assert excinfo.value.code != 0
    err = capsys.readouterr().err
    assert "not found" in err
    assert str(missing) in err


def _write_uint16_identity(tmp_path):
    node = onnx.helper.make_node("Identity", ["x"], ["y"])
    graph = onnx.helper.make_graph(
        [node],
        "uint16_identity",
        [onnx.helper.make_tensor_value_info("x", onnx.TensorProto.UINT16, [1, 4])],
        [onnx.helper.make_tensor_value_info("y", onnx.TensorProto.UINT16, [1, 4])],
    )
    model = onnx.helper.make_model(
        graph, opset_imports=[onnx.helper.make_opsetid("", 19)]
    )
    # ORT 1.23 (the ubuntu-3.10 CI resolve) tops out at IR version 11, while a
    # fresh `make_model` defaults to the newest IR the local onnx package
    # knows. Pin the IR so the fixture loads identically on every ORT build;
    # the dtype-rejection path under test never reaches a session anyway.
    model.ir_version = 10
    artifact = tmp_path / "uint16_identity.onnx"
    onnx.save(model, artifact)
    return artifact


def test_benchmark_example_inputs_rejects_unknown_onnx_dtype(tmp_path) -> None:
    from markat.cli import _benchmark_example_inputs

    artifact = _write_uint16_identity(tmp_path)
    with pytest.raises(ValueError, match="unsupported ONNX input type"):
        _benchmark_example_inputs(str(artifact))


def test_cli_benchmark_rejects_invalid_iteration_count(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _model, _example, artifact, _proto = _write_mlp(tmp_path)
    from markat.cli import main

    monkeypatch.setattr(
        sys,
        "argv",
        ["markat", "benchmark", str(artifact), "--iters", "0"],
    )
    with pytest.raises(SystemExit):
        main()
