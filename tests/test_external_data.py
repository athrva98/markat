"""ONNX external-data export: automatic >1.8 GiB switch, sidecar artifact, ORT parity."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

from google.protobuf.message import EncodeError
import onnx
import pytest
import torch
import torch.nn as nn

import markat
from markat.exporter import onnx_export
from markat.exporter.onnx_export import (
    EXTERNAL_DATA_THRESHOLD_BYTES,
    _proto_byte_size,
    export_onnx,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]


class _SmallMLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(8, 8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


def _small_export(tmp_path: Path, name: str = "model.onnx", **kwargs):
    torch.manual_seed(0)
    model = _SmallMLP().eval()
    example = torch.randn(2, 8)
    proto, report = export_onnx(model, example, output_path=tmp_path / name, **kwargs)
    return model, example, proto, report


def test_default_keeps_small_model_in_one_file(tmp_path: Path) -> None:
    model, example, proto, report = _small_export(tmp_path)

    artifact = tmp_path / "model.onnx"
    sidecar = tmp_path / "model.onnx.data"
    assert artifact.exists()
    assert not sidecar.exists()
    assert report.external_data_path is None
    assert report.model_size_bytes == artifact.stat().st_size

    loaded = onnx.load(str(artifact), load_external_data=False)
    assert loaded.graph.initializer
    for tensor in loaded.graph.initializer:
        assert tensor.data_location != onnx.TensorProto.EXTERNAL
        assert tensor.HasField("raw_data")

    assert report.onnx_checker_passed is True
    assert report.ort_fidelity is not None
    assert report.ort_fidelity.cosine_similarity > 0.9999

    # The returned proto is the same single-file representation that was written.
    onnx.checker.check_model(proto)
    assert proto.ByteSize() == report.model_size_bytes
    assert len(proto.graph.initializer) == 2  # fc.weight + fc.bias


def test_threshold_boundary_follows_materialized_proto_size(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, _, _, inline_report = _small_export(tmp_path, name="baseline.onnx")
    proto_bytes = inline_report.model_size_bytes

    monkeypatch.setattr(onnx_export, "EXTERNAL_DATA_THRESHOLD_BYTES", proto_bytes + 4096)
    _, _, under_proto, under_report = _small_export(tmp_path, name="under.onnx")
    assert under_report.external_data_path is None
    assert not (tmp_path / "under.onnx.data").exists()
    assert under_proto.graph.initializer[0].HasField("raw_data")

    monkeypatch.setattr(onnx_export, "EXTERNAL_DATA_THRESHOLD_BYTES", proto_bytes)
    _, _, over_proto, over_report = _small_export(tmp_path, name="over.onnx")
    assert over_report.external_data_path == tmp_path / "over.onnx.data"
    assert (tmp_path / "over.onnx.data").exists()
    assert over_proto.graph.initializer[0].data_location == onnx.TensorProto.EXTERNAL
    assert over_report.onnx_checker_passed is True
    assert over_report.ort_fidelity is not None
    assert over_report.ort_fidelity.cosine_similarity > 0.9999


def test_explicit_true_writes_sidecar_with_external_references(tmp_path: Path) -> None:
    model, example, proto, report = _small_export(
        tmp_path, name="explicit.onnx", external_data=True
    )

    artifact = tmp_path / "explicit.onnx"
    sidecar = tmp_path / "explicit.onnx.data"
    assert sidecar.exists()
    assert report.external_data_path == sidecar
    assert report.model_size_bytes == artifact.stat().st_size + sidecar.stat().st_size
    assert "External Weights:    explicit.onnx.data" in report.summary()

    shallow = onnx.load(str(artifact), load_external_data=False)
    assert shallow.graph.initializer
    for tensor in shallow.graph.initializer:
        assert tensor.data_location == onnx.TensorProto.EXTERNAL
        assert not tensor.HasField("raw_data")
        info = {entry.key: entry.value for entry in tensor.external_data}
        assert info["location"] == sidecar.name
        assert int(info["offset"]) >= 0
        expected_length = 4  # fp32
        for dim in tensor.dims:
            expected_length *= dim
        assert int(info["length"]) == expected_length

    # The in-memory proto returned to the caller matches the written artifact:
    # external references instead of a second copy of the weights.
    for tensor in proto.graph.initializer:
        assert tensor.data_location == onnx.TensorProto.EXTERNAL
        assert not tensor.HasField("raw_data")

    # A full load resolves the sidecar and reproduces the original weights.
    full = onnx.load(str(artifact))
    loaded = {
        tensor.name: onnx.numpy_helper.to_array(tensor)
        for tensor in full.graph.initializer
    }
    assert loaded["fc.weight"].tobytes() == model.fc.weight.detach().numpy().tobytes()
    assert loaded["fc.bias"].tobytes() == model.fc.bias.detach().numpy().tobytes()
    onnx.checker.check_model(str(artifact))

    assert report.ort_fidelity is not None
    assert report.ort_fidelity.cosine_similarity > 0.9999


def test_explicit_false_overrides_automatic_threshold(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(onnx_export, "EXTERNAL_DATA_THRESHOLD_BYTES", 1)
    _, _, proto, report = _small_export(
        tmp_path, name="forced_inline.onnx", external_data=False
    )

    assert report.external_data_path is None
    assert not (tmp_path / "forced_inline.onnx.data").exists()
    assert report.model_size_bytes == (tmp_path / "forced_inline.onnx").stat().st_size
    assert proto.graph.initializer[0].HasField("raw_data")
    assert report.onnx_checker_passed is True


def test_external_data_without_output_path_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(onnx_export, "EXTERNAL_DATA_THRESHOLD_BYTES", 1)
    torch.manual_seed(0)
    model = _SmallMLP().eval()
    example = torch.randn(2, 8)

    with pytest.raises(ValueError, match="pass output_path"):
        export_onnx(model, example)
    with pytest.raises(ValueError, match="pass output_path"):
        export_onnx(model, example, external_data=True)


def test_external_data_without_initializers_writes_no_sidecar(tmp_path: Path) -> None:
    model = nn.Identity().eval()
    example = torch.randn(2, 8)
    artifact = tmp_path / "identity.onnx"

    proto, report = export_onnx(
        model, example, output_path=artifact, external_data=True
    )

    assert not proto.graph.initializer
    assert not (tmp_path / "identity.onnx.data").exists()
    assert report.external_data_path is None
    assert report.model_size_bytes == artifact.stat().st_size
    assert report.onnx_checker_passed is True
    assert report.ort_fidelity is not None
    assert report.ort_fidelity.cosine_similarity > 0.9999


def test_proto_byte_size_falls_back_to_protobuf_ceiling() -> None:
    class _Unencodable:
        def ByteSize(self) -> int:
            raise EncodeError("Failed to serialize proto")

    assert _proto_byte_size(_Unencodable()) == 2 * 1024**3
    assert 2 * 1024**3 > EXTERNAL_DATA_THRESHOLD_BYTES


def test_plugin_export_rejects_external_data(tmp_path: Path) -> None:
    torch.manual_seed(11)
    seq_len = 128
    block = 32
    mask = torch.ones((seq_len, seq_len), dtype=torch.bool)
    for index in range(seq_len // block):
        mask[index * block : (index + 1) * block, index * block : (index + 1) * block] = False

    class MaskedMHA(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.mha = nn.MultiheadAttention(64, 4, batch_first=True)
            self.register_buffer("mask", mask)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out, _ = self.mha(x, x, x, attn_mask=self.mask)
            return out

    config = markat.SimplificationConfig(
        algebraic=markat.AlgebraicConfig(enabled=False),
        structural=markat.StructuralConfig(
            enabled=True, block_size_q=32, block_size_kv=32, min_block_sparsity=0.25
        ),
        quantization=markat.QuantizationConfig(enabled=False),
    )
    simplified, _ = markat.simplify(MaskedMHA().eval(), example_inputs=torch.randn(2, seq_len, 64), config=config)
    example = torch.randn(2, seq_len, 64)

    _, plugin_report = export_onnx(
        simplified, example, sparse_attention_mode="custom_plugin"
    )
    assert "markat::BlockSparseAttention" in plugin_report.custom_plugin_nodes
    assert plugin_report.external_data_path is None

    with pytest.raises(ValueError, match="custom-plugin"):
        export_onnx(
            simplified,
            example,
            output_path=tmp_path / "plugin.onnx",
            sparse_attention_mode="custom_plugin",
            external_data=True,
        )
    assert not (tmp_path / "plugin.onnx").exists()


# ---------------------------------------------------------------------------
# Acceptance fixture: a real >2 GiB fp32 weight exported to .onnx + .onnx.data
# ---------------------------------------------------------------------------

_BIG_OUT_FEATURES = 134_400
_BIG_IN_FEATURES = 4096
_BIG_WEIGHT_BYTES = _BIG_OUT_FEATURES * _BIG_IN_FEATURES * 4  # 2.05 GiB, above 2 GiB

_BIG_PROBE = r"""
import gc
import json
import sys
import threading
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import psutil
import torch
import torch.nn as nn
import torch.nn.functional as F
from google.protobuf.message import EncodeError

import markat
from markat.exporter.onnx_export import export_onnx

OUT_FEATURES = __OUT_FEATURES__
IN_FEATURES = __IN_FEATURES__
EXPECTED_BYTES = OUT_FEATURES * IN_FEATURES * 4

artifact_dir = Path(sys.argv[1])
artifact = artifact_dir / "big.onnx"
sidecar = artifact_dir / "big.onnx.data"


class BigLinear(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(OUT_FEATURES, IN_FEATURES))

    def forward(self, x):
        return F.linear(x, self.weight)


process = psutil.Process()
model = BigLinear()
with torch.no_grad():
    model.weight.fill_(0.01)
model.eval()
example = torch.randn(1, IN_FEATURES)

gc.collect()
baseline = process.memory_info().rss
peak = baseline
stop = threading.Event()


def _sample():
    global peak
    while not stop.wait(0.005):
        peak = max(peak, process.memory_info().rss)


sampler = threading.Thread(target=_sample, daemon=True)
start = time.time()
sampler.start()
try:
    # Explicit False must keep the native protobuf failure rather than truncate.
    native_error = None
    try:
        export_onnx(
            model, example, output_path=artifact, external_data=False, verify_ort=False
        )
        raise AssertionError("export of a >2 GiB proto without external data succeeded")
    except EncodeError as exc:
        native_error = {"type": type(exc).__name__, "message": str(exc)}
    gc.collect()

    proto, report = export_onnx(model, example, output_path=artifact, verify_ort=True)
    elapsed = time.time() - start
finally:
    stop.set()
    sampler.join()
peak = max(peak, process.memory_info().rss)

onnx.checker.check_model(str(artifact))
shallow = onnx.load(str(artifact), load_external_data=False)
external = []
for tensor in shallow.graph.initializer:
    info = {entry.key: entry.value for entry in tensor.external_data}
    external.append(
        {
            "name": tensor.name,
            "data_location": int(tensor.data_location),
            "has_raw_data": tensor.HasField("raw_data"),
            "offset": int(info.get("offset", -1)),
            "length": int(info.get("length", -1)),
            "location": info.get("location"),
        }
    )

session = ort.InferenceSession(str(artifact), providers=["CPUExecutionProvider"])
feed = {session.get_inputs()[0].name: example.numpy()}
ort_out = session.run(None, feed)[0]
with torch.no_grad():
    torch_out = model(example).numpy()

print(
    json.dumps(
        {
            "markat_file": markat.__file__,
            "native_error": native_error,
            "sidecar_name": None if report.external_data_path is None else report.external_data_path.name,
            "onnx_bytes": artifact.stat().st_size,
            "sidecar_bytes": sidecar.stat().st_size if sidecar.exists() else 0,
            "report_bytes": report.model_size_bytes,
            "checker": report.onnx_checker_passed,
            "external_initializers": external,
            "max_abs": float(np.max(np.abs(ort_out - torch_out))),
            "cosine": float(report.ort_fidelity.cosine_similarity),
            "sqnr_db": float(report.ort_fidelity.sqnr_db),
            "elapsed_s": elapsed,
            "baseline_gb": baseline / 2**30,
            "peak_gb": peak / 2**30,
        }
    )
)
"""


def test_export_over_two_gigabytes_writes_external_sidecar(tmp_path: Path) -> None:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(_REPO_ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTHONHASHSEED"] = "0"
    script = _BIG_PROBE.replace("__OUT_FEATURES__", str(_BIG_OUT_FEATURES)).replace(
        "__IN_FEATURES__", str(_BIG_IN_FEATURES)
    )
    completed = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)],
        cwd=_REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
    )
    assert completed.returncode == 0, completed.stderr
    result = json.loads(completed.stdout.strip().splitlines()[-1])

    assert str(Path(result["markat_file"]).resolve()).startswith(
        str(_REPO_ROOT.resolve())
    ), result["markat_file"]

    # The inlined attempt fails with the native protobuf error, not a truncation.
    assert result["native_error"] is not None
    assert result["native_error"]["type"] == "EncodeError"
    message = result["native_error"]["message"].lower()
    assert "serialize" in message or "2gb" in message or "too large" in message

    artifact = tmp_path / "big.onnx"
    sidecar = tmp_path / "big.onnx.data"
    assert sidecar.exists()
    assert result["sidecar_name"] == sidecar.name
    assert sidecar.stat().st_size == _BIG_WEIGHT_BYTES
    assert sidecar.stat().st_size > 2 * 1024**3
    assert artifact.stat().st_size < 1024 * 1024  # graph only, weights live in the sidecar
    assert result["report_bytes"] == artifact.stat().st_size + sidecar.stat().st_size
    assert result["checker"] is True

    external = result["external_initializers"]
    assert len(external) == 1
    assert external[0]["data_location"] == onnx.TensorProto.EXTERNAL
    assert external[0]["has_raw_data"] is False
    assert external[0]["location"] == sidecar.name
    assert external[0]["offset"] == 0
    assert external[0]["length"] == _BIG_WEIGHT_BYTES

    # ONNX Runtime runs the artifact that was written, and matches PyTorch.
    # A 2.05 GiB reduction accumulates float32 rounding differently in each
    # kernel, so this pins the absolute error; cosine is a looser cross-check.
    assert result["max_abs"] < 1e-5
    assert result["cosine"] > 0.999
    assert result["sqnr_db"] > 40.0

    # Environment guard: the export must stay inside a CI-sized memory budget
    # and must not serialize a second in-memory copy of the weights. Elapsed
    # time is recorded in the report ("elapsed_s") but never asserted (MKT-217).
    assert result["peak_gb"] < 12.0
