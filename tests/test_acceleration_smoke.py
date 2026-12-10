# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""MKT-401 slice 1 smoke gate for the acceleration measurement harness.

One small corpus fixture (``vision_resnet_like``) runs the full measurement
protocol from ``benchmarks/acceleration_report.py`` -- baseline FP32 export,
Markat INT8_STATIC_QDQ simplify + verified export, ONNX Runtime CPU
execution -- and asserts only deterministic invariants: the ONNX checker
passed, INT8 was actually planned (non-vacuity), the node/byte counts are
populated, and the executed artifact's SQNR against the FP32 reference
clears a floor pinned from the measured value with wide margin (measured
58.69 dB on the development host; floor 40.0 dB). The speedup is recorded
into the bench record and never gated on: no assertion in this module reads
a clock, and a ratio of recorded medians is checked only for being a finite
positive number (a property of the recording, not of the machine's speed).
"""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
import sys

import pytest
import torch

_ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location(
    "acceleration_report", _ROOT / "benchmarks" / "acceleration_report.py"
)
assert _spec is not None and _spec.loader is not None
accel = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = accel  # dataclasses resolve their module via sys.modules
_spec.loader.exec_module(accel)

#: Measured SQNR for vision_resnet_like under this harness was 58.69 dB
#: (development host, both e-graph engines share the planning path);
#: the floor keeps an >18 dB margin for host/BLAS variation.
SQNR_FLOOR_DB = 40.0


def test_sqnr_record_known_values() -> None:
    reference = torch.tensor([1.0, -1.0, 2.0])
    candidate = torch.tensor([1.1, -1.0, 2.0])  # noise power 0.01, signal power 6
    record = accel._sqnr_record(reference, candidate)
    assert record["sqnr_db"] == pytest.approx(27.7815, abs=1e-3)
    assert record["sqnr_exact_match"] is False
    assert record["sqnr_zero_reference"] is False


def test_sqnr_record_exact_and_zero_reference() -> None:
    reference = torch.tensor([1.0, -1.0, 2.0])
    exact = accel._sqnr_record(reference, reference.clone())
    assert exact == {"sqnr_db": None, "sqnr_exact_match": True, "sqnr_zero_reference": False}

    zero = torch.zeros(3)
    degenerate = accel._sqnr_record(zero, zero.clone())
    assert degenerate == {"sqnr_db": None, "sqnr_exact_match": True, "sqnr_zero_reference": True}

    against_zero = accel._sqnr_record(zero, reference)
    assert against_zero["sqnr_db"] is None
    assert against_zero["sqnr_exact_match"] is False
    assert against_zero["sqnr_zero_reference"] is True


def test_primary_output_selection_and_rejection() -> None:
    tensor = torch.tensor([1.0])
    assert accel._primary(tensor) is tensor
    assert accel._primary((tensor, torch.tensor([2.0]))) is tensor
    with pytest.raises(ValueError, match="tensor output"):
        accel._primary((1, 2))
    with pytest.raises(ValueError, match="tensor output"):
        accel._primary(3.5)


def test_resolve_fixtures_defaults_dedupes_and_rejects_unknown() -> None:
    defaults = accel.resolve_fixtures(None)
    assert [fixture.name for fixture in defaults] == list(accel.DEFAULT_FIXTURE_NAMES)
    assert {fixture.name for fixture in defaults} >= {
        "resnet18",
        "convnext_tiny",
        "vit_b_32",
        "vision_resnet_like",
        "attention_vit_mha_stack",
        "optimization_smoothquant_outlier",
        "mixer_shared_qkv_dag",
    }

    selected = accel.resolve_fixtures(["vision_resnet_like", "vision_resnet_like", "resnet18"])
    assert [fixture.name for fixture in selected] == ["vision_resnet_like", "resnet18"]

    with pytest.raises(ValueError, match="unknown acceleration fixture"):
        accel.resolve_fixtures(["no_such_fixture"])


def test_report_cli_rejects_too_few_timed_iters() -> None:
    with pytest.raises(SystemExit) as excinfo:
        accel.main(["--iters", "5"])
    assert excinfo.value.code != 0


def test_render_markdown_from_synthetic_record() -> None:
    entry = {
        "fixture": "synthetic_zero_head",
        "kind": "torchvision",
        "input_shapes": [[1, 3, 8, 8]],
        "baseline_ms": 1.25,
        "markat_ms": 0.5,
        "speedup_ratio": 2.5,
        "sqnr_db": None,
        "sqnr_exact_match": True,
        "sqnr_zero_reference": True,
        "baseline_bytes": 1000,
        "markat_bytes": 500,
        "bytes_ratio": 0.5,
        "baseline_nodes": 10,
        "markat_nodes": 20,
    }
    markdown = accel.render_markdown(accel.build_payload([entry]))
    assert "| synthetic_zero_head | torchvision | 1x3x8x8 | 1.250 | 0.500 | 2.50x |" in markdown
    assert "n/a (see notes)" in markdown
    assert "`synthetic_zero_head`" in markdown
    assert "all zeros" in markdown


def test_measure_fixture_rejects_invalid_protocol_counts(tmp_path) -> None:
    fixture = accel.fixture_registry()["vision_resnet_like"]
    with pytest.raises(ValueError, match="warmup"):
        accel.measure_fixture(fixture, tmp_path, warmup=-1)
    with pytest.raises(ValueError, match="iters"):
        accel.measure_fixture(fixture, tmp_path, iters=0)
    with pytest.raises(ValueError, match="repeats"):
        accel.measure_fixture(fixture, tmp_path, repeats=0)


def test_acceleration_smoke_vision_resnet_like_end_to_end(tmp_path) -> None:
    fixture = accel.fixture_registry()["vision_resnet_like"]
    entry = accel.measure_fixture(fixture, tmp_path / "work", warmup=2, iters=5, repeats=1)

    assert entry["fixture"] == "vision_resnet_like"
    assert entry["kind"] == "corpus"
    assert entry["output_shape"] == [2, 10]
    assert entry["onnx_checker_passed"] is True
    # Non-vacuity: INT8_STATIC_QDQ planning actually assigned layers and the
    # exported graph carries Q/DQ nodes.
    assert entry["scheme_multiset"].get("int8_static_qdq", 0) > 0
    assert entry["quantize_nodes"] > 0
    assert entry["dequantize_nodes"] > 0
    assert entry["sqnr_db"] is not None
    assert entry["sqnr_db"] >= SQNR_FLOOR_DB
    assert entry["sqnr_exact_match"] is False
    assert entry["baseline_bytes"] > 0
    assert entry["markat_bytes"] > 0
    assert entry["baseline_nodes"] > 0
    assert entry["markat_nodes"] > 0
    assert entry["warmup_iters"] == 2
    assert entry["timed_iters"] == 5
    assert entry["benchmark_repeats"] == 1
    assert len(entry["baseline_ms_rounds"]) == 1
    assert len(entry["markat_ms_rounds"]) == 1
    # Recorded, never gated: the ratio must be a finite positive recording.
    assert entry["speedup_ratio"] is not None
    assert entry["speedup_ratio"] > 0
    assert math.isfinite(entry["speedup_ratio"])
    assert entry["baseline_ms"] > 0
    assert entry["markat_ms"] > 0

    record_path = accel.write_record([entry], tmp_path / "records")
    assert record_path.name.startswith("acceleration-")
    payload = json.loads(record_path.read_text(encoding="utf-8"))
    assert payload["schema"] == "markat.acceleration/1"
    assert payload["ticket"] == "MKT-401"
    assert payload["entries"] == [entry]
    provenance = payload["provenance"]
    assert provenance["hostname"]
    assert provenance["cpu_count"] >= 1
    assert provenance["torch_threads"] >= 1
    assert provenance["torch"]
    assert provenance["onnxruntime"]
    assert provenance["markat"]
    assert provenance["engine"] in {"rust", "python"}
    assert entry["intra_op_threads"] == provenance["torch_threads"]
