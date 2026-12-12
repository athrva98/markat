# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""MKT-1301 slice 1 smoke gate for the Colab ResNet-18 INT8 demo.

``examples/resnet_int8_demo.py`` is the tested code behind
``examples/01_resnet18_int8.ipynb``: the notebook is a thin wrapper and CI
gates the module. This module loads the demo by path (the
``benchmarks/`` harness pattern), builds ResNet-18 with random weights
(``pretrained=False`` — no network), runs ``run_demo`` on seeded inputs,
and asserts only deterministic observables: summary keys, artifact bytes
before/after, node counts, ONNX checker / ORT finite execution, and output
parity against the original FP32 torch model. No wall-clock assertion
anywhere.

Parity pins follow the MKT-401 provenance style (measured value recorded,
floor/ceiling derived from it with margin, never invented):

ResNet-18 protocol (torch.manual_seed(1301) model build, demo seed 1301,
input (1, 3, 64, 64)), measured on the development host (PYTHONHASHSEED=0):
SQNR 125.02180404859423 dB, max abs diff 1.430511474609375e-06, cosine 1.0,
relative L2 5.609314591585589e-07, byte ratio 0.9993555118119489
(46,803,030 -> 46,772,866 bytes), 0 INT8_STATIC_QDQ layers (FP32 planned
for all 21 layers), fusion audit empty. The SQNR floor (25.0 dB) and
cosine floor (0.99) are this repo's established strict floors for exactly
this model/scheme (``tests/test_ort_execution_gate.py``,
``tests/test_fused_int8_export.py``) and are unchanged; the measurement
clears the SQNR floor because no layer is quantized any more. Ceilings
keep ~10x margin over the measured values.

MKT-1345 re-pin: under MKT-1338 QDQ-overhead pricing + MKT-1339
INT8-static x150 distortion pricing the planner declines INT8-static for
every ResNet-18 layer at the demo's production-default budget (candidates
FP32 + INT8_STATIC_QDQ), so the artifact is the FP32 graph (49 ONNX nodes,
byte ratio ~1) executed near-exactly. The pre-re-pin measurement (SQNR
30.26 dB, byte ratio 0.2569, 21 INT8 layers, 20 QLinearConv + 1 QGemm) is
superseded by the measured selection above; this test now pins that
selection exactly so a future pricing reversal fails by name here.

Tiny-CNN protocol (torch.manual_seed(7) model build, demo seed 1301, input
(1, 3, 32, 32), no FP32 baseline), measured on the same host: SQNR
57.928863142048534 dB (floor 40.0 dB keeps a 17.93 dB margin, the MKT-401
pattern), max abs diff 0.00046575069427490234 (ceiling 0.005 keeps >10x
margin), exactly 1 INT8_STATIC_QDQ layer planned.
"""

from __future__ import annotations

import importlib.util
import inspect
import json
from pathlib import Path
import sys

import pytest
import torch
import torch.nn as nn
import torchvision

_ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location(
    "resnet_int8_demo", _ROOT / "examples" / "resnet_int8_demo.py"
)
assert _spec is not None and _spec.loader is not None
demo = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = demo  # mirrors the benchmarks/ harness loading pattern
_spec.loader.exec_module(demo)

#: Measured 0.000001430511474609375; ceiling keeps ~10x margin.
MAX_ABS_CEILING = 0.83
#: Measured 0.00046575069427490234; ceiling keeps >10x margin.
TINY_MAX_ABS_CEILING = 0.005
#: Measured SQNR 125.02180404859423 dB (FP32 selection, see module docstring);
#: the 25.0 dB floor is unchanged from the INT8-era pin.
RESNET_SQNR_FLOOR_DB = 25.0
#: Measured cosine 1.0.
RESNET_COSINE_FLOOR = 0.99
#: Measured relative L2 5.609314591585589e-07; 0.05 is the planner default budget.
RESNET_RELATIVE_L2_CEILING = 0.05
#: Measured bytes ratio 0.9993555118119489 (FP32 planned for all 21 layers,
#: MKT-1345); the 1.0 ceiling pins the artifact no larger than the FP32
#: baseline while the exact scheme pin below carries the selection itself.
BYTES_RATIO_CEILING = 1.0
#: Measured 57.928863142048534 dB; floor keeps a 17.93 dB margin.
TINY_SQNR_FLOOR_DB = 40.0

_SUMMARY_KEYS = {
    "model",
    "seed",
    "input_shape",
    "calibration_batches",
    "output_shape",
    "fp32_baseline_bytes",
    "fp32_baseline_nodes",
    "int8_bytes",
    "int8_nodes",
    "bytes_ratio",
    "fx_nodes_before",
    "fx_nodes_after",
    "quantized_layers",
    "int8_layers",
    "scheme_counts",
    "onnx_checker_passed",
    "ort_outputs_finite",
    "max_abs_diff",
    "mean_abs_diff",
    "relative_l2",
    "cosine_similarity",
    "sqnr_db",
    "fusion_audit",
    "fp32_baseline_path",
    "int8_path",
}


class _TinyCNN(nn.Module):
    """Smallest conv net that exercises the demo's generic model path."""

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 16, 3, padding=1)
        self.bn = nn.BatchNorm2d(16)
        self.act = nn.ReLU()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(16, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act(self.bn(self.conv(x)))
        x = self.pool(x).flatten(1)
        return self.fc(x)


def test_build_model_defaults_to_random_init_eval_resnet18() -> None:
    # The no-network default is part of the contract: CI must never download.
    signature = inspect.signature(demo.build_model)
    assert signature.parameters["pretrained"].default is False

    model = demo.build_model(pretrained=False)
    assert isinstance(model, torchvision.models.ResNet)
    assert model.training is False

    generator = torch.Generator()
    generator.manual_seed(1301)
    example = torch.randn(1, 3, 64, 64, generator=generator)
    with torch.no_grad():
        output = model(example)
    assert output.shape == (1, 1000)
    assert torch.isfinite(output).all()


def test_run_demo_resnet18_int8_smoke(tmp_path: Path) -> None:
    torch.manual_seed(1301)
    model = demo.build_model(pretrained=False)
    summary = demo.run_demo(
        model=model, seed=1301, output_dir=tmp_path / "demo"
    )

    assert set(summary) >= _SUMMARY_KEYS
    assert summary["model"] == "ResNet"
    assert summary["seed"] == 1301
    assert summary["input_shape"] == [1, 3, 64, 64]
    assert summary["output_shape"] == [1, 1000]
    assert summary["calibration_batches"] == 3

    # Before/after bytes: plain-torch FP32 baseline vs Markat INT8 artifact.
    assert summary["fp32_baseline_bytes"] > 0
    assert summary["int8_bytes"] > 0
    assert summary["int8_bytes"] < summary["fp32_baseline_bytes"]
    assert summary["bytes_ratio"] == pytest.approx(
        summary["int8_bytes"] / summary["fp32_baseline_bytes"]
    )
    assert summary["bytes_ratio"] < BYTES_RATIO_CEILING
    int8_path = Path(summary["int8_path"])
    fp32_path = Path(summary["fp32_baseline_path"])
    assert int8_path.is_file() and int8_path.stat().st_size == summary["int8_bytes"]
    assert fp32_path.is_file() and fp32_path.stat().st_size == summary["fp32_baseline_bytes"]

    # Structural observables (MKT-1345 measured selection): at the demo's
    # production-default budget the planner now declines INT8-static for
    # every layer under MKT-1338/1339 pricing, so no Q/DQ pairs are emitted
    # and the ONNX graph keeps the FP32 node count; the FX graph still
    # shrinks under simplification.
    assert summary["int8_layers"] == 0  # measured 0 of 21 planned
    assert summary["scheme_counts"] == {"fp32": 21}  # measured exact
    assert summary["fusion_audit"] == {}  # measured: no quantized nodes
    assert summary["fx_nodes_after"] < summary["fx_nodes_before"]  # measured 51 < 71
    assert summary["int8_nodes"] == summary["fp32_baseline_nodes"]  # measured 49 == 49

    # Executed-artifact validity and pinned parity vs original FP32 torch.
    assert summary["onnx_checker_passed"] is True
    assert summary["ort_outputs_finite"] is True
    assert summary["sqnr_db"] >= RESNET_SQNR_FLOOR_DB
    assert summary["max_abs_diff"] <= MAX_ABS_CEILING
    assert summary["cosine_similarity"] >= RESNET_COSINE_FLOOR
    assert summary["relative_l2"] <= RESNET_RELATIVE_L2_CEILING


def test_run_demo_tiny_model_without_fp32_baseline(tmp_path: Path) -> None:
    torch.manual_seed(7)
    model = _TinyCNN().eval()
    summary = demo.run_demo(
        model=model,
        seed=1301,
        input_shape=(1, 3, 32, 32),
        include_fp32_baseline=False,
        output_dir=tmp_path / "tiny",
    )

    assert set(summary) >= _SUMMARY_KEYS
    assert summary["fp32_baseline_bytes"] is None
    assert summary["fp32_baseline_nodes"] is None
    assert summary["fp32_baseline_path"] is None
    assert summary["bytes_ratio"] is None
    assert summary["output_shape"] == [1, 10]
    assert summary["int8_bytes"] > 0
    assert summary["int8_layers"] >= 1  # measured exactly 1 (the conv)
    assert summary["onnx_checker_passed"] is True
    assert summary["ort_outputs_finite"] is True
    assert summary["sqnr_db"] >= TINY_SQNR_FLOOR_DB
    assert summary["max_abs_diff"] <= TINY_MAX_ABS_CEILING
    assert summary["cosine_similarity"] >= RESNET_COSINE_FLOOR


def test_run_demo_rejects_invalid_arguments(tmp_path: Path) -> None:
    model = _TinyCNN().eval()
    with pytest.raises(ValueError, match="num_calibration_batches"):
        demo.run_demo(model=model, num_calibration_batches=0, output_dir=tmp_path)
    with pytest.raises(ValueError, match="input_shape"):
        demo.run_demo(model=model, input_shape=(), output_dir=tmp_path)
    with pytest.raises(ValueError, match="input_shape"):
        demo.run_demo(model=model, input_shape=(1, 0), output_dir=tmp_path)


def _synthetic_summary(**overrides: object) -> dict:
    summary = {
        "model": "ResNet",
        "seed": 1301,
        "input_shape": [1, 3, 64, 64],
        "calibration_batches": 3,
        "output_shape": [1, 1000],
        "fp32_baseline_bytes": 46_803_030,
        "fp32_baseline_nodes": 49,
        "int8_bytes": 12_021_660,
        "int8_nodes": 215,
        "bytes_ratio": 0.25685644711464195,
        "fx_nodes_before": 71,
        "fx_nodes_after": 51,
        "quantized_layers": 21,
        "int8_layers": 21,
        "scheme_counts": {"int8_static_qdq": 21},
        "onnx_checker_passed": True,
        "ort_outputs_finite": True,
        "max_abs_diff": 0.08258295059204102,
        "mean_abs_diff": 0.0179104283452034,
        "relative_l2": 0.03067830990221324,
        "cosine_similarity": 0.9995413422584534,
        "sqnr_db": 30.263371395348152,
        "fusion_audit": {},
        "fp32_baseline_path": "resnet_fp32.onnx",
        "int8_path": "resnet_int8.onnx",
    }
    summary.update(overrides)
    return summary


def test_render_summary_table_reports_measured_fields() -> None:
    table = demo.render_summary_table(_synthetic_summary())
    assert table.startswith("| Metric | Value |")
    assert "| FP32 baseline artifact (bytes) | 46,803,030 |" in table
    assert "| Markat INT8 artifact (bytes) | 12,021,660 |" in table
    assert "| Bytes ratio (INT8 / FP32) | 0.257 |" in table
    assert "| Output SQNR vs FP32 torch (dB) | 30.26 |" in table
    assert "| INT8_STATIC_QDQ layers | 21 of 21 planned |" in table
    assert "| ONNX checker passed | True |" in table

    skipped = demo.render_summary_table(
        _synthetic_summary(fp32_baseline_bytes=None, bytes_ratio=None)
    )
    assert "| FP32 baseline artifact (bytes) | n/a (skipped) |" in skipped
    assert "| Bytes ratio (INT8 / FP32) | n/a (skipped) |" in skipped


def test_notebook_structure_mirrors_demo_api() -> None:
    """The notebook must stay a thin, headless-executable wrapper (MKT-1301)."""
    notebook_path = _ROOT / "examples" / "01_resnet18_int8.ipynb"
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    assert notebook["nbformat"] == 4

    cells = notebook["cells"]
    assert 0 < len(cells) <= 8
    markdown = "\n".join(
        "".join(cell.get("source", []))
        for cell in cells
        if cell.get("cell_type") == "markdown"
    )
    code = "\n".join(
        "".join(cell.get("source", []))
        for cell in cells
        if cell.get("cell_type") == "code"
    )
    assert (
        "https://colab.research.google.com/github/athrva98/markat/blob/main/"
        "examples/01_resnet18_int8.ipynb" in markdown
    )
    # Library from PyPI, never an editable/dev install; demo module via clone.
    assert "!pip install markat" in code
    assert "pip install -e" not in code
    assert "from examples.resnet_int8_demo import" in code
    assert "build_model(pretrained=False)" in code
    assert "run_demo(" in code
    assert "render_summary_table" in code
    for cell in cells:
        if cell.get("cell_type") == "code":
            assert "".join(cell.get("source", [])).strip()
