# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""MKT-1301 slice 2 smoke gate for the small-ViT AWQ/GPTQ Colab demo.

``examples/vit_demo.py`` is the tested code behind
``examples/02_vit_awq_gptq.ipynb``: the notebook is a thin wrapper and CI
gates the module. This module loads the demo by path (the ``benchmarks/``
harness pattern), builds a small randomly initialized ViT (no pretrained
weights, no network), runs ``run_demo`` on seeded inputs under the three
demo configurations (INT8_STATIC_QDQ baseline, +AWQ
``enable_awq_scaling``, +GPTQ ``enable_gptq``), and asserts only
deterministic observables: summary keys, artifact bytes, scheme and
AWQ/GPTQ event counts from the simplification report, ONNX checker / ORT
finite execution, and output parity against the original FP32 torch
model captured before simplification. No wall-clock assertion anywhere.

Pins follow the MKT-401 provenance style (measured value recorded,
floor/ceiling derived from it with margin, never invented):

Smoke protocol (torch.manual_seed(1301) build of embed_dim=96, depth=2,
num_heads=4, image_size=32, patch_size=8, num_classes=10 -> mlp_dim=384,
245,098 params; demo seed 1301; input (1, 3, 32, 32); 3 calibration
batches), measured on the development host (PYTHONHASHSEED=0):

- FP32 baseline (plain torch.onnx): 1,090,227 bytes measured today
  (pin band 1,090,767 +/-10%), 94 nodes.
- base: 615,533 bytes (ratio 0.5645915942276242), SQNR
  35.40666182367087 dB, max abs diff 0.014353007078170776, cosine
  0.9999125599861145, relative L2 0.01696941648542805, 7/14 INT8 layers
  (7 FP32), FX nodes 35 -> 31, ONNX nodes 145, fusion 7 QGemm,
  AWQ events 0, GPTQ events 0.
- awq: 603,737 bytes (ratio 0.5537718291695216), SQNR
  28.921300300016295 dB, max abs diff 0.03499738872051239, cosine
  0.9993595480918884, relative L2 0.03580428331575106, 8/14 INT8 layers
  (6 FP32), ONNX nodes 154, fusion 8 QGemm, AWQ events 1 (3 groups:
  blocks.0.ln2, blocks.1.ln2, norm; 6 target nodes), GPTQ events 0.
- gptq: 587,246 bytes (ratio 0.5386456215081813), SQNR
  33.74043947077755 dB, max abs diff 0.021836280822753906, cosine
  0.9998277425765991, relative L2 0.02055786578892053, 9/14 INT8 layers
  (5 FP32), ONNX nodes 163, fusion 9 QGemm, GPTQ events 1 on 9 layers
  (every selected INT8 layer), AWQ events 0.

MKT-1345 re-pin: under MKT-1338 QDQ-overhead pricing + MKT-1339
INT8-static x150 distortion pricing the planner now leaves roughly half
the layers FP32 in every variant (measured INT8 counts 7 base / 8 awq /
9 gptq, previously 14/14/14), so artifacts grew (507,725 -> 615,533 base)
while base/gptq fidelity improved; the awq variant's SQNR (28.92 dB) sits
below its pre-re-pin 29.58 dB because AWQ scaling re-plans a different
8-layer INT8 set, still above the unchanged floor.

The SQNR floor (25.0 dB) and cosine floor (0.99) are this repo's
established strict floors for static INT8 (``tests/test_examples_smoke.py``,
``tests/test_ort_execution_gate.py``) and are unchanged; the thinnest
measured margin above the floor is 3.92 dB (awq). The relative-L2 ceiling
(0.05) is the planner's default budget
(``QuantizationConfig.max_relative_l2_error``); the max-abs ceiling keeps
10x margin over the largest measured value (0.0350), and the byte-ratio
ceiling (0.6, unchanged) keeps ~6% margin over the largest measured
ratio (0.5646). Per-config byte bands keep +/-10% around the measured
sizes. This smoke sizing was chosen on measured
grounds during development: an embed-32 probe's INT8 artifact was
*larger* than its FP32 baseline (QDQ overhead dominates ~27k params),
and an embed-64/depth-2 probe's baseline SQNR (25.94 dB) cleared the
25.0 dB floor by less than 1 dB — both too fragile to pin.

Degradation path (v0.4.1 compatibility): markat 0.4.1 predates the
AWQ/GPTQ flags, so on that release the AWQ/GPTQ variant configs raise
``TypeError`` at construction. The simulated-old-markat test below
reproduces exactly that (monkeypatched
``QuantizationConfig`` rejecting the opt-in kwargs) and pins: the
baseline still measures under the same bands/floors above, the
rejected variants are recorded ``status="unavailable"`` with the
reason in ``note`` and ``None`` measurements (never zeros), no
exception escapes ``run_demo``, and the rendered table shows explicit
unavailable rows plus reason footnotes.
"""

from __future__ import annotations

import importlib.util
import inspect
import json
from pathlib import Path
import sys

import pytest
import torch

from markat.config import QuantScheme, QuantizationConfig

_ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location(
    "vit_demo", _ROOT / "examples" / "vit_demo.py"
)
assert _spec is not None and _spec.loader is not None
demo = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = demo  # mirrors the benchmarks/ harness loading pattern
_spec.loader.exec_module(demo)

#: CI smoke sizing (see module docstring for the measured rationale).
_SMOKE_KWARGS = {
    "embed_dim": 96,
    "depth": 2,
    "num_heads": 4,
    "image_size": 32,
    "patch_size": 8,
    "num_classes": 10,
}
#: Measured 0.03499738872051239 (awq, the largest); ceiling keeps 10x margin.
MAX_ABS_CEILING = 0.39
#: Measured thinnest margin: awq SQNR 28.921300300016295 dB clears this by 3.92 dB.
SQNR_FLOOR_DB = 25.0
#: Measured minimum cosine 0.9993595480918884 (awq).
COSINE_FLOOR = 0.99
#: Planner default budget; measured maximum relative L2 is 0.03580428331575106 (awq).
RELATIVE_L2_CEILING = 0.05
#: Measured maximum bytes ratio 0.5645915942276242 (base); ceiling unchanged.
BYTES_RATIO_CEILING = 0.6
#: Measured artifact bytes per variant (MKT-1345); pins keep a +/-10% band.
MEASURED_BYTES = {"base": 615_533, "awq": 603_737, "gptq": 587_246}
#: Measured INT8_STATIC_QDQ layers per variant (MKT-1345; remainder FP32).
MEASURED_INT8_LAYERS = {"base": 7, "awq": 8, "gptq": 9}
#: Measured FP32 baseline artifact bytes (plain torch.onnx, opset 19).
MEASURED_FP32_BYTES = 1_090_767

_SUMMARY_KEYS = {
    "model",
    "seed",
    "model_config",
    "config_variants",
    "input_shape",
    "calibration_batches",
    "output_shape",
    "fp32_baseline_bytes",
    "fp32_baseline_nodes",
    "fp32_baseline_path",
    "configs",
}

_CONFIG_KEYS = {
    "name",
    "label",
    "status",
    "note",
    "artifact_bytes",
    "onnx_nodes",
    "bytes_ratio_vs_fp32",
    "fx_nodes_before",
    "fx_nodes_after",
    "quantized_layers",
    "int8_layers",
    "scheme_counts",
    "awq_events",
    "awq_target_nodes",
    "awq_description",
    "gptq_events",
    "gptq_layers",
    "gptq_description",
    "onnx_checker_passed",
    "ort_outputs_finite",
    "max_abs_diff",
    "mean_abs_diff",
    "relative_l2",
    "cosine_similarity",
    "sqnr_db",
    "fusion_audit",
    "artifact_path",
}


def _smoke_model() -> demo.TinyViT:
    torch.manual_seed(1301)
    return demo.build_model(**_SMOKE_KWARGS)


def test_build_model_defaults_to_random_init_eval_tinyvit() -> None:
    # The no-pretrained-weights default is part of the contract: there is
    # no checkpoint to download, and CI must never touch the network.
    signature = inspect.signature(demo.build_model)
    assert signature.parameters["embed_dim"].default == demo.DEFAULT_EMBED_DIM == 96
    assert signature.parameters["depth"].default == demo.DEFAULT_DEPTH == 3
    assert signature.parameters["num_heads"].default == demo.DEFAULT_NUM_HEADS == 4
    assert signature.parameters["image_size"].default == demo.DEFAULT_IMAGE_SIZE == 32
    assert signature.parameters["patch_size"].default == demo.DEFAULT_PATCH_SIZE == 8
    assert signature.parameters["num_classes"].default == demo.DEFAULT_NUM_CLASSES == 10

    torch.manual_seed(1301)
    model = demo.build_model()
    assert isinstance(model, demo.TinyViT)
    assert model.training is False
    assert (model.embed_dim, model.depth, model.image_size) == (96, 3, 32)
    assert model.mlp_dim == 384  # 4 * embed_dim default

    generator = torch.Generator()
    generator.manual_seed(1301)
    example = torch.randn(1, 3, 32, 32, generator=generator)
    with torch.no_grad():
        output = model(example)
    assert output.shape == (1, 10)
    assert torch.isfinite(output).all()


def test_build_model_rejects_invalid_sizes() -> None:
    with pytest.raises(ValueError, match="divisible"):
        demo.build_model(embed_dim=30, num_heads=4)
    with pytest.raises(ValueError, match="divisible"):
        demo.build_model(image_size=30, patch_size=8)
    with pytest.raises(ValueError, match="depth"):
        demo.build_model(depth=0)
    with pytest.raises(ValueError, match="embed_dim"):
        demo.build_model(embed_dim=True)
    with pytest.raises(ValueError, match="num_classes"):
        demo.build_model(num_classes=-1)


def test_build_simplification_config_flags_are_opt_in_only() -> None:
    # The public opt-ins default off in the library itself (MKT-302/303);
    # the demo variants flip exactly one flag each and nothing else.
    assert QuantizationConfig().enable_awq_scaling is False
    assert QuantizationConfig().enable_gptq is False

    base = demo.build_simplification_config("base").quantization
    assert base.enable_awq_scaling is False
    assert base.enable_gptq is False
    assert base.candidate_schemes == [QuantScheme.FP32, QuantScheme.INT8_STATIC_QDQ]

    awq = demo.build_simplification_config("awq").quantization
    assert awq.enable_awq_scaling is True
    assert awq.enable_gptq is False
    assert awq.candidate_schemes == base.candidate_schemes

    gptq = demo.build_simplification_config("gptq").quantization
    assert gptq.enable_awq_scaling is False
    assert gptq.enable_gptq is True
    assert gptq.candidate_schemes == base.candidate_schemes

    with pytest.raises(ValueError, match="unknown config variant"):
        demo.build_simplification_config("int4")


def test_run_demo_tiny_vit_three_configs_smoke(tmp_path: Path) -> None:
    summary = demo.run_demo(
        model=_smoke_model(), seed=1301, output_dir=tmp_path / "demo"
    )

    assert set(summary) >= _SUMMARY_KEYS
    assert summary["model"] == "TinyViT"
    assert summary["seed"] == 1301
    assert summary["model_config"] == {**_SMOKE_KWARGS, "mlp_dim": 384}
    assert summary["input_shape"] == [1, 3, 32, 32]
    assert summary["output_shape"] == [1, 10]
    assert summary["calibration_batches"] == 3
    assert list(summary["configs"]) == ["base", "awq", "gptq"]
    assert summary["config_variants"] == ["base", "awq", "gptq"]

    # Before/after bytes: plain-torch FP32 baseline vs each Markat artifact.
    assert 0.9 * MEASURED_FP32_BYTES <= summary["fp32_baseline_bytes"] <= 1.1 * MEASURED_FP32_BYTES
    assert summary["fp32_baseline_nodes"] == 94  # measured
    fp32_path = Path(summary["fp32_baseline_path"])
    assert fp32_path.is_file()
    assert fp32_path.stat().st_size == summary["fp32_baseline_bytes"]

    for variant, cfg in summary["configs"].items():
        assert set(cfg) >= _CONFIG_KEYS
        assert cfg["name"] == variant
        assert cfg["status"] == "ok"
        assert cfg["note"] is None

        measured = MEASURED_BYTES[variant]
        assert 0.9 * measured <= cfg["artifact_bytes"] <= 1.1 * measured
        assert cfg["artifact_bytes"] < summary["fp32_baseline_bytes"]
        assert cfg["bytes_ratio_vs_fp32"] == pytest.approx(
            cfg["artifact_bytes"] / summary["fp32_baseline_bytes"]
        )
        assert cfg["bytes_ratio_vs_fp32"] < BYTES_RATIO_CEILING
        artifact_path = Path(cfg["artifact_path"])
        assert artifact_path.is_file()
        assert artifact_path.stat().st_size == cfg["artifact_bytes"]

        # Structural observables (MKT-1345 measured selections): QDQ
        # planning happened in every configuration, but under MKT-1338/1339
        # pricing only part of the layer set still plans INT8 (the rest
        # FP32); the ONNX graph still grew Q/DQ pairs over FP32.
        assert cfg["int8_layers"] == MEASURED_INT8_LAYERS[variant]
        assert cfg["scheme_counts"]["int8_static_qdq"] == cfg["int8_layers"]
        assert cfg["scheme_counts"]["fp32"] == cfg["quantized_layers"] - cfg["int8_layers"]
        assert cfg["fusion_audit"]["qlinear_gemm"] == MEASURED_INT8_LAYERS[variant]
        assert cfg["fusion_audit"].get("qlinear_conv", 0) == 0  # measured: none
        assert cfg["fx_nodes_after"] < cfg["fx_nodes_before"]  # measured 31 < 35
        assert cfg["onnx_nodes"] > summary["fp32_baseline_nodes"]  # measured 145/154/163 > 94

        # Executed-artifact validity and pinned parity vs original FP32 torch
        # (reference captured pre-simplify; SQNR floors measured-then-margined).
        assert cfg["onnx_checker_passed"] is True
        assert cfg["ort_outputs_finite"] is True
        assert cfg["sqnr_db"] >= SQNR_FLOOR_DB
        assert cfg["max_abs_diff"] <= MAX_ABS_CEILING
        assert cfg["cosine_similarity"] >= COSINE_FLOOR
        assert cfg["relative_l2"] <= RELATIVE_L2_CEILING

    # Measured ordering (MKT-1345): the variants no longer share one INT8
    # grid — AWQ/GPTQ preprocessing re-plans a different INT8 layer count
    # per variant (7 base / 8 awq / 9 gptq), so artifact sizes order
    # strictly by INT8 count: gptq 587,246 < awq 603,737 < base 615,533.
    base_bytes = summary["configs"]["base"]["artifact_bytes"]
    awq_bytes = summary["configs"]["awq"]["artifact_bytes"]
    gptq_bytes = summary["configs"]["gptq"]["artifact_bytes"]
    assert gptq_bytes < awq_bytes < base_bytes

    # The opt-in searches actually fired — and only in their own config.
    configs = summary["configs"]
    assert configs["base"]["awq_events"] == 0
    assert configs["base"]["gptq_events"] == 0
    assert configs["awq"]["gptq_events"] == 0
    assert configs["gptq"]["awq_events"] == 0

    assert configs["awq"]["awq_events"] == 1  # measured: 1 event, 3 groups
    assert configs["awq"]["awq_target_nodes"] == 6  # measured
    assert configs["awq"]["awq_description"] is not None
    assert "3 group(s)" in configs["awq"]["awq_description"]

    assert configs["gptq"]["gptq_events"] == 1
    # Every selected INT8 layer carries a Hessian and was compensated
    # (measured: all 9 of the gptq variant's INT8 layers).
    assert configs["gptq"]["gptq_layers"] == configs["gptq"]["int8_layers"]
    assert configs["gptq"]["gptq_description"] is not None
    assert "act_order=off" in configs["gptq"]["gptq_description"]


class _OldQuantizationConfig(QuantizationConfig):
    """Simulated pre-AWQ/GPTQ ``QuantizationConfig`` (the markat 0.4.1 shape).

    Rejects the opt-in kwargs with the same ``TypeError`` a dataclass
    ``__init__`` raises for unexpected keywords on 0.4.1; every other
    construction delegates to the real class unchanged.
    """

    def __init__(self, *args: object, **kwargs: object) -> None:
        for flag in ("enable_awq_scaling", "enable_gptq"):
            if flag in kwargs:
                raise TypeError(
                    "QuantizationConfig.__init__() got an unexpected "
                    f"keyword argument '{flag}'"
                )
        super().__init__(*args, **kwargs)


def test_run_demo_degrades_unavailable_variants_on_old_markat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Seam: demo.build_simplification_config constructs demo.QuantizationConfig.
    monkeypatch.setattr(demo, "QuantizationConfig", _OldQuantizationConfig)

    # No exception escapes: run_demo completes with all three variants.
    summary = demo.run_demo(
        model=_smoke_model(), seed=1301, output_dir=tmp_path / "old_markat"
    )
    assert list(summary["configs"]) == ["base", "awq", "gptq"]

    # The baseline (long-standing APIs only) still fully measures.
    base = summary["configs"]["base"]
    assert set(base) >= _CONFIG_KEYS
    assert base["status"] == "ok"
    assert base["note"] is None
    assert 0.9 * MEASURED_BYTES["base"] <= base["artifact_bytes"] <= 1.1 * MEASURED_BYTES["base"]
    assert base["artifact_bytes"] < summary["fp32_baseline_bytes"]
    assert base["awq_events"] == 0  # measured on the available path
    assert base["gptq_events"] == 0
    assert base["onnx_checker_passed"] is True
    assert base["ort_outputs_finite"] is True
    assert base["sqnr_db"] >= SQNR_FLOOR_DB
    assert base["max_abs_diff"] <= MAX_ABS_CEILING
    assert base["cosine_similarity"] >= COSINE_FLOOR
    assert base["relative_l2"] <= RELATIVE_L2_CEILING
    base_path = Path(base["artifact_path"])
    assert base_path.is_file() and base_path.stat().st_size == base["artifact_bytes"]

    # Rejected variants: explicit unavailable record, reason attached,
    # and None measurements — never zeros masquerading as data.
    for variant, flag in (
        ("awq", "enable_awq_scaling"),
        ("gptq", "enable_gptq"),
    ):
        cfg = summary["configs"][variant]
        assert set(cfg) >= _CONFIG_KEYS
        assert cfg["status"] == "unavailable"
        assert flag in cfg["note"]
        assert "AWQ/GPTQ" in cfg["note"]
        assert "TypeError" in cfg["note"]
        assert flag in cfg["note"].split(";")[0]  # reason leads, error follows
        for field in (
            "artifact_bytes",
            "onnx_nodes",
            "bytes_ratio_vs_fp32",
            "quantized_layers",
            "int8_layers",
            "awq_events",
            "gptq_events",
            "gptq_layers",
            "onnx_checker_passed",
            "ort_outputs_finite",
            "max_abs_diff",
            "relative_l2",
            "cosine_similarity",
            "sqnr_db",
        ):
            assert cfg[field] is None, field
        assert cfg["artifact_path"] is None
        assert cfg["scheme_counts"] == {}

    # Rendering: unavailable rows are explicit (11 unavailable cells),
    # reasons appear as footnotes, and the measured base row is intact.
    table = demo.render_summary_table(summary)
    lines = table.splitlines()
    base_line = next(line for line in lines if line.startswith("| INT8_STATIC_QDQ (baseline)"))
    assert f"{base['artifact_bytes']:,}" in base_line
    for label, flag in (
        ("INT8_STATIC_QDQ + AWQ", "enable_awq_scaling"),
        ("INT8_STATIC_QDQ + GPTQ", "enable_gptq"),
    ):
        row = next(line for line in lines if line.startswith(f"| {label}"))
        assert row.count("unavailable") == 11
        assert f"- {label}: installed markat lacks {flag}" in table


def test_run_demo_rejects_invalid_arguments(tmp_path: Path) -> None:
    model = _smoke_model()
    with pytest.raises(ValueError, match="num_calibration_batches"):
        demo.run_demo(model=model, num_calibration_batches=0, output_dir=tmp_path)
    with pytest.raises(ValueError, match="input_shape"):
        demo.run_demo(model=model, input_shape=(), output_dir=tmp_path)
    with pytest.raises(ValueError, match="input_shape"):
        demo.run_demo(model=model, input_shape=(1, 4, 32, 32), output_dir=tmp_path)
    with pytest.raises(ValueError, match="image_size"):
        demo.run_demo(model=model, input_shape=(1, 3, 16, 16), output_dir=tmp_path)
    # The no-model path validates before building/simplifying anything.
    with pytest.raises(ValueError, match="num_calibration_batches"):
        demo.run_demo(num_calibration_batches=0, output_dir=tmp_path)


_LABELS = {
    "base": "INT8_STATIC_QDQ (baseline)",
    "awq": "INT8_STATIC_QDQ + AWQ",
    "gptq": "INT8_STATIC_QDQ + GPTQ",
}


def _synthetic_config(name: str, **overrides: object) -> dict:
    cfg = {
        "name": name,
        "label": _LABELS[name],
        "status": "ok",
        "note": None,
        "artifact_bytes": MEASURED_BYTES[name],
        "onnx_nodes": 204,
        "bytes_ratio_vs_fp32": MEASURED_BYTES[name] / MEASURED_FP32_BYTES,
        "fx_nodes_before": 35,
        "fx_nodes_after": 31,
        "quantized_layers": 14,
        "int8_layers": 14,
        "scheme_counts": {"int8_static_qdq": 14},
        "awq_events": 0,
        "awq_target_nodes": 0,
        "awq_description": None,
        "gptq_events": 0,
        "gptq_layers": 0,
        "gptq_description": None,
        "onnx_checker_passed": True,
        "ort_outputs_finite": True,
        "max_abs_diff": 0.0305899977684021,
        "mean_abs_diff": 0.012388484552502632,
        "relative_l2": 0.02956252522620229,
        "cosine_similarity": 0.9998413324356079,
        "sqnr_db": 30.585169426542713,
        "fusion_audit": {},
        "artifact_path": f"tinyvit_{name}.onnx",
    }
    cfg.update(overrides)
    return cfg


def _synthetic_summary(**cfg_overrides: dict) -> dict:
    return {
        "model": "TinyViT",
        "seed": 1301,
        "model_config": {**_SMOKE_KWARGS, "mlp_dim": 384},
        "config_variants": ["base", "awq", "gptq"],
        "input_shape": [1, 3, 32, 32],
        "calibration_batches": 3,
        "output_shape": [1, 10],
        "fp32_baseline_bytes": MEASURED_FP32_BYTES,
        "fp32_baseline_nodes": 94,
        "fp32_baseline_path": "tinyvit_fp32.onnx",
        "configs": {
            "base": _synthetic_config("base"),
            "awq": _synthetic_config(
                "awq",
                awq_events=1,
                awq_target_nodes=6,
                sqnr_db=29.583221323521343,
                **cfg_overrides.get("awq", {}),
            ),
            "gptq": _synthetic_config(
                "gptq",
                gptq_events=1,
                gptq_layers=14,
                sqnr_db=29.34168978769251,
                **cfg_overrides.get("gptq", {}),
            ),
        },
    }


def test_render_summary_table_reports_measured_fields() -> None:
    table = demo.render_summary_table(_synthetic_summary())
    assert table.startswith("| Metric | Value |")
    assert "| FP32 baseline artifact (bytes) | 1,090,767 |" in table
    assert "| INT8_STATIC_QDQ (baseline) | 615,533 | 0.564 | 30.59 |" in table
    assert "| INT8_STATIC_QDQ + AWQ | 603,737 | 0.553 | 29.58 |" in table
    assert "| INT8_STATIC_QDQ + GPTQ | 587,246 | 0.538 | 29.34 |" in table
    assert "14 of 14 planned | 0 | 0 (0) | True | True |" in table
    assert "14 of 14 planned | 1 | 0 (0) | True | True |" in table
    assert "14 of 14 planned | 0 | 1 (14) | True | True |" in table

    # Unavailable rendering path: explicit row + reason footnote.
    unavailable = _synthetic_summary()
    unavailable["configs"]["awq"] = {
        **unavailable["configs"]["awq"],
        "status": "unavailable",
        "note": (
            "installed markat lacks enable_awq_scaling (AWQ requires a "
            "release containing AWQ/GPTQ); TypeError: simulated"
        ),
        "artifact_bytes": None,
        "sqnr_db": None,
    }
    degraded = demo.render_summary_table(unavailable)
    assert "| INT8_STATIC_QDQ + AWQ | unavailable | unavailable |" in degraded
    assert "- INT8_STATIC_QDQ + AWQ: installed markat lacks enable_awq_scaling" in degraded
    assert "| INT8_STATIC_QDQ + AWQ | 603,737 |" not in degraded

    # The FP32-baseline-skipped rendering path (slice-1 convention).
    summary = _synthetic_summary()
    summary["fp32_baseline_bytes"] = None
    for cfg in summary["configs"].values():
        cfg["bytes_ratio_vs_fp32"] = None
    skipped = demo.render_summary_table(summary)
    assert "| FP32 baseline artifact (bytes) | n/a (skipped) |" in skipped
    assert "n/a (skipped)" in skipped


def test_notebook_structure_mirrors_demo_api() -> None:
    """The notebook must stay a thin, headless-executable wrapper (MKT-1301)."""
    notebook_path = _ROOT / "examples" / "02_vit_awq_gptq.ipynb"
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
        "examples/02_vit_awq_gptq.ipynb" in markdown
    )
    # Honest-scope framing: random init, mechanics demo, no accuracy claim.
    assert "randomly initialized" in markdown.lower()
    # Version framing: AWQ/GPTQ rows need markat 0.5.0 or newer (the
    # first release containing them) and degrade to explicit unavailable
    # rows on older installs (never a mid-run crash).
    assert "0.5.0" in markdown
    assert "unavailable" in markdown.lower()
    # Library from PyPI, never an editable/dev install; demo module via clone.
    assert "!pip install markat" in code
    assert "pip install -e" not in code
    assert "from examples.vit_demo import" in code
    assert "build_model(" in code
    assert "run_demo(" in code
    assert "render_summary_table" in code
    for cell in cells:
        if cell.get("cell_type") == "code":
            assert "".join(cell.get("source", [])).strip()
            # The shipped notebook carries no executed outputs.
            assert cell.get("outputs") == []
