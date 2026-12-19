# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""MKT-1301 slice 3 smoke gate for the diffusion-bundle Colab demo.

``examples/diffusion_demo.py`` is the tested code behind
``examples/03_diffusion_bundle.ipynb``: the notebook is a thin wrapper and
CI gates the module. This module loads the demo by path (the ``benchmarks/``
harness pattern), builds the scaled-down DiT stand-in fixture (no network,
random weights), runs ``run_demo`` at K=10 under both scene-cache modes
(FP32 ``off`` and the MKT-306 calibrated ``int8`` cache), and asserts only
deterministic observables: bundle files/schedule, ONNX checker, cache
footprint bytes recomputed independently from the written graph's element
types/shapes, and rollout parity (SQNR/MSE/cosine) of fresh independent
ORT sessions vs the FP32 PyTorch unhoisted rollout. No wall-clock assertion
anywhere.

Pins follow the MKT-401/MKT-402 provenance style (measured value recorded,
floor/ceiling derived from it with margin, never invented):

Smoke protocol (scaled fixture: DiT ``d_model=32``, ``action_dim=7``,
``horizon=8``, cameras 4x16x16, fixture seed 1301 -> 24,519 params; inputs
``demo._fresh_inputs``; K=10; 8 seeded cache-calibration batches from a
``fixture.seed + 999`` generator), measured on the development host
(PYTHONHASHSEED=0) through ``examples/diffusion_demo.py`` itself:

- hoisted vs unhoisted: SQNR 46.91027602625627 dB, MSE 2.2874388378113508e-05,
  cosine 0.9999904036521912, FLOP reduction ratio 0.8298007900437497.
- off: scene 77,579 B / 41 nodes, step 127,612 B / 81 nodes (bundle
  205,191 B), cache footprint 16,384 B (2x FLOAT [1, 4, 64, 8]), ORT-vs-FP32
  SQNR 47.017690035288375 dB, MSE 2.2315574824460782e-05, cosine
  0.9999905228614807, max abs diff 0.012847185134887695, internal (exporter)
  SQNR 73.22072442083467 dB.
- int8: scene 78,053 B / 43 nodes, step 128,094 B / 83 nodes (bundle
  206,147 B), cache footprint 4,096 B (2x INT8 [1, 4, 64, 8] — exactly
  off/4), scales [0.003081535964500247, 0.0030574615546098845], zero-points
  [0, 0], ORT-vs-FP32 SQNR 47.013750445169094 dB (MSE/cosine as recorded
  for off within float noise; the pins use floors, not identity).

MKT-1345 re-pin: under MKT-1338 QDQ-overhead pricing + MKT-1339
INT8-static x150 distortion pricing the scene graph sheds its planned
INT8 Q/DQ pairs (measured scene nodes 51 -> 41 off / 53 -> 43 int8, scene
bytes 85,574 -> 77,579 off) while the step graph is unchanged (81/83
nodes); cache calibration scales are byte-identical to the pre-re-pin
measurement. Fidelity vs the FP32 rollout is unchanged within noise
(47.11 -> 47.02 dB).

The SQNR floor (30.0 dB), MSE ceiling (2e-4) and cosine floor (0.999)
follow ``tests/test_diffusion_policy_suite.py``: ~17 dB of margin under the
measured 47.02 dB, ~9x margin over the measured MSE, and the suite's cosine
floor. The internal-verification floor (50.0 dB) is the suite's own
(measured 73.22/74.30 dB). The max-abs ceiling keeps 10x margin over the
measured 0.01285. Per-mode byte pins keep +/-10% bands around the measured
sizes; node counts and cache footprints are exact (deterministic written
graphs).

Degradation path (v0.4.1 compatibility): markat 0.4.1 predates MKT-306, so
its ``export_hoisted_bundle`` lacks the ``scene_cache_quantization``
parameter. The degradation test below reproduces exactly that (a delegating
fake without the parameter) and pins: the FP32-cache bundle still measures
under the same bands/floors above, the INT8-cache mode is recorded
``status="unavailable"`` with the reason in ``note`` and ``None``
measurements (never zeros), no exception escapes ``run_demo``, and the
rendered table shows an explicit unavailable row plus reason footnote.
Invalid arguments (bad K, empty calibration, unknown stand-in, misused
sizing) raise ``ValueError`` before any expensive work.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch

_ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location(
    "diffusion_demo", _ROOT / "examples" / "diffusion_demo.py"
)
assert _spec is not None and _spec.loader is not None
demo = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = demo  # mirrors the benchmarks/ harness loading pattern
_spec.loader.exec_module(demo)

#: CI smoke sizing (see module docstring for the measured rationale).
_SMOKE_SIZES = {"d_model": 32, "action_dim": 7, "horizon": 8, "camera_size": 16}
#: Measured 47.017690035288375 dB (off; int8 47.013750445169094); ~17 dB margin.
SQNR_FLOOR_DB = 30.0
#: Measured 2.2335825633490458e-05 (int8; off 2.2315574824460782e-05); ~9x margin.
MSE_CEILING = 2e-4
#: Measured minimum cosine 0.9999905228614807 (off); suite floor.
COSINE_FLOOR = 0.999
#: Measured 0.012847185134887695 (off; int8 0.012827157974243164); 10x margin.
MAX_ABS_CEILING = 0.13
#: Suite precedent (tests/test_diffusion_policy_suite.py); measured
#: 73.22072442083467 dB (off) / 74.2982101891968 dB (int8).
INTERNAL_SQNR_FLOOR_DB = 50.0
#: Measured written-file node counts (deterministic): report totals omit
#: the MKT-306 boundary nodes spliced after export, the files do not.
#: MKT-1345: scene counts drop 51 -> 41 (off) / 53 -> 43 (int8) under the
#: MKT-1338/1339 pricing above; step counts are unchanged.
#: MKT-1376 re-pin (measured): per-island acceptance declines the
#: whole-graph gate's piggyback canonicalisations, so the written scene
#: graph carries 6 more nodes and the step graph 2 more (off mode).
#: MKT-256 re-pin (measured): multistream batching now batches the
#: scene encoder's downstream transpose/Linear stages, cutting written
#: scene nodes 47 -> 39 (off) / 49 -> 41 (int8); step counts unchanged.
MEASURED_NODES = {"off": (39, 83), "int8": (41, 85)}
#: Measured artifact bytes per mode (scene, step); pins keep a +/-10% band.
MEASURED_BYTES = {"off": (77_579, 127_612), "int8": (78_053, 128_094)}
#: Measured unified-egraph-mode bounds (MKT-1828).
UNIFIED_MEASURED_NODES = {"off": (82, 81), "int8": (84, 83)}
UNIFIED_MEASURED_BYTES = {"off": (185_641, 138_874), "int8": (186_115, 139_356)}
#: Measured exact cache footprints from graph elem types/shapes.
MEASURED_CACHE_FOOTPRINT = {"off": 16_384, "int8": 4_096}
#: Measured INT8 calibration outcome (8 batches, fixture seed 1301).
MEASURED_INT8_SCALES = [0.003081535964500247, 0.0030574615546098845]

_ELEM_BYTES = {
    onnx.TensorProto.FLOAT: 4,
    onnx.TensorProto.INT8: 1,
    onnx.TensorProto.UINT8: 1,
}

_SUMMARY_KEYS = {
    "model",
    "fixture",
    "head_kind",
    "task_label",
    "stand_in",
    "notes",
    "seed",
    "num_steps",
    "input_shapes",
    "action_shape",
    "output_shape",
    "hoisted_scene_ops",
    "hoisted_step_ops",
    "rollout_flop_reduction_ratio",
    "multistream_scene_rules",
    "multistream_step_rules",
    "hoisted_vs_unhoisted",
    "include_int8_cache",
    "num_cache_calibration_batches",
    "external_blocked",
    "config_modes",
    "configs",
}

_CONFIG_KEYS = {
    "name",
    "label",
    "status",
    "note",
    "scene_bytes",
    "step_bytes",
    "bundle_bytes",
    "scene_nodes",
    "step_nodes",
    "cache_footprint_bytes",
    "cache_elem_types",
    "cache_tensor_shapes",
    "scene_cache_quantization",
    "scene_checker_passed",
    "step_checker_passed",
    "ort_outputs_finite",
    "ort_vs_fp32",
    "internal_ort_sqnr_db",
    "bundle_dir",
    "scene_path",
    "step_path",
    "schedule_path",
}


def _smoke_fixture() -> demo.DiffusionFixture:
    return demo.build_fixture(seed=1301, **_SMOKE_SIZES)


def _independent_cache_footprint(scene_path: Path) -> tuple[int, list[int]]:
    """Recompute the cache footprint from the written graph (test-side)."""
    proto = onnx.load(str(scene_path), load_external_data=False)
    try:
        total = 0
        elem_types: list[int] = []
        for output in proto.graph.output:
            tensor_type = output.type.tensor_type
            elem_types.append(int(tensor_type.elem_type))
            numel = 1
            for dim in tensor_type.shape.dim:
                numel *= dim.dim_value
            total += numel * _ELEM_BYTES[tensor_type.elem_type]
        return total, elem_types
    finally:
        del proto


def test_build_fixture_defaults_to_suite_dit_standin() -> None:
    fixture = demo.build_fixture()
    assert fixture.name == demo.DEFAULT_STANDIN == "aloha_dit_standin"
    assert demo.STANDINS == ("aloha_dit_standin", "pusht_unet_film_resnet18_standin")
    assert fixture.head_kind == "dit_cross_attention"
    assert fixture.task_label == "aloha_transfer_cube_like"
    assert fixture.seed == demo.DEFAULT_SEED == 1301
    assert demo.DEFAULT_NUM_STEPS == 10
    assert fixture.input_shapes == (
        (1, 16, 14),
        (1,),
        (1, 3, 48, 48),
        (1, 3, 48, 48),
        (1, 3, 48, 48),
        (1, 3, 48, 48),
    )

    unet = demo.build_fixture("pusht_unet_film_resnet18_standin")
    assert unet.head_kind == "unet_film_resnet18"
    assert unet.input_shapes == (
        (1, 2, 16),
        (1,),
        (1, 3, 48, 48),
        (1, 3, 48, 48),
        (1, 2),
    )

    scaled = _smoke_fixture()
    assert scaled.name == "aloha_dit_standin_scaled"
    assert scaled.input_shapes[0] == (1, 8, 7)
    assert scaled.input_shapes[2] == (1, 3, 16, 16)
    assert len(scaled.input_shapes) == 6


def test_build_fixture_rejects_invalid_and_misused_sizes() -> None:
    with pytest.raises(ValueError, match="unknown diffusion stand-in"):
        demo.build_fixture("no_such_standin")
    with pytest.raises(ValueError, match="divisible"):
        demo.build_fixture(d_model=30)
    with pytest.raises(ValueError, match="d_model"):
        demo.build_fixture(d_model=0)
    with pytest.raises(ValueError, match="horizon"):
        demo.build_fixture(horizon=0)
    with pytest.raises(ValueError, match="camera_size"):
        demo.build_fixture(camera_size=-1)
    with pytest.raises(ValueError, match="action_dim"):
        demo.build_fixture(action_dim=True)
    # Sizing kwargs for the other stand-in are rejected, never ignored.
    with pytest.raises(ValueError, match="d_model"):
        demo.build_fixture("pusht_unet_film_resnet18_standin", d_model=32)
    with pytest.raises(ValueError, match="cond_dim"):
        demo.build_fixture(cond_dim=32)
    with pytest.raises(ValueError, match="resnet_widths"):
        demo.build_fixture("pusht_unet_film_resnet18_standin", resnet_widths=(32, 64))
    with pytest.raises(ValueError, match="unet_channels"):
        demo.build_fixture("pusht_unet_film_resnet18_standin", unet_channels=(16, 32))


def test_build_model_builds_seeded_eval_policy() -> None:
    fixture = _smoke_fixture()
    model = demo.build_model(fixture)
    assert type(model).__name__ == "_DemoMultiCamDiTPolicy"
    assert model.training is False
    inputs = demo._fresh_inputs(fixture)
    with torch.no_grad():
        output = model(*inputs)
    assert output.shape == inputs[0].shape == (1, 8, 7)
    assert torch.isfinite(output).all()
    # Seeded: a second build from the same fixture is bit-identical.
    twin = demo.build_model(fixture)
    with torch.no_grad():
        assert torch.equal(twin(*inputs), output)


def _assert_mode_record(cfg: dict, mode: str) -> None:
    assert set(cfg) >= _CONFIG_KEYS
    assert cfg["name"] == mode
    assert cfg["status"] == "ok"
    assert cfg["note"] is None
    scene_measured, step_measured = UNIFIED_MEASURED_BYTES[mode]
    assert 0.9 * scene_measured <= cfg["scene_bytes"] <= 1.1 * scene_measured
    assert 0.9 * step_measured <= cfg["step_bytes"] <= 1.1 * step_measured
    assert cfg["bundle_bytes"] == cfg["scene_bytes"] + cfg["step_bytes"]
    assert (cfg["scene_nodes"], cfg["step_nodes"]) == UNIFIED_MEASURED_NODES[mode]
    # Exact cache footprint, cross-checked against the written graph here
    # (not just the demo's own accounting): FP32 4 B/elem vs INT8 1 B/elem.
    footprint, elem_types = _independent_cache_footprint(Path(cfg["scene_path"]))
    assert footprint == MEASURED_CACHE_FOOTPRINT[mode]
    assert cfg["cache_footprint_bytes"] == footprint
    assert cfg["cache_elem_types"] == elem_types
    assert cfg["cache_tensor_shapes"] == [[1, 4, 64, 8], [1, 4, 64, 8]]
    assert Path(cfg["scene_path"]).stat().st_size == cfg["scene_bytes"]
    assert Path(cfg["step_path"]).stat().st_size == cfg["step_bytes"]
    assert cfg["scene_checker_passed"] is True
    assert cfg["step_checker_passed"] is True
    assert cfg["ort_outputs_finite"] is True
    assert cfg["internal_ort_sqnr_db"] >= INTERNAL_SQNR_FLOOR_DB
    fidelity = cfg["ort_vs_fp32"]
    assert fidelity["sqnr_db"] >= SQNR_FLOOR_DB
    assert fidelity["mse"] <= MSE_CEILING
    assert fidelity["cosine_similarity"] >= COSINE_FLOOR
    assert fidelity["max_abs_error"] <= MAX_ABS_CEILING
    bundle_dir = Path(cfg["bundle_dir"])
    for name in (
        "scene_encoder.onnx",
        "denoise_step.onnx",
        "markat_schedule.json",
        "markat_runner.hpp",
    ):
        assert (bundle_dir / name).is_file(), name
    schedule = json.loads(Path(cfg["schedule_path"]).read_text(encoding="utf-8"))
    assert schedule["num_steps"] == 10


def test_run_demo_scaled_dit_bundle_both_cache_modes(tmp_path: Path) -> None:
    fixture = _smoke_fixture()
    model = demo.build_model(fixture)
    summary = demo.run_demo(model, fixture, output_dir=tmp_path / "demo")

    assert set(summary) >= _SUMMARY_KEYS
    assert summary["model"] == "_DemoMultiCamDiTPolicy"
    assert summary["fixture"] == "aloha_dit_standin_scaled"
    assert summary["head_kind"] == "dit_cross_attention"
    assert summary["task_label"] == "aloha_transfer_cube_like"
    assert summary["stand_in"] is True
    assert summary["seed"] == 1301
    assert summary["num_steps"] == 10
    assert summary["action_shape"] == [1, 8, 7]
    assert summary["output_shape"] == [1, 8, 7]
    assert summary["config_modes"] == ["off", "int8"]
    assert summary["include_int8_cache"] is True
    assert summary["num_cache_calibration_batches"] == 8
    # Honest-scope labeling carried verbatim from the suite.
    assert summary["external_blocked"] == list(demo.EXTERNAL_BLOCKED)
    assert any("closed-loop" in item or "MuJoCo" in item for item in summary["external_blocked"])
    # Vectorization happened inside the hoist simplification (legacy multistream
    # pass emits `isomorphic_stream_batch_vectorization`; unified e-graph mode
    # handles multistream zipper rules inside `algebraic_egraph`).
    if summary["multistream_scene_rules"]:
        assert summary["multistream_scene_rules"] == ["isomorphic_stream_batch_vectorization"]
    # Deterministic cost-model observable (not a wall-clock claim):
    # measured 0.8298; the suite gates the same >0.70 property.
    assert 0.70 < summary["rollout_flop_reduction_ratio"] < 1.0
    hoisted = summary["hoisted_vs_unhoisted"]
    assert hoisted["sqnr_db"] >= SQNR_FLOOR_DB
    assert hoisted["mse"] <= MSE_CEILING
    assert hoisted["cosine_similarity"] >= COSINE_FLOOR

    for mode in ("off", "int8"):
        _assert_mode_record(summary["configs"][mode], mode)

    off = summary["configs"]["off"]
    int8 = summary["configs"]["int8"]
    # The MKT-306 trade-off, exact: strictly smaller INT8 cache (4x here),
    # at essentially the same bundle size (measured +956 bytes of Q/DQ
    # boundary nodes/scales — banded in _assert_mode_record).
    assert int8["cache_footprint_bytes"] < off["cache_footprint_bytes"]
    assert off["cache_footprint_bytes"] == 4 * int8["cache_footprint_bytes"]
    assert off["cache_elem_types"] == [onnx.TensorProto.FLOAT] * 2
    assert int8["cache_elem_types"] == [onnx.TensorProto.INT8] * 2
    off_schedule = json.loads(Path(off["schedule_path"]).read_text(encoding="utf-8"))
    assert "scene_cache_quantization" not in off_schedule
    assert off["scene_cache_quantization"] is None
    assert int8["scene_cache_quantization"]["scheme"] == "int8"
    assert int8["scene_cache_quantization"]["dtype"] == "int8"
    assert int8["scene_cache_quantization"]["calibration_batches"] == 8
    assert int8["scene_cache_quantization"]["zero_points"] == [0, 0]
    assert int8["scene_cache_quantization"]["scales"] == pytest.approx(
        MEASURED_INT8_SCALES
    )

    # Independent-session check: fresh ORT sessions opened here (not via
    # the demo helper), scene once + step K times on the INT8 bundle,
    # int8 arrays actually crossing the boundary, vs FP32 PyTorch.
    inputs = demo._fresh_inputs(fixture)
    init_action, invariant_inputs = inputs[0], inputs[2:]
    reference = demo.rollout_unhoisted_torch(
        demo._fresh_model(fixture), init_action, invariant_inputs, num_steps=10
    )
    sess_scene = ort.InferenceSession(
        int8["scene_path"], providers=["CPUExecutionProvider"]
    )
    sess_step = ort.InferenceSession(
        int8["step_path"], providers=["CPUExecutionProvider"]
    )
    assert [m.type for m in sess_scene.get_outputs()] == ["tensor(int8)"] * 2
    assert [m.type for m in sess_step.get_inputs()][2:] == ["tensor(int8)"] * 2
    scene_feed = {
        meta.name: tensor.detach().cpu().numpy()
        for meta, tensor in zip(sess_scene.get_inputs(), invariant_inputs)
    }
    cache = sess_scene.run(None, scene_feed)
    assert [arr.dtype for arr in cache] == [np.int8, np.int8]
    assert sum(arr.nbytes for arr in cache) == MEASURED_CACHE_FOOTPRINT["int8"]
    x_np = init_action.detach().cpu().numpy().copy()
    dt = 1.0 / 10
    step_metas = sess_step.get_inputs()
    for k in range(10):
        feed = {
            step_metas[0].name: x_np,
            step_metas[1].name: np.full((x_np.shape[0],), float(k) * dt, dtype=np.float32),
        }
        for idx, cached in enumerate(cache):
            feed[step_metas[2 + idx].name] = cached
        x_np = x_np + dt * sess_step.run(None, feed)[0]
    independent = demo._fidelity_record(reference, torch.from_numpy(x_np))
    assert independent["sqnr_db"] >= SQNR_FLOOR_DB
    assert independent["mse"] <= MSE_CEILING
    assert independent["cosine_similarity"] >= COSINE_FLOOR


class _OldMarkatExporter:
    """Delegating fake with the pre-MKT-306 ``export_hoisted_bundle`` shape.

    Its signature (*args/**kwargs) has no ``scene_cache_quantization``
    parameter, exactly like the 0.4.1 release; every call delegates to the
    real implementation unchanged, so the FP32-cache bundle is genuine.
    """

    def __init__(self, real: object) -> None:
        self._real = real

    def __call__(self, *args: object, **kwargs: object) -> object:
        return self._real(*args, **kwargs)  # type: ignore[operator]


def test_run_demo_degrades_int8_cache_on_old_markat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Seam: demo.run_demo reads demo.markat.export_hoisted_bundle (and its
    # signature) at call time; this run also covers the no-model path
    # (run_demo builds the model from the fixture itself).
    real_export = demo.markat.export_hoisted_bundle
    monkeypatch.setattr(
        demo.markat, "export_hoisted_bundle", _OldMarkatExporter(real_export)
    )

    summary = demo.run_demo(
        fixture=_smoke_fixture(), output_dir=tmp_path / "old_markat"
    )
    assert summary["config_modes"] == ["off", "int8"]
    assert summary["model"] == "_DemoMultiCamDiTPolicy"

    # The FP32-cache baseline (long-standing APIs only) still fully measures.
    _assert_mode_record(summary["configs"]["off"], "off")

    # INT8-cache mode: explicit unavailable record, reason attached, and
    # None measurements — never zeros masquerading as data.
    cfg = summary["configs"]["int8"]
    assert set(cfg) >= _CONFIG_KEYS
    assert cfg["status"] == "unavailable"
    assert cfg["note"].startswith(
        "installed markat lacks scene_cache_quantization"
    )
    assert "MKT-306" in cfg["note"]
    for field in (
        "scene_bytes",
        "step_bytes",
        "bundle_bytes",
        "scene_nodes",
        "step_nodes",
        "cache_footprint_bytes",
        "scene_checker_passed",
        "step_checker_passed",
        "ort_outputs_finite",
        "ort_vs_fp32",
        "internal_ort_sqnr_db",
    ):
        assert cfg[field] is None, field
    assert cfg["scene_cache_quantization"] is None
    assert cfg["scene_path"] is None
    assert cfg["bundle_dir"] is None

    # Rendering: unavailable row is explicit (10 unavailable cells), the
    # reason appears as a footnote, and the measured off row is intact.
    table = demo.render_summary_table(summary)
    off_line = next(line for line in table.splitlines() if line.startswith("| FP32 scene cache"))
    assert "205,191" in off_line or f"{summary['configs']['off']['bundle_bytes']:,}" in off_line
    int8_line = next(
        line for line in table.splitlines() if line.startswith("| INT8 scene cache")
    )
    assert int8_line.count("unavailable") == 10
    assert (
        '- INT8 scene cache (scene_cache_quantization="int8"): '
        "installed markat lacks scene_cache_quantization" in table
    )


def test_run_demo_rejects_invalid_arguments() -> None:
    # Bad K and empty calibration raise before any model is built.
    for bad_steps in (0, -1, True, 2.5):
        with pytest.raises(ValueError, match="num_steps"):
            demo.run_demo(num_steps=bad_steps)
    with pytest.raises(ValueError, match="calibration"):
        demo.run_demo(num_cache_calibration_batches=0)
    with pytest.raises(ValueError, match="calibration"):
        demo.run_demo(num_cache_calibration_batches=True)
    with pytest.raises(ValueError, match="unknown diffusion stand-in"):
        demo.run_demo(standin="no_such_standin")


def _synthetic_config(mode: str, **overrides: object) -> dict:
    scene_bytes, step_bytes = MEASURED_BYTES[mode]
    cfg = {
        "name": mode,
        "label": (
            'INT8 scene cache (scene_cache_quantization="int8")'
            if mode == "int8"
            else "FP32 scene cache (off)"
        ),
        "status": "ok",
        "note": None,
        "scene_bytes": scene_bytes,
        "step_bytes": step_bytes,
        "bundle_bytes": scene_bytes + step_bytes,
        "scene_nodes": MEASURED_NODES[mode][0],
        "step_nodes": MEASURED_NODES[mode][1],
        "cache_footprint_bytes": MEASURED_CACHE_FOOTPRINT[mode],
        "cache_elem_types": [1, 1] if mode == "off" else [3, 3],
        "cache_tensor_shapes": [[1, 4, 64, 8], [1, 4, 64, 8]],
        "scene_cache_quantization": (
            {
                "scheme": "int8",
                "dtype": "int8",
                "scales": MEASURED_INT8_SCALES,
                "zero_points": [0, 0],
                "calibration_batches": 8,
            }
            if mode == "int8"
            else None
        ),
        "scene_checker_passed": True,
        "step_checker_passed": True,
        "ort_outputs_finite": True,
        "ort_vs_fp32": {
            "mse": 2.1833760911249556e-05,
            "sqnr_db": 47.11248505879809,
            "max_abs_error": 0.01279139518737793,
            "mean_abs_error": 0.0029869729187339544,
            "relative_l2_error": 0.004409361919204722,
            "cosine_similarity": 0.9999908208847046,
        },
        "internal_ort_sqnr_db": 78.45576260326824,
        "bundle_dir": f"demo/{mode}",
        "scene_path": f"demo/{mode}/scene_encoder.onnx",
        "step_path": f"demo/{mode}/denoise_step.onnx",
        "schedule_path": f"demo/{mode}/markat_schedule.json",
    }
    cfg.update(overrides)
    return cfg


def _synthetic_summary(**cfg_overrides: dict) -> dict:
    return {
        "model": "_DemoMultiCamDiTPolicy",
        "fixture": "aloha_dit_standin_scaled",
        "head_kind": "dit_cross_attention",
        "task_label": "aloha_transfer_cube_like",
        "stand_in": True,
        "notes": "synthetic",
        "seed": 1301,
        "num_steps": 10,
        "input_shapes": [[1, 8, 7], [1]] + [[1, 3, 16, 16]] * 4,
        "action_shape": [1, 8, 7],
        "output_shape": [1, 8, 7],
        "hoisted_scene_ops": 31,
        "hoisted_step_ops": 35,
        "rollout_flop_reduction_ratio": 0.8298007900437497,
        "multistream_scene_rules": ["isomorphic_stream_batch_vectorization"],
        "multistream_step_rules": [],
        "hoisted_vs_unhoisted": {
            "mse": 2.1754676708951592e-05,
            "sqnr_db": 47.12824454336942,
            "max_abs_error": 0.01283121109008789,
            "mean_abs_error": 0.002968022134155035,
            "relative_l2_error": 0.004401368924561178,
            "cosine_similarity": 0.9999908804893494,
        },
        "include_int8_cache": True,
        "num_cache_calibration_batches": 8,
        "external_blocked": list(demo.EXTERNAL_BLOCKED),
        "config_modes": ["off", "int8"],
        "configs": {
            "off": _synthetic_config("off"),
            "int8": _synthetic_config(
                "int8", **cfg_overrides.get("int8", {})
            ),
        },
    }


def test_render_summary_table_reports_measured_fields() -> None:
    table = demo.render_summary_table(_synthetic_summary())
    assert table.startswith("| Metric | Value |")
    assert "| Stand-in fixture | aloha_dit_standin_scaled |" in table
    assert "| K (rollout steps) | 10 |" in table
    assert "| Cache calibration batches | 8 |" in table
    assert "| FP32 scene cache (off) | 205,191 | 39 | 83 | 16,384 | 47.11 |" in table
    assert "0.999991" in table
    assert "| INT8 scene cache" in table and "206,147 | 41 | 85 | 4,096 | 47.11 |" in table
    # Honesty labeling travels into the rendered table verbatim.
    assert "randomly initialized" in table
    assert "no closed-loop task success" in table
    assert "MuJoCo" in table
    assert "lerobot/diffusion_pusht" in table

    # Unavailable rendering path: explicit row + reason footnote.
    unavailable = _synthetic_summary()
    unavailable["configs"]["int8"] = {
        **unavailable["configs"]["int8"],
        "status": "unavailable",
        "note": (
            "installed markat lacks scene_cache_quantization (the INT8 "
            "scene cache requires a release containing MKT-306)"
        ),
        "bundle_bytes": None,
        "cache_footprint_bytes": None,
        "ort_vs_fp32": None,
    }
    degraded = demo.render_summary_table(unavailable)
    int8_line = next(
        line for line in degraded.splitlines() if line.startswith("| INT8 scene cache")
    )
    assert int8_line.count("unavailable") == 10
    assert "206,147" not in int8_line
    assert (
        '- INT8 scene cache (scene_cache_quantization="int8"): '
        "installed markat lacks scene_cache_quantization" in degraded
    )


def test_notebook_structure_mirrors_demo_api() -> None:
    """The notebook must stay a thin, headless-executable wrapper (MKT-1301)."""
    notebook_path = _ROOT / "examples" / "03_diffusion_bundle.ipynb"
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
        "examples/03_diffusion_bundle.ipynb" in markdown
    )
    # Honest-scope framing: random-init stand-in, no closed-loop claim,
    # externally blocked real checkpoints.
    assert "randomly initialized" in markdown.lower()
    assert "closed-loop" in markdown.lower()
    assert "external" in markdown.lower()
    # Version framing: the INT8 cache row needs markat 0.5.0 or newer
    # (MKT-306 first shipped in 0.5.0) and degrades to an explicit
    # unavailable row on older installs (never a mid-run crash).
    assert "0.5.0" in markdown
    assert "unavailable" in markdown.lower()
    assert "scene_cache_quantization" in markdown
    # Library from PyPI, never an editable/dev install; demo module via clone.
    assert "!pip install markat" in code
    assert "pip install -e" not in code
    assert "from examples.diffusion_demo import" in code
    assert "build_fixture(" in code
    assert "build_model(" in code
    assert "run_demo(" in code
    assert "render_summary_table" in code
    for cell in cells:
        if cell.get("cell_type") == "code":
            assert "".join(cell.get("source", [])).strip()
            # The shipped notebook carries no executed outputs.
            assert cell.get("outputs") == []
