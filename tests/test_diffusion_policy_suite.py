# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""MKT-402 gates for the Diffusion Policy benchmark suite (stand-ins only).

The suite in ``benchmarks/suite_diffusion_policy.py`` measures the real
hoist + vectorize + bundle-export path at K=10 on two clearly labeled
stand-ins (a reduced-width 1D-UNet FiLM + ResNet-18-shaped encoder and
the repo demo DiT builder). Real ``lerobot`` checkpoints and closed-loop
PushT/MuJoCo environments are not available in this environment (see
``EXTERNAL_BLOCKED`` in the suite), so this module pins only
deterministic observables: bundle structure, artifact bytes, hoisted
vs unhoisted equivalence, and executed-ORT-bundle vs FP32 PyTorch
open-loop MSE/SQNR. Latency fields are recorded measurements and are
checked only for being finite positive numbers -- never as wall-clock
assertions. No network access anywhere in this module.

SQNR floors were pinned from measured suite runs on the development
host (PYTHONHASHSEED=0): ``pusht_unet_film_resnet18_standin`` measured
48.96 dB (ORT bundle vs FP32) and ``aloha_dit_standin`` measured
50.99 dB; the floors keep roughly 19 dB of margin for host variation,
following ``tests/test_acceleration_smoke.py``.
"""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
import sys

import numpy as np
import onnxruntime as ort
import pytest
import torch

from markat.report import FidelityMetrics

_ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location(
    "suite_diffusion_policy", _ROOT / "benchmarks" / "suite_diffusion_policy.py"
)
assert _spec is not None and _spec.loader is not None
suite = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = suite  # dataclasses resolve their module via sys.modules
_spec.loader.exec_module(suite)

#: Measured ORT-vs-FP32 SQNR minus ~19 dB of cross-host margin.
SQNR_FLOORS_DB = {
    "pusht_unet_film_resnet18_standin": 30.0,  # measured 48.96 dB
    "aloha_dit_standin": 32.0,  # measured 50.99 dB
}
MSE_CEILING = 1e-4  # measured 9.1e-06 (UNet) / 8.1e-06 (DiT); >10x margin
INTERNAL_SQNR_FLOOR_DB = 50.0  # ORT bundle vs hoisted torch; measured 87.3 / 66.7 dB


def test_fidelity_record_known_values() -> None:
    reference = torch.tensor([1.0, -1.0, 2.0])
    candidate = torch.tensor([1.1, -1.0, 2.0])
    record = suite._fidelity_record(reference, candidate)
    assert record["mse"] == pytest.approx(0.01 / 3.0)
    assert record["sqnr_db"] == pytest.approx(27.7815, abs=1e-3)
    assert record["max_abs_error"] == pytest.approx(0.1)

    exact = suite._fidelity_record(reference, reference.clone())
    assert exact["mse"] == 0.0
    assert exact["sqnr_db"] == 120.0  # FidelityMetrics exact-match convention
    assert exact["cosine_similarity"] == pytest.approx(1.0)

    empty = suite._fidelity_record(torch.zeros(0), torch.zeros(0))
    assert empty["mse"] == 0.0
    assert empty["sqnr_db"] == 120.0

    with pytest.raises(ValueError, match="shape mismatch"):
        suite._fidelity_record(torch.zeros(2, 3), torch.zeros(3, 2))


def test_resolve_fixtures_defaults_dedupes_and_rejects_unknown() -> None:
    assert suite.K_STEPS == 10
    defaults = suite.resolve_fixtures(None)
    assert [fixture.name for fixture in defaults] == list(suite.DEFAULT_FIXTURE_NAMES)
    assert {fixture.name for fixture in defaults} == {
        "pusht_unet_film_resnet18_standin",
        "aloha_dit_standin",
    }
    heads = {fixture.name: fixture.head_kind for fixture in defaults}
    assert heads["pusht_unet_film_resnet18_standin"] == "unet_film_resnet18"
    assert heads["aloha_dit_standin"] == "dit_cross_attention"

    selected = suite.resolve_fixtures(
        ["aloha_dit_standin", "aloha_dit_standin", "pusht_unet_film_resnet18_standin"]
    )
    assert [fixture.name for fixture in selected] == [
        "aloha_dit_standin",
        "pusht_unet_film_resnet18_standin",
    ]
    with pytest.raises(ValueError, match="unknown diffusion suite fixture"):
        suite.resolve_fixtures(["no_such_fixture"])


def test_suite_cli_rejects_invalid_protocol_counts() -> None:
    with pytest.raises(SystemExit) as excinfo:
        suite.main(["--iters", "5"])
    assert excinfo.value.code != 0
    with pytest.raises(SystemExit) as excinfo_steps:
        suite.main(["--steps", "0"])
    assert excinfo_steps.value.code != 0
    with pytest.raises(SystemExit) as excinfo_warmup:
        suite.main(["--warmup", "-1"])
    assert excinfo_warmup.value.code != 0


def test_measure_and_rollout_reject_invalid_counts(tmp_path: Path) -> None:
    fixture = suite.fixture_registry()["aloha_dit_standin"]
    with pytest.raises(ValueError, match="warmup"):
        suite.measure_fixture(fixture, tmp_path, warmup=-1)
    with pytest.raises(ValueError, match="iters"):
        suite.measure_fixture(fixture, tmp_path, iters=0)
    with pytest.raises(ValueError, match="num_steps"):
        suite.measure_fixture(fixture, tmp_path, num_steps=0)
    policy = suite._fresh_model(fixture)
    with pytest.raises(ValueError, match="num_steps"):
        suite.rollout_unhoisted_torch(policy, torch.zeros(1, 16, 14), (), num_steps=0)
    with pytest.raises(ValueError, match="num_steps"):
        suite._ort_bundle_rollout(tmp_path / "scene.onnx", tmp_path / "step.onnx", torch.zeros(1), (), num_steps=0)


def test_fresh_standin_builds_are_deterministic() -> None:
    for fixture in suite.fixture_registry().values():
        inputs_a = suite._fresh_inputs(fixture)
        inputs_b = suite._fresh_inputs(fixture)
        for tensor_a, tensor_b in zip(inputs_a, inputs_b):
            assert torch.equal(tensor_a, tensor_b)
        model_a = suite._fresh_model(fixture)
        model_b = suite._fresh_model(fixture)
        with torch.no_grad():
            out_a = model_a(*inputs_a)
            out_b = model_b(*inputs_b)
        assert out_a.shape == inputs_a[0].shape
        assert torch.equal(out_a, out_b)


def test_single_step_unhoisted_rollout_matches_direct_call() -> None:
    fixture = suite.fixture_registry()["pusht_unet_film_resnet18_standin"]
    policy = suite._fresh_model(fixture)
    inputs = suite._fresh_inputs(fixture)
    init_action, invariant_inputs = inputs[0], inputs[2:]
    rolled = suite.rollout_unhoisted_torch(
        policy, init_action, invariant_inputs, num_steps=1
    )
    with torch.no_grad():
        direct = init_action + policy(
            init_action, torch.zeros(init_action.shape[0]), *invariant_inputs
        )
    assert torch.allclose(rolled, direct)


def test_artifact_bytes_includes_sidecar(tmp_path: Path) -> None:
    artifact = tmp_path / "model.onnx"
    artifact.write_bytes(b"x" * 11)
    assert suite._artifact_bytes(artifact) == 11
    artifact.with_name("model.onnx.data").write_bytes(b"y" * 7)
    assert suite._artifact_bytes(artifact) == 18


def _synthetic_entry(speedup: float | None = None) -> dict:
    return {
        "fixture": "synthetic_standin",
        "head_kind": "dit_cross_attention",
        "task_label": "aloha_transfer_cube_like",
        "stand_in": True,
        "notes": "synthetic",
        "seed": 1,
        "num_steps": 10,
        "input_shapes": [[1, 16, 14]],
        "action_shape": [1, 16, 14],
        "output_shape": [1, 16, 14],
        "hoisted_scene_ops": 3,
        "hoisted_step_ops": 4,
        "unhoisted_rollout_flops": 100.0,
        "hoisted_rollout_flops": 25.0,
        "rollout_flop_reduction_ratio": 0.75,
        "multistream_events_scene": [],
        "multistream_events_step": [],
        "post_hoist_vectorize_events": [],
        "schedule_num_steps": 10,
        "scene_cache_tensors": [],
        "scene_nodes": 5,
        "step_nodes": 6,
        "scene_bytes": 100,
        "step_bytes": 200,
        "bundle_bytes": 300,
        "scene_checker_passed": True,
        "step_checker_passed": True,
        "hoisted_vs_unhoisted": {"sqnr_db": 44.0, "mse": 1e-5},
        "ort_bundle_vs_fp32": {"sqnr_db": 44.0, "mse": 1e-5},
        "ort_bundle_vs_hoisted_torch_internal": None,
        "bundle_ort_rollout_fidelity_present": False,
        "unhoisted_torch_ms": 10.0,
        "hoisted_torch_ms": 5.0,
        "ort_bundle_ms": 4.0,
        "speedup_hoisted_torch_vs_unhoisted": 2.0,
        "speedup_ort_bundle_vs_unhoisted_torch": speedup,
        "warmup_iters": 1,
        "timed_iters": 2,
        "intra_op_threads": 1,
        "external_blocked": list(suite.EXTERNAL_BLOCKED),
    }


def test_render_markdown_blocks_and_payload(tmp_path: Path) -> None:
    payload = suite.build_payload([_synthetic_entry(speedup=None)])
    assert payload["schema"] == "markat.diffusion_policy_suite/1"
    assert payload["ticket"] == "MKT-402"
    assert "blocked_external" in payload["acceptance"]["closed_loop_pusht_mujoco_success_within_1pct"]
    assert payload["external_blocked"] == list(suite.EXTERNAL_BLOCKED)
    assert any("MuJoCo" in item for item in payload["external_blocked"])

    markdown = suite.render_markdown(payload)
    assert "| synthetic_standin | dit_cross_attention | 10 | 5 | 6 | 300 |" in markdown
    assert "44.00" in markdown
    assert "| n/a |" in markdown  # None speedup renders as n/a, never asserted
    assert "Blocked on external artifacts" in markdown
    assert "stand-ins with randomly initialized weights" in markdown

    record_path = suite.write_record(payload["entries"], tmp_path / "records")
    assert record_path.name.startswith("diffusion-policy-")
    loaded = json.loads(record_path.read_text(encoding="utf-8"))
    assert loaded["entries"] == payload["entries"]
    assert loaded["provenance"]["torch"]
    assert loaded["provenance"]["engine"] in {"rust", "python"}


@pytest.mark.parametrize("fixture_name", sorted(SQNR_FLOORS_DB))
def test_bundle_end_to_end_and_independent_ort_session(
    fixture_name: str, tmp_path: Path
) -> None:
    fixture = suite.fixture_registry()[fixture_name]
    workdir = tmp_path / "work"
    entry = suite.measure_fixture(fixture, workdir, warmup=1, iters=2)
    floor = SQNR_FLOORS_DB[fixture_name]

    assert entry["fixture"] == fixture_name
    assert entry["stand_in"] is True
    assert entry["head_kind"] == fixture.head_kind
    assert entry["num_steps"] == 10
    assert entry["schedule_num_steps"] == 10
    assert entry["scene_checker_passed"] is True
    assert entry["step_checker_passed"] is True
    assert entry["scene_bytes"] > 0
    assert entry["step_bytes"] > 0
    assert entry["bundle_bytes"] == entry["scene_bytes"] + entry["step_bytes"]
    assert entry["scene_nodes"] > 0
    assert entry["step_nodes"] > 0
    assert entry["scene_cache_tensors"]
    for cached in entry["scene_cache_tensors"]:
        assert cached["shape"]
        assert all(isinstance(dim, int) for dim in cached["shape"])

    # Vectorization was applied inside the hoist simplification (legacy multistream
    # pass emits `isomorphic_stream_batch_vectorization`; unified e-graph mode
    # handles multistream zipper rules inside `algebraic_egraph`).
    scene_rules = {event["rule_name"] for event in entry["multistream_events_scene"]}
    if scene_rules:
        assert scene_rules == {"isomorphic_stream_batch_vectorization"}
    assert isinstance(entry["post_hoist_vectorize_events"], list)

    # Deterministic cost-model observable (not a wall-clock claim).
    assert entry["rollout_flop_reduction_ratio"] > 0.70
    assert entry["hoisted_rollout_flops"] < entry["unhoisted_rollout_flops"]

    # Hoisted-vs-unhoisted equivalence and executed-bundle parity vs FP32.
    for field in ("hoisted_vs_unhoisted", "ort_bundle_vs_fp32"):
        assert entry[field]["sqnr_db"] >= floor, field
        assert entry[field]["mse"] <= MSE_CEILING, field
        assert entry[field]["cosine_similarity"] >= 0.999, field
    assert entry["bundle_ort_rollout_fidelity_present"] is True
    internal = entry["ort_bundle_vs_hoisted_torch_internal"]
    assert internal is not None
    assert internal["sqnr_db"] >= INTERNAL_SQNR_FLOOR_DB

    # Recorded-only latency: finite positive recordings, never gated.
    for field in ("unhoisted_torch_ms", "hoisted_torch_ms", "ort_bundle_ms"):
        assert entry[field] > 0
        assert math.isfinite(entry[field])
    for field in (
        "speedup_hoisted_torch_vs_unhoisted",
        "speedup_ort_bundle_vs_unhoisted_torch",
    ):
        assert entry[field] is None or (
            entry[field] > 0 and math.isfinite(entry[field])
        )
    assert entry["warmup_iters"] == 1
    assert entry["timed_iters"] == 2
    assert any("closed-loop" in item or "MuJoCo" in item for item in entry["external_blocked"])

    bundle_dir = workdir / fixture_name / "bundle"
    for name in (
        "scene_encoder.onnx",
        "denoise_step.onnx",
        "markat_schedule.json",
        "markat_runner.hpp",
    ):
        assert (bundle_dir / name).is_file(), name
    schedule = json.loads((bundle_dir / "markat_schedule.json").read_text(encoding="utf-8"))
    assert schedule["num_steps"] == 10

    # Independent session check: fresh ORT sessions opened here (not via
    # the suite helper), scene once + step K times, vs FP32 PyTorch.
    inputs = suite._fresh_inputs(fixture)
    init_action, invariant_inputs = inputs[0], inputs[2:]
    reference = suite.rollout_unhoisted_torch(
        suite._fresh_model(fixture), init_action, invariant_inputs, num_steps=10
    )
    sess_scene = ort.InferenceSession(
        str(bundle_dir / "scene_encoder.onnx"), providers=["CPUExecutionProvider"]
    )
    sess_step = ort.InferenceSession(
        str(bundle_dir / "denoise_step.onnx"), providers=["CPUExecutionProvider"]
    )
    scene_feed = {
        meta.name: tensor.detach().cpu().numpy()
        for meta, tensor in zip(sess_scene.get_inputs(), invariant_inputs)
    }
    cache = sess_scene.run(None, scene_feed)
    assert len(cache) == len(entry["scene_cache_tensors"])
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
    independent = FidelityMetrics.compute(reference, torch.from_numpy(x_np))
    assert independent.sqnr_db >= floor
    mse = float(((reference - torch.from_numpy(x_np)) ** 2).mean())
    assert mse <= MSE_CEILING
