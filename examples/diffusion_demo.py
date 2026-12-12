# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""MKT-1301 slice 3: diffusion-policy hoisted-bundle Colab demo (tested module).

This module is the code the notebook runs. ``build_fixture`` resolves one of
the two merged MKT-402 suite stand-ins from
``benchmarks/suite_diffusion_policy.py`` (imported, not copied — see the
import note below), ``build_model`` builds its randomly initialized policy,
and ``run_demo`` hoists the loop-invariant scene conditioning out of the
K=10 denoising rollout (``markat.hoist_loop_invariant_conditioning``, which
also vectorizes the shared multi-camera stems), exports the multi-rate
bundle (``scene_encoder.onnx`` + ``denoise_step.onnx`` + schedule + runner
header) twice — once with the float scene-cache boundary (``off``) and once
with the MKT-306 calibrated INT8 scene cache
(``scene_cache_quantization="int8"``) — verifies each bundle inside ONNX
Runtime during export, re-executes each written bundle in fresh independent
ORT sessions, and returns deterministic observables per cache mode (bundle
bytes/nodes, cache footprint bytes computed from the written graph's output
element types and shapes, and rollout SQNR/MSE/cosine vs the FP32 PyTorch
unhoisted rollout on seeded inputs). ``render_summary_table`` formats the
summary as compact Markdown for notebooks and terminals.
``tests/test_examples_diffusion_smoke.py`` gates this exact path in CI; the
notebook in ``examples/03_diffusion_bundle.ipynb`` only calls it.

Honesty / scope (carried over from the suite verbatim): both stand-ins are
randomly initialized mechanics demos at reduced widths/resolution vs the
real Diffusion Policy configurations. There is no trained checkpoint, no
closed-loop PushT/MuJoCo rollout, and no accuracy claim anywhere in this
demo — the SQNR/MSE numbers are open-loop output fidelity of the
hoist/export path on seeded inputs. The suite's ``EXTERNAL_BLOCKED`` items
(real ``lerobot`` checkpoint, ALOHA diffusion checkpoint, closed-loop
environments) are recorded in every summary and rendered in the table.

Stand-in choice (measured on the development host, PYTHONHASHSEED=0, demo
seed 1301 at suite-default sizes, hoist + both exports + independent
rollouts): the DiT stand-in (``aloha_dit_standin``, 256,718 params) bundles
to 452,567 bytes in ~8.1 s recorded wall time with a 589,824-byte FP32
scene cache; the UNet stand-in (``pusht_unet_film_resnet18_standin``,
3,000,130 params) bundles to 4,170,082 bytes in ~13.7 s with a 256-byte
cache (a single 64-dim conditioning vector). The DiT is therefore the default — smaller, faster,
and its K/V scene cache makes the MKT-306 footprint trade-off visible
(589,824 -> 147,456 bytes) — and the UNet stand-in stays selectable via
``standin="pusht_unet_film_resnet18_standin"``.

Availability: ``scene_cache_quantization`` (MKT-306) landed after markat
0.4.1, so an older installed markat rejects the INT8-cache export call.
``run_demo`` checks the installed ``export_hoisted_bundle`` signature: when
the parameter is absent the INT8-cache mode is recorded
``status="unavailable"`` with the reason in ``note`` (all measurement
fields ``None``, never zeros) and the FP32-cache bundle still measures
normally. The rendered table shows the unavailable row explicitly. The
baseline mode needs only long-standing APIs (hoisting and bundle export
predate 0.4.1) and always runs. Invalid arguments (bad ``num_steps``, empty
scene-cache calibration, unknown stand-in, misused sizing kwargs) raise
``ValueError`` before any expensive work — they are never degraded.

Sizing: the defaults are the suite fixture sizes (48x48 cameras, horizon
16), which run in well under a minute on a CPU runtime. ``build_fixture``
size parameters (``d_model``/``action_dim``/``horizon``/``camera_size`` and
the UNet-only ``cond_dim``/``state_dim``/``resnet_widths``/
``unet_channels``) shrink either stand-in to the tiny configuration the CI
smoke test uses.

Import note: the stand-ins live in ``benchmarks/suite_diffusion_policy.py``,
outside the published wheel, so this module bootstraps the repository root
(its parent directory) onto ``sys.path`` and imports the suite by path —
the same reason the notebook clones the repo for this module. ``markat``
is imported *before* the suite because the suite's own bootstrap puts
``<repo>/src`` first on ``sys.path``; caching the installed ``markat`` in
``sys.modules`` first keeps the installed library (PyPI in Colab,
``PYTHONPATH`` locally) authoritative, exactly as in slices 1-2. The demo
reuses the suite's record helpers (``_fresh_inputs``/``_fresh_model``/
``rollout_unhoisted_torch``/``_ort_bundle_rollout``/``_fidelity_record``/
``_artifact_bytes``/``_multistream_events``/``markat_config``) so the demo
measures the identical production path the MKT-402 gates pin.

No timing is ever asserted; ``__main__`` prints one recorded wall-clock
line for the operator's information only.

Run from the repository root::

    python examples/diffusion_demo.py [--standin NAME] [--seed N]
        [--steps K] [--output-dir DIR] [--no-int8-cache]
        [--d-model N] [--action-dim N] [--horizon N] [--camera-size N]
"""

from __future__ import annotations

import argparse
import dataclasses
import inspect
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import torch
import torch.nn as nn

import markat

try:
    from benchmarks.suite_diffusion_policy import (
        EXTERNAL_BLOCKED,
        K_STEPS,
        DiffusionFixture,
        StandinUNetFiLMPolicy,
        _artifact_bytes,
        _fidelity_record,
        _fresh_inputs,
        _fresh_model,
        _multistream_events,
        _ort_bundle_rollout,
        fixture_registry,
        markat_config,
        rollout_unhoisted_torch,
    )
except ImportError as exc:
    raise ImportError(
        "examples/diffusion_demo.py requires the suite stand-ins in "
        "benchmarks/suite_diffusion_policy.py from a markat repo checkout "
        "(clone the repo and run from its root, as the Colab notebook does)"
    ) from exc

from markat.cli import _DemoMultiCamDiTPolicy

__all__ = [
    "DEFAULT_CACHE_CALIBRATION_BATCHES",
    "DEFAULT_NUM_STEPS",
    "DEFAULT_SEED",
    "DEFAULT_STANDIN",
    "STANDINS",
    "DiffusionFixture",
    "build_fixture",
    "build_model",
    "main",
    "render_summary_table",
    "run_demo",
]

DEFAULT_SEED = 1301
#: The suite's rollout length (benchmark K); the demo exports at K=10 by
#: default and ``num_steps`` can select a shorter/longer schedule.
DEFAULT_NUM_STEPS = K_STEPS
#: Seeded invariant-input batches used to calibrate the INT8 scene cache.
DEFAULT_CACHE_CALIBRATION_BATCHES = 8

ALOHA_DIT_STANDIN = "aloha_dit_standin"
PUSHT_UNET_STANDIN = "pusht_unet_film_resnet18_standin"
#: Default first: the DiT stand-in (see the module docstring's measured
#: choice rationale); the UNet stand-in remains selectable.
DEFAULT_STANDIN = ALOHA_DIT_STANDIN
STANDINS: tuple[str, ...] = (ALOHA_DIT_STANDIN, PUSHT_UNET_STANDIN)

_CACHE_MODES: tuple[str, ...] = ("off", "int8")
_LABELS = {
    "off": "FP32 scene cache (off)",
    "int8": 'INT8 scene cache (scene_cache_quantization="int8")',
}

_DIT_ONLY_KWARGS = ("d_model",)
_UNET_ONLY_KWARGS = ("cond_dim", "state_dim", "resnet_widths", "unet_channels")

# Suite-default sizes, used when a size kwarg is None (see build_fixture).
_DIT_DEFAULTS = {"d_model": 128, "action_dim": 14, "horizon": 16, "camera_size": 48}
_UNET_DEFAULTS = {
    "action_dim": 2,
    "state_dim": 2,
    "horizon": 16,
    "cond_dim": 64,
    "camera_size": 48,
    "resnet_widths": (32, 64, 128, 256),
    "unet_channels": (32, 64, 128),
}

# ONNX TensorProto elem_type -> element size in bytes, for the deterministic
# cache-footprint computation from the written scene graph's outputs.
_ELEM_BYTES = {
    1: 4,  # FLOAT
    2: 1,  # UINT8
    3: 1,  # INT8
    4: 2,  # UINT16
    5: 2,  # INT16
    6: 4,  # INT32
    7: 4,  # UINT32
    9: 1,  # BOOL
    10: 2,  # FLOAT16
    11: 8,  # DOUBLE
    12: 8,  # UINT64
    13: 8,  # INT64
}


def _positive_int(name: str, value: Any) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError(f"{name} must be a positive int, got {value!r}")
    return value


def _resolve_size(name: str, value: int | None, default: int) -> int:
    return default if value is None else _positive_int(name, value)


def _resolve_channel_tuple(name: str, value: Any, default: tuple[int, ...]) -> tuple[int, ...]:
    if value is None:
        return default
    resolved = tuple(value) if isinstance(value, (tuple, list)) else ()
    if len(resolved) != len(default) or any(
        not isinstance(item, int) or isinstance(item, bool) or item < 1 for item in resolved
    ):
        raise ValueError(
            f"{name} must be a tuple of {len(default)} positive ints, got {value!r}"
        )
    return resolved


def build_fixture(
    standin: str = DEFAULT_STANDIN,
    *,
    seed: int = DEFAULT_SEED,
    d_model: int | None = None,
    action_dim: int | None = None,
    horizon: int | None = None,
    camera_size: int | None = None,
    cond_dim: int | None = None,
    state_dim: int | None = None,
    resnet_widths: tuple[int, ...] | None = None,
    unet_channels: tuple[int, ...] | None = None,
) -> DiffusionFixture:
    """Resolve one suite stand-in (optionally scaled down) as a fixture.

    With no size parameters this returns the merged suite fixture
    (``benchmarks/suite_diffusion_policy.py``) with only its seed replaced
    by ``seed`` — shapes, builder, head/task labels and provenance notes are
    the suite's. Passing any size parameter builds a scaled fixture at the
    demo's resolved sizes instead (the suite classes themselves, smaller):

    - ``aloha_dit_standin`` (DiT, the default): ``d_model`` (must be
      divisible by 4 — the repo demo builder fixes ``num_heads=4``),
      ``action_dim``, ``horizon``, ``camera_size`` (square cameras; the
      4-camera count is fixed by the builder).
    - ``pusht_unet_film_resnet18_standin`` (UNet): ``action_dim``,
      ``state_dim``, ``horizon``, ``cond_dim``, ``camera_size`` (2 cameras),
      ``resnet_widths`` (4 encoder widths), ``unet_channels`` (3 head
      channels).

    Size parameters for the other stand-in (``d_model`` for the UNet,
    ``cond_dim``/``state_dim``/``resnet_widths``/``unet_channels`` for the
    DiT) raise ``ValueError`` rather than being silently ignored, as do an
    unknown ``standin``, non-positive sizes, and ``d_model`` not divisible
    by 4. The returned fixture's ``seed`` drives both the seeded model
    build (``build_model``) and the seeded inputs (``run_demo``), so a
    fixture fully determines a demo run.
    """
    if standin not in STANDINS:
        raise ValueError(
            f"unknown diffusion stand-in {standin!r}; expected one of {STANDINS}"
        )
    provided = {
        "d_model": d_model,
        "action_dim": action_dim,
        "horizon": horizon,
        "camera_size": camera_size,
        "cond_dim": cond_dim,
        "state_dim": state_dim,
        "resnet_widths": resnet_widths,
        "unet_channels": unet_channels,
    }
    misused = (
        _DIT_ONLY_KWARGS if standin == PUSHT_UNET_STANDIN else _UNET_ONLY_KWARGS
    )
    for name in misused:
        if provided[name] is not None:
            owner = ALOHA_DIT_STANDIN if name in _DIT_ONLY_KWARGS else PUSHT_UNET_STANDIN
            raise ValueError(
                f"{name} is only used for the {owner} stand-in, not {standin!r}"
            )

    base = fixture_registry()[standin]
    if all(value is None for value in provided.values()):
        return dataclasses.replace(base, seed=seed)

    if standin == ALOHA_DIT_STANDIN:
        d_model_resolved = _resolve_size("d_model", d_model, _DIT_DEFAULTS["d_model"])
        if d_model_resolved % 4 != 0:
            raise ValueError(
                f"d_model ({d_model_resolved}) must be divisible by 4 "
                "(the DiT builder fixes num_heads=4)"
            )
        action_dim_resolved = _resolve_size(
            "action_dim", action_dim, _DIT_DEFAULTS["action_dim"]
        )
        horizon_resolved = _resolve_size("horizon", horizon, _DIT_DEFAULTS["horizon"])
        camera_resolved = _resolve_size(
            "camera_size", camera_size, _DIT_DEFAULTS["camera_size"]
        )

        def build_dit(
            _d_model: int = d_model_resolved,
            _horizon: int = horizon_resolved,
            _action_dim: int = action_dim_resolved,
        ) -> nn.Module:
            return _DemoMultiCamDiTPolicy(
                d_model=_d_model, action_horizon=_horizon, action_dim=_action_dim
            ).eval()

        return DiffusionFixture(
            name=f"{standin}_scaled",
            head_kind=base.head_kind,
            task_label=base.task_label,
            seed=seed,
            build=build_dit,
            input_shapes=(
                (1, horizon_resolved, action_dim_resolved),
                (1,),
                *((1, 3, camera_resolved, camera_resolved),) * 4,
            ),
            notes=(
                f"scaled stand-in: repo demo builder "
                f"markat.cli._DemoMultiCamDiTPolicy at demo sizing "
                f"(d_model={d_model_resolved}, action_dim={action_dim_resolved}, "
                f"horizon={horizon_resolved}, 4 cameras "
                f"{camera_resolved}x{camera_resolved}), randomly initialized"
            ),
        )

    action_dim_resolved = _resolve_size(
        "action_dim", action_dim, _UNET_DEFAULTS["action_dim"]
    )
    state_dim_resolved = _resolve_size("state_dim", state_dim, _UNET_DEFAULTS["state_dim"])
    horizon_resolved = _resolve_size("horizon", horizon, _UNET_DEFAULTS["horizon"])
    cond_dim_resolved = _resolve_size("cond_dim", cond_dim, _UNET_DEFAULTS["cond_dim"])
    camera_resolved = _resolve_size(
        "camera_size", camera_size, _UNET_DEFAULTS["camera_size"]
    )
    widths_resolved = _resolve_channel_tuple(
        "resnet_widths", resnet_widths, _UNET_DEFAULTS["resnet_widths"]
    )
    channels_resolved = _resolve_channel_tuple(
        "unet_channels", unet_channels, _UNET_DEFAULTS["unet_channels"]
    )

    def build_unet(
        _action_dim: int = action_dim_resolved,
        _state_dim: int = state_dim_resolved,
        _horizon: int = horizon_resolved,
        _cond_dim: int = cond_dim_resolved,
        _widths: tuple[int, ...] = widths_resolved,
        _channels: tuple[int, ...] = channels_resolved,
    ) -> nn.Module:
        return StandinUNetFiLMPolicy(
            action_dim=_action_dim,
            state_dim=_state_dim,
            horizon=_horizon,
            cond_dim=_cond_dim,
            resnet_widths=_widths,
            unet_channels=_channels,
        ).eval()

    return DiffusionFixture(
        name=f"{standin}_scaled",
        head_kind=base.head_kind,
        task_label=base.task_label,
        seed=seed,
        build=build_unet,
        input_shapes=(
            (1, action_dim_resolved, horizon_resolved),
            (1,),
            (1, 3, camera_resolved, camera_resolved),
            (1, 3, camera_resolved, camera_resolved),
            (1, state_dim_resolved),
        ),
        notes=(
            f"scaled stand-in: suite StandinUNetFiLMPolicy at demo sizing "
            f"(action_dim={action_dim_resolved}, state_dim={state_dim_resolved}, "
            f"horizon={horizon_resolved}, cond_dim={cond_dim_resolved}, "
            f"resnet_widths={widths_resolved}, unet_channels={channels_resolved}, "
            f"2 cameras {camera_resolved}x{camera_resolved}), randomly initialized"
        ),
    )


def build_model(
    fixture: DiffusionFixture | None = None,
    *,
    standin: str = DEFAULT_STANDIN,
    seed: int = DEFAULT_SEED,
    d_model: int | None = None,
    action_dim: int | None = None,
    horizon: int | None = None,
    camera_size: int | None = None,
    cond_dim: int | None = None,
    state_dim: int | None = None,
    resnet_widths: tuple[int, ...] | None = None,
    unet_channels: tuple[int, ...] | None = None,
) -> nn.Module:
    """Build the fixture's randomly initialized policy in eval mode on CPU.

    When ``fixture`` is given it wins (``standin``/``seed``/size parameters
    are ignored); otherwise the fixture is resolved via ``build_fixture``.
    The build is seeded with the fixture's seed (the suite's
    ``_fresh_model``), so the weights — and, through ``run_demo``'s seeded
    inputs, the whole demo — are reproducible. There is no checkpoint and
    no network access: both stand-ins are random-init mechanics demos.
    """
    if fixture is None:
        fixture = build_fixture(
            standin,
            seed=seed,
            d_model=d_model,
            action_dim=action_dim,
            horizon=horizon,
            camera_size=camera_size,
            cond_dim=cond_dim,
            state_dim=state_dim,
            resnet_widths=resnet_widths,
            unet_channels=unet_channels,
        )
    return _fresh_model(fixture)


def _graph_cache_info(path: Path) -> dict[str, Any]:
    """Deterministic cache footprint/node count from a written ONNX graph.

    The footprint sums ``numel * elem_bytes`` over the scene graph's output
    value-infos using the graph's own declared element types and shapes —
    for the INT8-cache bundle those outputs are INT8 (1 byte/elem), for the
    FP32-cache bundle FLOAT (4 bytes/elem) — so the byte counts are exact
    functions of the written artifacts, never estimates. Node counts are
    likewise counted in the written file (the export report's totals do
    not include the MKT-306 boundary nodes spliced in afterwards).
    """
    try:
        import onnx
    except ImportError as exc:
        raise ImportError("onnx is required to inspect the exported bundle") from exc
    proto = onnx.load(str(path), load_external_data=False)
    try:
        footprint = 0
        elem_types: list[int] = []
        for output in proto.graph.output:
            tensor_type = output.type.tensor_type
            elem_types.append(int(tensor_type.elem_type))
            if tensor_type.elem_type not in _ELEM_BYTES:
                raise ValueError(
                    f"unsupported ONNX elem_type {tensor_type.elem_type} on "
                    f"scene output {output.name!r} in {path}"
                )
            numel = 1
            for dim in tensor_type.shape.dim:
                if dim.dim_value < 1:
                    raise ValueError(
                        f"scene output {output.name!r} in {path} has a "
                        f"non-static shape dimension; cache footprint is "
                        f"only defined for static shapes"
                    )
                numel *= dim.dim_value
            footprint += numel * _ELEM_BYTES[tensor_type.elem_type]
        return {
            "cache_footprint_bytes": footprint,
            "cache_elem_types": elem_types,
            "graph_nodes": len(proto.graph.node),
        }
    finally:
        del proto


def _unavailable_int8_config() -> dict[str, Any]:
    """Per-mode record for an installed markat without MKT-306.

    Every measurement field is ``None`` (never a zero that could be
    misread as a measurement); the reason travels in ``note`` so the
    rendered table and any caller can show exactly why this mode did not
    run — the slice-2 unavailable-row convention.
    """
    return {
        "name": "int8",
        "label": _LABELS["int8"],
        "status": "unavailable",
        "note": (
            f"installed markat lacks scene_cache_quantization (the INT8 "
            f"scene cache requires a release containing MKT-306; installed "
            f"{markat.__version__}); the FP32-cache bundle still measured"
        ),
        "scene_bytes": None,
        "step_bytes": None,
        "bundle_bytes": None,
        "scene_nodes": None,
        "step_nodes": None,
        "cache_footprint_bytes": None,
        "cache_elem_types": [],
        "cache_tensor_shapes": [],
        "scene_cache_quantization": None,
        "scene_checker_passed": None,
        "step_checker_passed": None,
        "ort_outputs_finite": None,
        "ort_vs_fp32": None,
        "internal_ort_sqnr_db": None,
        "bundle_dir": None,
        "scene_path": None,
        "step_path": None,
        "schedule_path": None,
    }


def _bundle_record(
    mode: str,
    bundle: Any,
    reference: torch.Tensor,
    invariant_inputs: Any,
    init_action: torch.Tensor,
    *,
    num_steps: int,
) -> dict[str, Any]:
    """Measure one exported bundle: bytes, file nodes, cache footprint, parity.

    Parity is computed in fresh independent ONNX Runtime sessions here
    (scene once + step K times, via the suite's rollout helper), on top of
    the exporter's own internal ORT verification whose SQNR is recorded
    separately as ``internal_ort_sqnr_db``.
    """
    if not (
        bundle.scene_export_report.onnx_checker_passed
        and bundle.step_export_report.onnx_checker_passed
    ):
        raise RuntimeError(
            f"bundle export ({mode}) failed the ONNX checker: {bundle.scene_onnx_path}"
        )
    schedule = json.loads(bundle.schedule_json_path.read_text(encoding="utf-8"))
    if schedule.get("num_steps") != num_steps:
        raise RuntimeError(
            f"bundle schedule num_steps={schedule.get('num_steps')!r}, "
            f"expected {num_steps}"
        )
    scene_info = _graph_cache_info(bundle.scene_onnx_path)
    step_info = _graph_cache_info(bundle.step_onnx_path)
    ort_out = _ort_bundle_rollout(
        bundle.scene_onnx_path,
        bundle.step_onnx_path,
        init_action,
        invariant_inputs,
        num_steps=num_steps,
    )
    scene_bytes = _artifact_bytes(bundle.scene_onnx_path)
    step_bytes = _artifact_bytes(bundle.step_onnx_path)
    internal = bundle.ort_rollout_fidelity
    return {
        "name": mode,
        "label": _LABELS[mode],
        "status": "ok",
        "note": None,
        "scene_bytes": scene_bytes,
        "step_bytes": step_bytes,
        "bundle_bytes": scene_bytes + step_bytes,
        "scene_nodes": scene_info["graph_nodes"],
        "step_nodes": step_info["graph_nodes"],
        "cache_footprint_bytes": scene_info["cache_footprint_bytes"],
        "cache_elem_types": scene_info["cache_elem_types"],
        "cache_tensor_shapes": [
            list(entry["shape"]) for entry in schedule["scene_cache_tensors"]
        ],
        "scene_cache_quantization": schedule.get("scene_cache_quantization"),
        "scene_checker_passed": bool(bundle.scene_export_report.onnx_checker_passed),
        "step_checker_passed": bool(bundle.step_export_report.onnx_checker_passed),
        "ort_outputs_finite": bool(torch.isfinite(ort_out).all().item()),
        "ort_vs_fp32": _fidelity_record(reference, ort_out),
        "internal_ort_sqnr_db": (
            float(internal.sqnr_db) if internal is not None else None
        ),
        "bundle_dir": str(bundle.output_dir),
        "scene_path": str(bundle.scene_onnx_path),
        "step_path": str(bundle.step_onnx_path),
        "schedule_path": str(bundle.schedule_json_path),
    }


def run_demo(
    model: nn.Module | None = None,
    fixture: DiffusionFixture | None = None,
    *,
    standin: str = DEFAULT_STANDIN,
    seed: int = DEFAULT_SEED,
    num_steps: int = DEFAULT_NUM_STEPS,
    include_int8_cache: bool = True,
    num_cache_calibration_batches: int = DEFAULT_CACHE_CALIBRATION_BATCHES,
    output_dir: str | Path | None = None,
    d_model: int | None = None,
    action_dim: int | None = None,
    horizon: int | None = None,
    camera_size: int | None = None,
    cond_dim: int | None = None,
    state_dim: int | None = None,
    resnet_widths: tuple[int, ...] | None = None,
    unet_channels: tuple[int, ...] | None = None,
) -> dict[str, Any]:
    """Hoist + bundle-export one stand-in at ``num_steps``; return observables.

    The reference is the FP32 PyTorch *unhoisted* rollout (``init`` action
    integrated through the original policy for ``num_steps`` Euler steps,
    re-encoding the scene every step) on the fixture's seeded inputs.
    The policy is hoisted once (``markat.hoist_loop_invariant_conditioning``
    with the suite's robotics config; vectorization of the shared camera
    stems happens inside that simplification, and its rewrite events are
    recorded), then the same hoisted rollout is exported with the FP32
    scene cache and — unless ``include_int8_cache=False`` — with the
    calibrated INT8 scene cache. Calibration batches for the INT8 cache
    are seeded invariant-input tuples from a dedicated generator
    (``fixture.seed + 999``), independent of the evaluation inputs.

    Args:
        model: Optional caller-built policy (used as-is, switched to eval
            mode). It must match ``fixture``'s builder/shapes (e.g. built
            via ``build_model(fixture)``); a mismatch surfaces as the
            underlying hoist/export error. When ``None``, the model is
            built fresh from the fixture (seeded, random init).
        fixture: Optional resolved fixture (see ``build_fixture``). When
            given it wins over ``standin``/``seed``/size parameters.
        standin: Suite stand-in name; ignored when ``fixture`` is given.
            Defaults to the DiT stand-in (measured choice, see docstring).
        seed: Fixture seed when ``fixture`` is not given; ignored otherwise.
        num_steps: Rollout/bundle schedule length K (must be an int >= 1).
        include_int8_cache: Also export and measure the MKT-306 INT8-cache
            bundle. On a markat without ``scene_cache_quantization`` that
            mode is recorded unavailable instead of failing (see module
            docstring); the FP32-cache bundle always measures.
        num_cache_calibration_batches: Number of seeded calibration batches
            for the INT8 scene cache (must be an int >= 1; calibrated
            scales need at least one observed cache).
        output_dir: Directory for the written bundles (``off/`` and
            ``int8/`` subdirectories). When ``None``, a fresh temporary
            directory is created and its paths are reported (contents
            persist for the session).
        d_model/action_dim/horizon/camera_size/cond_dim/state_dim/
            resnet_widths/unet_channels: Fixture sizing, forwarded to
            ``build_fixture`` (only used when ``fixture`` is ``None``).

    Returns:
        Summary dict with stand-in provenance (fixture name, head/task
        labels, notes, seed, input/action/output shapes), the hoisted-vs-
        unhoisted fidelity, FLOP-reduction ratio, multistream rule names,
        the suite's ``EXTERNAL_BLOCKED`` list verbatim, and a ``configs``
        mapping cache mode (``"off"``/``"int8"``) to per-mode observables:
        status/note, artifact bytes, written-file node counts, cache
        footprint bytes + element types + tensor shapes, the schedule's
        scene-cache-quantization record (``None`` for off), checker/finite
        flags, independent-ORT rollout fidelity vs FP32 torch, the
        exporter's internal ORT-verification SQNR, and artifact paths.
    """
    # Validate cheap arguments before building or simplifying anything:
    # bad K / empty calibration are caller errors, never degraded modes.
    if (
        isinstance(num_steps, bool)
        or not isinstance(num_steps, int)
        or num_steps < 1
    ):
        raise ValueError(f"num_steps must be an int >= 1, got {num_steps!r}")
    if (
        isinstance(num_cache_calibration_batches, bool)
        or not isinstance(num_cache_calibration_batches, int)
        or num_cache_calibration_batches < 1
    ):
        raise ValueError(
            "num_cache_calibration_batches must be an int >= 1 (scene-cache "
            f"calibration requires at least one batch), got "
            f"{num_cache_calibration_batches!r}"
        )

    if fixture is None:
        fixture = build_fixture(
            standin,
            seed=seed,
            d_model=d_model,
            action_dim=action_dim,
            horizon=horizon,
            camera_size=camera_size,
            cond_dim=cond_dim,
            state_dim=state_dim,
            resnet_widths=resnet_widths,
            unet_channels=unet_channels,
        )
    if model is None:
        model = _fresh_model(fixture)
    model.eval()

    inputs = _fresh_inputs(fixture)
    init_action = inputs[0]
    invariant_inputs = inputs[2:]
    reference = rollout_unhoisted_torch(
        model, init_action, invariant_inputs, num_steps=num_steps
    )

    out_dir = (
        Path(output_dir)
        if output_dir is not None
        else Path(tempfile.mkdtemp(prefix="markat_diffusion_demo_"))
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = markat_config()
    rollout, hoist_report = markat.hoist_loop_invariant_conditioning(
        model,
        example_step_inputs=inputs,
        varying_inputs=(0, 1),
        num_steps=num_steps,
        config=cfg,
    )
    with torch.no_grad():
        hoisted_out = rollout.rollout_euler(
            init_action.clone(), *invariant_inputs, num_steps=num_steps
        )
    hoisted_fidelity = _fidelity_record(reference, hoisted_out)

    configs: dict[str, Any] = {}
    bundle_off = markat.export_hoisted_bundle(
        rollout,
        init_action=init_action,
        invariant_scene_inputs=invariant_inputs,
        output_dir=out_dir / "off",
        target_backend=cfg.target_backend,
        verify_ort_rollout=True,
    )
    configs["off"] = _bundle_record(
        "off", bundle_off, reference, invariant_inputs, init_action,
        num_steps=num_steps,
    )

    if include_int8_cache:
        export_params = inspect.signature(markat.export_hoisted_bundle).parameters
        if "scene_cache_quantization" not in export_params:
            configs["int8"] = _unavailable_int8_config()
        else:
            generator = torch.Generator()
            generator.manual_seed(fixture.seed + 999)
            calibration_batches = [
                tuple(
                    torch.randn(shape, generator=generator)
                    for shape in fixture.input_shapes[2:]
                )
                for _ in range(num_cache_calibration_batches)
            ]
            bundle_int8 = markat.export_hoisted_bundle(
                rollout,
                init_action=init_action,
                invariant_scene_inputs=invariant_inputs,
                output_dir=out_dir / "int8",
                target_backend=cfg.target_backend,
                verify_ort_rollout=True,
                scene_cache_quantization="int8",
                scene_cache_calibration_batches=calibration_batches,
            )
            configs["int8"] = _bundle_record(
                "int8", bundle_int8, reference, invariant_inputs, init_action,
                num_steps=num_steps,
            )

    return {
        "model": type(model).__name__,
        "fixture": fixture.name,
        "head_kind": fixture.head_kind,
        "task_label": fixture.task_label,
        "stand_in": True,
        "notes": fixture.notes,
        "seed": fixture.seed,
        "num_steps": num_steps,
        "input_shapes": [list(shape) for shape in fixture.input_shapes],
        "action_shape": list(init_action.shape),
        "output_shape": list(reference.shape),
        "hoisted_scene_ops": int(hoist_report.hoisted_call_ops),
        "hoisted_step_ops": int(hoist_report.step_call_ops),
        "rollout_flop_reduction_ratio": float(
            hoist_report.rollout_flop_reduction_ratio
        ),
        "multistream_scene_rules": [
            event["rule_name"]
            for event in _multistream_events(hoist_report.scene_encoder_report)
        ],
        "multistream_step_rules": [
            event["rule_name"]
            for event in _multistream_events(hoist_report.denoise_step_report)
        ],
        "hoisted_vs_unhoisted": hoisted_fidelity,
        "include_int8_cache": bool(include_int8_cache),
        "num_cache_calibration_batches": (
            num_cache_calibration_batches if include_int8_cache else 0
        ),
        "external_blocked": list(EXTERNAL_BLOCKED),
        "config_modes": [mode for mode in _CACHE_MODES if mode in configs],
        "configs": configs,
    }


def render_summary_table(summary: dict[str, Any]) -> str:
    """Format a ``run_demo`` summary as compact Markdown tables + honesty notes."""
    lines = [
        "| Metric | Value |",
        "|---|---|",
        f"| Stand-in fixture | {summary['fixture']} |",
        f"| Model | {summary['model']} |",
        f"| Head / task | {summary['head_kind']} / {summary['task_label']} |",
        f"| K (rollout steps) | {summary['num_steps']} |",
        f"| Seed | {summary['seed']} |",
        f"| Input shapes | {summary['input_shapes']} |",
        f"| Output shape | {summary['output_shape']} |",
        f"| Hoisted vs unhoisted SQNR (dB) | {summary['hoisted_vs_unhoisted']['sqnr_db']:.2f} |",
        f"| Rollout FLOP reduction | {summary['rollout_flop_reduction_ratio'] * 100:.1f}% |",
        f"| Cache calibration batches | {summary['num_cache_calibration_batches']} |",
        "",
        "| Scene cache | Bundle bytes | Scene nodes | Step nodes | "
        "Cache footprint (bytes) | Rollout SQNR vs FP32 (dB) | MSE | Cosine | "
        "Max abs diff | Checker | ORT finite |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for mode in summary["config_modes"]:
        cfg = summary["configs"][mode]
        if cfg.get("status") == "unavailable":
            # Explicit unavailable row: the word, never zeros that
            # could be misread as measurements.
            lines.append(
                f"| {cfg['label']} | unavailable | unavailable | unavailable | "
                "unavailable | unavailable | unavailable | unavailable | "
                "unavailable | unavailable | unavailable |"
            )
        else:
            fidelity = cfg["ort_vs_fp32"]
            lines.append(
                f"| {cfg['label']} | {cfg['bundle_bytes']:,} | "
                f"{cfg['scene_nodes']} | {cfg['step_nodes']} | "
                f"{cfg['cache_footprint_bytes']:,} | "
                f"{fidelity['sqnr_db']:.2f} | {fidelity['mse']:.6g} | "
                f"{fidelity['cosine_similarity']:.6f} | "
                f"{fidelity['max_abs_error']:.4f} | "
                f"{cfg['scene_checker_passed'] and cfg['step_checker_passed']} | "
                f"{cfg['ort_outputs_finite']} |"
            )
    for mode in summary["config_modes"]:
        cfg = summary["configs"][mode]
        if cfg.get("status") == "unavailable":
            lines.append("")
            lines.append(f"- {cfg['label']}: {cfg['note']}")
    lines += [
        "",
        "- Stand-in with randomly initialized weights: open-loop export "
        "fidelity on seeded inputs only — no closed-loop task success and "
        "no trained-checkpoint accuracy is claimed.",
        "- Blocked on external artifacts (carried from the MKT-402 suite):",
    ]
    for item in summary["external_blocked"]:
        lines.append(f"  - {item}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="diffusion_demo",
        description=(
            "Diffusion-policy stand-in -> loop-invariant hoist -> K-step "
            "hoisted bundle (FP32 vs INT8 scene cache) + independent ONNX "
            "Runtime rollout parity, with deterministic observables."
        ),
    )
    parser.add_argument(
        "--standin",
        choices=list(STANDINS),
        default=DEFAULT_STANDIN,
        help=(
            "suite stand-in to bundle (default: %(default)s, the measured "
            "faster/CPU-friendlier choice; the UNet stand-in is optional)"
        ),
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--steps",
        type=int,
        default=DEFAULT_NUM_STEPS,
        help="rollout/bundle schedule length K (default: %(default)s)",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="directory for written bundles (default: a fresh temporary directory)",
    )
    parser.add_argument(
        "--no-int8-cache",
        action="store_true",
        help="only export the FP32-cache bundle (skip the INT8-cache mode)",
    )
    parser.add_argument("--d-model", type=int, default=None, help="DiT d_model override")
    parser.add_argument("--action-dim", type=int, default=None, help="action_dim override")
    parser.add_argument("--horizon", type=int, default=None, help="action horizon override")
    parser.add_argument(
        "--camera-size", type=int, default=None, help="square camera size override"
    )
    args = parser.parse_args(argv)

    started = time.perf_counter()
    summary = run_demo(
        standin=args.standin,
        seed=args.seed,
        num_steps=args.steps,
        include_int8_cache=not args.no_int8_cache,
        output_dir=args.output_dir,
        d_model=args.d_model,
        action_dim=args.action_dim,
        horizon=args.horizon,
        camera_size=args.camera_size,
    )
    elapsed = time.perf_counter() - started
    print(render_summary_table(summary))
    for mode in summary["config_modes"]:
        cfg = summary["configs"][mode]
        if cfg.get("status") == "unavailable":
            print(f"{mode} bundle: unavailable ({cfg['note']})")
        else:
            print(f"{mode} bundle: {cfg['bundle_dir']}")
    # Recorded-only operator information: machine-dependent, never asserted.
    print(f"Recorded wall time: {elapsed:.1f}s (machine-dependent; recorded only)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
