#!/usr/bin/env python3
# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""MKT-1833: Headless Multi-Backend Speedup Gate & Colab CLI/MCP Runner.

Compares ``Baseline .onnx`` (Option 0), ``Legacy AOT .onnx`` (scalar-cost AOT),
and ``markat resolve .onnx`` across selected corpus and AV trajectory models
using :data:`markat.benchmark.oracle.ORACLE_PRESETS` (``cpu_mlas``,
``cpu_openvino``, ``gpu_cuda``, ``gpu_trt``, ``tpu_xla``).

Supports:
* Local execution on CPU/GPU/TPU backends via :func:`create_oracle` (or
  :class:`MockRuntimeOracle` with ``--oracle mock`` for deterministic smoke runs).
* Headless ``google-colab-cli`` dispatch (``--dispatch colab --gpu T4|L4|G4|A100|H100``
  or ``--dispatch colab --tpu v5e1|v6e1``) with ``colab usage`` preflight,
  ``colab new`` / ``colab upload`` / ``colab exec`` / ``colab download`` /
  ``colab stop`` (or ``colab run``) and automatic VM teardown.
* Emitting a structured ``markat-hw-speedup-proof/v1`` JSON proof + Markdown
  report with per-model p50/p95/p99 latencies, Welch's t-test and bootstrap
  confidence intervals, speedup ratios, and ``--strict`` / ``--verify-proof``
  validation verifying zero statistically significant regressions vs. Baseline.

See ``docs/hw-speedup-gate.md`` for both automated ``google-colab-cli`` sweeps
and interactive profiling via ``colab-mcp``.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import importlib.util
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import tempfile
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
for _path in (ROOT / "src", ROOT / "tests", ROOT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

_AV_SUITE_SPEC = importlib.util.spec_from_file_location(
    "suite_av_trajectory", ROOT / "benchmarks" / "suite_av_trajectory.py"
)
assert _AV_SUITE_SPEC is not None and _AV_SUITE_SPEC.loader is not None
_AV_SUITE = importlib.util.module_from_spec(_AV_SUITE_SPEC)
sys.modules[_AV_SUITE_SPEC.name] = _AV_SUITE
_AV_SUITE_SPEC.loader.exec_module(_AV_SUITE)

AvTrajectoryPredictor = _AV_SUITE.AvTrajectoryPredictor
_select_legacy_aot_choices = _AV_SUITE._select_legacy_aot_choices
make_av_example_inputs = _AV_SUITE.make_av_example_inputs
from corpus.builders import CORPUS  # noqa: E402
from markat.benchmark.oracle import (  # noqa: E402
    LatencyComparison,
    LatencyStats,
    MockRuntimeOracle,
    ORACLE_PRESETS,
    RuntimeOracle,
    compare_latencies,
    compute_latency_stats,
    create_oracle,
    unwrap_oracle,
)
from markat.ponnx import export_ponnx, materialize_onnx, validate_ponnx  # noqa: E402
from markat.ponnx.materializer import (  # noqa: E402
    EXTERNAL_DATA_THRESHOLD_BYTES,
    estimate_proto_bytes,
)
from markat.resolve import canonical_model_hash, resolve_ponnx  # noqa: E402
from markat.resolve.trt import is_trt_backend, resolve_trt_cache_dir  # noqa: E402

PROOF_SCHEMA = "markat-hw-speedup-proof/v1"
VALID_PRESETS: tuple[str, ...] = tuple(ORACLE_PRESETS.keys())
VALID_COLAB_GPUS: tuple[str, ...] = ("T4", "L4", "G4", "A100", "H100")
VALID_COLAB_TPUS: tuple[str, ...] = ("v5e1", "v6e1")
DEFAULT_MODELS: tuple[str, ...] = (
    "av_trajectory",
    "vision_resnet_like",
    "attention_vit_mha_stack",
    "mixer_shared_qkv_dag",
)
DEFAULT_ALPHA = 0.05


class ProofValidationError(ValueError):
    """Raised when a ``markat-hw-speedup-proof/v1`` payload fails validation."""


@dataclass(frozen=True)
class ModelSpec:
    """Named model specification for the hardware speedup gate."""

    name: str
    family: str
    seed: int
    build: Callable[[], nn.Module]
    make_inputs: Callable[[int], tuple[torch.Tensor, ...]]


def list_available_models() -> tuple[str, ...]:
    """Return all model names supported by :func:`get_model_spec`."""
    return ("av_trajectory", *CORPUS.keys())


def get_model_spec(name: str) -> ModelSpec:
    """Resolve a model name to its :class:`ModelSpec`."""
    if name == "av_trajectory":
        return ModelSpec(
            name="av_trajectory",
            family="av_trajectory",
            seed=0,
            build=lambda: AvTrajectoryPredictor().eval(),
            make_inputs=lambda seed: make_av_example_inputs(seed=seed),
        )
    if name in CORPUS:
        entry = CORPUS[name]

        def _make_corpus_inputs(seed: int) -> tuple[torch.Tensor, ...]:
            gen = torch.Generator().manual_seed(seed)
            return tuple(
                torch.randn(*shape, generator=gen, dtype=torch.float32)
                for shape in entry.input_shapes
            )

        return ModelSpec(
            name=entry.name,
            family=entry.family,
            seed=entry.seed,
            build=entry.build,
            make_inputs=_make_corpus_inputs,
        )
    raise ValueError(
        f"Unknown model {name!r}; expected 'av_trajectory' or a CORPUS entry "
        f"(e.g. {', '.join(DEFAULT_MODELS)})"
    )


def _probe_git_sha(cwd: Path | None = None) -> str:
    """Return the current 40-char git SHA, or ``'unknown'`` outside git."""
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(cwd or ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return "unknown"
    sha = proc.stdout.strip()
    if proc.returncode == 0 and sha:
        return sha
    return "unknown"


def _stats_to_dict(stats: LatencyStats) -> dict[str, Any]:
    return {
        "p50_ms": float(stats.p50_ms),
        "p95_ms": float(stats.p95_ms),
        "p99_ms": float(stats.p99_ms),
        "mean_ms": float(stats.mean_ms),
        "std_ms": float(stats.std_ms),
        "ci_low_ms": float(stats.ci_low_ms),
        "ci_high_ms": float(stats.ci_high_ms),
        "num_samples": int(stats.num_samples),
    }


def _comparison_to_dict(comp: LatencyComparison) -> dict[str, Any]:
    return {
        "baseline_mean_ms": float(comp.baseline_mean_ms),
        "candidate_mean_ms": float(comp.candidate_mean_ms),
        "diff_ms": float(comp.diff_ms),
        "speedup": float(comp.speedup),
        "t_statistic": float(comp.t_statistic),
        "degrees_of_freedom": float(comp.degrees_of_freedom),
        "p_value": float(comp.p_value),
        "ci_low_ms": float(comp.ci_low_ms),
        "ci_high_ms": float(comp.ci_high_ms),
        "alpha": float(comp.alpha),
        "is_significant": bool(comp.is_significant),
        "is_faster": bool(comp.is_faster),
        "method": str(comp.method),
    }


def _is_statistically_significant_regression(comp: LatencyComparison) -> bool:
    """Return True iff *comp* shows a statistically significant slowdown."""
    return bool(comp.is_significant and not comp.is_faster and comp.diff_ms > 0.0)


def _bind_input_feed(
    onnx_model: Any,
    inputs: tuple[torch.Tensor, ...],
) -> dict[str, np.ndarray]:
    init_names = {init.name for init in onnx_model.graph.initializer if init.name}
    graph_inputs = [vi for vi in onnx_model.graph.input if vi.name not in init_names]
    if len(graph_inputs) != len(inputs):
        raise ValueError(
            f"Input arity mismatch: ONNX graph expects {len(graph_inputs)}, "
            f"got {len(inputs)}"
        )
    return {
        vi.name: tensor.detach().cpu().numpy()
        for vi, tensor in zip(graph_inputs, inputs)
    }


def _compute_output_parity(
    ref_outputs: Sequence[np.ndarray],
    cand_outputs: Sequence[np.ndarray],
) -> tuple[float, float, bool]:
    """Compute strict per-output parity ``(min_sqnr_db, min_cosine, all_finite)``."""
    if not ref_outputs or len(ref_outputs) != len(cand_outputs):
        return (float("-inf"), 0.0, False)
    min_sqnr = 150.0
    min_cos = 1.0
    for ref_arr, cand_arr in zip(ref_outputs, cand_outputs):
        ref_np = np.asarray(ref_arr)
        cand_np = np.asarray(cand_arr)
        ref_is_float = bool(np.issubdtype(ref_np.dtype, np.floating))
        cand_is_float = bool(np.issubdtype(cand_np.dtype, np.floating))
        if ref_is_float != cand_is_float:
            return (float("-inf"), 0.0, False)
        if not ref_is_float:
            if ref_np.dtype != cand_np.dtype or ref_np.shape != cand_np.shape or not bool(
                np.array_equal(ref_np, cand_np)
            ):
                return (float("-inf"), 0.0, False)
            continue
        r = ref_np.astype(np.float64, copy=False).reshape(-1)
        g = cand_np.astype(np.float64, copy=False).reshape(-1)
        if r.shape != g.shape or not (
            bool(np.isfinite(r).all()) and bool(np.isfinite(g).all())
        ):
            return (float("-inf"), 0.0, False)
        diff = r - g
        sig_pow = float(np.dot(r, r))
        noise_pow = float(np.dot(diff, diff))
        sqnr = (
            150.0
            if noise_pow == 0.0
            else float(10.0 * math.log10(max(sig_pow, 1e-30) / noise_pow))
        )
        denom = float(np.linalg.norm(r) * np.linalg.norm(g))
        cos = 1.0 if denom == 0.0 else float(np.dot(r, g) / denom)
        min_sqnr = min(min_sqnr, sqnr)
        min_cos = min(min_cos, cos)
    return (min_sqnr, min_cos, True)


def _save_model_to_temp_if_large(
    model: Any,
    tmp_dir: Path,
    stem: str,
) -> Any:
    """Return *model* directly when small, else a saved external-data ``.onnx`` path."""
    if estimate_proto_bytes(model) < EXTERNAL_DATA_THRESHOLD_BYTES:
        return model
    import onnx

    out_path = tmp_dir / f"{stem}.onnx"
    clone = onnx.ModelProto()
    clone.CopyFrom(model)
    onnx.save_model(
        clone,
        str(out_path),
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location=f"{stem}.onnx.data",
        size_threshold=1024,
    )
    return out_path


_GIT_SHA_RE = re.compile(r"^[0-9a-fA-F]{40}$")


def _paired_interleaved_benchmark(
    oracle: RuntimeOracle,
    base_target: Any,
    cand_target: Any,
    feed: dict[str, np.ndarray],
    *,
    warmup_iters: int,
    timed_iters: int,
    alpha: float,
    seed: int,
) -> tuple[LatencyStats, LatencyStats]:
    """Benchmark ``(base, cand)`` in alternating order to cancel thermal/boost drift."""
    live_oracle = unwrap_oracle(oracle)
    base_samples: list[float] = []
    cand_samples: list[float] = []
    for idx in range(timed_iters):
        if idx % 2 == 0:
            bs = live_oracle.benchmark(base_target, feed, warmup_iters=warmup_iters, timed_iters=1)
            cs = live_oracle.benchmark(cand_target, feed, warmup_iters=warmup_iters, timed_iters=1)
        else:
            cs = live_oracle.benchmark(cand_target, feed, warmup_iters=warmup_iters, timed_iters=1)
            bs = live_oracle.benchmark(base_target, feed, warmup_iters=warmup_iters, timed_iters=1)
        base_samples.extend(bs.samples_ms if bs.samples_ms else (float(bs.p50_ms),))
        cand_samples.extend(cs.samples_ms if cs.samples_ms else (float(cs.p50_ms),))
    return (
        compute_latency_stats(base_samples, alpha=alpha, seed=seed),
        compute_latency_stats(cand_samples, alpha=alpha, seed=seed),
    )


def _run_outputs_strict(
    target: Any,
    feed: dict[str, np.ndarray],
    oracle: RuntimeOracle,
    preset_name: str,
) -> list[np.ndarray]:
    live_oracle = unwrap_oracle(oracle)
    run_fn = getattr(live_oracle, "run_outputs", None)
    if callable(run_fn):
        return [np.asarray(o) for o in run_fn(target, feed)]
    if isinstance(live_oracle, MockRuntimeOracle):
        if ORACLE_PRESETS[preset_name].ep_name != "CPUExecutionProvider":
            raise RuntimeError(
                f"MockRuntimeOracle cannot execute parity check for non-CPU preset {preset_name!r}"
            )
        import onnxruntime as ort

        src = target.SerializeToString() if hasattr(target, "SerializeToString") else str(target)
        sess = ort.InferenceSession(src, providers=["CPUExecutionProvider"])
        return [np.asarray(o) for o in sess.run(None, feed)]
    import onnxruntime as ort

    providers = getattr(live_oracle, "providers", None) or [ORACLE_PRESETS[preset_name].ep_name]
    primary_ep = providers[0][0] if isinstance(providers[0], tuple) else providers[0]
    if primary_ep == "OpenVINOExecutionProvider":
        from markat.backends.probe import maybe_add_openvino_win_libs

        maybe_add_openvino_win_libs([primary_ep])
    from markat.benchmark.runner import _clone_session_options

    raw_cfg = getattr(live_oracle, "session_config_entries", None)
    cfg_entries = (
        {str(k): str(v) for k, v in raw_cfg.items()}
        if isinstance(raw_cfg, Mapping) and raw_cfg
        else None
    )
    sess_opts = _clone_session_options(
        getattr(live_oracle, "session_options", None),
        session_config_entries=cfg_entries,
        disable_cpu_ep_fallback=(primary_ep != "CPUExecutionProvider"),
    )
    src = target.SerializeToString() if hasattr(target, "SerializeToString") else str(target)
    sess = ort.InferenceSession(src, sess_options=sess_opts, providers=[providers[0]])
    active = [str(p) for p in sess.get_providers()]
    if not active or active[0] != primary_ep:
        raise RuntimeError(
            f"Requested EP {primary_ep!r} is not active first for parity check (active: {active})"
        )
    return [np.asarray(o) for o in sess.run(None, feed)]


def measure_model_on_backend(
    model_name: str,
    preset_name: str,
    *,
    oracle: RuntimeOracle | None = None,
    max_k: int = 4,
    budget: int = 12,
    initial_iters: int = 2,
    max_iters: int = 4,
    warmup_iters: int = 2,
    timed_iters: int = 10,
    alpha: float = DEFAULT_ALPHA,
    bootstrap_resamples: int = 1000,
    seed: int | None = None,
    fallback_to_cpu: bool = False,
    trt_cache_dir: Path | str | None = None,
    target_profile: Any | None = None,
    probe_ep: bool = False,
    min_sqnr_db: float | None = None,
    min_cosine: float | None = None,
) -> dict[str, Any]:
    """Export, resolve, and benchmark Baseline vs Legacy AOT vs Resolved."""
    if fallback_to_cpu:
        raise ValueError(
            "Backend emulation / fallback_to_cpu=True is forbidden; "
            "resolve .ponnx on its exact target Execution Provider."
        )
    if preset_name not in ORACLE_PRESETS:
        raise ValueError(
            f"Unknown backend preset {preset_name!r}; expected one of {VALID_PRESETS}"
        )
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    if timed_iters < 1:
        raise ValueError(f"timed_iters must be >= 1, got {timed_iters}")
    if warmup_iters < 0:
        raise ValueError(f"warmup_iters must be >= 0, got {warmup_iters}")

    spec = get_model_spec(model_name)
    effective_seed = spec.seed if seed is None else seed
    torch.manual_seed(effective_seed)
    pt_model = spec.build().eval()
    inputs = spec.make_inputs(effective_seed)

    ponnx_model, _ = export_ponnx(pt_model, inputs, max_k=max_k)
    val_report = validate_ponnx(ponnx_model)
    if not val_report.valid:
        raise ValueError(
            f"Exported .ponnx for {model_name!r} failed validation: {val_report.issues}"
        )

    legacy_choices = _select_legacy_aot_choices(ponnx_model)
    baseline_choices = {gid: 0 for gid in legacy_choices}
    baseline_onnx, _ = materialize_onnx(ponnx_model, baseline_choices)
    legacy_aot_onnx, _ = materialize_onnx(ponnx_model, legacy_choices)
    feed = _bind_input_feed(baseline_onnx, inputs)

    resolved_trt_dir: Path | None = None
    tmp_trt_handle = None
    if oracle is None and is_trt_backend(preset_name):
        resolved_trt_dir, tmp_trt_handle = resolve_trt_cache_dir(None, trt_cache_dir)
    try:
        active_oracle = (
            oracle
            if oracle is not None
            else create_oracle(
                preset_name,
                fallback_to_cpu=fallback_to_cpu,
                alpha=alpha,
                trt_cache_dir=resolved_trt_dir,
            )
        )

        resolve_result = resolve_ponnx(
            ponnx_model,
            backend=preset_name,
            budget=budget,
            input_feed=feed,
            oracle=active_oracle,
            initial_iters=initial_iters,
            max_iters=max_iters,
            warmup_iters=warmup_iters,
            timed_iters=timed_iters,
            seed=effective_seed,
            trt_cache_dir=trt_cache_dir if resolved_trt_dir is None else resolved_trt_dir,
            target_profile=target_profile,
            probe_ep=probe_ep,
            min_sqnr_db=min_sqnr_db,
            min_cosine=min_cosine,
        )

        baseline_hash = canonical_model_hash(baseline_onnx)
        legacy_hash = canonical_model_hash(legacy_aot_onnx)
        winning_hash = canonical_model_hash(resolve_result.winning_model)

        with tempfile.TemporaryDirectory(prefix="markat_hw_gate_") as tmp_dir:
            tmp_path = Path(tmp_dir)
            base_target = _save_model_to_temp_if_large(baseline_onnx, tmp_path, "baseline")
            leg_target = _save_model_to_temp_if_large(legacy_aot_onnx, tmp_path, "legacy_aot")
            win_target = _save_model_to_temp_if_large(
                resolve_result.winning_model, tmp_path, "resolved"
            )

            if winning_hash == baseline_hash:
                baseline_stats = active_oracle.benchmark(
                    base_target, feed, warmup_iters=warmup_iters, timed_iters=timed_iters
                )
                resolved_stats = baseline_stats
            else:
                baseline_stats, resolved_stats = _paired_interleaved_benchmark(
                    active_oracle,
                    base_target,
                    win_target,
                    feed,
                    warmup_iters=warmup_iters,
                    timed_iters=timed_iters,
                    alpha=alpha,
                    seed=effective_seed,
                )

            if legacy_hash == baseline_hash:
                legacy_stats = baseline_stats
            elif legacy_hash == winning_hash:
                legacy_stats = resolved_stats
            else:
                legacy_stats = active_oracle.benchmark(
                    leg_target, feed, warmup_iters=warmup_iters, timed_iters=timed_iters
                )

            ref_outputs = _run_outputs_strict(base_target, feed, active_oracle, preset_name)
            got_outputs = _run_outputs_strict(win_target, feed, active_oracle, preset_name)
            sqnr_db, cos, finite = _compute_output_parity(ref_outputs, got_outputs)
    finally:
        if tmp_trt_handle is not None:
            tmp_trt_handle.cleanup()

    parity_ok = finite
    if min_sqnr_db is not None and sqnr_db < min_sqnr_db:
        parity_ok = False
    if min_cosine is not None and cos < min_cosine:
        parity_ok = False

    vs_baseline = compare_latencies(
        baseline_stats,
        resolved_stats,
        alpha=alpha,
        bootstrap_resamples=bootstrap_resamples,
        seed=effective_seed,
    )
    vs_legacy_aot = compare_latencies(
        legacy_stats,
        resolved_stats,
        alpha=alpha,
        bootstrap_resamples=bootstrap_resamples,
        seed=effective_seed,
    )

    regressed = _is_statistically_significant_regression(vs_baseline)
    preset = ORACLE_PRESETS[preset_name]
    return {
        "model": model_name,
        "family": spec.family,
        "backend": preset_name,
        "ep_name": preset.ep_name,
        "baseline": _stats_to_dict(baseline_stats),
        "legacy_aot": _stats_to_dict(legacy_stats),
        "resolved": _stats_to_dict(resolved_stats),
        "vs_baseline": _comparison_to_dict(vs_baseline),
        "vs_legacy_aot": _comparison_to_dict(vs_legacy_aot),
        "sqnr_db": float(sqnr_db),
        "cos": float(cos),
        "finite": bool(finite),
        "parity_ok": bool(parity_ok),
        "regressed_vs_baseline": regressed,
        "fell_back_to_baseline": bool(
            resolve_result.stage2_result.fell_back_to_baseline
        ),
    }


def build_proof_payload(
    results: Sequence[Mapping[str, Any]],
    *,
    backends: Sequence[str],
    models: Sequence[str],
    dispatch: str = "local",
    accelerator: str = "local",
    oracle_mode: str = "auto",
    alpha: float = DEFAULT_ALPHA,
    git_sha: str | None = None,
) -> dict[str, Any]:
    """Assemble a ``markat-hw-speedup-proof/v1`` JSON payload."""
    regressions = sum(1 for item in results if item.get("regressed_vs_baseline"))
    return {
        "schema": PROOF_SCHEMA,
        "git_sha": git_sha if git_sha is not None else _probe_git_sha(),
        "dispatch": dispatch,
        "accelerator": accelerator,
        "oracle_mode": oracle_mode,
        "alpha": float(alpha),
        "backends": list(backends),
        "models": list(models),
        "results": [dict(item) for item in results],
        "summary": {
            "total_runs": len(results),
            "regressions_vs_baseline": regressions,
            "zero_regression_passed": regressions == 0,
        },
    }


def _check_finite_nonneg(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ProofValidationError(f"{label} must be a number, got {value!r}")
    fval = float(value)
    if not math.isfinite(fval) or fval < 0.0:
        raise ProofValidationError(f"{label} must be finite and >= 0, got {fval!r}")
    return fval


def _check_finite_num(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ProofValidationError(f"{label} must be a number, got {value!r}")
    fval = float(value)
    if not math.isfinite(fval):
        raise ProofValidationError(f"{label} must be finite, got {fval!r}")
    return fval


def _validate_stats_block(block: Any, label: str) -> dict[str, float]:
    if not isinstance(block, Mapping):
        raise ProofValidationError(f"{label} must be an object")
    required = (
        "p50_ms",
        "p95_ms",
        "p99_ms",
        "mean_ms",
        "std_ms",
        "ci_low_ms",
        "ci_high_ms",
        "num_samples",
    )
    for field in required:
        if field not in block:
            raise ProofValidationError(f"{label} missing required field {field!r}")
    p50 = _check_finite_nonneg(block["p50_ms"], f"{label}.p50_ms")
    p95 = _check_finite_nonneg(block["p95_ms"], f"{label}.p95_ms")
    p99 = _check_finite_nonneg(block["p99_ms"], f"{label}.p99_ms")
    mean = _check_finite_nonneg(block["mean_ms"], f"{label}.mean_ms")
    _check_finite_nonneg(block["std_ms"], f"{label}.std_ms")
    ci_low = _check_finite_num(block["ci_low_ms"], f"{label}.ci_low_ms")
    ci_high = _check_finite_num(block["ci_high_ms"], f"{label}.ci_high_ms")
    if p50 > p95 + 1e-9 or p95 > p99 + 1e-9:
        raise ProofValidationError(
            f"{label} percentile ordering invalid: p50={p50}, p95={p95}, p99={p99}"
        )
    if ci_low > ci_high + 1e-9:
        raise ProofValidationError(
            f"{label} confidence interval invalid: ci_low={ci_low} > ci_high={ci_high}"
        )
    samples = block["num_samples"]
    if isinstance(samples, bool) or not isinstance(samples, int) or samples < 1:
        raise ProofValidationError(
            f"{label}.num_samples must be an integer >= 1, got {samples!r}"
        )
    return {"mean_ms": mean, "p50_ms": p50, "p95_ms": p95, "p99_ms": p99}


def _validate_comparison_block(block: Any, label: str) -> dict[str, Any]:
    if not isinstance(block, Mapping):
        raise ProofValidationError(f"{label} must be an object")
    required = (
        "diff_ms",
        "speedup",
        "p_value",
        "ci_low_ms",
        "ci_high_ms",
        "alpha",
        "is_significant",
        "is_faster",
        "method",
    )
    for field in required:
        if field not in block:
            raise ProofValidationError(f"{label} missing required field {field!r}")
    diff_ms = _check_finite_num(block["diff_ms"], f"{label}.diff_ms")
    speedup = _check_finite_nonneg(block["speedup"], f"{label}.speedup")
    p_value = _check_finite_nonneg(block["p_value"], f"{label}.p_value")
    if p_value > 1.0 + 1e-9:
        raise ProofValidationError(f"{label}.p_value must be <= 1.0, got {p_value}")
    ci_low = _check_finite_num(block["ci_low_ms"], f"{label}.ci_low_ms")
    ci_high = _check_finite_num(block["ci_high_ms"], f"{label}.ci_high_ms")
    if ci_low > ci_high + 1e-9:
        raise ProofValidationError(
            f"{label} CI invalid: ci_low_ms={ci_low} > ci_high_ms={ci_high}"
        )
    alpha = _check_finite_nonneg(block["alpha"], f"{label}.alpha")
    if not (0.0 < alpha < 1.0):
        raise ProofValidationError(f"{label}.alpha must be in (0, 1), got {alpha}")
    if not isinstance(block["is_significant"], bool):
        raise ProofValidationError(f"{label}.is_significant must be a bool")
    if not isinstance(block["is_faster"], bool):
        raise ProofValidationError(f"{label}.is_faster must be a bool")
    if not isinstance(block["method"], str) or not block["method"].strip():
        raise ProofValidationError(f"{label}.method must be a non-empty string")
    return {
        "diff_ms": diff_ms,
        "speedup": speedup,
        "p_value": p_value,
        "is_significant": block["is_significant"],
        "is_faster": block["is_faster"],
    }


def validate_proof_payload(
    payload: Mapping[str, Any],
    *,
    expected_sha: str | None = None,
    strict: bool = True,
) -> None:
    """Validate a ``markat-hw-speedup-proof/v1`` payload; raise on any error."""
    if not isinstance(payload, Mapping):
        raise ProofValidationError("Proof payload must be a JSON object")
    if payload.get("schema") != PROOF_SCHEMA:
        raise ProofValidationError(
            f"Invalid proof schema {payload.get('schema')!r}; expected {PROOF_SCHEMA!r}"
        )
    git_sha = payload.get("git_sha")
    if not isinstance(git_sha, str) or not git_sha.strip():
        raise ProofValidationError("Proof missing non-empty 'git_sha'")
    if strict and not _GIT_SHA_RE.fullmatch(git_sha.strip()):
        raise ProofValidationError(
            f"Proof 'git_sha' must be a 40-character hex SHA under --strict validation, got {git_sha!r}"
        )
    if expected_sha is not None and git_sha.strip().lower() != expected_sha.strip().lower():
        raise ProofValidationError(
            f"Proof git_sha {git_sha!r} does not match expected {expected_sha!r}"
        )
    if strict:
        oracle_mode = payload.get("oracle_mode")
        if oracle_mode != "auto":
            raise ProofValidationError(
                f"Proof oracle_mode={oracle_mode!r} is rejected under --strict validation "
                "(only exact 'auto' is allowed)"
            )
    alpha = _check_finite_nonneg(payload.get("alpha"), "alpha")
    if not (0.0 < alpha < 1.0):
        raise ProofValidationError(f"alpha must be in (0, 1), got {alpha}")

    results = payload.get("results")
    if not isinstance(results, list) or not results:
        raise ProofValidationError("Proof 'results' must be a non-empty list")

    regressions_found = 0
    regressed_labels: list[str] = []
    for idx, entry in enumerate(results):
        if not isinstance(entry, Mapping):
            raise ProofValidationError(f"results[{idx}] must be an object")
        model = entry.get("model")
        backend = entry.get("backend")
        if not isinstance(model, str) or not model.strip():
            raise ProofValidationError(f"results[{idx}].model must be a non-empty string")
        if not isinstance(backend, str) or backend not in ORACLE_PRESETS:
            raise ProofValidationError(
                f"results[{idx}].backend {backend!r} is not a valid ORACLE_PRESETS key"
            )
        label = f"{model}@{backend}"
        _validate_stats_block(entry.get("baseline"), f"{label}.baseline")
        _validate_stats_block(entry.get("legacy_aot"), f"{label}.legacy_aot")
        _validate_stats_block(entry.get("resolved"), f"{label}.resolved")
        vs_base = _validate_comparison_block(
            entry.get("vs_baseline"), f"{label}.vs_baseline"
        )
        _validate_comparison_block(
            entry.get("vs_legacy_aot"), f"{label}.vs_legacy_aot"
        )
        if strict:
            if entry.get("finite") is not True:
                raise ProofValidationError(
                    f"{label}.finite must be strictly True under --strict validation, "
                    f"got {entry.get('finite')!r}"
                )
            if entry.get("parity_ok") is not True:
                raise ProofValidationError(
                    f"{label}.parity_ok must be strictly True under --strict validation, "
                    f"got {entry.get('parity_ok')!r}"
                )
            _check_finite_num(entry.get("sqnr_db"), f"{label}.sqnr_db")
            cos_val = _check_finite_num(entry.get("cos"), f"{label}.cos")
            if not (-1.0 - 1e-6 <= cos_val <= 1.0 + 1e-6):
                raise ProofValidationError(
                    f"{label}.cos must be in [-1.0 - 1e-6, 1.0 + 1e-6], got {cos_val!r}"
                )
        regressed = bool(
            vs_base["is_significant"]
            and not vs_base["is_faster"]
            and vs_base["diff_ms"] > 0.0
        )
        if entry.get("regressed_vs_baseline") != regressed:
            raise ProofValidationError(
                f"{label}.regressed_vs_baseline={entry.get('regressed_vs_baseline')!r} "
                f"inconsistent with vs_baseline comparison (expected {regressed!r})"
            )
        if regressed:
            regressions_found += 1
            regressed_labels.append(
                f"{label} (diff={vs_base['diff_ms']:+.3f}ms, p={vs_base['p_value']:.4f})"
            )

    summary = payload.get("summary")
    if not isinstance(summary, Mapping):
        raise ProofValidationError("Proof missing 'summary' object")
    if summary.get("total_runs") != len(results):
        raise ProofValidationError(
            f"summary.total_runs={summary.get('total_runs')!r} != {len(results)}"
        )
    if summary.get("regressions_vs_baseline") != regressions_found:
        raise ProofValidationError(
            f"summary.regressions_vs_baseline={summary.get('regressions_vs_baseline')!r} "
            f"!= {regressions_found}"
        )
    expected_passed = regressions_found == 0
    if summary.get("zero_regression_passed") is not expected_passed:
        raise ProofValidationError(
            f"summary.zero_regression_passed={summary.get('zero_regression_passed')!r} "
            f"!= {expected_passed!r}"
        )
    if strict and regressions_found > 0:
        raise ProofValidationError(
            "Statistically significant regression vs. Baseline detected: "
            + ", ".join(regressed_labels)
        )


def verify_proof_file(
    path: Path,
    *,
    expected_sha: str | None = None,
    strict: bool = True,
) -> dict[str, Any]:
    """Load and validate a ``markat-hw-speedup-proof/v1`` JSON file."""
    if not path.is_file():
        raise ProofValidationError(f"Proof file not found: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ProofValidationError(f"Failed to parse proof JSON {path}: {exc}") from None
    validate_proof_payload(payload, expected_sha=expected_sha, strict=strict)
    return payload


def render_markdown_report(payload: Mapping[str, Any]) -> str:
    """Render a Markdown summary table from a ``markat-hw-speedup-proof/v1`` payload."""
    summary = payload["summary"]
    status = "PASS" if summary["zero_regression_passed"] else "FAIL"
    lines = [
        f"# Hardware Speedup Gate Report (`{payload['schema']}`)",
        "",
        f"- **Status:** {status}",
        f"- **Git SHA:** `{payload['git_sha']}`",
        f"- **Dispatch:** `{payload['dispatch']}` (`{payload['accelerator']}`)",
        f"- **Alpha:** `{payload['alpha']}`",
        f"- **Total Runs:** {summary['total_runs']} "
        f"(Regressions vs. Baseline: {summary['regressions_vs_baseline']})",
        "",
        "| Model | Backend | Baseline p50/p95/p99 (ms) | Legacy AOT p50/p95/p99 (ms) | "
        "Resolved p50/p95/p99 (ms) | Speedup vs Baseline | Speedup vs Legacy AOT | "
        "Welch-t p | 95% CI (ms) | Status |",
        "| --- | --- | --- | --- | --- | ---: | ---: | ---: | --- | --- |",
    ]
    for row in payload["results"]:
        b = row["baseline"]
        l = row["legacy_aot"]
        r = row["resolved"]
        vb = row["vs_baseline"]
        vl = row["vs_legacy_aot"]
        row_status = "REGRESSION" if row["regressed_vs_baseline"] else "PASS"
        lines.append(
            f"| `{row['model']}` | `{row['backend']}` | "
            f"{b['p50_ms']:.3f} / {b['p95_ms']:.3f} / {b['p99_ms']:.3f} | "
            f"{l['p50_ms']:.3f} / {l['p95_ms']:.3f} / {l['p99_ms']:.3f} | "
            f"{r['p50_ms']:.3f} / {r['p95_ms']:.3f} / {r['p99_ms']:.3f} | "
            f"{vb['speedup']:.2f}x | {vl['speedup']:.2f}x | "
            f"{vb['p_value']:.4f} | [{vb['ci_low_ms']:+.3f}, {vb['ci_high_ms']:+.3f}] | "
            f"{row_status} |"
        )
    return "\n".join(lines) + "\n"


def validate_colab_target(gpu: str | None, tpu: str | None) -> tuple[str, str]:
    """Validate mutually exclusive ``--gpu`` / ``--tpu`` Colab target options."""
    if gpu is not None and tpu is not None:
        raise ValueError("Specify either --gpu or --tpu, not both")
    if gpu is None and tpu is None:
        raise ValueError("--dispatch colab requires either --gpu or --tpu")
    if gpu is not None:
        if gpu not in VALID_COLAB_GPUS:
            raise ValueError(
                f"Unsupported Colab GPU {gpu!r}; expected one of {VALID_COLAB_GPUS}"
            )
        return ("gpu", gpu)
    assert tpu is not None
    if tpu not in VALID_COLAB_TPUS:
        raise ValueError(
            f"Unsupported Colab TPU {tpu!r}; expected one of {VALID_COLAB_TPUS}"
        )
    return ("tpu", tpu)


def build_colab_commands(
    *,
    gpu: str | None,
    tpu: str | None,
    backends: Sequence[str],
    models: Sequence[str],
    remote_json: str = "/content/hw_speedup_proof.json",
    remote_md: str = "/content/hw_speedup_proof.md",
    local_json: Path = Path("hw_speedup_proof.json"),
    local_md: Path = Path("hw_speedup_proof.md"),
    colab_mode: str = "session",
    strict: bool = False,
    budget: int = 12,
    max_k: int = 4,
    warmup_iters: int = 2,
    timed_iters: int = 10,
    archive_path: Path = Path("markat_src.tar.gz"),
    runner_script: Path = Path("_colab_gate_runner.py"),
    timeout_seconds: int = 600,
) -> dict[str, Any]:
    """Construct the exact ``google-colab-cli`` command sequence."""
    target_kind, target_value = validate_colab_target(gpu, tpu)
    if colab_mode not in ("session", "run"):
        raise ValueError(
            f"Unsupported colab_mode {colab_mode!r}; expected 'session' or 'run'"
        )
    flag = "--gpu" if target_kind == "gpu" else "--tpu"
    gate_cmd = [
        "python",
        "scripts/hw_speedup_gate.py",
        "--dispatch",
        "local",
        "--backends",
        *backends,
        "--models",
        *models,
        "--budget",
        str(budget),
        "--max-k",
        str(max_k),
        "--warmup",
        str(warmup_iters),
        "--iters",
        str(timed_iters),
        "--json-out",
        remote_json,
        "--md-out",
        remote_md,
    ]
    if strict:
        gate_cmd.append("--strict")

    if colab_mode == "run":
        return {
            "preflight": ["colab", "usage"],
            "mode": "run",
            "accelerator": target_value,
            "gate_cmd": gate_cmd,
            "run": ["colab", "run", flag, target_value, "--timeout", str(timeout_seconds), str(runner_script)],
        }

    return {
        "preflight": ["colab", "usage"],
        "mode": "session",
        "accelerator": target_value,
        "gate_cmd": gate_cmd,
        "upload": ["colab", "upload", str(archive_path), "/content/markat_src.tar.gz"],
        "new": ["colab", "new", flag, target_value],
        "exec": ["colab", "exec", "-f", str(runner_script), "--timeout", str(timeout_seconds)],
        "download_json": ["colab", "download", remote_json, str(local_json)],
        "download_md": ["colab", "download", remote_md, str(local_md)],
        "stop": ["colab", "stop"],
    }


def _render_colab_runner_script(
    *,
    target_kind: str,
    gate_cmd: Sequence[str],
) -> str:
    """Render a self-contained Python runner script for ``colab exec -f``."""
    extra_pkgs = (
        ["onnx", "onnxscript", "onnxruntime-gpu", "maturin"]
        if target_kind == "gpu"
        else ["onnx", "onnxscript", "onnxruntime", "jaxonnxruntime", "maturin"]
    )
    gate_args = [arg if arg != "python" else "__SYS_EXECUTABLE__" for arg in gate_cmd]
    return f'''import glob
import os
import shutil
import site
import subprocess
import sys
from pathlib import Path

repo_dir = Path("/content/markat_repo")
if repo_dir.exists():
    shutil.rmtree(repo_dir)
repo_dir.mkdir(parents=True)

subprocess.run(["tar", "-xzf", "/content/markat_src.tar.gz", "-C", str(repo_dir)], check=True)

env = os.environ.copy()
cargo_bin = Path.home() / ".cargo" / "bin"
if cargo_bin.exists():
    env["PATH"] = f"{{cargo_bin}}:{{env['PATH']}}"

if shutil.which("cargo", path=env["PATH"]) is None:
    subprocess.run(
        "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal",
        shell=True,
        check=True,
        env=env,
    )
    env["PATH"] = f"{{cargo_bin}}:{{env['PATH']}}"

pip_bin = shutil.which("uv", path=env["PATH"])
install_cmd = (
    [pip_bin, "pip", "install", "--system", *{extra_pkgs!r}]
    if pip_bin
    else [sys.executable, "-m", "pip", "install", "-q", *{extra_pkgs!r}]
)
subprocess.run(install_cmd, check=True, env=env)

subprocess.run(
    ["maturin", "build", "--release", "--out", str(repo_dir / "dist")],
    cwd=str(repo_dir),
    check=True,
    env=env,
)
wheels = sorted((repo_dir / "dist").glob("*.whl"))
wheel_cmd = (
    [pip_bin, "pip", "install", "--system", "--no-deps", "--force-reinstall", str(wheels[0])]
    if pip_bin
    else [sys.executable, "-m", "pip", "install", "--no-deps", "--force-reinstall", str(wheels[0])]
)
subprocess.run(wheel_cmd, check=True, env=env)

for sp in site.getsitepackages():
    for so_file in glob.glob(f"{{sp}}/markat/_egraph_rs*.so"):
        shutil.copy2(so_file, repo_dir / "src" / "markat" / Path(so_file).name)

cmd = [sys.executable if a == "__SYS_EXECUTABLE__" else a for a in {gate_args!r}]
res = subprocess.run(cmd, cwd=str(repo_dir), env=env)
if res.returncode != 0:
    raise SystemExit(res.returncode)
'''


def _create_source_archive(archive_path: Path, root: Path = ROOT) -> None:
    """Package the repository source into ``archive_path`` without build/git artifacts."""
    proc = subprocess.run(
        ["git", "archive", "--format=tar.gz", "-o", str(archive_path), "HEAD"],
        cwd=str(root),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode == 0 and archive_path.is_file():
        return
    excluded = {".git", "target", ".pytest_cache", "__pycache__", ".mypy_cache", "artifacts"}
    with tarfile.open(archive_path, "w:gz") as tf:
        for item in root.iterdir():
            if item.name in excluded:
                continue
            tf.add(item, arcname=item.name)


def _default_subprocess_runner(
    cmd: Sequence[str],
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        list(cmd),
        capture_output=True,
        text=True,
        check=False,
    )


def dispatch_colab(
    *,
    gpu: str | None,
    tpu: str | None,
    backends: Sequence[str],
    models: Sequence[str],
    local_json: Path,
    local_md: Path,
    colab_mode: str = "session",
    strict: bool = False,
    budget: int = 12,
    max_k: int = 4,
    warmup_iters: int = 2,
    timed_iters: int = 10,
    runner: Callable[[Sequence[str]], subprocess.CompletedProcess[str]] | None = None,
) -> dict[str, Any]:
    """Execute the gate remotely on Google Colab via ``google-colab-cli``."""
    exec_cmd = runner if runner is not None else _default_subprocess_runner
    target_kind, _ = validate_colab_target(gpu, tpu)

    with tempfile.TemporaryDirectory(prefix="markat_colab_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        archive_path = tmp_path / "markat_src.tar.gz"
        runner_script = tmp_path / "colab_gate_runner.py"
        plan = build_colab_commands(
            gpu=gpu,
            tpu=tpu,
            backends=backends,
            models=models,
            local_json=local_json,
            local_md=local_md,
            colab_mode=colab_mode,
            strict=strict,
            budget=budget,
            max_k=max_k,
            warmup_iters=warmup_iters,
            timed_iters=timed_iters,
            archive_path=archive_path,
            runner_script=runner_script,
        )
        runner_script.write_text(
            _render_colab_runner_script(
                target_kind=target_kind,
                gate_cmd=plan["gate_cmd"],
            ),
            encoding="utf-8",
        )
        if runner is None:
            _create_source_archive(archive_path)

        def _run_checked(cmd: Sequence[str], stage: str) -> subprocess.CompletedProcess[str]:
            proc = exec_cmd(cmd)
            if proc.returncode != 0:
                detail = "\n".join(part for part in (proc.stdout, proc.stderr) if part)
                raise RuntimeError(
                    f"Colab {stage} command failed (exit={proc.returncode}): "
                    f"{' '.join(cmd)}\n{detail}"
                )
            return proc

        _run_checked(plan["preflight"], "usage preflight")
        if plan["mode"] == "run":
            _run_checked(plan["run"], "run")
            return plan

        _run_checked(plan["new"], "new")
        exec_error: BaseException | None = None
        try:
            _run_checked(plan["upload"], "upload")
            _run_checked(plan["exec"], "exec")
            _run_checked(plan["download_json"], "download_json")
            _run_checked(plan["download_md"], "download_md")
        except BaseException as exc:
            exec_error = exc
            raise
        finally:
            stop_proc = exec_cmd(plan["stop"])
            if stop_proc.returncode != 0 and exec_error is None:
                raise RuntimeError(
                    f"Colab stop failed (exit={stop_proc.returncode}): "
                    f"{stop_proc.stderr or stop_proc.stdout}"
                )
        return plan


def run_local_sweep(
    *,
    backends: Sequence[str],
    models: Sequence[str],
    oracle_mode: str = "auto",
    budget: int = 12,
    max_k: int = 4,
    initial_iters: int = 2,
    max_iters: int = 4,
    warmup_iters: int = 2,
    timed_iters: int = 10,
    alpha: float = DEFAULT_ALPHA,
    bootstrap_resamples: int = 1000,
    seed: int | None = None,
    fallback_to_cpu: bool = False,
    trt_cache_dir: Path | str | None = None,
    target_profile: Any | None = None,
    probe_ep: bool = False,
    min_sqnr_db: float | None = None,
    min_cosine: float | None = None,
) -> dict[str, Any]:
    """Run local multi-backend measurements and return a proof payload."""
    if not backends:
        raise ValueError("At least one backend preset must be specified")
    if not models:
        raise ValueError("At least one model must be specified")
    for backend in backends:
        if backend not in ORACLE_PRESETS:
            raise ValueError(
                f"Unknown backend preset {backend!r}; expected one of {VALID_PRESETS}"
            )

    results: list[dict[str, Any]] = []
    for backend in backends:
        oracle: RuntimeOracle | None = (
            MockRuntimeOracle(base_latency_ms=5.0, jitter_ms=0.0, seed=0)
            if oracle_mode == "mock"
            else None
        )
        for model_name in models:
            results.append(
                measure_model_on_backend(
                    model_name,
                    backend,
                    oracle=oracle,
                    max_k=max_k,
                    budget=budget,
                    initial_iters=initial_iters,
                    max_iters=max_iters,
                    warmup_iters=warmup_iters,
                    timed_iters=timed_iters,
                    alpha=alpha,
                    bootstrap_resamples=bootstrap_resamples,
                    seed=seed,
                    fallback_to_cpu=fallback_to_cpu,
                    trt_cache_dir=trt_cache_dir,
                    target_profile=target_profile,
                    probe_ep=probe_ep,
                    min_sqnr_db=min_sqnr_db,
                    min_cosine=min_cosine,
                )
            )
    return build_proof_payload(
        results,
        backends=backends,
        models=models,
        dispatch="local",
        accelerator="local",
        oracle_mode=oracle_mode,
        alpha=alpha,
    )


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Headless Multi-Backend Speedup Gate (MKT-1833).",
    )
    parser.add_argument(
        "--dispatch",
        choices=("local", "colab"),
        default="local",
        help="Execution target: local machine or headless Google Colab VM.",
    )
    parser.add_argument(
        "--colab-mode",
        choices=("session", "run"),
        default="session",
        help="Colab CLI dispatch mode: persistent session (new/upload/exec/download/stop) or one-shot run.",
    )
    parser.add_argument(
        "--gpu",
        default=None,
        help=f"Colab GPU type ({', '.join(VALID_COLAB_GPUS)}).",
    )
    parser.add_argument(
        "--tpu",
        default=None,
        help=f"Colab TPU type ({', '.join(VALID_COLAB_TPUS)}).",
    )
    parser.add_argument(
        "--backends",
        nargs="+",
        default=["cpu_mlas"],
        help=f"Oracle presets to sweep ({', '.join(VALID_PRESETS)}).",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(DEFAULT_MODELS),
        help="Model names to benchmark ('av_trajectory' or CORPUS entries).",
    )
    parser.add_argument(
        "--oracle",
        choices=("auto", "mock"),
        default="auto",
        help="Oracle driver: 'auto' uses ORACLE_PRESETS, 'mock' uses MockRuntimeOracle.",
    )
    parser.add_argument("--budget", type=int, default=12)
    parser.add_argument("--max-k", type=int, default=4)
    parser.add_argument("--initial-iters", type=int, default=2)
    parser.add_argument("--max-iters", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--alpha", type=float, default=DEFAULT_ALPHA)
    parser.add_argument("--bootstrap-resamples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--fallback-to-cpu", action="store_true")
    parser.add_argument(
        "--json-out",
        type=Path,
        default=Path("hw_speedup_proof.json"),
        help="Output path for markat-hw-speedup-proof/v1 JSON.",
    )
    parser.add_argument(
        "--md-out",
        type=Path,
        default=Path("hw_speedup_proof.md"),
        help="Output path for Markdown speedup report.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit non-zero if any statistically significant regression vs. Baseline occurs.",
    )
    parser.add_argument(
        "--verify-proof",
        type=Path,
        default=None,
        help="Validate an existing markat-hw-speedup-proof/v1 JSON file and exit.",
    )
    parser.add_argument(
        "--expected-sha",
        default=None,
        help="Expected git_sha when running --verify-proof.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for ``scripts/hw_speedup_gate.py``."""
    args = _parse_args(argv)

    if args.verify_proof is not None:
        try:
            payload = verify_proof_file(
                args.verify_proof,
                expected_sha=args.expected_sha,
                strict=args.strict,
            )
        except ProofValidationError as exc:
            print(f"PROOF VERIFICATION FAILED: {exc}", file=sys.stderr)
            return 1
        print(render_markdown_report(payload))
        return 0

    if args.dispatch == "colab":
        dispatch_colab(
            gpu=args.gpu,
            tpu=args.tpu,
            backends=args.backends,
            models=args.models,
            local_json=args.json_out,
            local_md=args.md_out,
            colab_mode=args.colab_mode,
            strict=args.strict,
            budget=args.budget,
            max_k=args.max_k,
            warmup_iters=args.warmup,
            timed_iters=args.iters,
        )
        if args.strict:
            if not args.json_out.is_file():
                print(
                    f"STRICT GATE FAILED: expected proof JSON not found at {args.json_out}",
                    file=sys.stderr,
                )
                return 1
            try:
                verify_proof_file(args.json_out, strict=True)
            except ProofValidationError as exc:
                print(f"STRICT GATE FAILED: {exc}", file=sys.stderr)
                return 1
        return 0

    payload = run_local_sweep(
        backends=args.backends,
        models=args.models,
        oracle_mode=args.oracle,
        budget=args.budget,
        max_k=args.max_k,
        initial_iters=args.initial_iters,
        max_iters=args.max_iters,
        warmup_iters=args.warmup,
        timed_iters=args.iters,
        alpha=args.alpha,
        bootstrap_resamples=args.bootstrap_resamples,
        seed=args.seed,
        fallback_to_cpu=args.fallback_to_cpu,
    )
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    md_text = render_markdown_report(payload)
    args.md_out.parent.mkdir(parents=True, exist_ok=True)
    args.md_out.write_text(md_text, encoding="utf-8")
    print(md_text)

    if args.strict:
        try:
            validate_proof_payload(payload, strict=True)
        except ProofValidationError as exc:
            print(f"STRICT GATE FAILED: {exc}", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
