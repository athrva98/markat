# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Pluggable black-box runtime oracle interface and statistical comparator.

Defines :class:`RuntimeOracle` and concrete drivers for ONNX Runtime execution
providers (:class:`OrtEpOracle`), TensorRT ``trtexec`` (:class:`TrtexecOracle`),
remote hardware-in-the-loop targets (:class:`RemoteHilOracle`), and
deterministic CI testing (:class:`MockRuntimeOracle`), together with Welch's
t-test / bootstrap latency comparison (:func:`compare_latencies`).
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
import gc
import importlib
import json
import logging
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Protocol, Sequence, runtime_checkable
import warnings

import numpy as np
import onnx
import onnxruntime as ort
import torch

from markat.benchmark.runner import (
    _build_feeds,
    _clone_session_options,
    _has_external_data,
    _session_source,
)

_logger = logging.getLogger(__name__)

_EP_ALIASES: dict[str, str] = {
    "cpu": "CPUExecutionProvider",
    "cpu_mlas": "CPUExecutionProvider",
    "cuda": "CUDAExecutionProvider",
    "gpu_cuda": "CUDAExecutionProvider",
    "trt": "TensorrtExecutionProvider",
    "tensorrt": "TensorrtExecutionProvider",
    "gpu_trt": "TensorrtExecutionProvider",
    "qnn": "QNNExecutionProvider",
    "openvino": "OpenVINOExecutionProvider",
    "cpu_openvino": "OpenVINOExecutionProvider",
    "tpu": "JaxXlaExecutionProvider",
    "tpu_xla": "JaxXlaExecutionProvider",
    "jax": "JaxXlaExecutionProvider",
    "xla": "JaxXlaExecutionProvider",
    "jax_xla": "JaxXlaExecutionProvider",
}

_PROVIDER_INSTALL_HINTS: dict[str, str] = {
    "OpenVINOExecutionProvider": "pip install onnxruntime-openvino openvino",
    "CUDAExecutionProvider": "pip install onnxruntime-gpu",
    "TensorrtExecutionProvider": "pip install onnxruntime-gpu tensorrt",
    "QNNExecutionProvider": "pip install onnxruntime-qnn",
}


@dataclass(frozen=True)
class OraclePreset:
    """Named backend matrix preset descriptor."""

    name: str
    driver: str
    ep_name: str
    providers: tuple[str, ...] = ()
    jax_backend: str | None = None
    description: str = ""


ORACLE_PRESETS: dict[str, OraclePreset] = {
    "cpu_mlas": OraclePreset(
        name="cpu_mlas",
        driver="ort",
        ep_name="CPUExecutionProvider",
        providers=("CPUExecutionProvider",),
        description="ONNX Runtime Microsoft MLAS CPUExecutionProvider",
    ),
    "cpu_openvino": OraclePreset(
        name="cpu_openvino",
        driver="ort",
        ep_name="OpenVINOExecutionProvider",
        providers=("OpenVINOExecutionProvider",),
        description="ONNX Runtime OpenVINOExecutionProvider for Intel CPU/iGPU",
    ),
    "gpu_cuda": OraclePreset(
        name="gpu_cuda",
        driver="ort",
        ep_name="CUDAExecutionProvider",
        providers=("CUDAExecutionProvider",),
        description="ONNX Runtime CUDAExecutionProvider for NVIDIA GPU",
    ),
    "gpu_trt": OraclePreset(
        name="gpu_trt",
        driver="ort",
        ep_name="TensorrtExecutionProvider",
        providers=("TensorrtExecutionProvider",),
        description="ONNX Runtime TensorrtExecutionProvider for NVIDIA TensorRT",
    ),
    "tpu_xla": OraclePreset(
        name="tpu_xla",
        driver="jax_xla",
        ep_name="JaxXlaExecutionProvider",
        jax_backend="tpu",
        description="JAX/XLA lowered ONNX execution for Google Cloud TPU",
    ),
}


@dataclass(frozen=True)
class LatencyStats:
    """Summary statistics from a timed runtime oracle benchmark run."""

    p50_ms: float
    p95_ms: float
    p99_ms: float
    mean_ms: float
    std_ms: float
    ci_low_ms: float
    ci_high_ms: float
    num_samples: int
    profile_trace_opt: Any | None = None
    samples_ms: tuple[float, ...] = ()


@dataclass(frozen=True)
class LatencyComparison:
    """Result of comparing candidate latency against a baseline."""

    baseline_mean_ms: float
    candidate_mean_ms: float
    diff_ms: float
    speedup: float
    t_statistic: float
    degrees_of_freedom: float
    p_value: float
    ci_low_ms: float
    ci_high_ms: float
    alpha: float
    is_significant: bool
    is_faster: bool
    method: str


@runtime_checkable
class RuntimeOracle(Protocol):
    """Black-box runtime latency oracle."""

    def benchmark(
        self,
        model_path_or_proto: Path | str | onnx.ModelProto,
        input_feed: Any,
        warmup_iters: int = 10,
        timed_iters: int = 50,
        enable_profiling: bool = False,
    ) -> LatencyStats:
        """Benchmark *model_path_or_proto* and return :class:`LatencyStats`."""
        ...


def iter_oracle_chain(oracle: Any) -> list[Any]:
    """Return the wrapper-to-live oracle chain, raising ``ValueError`` on cycles."""
    chain: list[Any] = []
    seen_ids: set[int] = set()
    cur: Any = oracle
    while cur is not None:
        obj_id = id(cur)
        if obj_id in seen_ids:
            raise ValueError(
                f"Cycle detected while unwrapping oracle chain at {type(cur).__name__}"
            )
        seen_ids.add(obj_id)
        chain.append(cur)
        nxt = getattr(cur, "oracle", None)
        if nxt is None:
            nxt = getattr(cur, "_oracle", None)
        if nxt is None:
            break
        cur = nxt
    return chain


def unwrap_oracle(oracle: Any) -> Any:
    """Unwrap nested oracle wrappers (e.g. ``CachedRuntimeOracle``) to the live oracle."""
    return iter_oracle_chain(oracle)[-1]


def _validate_iters(warmup_iters: int, timed_iters: int) -> None:
    if isinstance(warmup_iters, bool) or not isinstance(warmup_iters, int) or warmup_iters < 0:
        raise ValueError(f"warmup_iters must be a non-negative integer, got {warmup_iters!r}")
    if isinstance(timed_iters, bool) or not isinstance(timed_iters, int) or timed_iters < 1:
        raise ValueError(f"timed_iters must be an integer >= 1, got {timed_iters!r}")


def _validate_alpha(alpha: float) -> None:
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")


def compute_latency_stats(
    samples_ms: Sequence[float],
    *,
    profile_trace_opt: Any | None = None,
    alpha: float = 0.05,
    bootstrap_resamples: int = 1000,
    seed: int = 0,
) -> LatencyStats:
    """Compute :class:`LatencyStats` with bootstrap CI of the mean."""
    _validate_alpha(alpha)
    if bootstrap_resamples < 1:
        raise ValueError(
            f"bootstrap_resamples must be at least 1, got {bootstrap_resamples}"
        )
    arr = np.asarray(samples_ms, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("samples_ms must be a non-empty 1D sequence")

    n = int(arr.size)
    p50, p95, p99 = (float(v) for v in np.percentile(arr, (50, 95, 99)))
    mean_ms = float(arr.mean())
    std_ms = float(arr.std(ddof=1)) if n > 1 else 0.0

    if n == 1 or std_ms == 0.0:
        ci_low_ms = mean_ms
        ci_high_ms = mean_ms
    else:
        rng = np.random.default_rng(seed)
        indices = rng.integers(0, n, size=(bootstrap_resamples, n))
        boot_means = arr[indices].mean(axis=1)
        ci_low_ms, ci_high_ms = (
            float(v)
            for v in np.percentile(
                boot_means, (100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0))
            )
        )

    return LatencyStats(
        p50_ms=p50,
        p95_ms=p95,
        p99_ms=p99,
        mean_ms=mean_ms,
        std_ms=std_ms,
        ci_low_ms=ci_low_ms,
        ci_high_ms=ci_high_ms,
        num_samples=n,
        profile_trace_opt=profile_trace_opt,
        samples_ms=tuple(float(v) for v in arr),
    )


def _nonzero(val: float, fpmin: float = 1.0e-300) -> float:
    return fpmin if abs(val) < fpmin else val


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for regularized incomplete beta function."""
    max_iter = 200
    eps = 3.0e-14
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 / _nonzero(1.0 - qab * x / qap)
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 / _nonzero(1.0 + aa * d)
        c = _nonzero(1.0 + aa / c)
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 / _nonzero(1.0 + aa * d)
        c = _nonzero(1.0 + aa / c)
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _betainc(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta function I_x(a, b) for x in [0, 1]."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def _welch_two_sided_p(t_stat: float, df: float) -> float:
    """Exact two-sided p-value from Student's t distribution."""
    if math.isinf(t_stat):
        return 0.0
    if t_stat == 0.0:
        return 1.0
    x = df / (df + t_stat * t_stat)
    return min(1.0, max(0.0, _betainc(0.5 * df, 0.5, x)))


def _t_critical(alpha: float, df: float) -> float:
    """Two-sided critical value t_{1 - alpha/2, df} via bisection."""
    lo = 0.0
    hi = 1.0
    while _welch_two_sided_p(hi, df) > alpha:
        hi *= 2.0
        if hi > 1.0e6:
            return hi
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if _welch_two_sided_p(mid, df) > alpha:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def compare_latencies(
    baseline: LatencyStats,
    candidate: LatencyStats,
    alpha: float = 0.05,
    *,
    bootstrap_resamples: int = 1000,
    seed: int = 0,
) -> LatencyComparison:
    """Compare *candidate* against *baseline* using Welch's t-test and CIs.

    Returns a :class:`LatencyComparison` where ``diff_ms = candidate - baseline``
    (negative values indicate *candidate* is faster) and ``is_faster`` is
    ``True`` only when the difference is statistically significant at *alpha*
    and ``candidate.mean_ms < baseline.mean_ms``.
    """
    _validate_alpha(alpha)
    if baseline.num_samples < 1 or candidate.num_samples < 1:
        raise ValueError("both baseline and candidate must have num_samples >= 1")
    if bootstrap_resamples < 1:
        raise ValueError(
            f"bootstrap_resamples must be at least 1, got {bootstrap_resamples}"
        )

    diff_ms = candidate.mean_ms - baseline.mean_ms
    if candidate.mean_ms > 0.0:
        speedup = baseline.mean_ms / candidate.mean_ms
    elif baseline.mean_ms > 0.0:
        speedup = float("inf")
    else:
        speedup = 1.0

    se1_sq = (
        (baseline.std_ms ** 2) / baseline.num_samples
        if baseline.num_samples > 1
        else 0.0
    )
    se2_sq = (
        (candidate.std_ms ** 2) / candidate.num_samples
        if candidate.num_samples > 1
        else 0.0
    )
    se_sq = se1_sq + se2_sq

    if se_sq == 0.0:
        df = float(max(1, baseline.num_samples + candidate.num_samples - 2))
        if diff_ms == 0.0:
            t_stat = 0.0
            p_value = 1.0
        else:
            t_stat = float("-inf") if diff_ms < 0.0 else float("inf")
            p_value = 0.0
        return LatencyComparison(
            baseline_mean_ms=baseline.mean_ms,
            candidate_mean_ms=candidate.mean_ms,
            diff_ms=diff_ms,
            speedup=speedup,
            t_statistic=t_stat,
            degrees_of_freedom=df,
            p_value=p_value,
            ci_low_ms=diff_ms,
            ci_high_ms=diff_ms,
            alpha=alpha,
            is_significant=p_value < alpha,
            is_faster=p_value < alpha and candidate.mean_ms < baseline.mean_ms,
            method="welch_t",
        )

    se = math.sqrt(se_sq)
    t_stat = diff_ms / se
    denom = 0.0
    if se1_sq > 0.0 and baseline.num_samples > 1:
        denom += (se1_sq ** 2) / (baseline.num_samples - 1)
    if se2_sq > 0.0 and candidate.num_samples > 1:
        denom += (se2_sq ** 2) / (candidate.num_samples - 1)
    df = (se_sq ** 2) / denom if denom > 0.0 else 1.0
    p_value = _welch_two_sided_p(t_stat, df)

    if len(baseline.samples_ms) >= 2 and len(candidate.samples_ms) >= 2:
        rng = np.random.default_rng(seed)
        base_arr = np.asarray(baseline.samples_ms, dtype=np.float64)
        cand_arr = np.asarray(candidate.samples_ms, dtype=np.float64)
        base_idx = rng.integers(
            0, base_arr.size, size=(bootstrap_resamples, base_arr.size)
        )
        cand_idx = rng.integers(
            0, cand_arr.size, size=(bootstrap_resamples, cand_arr.size)
        )
        boot_diffs = cand_arr[cand_idx].mean(axis=1) - base_arr[base_idx].mean(axis=1)
        ci_low_ms, ci_high_ms = (
            float(v)
            for v in np.percentile(
                boot_diffs, (100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0))
            )
        )
        method = "welch_t+bootstrap"
    else:
        t_crit = _t_critical(alpha, df)
        margin = t_crit * se
        ci_low_ms = diff_ms - margin
        ci_high_ms = diff_ms + margin
        method = "welch_t"

    is_significant = p_value < alpha
    return LatencyComparison(
        baseline_mean_ms=baseline.mean_ms,
        candidate_mean_ms=candidate.mean_ms,
        diff_ms=diff_ms,
        speedup=speedup,
        t_statistic=t_stat,
        degrees_of_freedom=df,
        p_value=p_value,
        ci_low_ms=ci_low_ms,
        ci_high_ms=ci_high_ms,
        alpha=alpha,
        is_significant=is_significant,
        is_faster=is_significant and candidate.mean_ms < baseline.mean_ms,
        method=method,
    )


def _provider_name(entry: str | tuple[str, dict[str, Any]]) -> str:
    return entry[0] if isinstance(entry, tuple) else entry


class EpProviderMismatchError(RuntimeError):
    """Raised when the requested native EP is unavailable or not active first."""


class EpCandidateExecutionError(RuntimeError):
    """Raised when a single candidate fails to load or execute on the target EP."""


def _is_ep_execution_error(exc: BaseException) -> bool:
    """Return True only for concrete candidate EP execution/load failures.

    Never classifies provider-mismatch/CPU-fallback errors or arbitrary
    ``RuntimeError`` instances as droppable candidate errors.
    """
    if isinstance(exc, EpProviderMismatchError):
        return False
    if isinstance(exc, EpCandidateExecutionError):
        return True
    try:
        import onnxruntime as _ort

        capi = getattr(getattr(_ort, "capi", None), "onnxruntime_pybind11_state", None)
    except Exception:
        return False
    if capi is None:
        return False
    ort_err_types = tuple(
        t
        for name in (
            "Fail",
            "InvalidGraph",
            "InvalidArgument",
            "NotImplemented",
            "RuntimeException",
            "NoSuchFile",
        )
        if isinstance((t := getattr(capi, name, None)), type) and issubclass(t, BaseException)
    )
    return bool(ort_err_types and isinstance(exc, ort_err_types))


def _inline_external_data_for_openvino(
    session_source: bytes | str,
    primary_ep: str,
    *,
    cleanup_paths: list[Path] | None = None,
) -> bytes | str:
    """Prepare ONNX sessions strictly for OpenVINO EP (inline <1.8 GiB external data and lower Mish)."""
    if primary_ep != "OpenVINOExecutionProvider":
        return session_source
    from markat.ponnx.external_data import model_total_weight_bytes
    from markat.ponnx.materializer import (
        EXTERNAL_DATA_THRESHOLD_BYTES,
        _lower_mish_to_softplus_tanh,
        _model_contains_op,
    )

    if isinstance(session_source, bytes):
        if b"Mish" not in session_source:
            return session_source
        proto = onnx.load_from_string(session_source)
        if _model_contains_op(proto, "Mish"):
            _lower_mish_to_softplus_tanh(proto)
            return proto.SerializeToString()
        return session_source

    skeleton = onnx.load(session_source, load_external_data=False)
    has_ext = _has_external_data(skeleton)
    has_mish = _model_contains_op(skeleton, "Mish")
    if not has_ext and not has_mish:
        return session_source
    if has_ext:
        base_dir = Path(session_source).parent
        if model_total_weight_bytes(skeleton, base_dir=base_dir) >= EXTERNAL_DATA_THRESHOLD_BYTES:
            if not has_mish:
                return session_source
            _lower_mish_to_softplus_tanh(skeleton)
            tmp_path: Path | None = None
            try:
                with tempfile.NamedTemporaryFile(
                    dir=base_dir,
                    prefix=".markat_ov_mish_",
                    suffix=".onnx",
                    delete=False,
                ) as tmp_f:
                    tmp_path = Path(tmp_f.name)
                    tmp_f.write(skeleton.SerializeToString())
            except BaseException:
                if tmp_path is not None:
                    tmp_path.unlink(missing_ok=True)
                raise
            if cleanup_paths is not None:
                cleanup_paths.append(tmp_path)
            return str(tmp_path)
        inlined = onnx.load(session_source, load_external_data=True)
    else:
        inlined = skeleton
    if has_mish:
        _lower_mish_to_softplus_tanh(inlined)
    return inlined.SerializeToString()


def _maybe_add_openvino_win_libs(
    providers: Sequence[str | tuple[str, dict[str, Any]]],
) -> None:
    from markat.backends.probe import maybe_add_openvino_win_libs

    maybe_add_openvino_win_libs(providers)


def _normalize_providers(
    providers: str | Sequence[str | tuple[str, dict[str, Any]]],
) -> list[str | tuple[str, dict[str, Any]]]:
    if isinstance(providers, str):
        providers = (providers,)
    if not providers:
        raise ValueError("at least one execution provider is required")
    normalized: list[str | tuple[str, dict[str, Any]]] = []
    for entry in providers:
        if isinstance(entry, tuple):
            name, opts = entry
            canonical = _EP_ALIASES.get(name.lower(), name)
            normalized.append((canonical, dict(opts)))
        else:
            normalized.append(_EP_ALIASES.get(entry.lower(), entry))
    return normalized


def _collect_external_data_files(model_path: Path) -> list[str]:
    """Return resolved external-data sidecar file paths referenced by *model_path*.

    Covers initializers, sparse initializers, node tensor/sparse-tensor
    attributes, subgraphs, and ``model.functions``, rejecting path traversal.
    """
    from markat.ponnx.external_data import (
        _resolve_external_path,
        collect_external_locations,
    )

    proto = onnx.load(str(model_path), load_external_data=False)
    rel_locs = collect_external_locations(proto)
    return [str(_resolve_external_path(model_path.parent, loc)) for loc in rel_locs]


class OrtEpOracle:
    """ONNX Runtime execution-provider oracle (CPU/CUDA/TRT/QNN/OpenVINO)."""

    def __init__(
        self,
        providers: Sequence[str | tuple[str, dict[str, Any]]] = (
            "CPUExecutionProvider",
        ),
        *,
        session_options: ort.SessionOptions | None = None,
        session_config_entries: dict[str, str] | None = None,
        adaptive_warmup: bool = True,
        max_warmup_iters: int | None = None,
        warmup_cv_threshold: float = 0.05,
        profile_dir: Path | str | None = None,
        alpha: float = 0.05,
        require_provider: bool = False,
    ) -> None:
        _validate_alpha(alpha)
        if warmup_cv_threshold <= 0.0:
            raise ValueError(
                f"warmup_cv_threshold must be positive, got {warmup_cv_threshold}"
            )
        self.providers = _normalize_providers(providers)
        self.session_options = session_options
        self.session_config_entries: dict[str, str] = (
            {str(k): str(v) for k, v in session_config_entries.items()}
            if session_config_entries is not None
            else {}
        )
        self.adaptive_warmup = adaptive_warmup
        self.max_warmup_iters = max_warmup_iters
        self.warmup_cv_threshold = warmup_cv_threshold
        self.profile_dir = Path(profile_dir) if profile_dir is not None else None
        self.alpha = alpha
        has_non_cpu = any(
            _provider_name(entry) != "CPUExecutionProvider" for entry in self.providers
        )
        if has_non_cpu and _provider_name(self.providers[0]) == "CPUExecutionProvider":
            raise ValueError(
                "Mixed CPU-first provider list with non-CPU execution provider is forbidden: "
                f"{[_provider_name(e) for e in self.providers]}"
            )
        self.require_provider = bool(require_provider or has_non_cpu)

    def _validate_available_providers(self) -> None:
        if not self.require_provider:
            return
        available = list(ort.get_available_providers())
        requested = [_provider_name(entry) for entry in self.providers]
        primary = requested[0]
        if primary in available:
            return
        hint = _PROVIDER_INSTALL_HINTS.get(primary)
        hint_msg = f" Install with: {hint}." if hint else ""
        raise EpProviderMismatchError(
            f"Requested primary ONNX Runtime execution provider {primary!r} is not "
            f"available in this environment (requested: {requested}, available: {available})."
            f"{hint_msg}"
        )

    def benchmark(
        self,
        model_path_or_proto: Path | str | onnx.ModelProto,
        input_feed: Any,
        warmup_iters: int = 10,
        timed_iters: int = 50,
        enable_profiling: bool = False,
    ) -> LatencyStats:
        _validate_iters(warmup_iters, timed_iters)
        _maybe_add_openvino_win_libs(self.providers)
        self._validate_available_providers()
        temp_model_dir: tempfile.TemporaryDirectory[str] | None = None
        if isinstance(model_path_or_proto, onnx.ModelProto) and not _has_external_data(
            model_path_or_proto
        ):
            from markat.ponnx.materializer import (
                EXTERNAL_DATA_THRESHOLD_BYTES,
                estimate_proto_bytes,
            )

            if estimate_proto_bytes(model_path_or_proto) >= EXTERNAL_DATA_THRESHOLD_BYTES:
                temp_model_dir = tempfile.TemporaryDirectory(
                    prefix="markat_ort_ext_",
                    ignore_cleanup_errors=True,
                )
                tmp_onnx = Path(temp_model_dir.name) / "model.onnx"
                clone = onnx.ModelProto()
                clone.CopyFrom(model_path_or_proto)
                onnx.save_model(
                    clone,
                    str(tmp_onnx),
                    save_as_external_data=True,
                    all_tensors_to_one_file=True,
                    location="model.onnx.data",
                    size_threshold=1024,
                )
                session_source: bytes | str = str(tmp_onnx)
            else:
                session_source = _session_source(model_path_or_proto)
        else:
            session_source = _session_source(model_path_or_proto)

        primary_ep = _provider_name(self.providers[0])
        is_non_cpu = primary_ep != "CPUExecutionProvider"
        sess_opts = (
            _clone_session_options(
                self.session_options,
                session_config_entries=self.session_config_entries or None,
                disable_cpu_ep_fallback=is_non_cpu,
            )
            if (enable_profiling or is_non_cpu or self.session_config_entries)
            else self.session_options
        )
        temp_profile_dir: tempfile.TemporaryDirectory[str] | None = None
        if enable_profiling:
            assert sess_opts is not None
            sess_opts.enable_profiling = True
            if self.profile_dir is not None:
                self.profile_dir.mkdir(parents=True, exist_ok=True)
                sess_opts.profile_file_prefix = str(self.profile_dir / "ort_profile")
            else:
                temp_profile_dir = tempfile.TemporaryDirectory(
                    prefix="markat_ort_profile_",
                    ignore_cleanup_errors=True,
                )
                sess_opts.profile_file_prefix = str(
                    Path(temp_profile_dir.name) / "ort_profile"
                )

        session: ort.InferenceSession | None = None
        ov_cleanup: list[Path] = []
        try:
            session_source = _inline_external_data_for_openvino(
                session_source, primary_ep, cleanup_paths=ov_cleanup
            )
            session_providers = (
                [self.providers[0]]
                if self.require_provider and is_non_cpu
                else self.providers
            )
            if primary_ep == "TensorrtExecutionProvider":
                from markat.resolve.trt import adjust_trt_providers_for_model

                session_providers = adjust_trt_providers_for_model(
                    session_providers, model_path_or_proto
                )
            session = ort.InferenceSession(
                session_source,
                sess_options=sess_opts,
                providers=session_providers,
            )
            if self.require_provider:
                active_providers = [str(p) for p in session.get_providers()]
                if not active_providers or active_providers[0] != primary_ep:
                    raise EpProviderMismatchError(
                        f"Requested primary ONNX Runtime execution provider {primary_ep!r} "
                        f"is not active first in the created InferenceSession "
                        f"(active: {active_providers}, requested: {session_providers})."
                    )
            feeds = _build_feeds(session, input_feed)

            self._run_warmup(session, feeds, warmup_iters)

            gc_was_enabled = gc.isenabled()
            gc.disable()
            latencies_ms: list[float] = []
            try:
                for _ in range(timed_iters):
                    start = time.perf_counter()
                    session.run(None, feeds)
                    latencies_ms.append((time.perf_counter() - start) * 1000.0)
            finally:
                if gc_was_enabled:
                    gc.enable()

            profile_trace_opt: Any | None = None
            if enable_profiling:
                prof_path_str = session.end_profiling()
                if temp_profile_dir is not None:
                    # Inline parsed trace before temp_profile_dir is removed.
                    prof_file = Path(prof_path_str)
                    if prof_file.is_file():
                        profile_trace_opt = json.loads(prof_file.read_text(encoding="utf-8"))
                else:
                    profile_trace_opt = prof_path_str

            return compute_latency_stats(
                latencies_ms,
                profile_trace_opt=profile_trace_opt,
                alpha=self.alpha,
            )
        finally:
            session = None
            for tmp_ov in ov_cleanup:
                tmp_ov.unlink(missing_ok=True)
            if temp_profile_dir is not None:
                gc.collect()
                temp_profile_dir.cleanup()
            if temp_model_dir is not None:
                gc.collect()
                temp_model_dir.cleanup()

    def _run_warmup(
        self,
        session: ort.InferenceSession,
        feeds: dict[str, Any],
        warmup_iters: int,
    ) -> int:
        if warmup_iters == 0:
            return 0
        max_iters = (
            self.max_warmup_iters
            if self.max_warmup_iters is not None
            else (warmup_iters * 2 if self.adaptive_warmup else warmup_iters)
        )
        max_iters = max(warmup_iters, max_iters)

        window: list[float] = []
        executed = 0
        for idx in range(max_iters):
            start = time.perf_counter()
            session.run(None, feeds)
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            executed += 1
            if not self.adaptive_warmup:
                continue
            window.append(elapsed_ms)
            if len(window) > 5:
                window.pop(0)
            if idx + 1 >= warmup_iters and len(window) >= 3:
                arr = np.asarray(window, dtype=np.float64)
                mean = float(arr.mean())
                if mean > 0.0 and float(arr.std(ddof=1)) / mean <= self.warmup_cv_threshold:
                    break
        return executed


def _serialize_trtexec_inputs(
    input_feed: Any, work_dir: Path
) -> str | None:
    if input_feed is None:
        return None
    if isinstance(input_feed, (str, Path)):
        return str(input_feed)
    if isinstance(input_feed, dict):
        parts: list[str] = []
        for idx, (name, val) in enumerate(input_feed.items()):
            arr = (
                val.detach().cpu().numpy()
                if isinstance(val, torch.Tensor)
                else np.asarray(val)
            )
            bin_path = work_dir / f"input_{idx}.bin"
            arr.tofile(bin_path)
            parts.append(f"{name}:{bin_path}")
        return ",".join(parts)
    raise TypeError(
        "TrtexecOracle input_feed must be None, a loadInputs spec string/Path, "
        "or a dict mapping tensor names to arrays"
    )


def _parse_trtexec_stdout(stdout: str) -> LatencyStats:
    import re

    patterns = {
        "mean": re.compile(r"\bmean\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)\s*ms"),
        "median": re.compile(r"\bmedian\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)\s*ms"),
        "p95": re.compile(
            r"\bpercentile\(95(?:\.0+)?%\)\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)\s*ms"
        ),
        "p99": re.compile(
            r"\bpercentile\(99(?:\.0+)?%\)\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)\s*ms"
        ),
    }
    found: dict[str, float] = {}
    for key, pat in patterns.items():
        matches = pat.findall(stdout)
        if matches:
            found[key] = float(matches[-1])
    if "mean" not in found:
        raise ValueError("failed to parse trtexec latency output")
    mean_ms = found["mean"]
    p50_ms = found.get("median", mean_ms)
    p95_ms = found.get("p95", p50_ms)
    p99_ms = found.get("p99", p95_ms)
    return LatencyStats(
        p50_ms=p50_ms,
        p95_ms=p95_ms,
        p99_ms=p99_ms,
        mean_ms=mean_ms,
        std_ms=0.0,
        ci_low_ms=mean_ms,
        ci_high_ms=mean_ms,
        num_samples=1,
    )


class TrtexecOracle:
    """TensorRT ``trtexec`` subprocess oracle driver."""

    def __init__(
        self,
        trtexec_bin: str | Path = "trtexec",
        *,
        timing_cache_file: Path | str | None = None,
        extra_args: Sequence[str] = (),
        runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
        alpha: float = 0.05,
    ) -> None:
        _validate_alpha(alpha)
        self.trtexec_bin = str(trtexec_bin)
        self.timing_cache_file = (
            Path(timing_cache_file) if timing_cache_file is not None else None
        )
        self.extra_args = tuple(extra_args)
        self._runner = runner
        self.alpha = alpha

    def benchmark(
        self,
        model_path_or_proto: Path | str | onnx.ModelProto,
        input_feed: Any,
        warmup_iters: int = 10,
        timed_iters: int = 50,
        enable_profiling: bool = False,
    ) -> LatencyStats:
        _validate_iters(warmup_iters, timed_iters)
        with tempfile.TemporaryDirectory(prefix="markat_trtexec_") as tmp:
            work_dir = Path(tmp)
            if isinstance(model_path_or_proto, (bytes, bytearray)):
                raw_bytes = bytes(model_path_or_proto)
                proto = onnx.load_from_string(raw_bytes)
                if _has_external_data(proto):
                    raise ValueError(
                        "ONNX bytes store weights in external data; pass the .onnx file path "
                        "instead so trtexec can resolve its sidecar files."
                    )
                onnx_path = work_dir / "model.onnx"
                onnx_path.write_bytes(raw_bytes)
            elif isinstance(model_path_or_proto, onnx.ModelProto):
                if _has_external_data(model_path_or_proto):
                    raise ValueError(
                        "this ModelProto stores weights in external data; pass the "
                        "artifact path instead so trtexec can resolve the sidecar"
                    )
                onnx_path = work_dir / "model.onnx"
                from markat.ponnx.materializer import (
                    EXTERNAL_DATA_THRESHOLD_BYTES,
                    estimate_proto_bytes,
                )

                if estimate_proto_bytes(model_path_or_proto) >= EXTERNAL_DATA_THRESHOLD_BYTES:
                    clone = onnx.ModelProto()
                    clone.CopyFrom(model_path_or_proto)
                    onnx.save_model(
                        clone,
                        str(onnx_path),
                        save_as_external_data=True,
                        all_tensors_to_one_file=True,
                        location="model.onnx.data",
                        size_threshold=1024,
                    )
                else:
                    onnx_path.write_bytes(model_path_or_proto.SerializeToString())
            else:
                onnx_path = Path(model_path_or_proto)
                if not onnx_path.exists():
                    raise FileNotFoundError(f"ONNX artifact not found: {onnx_path}")

            times_path = work_dir / "times.json"
            profile_path = work_dir / "profile.json"
            cmd = [
                self.trtexec_bin,
                f"--onnx={onnx_path}",
                f"--warmUp={warmup_iters}",
                f"--iterations={timed_iters}",
                f"--exportTimes={times_path}",
            ]
            load_inputs = _serialize_trtexec_inputs(input_feed, work_dir)
            if load_inputs:
                cmd.append(f"--loadInputs={load_inputs}")
            if self.timing_cache_file is not None:
                cmd.append(f"--timingCacheFile={self.timing_cache_file}")
            if enable_profiling:
                cmd.extend(["--dumpProfile", f"--exportProfile={profile_path}"])
            cmd.extend(self.extra_args)

            proc = self._runner(
                cmd,
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                raise RuntimeError(
                    f"trtexec failed with exit code {proc.returncode}: {proc.stderr or proc.stdout}"
                )

            profile_trace_opt: Any | None = None
            if enable_profiling and profile_path.exists():
                profile_trace_opt = json.loads(profile_path.read_text(encoding="utf-8"))

            if times_path.exists():
                raw_times = json.loads(times_path.read_text(encoding="utf-8"))
                samples = [
                    float(entry.get("computeMs", entry.get("latencyMs")))
                    for entry in raw_times
                    if "computeMs" in entry or "latencyMs" in entry
                ]
                if samples:
                    return compute_latency_stats(
                        samples,
                        profile_trace_opt=profile_trace_opt,
                        alpha=self.alpha,
                    )

            stats = _parse_trtexec_stdout(proc.stdout)
            return LatencyStats(
                p50_ms=stats.p50_ms,
                p95_ms=stats.p95_ms,
                p99_ms=stats.p99_ms,
                mean_ms=stats.mean_ms,
                std_ms=stats.std_ms,
                ci_low_ms=stats.ci_low_ms,
                ci_high_ms=stats.ci_high_ms,
                num_samples=stats.num_samples,
                profile_trace_opt=profile_trace_opt,
            )


class RemoteHilOracle:
    """Remote hardware-in-the-loop oracle over a pluggable RPC/SSH callable."""

    def __init__(
        self,
        transport: Callable[[dict[str, Any]], LatencyStats | dict[str, Any]],
        *,
        target: str = "remote-hil",
        alpha: float = 0.05,
    ) -> None:
        _validate_alpha(alpha)
        self.transport = transport
        self.target = target
        self.alpha = alpha

    def benchmark(
        self,
        model_path_or_proto: Path | str | onnx.ModelProto,
        input_feed: Any,
        warmup_iters: int = 10,
        timed_iters: int = 50,
        enable_profiling: bool = False,
    ) -> LatencyStats:
        _validate_iters(warmup_iters, timed_iters)
        temp_model_dir: tempfile.TemporaryDirectory[str] | None = None
        try:
            if isinstance(model_path_or_proto, (bytes, bytearray)):
                raw_bytes = bytes(model_path_or_proto)
                proto = onnx.load_from_string(raw_bytes)
                if _has_external_data(proto):
                    raise ValueError(
                        "ONNX bytes store weights in external data; pass the .onnx file path "
                        "instead so RemoteHilOracle can attach sidecar files."
                    )
                temp_model_dir = tempfile.TemporaryDirectory(
                    prefix="markat_hil_bytes_",
                    ignore_cleanup_errors=True,
                )
                tmp_onnx = Path(temp_model_dir.name) / "model.onnx"
                tmp_onnx.write_bytes(raw_bytes)
                model_payload: dict[str, Any] = {"model_path": str(tmp_onnx)}
            elif isinstance(model_path_or_proto, onnx.ModelProto):
                if _has_external_data(model_path_or_proto):
                    raise ValueError(
                        "this ModelProto stores weights in external data; pass the "
                        "artifact path instead so RemoteHilOracle can attach sidecars"
                    )
                from markat.ponnx.materializer import (
                    EXTERNAL_DATA_THRESHOLD_BYTES,
                    estimate_proto_bytes,
                )

                if estimate_proto_bytes(model_path_or_proto) >= EXTERNAL_DATA_THRESHOLD_BYTES:
                    temp_model_dir = tempfile.TemporaryDirectory(
                        prefix="markat_hil_ext_",
                        ignore_cleanup_errors=True,
                    )
                    tmp_onnx = Path(temp_model_dir.name) / "model.onnx"
                    clone = onnx.ModelProto()
                    clone.CopyFrom(model_path_or_proto)
                    onnx.save_model(
                        clone,
                        str(tmp_onnx),
                        save_as_external_data=True,
                        all_tensors_to_one_file=True,
                        location="model.onnx.data",
                        size_threshold=1024,
                    )
                    model_payload = {
                        "model_path": str(tmp_onnx),
                        "external_data_paths": [str(Path(temp_model_dir.name) / "model.onnx.data")],
                    }
                else:
                    model_payload = {
                        "model_bytes": model_path_or_proto.SerializeToString()
                    }
            else:
                path = Path(model_path_or_proto)
                if not path.exists():
                    raise FileNotFoundError(f"ONNX artifact not found: {path}")
                model_payload = {"model_path": str(path)}
                ext_files = _collect_external_data_files(path)
                if ext_files:
                    model_payload["external_data_paths"] = ext_files

            request: dict[str, Any] = {
                **model_payload,
                "input_feed": input_feed,
                "warmup_iters": warmup_iters,
                "timed_iters": timed_iters,
                "enable_profiling": enable_profiling,
                "target": self.target,
            }
            response = self.transport(request)
        finally:
            if temp_model_dir is not None:
                temp_model_dir.cleanup()
        if isinstance(response, LatencyStats):
            return response
        if not isinstance(response, dict):
            raise TypeError(
                f"RemoteHilOracle transport must return LatencyStats or dict, got {type(response).__name__}"
            )
        if "samples_ms" in response:
            return compute_latency_stats(
                response["samples_ms"],
                profile_trace_opt=response.get("profile_trace_opt"),
                alpha=self.alpha,
            )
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
        missing = [k for k in required if k not in response]
        if missing:
            raise ValueError(
                f"RemoteHilOracle response missing required keys: {missing}"
            )
        return LatencyStats(
            p50_ms=float(response["p50_ms"]),
            p95_ms=float(response["p95_ms"]),
            p99_ms=float(response["p99_ms"]),
            mean_ms=float(response["mean_ms"]),
            std_ms=float(response["std_ms"]),
            ci_low_ms=float(response["ci_low_ms"]),
            ci_high_ms=float(response["ci_high_ms"]),
            num_samples=int(response["num_samples"]),
            profile_trace_opt=response.get("profile_trace_opt"),
        )


class MockRuntimeOracle:
    """Deterministic sample-generating oracle for CI unit testing."""

    def __init__(
        self,
        base_latency_ms: float = 10.0,
        jitter_ms: float = 0.5,
        *,
        seed: int = 42,
        profile_trace: Any | None = None,
        alpha: float = 0.05,
    ) -> None:
        _validate_alpha(alpha)
        if base_latency_ms <= 0.0:
            raise ValueError(
                f"base_latency_ms must be positive, got {base_latency_ms}"
            )
        if jitter_ms < 0.0:
            raise ValueError(f"jitter_ms must be non-negative, got {jitter_ms}")
        self.base_latency_ms = float(base_latency_ms)
        self.jitter_ms = float(jitter_ms)
        self.seed = seed
        self.profile_trace = profile_trace
        self.alpha = alpha

    def benchmark(
        self,
        model_path_or_proto: Path | str | onnx.ModelProto,
        input_feed: Any,
        warmup_iters: int = 10,
        timed_iters: int = 50,
        enable_profiling: bool = False,
    ) -> LatencyStats:
        _validate_iters(warmup_iters, timed_iters)
        _ = (model_path_or_proto, input_feed)
        rng = np.random.default_rng(self.seed)
        if self.jitter_ms == 0.0:
            samples = np.full(timed_iters, self.base_latency_ms, dtype=np.float64)
        else:
            samples = np.maximum(
                1.0e-6,
                rng.normal(
                    loc=self.base_latency_ms,
                    scale=self.jitter_ms,
                    size=timed_iters,
                ),
            )
        trace: Any | None = None
        if enable_profiling:
            trace = (
                self.profile_trace
                if self.profile_trace is not None
                else {
                    "oracle": "mock",
                    "warmup_iters": warmup_iters,
                    "timed_iters": timed_iters,
                }
            )
        return compute_latency_stats(
            samples,
            profile_trace_opt=trace,
            alpha=self.alpha,
            seed=self.seed,
        )


def _to_numpy(value: Any) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _block_until_ready(output: Any, jax_mod: Any) -> None:
    tree_util = getattr(jax_mod, "tree_util", None)
    if tree_util is not None and hasattr(tree_util, "tree_map"):
        tree_util.tree_map(
            lambda leaf: leaf.block_until_ready()
            if hasattr(leaf, "block_until_ready")
            else leaf,
            output,
        )
        return
    if hasattr(output, "block_until_ready"):
        output.block_until_ready()
    elif isinstance(output, (tuple, list)):
        for item in output:
            if hasattr(item, "block_until_ready"):
                item.block_until_ready()
    elif isinstance(output, dict):
        for item in output.values():
            if hasattr(item, "block_until_ready"):
                item.block_until_ready()


def _lower_unsupported_ops_for_jaxort(model_proto: onnx.ModelProto) -> onnx.ModelProto:
    """Lower ``LayerNormalization`` and ``Clip`` into XLA-native ONNX ops for ``jaxonnxruntime``.

    ``jaxonnxruntime`` lacks ``LayerNormalization`` and calls JAX's removed
    ``jnp.clip(..., a_max=...)`` keyword argument on ``Clip``. XLA fuses the
    resulting ``ReduceMean``/``Sub``/``Mul``/``Add``/``Sqrt``/``Div`` and
    ``Max``/``Min`` sequences back into single TPU kernels.
    """
    has_target = any(
        n.op_type
        in (
            "LayerNormalization",
            "Clip",
            "IsNaN",
            "HardSwish",
            "HardSigmoid",
            "GreaterOrEqual",
            "LessOrEqual",
            "Tile",
            "Pad",
            "Slice",
            "Conv",
            "Resize",
        )
        for n in model_proto.graph.node
    )
    if not has_target:
        return model_proto

    patched = onnx.ModelProto()
    patched.CopyFrom(model_proto)
    init_arrays: dict[str, np.ndarray] = {
        init.name: onnx.numpy_helper.to_array(init)
        for init in patched.graph.initializer
        if init.name and init.data_type != onnx.TensorProto.BFLOAT16
    }
    for _cn in patched.graph.node:
        if not _cn.output:
            continue
        _out = _cn.output[0]
        if _cn.op_type == "Constant":
            for _a in _cn.attribute:
                if _a.name == "value" and _a.t.data_type != onnx.TensorProto.BFLOAT16:
                    init_arrays[_out] = onnx.numpy_helper.to_array(_a.t)
                elif _a.name == "value_int":
                    init_arrays[_out] = np.array(_a.i, dtype=np.int64)
                elif _a.name == "value_ints":
                    init_arrays[_out] = np.array(list(_a.ints), dtype=np.int64)
                elif _a.name == "value_float":
                    init_arrays[_out] = np.array(_a.f, dtype=np.float32)
                elif _a.name == "value_floats":
                    init_arrays[_out] = np.array(list(_a.floats), dtype=np.float32)
        elif _cn.op_type == "Concat" and _cn.input:
            if all(inp in init_arrays for inp in _cn.input):
                _axis = 0
                for _a in _cn.attribute:
                    if _a.name == "axis":
                        _axis = int(_a.i)
                try:
                    init_arrays[_out] = np.concatenate(
                        [np.asarray(init_arrays[inp]) for inp in _cn.input],
                        axis=_axis,
                    )
                except ValueError:
                    pass
        elif _cn.op_type == "Unsqueeze" and _cn.input and _cn.input[0] in init_arrays:
            _axes_vals: list[int] | None = None
            if len(_cn.input) >= 2 and _cn.input[1]:
                if _cn.input[1] in init_arrays:
                    _axes_vals = [int(x) for x in np.asarray(init_arrays[_cn.input[1]]).reshape(-1).tolist()]
            else:
                for _a in _cn.attribute:
                    if _a.name == "axes":
                        _axes_vals = [int(x) for x in _a.ints]
                        break
            if _axes_vals is not None:
                try:
                    init_arrays[_out] = np.expand_dims(
                        np.asarray(init_arrays[_cn.input[0]]),
                        axis=tuple(_axes_vals),
                    )
                except ValueError:
                    pass
        elif _cn.op_type == "Squeeze" and _cn.input and _cn.input[0] in init_arrays:
            _axes_vals = None
            _axes_ok = True
            if len(_cn.input) >= 2 and _cn.input[1]:
                if _cn.input[1] in init_arrays:
                    _axes_vals = [int(x) for x in np.asarray(init_arrays[_cn.input[1]]).reshape(-1).tolist()]
                else:
                    _axes_ok = False
            else:
                for _a in _cn.attribute:
                    if _a.name == "axes":
                        _axes_vals = [int(x) for x in _a.ints]
                        break
            if _axes_ok:
                try:
                    _arr = np.asarray(init_arrays[_cn.input[0]])
                    init_arrays[_out] = (
                        np.squeeze(_arr, axis=tuple(_axes_vals)) if _axes_vals is not None else np.squeeze(_arr)
                    )
                except ValueError:
                    pass
        elif (
            _cn.op_type == "Reshape"
            and len(_cn.input) >= 2
            and _cn.input[0] in init_arrays
            and _cn.input[1] in init_arrays
        ):
            _allowzero = 0
            for _a in _cn.attribute:
                if _a.name == "allowzero":
                    _allowzero = int(_a.i)
                    break
            try:
                _arr = np.asarray(init_arrays[_cn.input[0]])
                _shape = [int(x) for x in np.asarray(init_arrays[_cn.input[1]]).reshape(-1).tolist()]
                if not _allowzero:
                    _shape = [
                        int(_arr.shape[i]) if d == 0 and i < _arr.ndim else d
                        for i, d in enumerate(_shape)
                    ]
                init_arrays[_out] = _arr.reshape(_shape)
            except ValueError:
                pass
        elif _cn.op_type == "Cast" and _cn.input and _cn.input[0] in init_arrays:
            _to_dt = 0
            for _a in _cn.attribute:
                if _a.name == "to":
                    _to_dt = int(_a.i)
                    break
            if _to_dt and _to_dt != onnx.TensorProto.BFLOAT16:
                try:
                    _np_dt = onnx.helper.tensor_dtype_to_np_dtype(_to_dt)
                    init_arrays[_out] = np.asarray(init_arrays[_cn.input[0]]).astype(_np_dt)
                except (KeyError, ValueError, TypeError):
                    pass
        elif (
            _cn.op_type == "Add"
            and len(_cn.input) >= 2
            and _cn.input[0] in init_arrays
            and _cn.input[1] in init_arrays
        ):
            try:
                init_arrays[_out] = np.add(
                    np.asarray(init_arrays[_cn.input[0]]),
                    np.asarray(init_arrays[_cn.input[1]]),
                )
            except (ValueError, TypeError):
                pass
        elif (
            _cn.op_type == "Mul"
            and len(_cn.input) >= 2
            and _cn.input[0] in init_arrays
            and _cn.input[1] in init_arrays
        ):
            try:
                init_arrays[_out] = np.multiply(
                    np.asarray(init_arrays[_cn.input[0]]),
                    np.asarray(init_arrays[_cn.input[1]]),
                )
            except (ValueError, TypeError):
                pass
        elif (
            _cn.op_type == "Slice"
            and len(_cn.input) >= 3
            and _cn.input[0] in init_arrays
            and _cn.input[1] in init_arrays
            and _cn.input[2] in init_arrays
        ):
            try:
                _arr = np.asarray(init_arrays[_cn.input[0]])
                _starts = [int(x) for x in np.asarray(init_arrays[_cn.input[1]]).reshape(-1).tolist()]
                _ends = [int(x) for x in np.asarray(init_arrays[_cn.input[2]]).reshape(-1).tolist()]
                _slice_ok = True
                if len(_cn.input) >= 4 and _cn.input[3]:
                    if _cn.input[3] in init_arrays:
                        _axes = [int(x) for x in np.asarray(init_arrays[_cn.input[3]]).reshape(-1).tolist()]
                    else:
                        _slice_ok = False
                else:
                    _axes = list(range(len(_starts)))
                if len(_cn.input) >= 5 and _cn.input[4]:
                    if _cn.input[4] in init_arrays:
                        _steps = [int(x) for x in np.asarray(init_arrays[_cn.input[4]]).reshape(-1).tolist()]
                    else:
                        _slice_ok = False
                else:
                    _steps = [1] * len(_starts)
                if _slice_ok and len(_starts) == len(_ends) == len(_axes) == len(_steps):
                    _slices = [slice(None)] * _arr.ndim
                    for _ax, _st, _en, _sp in zip(_axes, _starts, _ends, _steps):
                        _slices[_ax] = slice(_st, _en, _sp)
                    init_arrays[_out] = _arr[tuple(_slices)]
            except (ValueError, IndexError):
                pass
        elif _cn.op_type == "Transpose" and _cn.input and _cn.input[0] in init_arrays:
            _perm: list[int] | None = None
            for _a in _cn.attribute:
                if _a.name == "perm":
                    _perm = [int(x) for x in _a.ints]
                    break
            try:
                _arr = np.asarray(init_arrays[_cn.input[0]])
                init_arrays[_out] = (
                    np.transpose(_arr, axes=_perm) if _perm is not None else np.transpose(_arr)
                )
            except (ValueError, TypeError):
                pass
    tensor_dtypes: dict[str, int] = {}
    for vi in (*patched.graph.input, *patched.graph.value_info, *patched.graph.output):
        if vi.name and vi.type.tensor_type.elem_type:
            tensor_dtypes[vi.name] = int(vi.type.tensor_type.elem_type)
    for init in patched.graph.initializer:
        if init.name and init.data_type:
            tensor_dtypes[init.name] = int(init.data_type)
    _FLOAT_DTYPES = (
        onnx.TensorProto.FLOAT,
        onnx.TensorProto.FLOAT16,
        onnx.TensorProto.BFLOAT16,
    )
    _BOOL_OUT_OPS = frozenset(
        {"Equal", "Less", "Greater", "LessOrEqual", "GreaterOrEqual", "IsNaN", "IsInf", "Not", "And", "Or", "Xor"}
    )
    _INT64_OUT_OPS = frozenset({"ArgMax", "ArgMin", "Shape", "Size"})
    _SAME_DTYPE_OPS = frozenset(
        {
            "Identity",
            "Relu",
            "Sigmoid",
            "Tanh",
            "Gelu",
            "LeakyRelu",
            "Clip",
            "Abs",
            "Neg",
            "Sqrt",
            "Exp",
            "Log",
            "Erf",
            "Sin",
            "Cos",
            "Softmax",
            "Reshape",
            "Transpose",
            "Flatten",
            "Squeeze",
            "Unsqueeze",
            "Slice",
            "Pad",
            "Expand",
            "Concat",
            "Split",
            "Gather",
            "Add",
            "Sub",
            "Mul",
            "Div",
            "Max",
            "Min",
            "Pow",
            "Tile",
            "MatMul",
            "Gemm",
            "BatchNormalization",
            "InstanceNormalization",
            "GroupNormalization",
            "MaxPool",
            "AveragePool",
            "GlobalAveragePool",
            "Resize",
            "ReduceMean",
            "ReduceSum",
            "ReduceMax",
        }
    )
    new_nodes: list[onnx.NodeProto] = []
    graph_output_names = {o.name for o in patched.graph.output if o.name}
    eps_counter = 0

    for node in patched.graph.node:
        if node.op_type == "LayerNormalization" and len(node.input) >= 2 and node.output:
            x_in = node.input[0]
            scale_in = node.input[1]
            bias_in = node.input[2] if len(node.input) >= 3 and node.input[2] else ""
            out_name = node.output[0]
            axis = -1
            eps = 1e-5
            for attr in node.attribute:
                if attr.name == "axis":
                    axis = int(attr.i)
                elif attr.name == "epsilon":
                    eps = float(attr.f)
            prefix = f"{node.name or f'ln_{eps_counter}'}_decomp"
            eps_name = f"{prefix}_eps"
            eps_counter += 1
            x_dt = tensor_dtypes.get(x_in, onnx.TensorProto.FLOAT)
            if x_dt == onnx.TensorProto.FLOAT16:
                fp16_eps = np.float16(eps)
                if eps > 0.0 and float(fp16_eps) == 0.0:
                    fp16_eps = np.nextafter(np.float16(0.0), np.float16(1.0))
                eps_tensor = onnx.numpy_helper.from_array(np.array(fp16_eps, dtype=np.float16), name=eps_name)
            elif x_dt == onnx.TensorProto.DOUBLE:
                eps_tensor = onnx.numpy_helper.from_array(np.array(eps, dtype=np.float64), name=eps_name)
            elif x_dt == onnx.TensorProto.BFLOAT16:
                eps_f32_name = f"{eps_name}_f32"
                patched.graph.initializer.append(
                    onnx.numpy_helper.from_array(np.array(eps, dtype=np.float32), name=eps_f32_name)
                )
                new_nodes.append(
                    onnx.helper.make_node("Cast", [eps_f32_name], [eps_name], name=f"{prefix}_eps_cast", to=onnx.TensorProto.BFLOAT16)
                )
                eps_tensor = None
            else:
                eps_tensor = onnx.numpy_helper.from_array(np.array(eps, dtype=np.float32), name=eps_name)
            if eps_tensor is not None:
                patched.graph.initializer.append(eps_tensor)
            tensor_dtypes[out_name] = x_dt
            mean_out_name = node.output[1] if len(node.output) >= 2 and node.output[1] else ""
            inv_std_out_name = node.output[2] if len(node.output) >= 3 and node.output[2] else ""
            mean_out = mean_out_name or f"{prefix}_mean"
            if mean_out_name:
                tensor_dtypes[mean_out_name] = x_dt
            diff_out = f"{prefix}_diff"
            sq_out = f"{prefix}_sq"
            var_out = f"{prefix}_var"
            var_eps_out = f"{prefix}_var_eps"
            std_out = f"{prefix}_std"
            norm_out = f"{prefix}_norm"
            scaled_out = f"{prefix}_scaled" if bias_in else out_name
            axes_name = f"{prefix}_axes"
            patched.graph.initializer.append(
                onnx.numpy_helper.from_array(np.array([axis], dtype=np.int64), name=axes_name)
            )
            new_nodes.append(
                onnx.helper.make_node("ReduceMean", [x_in, axes_name], [mean_out], name=f"{prefix}_mean_n", keepdims=1)
            )
            new_nodes.append(
                onnx.helper.make_node("Sub", [x_in, mean_out], [diff_out], name=f"{prefix}_sub_n")
            )
            new_nodes.append(
                onnx.helper.make_node("Mul", [diff_out, diff_out], [sq_out], name=f"{prefix}_sq_n")
            )
            new_nodes.append(
                onnx.helper.make_node("ReduceMean", [sq_out, axes_name], [var_out], name=f"{prefix}_var_n", keepdims=1)
            )
            new_nodes.append(
                onnx.helper.make_node("Add", [var_out, eps_name], [var_eps_out], name=f"{prefix}_add_eps_n")
            )
            new_nodes.append(
                onnx.helper.make_node("Sqrt", [var_eps_out], [std_out], name=f"{prefix}_sqrt_n")
            )
            if inv_std_out_name:
                tensor_dtypes[inv_std_out_name] = x_dt
                new_nodes.append(
                    onnx.helper.make_node("Reciprocal", [std_out], [inv_std_out_name], name=f"{prefix}_inv_std_n")
                )
            new_nodes.append(
                onnx.helper.make_node("Div", [diff_out, std_out], [norm_out], name=f"{prefix}_div_n")
            )
            new_nodes.append(
                onnx.helper.make_node("Mul", [norm_out, scale_in], [scaled_out], name=f"{prefix}_mul_g_n")
            )
            if bias_in:
                new_nodes.append(
                    onnx.helper.make_node("Add", [scaled_out, bias_in], [out_name], name=f"{prefix}_add_b_n")
                )
        elif node.op_type == "Clip" and node.input and node.output:
            x_in = node.input[0]
            min_in = node.input[1] if len(node.input) >= 2 and node.input[1] else ""
            max_in = node.input[2] if len(node.input) >= 3 and node.input[2] else ""
            out_name = node.output[0]
            x_dt = tensor_dtypes.get(x_in)
            if x_dt is not None:
                tensor_dtypes[out_name] = x_dt
            prefix = f"{node.name or f'clip_{eps_counter}'}_decomp"
            eps_counter += 1
            cur = x_in
            if min_in and max_in:
                mid = f"{prefix}_lo"
                if x_dt is not None:
                    tensor_dtypes[mid] = x_dt
                new_nodes.append(onnx.helper.make_node("Max", [cur, min_in], [mid], name=f"{prefix}_max_n"))
                new_nodes.append(onnx.helper.make_node("Min", [mid, max_in], [out_name], name=f"{prefix}_min_n"))
            elif min_in:
                new_nodes.append(onnx.helper.make_node("Max", [cur, min_in], [out_name], name=f"{prefix}_max_n"))
            elif max_in:
                new_nodes.append(onnx.helper.make_node("Min", [cur, max_in], [out_name], name=f"{prefix}_min_n"))
            else:
                new_nodes.append(onnx.helper.make_node("Identity", [cur], [out_name], name=f"{prefix}_id_n"))
        elif node.op_type == "IsNaN" and node.input and node.output:
            x_in = node.input[0]
            out_name = node.output[0]
            tensor_dtypes[out_name] = onnx.TensorProto.BOOL
            prefix = f"{node.name or f'isnan_{eps_counter}'}_decomp"
            eps_counter += 1
            eq_out = f"{prefix}_eq"
            tensor_dtypes[eq_out] = onnx.TensorProto.BOOL
            new_nodes.append(onnx.helper.make_node("Equal", [x_in, x_in], [eq_out], name=f"{prefix}_eq_n"))
            new_nodes.append(onnx.helper.make_node("Not", [eq_out], [out_name], name=f"{prefix}_not_n"))
        elif node.op_type == "HardSwish" and node.input and node.output:
            x_in = node.input[0]
            out_name = node.output[0]
            x_dt = tensor_dtypes.get(x_in, onnx.TensorProto.FLOAT)
            tensor_dtypes[out_name] = x_dt
            prefix = f"{node.name or f'hardswish_{eps_counter}'}_decomp"
            eps_counter += 1
            const_specs = (
                ("inv6", 1.0 / 6.0),
                ("half", 0.5),
                ("zero", 0.0),
                ("one", 1.0),
            )
            const_names: dict[str, str] = {}
            for cname, cval in const_specs:
                tname = f"{prefix}_{cname}"
                const_names[cname] = tname
                if x_dt == onnx.TensorProto.FLOAT16:
                    patched.graph.initializer.append(
                        onnx.numpy_helper.from_array(np.array(cval, dtype=np.float16), name=tname)
                    )
                elif x_dt == onnx.TensorProto.DOUBLE:
                    patched.graph.initializer.append(
                        onnx.numpy_helper.from_array(np.array(cval, dtype=np.float64), name=tname)
                    )
                elif x_dt == onnx.TensorProto.BFLOAT16:
                    f32_name = f"{tname}_f32"
                    patched.graph.initializer.append(
                        onnx.numpy_helper.from_array(np.array(cval, dtype=np.float32), name=f32_name)
                    )
                    new_nodes.append(
                        onnx.helper.make_node("Cast", [f32_name], [tname], name=f"{tname}_cast", to=onnx.TensorProto.BFLOAT16)
                    )
                else:
                    patched.graph.initializer.append(
                        onnx.numpy_helper.from_array(np.array(cval, dtype=np.float32), name=tname)
                    )
            mul_s = f"{prefix}_mul_s"
            add_h = f"{prefix}_add_h"
            lo_c = f"{prefix}_lo"
            hi_c = f"{prefix}_hi"
            for tmp_n in (mul_s, add_h, lo_c, hi_c):
                tensor_dtypes[tmp_n] = x_dt
            new_nodes.append(onnx.helper.make_node("Mul", [x_in, const_names["inv6"]], [mul_s], name=f"{prefix}_mul_s_n"))
            new_nodes.append(onnx.helper.make_node("Add", [mul_s, const_names["half"]], [add_h], name=f"{prefix}_add_h_n"))
            new_nodes.append(onnx.helper.make_node("Max", [add_h, const_names["zero"]], [lo_c], name=f"{prefix}_max_n"))
            new_nodes.append(onnx.helper.make_node("Min", [lo_c, const_names["one"]], [hi_c], name=f"{prefix}_min_n"))
            new_nodes.append(onnx.helper.make_node("Mul", [x_in, hi_c], [out_name], name=f"{prefix}_out_n"))
        elif node.op_type == "HardSigmoid" and node.input and node.output:
            x_in = node.input[0]
            out_name = node.output[0]
            alpha = 0.2
            beta = 0.5
            for attr in node.attribute:
                if attr.name == "alpha":
                    alpha = float(attr.f)
                elif attr.name == "beta":
                    beta = float(attr.f)
            x_dt = tensor_dtypes.get(x_in, onnx.TensorProto.FLOAT)
            tensor_dtypes[out_name] = x_dt
            prefix = f"{node.name or f'hardsigmoid_{eps_counter}'}_decomp"
            eps_counter += 1
            const_specs = (
                ("alpha", alpha),
                ("beta", beta),
                ("zero", 0.0),
                ("one", 1.0),
            )
            const_names: dict[str, str] = {}
            for cname, cval in const_specs:
                tname = f"{prefix}_{cname}"
                const_names[cname] = tname
                if x_dt == onnx.TensorProto.FLOAT16:
                    patched.graph.initializer.append(
                        onnx.numpy_helper.from_array(np.array(cval, dtype=np.float16), name=tname)
                    )
                elif x_dt == onnx.TensorProto.DOUBLE:
                    patched.graph.initializer.append(
                        onnx.numpy_helper.from_array(np.array(cval, dtype=np.float64), name=tname)
                    )
                elif x_dt == onnx.TensorProto.BFLOAT16:
                    f32_name = f"{tname}_f32"
                    patched.graph.initializer.append(
                        onnx.numpy_helper.from_array(np.array(cval, dtype=np.float32), name=f32_name)
                    )
                    new_nodes.append(
                        onnx.helper.make_node("Cast", [f32_name], [tname], name=f"{tname}_cast", to=onnx.TensorProto.BFLOAT16)
                    )
                else:
                    patched.graph.initializer.append(
                        onnx.numpy_helper.from_array(np.array(cval, dtype=np.float32), name=tname)
                    )
            mul_a = f"{prefix}_mul_a"
            add_b = f"{prefix}_add_b"
            hi_c = f"{prefix}_hi"
            for tmp_n in (mul_a, add_b, hi_c):
                tensor_dtypes[tmp_n] = x_dt
            new_nodes.append(onnx.helper.make_node("Mul", [x_in, const_names["alpha"]], [mul_a], name=f"{prefix}_mul_a_n"))
            new_nodes.append(onnx.helper.make_node("Add", [mul_a, const_names["beta"]], [add_b], name=f"{prefix}_add_b_n"))
            new_nodes.append(onnx.helper.make_node("Min", [add_b, const_names["one"]], [hi_c], name=f"{prefix}_min_n"))
            new_nodes.append(onnx.helper.make_node("Max", [hi_c, const_names["zero"]], [out_name], name=f"{prefix}_max_n"))
        elif node.op_type == "Slice" and len(node.input) >= 3 and node.output:
            in_dt = tensor_dtypes.get(node.input[0])
            if in_dt is not None and node.output[0] not in tensor_dtypes:
                tensor_dtypes[node.output[0]] = in_dt
            patched_slice = node
            for idx, role in ((1, "starts"), (2, "ends")):
                inp_name = node.input[idx]
                arr_raw = init_arrays.get(inp_name)
                if arr_raw is None:
                    continue
                arr_np = np.asarray(arr_raw)
                if arr_np.dtype.kind not in ("i", "u"):
                    continue
                if np.any(arr_np > 2147483647) or np.any(arr_np < -2147483648):
                    if patched_slice is node:
                        patched_slice = onnx.NodeProto()
                        patched_slice.CopyFrom(node)
                    clamped_name = f"{node.name or f'slice_{eps_counter}'}_x32_{role}_{eps_counter}"
                    eps_counter += 1
                    clamped_arr = np.clip(arr_np, -2147483648, 2147483647).astype(np.int64)
                    patched.graph.initializer.append(
                        onnx.numpy_helper.from_array(clamped_arr, name=clamped_name)
                    )
                    init_arrays[clamped_name] = clamped_arr
                    patched_slice.input[idx] = clamped_name
            new_nodes.append(patched_slice)
        elif node.op_type == "GreaterOrEqual" and len(node.input) >= 2 and node.output:
            a_in, b_in = node.input[0], node.input[1]
            out_name = node.output[0]
            tensor_dtypes[out_name] = onnx.TensorProto.BOOL
            prefix = f"{node.name or f'ge_{eps_counter}'}_decomp"
            eps_counter += 1
            lt_out = f"{prefix}_lt"
            tensor_dtypes[lt_out] = onnx.TensorProto.BOOL
            new_nodes.append(onnx.helper.make_node("Less", [a_in, b_in], [lt_out], name=f"{prefix}_lt_n"))
            new_nodes.append(onnx.helper.make_node("Not", [lt_out], [out_name], name=f"{prefix}_not_n"))
        elif node.op_type == "LessOrEqual" and len(node.input) >= 2 and node.output:
            a_in, b_in = node.input[0], node.input[1]
            out_name = node.output[0]
            tensor_dtypes[out_name] = onnx.TensorProto.BOOL
            prefix = f"{node.name or f'le_{eps_counter}'}_decomp"
            eps_counter += 1
            gt_out = f"{prefix}_gt"
            tensor_dtypes[gt_out] = onnx.TensorProto.BOOL
            new_nodes.append(onnx.helper.make_node("Greater", [a_in, b_in], [gt_out], name=f"{prefix}_gt_n"))
            new_nodes.append(onnx.helper.make_node("Not", [gt_out], [out_name], name=f"{prefix}_not_n"))
        elif node.op_type == "Tile" and len(node.input) >= 2 and node.output:
            x_in, rep_in = node.input[0], node.input[1]
            out_name = node.output[0]
            x_dt = tensor_dtypes.get(x_in)
            if x_dt is not None:
                tensor_dtypes[out_name] = x_dt
            reps = init_arrays.get(rep_in)
            if reps is not None:
                rep_list = [int(r) for r in np.asarray(reps).reshape(-1).tolist()]
                active_axes = [(ax, r) for ax, r in enumerate(rep_list) if r > 1]
                prefix = f"{node.name or f'tile_{eps_counter}'}_decomp"
                eps_counter += 1
                if not active_axes:
                    new_nodes.append(onnx.helper.make_node("Identity", [x_in], [out_name], name=f"{prefix}_id_n"))
                else:
                    cur = x_in
                    for step_i, (ax, r) in enumerate(active_axes):
                        dst = out_name if step_i == len(active_axes) - 1 else f"{prefix}_ax{ax}"
                        if x_dt is not None:
                            tensor_dtypes[dst] = x_dt
                        new_nodes.append(
                            onnx.helper.make_node("Concat", [cur] * r, [dst], name=f"{prefix}_cat{ax}_n", axis=ax)
                        )
                        cur = dst
            else:
                new_nodes.append(node)
        elif node.op_type == "Pad" and len(node.input) >= 2 and node.output:
            x_in, pads_in = node.input[0], node.input[1]
            out_name = node.output[0]
            x_dt = tensor_dtypes.get(x_in)
            if x_dt is not None:
                tensor_dtypes[out_name] = x_dt
            pads_arr = init_arrays.get(pads_in)
            if pads_arr is not None and np.all(np.asarray(pads_arr) == 0):
                prefix = f"{node.name or f'pad_{eps_counter}'}_decomp"
                eps_counter += 1
                new_nodes.append(onnx.helper.make_node("Identity", [x_in], [out_name], name=f"{prefix}_id_n"))
            else:
                new_nodes.append(node)
        elif node.op_type == "Resize" and node.input and node.output:
            out_name = node.output[0]
            non_empty_inputs = [inp for inp in node.input if inp]
            folded_arr: np.ndarray | None = None
            if (
                out_name not in graph_output_names
                and non_empty_inputs
                and all(inp in init_arrays for inp in non_empty_inputs)
            ):
                try:
                    from onnx.reference import ReferenceEvaluator

                    resize_inits = [
                        onnx.numpy_helper.from_array(np.asarray(init_arrays[inp]), name=inp)
                        for inp in dict.fromkeys(non_empty_inputs)
                    ]
                    resize_node = onnx.NodeProto()
                    resize_node.CopyFrom(node)
                    default_opset = next(
                        (int(op.version) for op in patched.opset_import if op.domain in ("", "ai.onnx")),
                        18,
                    )
                    tmp_out_vi = onnx.helper.make_tensor_value_info(
                        out_name,
                        tensor_dtypes.get(node.input[0], onnx.TensorProto.FLOAT),
                        None,
                    )
                    tmp_model = onnx.helper.make_model(
                        onnx.helper.make_graph(
                            [resize_node],
                            "resize_fold",
                            [],
                            [tmp_out_vi],
                            initializer=resize_inits,
                        ),
                        opset_imports=[onnx.helper.make_opsetid("", default_opset)],
                        ir_version=min(max(int(patched.ir_version) or 10, 8), 10),
                    )
                    eval_out = ReferenceEvaluator(tmp_model).run(None, {})[0]
                    folded_arr = np.asarray(eval_out)
                except (ValueError, TypeError, RuntimeError, IndexError, KeyError) as exc:
                    _logger.debug(
                        "Skipping static Resize constant fold for %s: %s",
                        node.name or out_name,
                        exc,
                    )
                    folded_arr = None
            if folded_arr is not None:
                folded_proto = onnx.numpy_helper.from_array(folded_arr, name=out_name)
                patched.graph.initializer.append(folded_proto)
                init_arrays[out_name] = folded_arr
                tensor_dtypes[out_name] = int(folded_proto.data_type)
            else:
                in_dt = tensor_dtypes.get(node.input[0])
                if in_dt is not None and out_name not in tensor_dtypes:
                    tensor_dtypes[out_name] = in_dt
                new_nodes.append(node)
        elif node.op_type == "Conv" and len(node.input) >= 2 and node.output:
            patched_conv = onnx.NodeProto()
            patched_conv.CopyFrom(node)
            # Convert all-zero pads attr to auto_pad=VALID so jaxonnxruntime never
            # mis-validates 4-elem pads vs 4D axis or rejects auto_pad=NOTSET.
            stripped_zero_pads = False
            for attr_idx in range(len(patched_conv.attribute) - 1, -1, -1):
                attr = patched_conv.attribute[attr_idx]
                if attr.name == "pads" and attr.ints and all(int(p) == 0 for p in attr.ints):
                    del patched_conv.attribute[attr_idx]
                    stripped_zero_pads = True
            if stripped_zero_pads:
                found_auto_pad = False
                for attr in patched_conv.attribute:
                    if attr.name == "auto_pad":
                        attr.s = b"VALID"
                        found_auto_pad = True
                        break
                if not found_auto_pad:
                    patched_conv.attribute.append(onnx.helper.make_attribute("auto_pad", "VALID"))
            # Align floating input/weight/bias dtypes for lax.conv_general_dilated.
            x_in, w_in = patched_conv.input[0], patched_conv.input[1]
            x_dt = tensor_dtypes.get(x_in)
            w_dt = tensor_dtypes.get(w_in)
            if w_dt in _FLOAT_DTYPES:
                prefix = f"{node.name or f'conv_{eps_counter}'}_cast"
                used_prefix = False
                if x_dt in _FLOAT_DTYPES and x_dt != w_dt:
                    cast_x = f"{prefix}_x"
                    new_nodes.append(onnx.helper.make_node("Cast", [x_in], [cast_x], name=f"{prefix}_x_n", to=w_dt))
                    patched_conv.input[0] = cast_x
                    tensor_dtypes[cast_x] = w_dt
                    used_prefix = True
                if len(patched_conv.input) >= 3 and patched_conv.input[2]:
                    b_in = patched_conv.input[2]
                    b_dt = tensor_dtypes.get(b_in)
                    if b_dt in _FLOAT_DTYPES and b_dt != w_dt:
                        cast_b = f"{prefix}_b"
                        new_nodes.append(onnx.helper.make_node("Cast", [b_in], [cast_b], name=f"{prefix}_b_n", to=w_dt))
                        patched_conv.input[2] = cast_b
                        tensor_dtypes[cast_b] = w_dt
                        used_prefix = True
                if used_prefix:
                    eps_counter += 1
                if patched_conv.output:
                    tensor_dtypes[patched_conv.output[0]] = w_dt
            new_nodes.append(patched_conv)
        else:
            if node.op_type == "Cast" and node.output:
                for attr in node.attribute:
                    if attr.name == "to" and attr.i:
                        tensor_dtypes[node.output[0]] = int(attr.i)
            elif node.op_type == "Constant" and node.output:
                for attr in node.attribute:
                    if attr.name == "value" and attr.t.data_type:
                        tensor_dtypes[node.output[0]] = int(attr.t.data_type)
                    elif attr.name in ("value_int", "value_ints"):
                        tensor_dtypes[node.output[0]] = onnx.TensorProto.INT64
                    elif attr.name in ("value_float", "value_floats"):
                        tensor_dtypes[node.output[0]] = onnx.TensorProto.FLOAT
            elif node.op_type in _BOOL_OUT_OPS and node.output:
                tensor_dtypes[node.output[0]] = onnx.TensorProto.BOOL
            elif node.op_type in _INT64_OUT_OPS and node.output:
                tensor_dtypes[node.output[0]] = onnx.TensorProto.INT64
            elif node.op_type == "Where" and node.output:
                for inp in node.input[1:3]:
                    in_dt = tensor_dtypes.get(inp)
                    if in_dt is not None:
                        tensor_dtypes[node.output[0]] = in_dt
                        break
            elif node.op_type == "Split" and node.input and node.output:
                in_dt = tensor_dtypes.get(node.input[0])
                if in_dt is not None:
                    for out_name in node.output:
                        if out_name and out_name not in tensor_dtypes:
                            tensor_dtypes[out_name] = in_dt
            elif node.op_type in _SAME_DTYPE_OPS and node.input and node.output:
                in_dt = tensor_dtypes.get(node.input[0])
                if in_dt is not None and node.output[0] not in tensor_dtypes:
                    tensor_dtypes[node.output[0]] = in_dt
            new_nodes.append(node)

    del patched.graph.node[:]
    patched.graph.node.extend(new_nodes)
    return patched


def _resolve_jaxonnxruntime_call(conv_mod: Any) -> Callable[..., Any]:
    """Locate ``call_onnx_model`` across jaxonnxruntime package layouts."""
    fn = getattr(conv_mod, "call_onnx_model", None)
    if callable(fn):
        return fn
    sub = getattr(conv_mod, "call_onnx", None)
    fn = getattr(sub, "call_onnx_model", None)
    if callable(fn):
        return fn
    for mod_name in ("jaxonnxruntime.call_onnx", "jaxonnxruntime.core.call_onnx"):
        try:
            mod = importlib.import_module(mod_name)
        except ImportError:
            continue
        fn = getattr(mod, "call_onnx_model", None)
        if callable(fn):
            return fn
    raise AttributeError(
        "jaxonnxruntime module does not expose 'call_onnx_model' "
        "(checked top-level, .call_onnx, and .core.call_onnx)"
    )


class JaxXlaOracle:
    """ONNX -> JAX/XLA runtime oracle for TPU, GPU, and CPU XLA execution."""

    ep_name: str = "JaxXlaExecutionProvider"

    def __init__(
        self,
        *,
        backend: str | None = "tpu",
        converter: str = "auto",
        jax_module: Any | None = None,
        converter_module: Any | None = None,
        profile_dir: Path | str | None = None,
        alpha: float = 0.05,
        matmul_precision: str | None = None,
    ) -> None:
        _validate_alpha(alpha)
        if converter not in ("auto", "onnx2jax", "jaxonnxruntime"):
            raise ValueError(
                f"converter must be 'auto', 'onnx2jax', or 'jaxonnxruntime', got {converter!r}"
            )
        self.backend = backend
        self.converter = converter
        self._jax_module = jax_module
        self._converter_module = converter_module
        self.profile_dir = Path(profile_dir) if profile_dir is not None else None
        self.alpha = alpha
        self.matmul_precision: str | None = (
            "high" if (matmul_precision is None and backend == "tpu") else matmul_precision
        )
        self._compiled_cache: dict[tuple[Any, ...], Callable[..., Any]] = {}

    def _matmul_precision_ctx(self, jax_mod: Any) -> contextlib.AbstractContextManager[Any]:
        if self.matmul_precision is not None and hasattr(jax_mod, "default_matmul_precision"):
            return jax_mod.default_matmul_precision(self.matmul_precision)
        return contextlib.nullcontext()

    def _load_jax(self) -> Any:
        if self._jax_module is not None:
            return self._jax_module
        try:
            import jax  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "JaxXlaOracle requires 'jax' and 'jaxlib'. "
                "Install with: pip install jax jaxlib (or pip install 'jax[tpu]' for TPU)."
            ) from exc
        return jax

    def _load_converter(self) -> tuple[str, Any]:
        if self._converter_module is not None:
            if self.converter == "auto":
                if hasattr(self._converter_module, "convert"):
                    return ("onnx2jax", self._converter_module)
                if hasattr(self._converter_module, "call_onnx_model") or hasattr(
                    getattr(self._converter_module, "call_onnx", None), "call_onnx_model"
                ):
                    return ("jaxonnxruntime", self._converter_module)
                raise TypeError(
                    "Injected converter_module must define 'convert' (onnx2jax) "
                    "or 'call_onnx_model' (jaxonnxruntime)"
                )
            return (self.converter, self._converter_module)

        if self.converter in ("auto", "onnx2jax"):
            try:
                import onnx2jax  # type: ignore[import-not-found]

                return ("onnx2jax", onnx2jax)
            except ImportError as exc:
                if self.converter == "onnx2jax":
                    raise ImportError(
                        "JaxXlaOracle converter='onnx2jax' requires 'onnx2jax'. "
                        "Install with: pip install onnx2jax."
                    ) from exc

        if self.converter in ("auto", "jaxonnxruntime"):
            try:
                import jaxonnxruntime  # type: ignore[import-not-found]

                return ("jaxonnxruntime", jaxonnxruntime)
            except ImportError as exc:
                if self.converter == "jaxonnxruntime":
                    raise ImportError(
                        "JaxXlaOracle converter='jaxonnxruntime' requires 'jaxonnxruntime'. "
                        "Install with: pip install jaxonnxruntime."
                    ) from exc

        raise ImportError(
            "JaxXlaOracle requires 'onnx2jax' or 'jaxonnxruntime' to lower ONNX "
            "models to JAX. Install with: pip install onnx2jax (or pip install jaxonnxruntime)."
        )

    def _select_device(self, jax_mod: Any) -> Any | None:
        if self.backend is None:
            return None
        try:
            devices = jax_mod.devices(self.backend)
        except Exception as exc:
            raise RuntimeError(
                f"JAX backend {self.backend!r} is unavailable: {exc}"
            ) from exc
        if not devices:
            raise RuntimeError(f"No JAX devices found for backend {self.backend!r}")
        return devices[0]

    def _prepare_inputs(
        self,
        model_proto: onnx.ModelProto,
        input_feed: Any,
        jax_mod: Any,
        device: Any | None,
    ) -> list[Any]:
        init_names = {init.name for init in model_proto.graph.initializer if init.name}
        input_names = [
            vi.name for vi in model_proto.graph.input if vi.name not in init_names
        ]
        if isinstance(input_feed, dict):
            ordered = (
                input_names
                if input_names and all(n in input_feed for n in input_names)
                else list(input_feed.keys())
            )
            arrays = [_to_numpy(input_feed[name]) for name in ordered]
        else:
            if isinstance(input_feed, (torch.Tensor, np.ndarray)):
                values: tuple[Any, ...] = (input_feed,)
            else:
                values = tuple(input_feed)
            if input_names and len(values) != len(input_names):
                raise ValueError(
                    f"JaxXlaOracle received {len(values)} input(s) for a model "
                    f"with {len(input_names)} input(s)"
                )
            arrays = [_to_numpy(v) for v in values]

        if hasattr(jax_mod, "device_put"):
            if device is not None:
                return [jax_mod.device_put(arr, device=device) for arr in arrays]
            return [jax_mod.device_put(arr) for arr in arrays]
        return [jax_mod.asarray(arr) for arr in arrays]

    def _load_model_proto(
        self, model_path_or_proto: Path | str | bytes | bytearray | onnx.ModelProto
    ) -> onnx.ModelProto:
        if isinstance(model_path_or_proto, (bytes, bytearray)):
            proto = onnx.load_from_string(bytes(model_path_or_proto))
            if _has_external_data(proto):
                raise ValueError(
                    "ONNX bytes store weights in external data; pass the .onnx file path "
                    "so JaxXlaOracle can resolve its sidecar files."
                )
            return proto
        if isinstance(model_path_or_proto, onnx.ModelProto):
            if _has_external_data(model_path_or_proto):
                raise ValueError(
                    "ModelProto stores weights in external data; pass the .onnx file path "
                    "so JaxXlaOracle can resolve its sidecar files."
                )
            return model_path_or_proto
        path = Path(model_path_or_proto)
        if not path.exists():
            raise FileNotFoundError(f"ONNX artifact not found: {path}")
        return onnx.load(str(path), load_external_data=True)

    def _get_compiled_callable(
        self,
        model_proto: onnx.ModelProto,
        jax_mod: Any,
        conv_name: str,
        conv_mod: Any,
        jax_args: list[Any],
        device: Any | None,
    ) -> Callable[..., Any]:
        import hashlib

        sig_shapes = tuple(
            (tuple(int(d) for d in getattr(a, "shape", ())), str(getattr(a, "dtype", "")))
            for a in jax_args
        )
        model_digest: str | None
        try:
            model_digest = hashlib.sha256(
                model_proto.SerializeToString(deterministic=True)
            ).hexdigest()
        except Exception:
            try:
                from markat.resolve.cache import _stream_model_hash

                model_digest = _stream_model_hash(model_proto)
            except Exception:
                model_digest = None
        if model_digest is None:
            with self._matmul_precision_ctx(jax_mod):
                forward_fn = self._lower_onnx_to_jax(model_proto, conv_name, conv_mod, jax_args)
                return jax_mod.jit(forward_fn)
        cache_key = (model_digest, sig_shapes, str(device), conv_name, self.matmul_precision)
        cached = self._compiled_cache.get(cache_key)
        if cached is not None:
            return cached
        with self._matmul_precision_ctx(jax_mod):
            forward_fn = self._lower_onnx_to_jax(model_proto, conv_name, conv_mod, jax_args)
            jitted_fn = jax_mod.jit(forward_fn)
        if len(self._compiled_cache) >= 16:
            self._compiled_cache.pop(next(iter(self._compiled_cache)))
        self._compiled_cache[cache_key] = jitted_fn
        return jitted_fn

    def _lower_onnx_to_jax(
        self,
        model_proto: onnx.ModelProto,
        conv_name: str,
        conv_mod: Any,
        jax_args: list[Any],
    ) -> Callable[..., Any]:
        if conv_name == "onnx2jax":
            converted = conv_mod.convert(model_proto)
            if (
                isinstance(converted, tuple)
                and len(converted) == 2
                and callable(converted[0])
            ):
                fn, params = converted
                return lambda *args: fn(params, *args)
            if callable(converted):
                return converted
            raise TypeError(
                f"onnx2jax.convert returned unsupported object of type {type(converted).__name__}"
            )
        call_onnx_model = _resolve_jaxonnxruntime_call(conv_mod)
        cfg_obj = getattr(conv_mod, "config", None)
        cfg_key = "jaxort_only_allow_initializers_as_static_args"
        had_prev = False
        prev_val: Any = None
        if cfg_obj is not None and hasattr(cfg_obj, "update"):
            if hasattr(cfg_obj, cfg_key):
                had_prev = True
                prev_val = getattr(cfg_obj, cfg_key)
            elif hasattr(cfg_obj, "values") and isinstance(cfg_obj.values, dict) and cfg_key in cfg_obj.values:
                had_prev = True
                prev_val = cfg_obj.values[cfg_key]
            if had_prev:
                cfg_obj.update(cfg_key, False)
        try:
            lowered_proto = _lower_unsupported_ops_for_jaxort(model_proto)
            jax_fn, model_params = call_onnx_model(lowered_proto, jax_args)
        finally:
            if cfg_obj is not None and hasattr(cfg_obj, "update") and had_prev:
                cfg_obj.update(cfg_key, prev_val)
        return lambda *args: jax_fn(model_params, list(args))

    def run_outputs(
        self,
        model_path_or_proto: Path | str | onnx.ModelProto,
        input_feed: Any,
    ) -> list[np.ndarray]:
        """Execute *model_path_or_proto* once on the target JAX device and return outputs."""
        jax_mod = self._load_jax()
        conv_name, conv_mod = self._load_converter()
        model_proto = self._load_model_proto(model_path_or_proto)
        device = self._select_device(jax_mod)
        jax_args = self._prepare_inputs(model_proto, input_feed, jax_mod, device)
        jitted_fn = self._get_compiled_callable(
            model_proto, jax_mod, conv_name, conv_mod, jax_args, device
        )
        with self._matmul_precision_ctx(jax_mod):
            out = jitted_fn(*jax_args)
            _block_until_ready(out, jax_mod)
        if isinstance(out, (tuple, list)):
            return [np.asarray(item) for item in out]
        return [np.asarray(out)]

    def benchmark(
        self,
        model_path_or_proto: Path | str | onnx.ModelProto,
        input_feed: Any,
        warmup_iters: int = 10,
        timed_iters: int = 50,
        enable_profiling: bool = False,
    ) -> LatencyStats:
        _validate_iters(warmup_iters, timed_iters)
        jax_mod = self._load_jax()
        conv_name, conv_mod = self._load_converter()

        model_proto = self._load_model_proto(model_path_or_proto)

        device = self._select_device(jax_mod)
        jax_args = self._prepare_inputs(model_proto, input_feed, jax_mod, device)
        jitted_fn = self._get_compiled_callable(
            model_proto, jax_mod, conv_name, conv_mod, jax_args, device
        )

        with self._matmul_precision_ctx(jax_mod):
            for _ in range(warmup_iters):
                _block_until_ready(jitted_fn(*jax_args), jax_mod)

            profiler = getattr(jax_mod, "profiler", None)
            trace_active = False
            trace_dir: str | None = None
            temp_trace_dir: tempfile.TemporaryDirectory[str] | None = None
            if enable_profiling and profiler is not None and hasattr(profiler, "start_trace"):
                if self.profile_dir is not None:
                    self.profile_dir.mkdir(parents=True, exist_ok=True)
                    trace_dir = str(self.profile_dir)
                else:
                    temp_trace_dir = tempfile.TemporaryDirectory(
                        prefix="markat_jax_profile_",
                        ignore_cleanup_errors=True,
                    )
                    trace_dir = temp_trace_dir.name
                profiler.start_trace(trace_dir)
                trace_active = True

            gc_was_enabled = gc.isenabled()
            gc.disable()
            latencies_ms: list[float] = []
            try:
                for _ in range(timed_iters):
                    start = time.perf_counter()
                    out = jitted_fn(*jax_args)
                    _block_until_ready(out, jax_mod)
                    latencies_ms.append((time.perf_counter() - start) * 1000.0)
            finally:
                if gc_was_enabled:
                    gc.enable()
                if trace_active and profiler is not None and hasattr(profiler, "stop_trace"):
                    profiler.stop_trace()
                if temp_trace_dir is not None:
                    temp_trace_dir.cleanup()

        profile_trace_opt: Any | None = None
        if enable_profiling:
            profile_trace_opt = {
                "oracle": "jax_xla",
                "backend": self.backend,
                "converter": conv_name,
            }
            if trace_dir is not None and temp_trace_dir is None:
                profile_trace_opt["trace_dir"] = trace_dir

        return compute_latency_stats(
            latencies_ms,
            profile_trace_opt=profile_trace_opt,
            alpha=self.alpha,
        )


def create_oracle(
    backend_or_preset: str,
    *,
    fallback_to_cpu: bool = False,
    warmup_cv_threshold: float = 0.05,
    alpha: float = 0.05,
    profile_dir: Path | str | None = None,
    provider_options: dict[str, Any] | None = None,
    trt_cache_dir: Path | str | None = None,
    trt_fp16_enable: bool = True,
    trt_int8_enable: bool | None = None,
) -> RuntimeOracle:
    """Create a :class:`RuntimeOracle` from a matrix preset or backend name.

    Supports the 5 standardized matrix presets (``cpu_mlas``, ``cpu_openvino``,
    ``gpu_cuda``, ``gpu_trt``, ``tpu_xla``) as well as raw ORT EP aliases
    (``cpu``, ``cuda``, ``trt``, ``qnn``, ``openvino``, or full EP names).
    When *trt_cache_dir* is provided for a TensorRT backend, shared persistent
    ``trt_timing_cache_*`` and ``trt_engine_cache_*`` provider options are
    attached automatically.
    """
    cleaned = backend_or_preset.strip()
    if not cleaned:
        raise ValueError("backend_or_preset must be a non-empty string")
    if fallback_to_cpu:
        raise ValueError(
            "Backend emulation / fallback_to_cpu=True is forbidden; "
            "resolve .ponnx on its exact target Execution Provider."
        )
    key = cleaned.lower()

    def _build_providers(
        base_ep: str,
    ) -> list[str | tuple[str, dict[str, Any]]]:
        opts: dict[str, Any] | None = None
        if base_ep == "TensorrtExecutionProvider" and trt_cache_dir is not None:
            from markat.resolve.trt import build_trt_provider_options

            opts = build_trt_provider_options(
                trt_cache_dir,
                fp16_enable=trt_fp16_enable,
                int8_enable=bool(trt_int8_enable) if trt_int8_enable is not None else False,
                extra_options=provider_options,
            )
        elif provider_options is not None:
            opts = dict(provider_options)
        primary: str | tuple[str, dict[str, Any]] = (
            (base_ep, opts) if opts is not None else base_ep
        )
        return [primary]

    if key in ORACLE_PRESETS:
        preset = ORACLE_PRESETS[key]
        if preset.driver == "jax_xla":
            return JaxXlaOracle(
                backend=preset.jax_backend,
                profile_dir=profile_dir,
                alpha=alpha,
            )
        if len(preset.providers) == 1:
            providers = _build_providers(preset.providers[0])
        else:
            providers = list(preset.providers)
        require_provider = any(
            _provider_name(entry) != "CPUExecutionProvider" for entry in providers
        )
        return OrtEpOracle(
            providers=providers,
            warmup_cv_threshold=warmup_cv_threshold,
            profile_dir=profile_dir,
            alpha=alpha,
            require_provider=require_provider,
        )

    canonical = _EP_ALIASES.get(key, cleaned)
    if canonical == "JaxXlaExecutionProvider":
        if key not in ("tpu", "tpu_xla"):
            raise ValueError(
                f"Ambiguous JAX/XLA backend alias {backend_or_preset!r} risks silent CPU fallback; "
                "use explicit preset 'tpu_xla' (or instantiate JaxXlaOracle with an explicit hardware backend)."
            )
        return JaxXlaOracle(
            backend="tpu",
            profile_dir=profile_dir,
            alpha=alpha,
        )

    ort_providers = _build_providers(canonical)
    require_provider = canonical != "CPUExecutionProvider"
    return OrtEpOracle(
        providers=ort_providers,
        warmup_cv_threshold=warmup_cv_threshold,
        profile_dir=profile_dir,
        alpha=alpha,
        require_provider=require_provider,
    )


__all__ = [
    "JaxXlaOracle",
    "LatencyComparison",
    "LatencyStats",
    "MockRuntimeOracle",
    "ORACLE_PRESETS",
    "OraclePreset",
    "OrtEpOracle",
    "RemoteHilOracle",
    "RuntimeOracle",
    "TrtexecOracle",
    "compare_latencies",
    "compute_latency_stats",
    "create_oracle",
    "iter_oracle_chain",
    "unwrap_oracle",
]
