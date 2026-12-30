# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Measured ONNX Runtime latency harness for Markat artifacts.

The harness measures execution; it never derives a number from the cost model.
An artifact (or an in-memory ``ModelProto``) is loaded by ONNX Runtime on the
requested providers, warmed up for ``warmup`` runs, then each of ``iters``
``session.run`` calls is timed individually with :func:`time.perf_counter`.
The reported percentiles are computed from those measured samples only.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
import gc
import os
from pathlib import Path
import platform
import time
from typing import Any, Sequence

import numpy as np
import onnx
import onnxruntime as ort
import torch


@dataclass(frozen=True)
class BenchmarkResult:
    """One measured benchmark run.

    ``device_meta`` is best-effort environment metadata, not a hardware
    specification: ``platform``/``machine``/``processor`` come from the
    standard library (``processor`` may be empty on some Linux systems),
    ``cpu_capability`` from ``torch.backends.cpu``, and the remaining entries
    from the running interpreter. All values are strings so the record stays
    JSON-friendly.
    """

    provider: str
    device_meta: dict[str, str]
    warmup_iters: int
    timed_iters: int
    latency_ms_p50: float
    latency_ms_p95: float
    latency_ms_p99: float
    latency_ms_mean: float
    fusion_audit: dict[str, int] | None
    artifact_bytes: int
    timestamp: str
    markat_version: str
    torch_version: str
    ort_version: str


def _markat_version() -> str:
    # Imported lazily: ``markat/__init__`` imports this module, so the version
    # attribute is not bound yet while the benchmark module is being loaded.
    import markat

    return markat.__version__


def _device_metadata() -> dict[str, str]:
    """Best-effort, platform-dependent CPU/runtime metadata."""
    return {
        "platform": platform.platform(),
        "system": platform.system(),
        "machine": platform.machine(),
        "processor": platform.processor()
        or os.environ.get("PROCESSOR_IDENTIFIER", "")
        or platform.machine(),
        "cpu_capability": torch.backends.cpu.get_cpu_capability(),
        "torch_threads": str(torch.get_num_threads()),
        "python": platform.python_version(),
    }


def _to_numpy(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return value


def _build_feeds(
    session: ort.InferenceSession, example_inputs: Any
) -> dict[str, Any]:
    """Map caller inputs onto the session's input names in declaration order."""
    if isinstance(example_inputs, dict):
        return {name: _to_numpy(value) for name, value in example_inputs.items()}
    if isinstance(example_inputs, (torch.Tensor, np.ndarray)):
        values: tuple[Any, ...] = (example_inputs,)
    else:
        values = tuple(example_inputs)
    inputs = session.get_inputs()
    if len(values) != len(inputs):
        raise ValueError(
            f"benchmark received {len(values)} example input(s) for a session "
            f"with {len(inputs)} input(s)"
        )
    return {
        meta.name: _to_numpy(value) for meta, value in zip(inputs, values)
    }


def _has_external_data(proto: onnx.ModelProto) -> bool:
    from markat.ponnx.external_data import model_has_external_tensors

    return model_has_external_tensors(proto)


_KNOWN_SESSION_CONFIG_KEYS: tuple[str, ...] = (
    "session.disable_cpu_ep_fallback",
    "session.use_env_allocators",
    "session.set_denormal_as_zero",
    "session.intra_op.allow_spinning",
    "session.inter_op.allow_spinning",
)


def _extract_session_config_entries(oracle: Any) -> dict[str, str]:
    """Merge effective session config entries across *oracle*'s wrapper chain.

    Walks from innermost to outermost layer so outer layers override inner
    layers, and explicit ``session_config_entries`` override readable
    ``_KNOWN_SESSION_CONFIG_KEYS`` from the same layer's ``session_options``.
    """
    from markat.benchmark.oracle import iter_oracle_chain

    merged: dict[str, str] = {}
    for layer in reversed(iter_oracle_chain(oracle)):
        sess_opts = getattr(layer, "session_options", None)
        if sess_opts is not None and hasattr(sess_opts, "get_session_config_entry"):
            for cfg_key in _KNOWN_SESSION_CONFIG_KEYS:
                try:
                    val = sess_opts.get_session_config_entry(cfg_key)
                except (RuntimeError, KeyError, AttributeError, ValueError):
                    continue
                if val is not None and str(val) != "":
                    merged[cfg_key] = str(val)
        raw_cfg = getattr(layer, "session_config_entries", None)
        if isinstance(raw_cfg, Mapping):
            for k, v in raw_cfg.items():
                merged[str(k)] = str(v)
    return merged


def _clone_session_options(
    src: ort.SessionOptions | None,
    *,
    session_config_entries: Mapping[str, str] | None = None,
    disable_cpu_ep_fallback: bool = False,
) -> ort.SessionOptions:
    """Create a fresh ``ort.SessionOptions`` copying readable fields from *src*.

    ONNX Runtime's Python ``SessionOptions`` does not expose a key enumerator for
    arbitrary session config entries, so only known config keys are copied from
    *src* via ``get_session_config_entry``. Explicit *session_config_entries*
    are replayed on top, and ``session.disable_cpu_ep_fallback = "1"`` is set
    when *disable_cpu_ep_fallback* is requested.
    """
    cloned = ort.SessionOptions()
    if src is not None:
        for attr in (
            "graph_optimization_level",
            "execution_mode",
            "inter_op_num_threads",
            "intra_op_num_threads",
            "log_severity_level",
            "log_verbosity_level",
            "enable_mem_pattern",
            "enable_cpu_mem_arena",
            "enable_profiling",
            "profile_file_prefix",
            "optimized_model_filepath",
            "use_deterministic_compute",
        ):
            try:
                if hasattr(src, attr):
                    setattr(cloned, attr, getattr(src, attr))
            except (AttributeError, TypeError, ValueError):
                continue
        if hasattr(src, "get_session_config_entry") and hasattr(
            cloned, "add_session_config_entry"
        ):
            for cfg_key in _KNOWN_SESSION_CONFIG_KEYS:
                try:
                    val = src.get_session_config_entry(cfg_key)
                except (RuntimeError, KeyError, AttributeError, ValueError):
                    continue
                if val is not None and str(val) != "":
                    cloned.add_session_config_entry(cfg_key, str(val))
    if session_config_entries and hasattr(cloned, "add_session_config_entry"):
        for key, value in session_config_entries.items():
            cloned.add_session_config_entry(str(key), str(value))
    if disable_cpu_ep_fallback and hasattr(cloned, "add_session_config_entry"):
        cloned.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    return cloned


def _session_source(artifact: Any) -> bytes | str:
    """Return the source handed to ``onnxruntime.InferenceSession``."""
    if isinstance(artifact, (bytes, bytearray)):
        return bytes(artifact)
    if isinstance(artifact, onnx.ModelProto):
        if _has_external_data(artifact):
            raise ValueError(
                "this ModelProto stores weights in external data; pass the "
                "artifact path instead so ONNX Runtime can resolve the sidecar"
            )
        return artifact.SerializeToString()
    path = Path(artifact)
    if not path.exists():
        raise FileNotFoundError(f"ONNX artifact not found: {path}")
    return str(path)


def _artifact_bytes(artifact: Any, session_source: bytes | str) -> int:
    if isinstance(artifact, (onnx.ModelProto, bytes, bytearray)):
        assert isinstance(session_source, bytes)
        return len(session_source)
    path = Path(artifact)
    total = path.stat().st_size
    sidecar = path.with_name(f"{path.name}.data")
    if sidecar.exists():
        total += sidecar.stat().st_size
    return total


def _latency_summary(latencies_ms: Sequence[float]) -> tuple[float, float, float, float]:
    samples = np.asarray(latencies_ms, dtype=np.float64)
    p50, p95, p99 = (float(value) for value in np.percentile(samples, (50, 95, 99)))
    return p50, p95, p99, float(samples.mean())


def benchmark_onnx_artifact(
    artifact_or_proto: Any,
    example_inputs: Any,
    *,
    providers: Sequence[str] = ("CPUExecutionProvider",),
    warmup: int = 10,
    iters: int = 50,
    session_options: ort.SessionOptions | None = None,
    session_config_entries: Mapping[str, str] | None = None,
    fusion_audit: dict[str, int] | None = None,
) -> BenchmarkResult:
    """Measure ``session.run`` latency for an ONNX artifact on this machine.

    Parameters
    ----------
    artifact_or_proto:
        Path to a ``.onnx`` artifact (preferred: a path lets ONNX Runtime
        resolve an external ``.onnx.data`` sidecar naturally) or an in-memory
        ``onnx.ModelProto`` whose weights are inline.
    example_inputs:
        A single tensor/array, a tuple/list of inputs in the session's input
        order, or a dict keyed by input name. Torch tensors are moved to CPU
        NumPy; other values are passed through unchanged.
    providers, session_options:
        Forwarded to ``onnxruntime.InferenceSession``. The first entry becomes
        the reported ``provider``.
    warmup, iters:
        Warmup runs (excluded from the samples), then individually timed
        ``session.run`` calls. ``warmup >= 0`` and ``iters >= 1``.
    fusion_audit:
        Optional fusion audit copied from the export report so the measurement
        record can carry the provider-optimized op counts.

    The percentile fields are computed from the timed samples with linear
    interpolation; ``p50 <= p95 <= p99`` holds by construction. Two runs of the
    same artifact differ only in timings and the timestamp.
    """
    if isinstance(warmup, bool) or not isinstance(warmup, int) or warmup < 0:
        raise ValueError(f"warmup must be a non-negative integer, got {warmup!r}")
    if isinstance(iters, bool) or not isinstance(iters, int) or iters < 1:
        raise ValueError(f"iters must be an integer >= 1, got {iters!r}")
    if not providers:
        raise ValueError("at least one execution provider is required")

    primary_entry = providers[0]
    expected_primary = (
        str(primary_entry[0])
        if isinstance(primary_entry, (tuple, list)) and primary_entry
        else str(primary_entry)
    )
    if expected_primary != "CPUExecutionProvider":
        available_providers = list(ort.get_available_providers())
        if expected_primary not in available_providers:
            raise RuntimeError(
                f"Requested primary ONNX Runtime execution provider {expected_primary!r} "
                f"is not active first in InferenceSession (available: {available_providers})."
            )
    effective_session_options = (
        _clone_session_options(
            session_options,
            session_config_entries=session_config_entries,
            disable_cpu_ep_fallback=(expected_primary != "CPUExecutionProvider"),
        )
        if (expected_primary != "CPUExecutionProvider" or session_config_entries)
        else session_options
    )
    effective_providers = (
        [providers[0]]
        if expected_primary != "CPUExecutionProvider"
        else list(providers)
    )
    session_source = _session_source(artifact_or_proto)
    session = ort.InferenceSession(
        session_source,
        sess_options=effective_session_options,
        providers=effective_providers,
    )
    active_providers = [str(p) for p in session.get_providers()]
    if not active_providers or active_providers[0] != expected_primary:
        raise RuntimeError(
            f"Requested primary ONNX Runtime execution provider {expected_primary!r} "
            f"is not active first in InferenceSession (active: {active_providers})."
        )
    feeds = _build_feeds(session, example_inputs)

    for _ in range(warmup):
        session.run(None, feeds)

    # A collection triggered by the append/allocate between two timed calls
    # would be charged to the sample. Disabling the collector for the timed loop
    # keeps the measured interval to the ``session.run`` call itself; the
    # previous collector state is restored even if a run raises.
    gc_was_enabled = gc.isenabled()
    gc.disable()
    latencies_ms: list[float] = []
    try:
        for _ in range(iters):
            start = time.perf_counter()
            session.run(None, feeds)
            latencies_ms.append((time.perf_counter() - start) * 1000.0)
    finally:
        if gc_was_enabled:
            gc.enable()

    p50, p95, p99, mean = _latency_summary(latencies_ms)
    return BenchmarkResult(
        provider=str(session.get_providers()[0]),
        device_meta=_device_metadata(),
        warmup_iters=warmup,
        timed_iters=iters,
        latency_ms_p50=p50,
        latency_ms_p95=p95,
        latency_ms_p99=p99,
        latency_ms_mean=mean,
        fusion_audit=dict(fusion_audit) if fusion_audit is not None else None,
        artifact_bytes=_artifact_bytes(artifact_or_proto, session_source),
        timestamp=datetime.now(timezone.utc).isoformat(),
        markat_version=_markat_version(),
        torch_version=torch.__version__,
        ort_version=ort.__version__,
    )


def benchmark_simplified(
    graph: torch.nn.Module,
    example_inputs: Any,
    *,
    providers: Sequence[str] = ("CPUExecutionProvider",),
    warmup: int = 10,
    iters: int = 50,
    session_options: ort.SessionOptions | None = None,
) -> BenchmarkResult:
    """Export ``graph`` with :func:`markat.export_onnx` defaults, then measure it.

    This convenience helper deliberately uses the default export settings
    (generic ORT CPU target, no external data, no dynamic-shape overrides, ORT
    verification on) so it cannot silently diverge from what the caller asked
    for. When a specific target, dynamic axes, or an on-disk external-data
    artifact is required, export explicitly and pass the artifact path to
    :func:`benchmark_onnx_artifact` instead.
    """
    from markat.exporter.onnx_export import export_onnx

    proto, report = export_onnx(graph, example_inputs)
    return benchmark_onnx_artifact(
        proto,
        example_inputs,
        providers=providers,
        warmup=warmup,
        iters=iters,
        session_options=session_options,
        fusion_audit=report.fusion_audit or None,
    )
