# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""TensorRT 10 layer-profiler (``IEngineInspector`` + ``IProfiler``) and CUPTI attribution.

Combines static TensorRT 10 engine metadata (``LayerType``, ``TacticName``,
``Precision``, tensor formats, and original ONNX node metadata), live
``trt.IProfiler`` median per-layer timings, and GPU hardware activity captured
via CUPTI-backed collectors (``nsys`` SQLite export or ``torch.profiler``
Kineto CUDA traces) into a structured ``markat-trt-profile/v1`` bottleneck
ledger mapped to EPIC 21 e-graph rule families.

Every collector records its exact source (``nsys_sqlite``, ``kineto_cuda``, or
``none``) and never fabricates missing kernel telemetry.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
import sqlite3
import statistics
from typing import Any

TRT_PROFILE_SCHEMA = "markat-trt-profile/v1"

BOTTLENECK_CATEGORIES: frozenset[str] = frozenset(
    {
        "REFORMAT_THRASH",
        "CAST_FUSION_BARRIER",
        "GELU_ERF_CAST_BARRIER",
        "FP32_FALLBACK_CONV",
        "UNFUSED_ATTENTION",
        "UNFUSED_HORIZONTAL_GEMM",
        "NORM_BARRIER",
        "UNFUSED_POINTWISE_OR_SHAPE",
        "INT8_ELIGIBLE_COMPUTE_BOUND",
    }
)

_ATTENTION_OP_HINTS = ("softmax", "attention", "sdpa", "fmha", "mha", "qk", "scaleddot")
_NORM_OP_HINTS = ("layernorm", "rmsnorm", "groupnorm", "instancenorm", "reducemean", "norm")
_GEMM_OP_HINTS = ("matmul", "gemm", "linear", "qkv", "gate_proj", "up_proj")
_CONV_COMPUTE_HINTS = ("caskconvolution", "convolution", "conv", "caskgemm", "cublas", "xmma")
_FMHA_TACTIC_HINTS = ("fmha", "flash", "mha", "attention")
_SHAPE_POINTWISE_HINTS = (
    "transpose",
    "reshape",
    "slice",
    "concat",
    "squeeze",
    "unsqueeze",
    "gather",
    "rope",
    "gelu",
    "hardswish",
    "silu",
)


@dataclass(frozen=True)
class TrtLayerProfile:
    """Single TensorRT engine layer joined with static metadata and median timing."""

    name: str
    layer_type: str = ""
    precision: str = ""
    tactic_name: str = ""
    input_formats: tuple[str, ...] = ()
    output_formats: tuple[str, ...] = ()
    metadata_ops: tuple[str, ...] = ()
    time_ms: float = 0.0
    pct_total: float = 0.0
    is_myelin_foreign_node: bool = False
    is_reformat: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Serialize this layer record to a JSON-compatible dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class CuptiKernelRecord:
    """Aggregated CUDA kernel or memory-copy activity attributed from CUPTI/nsys/Kineto."""

    name: str
    total_ns: float
    count: int = 1
    avg_ns: float = 0.0
    pct_gpu: float = 0.0
    is_memcpy: bool = False
    memcpy_bytes: int = 0
    nvtx_range: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serialize this kernel record to a JSON-compatible dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class BottleneckFinding:
    """Actionable compiler bottleneck mapped to an EPIC 21 e-graph rule family."""

    category: str
    severity_ms: float
    pct_total: float
    evidence: str
    suggested_rule_family: str
    layer_names: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialize this finding to a JSON-compatible dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class TrtModelProfileReport:
    """Complete ``markat-trt-profile/v1`` profile report for one ONNX model on TensorRT."""

    schema: str = TRT_PROFILE_SCHEMA
    model_key: str = ""
    backend: str = "trt"
    gpu_name: str = ""
    compute_capability: str = ""
    tensorrt_version: str = ""
    fp16_enabled: bool = True
    int8_enabled: bool = False
    cupti_collector: str = "none"
    total_layer_ms: float = 0.0
    total_kernel_ms: float = 0.0
    ort_trt_p50_ms: float = 0.0
    reformat_ms: float = 0.0
    reformat_pct: float = 0.0
    memcpy_bytes: int = 0
    kernel_launch_count: int = 0
    layers: tuple[TrtLayerProfile, ...] = ()
    kernels: tuple[CuptiKernelRecord, ...] = ()
    findings: tuple[BottleneckFinding, ...] = ()
    notes: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        """Serialize the full profile report to JSON-compatible primitives."""
        return {
            "schema": self.schema,
            "model_key": self.model_key,
            "backend": self.backend,
            "gpu_name": self.gpu_name,
            "compute_capability": self.compute_capability,
            "tensorrt_version": self.tensorrt_version,
            "fp16_enabled": bool(self.fp16_enabled),
            "int8_enabled": bool(self.int8_enabled),
            "cupti_collector": self.cupti_collector,
            "total_layer_ms": float(self.total_layer_ms),
            "total_kernel_ms": float(self.total_kernel_ms),
            "ort_trt_p50_ms": float(self.ort_trt_p50_ms),
            "reformat_ms": float(self.reformat_ms),
            "reformat_pct": float(self.reformat_pct),
            "memcpy_bytes": int(self.memcpy_bytes),
            "kernel_launch_count": int(self.kernel_launch_count),
            "layers": [layer.to_dict() for layer in self.layers],
            "kernels": [kernel.to_dict() for kernel in self.kernels],
            "findings": [finding.to_dict() for finding in self.findings],
            "notes": list(self.notes),
        }

    def write_json(self, path: Path | str) -> Path:
        """Write this report as formatted UTF-8 JSON to *path*."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return out


def _as_format_tuple(entries: Any) -> tuple[str, ...]:
    if not isinstance(entries, Sequence) or isinstance(entries, (str, bytes)):
        return ()
    result: list[str] = []
    for item in entries:
        if isinstance(item, Mapping):
            fmt = str(item.get("Format/Datatype") or item.get("Format") or "").strip()
            if fmt:
                result.append(fmt)
        elif isinstance(item, str) and item.strip():
            result.append(item.strip())
    return tuple(result)


def _extract_metadata_ops(raw_meta: Any) -> tuple[str, ...]:
    if isinstance(raw_meta, str):
        text = raw_meta.strip()
        return (text,) if text else ()
    if isinstance(raw_meta, Sequence) and not isinstance(raw_meta, (str, bytes)):
        return tuple(str(x).strip() for x in raw_meta if str(x).strip())
    return ()


def _is_reformat_layer(name: str, layer_type: str, tactic_name: str) -> bool:
    lt_l = layer_type.lower()
    nm_l = name.lower()
    tc_l = tactic_name.lower()
    return "reformat" in lt_l or "reformat" in nm_l or "reformat" in tc_l


def _is_myelin_foreign(name: str, layer_type: str) -> bool:
    lt_l = layer_type.lower()
    nm_l = name.lower()
    return "myelin" in lt_l or "foreign" in lt_l or "foreignnode" in nm_l


def parse_engine_inspector_json(raw_json: str | Mapping[str, Any]) -> list[TrtLayerProfile]:
    """Parse TensorRT ``IEngineInspector.get_engine_information(JSON)`` output."""
    if isinstance(raw_json, Mapping):
        doc: Any = raw_json
    elif isinstance(raw_json, str):
        stripped = raw_json.strip()
        if not stripped:
            raise ValueError("IEngineInspector JSON payload is empty")
        doc = json.loads(stripped)
    else:
        raise TypeError(f"Expected JSON str or Mapping, got {type(raw_json).__name__}")

    if not isinstance(doc, Mapping):
        raise ValueError("IEngineInspector JSON root must be an object")
    raw_layers = doc.get("Layers")
    if not isinstance(raw_layers, Sequence) or isinstance(raw_layers, (str, bytes)):
        raise ValueError("IEngineInspector JSON missing 'Layers' list")

    parsed: list[TrtLayerProfile] = []
    for entry in raw_layers:
        if not isinstance(entry, Mapping):
            continue
        name = str(entry.get("Name") or "").strip()
        if not name:
            continue
        layer_type = str(entry.get("LayerType") or "").strip()
        precision = str(entry.get("ParameterType") or entry.get("Precision") or "").strip()
        tactic_name = str(entry.get("TacticName") or "").strip()
        parsed.append(
            TrtLayerProfile(
                name=name,
                layer_type=layer_type,
                precision=precision,
                tactic_name=tactic_name,
                input_formats=_as_format_tuple(entry.get("Inputs")),
                output_formats=_as_format_tuple(entry.get("Outputs")),
                metadata_ops=_extract_metadata_ops(entry.get("Metadata")),
                is_myelin_foreign_node=_is_myelin_foreign(name, layer_type),
                is_reformat=_is_reformat_layer(name, layer_type, tactic_name),
            )
        )
    return parsed


def merge_layer_profiles(
    inspector_layers: Sequence[TrtLayerProfile],
    profiler_times_ms: Mapping[str, float],
) -> tuple[list[TrtLayerProfile], float]:
    """Join ``IEngineInspector`` layers with ``IProfiler`` median timings (ms)."""
    by_name: dict[str, TrtLayerProfile] = {layer.name: layer for layer in inspector_layers}
    ordered_names: list[str] = [layer.name for layer in inspector_layers]
    for pname in profiler_times_ms:
        if pname not in by_name:
            ordered_names.append(pname)

    total_ms = sum(
        max(0.0, float(v))
        for v in profiler_times_ms.values()
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))
    )
    merged: list[TrtLayerProfile] = []
    for name in ordered_names:
        base = by_name.get(name)
        raw_t = profiler_times_ms.get(name, 0.0)
        t_ms = (
            max(0.0, float(raw_t))
            if isinstance(raw_t, (int, float)) and not isinstance(raw_t, bool) and math.isfinite(float(raw_t))
            else 0.0
        )
        pct = (100.0 * t_ms / total_ms) if total_ms > 0.0 else 0.0
        if base is not None:
            merged.append(
                TrtLayerProfile(
                    name=base.name,
                    layer_type=base.layer_type,
                    precision=base.precision,
                    tactic_name=base.tactic_name,
                    input_formats=base.input_formats,
                    output_formats=base.output_formats,
                    metadata_ops=base.metadata_ops,
                    time_ms=t_ms,
                    pct_total=pct,
                    is_myelin_foreign_node=base.is_myelin_foreign_node,
                    is_reformat=base.is_reformat,
                )
            )
        else:
            merged.append(
                TrtLayerProfile(
                    name=name,
                    layer_type="",
                    time_ms=t_ms,
                    pct_total=pct,
                    is_myelin_foreign_node=_is_myelin_foreign(name, ""),
                    is_reformat=_is_reformat_layer(name, "", ""),
                )
            )
    merged.sort(key=lambda layer: (-layer.time_ms, layer.name))
    return merged, total_ms


def _finalize_kernel_records(
    acc: Mapping[tuple[str, bool, str], dict[str, float]],
) -> list[CuptiKernelRecord]:
    total_ns = sum(max(0.0, item["total_ns"]) for item in acc.values())
    records: list[CuptiKernelRecord] = []
    for (name, is_memcpy, nvtx_range), stats in acc.items():
        cnt = max(1, int(stats["count"]))
        t_ns = max(0.0, float(stats["total_ns"]))
        records.append(
            CuptiKernelRecord(
                name=name,
                total_ns=t_ns,
                count=cnt,
                avg_ns=t_ns / float(cnt),
                pct_gpu=(100.0 * t_ns / total_ns) if total_ns > 0.0 else 0.0,
                is_memcpy=is_memcpy,
                memcpy_bytes=int(stats["memcpy_bytes"]),
                nvtx_range=nvtx_range,
            )
        )
    records.sort(key=lambda r: (-r.total_ns, r.name))
    return records


def _load_nsys_strings(conn: sqlite3.Connection) -> dict[int, str]:
    tables = {
        row[0]
        for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
    }
    if "StringIds" not in tables:
        return {}
    return {
        int(row[0]): str(row[1])
        for row in conn.execute("SELECT id, value FROM StringIds").fetchall()
    }


def _find_enclosing_nvtx(
    nvtx_intervals: Sequence[tuple[int, int, str]],
    start_ns: int,
    end_ns: int,
) -> str:
    for nv_start, nv_end, text in nvtx_intervals:
        if nv_start <= start_ns and end_ns <= nv_end:
            return text
    return ""


def parse_nsys_sqlite(db_path: Path | str) -> list[CuptiKernelRecord]:
    """Parse ``CUPTI_ACTIVITY_KIND_KERNEL`` / ``MEMCPY`` / ``NVTX_EVENTS`` from an nsys SQLite DB."""
    path = Path(db_path)
    if not path.is_file():
        raise FileNotFoundError(f"nsys SQLite export not found: {path}")

    acc: dict[tuple[str, bool, str], dict[str, float]] = defaultdict(
        lambda: {"total_ns": 0.0, "count": 0.0, "memcpy_bytes": 0.0}
    )
    conn = sqlite3.connect(str(path))
    try:
        tables = {
            row[0]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        strings = _load_nsys_strings(conn)
        nvtx_intervals: list[tuple[int, int, str]] = []
        if "NVTX_EVENTS" in tables:
            for row in conn.execute(
                "SELECT start, end, text, textId FROM NVTX_EVENTS WHERE end IS NOT NULL AND end >= start"
            ).fetchall():
                label = str(row[2]) if row[2] else strings.get(int(row[3]) if row[3] is not None else -1, "")
                if label:
                    nvtx_intervals.append((int(row[0]), int(row[1]), label))
            nvtx_intervals.sort(key=lambda iv: (iv[1] - iv[0], iv[0]))

        if "CUPTI_ACTIVITY_KIND_KERNEL" in tables:
            for start_ns, end_ns, short_name_id, demangled_id in conn.execute(
                "SELECT start, end, shortName, demangledName FROM CUPTI_ACTIVITY_KIND_KERNEL"
            ).fetchall():
                s_ns = int(start_ns)
                e_ns = int(end_ns)
                dur = float(max(0, e_ns - s_ns))
                name = (
                    strings.get(int(demangled_id))
                    if demangled_id is not None and int(demangled_id) in strings
                    else strings.get(int(short_name_id), "unknown_kernel")
                )
                nvtx = _find_enclosing_nvtx(nvtx_intervals, s_ns, e_ns)
                slot = acc[(name, False, nvtx)]
                slot["total_ns"] += dur
                slot["count"] += 1.0

        if "CUPTI_ACTIVITY_KIND_MEMCPY" in tables:
            for start_ns, end_ns, copy_kind, n_bytes in conn.execute(
                "SELECT start, end, copyKind, bytes FROM CUPTI_ACTIVITY_KIND_MEMCPY"
            ).fetchall():
                s_ns = int(start_ns)
                e_ns = int(end_ns)
                dur = float(max(0, e_ns - s_ns))
                name = f"MEMCPY_kind_{copy_kind}"
                nvtx = _find_enclosing_nvtx(nvtx_intervals, s_ns, e_ns)
                slot = acc[(name, True, nvtx)]
                slot["total_ns"] += dur
                slot["count"] += 1.0
                slot["memcpy_bytes"] += float(int(n_bytes or 0))
    finally:
        conn.close()

    return _finalize_kernel_records(acc)


def parse_kineto_events(events: Sequence[Any]) -> list[CuptiKernelRecord]:
    """Convert ``torch.profiler`` ``key_averages()`` or raw event objects to CUPTI kernel records."""
    acc: dict[tuple[str, bool, str], dict[str, float]] = defaultdict(
        lambda: {"total_ns": 0.0, "count": 0.0, "memcpy_bytes": 0.0}
    )
    for ev in events:
        if isinstance(ev, Mapping):
            name = str(ev.get("key") or ev.get("name") or "").strip()
            cuda_us = float(ev.get("device_time_total", ev.get("cuda_time_total", 0.0)) or 0.0)
            count = int(ev.get("count", 1) or 1)
            n_bytes = int(ev.get("bytes", 0) or 0)
        else:
            name = str(getattr(ev, "key", None) or getattr(ev, "name", "") or "").strip()
            cuda_us = float(
                getattr(ev, "device_time_total", None)
                or getattr(ev, "cuda_time_total", 0.0)
                or 0.0
            )
            count = int(getattr(ev, "count", 1) or 1)
            n_bytes = int(getattr(ev, "bytes", 0) or 0)
        if not name or cuda_us <= 0.0:
            continue
        is_memcpy = "memcpy" in name.lower() or "memset" in name.lower()
        slot = acc[(name, is_memcpy, "")]
        slot["total_ns"] += cuda_us * 1000.0
        slot["count"] += float(max(1, count))
        slot["memcpy_bytes"] += float(max(0, n_bytes))
    return _finalize_kernel_records(acc)


def _format_has_dtype_pair(inputs: Sequence[str], outputs: Sequence[str]) -> bool:
    def _dtypes(fmts: Sequence[str]) -> set[str]:
        found: set[str] = set()
        for f in fmts:
            fl = f.lower()
            for tag in ("fp32", "fp16", "bf16", "int8", "fp8"):
                if tag in fl:
                    found.add(tag)
        return found

    in_dt = _dtypes(inputs)
    out_dt = _dtypes(outputs)
    return bool(in_dt and out_dt and in_dt != out_dt)


def classify_trt_bottlenecks(
    layers: Sequence[TrtLayerProfile],
    kernels: Sequence[CuptiKernelRecord] = (),
    *,
    fp16_enabled: bool = True,
    reformat_threshold_pct: float = 2.0,
    cast_threshold_pct: float = 2.0,
    norm_threshold_pct: float = 3.0,
    attention_threshold_pct: float = 3.0,
    compute_int8_threshold_pct: float = 15.0,
    small_kernel_launch_threshold: int = 120,
) -> list[BottleneckFinding]:
    """Classify measured TRT layer + CUPTI kernel profiles into EPIC 21 rewrite families."""
    total_layer_ms = sum(max(0.0, layer.time_ms) for layer in layers)
    findings: list[BottleneckFinding] = []

    def _pct(ms: float) -> float:
        return (100.0 * ms / total_layer_ms) if total_layer_ms > 0.0 else 0.0

    reformat_layers = [layer for layer in layers if layer.is_reformat and layer.time_ms > 0.0]
    reformat_ms = sum(layer.time_ms for layer in reformat_layers)
    memcpy_ms = sum(k.total_ns / 1e6 for k in kernels if k.is_memcpy)
    reformat_total_ms = reformat_ms + memcpy_ms
    if reformat_layers and _pct(reformat_ms) >= reformat_threshold_pct:
        findings.append(
            BottleneckFinding(
                category="REFORMAT_THRASH",
                severity_ms=reformat_total_ms,
                pct_total=_pct(reformat_ms),
                evidence=(
                    f"{len(reformat_layers)} Reformat layers consume {reformat_ms:.3f} ms "
                    f"({_pct(reformat_ms):.1f}% of layer time); CUPTI memcpy={memcpy_ms:.3f} ms"
                ),
                suggested_rule_family="transpose/reshape hoisting & layout canonicalization (#783/#784)",
                layer_names=tuple(layer.name for layer in reformat_layers[:10]),
            )
        )

    cast_layers = [
        layer
        for layer in layers
        if layer.time_ms > 0.0
        and (
            "cast" in layer.name.lower()
            or _format_has_dtype_pair(layer.input_formats, layer.output_formats)
        )
    ]
    cast_ms = sum(layer.time_ms for layer in cast_layers)
    if cast_layers and _pct(cast_ms) >= cast_threshold_pct:
        findings.append(
            BottleneckFinding(
                category="CAST_FUSION_BARRIER",
                severity_ms=cast_ms,
                pct_total=_pct(cast_ms),
                evidence=(
                    f"{len(cast_layers)} precision-boundary/Cast layers consume {cast_ms:.3f} ms "
                    f"({_pct(cast_ms):.1f}%)"
                ),
                suggested_rule_family="cross-boundary Cast sinking/hoisting & pair cancellation (#783/#784)",
                layer_names=tuple(layer.name for layer in cast_layers[:10]),
            )
        )

    gelu_erf_layers = [
        layer
        for layer in layers
        if layer.time_ms > 0.0
        and (
            ("erf" in layer.name.lower() and "cast" in layer.name.lower())
            or "f16f16_f16f32_f32" in layer.tactic_name.lower()
        )
    ]
    gelu_erf_ms = sum(layer.time_ms for layer in gelu_erf_layers)
    if gelu_erf_layers and _pct(gelu_erf_ms) >= cast_threshold_pct:
        findings.append(
            BottleneckFinding(
                category="GELU_ERF_CAST_BARRIER",
                severity_ms=gelu_erf_ms,
                pct_total=_pct(gelu_erf_ms),
                evidence=(
                    f"{len(gelu_erf_layers)} Myelin Erf/Cast or FP32-output GEMM fusion layers "
                    f"consume {gelu_erf_ms:.3f} ms ({_pct(gelu_erf_ms):.1f}%)"
                ),
                suggested_rule_family="gelu_exact_to_gelu_tanh FP16-native lowering (#783)",
                layer_names=tuple(layer.name for layer in gelu_erf_layers[:10]),
            )
        )

    if fp16_enabled:
        fp32_conv_layers = [
            layer
            for layer in layers
            if layer.time_ms > 0.0
            and any(h in layer.layer_type.lower() for h in ("caskconvolution", "convolution"))
            and (
                "f32f32_f32" in layer.tactic_name.lower()
                or (
                    layer.input_formats
                    and layer.output_formats
                    and all("float" in fmt.lower() or "fp32" in fmt.lower() for fmt in (*layer.input_formats, *layer.output_formats))
                )
            )
        ]
        fp32_conv_ms = sum(layer.time_ms for layer in fp32_conv_layers)
        if fp32_conv_layers and _pct(fp32_conv_ms) >= cast_threshold_pct:
            findings.append(
                BottleneckFinding(
                    category="FP32_FALLBACK_CONV",
                    severity_ms=fp32_conv_ms,
                    pct_total=_pct(fp32_conv_ms),
                    evidence=(
                        f"{len(fp32_conv_layers)} Conv layers fell back to FP32 despite FP16 enabled "
                        f"({fp32_conv_ms:.3f} ms, {_pct(fp32_conv_ms):.1f}%)"
                    ),
                    suggested_rule_family="parallel-branch Conv2d reparameterization & FP16 Conv lowering (#783)",
                    layer_names=tuple(layer.name for layer in fp32_conv_layers[:10]),
                )
            )

    unfused_attn_layers = [
        layer
        for layer in layers
        if layer.time_ms > 0.0
        and any(h in f"{layer.name} {' '.join(layer.metadata_ops)}".lower() for h in _ATTENTION_OP_HINTS)
        and not any(fh in layer.tactic_name.lower() for fh in _FMHA_TACTIC_HINTS)
    ]
    attn_ms = sum(layer.time_ms for layer in unfused_attn_layers)
    if unfused_attn_layers and _pct(attn_ms) >= attention_threshold_pct:
        findings.append(
            BottleneckFinding(
                category="UNFUSED_ATTENTION",
                severity_ms=attn_ms,
                pct_total=_pct(attn_ms),
                evidence=(
                    f"{len(unfused_attn_layers)} attention-related layers lack fused fMHA tactic "
                    f"markers ({attn_ms:.3f} ms, {_pct(attn_ms):.1f}%)"
                ),
                suggested_rule_family="canonical TensorRT fMHA/SDPA lowering & head-dim alignment (#783)",
                layer_names=tuple(layer.name for layer in unfused_attn_layers[:10]),
            )
        )

    gemm_layers = [
        layer
        for layer in layers
        if layer.time_ms > 0.0
        and any(h in f"{layer.name} {layer.layer_type}".lower() for h in _GEMM_OP_HINTS)
    ]
    if len(gemm_layers) >= 2:
        gemm_ms = sum(layer.time_ms for layer in gemm_layers)
        if _pct(gemm_ms) >= 5.0:
            pair_groups: dict[tuple[str, tuple[str, ...]], int] = defaultdict(int)
            for gl in gemm_layers:
                pair_groups[(gl.precision, gl.input_formats)] += 1
            sibling_count = sum(cnt for cnt in pair_groups.values() if cnt >= 2)
            findings.append(
                BottleneckFinding(
                    category="UNFUSED_HORIZONTAL_GEMM",
                    severity_ms=gemm_ms,
                    pct_total=_pct(gemm_ms),
                    evidence=(
                        f"{len(gemm_layers)} separate GEMM/MatMul layers total {gemm_ms:.3f} ms "
                        f"({_pct(gemm_ms):.1f}%; {sibling_count} share precision/layout signatures); "
                        "inspect shared-input QKV / SwiGLU gate+up pairs"
                    ),
                    suggested_rule_family="horizontal QKV & SwiGLU gate+up MatMul packing (#783)",
                    layer_names=tuple(layer.name for layer in gemm_layers[:10]),
                )
            )

    norm_layers = [
        layer
        for layer in layers
        if layer.time_ms > 0.0
        and any(h in f"{layer.name} {' '.join(layer.metadata_ops)}".lower() for h in _NORM_OP_HINTS)
    ]
    norm_ms = sum(layer.time_ms for layer in norm_layers)
    if norm_layers and _pct(norm_ms) >= norm_threshold_pct:
        findings.append(
            BottleneckFinding(
                category="NORM_BARRIER",
                severity_ms=norm_ms,
                pct_total=_pct(norm_ms),
                evidence=(
                    f"{len(norm_layers)} normalization layers consume {norm_ms:.3f} ms "
                    f"({_pct(norm_ms):.1f}%)"
                ),
                suggested_rule_family="canonical LayerNorm/RMSNorm/GroupNorm fusion & affine absorption (#783)",
                layer_names=tuple(layer.name for layer in norm_layers[:10]),
            )
        )

    total_launches = sum(k.count for k in kernels if not k.is_memcpy)
    shape_layers = [
        layer
        for layer in layers
        if layer.time_ms > 0.0
        and any(h in f"{layer.name} {' '.join(layer.metadata_ops)}".lower() for h in _SHAPE_POINTWISE_HINTS)
    ]
    if total_launches >= small_kernel_launch_threshold or (
        shape_layers and _pct(sum(layer.time_ms for layer in shape_layers)) >= 5.0
    ):
        shape_ms = sum(layer.time_ms for layer in shape_layers)
        findings.append(
            BottleneckFinding(
                category="UNFUSED_POINTWISE_OR_SHAPE",
                severity_ms=shape_ms,
                pct_total=_pct(shape_ms),
                evidence=(
                    f"{total_launches} CUPTI kernel launches and {len(shape_layers)} "
                    f"shape/pointwise layers ({shape_ms:.3f} ms, {_pct(shape_ms):.1f}%)"
                ),
                suggested_rule_family="macro whole-block lifting & wider ChoiceSite islands (#784)",
                layer_names=tuple(layer.name for layer in shape_layers[:10]),
            )
        )

    compute_layers = [
        layer
        for layer in layers
        if layer.time_ms > 0.0
        and "int8" not in f"{layer.precision} {layer.tactic_name}".lower()
        and any(
            h in f"{layer.layer_type} {layer.tactic_name}".lower() for h in _CONV_COMPUTE_HINTS
        )
    ]
    compute_ms = sum(layer.time_ms for layer in compute_layers)
    if compute_layers and _pct(compute_ms) >= compute_int8_threshold_pct:
        prec_desc = "FP16/FP32" if fp16_enabled else "FP32"
        findings.append(
            BottleneckFinding(
                category="INT8_ELIGIBLE_COMPUTE_BOUND",
                severity_ms=compute_ms,
                pct_total=_pct(compute_ms),
                evidence=(
                    f"{len(compute_layers)} compute-bound Conv/GEMM layers run in {prec_desc} "
                    f"({compute_ms:.3f} ms, {_pct(compute_ms):.1f}%)"
                ),
                suggested_rule_family="TRT-legal calibrated symmetric INT8 QDQ (zp=0) menu (#785)",
                layer_names=tuple(layer.name for layer in compute_layers[:10]),
            )
        )

    findings.sort(key=lambda f: (-f.severity_ms, f.category))
    return findings


def diff_trt_profiles(
    before: TrtModelProfileReport,
    after: TrtModelProfileReport,
) -> dict[str, Any]:
    """Compute exact before/after delta across timings, reformats, launches, and bottlenecks."""
    def _cat_totals(report: TrtModelProfileReport) -> dict[str, float]:
        totals: dict[str, float] = {}
        for finding in report.findings:
            totals[finding.category] = totals.get(finding.category, 0.0) + finding.severity_ms
        return totals

    b_cats = _cat_totals(before)
    a_cats = _cat_totals(after)
    all_cats = sorted(set(b_cats) | set(a_cats))
    speedup = (
        before.total_layer_ms / after.total_layer_ms
        if after.total_layer_ms > 0.0
        else 0.0
    )
    return {
        "model_key": after.model_key or before.model_key,
        "before_total_layer_ms": before.total_layer_ms,
        "after_total_layer_ms": after.total_layer_ms,
        "delta_total_layer_ms": after.total_layer_ms - before.total_layer_ms,
        "layer_speedup": speedup,
        "before_reformat_ms": before.reformat_ms,
        "after_reformat_ms": after.reformat_ms,
        "delta_reformat_ms": after.reformat_ms - before.reformat_ms,
        "before_memcpy_bytes": before.memcpy_bytes,
        "after_memcpy_bytes": after.memcpy_bytes,
        "delta_memcpy_bytes": after.memcpy_bytes - before.memcpy_bytes,
        "before_kernel_launches": before.kernel_launch_count,
        "after_kernel_launches": after.kernel_launch_count,
        "delta_kernel_launches": after.kernel_launch_count - before.kernel_launch_count,
        "category_deltas_ms": {
            cat: a_cats.get(cat, 0.0) - b_cats.get(cat, 0.0) for cat in all_cats
        },
    }


def collect_cupti_activity(
    fn: Callable[[], Any],
    *,
    nsys_sqlite_path: Path | str | None = None,
) -> tuple[list[CuptiKernelRecord], str, list[str]]:
    """Run *fn* under the best available CUPTI collector without fabricating metrics.

    Order:
      1. Explicit ``nsys_sqlite_path`` if supplied (parses ``CUPTI_ACTIVITY_*`` tables).
      2. ``torch.profiler`` Kineto CUDA trace (when CUDA is available).
      3. ``none`` (runs *fn* directly with a diagnostic note).
    """
    notes: list[str] = []
    if nsys_sqlite_path is not None:
        records = parse_nsys_sqlite(nsys_sqlite_path)
        return records, "nsys_sqlite", notes

    try:
        import torch

        if torch.cuda.is_available():
            with torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA,
                ]
            ) as prof:
                fn()
                torch.cuda.synchronize()
            records = parse_kineto_events(prof.key_averages())
            return records, "kineto_cuda", notes
        notes.append("CUDA unavailable; skipped Kineto CUDA trace collection.")
    except (ImportError, RuntimeError, AttributeError) as exc:
        notes.append(f"Kineto CUDA collector unavailable ({type(exc).__name__}: {exc}).")

    fn()
    return [], "none", notes


def _onnx_file_has_qdq(path: Path) -> bool:
    import onnx

    model = onnx.load(str(path), load_external_data=False)
    for node in model.graph.node:
        if node.op_type in ("QuantizeLinear", "DequantizeLinear"):
            return True
    return False


def profile_onnx_trt(
    onnx_path: Path | str,
    feed: Mapping[str, Any],
    *,
    model_key: str = "",
    fp16_enable: bool = True,
    int8_enable: bool | None = None,
    layer_norm_fp32_fallback: bool = False,
    warmup_iters: int = 5,
    profile_iters: int = 10,
    nsys_sqlite_path: Path | str | None = None,
    ort_trt_p50_ms: float = 0.0,
    extra_notes: Sequence[str] = (),
) -> TrtModelProfileReport:
    """Build an instrumented TensorRT 10 engine and capture ``IEngineInspector`` + ``IProfiler`` + CUPTI."""
    path = Path(onnx_path)
    if not path.is_file():
        raise FileNotFoundError(f"ONNX model not found: {path}")

    import numpy as np
    import tensorrt as trt
    import torch

    if int8_enable is None:
        try:
            wants_int8 = _onnx_file_has_qdq(path)
        except Exception:
            wants_int8 = False
    else:
        wants_int8 = bool(int8_enable)

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    )
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(path)):
        errs = "; ".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        raise RuntimeError(f"TensorRT ONNX parse failed for {path}: {errs}")

    config = builder.create_builder_config()
    config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    effective_fp16 = bool(fp16_enable and builder.platform_has_fast_fp16)
    if effective_fp16:
        config.set_flag(trt.BuilderFlag.FP16)
    effective_int8 = bool(wants_int8 and getattr(builder, "platform_has_fast_int8", False))
    if effective_int8:
        config.set_flag(trt.BuilderFlag.INT8)
    if layer_norm_fp32_fallback:
        config.set_flag(trt.BuilderFlag.OBEY_PRECISION_CONSTRAINTS)

    profile = builder.create_optimization_profile()
    tensor_bufs: dict[str, torch.Tensor] = {}
    for idx in range(network.num_inputs):
        inp = network.get_input(idx)
        arr = np.asarray(feed[inp.name])
        shape = tuple(int(d) for d in arr.shape)
        profile.set_shape(inp.name, shape, shape, shape)
        tensor_bufs[inp.name] = torch.from_numpy(np.ascontiguousarray(arr)).to("cuda")
    config.add_optimization_profile(profile)

    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError(f"TensorRT failed to build serialized engine for {path}")

    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(serialized)
    inspector = engine.create_engine_inspector()
    inspector_json = inspector.get_engine_information(trt.LayerInformationFormat.JSON)
    inspector_layers = parse_engine_inspector_json(inspector_json)

    class _MedianProfiler(trt.IProfiler):
        def __init__(self) -> None:
            trt.IProfiler.__init__(self)
            self.samples: dict[str, list[float]] = defaultdict(list)

        def report_layer_time(self, layer_name: str, ms: float) -> None:
            self.samples[str(layer_name)].append(float(ms))

    context = engine.create_execution_context()
    for idx in range(engine.num_io_tensors):
        t_name = engine.get_tensor_name(idx)
        if engine.get_tensor_mode(t_name) == trt.TensorIOMode.INPUT:
            t_buf = tensor_bufs[t_name]
            context.set_input_shape(t_name, tuple(t_buf.shape))
        else:
            out_shape = tuple(int(d) for d in context.get_tensor_shape(t_name))
            out_np_dt = trt.nptype(engine.get_tensor_dtype(t_name))
            t_buf = torch.zeros(out_shape, device="cuda", dtype=torch.from_numpy(np.empty(0, dtype=out_np_dt)).dtype)
            tensor_bufs[t_name] = t_buf
        context.set_tensor_address(t_name, int(t_buf.data_ptr()))

    stream = torch.cuda.Stream()
    for _ in range(max(0, warmup_iters)):
        context.execute_async_v3(stream_handle=int(stream.cuda_stream))
    stream.synchronize()

    profiler = _MedianProfiler()
    context.profiler = profiler
    for _ in range(max(1, profile_iters)):
        context.execute_async_v3(stream_handle=int(stream.cuda_stream))
    stream.synchronize()

    median_times = {
        name: float(statistics.median(vals)) for name, vals in profiler.samples.items() if vals
    }
    merged_layers, total_layer_ms = merge_layer_profiles(inspector_layers, median_times)

    def _cupti_step() -> None:
        context.execute_async_v3(stream_handle=int(stream.cuda_stream))
        stream.synchronize()

    kernels, collector_name, notes = collect_cupti_activity(
        _cupti_step,
        nsys_sqlite_path=nsys_sqlite_path,
    )
    total_kernel_ms = sum(k.total_ns for k in kernels) / 1e6
    reformat_ms = sum(layer.time_ms for layer in merged_layers if layer.is_reformat)
    reformat_pct = (100.0 * reformat_ms / total_layer_ms) if total_layer_ms > 0.0 else 0.0
    memcpy_bytes = sum(k.memcpy_bytes for k in kernels if k.is_memcpy)
    launch_count = sum(k.count for k in kernels if not k.is_memcpy)
    findings = classify_trt_bottlenecks(merged_layers, kernels, fp16_enabled=fp16_enable)

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else ""
    cc_str = ""
    if torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability(0)
        cc_str = f"{major}.{minor}"

    if extra_notes:
        notes.extend(str(n) for n in extra_notes)

    return TrtModelProfileReport(
        model_key=model_key or path.stem,
        gpu_name=gpu_name,
        compute_capability=cc_str,
        tensorrt_version=str(trt.__version__),
        fp16_enabled=effective_fp16,
        int8_enabled=effective_int8,
        cupti_collector=collector_name,
        total_layer_ms=total_layer_ms,
        total_kernel_ms=total_kernel_ms,
        ort_trt_p50_ms=float(ort_trt_p50_ms),
        reformat_ms=reformat_ms,
        reformat_pct=reformat_pct,
        memcpy_bytes=memcpy_bytes,
        kernel_launch_count=launch_count,
        layers=tuple(merged_layers),
        kernels=tuple(kernels),
        findings=tuple(findings),
        notes=tuple(notes),
    )
