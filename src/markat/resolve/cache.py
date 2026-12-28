# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Persistent hardware timing cache, cross-model prior transfer & cached oracle."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import tempfile
from typing import Any
import warnings

import numpy as np
import onnx
from onnx import ModelProto, TensorProto
import onnxruntime as ort
import torch

from markat.benchmark.oracle import (
    LatencyStats,
    OrtEpOracle,
    RuntimeOracle,
    iter_oracle_chain,
    unwrap_oracle,
)
from markat.benchmark.runner import _has_external_data
from markat.resolve.screener import (
    Stage1ScreeningResult,
    extract_choice_group_candidates,
)

_EP_CANONICAL_NAMES: dict[str, str] = {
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

_ELEM_TYPE_NAMES: dict[int, str] = {
    TensorProto.FLOAT: "float32",
    TensorProto.FLOAT16: "float16",
    TensorProto.BFLOAT16: "bfloat16",
    TensorProto.DOUBLE: "float64",
    TensorProto.INT8: "int8",
    TensorProto.UINT8: "uint8",
    TensorProto.INT16: "int16",
    TensorProto.UINT16: "uint16",
    TensorProto.INT32: "int32",
    TensorProto.UINT32: "uint32",
    TensorProto.INT64: "int64",
    TensorProto.UINT64: "uint64",
    TensorProto.BOOL: "bool",
}


def canonical_ep_name(backend: str) -> str:
    """Normalize a backend alias or execution provider name."""
    cleaned = backend.strip()
    if not cleaned:
        raise ValueError("backend / ep_name must be a non-empty string")
    return _EP_CANONICAL_NAMES.get(cleaned.lower(), cleaned)


def _normalize_shape_dims(dims: Sequence[Any]) -> tuple[int | str, ...]:
    normalized: list[int | str] = []
    for dim in dims:
        if isinstance(dim, bool):
            raise ValueError(f"Invalid shape dimension: {dim!r}")
        if isinstance(dim, int):
            normalized.append(int(dim))
        else:
            normalized.append(str(dim))
    return tuple(normalized)


def _normalize_input_shapes(input_shapes: Any) -> tuple[Any, ...]:
    if isinstance(input_shapes, Mapping):
        items: list[tuple[str, tuple[int | str, ...]]] = []
        for name in sorted(input_shapes):
            raw_dims = input_shapes[name]
            items.append((str(name), _normalize_shape_dims(raw_dims)))
        return tuple(items)
    if isinstance(input_shapes, Sequence) and not isinstance(input_shapes, (str, bytes)):
        normalized: list[Any] = []
        for entry in input_shapes:
            if isinstance(entry, Sequence) and not isinstance(entry, (str, bytes)):
                if len(entry) == 2:
                    normalized.append((str(entry[0]), _normalize_shape_dims(entry[1])))
                elif len(entry) == 3:
                    normalized.append(
                        (str(entry[0]), _normalize_shape_dims(entry[1]), str(entry[2]))
                    )
                else:
                    raise ValueError(
                        f"input_shapes tuple entry must have length 2 or 3, got {entry!r}"
                    )
            else:
                raise ValueError(f"Invalid input_shapes entry: {entry!r}")
        return tuple(normalized)
    raise ValueError(f"input_shapes must be a mapping or sequence, got {type(input_shapes).__name__}")


def _load_model_proto(model_path_or_proto: Path | str | ModelProto) -> ModelProto:
    if isinstance(model_path_or_proto, ModelProto):
        return model_path_or_proto
    if isinstance(model_path_or_proto, (Path, str)):
        return onnx.load(str(model_path_or_proto), load_external_data=False)
    raise TypeError(
        f"Expected ModelProto, Path, or str, got {type(model_path_or_proto).__name__}"
    )


def _hash_field(hasher: Any, tag: bytes, data: bytes) -> None:
    hasher.update(tag)
    hasher.update(len(data).to_bytes(8, "big"))
    hasher.update(data)


def _hash_str_field(hasher: Any, tag: bytes, text: str) -> None:
    _hash_field(hasher, tag, text.encode("utf-8"))


def _hash_tensor_proto(
    hasher: Any,
    tag: bytes,
    tensor: TensorProto,
    base_dir: Path | None,
    stream_fn: Any,
) -> None:
    _hash_str_field(hasher, tag + b":name:", tensor.name)
    _hash_str_field(hasher, tag + b":meta:", f"{tensor.data_type}:{list(tensor.dims)}:{tensor.data_location}")
    if tensor.raw_data:
        _hash_field(hasher, tag + b":raw:", tensor.raw_data)
    elif (
        tensor.data_location == TensorProto.EXTERNAL
        and base_dir is not None
        and stream_fn(hasher, tensor, base_dir)
    ):
        _hash_field(hasher, tag + b":ext:", b"streamed")
    else:
        _hash_field(hasher, tag + b":pb:", tensor.SerializeToString(deterministic=True))


def _hash_sparse_tensor_proto(
    hasher: Any,
    tag: bytes,
    sp: Any,
    base_dir: Path | None,
    stream_fn: Any,
) -> None:
    _hash_str_field(hasher, tag + b":dims:", str(list(sp.dims)))
    _hash_tensor_proto(hasher, tag + b":val", sp.values, base_dir, stream_fn)
    _hash_tensor_proto(hasher, tag + b":idx", sp.indices, base_dir, stream_fn)


def _hash_node_proto(
    hasher: Any,
    node: Any,
    base_dir: Path | None,
    stream_fn: Any,
) -> None:
    _hash_str_field(hasher, b"nd:hdr:", f"{node.domain}:{node.op_type}:{node.name}")
    for inp in node.input:
        _hash_str_field(hasher, b"nd:in:", inp)
    for out in node.output:
        _hash_str_field(hasher, b"nd:out:", out)
    _hash_str_field(hasher, b"nd:doc:", node.doc_string)
    for attr in node.attribute:
        _hash_str_field(hasher, b"nd:a:name:", f"{attr.name}:{attr.type}")
        if attr.HasField("t"):
            _hash_tensor_proto(hasher, b"nd:a:t", attr.t, base_dir, stream_fn)
        elif attr.tensors:
            for sub_t in attr.tensors:
                _hash_tensor_proto(hasher, b"nd:a:ts", sub_t, base_dir, stream_fn)
        elif attr.HasField("sparse_tensor"):
            _hash_sparse_tensor_proto(hasher, b"nd:a:sp", attr.sparse_tensor, base_dir, stream_fn)
        elif attr.sparse_tensors:
            for sp in attr.sparse_tensors:
                _hash_sparse_tensor_proto(hasher, b"nd:a:sps", sp, base_dir, stream_fn)
        elif attr.HasField("g"):
            _hash_graph_proto(hasher, attr.g, base_dir, stream_fn)
        elif attr.graphs:
            for sub_g in attr.graphs:
                _hash_graph_proto(hasher, sub_g, base_dir, stream_fn)
        else:
            _hash_field(hasher, b"nd:a:pb:", attr.SerializeToString(deterministic=True))


def _hash_graph_proto(
    hasher: Any,
    graph: Any,
    base_dir: Path | None,
    stream_fn: Any,
) -> None:
    _hash_str_field(hasher, b"g:name:", graph.name)
    _hash_str_field(hasher, b"g:doc:", graph.doc_string)
    for vi in graph.input:
        _hash_field(hasher, b"in:", vi.SerializeToString(deterministic=True))
    for vo in graph.output:
        _hash_field(hasher, b"out:", vo.SerializeToString(deterministic=True))
    for vi in graph.value_info:
        _hash_field(hasher, b"vi:", vi.SerializeToString(deterministic=True))
    for qa in graph.quantization_annotation:
        _hash_field(hasher, b"qa:", qa.SerializeToString(deterministic=True))
    for node in graph.node:
        _hash_node_proto(hasher, node, base_dir, stream_fn)
    for init in graph.initializer:
        _hash_tensor_proto(hasher, b"init", init, base_dir, stream_fn)
    for sp_init in graph.sparse_initializer:
        _hash_sparse_tensor_proto(hasher, b"sp_init", sp_init, base_dir, stream_fn)


def _stream_model_hash(model: ModelProto, *, base_dir: Path | None = None) -> str:
    """Deterministically SHA-256 hash a ModelProto without hitting the 2 GiB protobuf limit."""
    from markat.ponnx.external_data import stream_external_tensor_to_hash

    hasher = hashlib.sha256()
    _hash_str_field(hasher, b"ir:", str(model.ir_version))
    _hash_str_field(hasher, b"pname:", model.producer_name)
    _hash_str_field(hasher, b"pver:", model.producer_version)
    _hash_str_field(hasher, b"dom:", model.domain)
    _hash_str_field(hasher, b"mver:", str(model.model_version))
    _hash_str_field(hasher, b"doc:", model.doc_string)
    for opset in model.opset_import:
        _hash_str_field(hasher, b"opset:d:", opset.domain)
        _hash_str_field(hasher, b"opset:v:", str(opset.version))
    for prop in model.metadata_props:
        _hash_str_field(hasher, b"meta:k:", prop.key)
        _hash_str_field(hasher, b"meta:v:", prop.value)
    _hash_graph_proto(hasher, model.graph, base_dir, stream_external_tensor_to_hash)
    for fn in model.functions:
        _hash_str_field(hasher, b"fn:hdr:", f"{fn.domain}:{fn.name}:{fn.overload}:{fn.doc_string}")
        for inp in fn.input:
            _hash_str_field(hasher, b"fn:in:", inp)
        for out in fn.output:
            _hash_str_field(hasher, b"fn:out:", out)
        for opset in fn.opset_import:
            _hash_str_field(hasher, b"fn:opset:d:", opset.domain)
            _hash_str_field(hasher, b"fn:opset:v:", str(opset.version))
        for attr in fn.attribute:
            _hash_str_field(hasher, b"fn:attr:", attr)
        for ap in fn.attribute_proto:
            _hash_field(hasher, b"fn:ap:", ap.SerializeToString(deterministic=True))
        for prop in fn.metadata_props:
            _hash_str_field(hasher, b"fn:meta:k:", prop.key)
            _hash_str_field(hasher, b"fn:meta:v:", prop.value)
        for node in fn.node:
            _hash_node_proto(hasher, node, base_dir, stream_external_tensor_to_hash)
    return hasher.hexdigest()


def canonical_model_hash(model_path_or_proto: Path | str | ModelProto) -> str:
    """Compute a deterministic SHA-256 hex digest of an ONNX ``ModelProto``."""
    from markat.ponnx.materializer import (
        EXTERNAL_DATA_THRESHOLD_BYTES,
        estimate_proto_bytes,
    )

    model = _load_model_proto(model_path_or_proto)
    base_dir = (
        Path(model_path_or_proto).parent
        if isinstance(model_path_or_proto, (Path, str))
        else None
    )
    if (
        estimate_proto_bytes(model) >= EXTERNAL_DATA_THRESHOLD_BYTES
        or _has_external_data(model)
    ):
        return _stream_model_hash(model, base_dir=base_dir)
    payload = model.SerializeToString(deterministic=True)
    return hashlib.sha256(payload).hexdigest()


def extract_op_signature(model_or_graph: ModelProto | onnx.GraphProto) -> tuple[str, ...]:
    """Extract an ordered sequence of operator types from an ONNX model or graph."""
    graph = model_or_graph.graph if isinstance(model_or_graph, ModelProto) else model_or_graph
    return tuple(node.op_type for node in graph.node)


def extract_input_shapes(
    model: ModelProto | None,
    input_feed: Any,
) -> tuple[tuple[str, tuple[int | str, ...], str], ...]:
    """Extract canonical ``(name, shape, dtype)`` tuples from *input_feed* or *model*."""
    if isinstance(input_feed, Mapping):
        entries: list[tuple[str, tuple[int | str, ...], str]] = []
        for name in sorted(input_feed):
            val = input_feed[name]
            shape, dtype_str = _tensor_shape_and_dtype(val)
            entries.append((str(name), shape, dtype_str))
        return tuple(entries)

    if isinstance(input_feed, (np.ndarray, torch.Tensor)):
        tensors: Sequence[Any] = (input_feed,)
    elif isinstance(input_feed, Sequence) and not isinstance(input_feed, (str, bytes)):
        tensors = input_feed
    else:
        tensors = ()

    if tensors:
        graph_inputs = (
            [vi.name for vi in model.graph.input] if model is not None else []
        )
        seq_entries: list[tuple[str, tuple[int | str, ...], str]] = []
        for idx, val in enumerate(tensors):
            name = graph_inputs[idx] if idx < len(graph_inputs) else f"input_{idx}"
            shape, dtype_str = _tensor_shape_and_dtype(val)
            seq_entries.append((name, shape, dtype_str))
        return tuple(seq_entries)

    if model is not None:
        model_entries: list[tuple[str, tuple[int | str, ...], str]] = []
        for vi in model.graph.input:
            tt = vi.type.tensor_type
            dims: list[int | str] = []
            for dim in tt.shape.dim:
                if dim.HasField("dim_value") and dim.dim_value > 0:
                    dims.append(int(dim.dim_value))
                elif dim.HasField("dim_param") and dim.dim_param:
                    dims.append(dim.dim_param)
                else:
                    dims.append("?")
            dtype_str = _ELEM_TYPE_NAMES.get(tt.elem_type, f"elem_{tt.elem_type}")
            model_entries.append((vi.name, tuple(dims), dtype_str))
        return tuple(model_entries)

    return ()


def _tensor_shape_and_dtype(value: Any) -> tuple[tuple[int, ...], str]:
    if isinstance(value, torch.Tensor):
        return tuple(int(d) for d in value.shape), str(value.dtype).replace("torch.", "")
    if isinstance(value, np.ndarray):
        return tuple(int(d) for d in value.shape), str(value.dtype)
    arr = np.asarray(value)
    return tuple(int(d) for d in arr.shape), str(arr.dtype)


def _normalize_provider_options(options: Any) -> tuple[tuple[str, str], ...]:
    if not options:
        return ()
    if isinstance(options, Mapping):
        return tuple(sorted((str(k), str(v)) for k, v in options.items()))
    if isinstance(options, Sequence) and not isinstance(options, (str, bytes)):
        pairs: list[tuple[str, str]] = []
        for item in options:
            if not isinstance(item, Sequence) or isinstance(item, (str, bytes)) or len(item) != 2:
                raise ValueError(f"provider_options entries must be 2-tuples, got {item!r}")
            pairs.append((str(item[0]), str(item[1])))
        return tuple(sorted(pairs))
    raise ValueError(
        f"provider_options must be a mapping or sequence of pairs, got {type(options).__name__}"
    )


def _detect_tpu_device_name() -> str:
    try:
        import jax  # type: ignore[import-not-found]
    except Exception:
        return "tpu:unavailable"
    try:
        devices = jax.devices("tpu")
    except Exception:
        return "tpu:unavailable"
    if not devices:
        return "tpu:unavailable"
    dev = devices[0]
    kind = str(getattr(dev, "device_kind", "") or getattr(dev, "platform", "tpu")).strip()
    return f"tpu:{kind}" if kind else "tpu:unknown"


def _extract_provider_options_from_oracle(oracle: RuntimeOracle) -> tuple[tuple[str, str], ...]:
    chain = iter_oracle_chain(oracle)
    target: Any = chain[-1]

    base_opts: list[tuple[str, str]] = []
    providers = getattr(target, "providers", None)
    if isinstance(providers, Sequence) and not isinstance(providers, (str, bytes)) and providers:
        first = providers[0]
        if isinstance(first, tuple) and len(first) == 2 and isinstance(first[1], Mapping):
            base_opts.extend(_normalize_provider_options(first[1]))
    else:
        from markat.benchmark.oracle import JaxXlaOracle, RemoteHilOracle, TrtexecOracle

        if isinstance(target, TrtexecOracle):
            base_opts.extend(
                _normalize_provider_options(
                    {
                        "extra_args": json.dumps(list(target.extra_args)),
                        "timing_cache_file": str(target.timing_cache_file or ""),
                        "trtexec_bin": str(target.trtexec_bin),
                    }
                )
            )
        elif isinstance(target, JaxXlaOracle):
            base_opts.extend(
                _normalize_provider_options(
                    {
                        "backend": str(target.backend or ""),
                        "converter": str(target.converter),
                    }
                )
            )
        elif isinstance(target, RemoteHilOracle):
            base_opts.extend(_normalize_provider_options({"target": str(target.target)}))
        else:
            opts = getattr(target, "provider_options", None)
            if isinstance(opts, Mapping):
                base_opts.extend(_normalize_provider_options(opts))

    from markat.benchmark.runner import _KNOWN_SESSION_CONFIG_KEYS

    session_cfg: dict[str, str] = {}
    for layer in reversed(chain):
        sess_opts = getattr(layer, "session_options", None)
        if sess_opts is not None and hasattr(sess_opts, "get_session_config_entry"):
            for cfg_key in _KNOWN_SESSION_CONFIG_KEYS:
                try:
                    val = sess_opts.get_session_config_entry(cfg_key)
                except (RuntimeError, KeyError, AttributeError, ValueError):
                    continue
                if val is not None and str(val) != "":
                    session_cfg[cfg_key] = str(val)
        raw_cfg = getattr(layer, "session_config_entries", None)
        if isinstance(raw_cfg, Mapping):
            for k, v in raw_cfg.items():
                session_cfg[str(k)] = str(v)
    if session_cfg:
        for k, v in sorted(session_cfg.items()):
            base_opts.append((f"__session_config__:{k}", v))
    return _normalize_provider_options(base_opts)


@dataclass(frozen=True)
class HardwareFingerprint:
    """Deterministic hardware and execution-provider identity."""

    os_name: str
    arch: str
    cpu_model: str
    ep_name: str
    ep_version: str
    device_name: str = ""

    def __post_init__(self) -> None:
        for field_name in ("os_name", "arch", "cpu_model", "ep_name", "ep_version"):
            val = getattr(self, field_name)
            if not isinstance(val, str) or not val:
                raise ValueError(f"{field_name} must be a non-empty string, got {val!r}")
        if not isinstance(self.device_name, str):
            raise ValueError("device_name must be a string")

    @classmethod
    def detect(
        cls,
        ep_name: str = "CPUExecutionProvider",
        *,
        ep_version: str | None = None,
        device_name: str | None = None,
    ) -> HardwareFingerprint:
        """Detect the current host hardware fingerprint for *ep_name*."""
        canonical_ep = canonical_ep_name(ep_name)
        resolved_version = ep_version or str(getattr(ort, "__version__", "unknown"))
        os_name = platform.system() or "unknown"
        arch = platform.machine() or "unknown"
        cpu = platform.processor() or arch or "unknown"
        if device_name is None:
            if (
                canonical_ep in ("CUDAExecutionProvider", "TensorrtExecutionProvider")
                and torch.cuda.is_available()
            ):
                resolved_device = torch.cuda.get_device_name(0)
            elif canonical_ep == "JaxXlaExecutionProvider":
                resolved_device = _detect_tpu_device_name()
            elif canonical_ep == "CPUExecutionProvider":
                resolved_device = "cpu"
            else:
                resolved_device = canonical_ep
        else:
            resolved_device = device_name
        return cls(
            os_name=os_name,
            arch=arch,
            cpu_model=cpu,
            ep_name=canonical_ep,
            ep_version=resolved_version,
            device_name=resolved_device,
        )

    def to_dict(self) -> dict[str, str]:
        """Serialize this fingerprint to a JSON-compatible dictionary."""
        return {
            "os_name": self.os_name,
            "arch": self.arch,
            "cpu_model": self.cpu_model,
            "ep_name": self.ep_name,
            "ep_version": self.ep_version,
            "device_name": self.device_name,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> HardwareFingerprint:
        """Deserialize a :class:`HardwareFingerprint` from a dictionary."""
        return cls(
            os_name=str(data["os_name"]),
            arch=str(data["arch"]),
            cpu_model=str(data["cpu_model"]),
            ep_name=str(data["ep_name"]),
            ep_version=str(data["ep_version"]),
            device_name=str(data.get("device_name", "")),
        )

    def fingerprint_id(self) -> str:
        """Return a deterministic SHA-256 hex digest identifying this environment."""
        canonical = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class TimingCacheKey:
    """Content-addressed cache key for a subgraph benchmark measurement."""

    subgraph_hash: str
    input_shapes: Any
    ep_name: str
    ep_version: str
    device_fingerprint: str
    provider_options: tuple[tuple[str, str], ...] = ()
    warmup_iters: int = 0
    timed_iters: int = 0
    enable_profiling: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.subgraph_hash, str) or not self.subgraph_hash:
            raise ValueError("subgraph_hash must be a non-empty string")
        if not isinstance(self.ep_name, str) or not self.ep_name:
            raise ValueError("ep_name must be a non-empty string")
        if not isinstance(self.ep_version, str) or not self.ep_version:
            raise ValueError("ep_version must be a non-empty string")
        if not isinstance(self.device_fingerprint, str) or not self.device_fingerprint:
            raise ValueError("device_fingerprint must be a non-empty string")
        if isinstance(self.warmup_iters, bool) or not isinstance(self.warmup_iters, int) or self.warmup_iters < 0:
            raise ValueError(f"warmup_iters must be an integer >= 0, got {self.warmup_iters!r}")
        if isinstance(self.timed_iters, bool) or not isinstance(self.timed_iters, int) or self.timed_iters < 0:
            raise ValueError(f"timed_iters must be an integer >= 0, got {self.timed_iters!r}")
        if not isinstance(self.enable_profiling, bool):
            raise ValueError(f"enable_profiling must be a bool, got {self.enable_profiling!r}")
        object.__setattr__(
            self, "input_shapes", _normalize_input_shapes(self.input_shapes)
        )
        object.__setattr__(
            self, "provider_options", _normalize_provider_options(self.provider_options)
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize this key to a JSON-compatible dictionary."""
        return {
            "subgraph_hash": self.subgraph_hash,
            "input_shapes": [
                [entry[0], list(entry[1]), *entry[2:]]
                for entry in self.input_shapes
            ],
            "ep_name": self.ep_name,
            "ep_version": self.ep_version,
            "device_fingerprint": self.device_fingerprint,
            "provider_options": [[k, v] for k, v in self.provider_options],
            "warmup_iters": self.warmup_iters,
            "timed_iters": self.timed_iters,
            "enable_profiling": self.enable_profiling,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TimingCacheKey:
        """Deserialize a :class:`TimingCacheKey` from a dictionary."""
        raw_warmup = data.get("warmup_iters", 0)
        raw_timed = data.get("timed_iters", 0)
        raw_prof = data.get("enable_profiling", False)
        if isinstance(raw_warmup, bool) or not isinstance(raw_warmup, int) or raw_warmup < 0:
            raise ValueError(f"warmup_iters must be an integer >= 0, got {raw_warmup!r}")
        if isinstance(raw_timed, bool) or not isinstance(raw_timed, int) or raw_timed < 0:
            raise ValueError(f"timed_iters must be an integer >= 0, got {raw_timed!r}")
        if not isinstance(raw_prof, bool):
            raise ValueError(f"enable_profiling must be a bool, got {raw_prof!r}")
        return cls(
            subgraph_hash=str(data["subgraph_hash"]),
            input_shapes=data["input_shapes"],
            ep_name=str(data["ep_name"]),
            ep_version=str(data["ep_version"]),
            device_fingerprint=str(data["device_fingerprint"]),
            provider_options=_normalize_provider_options(data.get("provider_options", ())),
            warmup_iters=raw_warmup,
            timed_iters=raw_timed,
            enable_profiling=raw_prof,
        )

    def cache_id(self) -> str:
        """Return the deterministic SHA-256 hex key used for disk storage."""
        canonical = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _stats_to_dict(stats: LatencyStats) -> dict[str, Any]:
    profile = stats.profile_trace_opt
    if profile is not None:
        try:
            json.dumps(profile)
        except TypeError:
            profile = None
    return {
        "p50_ms": float(stats.p50_ms),
        "p95_ms": float(stats.p95_ms),
        "p99_ms": float(stats.p99_ms),
        "mean_ms": float(stats.mean_ms),
        "std_ms": float(stats.std_ms),
        "ci_low_ms": float(stats.ci_low_ms),
        "ci_high_ms": float(stats.ci_high_ms),
        "num_samples": int(stats.num_samples),
        "samples_ms": [float(v) for v in stats.samples_ms],
        "profile_trace_opt": profile,
    }


def _stats_from_dict(data: Mapping[str, Any]) -> LatencyStats:
    return LatencyStats(
        p50_ms=float(data["p50_ms"]),
        p95_ms=float(data["p95_ms"]),
        p99_ms=float(data["p99_ms"]),
        mean_ms=float(data["mean_ms"]),
        std_ms=float(data["std_ms"]),
        ci_low_ms=float(data["ci_low_ms"]),
        ci_high_ms=float(data["ci_high_ms"]),
        num_samples=int(data["num_samples"]),
        profile_trace_opt=data.get("profile_trace_opt"),
        samples_ms=tuple(float(v) for v in data.get("samples_ms", ())),
    )


@dataclass(frozen=True)
class WarmStartPriors:
    """Cross-model warm-start candidate rankings transferred from cached timings."""

    rankings: dict[str, list[int]]
    predicted_latency_ms: dict[str, dict[int, float]]
    matched_groups: dict[str, int]
    total_matched: int

    def to_stage1_result(self) -> Stage1ScreeningResult:
        """Convert priors into a :class:`Stage1ScreeningResult` for Stage-2 seeding."""
        winner_choices: dict[str, int] = {}
        winner_latencies: dict[str, float] = {}
        for group_id, ranking in self.rankings.items():
            if not ranking:
                continue
            winner_idx = ranking[0]
            winner_choices[group_id] = winner_idx
            lat = self.predicted_latency_ms.get(group_id, {}).get(winner_idx, 1.0)
            winner_latencies[group_id] = lat if np.isfinite(lat) and lat > 0.0 else 1.0

        total = sum(winner_latencies.values())
        if total > 0.0:
            shares = {gid: lat / total for gid, lat in winner_latencies.items()}
        elif winner_choices:
            equal = 1.0 / len(winner_choices)
            shares = {gid: equal for gid in winner_choices}
        else:
            shares = {}

        return Stage1ScreeningResult(
            winner_choices=winner_choices,
            rankings={gid: list(r) for gid, r in self.rankings.items()},
            relative_latency_shares=shares,
        )


@dataclass(frozen=True)
class _CacheRecord:
    key: TimingCacheKey
    stats: LatencyStats
    op_signature: tuple[str, ...]
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": 1,
            "key": self.key.to_dict(),
            "stats": _stats_to_dict(self.stats),
            "op_signature": list(self.op_signature),
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> _CacheRecord:
        return cls(
            key=TimingCacheKey.from_dict(data["key"]),
            stats=_stats_from_dict(data["stats"]),
            op_signature=tuple(str(op) for op in data.get("op_signature", ())),
            metadata=dict(data.get("metadata", {})),
        )


class TimingCache:
    """Persistent JSON content-addressed timing cache with warm-start prior transfer."""

    def __init__(self, cache_dir: Path | str | None = None) -> None:
        self.cache_dir: Path | None = Path(cache_dir) if cache_dir is not None else None
        self._records: dict[str, _CacheRecord] = {}
        self._by_subgraph_hash: dict[str, dict[str, _CacheRecord]] = {}
        self._by_op_signature: dict[tuple[str, ...], dict[str, _CacheRecord]] = {}
        if self.cache_dir is not None:
            self._entries_dir.mkdir(parents=True, exist_ok=True)
            self._load_disk_entries()

    def _index_record(self, key_id: str, record: _CacheRecord) -> None:
        self._records[key_id] = record
        self._by_subgraph_hash.setdefault(record.key.subgraph_hash, {})[key_id] = record
        if record.op_signature:
            self._by_op_signature.setdefault(record.op_signature, {})[key_id] = record

    @property
    def _entries_dir(self) -> Path:
        if self.cache_dir is None:
            raise ValueError("In-memory TimingCache has no cache_dir")
        return self.cache_dir / "entries"

    def _entry_path(self, key_id: str) -> Path:
        return self._entries_dir / f"{key_id}.json"

    def _load_disk_entries(self) -> None:
        for path in sorted(self._entries_dir.glob("*.json")):
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                record = _CacheRecord.from_dict(raw)
                self._index_record(record.key.cache_id(), record)
            except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
                warnings.warn(
                    f"Skipping corrupt timing cache entry {path}: {exc}",
                    RuntimeWarning,
                    stacklevel=2,
                )

    def get(self, key: TimingCacheKey) -> LatencyStats | None:
        """Return cached :class:`LatencyStats` for *key*, or ``None`` on a miss."""
        key_id = key.cache_id()
        record = self._records.get(key_id)
        if record is not None:
            return record.stats
        if self.cache_dir is not None:
            path = self._entry_path(key_id)
            if path.is_file():
                try:
                    record = _CacheRecord.from_dict(
                        json.loads(path.read_text(encoding="utf-8"))
                    )
                    self._index_record(key_id, record)
                    return record.stats
                except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
                    warnings.warn(
                        f"Ignoring corrupt timing cache entry {path}: {exc}",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                    return None
        return None

    def has(self, key: TimingCacheKey) -> bool:
        """Return ``True`` when *key* is present in the cache."""
        return self.get(key) is not None

    def put(
        self,
        key: TimingCacheKey,
        stats: LatencyStats,
        *,
        op_signature: Sequence[str] = (),
        metadata: Mapping[str, Any] | None = None,
    ) -> Path | None:
        """Store *stats* under *key* in memory and atomically on disk (when ``cache_dir`` is set)."""
        key_id = key.cache_id()
        record = _CacheRecord(
            key=key,
            stats=stats,
            op_signature=tuple(str(op) for op in op_signature),
            metadata=dict(metadata) if metadata is not None else {},
        )
        self._index_record(key_id, record)
        if self.cache_dir is None:
            return None
        self._entries_dir.mkdir(parents=True, exist_ok=True)
        path = self._entry_path(key_id)
        payload = json.dumps(record.to_dict(), sort_keys=True, indent=2) + "\n"
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=str(self._entries_dir),
                prefix=f".{key_id}.",
                suffix=".tmp",
                delete=False,
            ) as tmp_file:
                tmp_path = Path(tmp_file.name)
                tmp_file.write(payload)
                tmp_file.flush()
            os.replace(tmp_path, path)
        except Exception:
            if tmp_path is not None and tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise
        return path

    def size(self) -> int:
        """Return the number of cached entries."""
        return len(self._records)

    def clear(self) -> None:
        """Remove all entries from memory and disk."""
        self._records.clear()
        self._by_subgraph_hash.clear()
        self._by_op_signature.clear()
        if self.cache_dir is not None and self._entries_dir.is_dir():
            for path in self._entries_dir.glob("*.json"):
                path.unlink()

    def warm_start_priors(
        self,
        ponnx_model: ModelProto,
        fingerprint: HardwareFingerprint | str,
        *,
        ep_name: str | None = None,
        ep_version: str | None = None,
        provider_options: Any = (),
        match_any_provider_options: bool = False,
        base_weights: Mapping[str, Any] | None = None,
        candidates_by_group: Mapping[str, Sequence[ModelProto]] | None = None,
    ) -> WarmStartPriors:
        """Transfer candidate latency priors from cached runs onto *ponnx_model*.

        Matches each choice-group candidate in *ponnx_model* against cached
        measurements on the same hardware/EP/provider_options strictly by exact
        ``(subgraph_hash, input_shapes)`` equality. Defaults to exact empty
        ``provider_options=()`` matching; pass
        ``match_any_provider_options=True`` to explicitly wildcard options.
        """
        if isinstance(fingerprint, HardwareFingerprint):
            dev_fp = fingerprint.fingerprint_id()
            target_ep = ep_name or fingerprint.ep_name
            target_ep_ver = ep_version or fingerprint.ep_version
        else:
            dev_fp = str(fingerprint)
            target_ep = ep_name
            target_ep_ver = ep_version

        target_opts: tuple[tuple[str, str], ...] | None = (
            None
            if match_any_provider_options
            else _normalize_provider_options(() if provider_options is None else provider_options)
        )

        def _hw_matches(rec: _CacheRecord) -> bool:
            return (
                rec.key.device_fingerprint == dev_fp
                and (target_ep is None or rec.key.ep_name == target_ep)
                and (target_ep_ver is None or rec.key.ep_version == target_ep_ver)
                and (target_opts is None or rec.key.provider_options == target_opts)
                and not rec.key.enable_profiling
                and math.isfinite(rec.stats.p50_ms)
                and rec.stats.p50_ms > 0.0
            )

        matching_records = [rec for rec in self._records.values() if _hw_matches(rec)]

        resolved_candidates = (
            candidates_by_group
            if candidates_by_group is not None
            else extract_choice_group_candidates(ponnx_model, base_weights)
        )
        rankings: dict[str, list[int]] = {}
        predicted_latency_ms: dict[str, dict[int, float]] = {}
        matched_groups: dict[str, int] = {}
        total_matched = 0

        for group_id, cand_models in resolved_candidates.items():
            group_preds: dict[int, float] = {}
            group_match_count = 0
            for idx, cand_model in enumerate(cand_models):
                pred = _predict_candidate_latency(
                    cand_model,
                    matching_records,
                    by_subgraph_hash=self._by_subgraph_hash,
                    by_op_signature=self._by_op_signature,
                    hw_filter=_hw_matches,
                )
                if pred is not None:
                    group_preds[idx] = pred
                    group_match_count += 1
                    total_matched += 1
                else:
                    group_preds[idx] = float("inf")

            rankings[group_id] = sorted(
                range(len(cand_models)),
                key=lambda idx: (group_preds[idx], idx),
            )
            predicted_latency_ms[group_id] = group_preds
            matched_groups[group_id] = group_match_count

        return WarmStartPriors(
            rankings=rankings,
            predicted_latency_ms=predicted_latency_ms,
            matched_groups=matched_groups,
            total_matched=total_matched,
        )


def _predict_candidate_latency(
    cand_model: ModelProto,
    records: Sequence[_CacheRecord],
    *,
    by_subgraph_hash: Mapping[str, Mapping[str, _CacheRecord]] | None = None,
    by_op_signature: Mapping[tuple[str, ...], Mapping[str, _CacheRecord]] | None = None,
    hw_filter: Any | None = None,
) -> float | None:
    """Match candidate latency strictly by exact ``(subgraph_hash, input_shapes)``."""
    _ = by_op_signature
    if not records:
        return None
    cand_hash = canonical_model_hash(cand_model)
    cand_shapes = extract_input_shapes(cand_model, None)
    if not cand_shapes:
        return None
    if by_subgraph_hash is not None:
        hash_bucket = by_subgraph_hash.get(cand_hash)
        if not hash_bucket:
            return None
        exact_matches = [
            rec.stats.p50_ms
            for rec in hash_bucket.values()
            if (hw_filter is None or hw_filter(rec))
            and rec.key.input_shapes == cand_shapes
            and not rec.key.enable_profiling
            and math.isfinite(rec.stats.p50_ms)
            and rec.stats.p50_ms > 0.0
        ]
    else:
        exact_matches = [
            rec.stats.p50_ms
            for rec in records
            if rec.key.subgraph_hash == cand_hash
            and rec.key.input_shapes == cand_shapes
            and not rec.key.enable_profiling
            and math.isfinite(rec.stats.p50_ms)
            and rec.stats.p50_ms > 0.0
        ]
    if exact_matches:
        return float(np.median(exact_matches))
    return None


def _infer_ep_from_oracle(oracle: RuntimeOracle) -> str:
    for obj in iter_oracle_chain(oracle):
        if isinstance(obj, CachedRuntimeOracle):
            fp_ep = str(obj.fingerprint.ep_name).strip()
            if fp_ep:
                return canonical_ep_name(fp_ep)
        ep_name = getattr(obj, "ep_name", None)
        if isinstance(ep_name, str) and ep_name.strip():
            return canonical_ep_name(ep_name)
        providers = getattr(obj, "providers", None)
        if isinstance(providers, Sequence) and not isinstance(providers, (str, bytes)) and providers:
            first = providers[0]
            if isinstance(first, tuple) and first:
                return canonical_ep_name(str(first[0]))
            return canonical_ep_name(str(first))
    return "CPUExecutionProvider"


class CachedRuntimeOracle:
    """``RuntimeOracle`` wrapper backed by a persistent :class:`TimingCache`."""

    def __init__(
        self,
        oracle: RuntimeOracle,
        cache: TimingCache,
        fingerprint: HardwareFingerprint | None = None,
    ) -> None:
        self.oracle = oracle
        self.cache = cache
        self.fingerprint = (
            fingerprint
            if fingerprint is not None
            else HardwareFingerprint.detect(ep_name=_infer_ep_from_oracle(oracle))
        )
        self.hits: int = 0
        self.misses: int = 0

    def benchmark(
        self,
        model_path_or_proto: Path | str | ModelProto,
        input_feed: Any,
        warmup_iters: int = 10,
        timed_iters: int = 50,
        enable_profiling: bool = False,
    ) -> LatencyStats:
        """Return cached :class:`LatencyStats` on hit or measure via wrapped oracle."""
        model = _load_model_proto(model_path_or_proto)
        serialized_payload: bytes | None = None
        is_path = isinstance(model_path_or_proto, (Path, str))
        has_ext = _has_external_data(model)
        if has_ext and not is_path:
            # External-data ModelProto without base_dir cannot have tensor
            # content hashed reliably; bypass caching rather than collide keys.
            self.misses += 1
            return self.oracle.benchmark(
                model,
                input_feed,
                warmup_iters=warmup_iters,
                timed_iters=timed_iters,
                enable_profiling=enable_profiling,
            )
        if isinstance(model_path_or_proto, ModelProto):
            from markat.ponnx.materializer import (
                EXTERNAL_DATA_THRESHOLD_BYTES,
                estimate_proto_bytes,
            )

            if estimate_proto_bytes(model) >= EXTERNAL_DATA_THRESHOLD_BYTES:
                subgraph_hash = _stream_model_hash(model)
            else:
                serialized_payload = model.SerializeToString(deterministic=True)
                subgraph_hash = hashlib.sha256(serialized_payload).hexdigest()
        else:
            subgraph_hash = canonical_model_hash(model_path_or_proto)
        key = TimingCacheKey(
            subgraph_hash=subgraph_hash,
            input_shapes=extract_input_shapes(model, input_feed),
            ep_name=self.fingerprint.ep_name,
            ep_version=self.fingerprint.ep_version,
            device_fingerprint=self.fingerprint.fingerprint_id(),
            provider_options=_extract_provider_options_from_oracle(self.oracle),
            warmup_iters=int(warmup_iters),
            timed_iters=int(timed_iters),
            enable_profiling=bool(enable_profiling),
        )
        cached = self.cache.get(key)
        if cached is not None:
            self.hits += 1
            return cached

        self.misses += 1
        oracle_arg: Any = model
        if is_path and has_ext:
            oracle_arg = model_path_or_proto
        elif (
            serialized_payload is not None
            and isinstance(self.oracle, OrtEpOracle)
            and not has_ext
        ):
            oracle_arg = serialized_payload
        stats = self.oracle.benchmark(
            oracle_arg,
            input_feed,
            warmup_iters=warmup_iters,
            timed_iters=timed_iters,
            enable_profiling=enable_profiling,
        )
        self.cache.put(
            key,
            stats,
            op_signature=extract_op_signature(model),
            metadata={"warmup_iters": warmup_iters, "timed_iters": timed_iters},
        )
        return stats
