# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Multi-regime static-shape bucket resolution and host-side dispatch (MKT-1822).

Resolves a dynamic-shape ``.ponnx`` model into per-regime static-shape
standard ``.onnx`` + ``.ponnx.lock.json`` artifacts with zero ONNX ``If`` ops,
and provides deterministic host-side bucket selection.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
import json
from math import prod
from pathlib import Path
import re
from typing import Any

import numpy as np
import onnx
from onnx import ModelProto, TensorProto
from onnx.external_data_helper import load_external_data_for_model

from markat.backends.profiles import TargetBackendProfile
from markat.benchmark.oracle import RuntimeOracle, create_oracle
from markat.ponnx.external_data import (
    DISK_BACKED_WEIGHT_THRESHOLD_BYTES,
    model_has_external_tensors,
)
from markat.ponnx.schema import validate_ponnx
from markat.resolve.cache import CachedRuntimeOracle, HardwareFingerprint, TimingCache, canonical_ep_name
from markat.resolve.pipeline import _validate_caller_oracle_ep, resolve_ponnx
from markat.resolve.trt import (
    DEFAULT_TRT_MAX_CANDIDATES_PER_GROUP,
    is_trt_backend,
    resolve_trt_cache_dir,
)

_ONNX_ELEM_TO_NP: dict[int, np.dtype[Any]] = {
    TensorProto.FLOAT: np.dtype(np.float32),
    TensorProto.FLOAT16: np.dtype(np.float16),
    TensorProto.DOUBLE: np.dtype(np.float64),
    TensorProto.INT8: np.dtype(np.int8),
    TensorProto.UINT8: np.dtype(np.uint8),
    TensorProto.INT16: np.dtype(np.int16),
    TensorProto.UINT16: np.dtype(np.uint16),
    TensorProto.INT32: np.dtype(np.int32),
    TensorProto.UINT32: np.dtype(np.uint32),
    TensorProto.INT64: np.dtype(np.int64),
    TensorProto.UINT64: np.dtype(np.uint64),
    TensorProto.BOOL: np.dtype(np.bool_),
}


def _load_validated_ponnx(
    ponnx: ModelProto | str | Path,
    base_dir: str | Path | None,
) -> ModelProto:
    validate_ponnx(ponnx, raise_on_error=True, base_dir=base_dir)
    if isinstance(ponnx, ModelProto):
        return ponnx
    ponnx_path = Path(ponnx)
    model = onnx.load(str(ponnx_path), load_external_data=False)
    resolved_dir = Path(base_dir) if base_dir is not None else ponnx_path.parent
    if model_has_external_tensors(model):
        load_external_data_for_model(model, str(resolved_dir))
    return model

_REGIME_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")


def _normalize_shape_map(
    shapes: Mapping[str, Sequence[int]],
    *,
    field_name: str,
) -> dict[str, tuple[int, ...]]:
    """Validate and normalize a tensor-name-to-shape mapping."""
    if not isinstance(shapes, Mapping) or not shapes:
        raise ValueError(f"{field_name} must be a non-empty mapping of tensor names to shapes")
    normalized: dict[str, tuple[int, ...]] = {}
    for name, dims in shapes.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"{field_name} keys must be non-empty strings, got {name!r}")
        if (
            not isinstance(dims, Sequence)
            or isinstance(dims, (str, bytes))
            or len(dims) == 0
        ):
            raise ValueError(
                f"{field_name}[{name!r}] must be a non-empty sequence of positive ints, got {dims!r}"
            )
        parsed: list[int] = []
        for dim in dims:
            if isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0:
                raise ValueError(
                    f"{field_name}[{name!r}] dimensions must be positive ints, got {dims!r}"
                )
            parsed.append(int(dim))
        normalized[name] = tuple(parsed)
    return normalized


@dataclass(frozen=True)
class RegimeSpec:
    """Operating regime specification with nominal shape and inclusive bounds."""

    name: str
    input_shapes: dict[str, tuple[int, ...]]
    min_bounds: dict[str, tuple[int, ...]]
    max_bounds: dict[str, tuple[int, ...]]

    def __init__(
        self,
        name: str,
        input_shapes: Mapping[str, Sequence[int]],
        min_bounds: Mapping[str, Sequence[int]] | None = None,
        max_bounds: Mapping[str, Sequence[int]] | None = None,
    ) -> None:
        if not isinstance(name, str) or not _REGIME_NAME_RE.fullmatch(name):
            raise ValueError(
                f"Regime name must match {_REGIME_NAME_RE.pattern!r}, got {name!r}"
            )
        norm_shapes = _normalize_shape_map(input_shapes, field_name="input_shapes")
        norm_min = (
            _normalize_shape_map(min_bounds, field_name="min_bounds")
            if min_bounds is not None
            else dict(norm_shapes)
        )
        norm_max = (
            _normalize_shape_map(max_bounds, field_name="max_bounds")
            if max_bounds is not None
            else dict(norm_shapes)
        )

        expected_keys = set(norm_shapes.keys())
        if set(norm_min.keys()) != expected_keys:
            raise ValueError(
                f"Regime {name!r} min_bounds keys {sorted(norm_min)} "
                f"do not match input_shapes keys {sorted(expected_keys)}"
            )
        if set(norm_max.keys()) != expected_keys:
            raise ValueError(
                f"Regime {name!r} max_bounds keys {sorted(norm_max)} "
                f"do not match input_shapes keys {sorted(expected_keys)}"
            )

        for key, nominal in norm_shapes.items():
            lo = norm_min[key]
            hi = norm_max[key]
            if len(lo) != len(nominal) or len(hi) != len(nominal):
                raise ValueError(
                    f"Regime {name!r} input {key!r} rank mismatch: "
                    f"min={lo}, nominal={nominal}, max={hi}"
                )
            for idx, (d_lo, d_nom, d_hi) in enumerate(zip(lo, nominal, hi)):
                if not (d_lo <= d_nom <= d_hi):
                    raise ValueError(
                        f"Regime {name!r} input {key!r} dim {idx} violates "
                        f"min <= nominal <= max: {d_lo} <= {d_nom} <= {d_hi}"
                    )

        object.__setattr__(self, "name", name)
        object.__setattr__(self, "input_shapes", norm_shapes)
        object.__setattr__(self, "min_bounds", norm_min)
        object.__setattr__(self, "max_bounds", norm_max)

    def matches(self, runtime_shapes: Mapping[str, Sequence[int]]) -> bool:
        """Return ``True`` if ``runtime_shapes`` falls within inclusive bounds."""
        if set(runtime_shapes.keys()) != set(self.min_bounds.keys()):
            return False
        for key, lo in self.min_bounds.items():
            hi = self.max_bounds[key]
            actual = runtime_shapes[key]
            if len(actual) != len(lo):
                return False
            for d_val, d_lo, d_hi in zip(actual, lo, hi):
                if d_val < d_lo or d_val > d_hi:
                    return False
        return True

    def bounding_volume(self) -> int:
        """Return total discrete lattice volume of this regime's bounding box."""
        total = 1
        for key, lo in self.min_bounds.items():
            hi = self.max_bounds[key]
            total *= prod(d_hi - d_lo + 1 for d_lo, d_hi in zip(lo, hi))
        return total

    def l1_distance(self, runtime_shapes: Mapping[str, Sequence[int]]) -> int:
        """Return L1 distance from ``runtime_shapes`` to nominal ``input_shapes``."""
        dist = 0
        for key, nominal in self.input_shapes.items():
            actual = runtime_shapes[key]
            dist += sum(abs(d_act - d_nom) for d_act, d_nom in zip(actual, nominal))
        return dist

    def to_dict(self) -> dict[str, Any]:
        """Serialize this regime spec to a JSON-compatible dict."""
        return {
            "name": self.name,
            "input_shapes": {k: list(v) for k, v in self.input_shapes.items()},
            "min_bounds": {k: list(v) for k, v in self.min_bounds.items()},
            "max_bounds": {k: list(v) for k, v in self.max_bounds.items()},
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RegimeSpec:
        """Deserialize a ``RegimeSpec`` from a mapping."""
        if not isinstance(data, Mapping):
            raise ValueError("RegimeSpec entry must be a mapping")
        return cls(
            name=data.get("name", ""),
            input_shapes=data.get("input_shapes", {}),
            min_bounds=data.get("min_bounds"),
            max_bounds=data.get("max_bounds"),
        )


@dataclass(frozen=True)
class RegimeArtifact:
    """Resolved artifact record for a single operating regime."""

    spec: RegimeSpec
    onnx_path: str = ""
    lock_path: str = ""
    measured_latency_ms: float | None = None
    hardware_fingerprint: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize this resolved regime artifact to a JSON-compatible dict."""
        payload = self.spec.to_dict()
        payload["onnx_path"] = self.onnx_path
        payload["lock_path"] = self.lock_path
        if self.measured_latency_ms is not None:
            payload["measured_latency_ms"] = float(self.measured_latency_ms)
        if self.hardware_fingerprint is not None:
            payload["hardware_fingerprint"] = self.hardware_fingerprint
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RegimeArtifact:
        """Deserialize a ``RegimeArtifact`` from a mapping."""
        spec = RegimeSpec.from_dict(data)
        raw_lat = data.get("measured_latency_ms")
        lat = float(raw_lat) if raw_lat is not None else None
        raw_fp = data.get("hardware_fingerprint")
        fp = str(raw_fp) if raw_fp is not None else None
        return cls(
            spec=spec,
            onnx_path=str(data.get("onnx_path", f"{spec.name}.onnx")),
            lock_path=str(data.get("lock_path", f"{spec.name}.ponnx.lock.json")),
            measured_latency_ms=lat,
            hardware_fingerprint=fp,
        )


@dataclass(frozen=True)
class RegimeManifest:
    """Manifest mapping dynamic shape buckets to resolved static-shape ONNX artifacts."""

    regimes: tuple[RegimeArtifact, ...]
    default_regime: str

    def __init__(
        self,
        regimes: Sequence[RegimeArtifact | RegimeSpec],
        default_regime: str,
    ) -> None:
        if not regimes:
            raise ValueError("RegimeManifest requires at least one regime")
        normalized: list[RegimeArtifact] = []
        seen_names: set[str] = set()
        for item in regimes:
            artifact = (
                item
                if isinstance(item, RegimeArtifact)
                else RegimeArtifact(
                    spec=item,
                    onnx_path=f"{item.name}.onnx",
                    lock_path=f"{item.name}.ponnx.lock.json",
                )
            )
            if artifact.spec.name in seen_names:
                raise ValueError(f"Duplicate regime name in manifest: {artifact.spec.name!r}")
            seen_names.add(artifact.spec.name)
            normalized.append(artifact)

        if not isinstance(default_regime, str) or default_regime not in seen_names:
            raise ValueError(
                f"default_regime {default_regime!r} must be one of {sorted(seen_names)}"
            )

        object.__setattr__(self, "regimes", tuple(normalized))
        object.__setattr__(self, "default_regime", default_regime)

    def get_regime(self, name: str) -> RegimeArtifact:
        """Look up a ``RegimeArtifact`` by name."""
        for item in self.regimes:
            if item.spec.name == name:
                return item
        raise KeyError(f"Unknown regime: {name!r}")

    def to_dict(self) -> dict[str, Any]:
        """Serialize the manifest to a JSON-compatible dictionary."""
        return {
            "schema_version": 1,
            "default_regime": self.default_regime,
            "regimes": [item.to_dict() for item in self.regimes],
        }

    def to_json(self, *, indent: int = 2) -> str:
        """Serialize the manifest to a formatted JSON string."""
        return json.dumps(self.to_dict(), indent=indent) + "\n"

    def save(self, path: Path | str) -> Path:
        """Write the manifest JSON to ``path``."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(self.to_json(), encoding="utf-8")
        return out_path

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RegimeManifest:
        """Deserialize a ``RegimeManifest`` from a mapping."""
        if not isinstance(data, Mapping):
            raise ValueError("RegimeManifest JSON must be an object")
        raw_regimes = data.get("regimes")
        if not isinstance(raw_regimes, Sequence) or isinstance(raw_regimes, (str, bytes)):
            raise ValueError("RegimeManifest 'regimes' must be a list")
        artifacts = [RegimeArtifact.from_dict(entry) for entry in raw_regimes]
        default_regime = data.get("default_regime")
        if not isinstance(default_regime, str):
            raise ValueError("RegimeManifest 'default_regime' must be a string")
        return cls(regimes=artifacts, default_regime=default_regime)

    @classmethod
    def from_json(cls, text: str) -> RegimeManifest:
        """Deserialize a ``RegimeManifest`` from a JSON string."""
        return cls.from_dict(json.loads(text))

    @classmethod
    def load(cls, path: Path | str) -> RegimeManifest:
        """Load a ``RegimeManifest`` from a JSON file."""
        return cls.from_json(Path(path).read_text(encoding="utf-8"))


def select_regime_for_shape(
    manifest: RegimeManifest,
    runtime_shapes: Mapping[str, Sequence[int]],
) -> str:
    """Select the matching operating regime name for ``runtime_shapes``.

    Uses deterministic boundary matching:
    1. Tightest enclosing bounding-box volume.
    2. Smallest L1 distance to nominal ``input_shapes``.
    3. ``manifest.default_regime`` if tied, then manifest order.
    """
    if not isinstance(manifest, RegimeManifest):
        raise TypeError(f"manifest must be a RegimeManifest, got {type(manifest).__name__}")

    norm_runtime = _normalize_shape_map(runtime_shapes, field_name="runtime_shapes")
    expected_keys = set(manifest.regimes[0].spec.input_shapes.keys())
    if set(norm_runtime.keys()) != expected_keys:
        raise ValueError(
            f"runtime_shapes keys {sorted(norm_runtime)} do not match "
            f"expected model inputs {sorted(expected_keys)}"
        )

    for key, expected_shape in manifest.regimes[0].spec.input_shapes.items():
        if len(norm_runtime[key]) != len(expected_shape):
            raise ValueError(
                f"runtime_shapes[{key!r}] rank {len(norm_runtime[key])} does not match "
                f"expected rank {len(expected_shape)}"
            )

    candidates: list[tuple[tuple[int, int, int, int], str]] = []
    for idx, artifact in enumerate(manifest.regimes):
        spec = artifact.spec
        if spec.matches(norm_runtime):
            rank_key = (
                spec.bounding_volume(),
                spec.l1_distance(norm_runtime),
                0 if spec.name == manifest.default_regime else 1,
                idx,
            )
            candidates.append((rank_key, spec.name))

    if not candidates:
        bounds_summary = ", ".join(
            f"{a.spec.name}: min={a.spec.min_bounds}, max={a.spec.max_bounds}"
            for a in manifest.regimes
        )
        raise ValueError(
            f"No regime matches runtime_shapes={norm_runtime}; available bounds: [{bounds_summary}]"
        )

    candidates.sort(key=lambda item: item[0])
    return candidates[0][1]


def _specialize_model_for_regime(
    base_model: ModelProto,
    regime: RegimeSpec,
    *,
    seed: int = 0,
) -> tuple[ModelProto, dict[str, np.ndarray]]:
    """Clone ``base_model`` with static input shapes from ``regime`` and build seeded feed."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be an integer, got {seed!r}")
    rng = np.random.default_rng(seed)
    specialized = ModelProto()
    specialized.CopyFrom(base_model)

    init_names = {init.name for init in specialized.graph.initializer if init.name}
    graph_inputs = {
        vi.name: vi for vi in specialized.graph.input if vi.name not in init_names
    }
    missing = set(regime.input_shapes.keys()) - set(graph_inputs.keys())
    if missing:
        raise ValueError(
            f"Regime {regime.name!r} specifies unknown model inputs {sorted(missing)}; "
            f"model inputs are {sorted(graph_inputs.keys())}"
        )

    feed: dict[str, np.ndarray] = {}
    for name, vi in graph_inputs.items():
        tt = vi.type.tensor_type
        if tt.elem_type != TensorProto.BFLOAT16 and _ONNX_ELEM_TO_NP.get(tt.elem_type) is None:
            raise ValueError(
                f"Cannot synthesize input {name!r}: unsupported ONNX elem_type {tt.elem_type}"
            )
        if name in regime.input_shapes:
            target_dims = regime.input_shapes[name]
            if len(tt.shape.dim) != 0 and len(tt.shape.dim) != len(target_dims):
                raise ValueError(
                    f"Regime {regime.name!r} input {name!r} rank {len(target_dims)} "
                    f"does not match model input rank {len(tt.shape.dim)}"
                )
            del tt.shape.dim[:]
            for dim_val in target_dims:
                d = tt.shape.dim.add()
                d.dim_value = dim_val
            shape = target_dims
        else:
            shape = tuple(
                int(dim.dim_value) if dim.HasField("dim_value") and dim.dim_value > 0 else 1
                for dim in tt.shape.dim
            )
        if tt.elem_type == TensorProto.BFLOAT16:
            try:
                import ml_dtypes
            except ImportError as exc:
                raise ValueError(
                    f"Cannot synthesize bfloat16 input {name!r}: ml_dtypes is required"
                ) from exc
            feed[name] = rng.standard_normal(size=shape).astype(ml_dtypes.bfloat16)
            continue
        dtype = _ONNX_ELEM_TO_NP[tt.elem_type]
        if np.issubdtype(dtype, np.floating):
            feed[name] = rng.standard_normal(size=shape).astype(dtype)
        elif dtype == np.dtype(np.bool_):
            feed[name] = rng.integers(0, 2, size=shape) == 1
        else:
            feed[name] = rng.integers(1, 4, size=shape, dtype=dtype)

    return specialized, feed


def resolve_regimes(
    ponnx_model: ModelProto | str | Path,
    regimes: Sequence[RegimeSpec],
    oracle: RuntimeOracle | None = None,
    *,
    output_dir: Path | str,
    model_name: str = "model",
    default_regime: str | None = None,
    backend: str = "cpu",
    budget: int = 20,
    base_weights: Mapping[str, Any] | None = None,
    base_dir: Path | str | None = None,
    adjacent_pairs: Sequence[tuple[str, str]] | None = None,
    initial_iters: int = 3,
    max_iters: int = 12,
    halving_factor: int = 2,
    warmup_iters: int = 1,
    timed_iters: int | None = None,
    alpha: float = 0.05,
    seed: int = 0,
    manifest_path: Path | str | None = None,
    cache_dir: Path | str | None = None,
    check_output_finite: bool = True,
    min_sqnr_db: float | None = None,
    min_cosine: float | None = None,
    trt_cache_dir: Path | str | None = None,
    trt_fp16_enable: bool = True,
    trt_max_candidates_per_group: int | None = DEFAULT_TRT_MAX_CANDIDATES_PER_GROUP,
    trt_prune_candidates: bool = True,
    fallback_to_cpu: bool = False,
    disk_backed_threshold_bytes: int = DISK_BACKED_WEIGHT_THRESHOLD_BYTES,
    target_profile: TargetBackendProfile | None = None,
    probe_ep: bool = False,
) -> RegimeManifest:
    """Resolve one static-shape ``.onnx`` + ``.ponnx.lock.json`` per regime via :func:`resolve_ponnx`."""
    if fallback_to_cpu:
        raise ValueError(
            "Backend emulation / fallback_to_cpu=True is forbidden; "
            "resolve .ponnx on its exact target Execution Provider."
        )
    if not regimes:
        raise ValueError("regimes must be a non-empty sequence of RegimeSpec")
    if not isinstance(model_name, str) or not _REGIME_NAME_RE.fullmatch(model_name):
        raise ValueError(
            f"model_name must match {_REGIME_NAME_RE.pattern!r}, got {model_name!r}"
        )
    if isinstance(budget, bool) or not isinstance(budget, int) or budget < 1:
        raise ValueError(f"budget must be an integer >= 1, got {budget!r}")

    regime_names = [r.name for r in regimes]
    if len(set(regime_names)) != len(regime_names):
        raise ValueError("Duplicate regime names are not allowed")

    resolved_default = default_regime if default_regime is not None else regimes[0].name
    if resolved_default not in regime_names:
        raise ValueError(
            f"default_regime {resolved_default!r} must be one of {regime_names}"
        )

    base_model = _load_validated_ponnx(ponnx_model, base_dir=base_dir)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    canonical_ep = canonical_ep_name(backend)
    if oracle is not None:
        _validate_caller_oracle_ep(oracle, canonical_ep)
    shared_cache = TimingCache(cache_dir=cache_dir)
    hw_fp = HardwareFingerprint.detect(ep_name=canonical_ep)
    use_trt = is_trt_backend(canonical_ep)

    artifacts: list[RegimeArtifact] = []
    with ExitStack() as stack:
        resolved_trt_dir: Path | str | None = trt_cache_dir
        if use_trt and oracle is None:
            trt_dir_path, tmp_trt_dir = resolve_trt_cache_dir(cache_dir, trt_cache_dir)
            if tmp_trt_dir is not None:
                stack.enter_context(tmp_trt_dir)
            resolved_trt_dir = trt_dir_path
        raw_oracle: RuntimeOracle = (
            oracle
            if oracle is not None
            else create_oracle(
                backend,
                fallback_to_cpu=fallback_to_cpu,
                warmup_cv_threshold=0.1,
                alpha=alpha,
                trt_cache_dir=resolved_trt_dir,
                trt_fp16_enable=trt_fp16_enable,
            )
        )
        active_oracle: RuntimeOracle = (
            raw_oracle
            if isinstance(raw_oracle, CachedRuntimeOracle)
            else CachedRuntimeOracle(raw_oracle, shared_cache, fingerprint=hw_fp)
        )

        for regime in regimes:
            specialized_model, feed = _specialize_model_for_regime(
                base_model, regime, seed=seed
            )
            onnx_out = out_dir / f"{model_name}.{regime.name}.onnx"
            lock_out = out_dir / f"{model_name}.{regime.name}.ponnx.lock.json"

            pipeline_res = resolve_ponnx(
                specialized_model,
                backend=backend,
                budget=budget,
                input_feed=feed,
                oracle=active_oracle,
                cache=shared_cache,
                cache_dir=cache_dir,
                fingerprint=hw_fp,
                output_path=onnx_out,
                lock_path=lock_out,
                base_weights=base_weights,
                base_dir=base_dir,
                adjacent_pairs=adjacent_pairs,
                initial_iters=initial_iters,
                max_iters=max_iters,
                halving_factor=halving_factor,
                warmup_iters=warmup_iters,
                timed_iters=timed_iters,
                alpha=alpha,
                seed=seed,
                check_output_finite=check_output_finite,
                min_sqnr_db=min_sqnr_db,
                min_cosine=min_cosine,
                trt_cache_dir=resolved_trt_dir,
                trt_fp16_enable=trt_fp16_enable,
                trt_max_candidates_per_group=trt_max_candidates_per_group,
                trt_prune_candidates=trt_prune_candidates,
                fallback_to_cpu=fallback_to_cpu,
                disk_backed_threshold_bytes=disk_backed_threshold_bytes,
                target_profile=target_profile,
                probe_ep=probe_ep,
            )

            if any(node.op_type == "If" for node in pipeline_res.winning_model.graph.node):
                raise RuntimeError(
                    f"Resolved model for regime {regime.name!r} unexpectedly contains ONNX If ops"
                )

            artifacts.append(
                RegimeArtifact(
                    spec=regime,
                    onnx_path=str(onnx_out),
                    lock_path=str(lock_out),
                    measured_latency_ms=pipeline_res.stage2_result.winning_stats.p50_ms,
                    hardware_fingerprint=pipeline_res.fingerprint.fingerprint_id(),
                )
            )

    manifest = RegimeManifest(regimes=artifacts, default_regime=resolved_default)
    resolved_manifest_path = (
        Path(manifest_path)
        if manifest_path is not None
        else out_dir / f"{model_name}.regimes.json"
    )
    manifest.save(resolved_manifest_path)
    return manifest
