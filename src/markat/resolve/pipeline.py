# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""End-to-end ``.ponnx`` resolution pipeline and deterministic lockfile replay."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from onnx import ModelProto, TensorProto
from onnx.external_data_helper import load_external_data_for_model

from markat.benchmark.oracle import OrtEpOracle, RuntimeOracle, create_oracle
from markat.ponnx.materializer import (
    EXTERNAL_DATA_THRESHOLD_BYTES,
    MaterializationReport,
    PonnXLockfile,
    estimate_proto_bytes,
    materialize_onnx,
)
from markat.ponnx.schema import validate_ponnx
from markat.resolve.cache import (
    CachedRuntimeOracle,
    HardwareFingerprint,
    TimingCache,
    WarmStartPriors,
    canonical_ep_name,
)
from markat.resolve.screener import (
    Stage1ScreeningResult,
    extract_choice_group_candidates,
    screen_choice_groups,
)
from markat.resolve.stage2 import Stage2ResolutionResult, resolve_whole_graph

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


@dataclass(frozen=True)
class ResolvePipelineResult:
    """Result of end-to-end ``.ponnx`` resolution."""

    winning_model: ModelProto
    lockfile: PonnXLockfile
    stage1_result: Stage1ScreeningResult
    stage2_result: Stage2ResolutionResult
    fingerprint: HardwareFingerprint
    cache_hits: int
    cache_misses: int
    warm_start_priors: WarmStartPriors | None = None
    output_path: Path | None = None
    lock_path: Path | None = None


def synthesize_ponnx_input_feed(ponnx_model: ModelProto) -> dict[str, np.ndarray]:
    """Synthesize zero-filled NumPy inputs from a ``.ponnx`` model's declared inputs."""
    init_names = {init.name for init in ponnx_model.graph.initializer if init.name}
    feed: dict[str, np.ndarray] = {}
    for vi in ponnx_model.graph.input:
        if vi.name in init_names:
            continue
        tt = vi.type.tensor_type
        dtype = _ONNX_ELEM_TO_NP.get(tt.elem_type)
        if dtype is None:
            raise ValueError(
                f"Cannot synthesize input {vi.name!r}: unsupported ONNX elem_type {tt.elem_type}"
            )
        dims = [
            int(dim.dim_value) if dim.HasField("dim_value") and dim.dim_value > 0 else 1
            for dim in tt.shape.dim
        ]
        feed[vi.name] = np.zeros(dims, dtype=dtype)
    return feed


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
    if any(init.data_location == TensorProto.EXTERNAL for init in model.graph.initializer):
        load_external_data_for_model(model, str(resolved_dir))
    return model


def resolve_ponnx(
    ponnx: ModelProto | str | Path,
    *,
    backend: str = "cpu",
    budget: int = 20,
    input_feed: Any = None,
    oracle: RuntimeOracle | None = None,
    cache: TimingCache | None = None,
    cache_dir: Path | str | None = None,
    fingerprint: HardwareFingerprint | None = None,
    output_path: Path | str | None = None,
    lock_path: Path | str | None = None,
    base_weights: Mapping[str, Any] | None = None,
    base_dir: Path | str | None = None,
    adjacent_pairs: Sequence[tuple[str, str]] | None = None,
    initial_iters: int = 3,
    max_iters: int = 12,
    halving_factor: int = 2,
    warmup_iters: int = 1,
    alpha: float = 0.05,
    seed: int = 0,
    skip_stage1_with_priors: bool = False,
    check_output_finite: bool = True,
    min_sqnr_db: float | None = None,
    min_cosine: float | None = None,
) -> ResolvePipelineResult:
    """Resolve a ``.ponnx`` model end-to-end and emit ``.onnx`` + ``.ponnx.lock.json``."""
    if isinstance(budget, bool) or not isinstance(budget, int) or budget < 1:
        raise ValueError(f"budget must be an integer >= 1, got {budget!r}")

    model = _load_validated_ponnx(ponnx, base_dir=base_dir)
    canonical_ep = canonical_ep_name(backend)
    hw_fp = (
        fingerprint
        if fingerprint is not None
        else HardwareFingerprint.detect(ep_name=canonical_ep)
    )
    timing_cache = (
        cache if cache is not None else TimingCache(cache_dir=cache_dir)
    )
    raw_oracle: RuntimeOracle = (
        oracle
        if oracle is not None
        else create_oracle(backend, warmup_cv_threshold=0.1, alpha=alpha)
    )
    cached_oracle = (
        raw_oracle
        if isinstance(raw_oracle, CachedRuntimeOracle)
        else CachedRuntimeOracle(raw_oracle, timing_cache, fingerprint=hw_fp)
    )

    feed = synthesize_ponnx_input_feed(model) if input_feed is None else input_feed
    candidates_by_group = extract_choice_group_candidates(model, base_weights)
    priors = timing_cache.warm_start_priors(
        model,
        hw_fp,
        base_weights=base_weights,
        candidates_by_group=candidates_by_group,
    )

    all_groups_matched = bool(
        priors.matched_groups
        and all(count > 0 for count in priors.matched_groups.values())
    )
    if skip_stage1_with_priors and all_groups_matched:
        stage1_result = priors.to_stage1_result()
    else:
        outer_input_names = {vi.name for vi in model.graph.input}
        stage1_feed = (
            None
            if isinstance(feed, Mapping) and any(k in outer_input_names for k in feed)
            else feed
        )
        stage1_result = screen_choice_groups(
            model,
            cached_oracle,
            stage1_feed,
            base_weights=base_weights,
            initial_iters=initial_iters,
            max_iters=max_iters,
            halving_factor=halving_factor,
            warmup_iters=warmup_iters,
            alpha=alpha,
            seed=seed,
            candidates_by_group=candidates_by_group,
            warm_start_priors=priors,
        )

    stage2_result = resolve_whole_graph(
        model,
        stage1_result,
        cached_oracle,
        feed,
        base_weights=base_weights,
        max_evaluations=budget,
        adjacent_pairs=adjacent_pairs,
        alpha=alpha,
        check_output_finite=check_output_finite,
        min_sqnr_db=min_sqnr_db,
        min_cosine=min_cosine,
    )

    lockfile = PonnXLockfile(
        choices=stage2_result.winning_choices,
        hardware_fingerprint=hw_fp.fingerprint_id(),
        measured_latency_ms=stage2_result.winning_stats.p50_ms,
        metadata={
            "ep_name": hw_fp.ep_name,
            "ep_version": hw_fp.ep_version,
            "cache_hits": cached_oracle.hits,
            "cache_misses": cached_oracle.misses,
            "warm_start_matched": priors.total_matched,
            "evaluations_used": stage2_result.evaluations_used,
            "fell_back_to_baseline": stage2_result.fell_back_to_baseline,
            "rejected_for_parity": stage2_result.rejected_for_parity,
        },
    )

    out_path = Path(output_path) if output_path is not None else None
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if estimate_proto_bytes(stage2_result.winning_model) >= EXTERNAL_DATA_THRESHOLD_BYTES:
            clone = ModelProto()
            clone.CopyFrom(stage2_result.winning_model)
            onnx.save_model(
                clone,
                str(out_path),
                save_as_external_data=True,
                all_tensors_to_one_file=True,
                location=f"{out_path.name}.data",
                size_threshold=1024,
            )
        else:
            onnx.save(stage2_result.winning_model, str(out_path))

    resolved_lock_path = Path(lock_path) if lock_path is not None else None
    if resolved_lock_path is not None:
        resolved_lock_path.parent.mkdir(parents=True, exist_ok=True)
        resolved_lock_path.write_text(lockfile.to_json(), encoding="utf-8")

    return ResolvePipelineResult(
        winning_model=stage2_result.winning_model,
        lockfile=lockfile,
        stage1_result=stage1_result,
        stage2_result=stage2_result,
        fingerprint=hw_fp,
        cache_hits=cached_oracle.hits,
        cache_misses=cached_oracle.misses,
        warm_start_priors=priors,
        output_path=out_path,
        lock_path=resolved_lock_path,
    )


def replay_lock(
    ponnx: ModelProto | str | Path,
    lockfile_or_path: PonnXLockfile | Mapping[str, int] | str | Path,
    *,
    output_path: Path | str | None = None,
    base_dir: Path | str | None = None,
    check_model: bool = True,
) -> tuple[ModelProto, MaterializationReport]:
    """Deterministically materialize a ``.ponnx`` model from a lockfile without hardware."""
    model, report = materialize_onnx(
        ponnx,
        lockfile_or_path,
        base_dir=base_dir,
        check_model=check_model,
    )
    if output_path is not None:
        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        onnx.save(model, str(out_path))
    return model, report
