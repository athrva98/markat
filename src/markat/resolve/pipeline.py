# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""End-to-end ``.ponnx`` resolution pipeline and deterministic lockfile replay."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from onnx import ModelProto, TensorProto

from markat.backends.profiles import TargetBackendProfile, resolve_profile
from markat.benchmark.oracle import OrtEpOracle, RuntimeOracle, create_oracle
from markat.ponnx.external_data import (
    DISK_BACKED_WEIGHT_THRESHOLD_BYTES,
    DiskBackedWorkspace,
    model_has_external_tensors,
    model_total_weight_bytes,
)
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
from markat.resolve.legality import (
    extract_backend_preferred_seeds,
    filter_candidates_for_backend,
)
from markat.resolve.screener import (
    Stage1ScreeningResult,
    extract_choice_group_candidates,
    screen_choice_groups,
)
from markat.resolve.stage2 import Stage2ResolutionResult, resolve_whole_graph
from markat.resolve.trt import (
    DEFAULT_TRT_MAX_CANDIDATES_PER_GROUP,
    extract_trt_boundary_seeds,
    is_trt_backend,
    prune_trt_candidates,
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
    return onnx.load(str(ponnx_path), load_external_data=False)


def _apply_legality_and_trt_filters(
    model: ModelProto,
    candidates_by_group: Mapping[str, Sequence[ModelProto]],
    *,
    canonical_ep: str,
    active_profile: TargetBackendProfile | None,
    probe_ep: bool,
    use_trt: bool,
    trt_prune_candidates: bool,
    trt_max_candidates_per_group: int | None,
    priors: WarmStartPriors,
) -> tuple[dict[str, list[int]] | None, list[dict[str, int]], int, int, int, int]:
    """Filter candidates against target YAML legality, intersect TRT pruning, and gather seeds."""
    allowed_candidates_by_group: dict[str, list[int]] | None = None
    legality_filtered = 0
    if active_profile is not None:
        allowed_candidates_by_group, legality_report = filter_candidates_for_backend(
            model,
            candidates_by_group,
            canonical_ep,
            target_profile=active_profile,
            probe_ep=probe_ep,
        )
        legality_filtered = int(legality_report["filtered_count"])

    pruned_count = 0
    trt_scores: dict[str, dict[int, float]] | None = None
    if use_trt and trt_prune_candidates and trt_max_candidates_per_group is not None:
        trt_allowed, trt_scores = prune_trt_candidates(
            candidates_by_group,
            max_candidates_per_group=trt_max_candidates_per_group,
            warm_start_priors=priors,
        )
        total_cands = sum(len(v) for v in candidates_by_group.values())
        kept_cands = sum(len(v) for v in trt_allowed.values())
        pruned_count = total_cands - kept_cands
        if allowed_candidates_by_group is None:
            allowed_candidates_by_group = trt_allowed
        else:
            intersected: dict[str, list[int]] = {}
            for gid, legal_idxs in allowed_candidates_by_group.items():
                trt_set = set(trt_allowed.get(gid, legal_idxs))
                kept = [idx for idx in legal_idxs if idx == 0 or idx in trt_set]
                intersected[gid] = kept if kept else [0]
            allowed_candidates_by_group = intersected

    backend_seeds: list[dict[str, int]] = []
    if active_profile is not None:
        backend_seeds = extract_backend_preferred_seeds(
            model,
            candidates_by_group,
            active_profile,
            allowed_candidates_by_group,
        )

    trt_seeds: list[dict[str, int]] = []
    if use_trt:
        trt_seeds = extract_trt_boundary_seeds(
            model,
            candidates_by_group,
            scores_by_group=trt_scores,
            allowed_candidates_by_group=allowed_candidates_by_group,
        )

    extra_seeds: list[dict[str, int]] = []
    seen_seeds: set[tuple[tuple[str, int], ...]] = set()
    ordered_groups = list(candidates_by_group.keys())
    for seed_dict in (*backend_seeds, *trt_seeds):
        key = tuple((gid, seed_dict.get(gid, 0)) for gid in ordered_groups)
        if key not in seen_seeds:
            seen_seeds.add(key)
            extra_seeds.append(seed_dict)

    return (
        allowed_candidates_by_group,
        extra_seeds,
        legality_filtered,
        len(backend_seeds),
        pruned_count,
        len(trt_seeds),
    )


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
    trt_cache_dir: Path | str | None = None,
    trt_fp16_enable: bool = True,
    trt_max_candidates_per_group: int | None = DEFAULT_TRT_MAX_CANDIDATES_PER_GROUP,
    trt_prune_candidates: bool = True,
    fallback_to_cpu: bool = False,
    disk_backed_threshold_bytes: int = DISK_BACKED_WEIGHT_THRESHOLD_BYTES,
    target_profile: TargetBackendProfile | None = None,
    probe_ep: bool = False,
    max_parity_bisect_probes: int = 24,
) -> ResolvePipelineResult:
    """Resolve a ``.ponnx`` model end-to-end and emit ``.onnx`` + ``.ponnx.lock.json``."""
    if fallback_to_cpu:
        raise ValueError(
            "Backend emulation / fallback_to_cpu=True is forbidden; "
            "resolve .ponnx on its exact target Execution Provider."
        )
    if isinstance(budget, bool) or not isinstance(budget, int) or budget < 1:
        raise ValueError(f"budget must be an integer >= 1, got {budget!r}")
    if trt_max_candidates_per_group is not None and (
        isinstance(trt_max_candidates_per_group, bool)
        or not isinstance(trt_max_candidates_per_group, int)
        or trt_max_candidates_per_group < 1
    ):
        raise ValueError(
            f"trt_max_candidates_per_group must be an integer >= 1 or None, "
            f"got {trt_max_candidates_per_group!r}"
        )

    model = _load_validated_ponnx(ponnx, base_dir=base_dir)
    resolved_base_dir: Path | None = (
        Path(base_dir)
        if base_dir is not None
        else (Path(ponnx).parent if isinstance(ponnx, (str, Path)) else None)
    )
    canonical_ep = canonical_ep_name(backend)
    use_trt = is_trt_backend(canonical_ep)
    active_profile: TargetBackendProfile | None
    if target_profile is not None:
        active_profile = resolve_profile(target_profile)
    else:
        try:
            active_profile = TargetBackendProfile.for_backend(canonical_ep)
        except ValueError:
            active_profile = None
    hw_fp = (
        fingerprint
        if fingerprint is not None
        else HardwareFingerprint.detect(ep_name=canonical_ep)
    )
    timing_cache = (
        cache if cache is not None else TimingCache(cache_dir=cache_dir)
    )

    with ExitStack() as stack:
        resolved_trt_dir: Path | None = None
        if use_trt:
            resolved_trt_dir, tmp_trt_dir = resolve_trt_cache_dir(cache_dir, trt_cache_dir)
            if tmp_trt_dir is not None:
                stack.enter_context(tmp_trt_dir)

        if oracle is not None:
            raw_oracle: RuntimeOracle = oracle
        elif use_trt:
            raw_oracle = create_oracle(
                backend,
                fallback_to_cpu=fallback_to_cpu,
                warmup_cv_threshold=0.1,
                alpha=alpha,
                trt_cache_dir=resolved_trt_dir,
                trt_fp16_enable=trt_fp16_enable,
            )
        else:
            raw_oracle = create_oracle(backend, warmup_cv_threshold=0.1, alpha=alpha)

        cached_oracle = (
            raw_oracle
            if isinstance(raw_oracle, CachedRuntimeOracle)
            else CachedRuntimeOracle(raw_oracle, timing_cache, fingerprint=hw_fp)
        )

        feed = synthesize_ponnx_input_feed(model) if input_feed is None else input_feed
        out_path = Path(output_path) if output_path is not None else None
        use_disk_backed = model_has_external_tensors(model) or (
            base_weights is None
            and model_total_weight_bytes(model, resolved_base_dir) >= disk_backed_threshold_bytes
        )

        allowed_candidates_by_group: dict[str, list[int]] | None = None
        extra_seeds: list[dict[str, int]] = []
        legality_filtered = 0
        backend_seed_count = 0
        pruned_count = 0
        trt_seed_count = 0

        if use_disk_backed:
            with DiskBackedWorkspace(base_dir=resolved_base_dir) as workspace:
                working_model = workspace.spill_inline_model(model)
                weight_store = workspace.create_weight_store(working_model, base_weights=base_weights)
                candidates_by_group = extract_choice_group_candidates(
                    working_model,
                    base_weights,
                    base_dir=workspace.work_dir,
                    external_weight_store=weight_store,
                )
                priors = timing_cache.warm_start_priors(
                    working_model,
                    hw_fp,
                    base_weights=base_weights,
                    candidates_by_group=candidates_by_group,
                )
                (
                    allowed_candidates_by_group,
                    extra_seeds,
                    legality_filtered,
                    backend_seed_count,
                    pruned_count,
                    trt_seed_count,
                ) = _apply_legality_and_trt_filters(
                    working_model,
                    candidates_by_group,
                    canonical_ep=canonical_ep,
                    active_profile=active_profile,
                    probe_ep=probe_ep,
                    use_trt=use_trt,
                    trt_prune_candidates=trt_prune_candidates,
                    trt_max_candidates_per_group=trt_max_candidates_per_group,
                    priors=priors,
                )
                all_groups_matched = bool(
                    priors.matched_groups
                    and all(count > 0 for count in priors.matched_groups.values())
                )
                if skip_stage1_with_priors and all_groups_matched:
                    stage1_result = priors.to_stage1_result()
                else:
                    outer_input_names = {vi.name for vi in working_model.graph.input}
                    stage1_feed = (
                        None
                        if isinstance(feed, Mapping) and any(k in outer_input_names for k in feed)
                        else feed
                    )
                    stage1_result = screen_choice_groups(
                        working_model,
                        cached_oracle,
                        stage1_feed,
                        base_weights=base_weights,
                        initial_iters=initial_iters,
                        max_iters=max_iters,
                        halving_factor=halving_factor,
                        warmup_iters=warmup_iters,
                        alpha=alpha,
                        seed=seed,
                        candidates_by_group=None,
                        candidate_indices_by_group=allowed_candidates_by_group,
                        warm_start_priors=priors,
                        base_dir=workspace.work_dir,
                        external_weight_store=weight_store,
                        disk_workspace=workspace,
                    )

                stage2_result = resolve_whole_graph(
                    working_model,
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
                    max_parity_bisect_probes=max_parity_bisect_probes,
                    extra_seeds=extra_seeds or None,
                    allowed_candidates_by_group=allowed_candidates_by_group,
                    base_dir=workspace.work_dir,
                    disk_workspace=workspace,
                    external_weight_store=weight_store,
                    output_path=out_path,
                    external_data_threshold_bytes=EXTERNAL_DATA_THRESHOLD_BYTES,
                )
        else:
            candidates_by_group = extract_choice_group_candidates(model, base_weights)
            priors = timing_cache.warm_start_priors(
                model,
                hw_fp,
                base_weights=base_weights,
                candidates_by_group=candidates_by_group,
            )

            (
                allowed_candidates_by_group,
                extra_seeds,
                legality_filtered,
                backend_seed_count,
                pruned_count,
                trt_seed_count,
            ) = _apply_legality_and_trt_filters(
                model,
                candidates_by_group,
                canonical_ep=canonical_ep,
                active_profile=active_profile,
                probe_ep=probe_ep,
                use_trt=use_trt,
                trt_prune_candidates=trt_prune_candidates,
                trt_max_candidates_per_group=trt_max_candidates_per_group,
                priors=priors,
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
                    candidate_indices_by_group=allowed_candidates_by_group,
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
                max_parity_bisect_probes=max_parity_bisect_probes,
                extra_seeds=extra_seeds or None,
                allowed_candidates_by_group=allowed_candidates_by_group,
            )

        lock_metadata: dict[str, Any] = {
            "ep_name": hw_fp.ep_name,
            "ep_version": hw_fp.ep_version,
            "cache_hits": cached_oracle.hits,
            "cache_misses": cached_oracle.misses,
            "warm_start_matched": priors.total_matched,
            "evaluations_used": stage2_result.evaluations_used,
            "fell_back_to_baseline": stage2_result.fell_back_to_baseline,
            "rejected_for_parity": stage2_result.rejected_for_parity,
            "bisect_probes_used": stage2_result.bisect_probes_used,
            "site_overrides_count": len(stage2_result.winning_site_overrides),
            "target_profile_name": active_profile.name if active_profile is not None else None,
            "legality_candidates_filtered": legality_filtered,
            "backend_seeds_generated": backend_seed_count,
        }
        if use_trt:
            lock_metadata.update(
                {
                    "trt_timing_cache_enabled": True,
                    "trt_engine_cache_enabled": True,
                    "trt_fp16_enable": bool(trt_fp16_enable),
                    "trt_candidates_pruned": pruned_count,
                    "trt_seeds_generated": trt_seed_count,
                }
            )

    lockfile = PonnXLockfile(
        choices=stage2_result.winning_choices,
        site_overrides=stage2_result.winning_site_overrides,
        hardware_fingerprint=hw_fp.fingerprint_id(),
        measured_latency_ms=stage2_result.winning_stats.p50_ms,
        metadata=lock_metadata,
    )

    if out_path is not None and not use_disk_backed:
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
