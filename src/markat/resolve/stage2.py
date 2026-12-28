# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Stage-2 whole-graph boundary-aware coordinate descent, pair-swap search & monotonicity floor."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import copy
from dataclasses import dataclass
import json
from pathlib import Path
import tempfile
from typing import Any

import numpy as np
import onnx
from onnx import GraphProto, ModelProto

from markat.benchmark.oracle import LatencyStats, RuntimeOracle, compare_latencies
from markat.benchmark.profiler_attribution import rank_groups_with_optional_profile
from markat.ponnx.external_data import (
    DiskBackedWorkspace,
    ExternalWeightStore,
    model_has_external_tensors,
    model_total_weight_bytes,
)
from markat.ponnx.materializer import (
    EXTERNAL_DATA_THRESHOLD_BYTES,
    PonnXLockfile,
    _extract_base_weights,
    estimate_proto_bytes,
    materialize_onnx,
)
from markat.ponnx.schema import CHOICE_SITE_OP, PONNX_DOMAIN, read_weight_recipes
from markat.resolve.screener import (
    Stage1ScreeningResult,
    _parse_choice_site_node,
    _to_tensor_proto,
)


@dataclass(frozen=True)
class Stage2ResolutionResult:
    """Result of Stage-2 whole-graph boundary-aware resolution."""

    winning_choices: dict[str, int]
    winning_model: ModelProto
    baseline_stats: LatencyStats
    winning_stats: LatencyStats
    evaluations_used: int
    fell_back_to_baseline: bool
    lockfile: PonnXLockfile
    rejected_for_parity: int = 0
    bisect_probes_used: int = 0


def _run_ort_outputs(
    model: ModelProto | Path | str,
    input_feed: Any,
    providers: Sequence[str] | None = None,
    *,
    external_data_threshold_bytes: int = EXTERNAL_DATA_THRESHOLD_BYTES,
) -> list[np.ndarray] | None:
    """Execute *model* once in ONNX Runtime and return outputs, or ``None`` if unusable."""
    if not isinstance(input_feed, Mapping) or not input_feed:
        return None
    eps = (
        list(providers)
        if providers and not isinstance(providers, str)
        else ["CPUExecutionProvider"]
    )
    attempts: list[list[str]] = [eps]
    if eps != ["CPUExecutionProvider"]:
        attempts.append(["CPUExecutionProvider"])
    try:
        import onnxruntime as ort
    except Exception:
        return None

    if isinstance(model, (Path, str)):
        model_path_str = str(model)
        for attempt_eps in attempts:
            try:
                so = ort.SessionOptions()
                so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                sess = ort.InferenceSession(model_path_str, sess_options=so, providers=attempt_eps)
                feed = {
                    vi.name: np.asarray(input_feed[vi.name])
                    for vi in sess.get_inputs()
                    if vi.name in input_feed
                }
                if len(feed) != len(sess.get_inputs()):
                    return None
                return [np.asarray(out) for out in sess.run(None, feed)]
            except Exception:
                continue
        return None

    use_external = estimate_proto_bytes(model) >= external_data_threshold_bytes
    if use_external:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_onnx = Path(tmpdir) / "model.onnx"
            clone = ModelProto()
            clone.CopyFrom(model)
            try:
                onnx.save_model(
                    clone,
                    str(tmp_onnx),
                    save_as_external_data=True,
                    all_tensors_to_one_file=True,
                    location="model.onnx.data",
                    size_threshold=1024,
                )
            except Exception:
                return None
            for attempt_eps in attempts:
                try:
                    so = ort.SessionOptions()
                    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                    sess = ort.InferenceSession(str(tmp_onnx), sess_options=so, providers=attempt_eps)
                    feed = {
                        vi.name: np.asarray(input_feed[vi.name])
                        for vi in sess.get_inputs()
                        if vi.name in input_feed
                    }
                    if len(feed) != len(sess.get_inputs()):
                        return None
                    return [np.asarray(out) for out in sess.run(None, feed)]
                except Exception:
                    continue
        return None

    try:
        model_bytes = model.SerializeToString()
    except Exception:
        return None
    for attempt_eps in attempts:
        try:
            so = ort.SessionOptions()
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            sess = ort.InferenceSession(model_bytes, sess_options=so, providers=attempt_eps)
            feed = {
                vi.name: np.asarray(input_feed[vi.name])
                for vi in sess.get_inputs()
                if vi.name in input_feed
            }
            if len(feed) != len(sess.get_inputs()):
                return None
            return [np.asarray(out) for out in sess.run(None, feed)]
        except Exception:
            continue
    return None


def _outputs_pass_parity_gate(
    ref_outputs: Sequence[np.ndarray],
    cand_outputs: Sequence[np.ndarray],
    *,
    check_finite: bool = True,
    min_sqnr_db: float | None = None,
    min_cosine: float | None = None,
) -> bool:
    """Return ``True`` iff *cand_outputs* satisfy finiteness and optional parity floors."""
    if len(ref_outputs) != len(cand_outputs):
        return False
    for ref_arr, cand_arr in zip(ref_outputs, cand_outputs):
        if check_finite and np.issubdtype(cand_arr.dtype, np.floating):
            if not bool(np.isfinite(cand_arr).all()):
                return False
        if min_sqnr_db is None and min_cosine is None:
            continue
        if not np.issubdtype(ref_arr.dtype, np.floating) or not np.issubdtype(
            cand_arr.dtype, np.floating
        ):
            continue
        r = ref_arr.astype(np.float64, copy=False).reshape(-1)
        g = cand_arr.astype(np.float64, copy=False).reshape(-1)
        if r.size != g.size:
            return False
        ref_norm = float(np.linalg.norm(r))
        diff_norm = float(np.linalg.norm(r - g))
        if min_sqnr_db is not None and diff_norm > 0.0:
            sqnr = 0.0 if ref_norm == 0.0 else float(20.0 * np.log10(ref_norm / diff_norm))
            if sqnr < min_sqnr_db:
                return False
        if min_cosine is not None:
            cand_norm = float(np.linalg.norm(g))
            if ref_norm > 0.0 and cand_norm > 0.0:
                cosine = float(np.dot(r, g) / (ref_norm * cand_norm))
                if cosine < min_cosine:
                    return False
            elif diff_norm > 0.0:
                return False
    return True


def _check_model_safe(
    model: ModelProto | Path | str,
    *,
    external_data_threshold_bytes: int = EXTERNAL_DATA_THRESHOLD_BYTES,
) -> None:
    """Run ``onnx.checker.check_model`` safely even when *model* exceeds 2 GiB."""
    if isinstance(model, (Path, str)):
        onnx.checker.check_model(str(model))
        return
    if estimate_proto_bytes(model) < external_data_threshold_bytes:
        onnx.checker.check_model(model)
        return
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_onnx = Path(tmpdir) / "model.onnx"
        clone = ModelProto()
        clone.CopyFrom(model)
        onnx.save_model(
            clone,
            str(tmp_onnx),
            save_as_external_data=True,
            all_tensors_to_one_file=True,
            location="model.onnx.data",
            size_threshold=1024,
        )
        onnx.checker.check_model(str(tmp_onnx))


def _extract_baseline_prec_indices(graph: GraphProto) -> dict[str, int]:
    """Return first baseline-precision candidate index per choice group when metadata declares it."""
    baseline_prec_idx: dict[str, int] = {}
    for node in graph.node:
        if node.op_type != CHOICE_SITE_OP or node.domain != PONNX_DOMAIN:
            continue
        group_id = next(
            (attr.s.decode("utf-8") for attr in node.attribute if attr.name == "choice_group_id"),
            "",
        )
        if not group_id or group_id in baseline_prec_idx:
            continue
        meta_attr = next(
            (attr for attr in node.attribute if attr.name == "candidate_meta_json"),
            None,
        )
        if meta_attr is None:
            continue
        first_prec_fallback: int | None = None
        found_baseline_source = False
        for idx, raw_meta in enumerate(meta_attr.strings):
            try:
                parsed = json.loads(raw_meta.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                continue
            if not isinstance(parsed, dict):
                continue
            if parsed.get("precision_source") == "baseline":
                baseline_prec_idx[group_id] = idx
                found_baseline_source = True
                break
            if first_prec_fallback is None and "precision" in parsed:
                first_prec_fallback = idx
        if not found_baseline_source and first_prec_fallback is not None:
            baseline_prec_idx[group_id] = first_prec_fallback
    return baseline_prec_idx


def _prepare_working_ponnx(
    ponnx_model: ModelProto,
    base_weights: Mapping[str, Any] | None,
) -> ModelProto:
    """Attach external *base_weights* onto a copy of *ponnx_model* when provided."""
    if not base_weights:
        return ponnx_model

    working = copy.deepcopy(ponnx_model)
    existing = {init.name for init in working.graph.initializer if init.name}
    for name, value in base_weights.items():
        if name not in existing:
            working.graph.initializer.append(_to_tensor_proto(name, value))
            existing.add(name)
    return working


def _inspect_ponnx_groups(
    graph: GraphProto,
) -> tuple[
    list[str],
    dict[str, int],
    dict[str, str],
    list[tuple[str, str]],
]:
    """Discover choice groups, candidate counts, node-to-group map, and adjacent pairs."""
    group_ids: list[str] = []
    num_candidates: dict[str, int] = {}
    node_to_site_map: dict[str, str] = {}
    upstream_groups_by_tensor: dict[str, set[str]] = {}
    inferred_pairs: list[tuple[str, str]] = []
    seen_pairs: set[tuple[str, str]] = set()

    for node in graph.node:
        if node.op_type == CHOICE_SITE_OP and node.domain == PONNX_DOMAIN:
            group_id, cands = _parse_choice_site_node(node)
            if group_id not in num_candidates:
                group_ids.append(group_id)
                num_candidates[group_id] = len(cands)
            elif len(cands) != num_candidates[group_id]:
                raise ValueError(
                    f"Choice group {group_id!r} has mismatched candidate counts: "
                    f"{num_candidates[group_id]} vs {len(cands)} at site {node.name!r}"
                )

            site_id = next(
                (attr.s.decode("utf-8") for attr in node.attribute if attr.name == "site_id"),
                "",
            )
            if site_id:
                node_to_site_map[site_id] = group_id
            for cand_graph in cands:
                for idx, inner_node in enumerate(cand_graph.node):
                    if inner_node.name:
                        node_to_site_map[inner_node.name] = group_id
                    if site_id:
                        prefixed = f"{site_id}__{inner_node.name or f'node_{idx}'}"
                        node_to_site_map[prefixed] = group_id

            incoming_groups: set[str] = set()
            for inp in (x for x in node.input if x):
                incoming_groups.update(upstream_groups_by_tensor.get(inp, ()))
            for src_group in sorted(incoming_groups):
                if src_group != group_id:
                    pair = _canonical_pair(src_group, group_id)
                    if pair not in seen_pairs:
                        seen_pairs.add(pair)
                        inferred_pairs.append(pair)

            for out in (x for x in node.output if x):
                upstream_groups_by_tensor[out] = {group_id}
        else:
            propagated: set[str] = set()
            for inp in (x for x in node.input if x):
                propagated.update(upstream_groups_by_tensor.get(inp, ()))
            if propagated:
                for out in (x for x in node.output if x):
                    upstream_groups_by_tensor[out] = set(propagated)

    return group_ids, num_candidates, node_to_site_map, inferred_pairs


def _canonical_pair(group_a: str, group_b: str) -> tuple[str, str]:
    return (group_a, group_b) if group_a <= group_b else (group_b, group_a)


def _normalize_adjacent_pairs(
    adjacent_pairs: Sequence[tuple[str, str]] | None,
    inferred_pairs: Sequence[tuple[str, str]],
    valid_groups: set[str],
) -> list[tuple[str, str]]:
    """Validate explicit adjacent pairs or fall back to graph-inferred pairs."""
    if adjacent_pairs is None:
        return list(inferred_pairs)

    normalized: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for pair in adjacent_pairs:
        if len(pair) != 2:
            raise ValueError(f"adjacent_pairs entries must be 2-tuples, got {pair!r}")
        group_a, group_b = pair
        if group_a not in valid_groups or group_b not in valid_groups:
            raise ValueError(
                f"adjacent_pairs entry {pair!r} references unknown choice group"
            )
        if group_a == group_b:
            continue
        canon = _canonical_pair(group_a, group_b)
        if canon not in seen:
            seen.add(canon)
            normalized.append(canon)
    return normalized


def _candidate_order(
    group_id: str,
    num_cands: int,
    rankings: Mapping[str, Sequence[int]],
) -> list[int]:
    """Return candidate indices ordered by Stage-1 ranking, covering ``0..K-1``."""
    ordered: list[int] = []
    seen: set[int] = set()
    for idx in rankings.get(group_id, ()):
        if 0 <= idx < num_cands and idx not in seen:
            seen.add(idx)
            ordered.append(idx)
    for idx in range(num_cands):
        if idx not in seen:
            seen.add(idx)
            ordered.append(idx)
    return ordered


def _normalize_allowed_candidates(
    group_ids: Sequence[str],
    num_candidates: Mapping[str, int],
    allowed_candidates_by_group: Mapping[str, Sequence[int]] | None,
) -> dict[str, list[int]] | None:
    """Validate and deduplicate optional per-group allowed candidate indices."""
    if allowed_candidates_by_group is None:
        return None
    allowed_sets: dict[str, list[int]] = {}
    for gid in group_ids:
        if gid in allowed_candidates_by_group:
            deduped: list[int] = []
            seen_allowed: set[int] = set()
            for raw_idx in allowed_candidates_by_group[gid]:
                idx = int(raw_idx)
                if idx < 0 or idx >= num_candidates[gid]:
                    raise ValueError(
                        f"allowed_candidates_by_group[{gid!r}] index {idx} out of range "
                        f"[0, {num_candidates[gid]})"
                    )
                if idx not in seen_allowed:
                    seen_allowed.add(idx)
                    deduped.append(idx)
            if not deduped:
                raise ValueError(
                    f"allowed_candidates_by_group[{gid!r}] must contain at least one index"
                )
            allowed_sets[gid] = deduped
        else:
            allowed_sets[gid] = list(range(num_candidates[gid]))
    return allowed_sets


def _normalize_extra_seeds(
    group_ids: Sequence[str],
    num_candidates: Mapping[str, int],
    extra_seeds: Sequence[Mapping[str, int]] | None,
    exclude_seeds: Sequence[Mapping[str, int]],
) -> list[dict[str, int]]:
    """Validate and deduplicate optional backend-specific Stage-2 seeds."""
    if not extra_seeds:
        return []
    seen_seed_keys: set[tuple[tuple[str, int], ...]] = {
        tuple((gid, int(seed[gid])) for gid in group_ids) for seed in exclude_seeds
    }
    normalized: list[dict[str, int]] = []
    for raw_seed in extra_seeds:
        norm_seed: dict[str, int] = {}
        for gid in group_ids:
            choice = int(raw_seed.get(gid, 0))
            if choice < 0 or choice >= num_candidates[gid]:
                raise ValueError(
                    f"extra_seeds choice {choice} out of range [0, {num_candidates[gid]}) "
                    f"for group {gid!r}"
                )
            norm_seed[gid] = choice
        seed_key = tuple((gid, norm_seed[gid]) for gid in group_ids)
        if seed_key in seen_seed_keys:
            continue
        seen_seed_keys.add(seed_key)
        normalized.append(norm_seed)
    return normalized


def _find_parity_safe_fast_seed(
    seed: Mapping[str, int],
    c_base: Mapping[str, int],
    group_ids: Sequence[str],
    probe_parity: Callable[[dict[str, int]], bool],
    *,
    max_probes: int,
    probe_cache: dict[tuple[tuple[str, int], ...], bool] | None = None,
) -> tuple[dict[str, int] | None, int]:
    """Isolate parity-breaking outlier groups in *seed* via binary-split bisection.

    Precondition: *c_base* passes parity while *seed* fails parity. Reverts only
    outlier groups to *c_base* and keeps non-outlier groups at *seed*. Uses at
    most *max_probes* calls to *probe_parity* (never consuming latency budget).
    Returns ``(parity_safe_candidate_or_none, probes_used)``.
    """
    if max_probes <= 0:
        return None, 0
    active_groups = [
        gid for gid in group_ids if int(seed.get(gid, 0)) != int(c_base[gid])
    ]
    if len(active_groups) <= 1:
        return None, 0

    cache: dict[tuple[tuple[str, int], ...], bool] = (
        probe_cache if probe_cache is not None else {}
    )
    base_key = tuple((gid, int(c_base[gid])) for gid in group_ids)
    seed_key = tuple((gid, int(seed.get(gid, 0))) for gid in group_ids)
    cache[base_key] = True
    cache[seed_key] = False

    probes_used = 0
    budget_hit = False
    safe: set[str] = set()

    def _probe(subset: set[str]) -> bool | None:
        nonlocal probes_used, budget_hit
        cand = {
            gid: (int(seed[gid]) if gid in subset else int(c_base[gid]))
            for gid in group_ids
        }
        key = tuple((gid, cand[gid]) for gid in group_ids)
        if key in cache:
            return cache[key]
        if probes_used >= max_probes:
            budget_hit = True
            return None
        probes_used += 1
        ok = bool(probe_parity(cand))
        cache[key] = ok
        return ok

    def _isolate(suspects: list[str], known_fails: bool) -> None:
        nonlocal budget_hit
        if budget_hit or not suspects:
            return
        if not known_fails:
            ok = _probe(safe | set(suspects))
            if ok is None:
                return
            if ok:
                safe.update(suspects)
                return
        if len(suspects) == 1:
            return
        mid = len(suspects) // 2
        left = suspects[:mid]
        right = suspects[mid:]
        ok_left = _probe(safe | set(left))
        if ok_left is None:
            return
        if ok_left:
            safe.update(left)
            _isolate(right, known_fails=True)
        else:
            _isolate(left, known_fails=True)
            _isolate(right, known_fails=False)

    _isolate(active_groups, known_fails=True)
    if not safe:
        return None, probes_used
    candidate = {
        gid: (int(seed[gid]) if gid in safe else int(c_base[gid]))
        for gid in group_ids
    }
    return candidate, probes_used


def _is_strictly_faster(
    candidate: LatencyStats,
    incumbent: LatencyStats,
    alpha: float,
) -> bool:
    """Return ``True`` when *candidate* improves on *incumbent*."""
    if candidate.p50_ms >= incumbent.p50_ms:
        return False
    return bool(compare_latencies(incumbent, candidate, alpha=alpha).is_faster)


def _violates_monotonicity_floor(
    candidate: LatencyStats,
    baseline: LatencyStats,
    alpha: float,
) -> bool:
    """Return ``True`` when *candidate* regresses relative to *baseline*."""
    if candidate.p50_ms >= baseline.p50_ms:
        return True
    cmp = compare_latencies(baseline, candidate, alpha=alpha)
    return bool(cmp.is_significant and cmp.diff_ms > 0.0)


def _resolve_whole_graph_disk_backed(
    ponnx_model: ModelProto,
    stage1_result: Stage1ScreeningResult,
    oracle: RuntimeOracle,
    input_feed: Any,
    *,
    base_weights: Mapping[str, Any] | None,
    max_evaluations: int,
    adjacent_pairs: Sequence[tuple[str, str]] | None,
    alpha: float,
    check_output_finite: bool,
    min_sqnr_db: float | None,
    min_cosine: float | None,
    extra_seeds: Sequence[Mapping[str, int]] | None,
    allowed_candidates_by_group: Mapping[str, Sequence[int]] | None,
    max_parity_bisect_probes: int,
    workspace: DiskBackedWorkspace,
    weight_store: ExternalWeightStore,
    output_path: Path | None,
    external_data_threshold_bytes: int,
) -> Stage2ResolutionResult:
    """Low-RAM Stage-2 resolution backed by zero-copy external-data sidecars."""
    working_ponnx = ponnx_model
    cached_recipe_table = read_weight_recipes(working_ponnx)
    group_ids, num_candidates, node_to_site_map, inferred_pairs = _inspect_ponnx_groups(
        working_ponnx.graph
    )

    def _finalize(
        choices: Mapping[str, int],
        *,
        baseline_stats: LatencyStats,
        winning_stats: LatencyStats,
        evaluations_used: int,
        fell_back_to_baseline: bool,
        rejected_for_parity: int,
        bisect_probes_used: int = 0,
    ) -> Stage2ResolutionResult:
        if output_path is not None:
            win_model, _ = materialize_onnx(
                working_ponnx,
                choices,
                base_dir=workspace.work_dir,
                validate_input=False,
                check_model=True,
                recipe_table=cached_recipe_table,
                output_path=output_path,
                external_data=True,
                keep_external_data=True,
                derived_weight_store=weight_store,
                external_data_threshold_bytes=external_data_threshold_bytes,
            )
            win_model = onnx.load(str(output_path), load_external_data=False)
        else:
            total_bytes = model_total_weight_bytes(working_ponnx, workspace.work_dir)
            if total_bytes >= external_data_threshold_bytes:
                raise ValueError(
                    "Disk-backed winning model exceeds external_data_threshold_bytes; "
                    "pass output_path to save the self-contained .onnx and .data sidecar"
                )
            win_model, _ = materialize_onnx(
                working_ponnx,
                choices,
                base_dir=workspace.work_dir,
                validate_input=False,
                check_model=True,
                recipe_table=cached_recipe_table,
                base_weights=None,
                external_data=False,
                keep_external_data=False,
                external_data_threshold_bytes=external_data_threshold_bytes,
            )
        lockfile = PonnXLockfile(
            choices=dict(choices),
            measured_latency_ms=winning_stats.p50_ms,
        )
        return Stage2ResolutionResult(
            winning_choices=dict(choices),
            winning_model=win_model,
            baseline_stats=baseline_stats,
            winning_stats=winning_stats,
            evaluations_used=evaluations_used,
            fell_back_to_baseline=fell_back_to_baseline,
            lockfile=lockfile,
            rejected_for_parity=rejected_for_parity,
            bisect_probes_used=bisect_probes_used,
        )

    def _materialize_to_path(choices: Mapping[str, int], label: str) -> Path:
        cand_path = workspace.allocate_candidate_path(label)
        materialize_onnx(
            working_ponnx,
            choices,
            base_dir=workspace.work_dir,
            validate_input=False,
            check_model=False,
            recipe_table=cached_recipe_table,
            output_path=cand_path,
            keep_external_data=True,
            derived_weight_store=weight_store,
            external_data_threshold_bytes=external_data_threshold_bytes,
        )
        return cand_path

    if not group_ids:
        base_path = _materialize_to_path({}, "s2_base")
        try:
            _check_model_safe(base_path, external_data_threshold_bytes=external_data_threshold_bytes)
            baseline_stats = oracle.benchmark(base_path, input_feed, enable_profiling=True)
        finally:
            workspace.remove_file(base_path)
        return _finalize(
            {},
            baseline_stats=baseline_stats,
            winning_stats=baseline_stats,
            evaluations_used=1,
            fell_back_to_baseline=False,
            rejected_for_parity=0,
        )

    c_base: dict[str, int] = {gid: 0 for gid in group_ids}
    c_init: dict[str, int] = {}
    for gid in group_ids:
        choice = int(stage1_result.winner_choices.get(gid, 0))
        if choice < 0 or choice >= num_candidates[gid]:
            raise ValueError(
                f"Stage-1 winner choice {choice} out of range [0, {num_candidates[gid]}) "
                f"for group {gid!r}"
            )
        c_init[gid] = choice

    eval_cache: dict[tuple[tuple[str, int], ...], LatencyStats] = {}
    evaluations_used = 0
    rejected_for_parity = 0
    bisect_probes_used = 0
    bisect_probe_cache: dict[tuple[tuple[str, int], ...], bool] = {}
    parity_enabled = check_output_finite or min_sqnr_db is not None or min_cosine is not None
    oracle_providers = getattr(oracle, "providers", None)
    if oracle_providers is None:
        inner_oracle = getattr(oracle, "oracle", None)
        if inner_oracle is None:
            inner_oracle = getattr(oracle, "_oracle", None)
        if inner_oracle is not None:
            oracle_providers = getattr(inner_oracle, "providers", None)
    base_ref_outputs: list[np.ndarray] | None = None
    baseline_prec_indices = _extract_baseline_prec_indices(working_ponnx.graph)
    allowed_sets = _normalize_allowed_candidates(
        group_ids, num_candidates, allowed_candidates_by_group
    )

    def _check_parity_path(cand_path: Path, choices: Mapping[str, int]) -> bool:
        if not parity_enabled or choices == c_base:
            return True
        cand_outputs = _run_ort_outputs(
            cand_path,
            input_feed,
            providers=oracle_providers,
            external_data_threshold_bytes=external_data_threshold_bytes,
        )
        if cand_outputs is None:
            return False
        if base_ref_outputs is None:
            if check_output_finite:
                for cand_arr in cand_outputs:
                    if np.issubdtype(cand_arr.dtype, np.floating) and not bool(
                        np.isfinite(cand_arr).all()
                    ):
                        return False
            if min_sqnr_db is not None or min_cosine is not None:
                return False
            return True
        return _outputs_pass_parity_gate(
            base_ref_outputs,
            cand_outputs,
            check_finite=check_output_finite,
            min_sqnr_db=min_sqnr_db,
            min_cosine=min_cosine,
        )

    def _passes_parity(cand_path: Path, choices: Mapping[str, int]) -> bool:
        nonlocal rejected_for_parity
        ok = _check_parity_path(cand_path, choices)
        if not ok:
            rejected_for_parity += 1
        return ok

    def _probe_parity_path(choices: dict[str, int]) -> bool:
        probe_path = _materialize_to_path(choices, "s2_bisect")
        try:
            return _check_parity_path(probe_path, choices)
        finally:
            workspace.remove_file(probe_path)

    def _evaluate_path(
        choices: Mapping[str, int],
        label: str,
    ) -> tuple[Path | None, LatencyStats] | None:
        nonlocal evaluations_used
        key = tuple((gid, choices[gid]) for gid in group_ids)
        if key in eval_cache:
            return None, eval_cache[key]
        if evaluations_used >= max_evaluations:
            return None
        cand_path = _materialize_to_path(choices, label)
        stats = oracle.benchmark(cand_path, input_feed, enable_profiling=False)
        evaluations_used += 1
        eval_cache[key] = stats
        return cand_path, stats

    def _accept_if_better(
        choices: Mapping[str, int],
        cand_path: Path | None,
        cand_stats: LatencyStats,
        best_stats_ref: LatencyStats,
        label: str,
    ) -> bool:
        if not _is_strictly_faster(cand_stats, best_stats_ref, alpha):
            if cand_path is not None:
                workspace.remove_file(cand_path)
            return False
        check_path = cand_path if cand_path is not None else _materialize_to_path(choices, label)
        try:
            return _passes_parity(check_path, choices)
        finally:
            workspace.remove_file(check_path)

    def _try_bisect_fast_seed(seed: Mapping[str, int]) -> None:
        nonlocal best_choices, best_stats, bisect_probes_used
        if not parity_enabled or base_ref_outputs is None:
            return
        remaining = max_parity_bisect_probes - bisect_probes_used
        if remaining <= 0:
            return
        cand, used = _find_parity_safe_fast_seed(
            seed,
            c_base,
            group_ids,
            _probe_parity_path,
            max_probes=remaining,
            probe_cache=bisect_probe_cache,
        )
        bisect_probes_used += used
        if cand is None:
            return
        cand_key = tuple((gid, cand[gid]) for gid in group_ids)
        if cand_key in eval_cache:
            return
        safe_eval = _evaluate_path(cand, "s2_bisect_win")
        if safe_eval is None:
            return
        safe_path, safe_stats = safe_eval
        if _accept_if_better(cand, safe_path, safe_stats, best_stats, "s2_bisect_p"):
            best_choices = dict(cand)
            best_stats = safe_stats

    base_eval = _evaluate_path(c_base, "s2_base")
    assert base_eval is not None
    base_path, baseline_stats = base_eval
    assert base_path is not None
    try:
        if parity_enabled:
            base_ref_outputs = _run_ort_outputs(
                base_path,
                input_feed,
                providers=oracle_providers,
                external_data_threshold_bytes=external_data_threshold_bytes,
            )
    finally:
        workspace.remove_file(base_path)

    fell_back_from_init = False
    best_choices = dict(c_base)
    best_stats = baseline_stats
    if c_init != c_base:
        init_eval = _evaluate_path(c_init, "s2_init")
        if init_eval is None:
            return _finalize(
                c_base,
                baseline_stats=baseline_stats,
                winning_stats=baseline_stats,
                evaluations_used=evaluations_used,
                fell_back_to_baseline=True,
                rejected_for_parity=rejected_for_parity,
                bisect_probes_used=bisect_probes_used,
            )
        init_path, init_stats = init_eval
        if _accept_if_better(c_init, init_path, init_stats, baseline_stats, "s2_init_p"):
            best_choices = dict(c_init)
            best_stats = init_stats
        else:
            fell_back_from_init = True
            if _is_strictly_faster(init_stats, baseline_stats, alpha):
                _try_bisect_fast_seed(c_init)

    c_uniform_top: dict[str, int] = {
        gid: max(allowed_sets[gid]) if allowed_sets is not None else num_candidates[gid] - 1
        for gid in group_ids
    }
    if c_uniform_top != c_base and c_uniform_top != c_init and len(group_ids) >= 2:
        top_eval = _evaluate_path(c_uniform_top, "s2_top")
        if top_eval is not None:
            top_path, top_stats = top_eval
            if _accept_if_better(c_uniform_top, top_path, top_stats, best_stats, "s2_top_p"):
                best_choices = dict(c_uniform_top)
                best_stats = top_stats
            elif _is_strictly_faster(top_stats, best_stats, alpha):
                _try_bisect_fast_seed(c_uniform_top)

    c_uniform_base_prec: dict[str, int] = {
        gid: baseline_prec_indices.get(gid, 0) for gid in group_ids
    }
    bp_allowed = allowed_sets is None or all(
        c_uniform_base_prec[gid] in allowed_sets[gid] for gid in group_ids
    )
    if (
        len(group_ids) >= 2
        and bp_allowed
        and any(v != 0 for v in c_uniform_base_prec.values())
        and c_uniform_base_prec not in (c_base, c_init, c_uniform_top)
    ):
        bp_eval = _evaluate_path(c_uniform_base_prec, "s2_bprec")
        if bp_eval is not None:
            bp_path, bp_stats = bp_eval
            if _accept_if_better(c_uniform_base_prec, bp_path, bp_stats, best_stats, "s2_bprec_p"):
                best_choices = dict(c_uniform_base_prec)
                best_stats = bp_stats
            elif _is_strictly_faster(bp_stats, best_stats, alpha):
                _try_bisect_fast_seed(c_uniform_base_prec)

    for norm_seed in _normalize_extra_seeds(
        group_ids,
        num_candidates,
        extra_seeds,
        (c_base, c_init, c_uniform_top, c_uniform_base_prec),
    ):
        seed_eval = _evaluate_path(norm_seed, "s2_xseed")
        if seed_eval is None:
            break
        seed_path, seed_stats = seed_eval
        if _accept_if_better(norm_seed, seed_path, seed_stats, best_stats, "s2_xseed_p"):
            best_choices = dict(norm_seed)
            best_stats = seed_stats
        elif _is_strictly_faster(seed_stats, best_stats, alpha):
            _try_bisect_fast_seed(norm_seed)

    group_stats: dict[str, float] = {
        gid: float(stage1_result.relative_latency_shares.get(gid, 0.0))
        for gid in group_ids
    }
    profile_trace = (
        best_stats.profile_trace_opt
        if best_stats.profile_trace_opt is not None
        else baseline_stats.profile_trace_opt
    )
    ordered_groups = rank_groups_with_optional_profile(
        group_stats,
        profile_trace_opt=profile_trace,
        node_to_site_map=node_to_site_map,
    )
    resolved_pairs = _normalize_adjacent_pairs(
        adjacent_pairs, inferred_pairs, set(group_ids)
    )
    candidate_orders = {
        gid: (
            [
                idx
                for idx in _candidate_order(gid, num_candidates[gid], stage1_result.rankings)
                if idx in set(allowed_sets[gid])
            ]
            if allowed_sets is not None
            else _candidate_order(gid, num_candidates[gid], stage1_result.rankings)
        )
        for gid in group_ids
    }

    budget_exhausted = False
    while not budget_exhausted and evaluations_used < max_evaluations:
        improved = False
        for gid in ordered_groups:
            current_idx = best_choices[gid]
            for cand_idx in candidate_orders[gid]:
                if cand_idx == current_idx:
                    continue
                trial = dict(best_choices)
                trial[gid] = cand_idx
                result = _evaluate_path(trial, f"s2_cd_{gid}_{cand_idx}")
                if result is None:
                    budget_exhausted = True
                    break
                trial_path, trial_stats = result
                if _accept_if_better(trial, trial_path, trial_stats, best_stats, "s2_cd_p"):
                    best_choices = trial
                    best_stats = trial_stats
                    current_idx = cand_idx
                    improved = True
            if budget_exhausted:
                break

        if budget_exhausted or evaluations_used >= max_evaluations:
            break

        for group_a, group_b in resolved_pairs:
            cur_a = best_choices[group_a]
            cur_b = best_choices[group_b]
            for idx_a in candidate_orders[group_a]:
                if idx_a == cur_a:
                    continue
                for idx_b in candidate_orders[group_b]:
                    if idx_b == cur_b:
                        continue
                    trial = dict(best_choices)
                    trial[group_a] = idx_a
                    trial[group_b] = idx_b
                    result = _evaluate_path(trial, f"s2_ps_{group_a}_{group_b}")
                    if result is None:
                        budget_exhausted = True
                        break
                    trial_path, trial_stats = result
                    if _accept_if_better(trial, trial_path, trial_stats, best_stats, "s2_ps_p"):
                        best_choices = trial
                        best_stats = trial_stats
                        cur_a = idx_a
                        cur_b = idx_b
                        improved = True
                if budget_exhausted:
                    break
            if budget_exhausted:
                break

        if not improved:
            break

    fell_back_to_baseline = fell_back_from_init and best_choices == c_base
    if best_choices != c_base:
        floor_violated = (
            _violates_monotonicity_floor(best_stats, baseline_stats, alpha)
            or not _is_strictly_faster(best_stats, baseline_stats, alpha)
        )
        if not floor_violated:
            win_check_path = _materialize_to_path(best_choices, "s2_floor")
            try:
                floor_violated = not _passes_parity(win_check_path, best_choices)
            finally:
                workspace.remove_file(win_check_path)
        if floor_violated:
            best_choices = dict(c_base)
            best_stats = baseline_stats
            fell_back_to_baseline = True

    return _finalize(
        best_choices,
        baseline_stats=baseline_stats,
        winning_stats=best_stats,
        evaluations_used=evaluations_used,
        fell_back_to_baseline=fell_back_to_baseline,
        rejected_for_parity=rejected_for_parity,
        bisect_probes_used=bisect_probes_used,
    )


def resolve_whole_graph(
    ponnx_model: ModelProto,
    stage1_result: Stage1ScreeningResult,
    oracle: RuntimeOracle,
    input_feed: Any,
    *,
    base_weights: Mapping[str, Any] | None = None,
    max_evaluations: int = 20,
    adjacent_pairs: Sequence[tuple[str, str]] | None = None,
    alpha: float = 0.05,
    check_output_finite: bool = True,
    min_sqnr_db: float | None = None,
    min_cosine: float | None = None,
    extra_seeds: Sequence[Mapping[str, int]] | None = None,
    allowed_candidates_by_group: Mapping[str, Sequence[int]] | None = None,
    max_parity_bisect_probes: int = 24,
    base_dir: Path | str | None = None,
    disk_workspace: DiskBackedWorkspace | None = None,
    external_weight_store: ExternalWeightStore | None = None,
    output_path: Path | str | None = None,
    external_data_threshold_bytes: int = EXTERNAL_DATA_THRESHOLD_BYTES,
) -> Stage2ResolutionResult:
    """Run Stage-2 whole-graph coordinate descent, pair swaps, and monotonicity floor.

    Args:
        ponnx_model: Input ``.ponnx`` ``ModelProto`` with ``ChoiceSite`` nodes.
        stage1_result: Stage-1 screening result providing initial choices and rankings.
        oracle: Black-box :class:`RuntimeOracle` for end-to-end latency measurement.
        input_feed: Input tensor mapping or feed passed to ``oracle.benchmark``.
        base_weights: Optional external base weight tensors referenced by recipes.
        max_evaluations: Maximum number of whole-graph oracle evaluations (>= 1).
        adjacent_pairs: Optional explicit ``(group_a, group_b)`` pairs for joint
            boundary pair-swap search. When ``None``, adjacent pairs are inferred
            from dataflow edges between ``ChoiceSite`` nodes.
        alpha: Significance level in ``(0, 1)`` for :func:`compare_latencies`.
        base_dir: Optional directory resolving external ``.ponnx.data`` sidecars.
        disk_workspace: Optional shared :class:`DiskBackedWorkspace` for zero-copy
            candidate evaluation without retaining full weight buffers in RAM.
        external_weight_store: Optional :class:`ExternalWeightStore` bound to
            *disk_workspace*.
        output_path: Optional destination ``.onnx`` path for streaming the final
            self-contained winning model in disk-backed mode.
        external_data_threshold_bytes: Byte threshold for external-data spill.

    Returns:
        :class:`Stage2ResolutionResult` containing the winning choices, materialized
        standard ONNX model, baseline and winning latency stats, evaluation count,
        fallback flag, and :class:`PonnXLockfile`.
    """
    if isinstance(max_evaluations, bool) or not isinstance(max_evaluations, int) or max_evaluations < 1:
        raise ValueError(f"max_evaluations must be an integer >= 1, got {max_evaluations!r}")
    if (
        isinstance(max_parity_bisect_probes, bool)
        or not isinstance(max_parity_bisect_probes, int)
        or max_parity_bisect_probes < 0
    ):
        raise ValueError(
            f"max_parity_bisect_probes must be an integer >= 0, got {max_parity_bisect_probes!r}"
        )
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")

    resolved_base_dir = Path(base_dir) if base_dir is not None else None
    resolved_out_path = Path(output_path) if output_path is not None else None
    if disk_workspace is not None:
        ws_store = (
            external_weight_store
            if external_weight_store is not None
            else disk_workspace.create_weight_store(ponnx_model, base_weights=base_weights)
        )
        return _resolve_whole_graph_disk_backed(
            ponnx_model,
            stage1_result,
            oracle,
            input_feed,
            base_weights=base_weights,
            max_evaluations=max_evaluations,
            adjacent_pairs=adjacent_pairs,
            alpha=alpha,
            check_output_finite=check_output_finite,
            min_sqnr_db=min_sqnr_db,
            min_cosine=min_cosine,
            extra_seeds=extra_seeds,
            allowed_candidates_by_group=allowed_candidates_by_group,
            max_parity_bisect_probes=max_parity_bisect_probes,
            workspace=disk_workspace,
            weight_store=ws_store,
            output_path=resolved_out_path,
            external_data_threshold_bytes=external_data_threshold_bytes,
        )
    if model_has_external_tensors(ponnx_model):
        with DiskBackedWorkspace(base_dir=resolved_base_dir) as owned_ws:
            spilled = owned_ws.spill_inline_model(ponnx_model)
            owned_store = owned_ws.create_weight_store(spilled, base_weights=base_weights)
            return _resolve_whole_graph_disk_backed(
                spilled,
                stage1_result,
                oracle,
                input_feed,
                base_weights=base_weights,
                max_evaluations=max_evaluations,
                adjacent_pairs=adjacent_pairs,
                alpha=alpha,
                check_output_finite=check_output_finite,
                min_sqnr_db=min_sqnr_db,
                min_cosine=min_cosine,
                extra_seeds=extra_seeds,
                allowed_candidates_by_group=allowed_candidates_by_group,
                max_parity_bisect_probes=max_parity_bisect_probes,
                workspace=owned_ws,
                weight_store=owned_store,
                output_path=resolved_out_path,
                external_data_threshold_bytes=external_data_threshold_bytes,
            )

    working_ponnx = _prepare_working_ponnx(ponnx_model, base_weights)
    cached_recipe_table = read_weight_recipes(working_ponnx)
    cached_base_weights = (
        _extract_base_weights(working_ponnx.graph)
        if cached_recipe_table is not None and cached_recipe_table.recipes
        else None
    )
    group_ids, num_candidates, node_to_site_map, inferred_pairs = _inspect_ponnx_groups(
        working_ponnx.graph
    )

    if not group_ids:
        base_model, _ = materialize_onnx(
            working_ponnx,
            {},
            validate_input=False,
            check_model=True,
            recipe_table=cached_recipe_table,
            base_weights=cached_base_weights,
        )
        baseline_stats = oracle.benchmark(base_model, input_feed, enable_profiling=True)
        lockfile = PonnXLockfile(choices={}, measured_latency_ms=baseline_stats.p50_ms)
        return Stage2ResolutionResult(
            winning_choices={},
            winning_model=base_model,
            baseline_stats=baseline_stats,
            winning_stats=baseline_stats,
            evaluations_used=1,
            fell_back_to_baseline=False,
            lockfile=lockfile,
        )

    c_base: dict[str, int] = {gid: 0 for gid in group_ids}
    c_init: dict[str, int] = {}
    for gid in group_ids:
        choice = int(stage1_result.winner_choices.get(gid, 0))
        if choice < 0 or choice >= num_candidates[gid]:
            raise ValueError(
                f"Stage-1 winner choice {choice} out of range [0, {num_candidates[gid]}) "
                f"for group {gid!r}"
            )
        c_init[gid] = choice

    eval_cache: dict[tuple[tuple[str, int], ...], LatencyStats] = {}
    evaluations_used = 0
    rejected_for_parity = 0
    bisect_probes_used = 0
    bisect_probe_cache: dict[tuple[tuple[str, int], ...], bool] = {}
    parity_enabled = check_output_finite or min_sqnr_db is not None or min_cosine is not None
    oracle_providers = getattr(oracle, "providers", None)
    if oracle_providers is None:
        inner_oracle = getattr(oracle, "oracle", None)
        if inner_oracle is None:
            inner_oracle = getattr(oracle, "_oracle", None)
        if inner_oracle is not None:
            oracle_providers = getattr(inner_oracle, "providers", None)
    base_ref_outputs: list[np.ndarray] | None = None
    baseline_prec_indices = _extract_baseline_prec_indices(working_ponnx.graph)
    allowed_sets = _normalize_allowed_candidates(
        group_ids, num_candidates, allowed_candidates_by_group
    )

    def _materialize(choices: Mapping[str, int]) -> ModelProto:
        model, _ = materialize_onnx(
            working_ponnx,
            choices,
            validate_input=False,
            check_model=False,
            recipe_table=cached_recipe_table,
            base_weights=cached_base_weights,
        )
        return model

    def _check_parity_mem(model: ModelProto, choices: Mapping[str, int]) -> bool:
        if not parity_enabled or choices == c_base:
            return True
        cand_outputs = _run_ort_outputs(model, input_feed, providers=oracle_providers)
        if cand_outputs is None:
            return False
        if base_ref_outputs is None:
            if check_output_finite:
                for cand_arr in cand_outputs:
                    if np.issubdtype(cand_arr.dtype, np.floating) and not bool(
                        np.isfinite(cand_arr).all()
                    ):
                        return False
            if min_sqnr_db is not None or min_cosine is not None:
                return False
            return True
        return _outputs_pass_parity_gate(
            base_ref_outputs,
            cand_outputs,
            check_finite=check_output_finite,
            min_sqnr_db=min_sqnr_db,
            min_cosine=min_cosine,
        )

    def _passes_parity(model: ModelProto, choices: Mapping[str, int]) -> bool:
        nonlocal rejected_for_parity
        ok = _check_parity_mem(model, choices)
        if not ok:
            rejected_for_parity += 1
        return ok

    def _probe_parity_mem(choices: dict[str, int]) -> bool:
        return _check_parity_mem(_materialize(choices), choices)

    def _evaluate(
        choices: Mapping[str, int], *, enable_profiling: bool = False
    ) -> tuple[ModelProto | None, LatencyStats] | None:
        nonlocal evaluations_used
        key = tuple((gid, choices[gid]) for gid in group_ids)
        if key in eval_cache:
            return None, eval_cache[key]
        if evaluations_used >= max_evaluations:
            return None
        model = _materialize(choices)
        stats = oracle.benchmark(model, input_feed, enable_profiling=enable_profiling)
        evaluations_used += 1
        eval_cache[key] = stats
        return model, stats

    def _try_bisect_fast_seed(seed: Mapping[str, int]) -> None:
        nonlocal best_choices, best_model, best_stats, bisect_probes_used
        if not parity_enabled or base_ref_outputs is None:
            return
        remaining = max_parity_bisect_probes - bisect_probes_used
        if remaining <= 0:
            return
        cand, used = _find_parity_safe_fast_seed(
            seed,
            c_base,
            group_ids,
            _probe_parity_mem,
            max_probes=remaining,
            probe_cache=bisect_probe_cache,
        )
        bisect_probes_used += used
        if cand is None:
            return
        cand_key = tuple((gid, cand[gid]) for gid in group_ids)
        if cand_key in eval_cache:
            return
        safe_eval = _evaluate(cand)
        if safe_eval is None:
            return
        safe_model, safe_stats = safe_eval
        if _is_strictly_faster(safe_stats, best_stats, alpha):
            safe_model_mat = safe_model if safe_model is not None else _materialize(cand)
            if _passes_parity(safe_model_mat, cand):
                best_choices = dict(cand)
                best_model = safe_model_mat
                best_stats = safe_stats

    base_eval = _evaluate(c_base, enable_profiling=False)
    assert base_eval is not None  # max_evaluations >= 1 guarantees baseline runs
    base_model, baseline_stats = base_eval
    assert base_model is not None
    if parity_enabled:
        base_ref_outputs = _run_ort_outputs(base_model, input_feed, providers=oracle_providers)

    fell_back_from_init = False
    if c_init == c_base:
        best_choices = dict(c_base)
        best_model = base_model
        best_stats = baseline_stats
    else:
        init_eval = _evaluate(c_init, enable_profiling=False)
        if init_eval is None:
            _check_model_safe(base_model)
            lockfile = PonnXLockfile(
                choices=dict(c_base),
                measured_latency_ms=baseline_stats.p50_ms,
            )
            return Stage2ResolutionResult(
                winning_choices=dict(c_base),
                winning_model=base_model,
                baseline_stats=baseline_stats,
                winning_stats=baseline_stats,
                evaluations_used=evaluations_used,
                fell_back_to_baseline=True,
                lockfile=lockfile,
                rejected_for_parity=rejected_for_parity,
                bisect_probes_used=bisect_probes_used,
            )
        init_model, init_stats = init_eval
        init_model_mat = init_model if init_model is not None else _materialize(c_init)
        if _is_strictly_faster(init_stats, baseline_stats, alpha) and _passes_parity(
            init_model_mat, c_init
        ):
            best_choices = dict(c_init)
            best_model = init_model_mat
            best_stats = init_stats
        else:
            best_choices = dict(c_base)
            best_model = base_model
            best_stats = baseline_stats
            fell_back_from_init = True
            if _is_strictly_faster(init_stats, baseline_stats, alpha):
                _try_bisect_fast_seed(c_init)
    # Drop extra reference to base_model when best_model already moved on.
    del base_model

    # 1b. Evaluate uniform all-top-candidate seed so multi-group models can
    # eliminate internal boundary Cast round-trips in a single step.
    c_uniform_top: dict[str, int] = {
        gid: max(allowed_sets[gid]) if allowed_sets is not None else num_candidates[gid] - 1
        for gid in group_ids
    }
    if c_uniform_top != c_base and c_uniform_top != c_init and len(group_ids) >= 2:
        top_eval = _evaluate(c_uniform_top)
        if top_eval is not None:
            top_model, top_stats = top_eval
            if _is_strictly_faster(top_stats, best_stats, alpha):
                top_model_mat = top_model if top_model is not None else _materialize(c_uniform_top)
                if _passes_parity(top_model_mat, c_uniform_top):
                    best_choices = dict(c_uniform_top)
                    best_model = top_model_mat
                    best_stats = top_stats
                else:
                    _try_bisect_fast_seed(c_uniform_top)

    # 1c. Evaluate uniform baseline-precision seed (e.g. v1.1 all-base-FP16) so
    # structural precision alternatives can never starve or regress vs baseline precision.
    c_uniform_base_prec: dict[str, int] = {
        gid: baseline_prec_indices.get(gid, 0) for gid in group_ids
    }
    bp_allowed = allowed_sets is None or all(
        c_uniform_base_prec[gid] in allowed_sets[gid] for gid in group_ids
    )
    if (
        len(group_ids) >= 2
        and bp_allowed
        and any(v != 0 for v in c_uniform_base_prec.values())
        and c_uniform_base_prec not in (c_base, c_init, c_uniform_top)
    ):
        bp_eval = _evaluate(c_uniform_base_prec)
        if bp_eval is not None:
            bp_model, bp_stats = bp_eval
            if _is_strictly_faster(bp_stats, best_stats, alpha):
                bp_model_mat = (
                    bp_model if bp_model is not None else _materialize(c_uniform_base_prec)
                )
                if _passes_parity(bp_model_mat, c_uniform_base_prec):
                    best_choices = dict(c_uniform_base_prec)
                    best_model = bp_model_mat
                    best_stats = bp_stats
                else:
                    _try_bisect_fast_seed(c_uniform_base_prec)

    # 1d. Evaluate optional backend-specific boundary seeds (e.g. TRT Myelin).
    for norm_seed in _normalize_extra_seeds(
        group_ids,
        num_candidates,
        extra_seeds,
        (c_base, c_init, c_uniform_top, c_uniform_base_prec),
    ):
        seed_eval = _evaluate(norm_seed)
        if seed_eval is None:
            break
        seed_model, seed_stats = seed_eval
        if _is_strictly_faster(seed_stats, best_stats, alpha):
            seed_model_mat = seed_model if seed_model is not None else _materialize(norm_seed)
            if _passes_parity(seed_model_mat, norm_seed):
                best_choices = dict(norm_seed)
                best_model = seed_model_mat
                best_stats = seed_stats
            else:
                _try_bisect_fast_seed(norm_seed)

    group_stats: dict[str, float] = {
        gid: float(stage1_result.relative_latency_shares.get(gid, 0.0))
        for gid in group_ids
    }
    profile_trace = (
        best_stats.profile_trace_opt
        if best_stats.profile_trace_opt is not None
        else baseline_stats.profile_trace_opt
    )
    ordered_groups = rank_groups_with_optional_profile(
        group_stats,
        profile_trace_opt=profile_trace,
        node_to_site_map=node_to_site_map,
    )
    resolved_pairs = _normalize_adjacent_pairs(
        adjacent_pairs, inferred_pairs, set(group_ids)
    )
    candidate_orders = {
        gid: (
            [
                idx
                for idx in _candidate_order(gid, num_candidates[gid], stage1_result.rankings)
                if idx in set(allowed_sets[gid])
            ]
            if allowed_sets is not None
            else _candidate_order(gid, num_candidates[gid], stage1_result.rankings)
        )
        for gid in group_ids
    }

    budget_exhausted = False
    while not budget_exhausted and evaluations_used < max_evaluations:
        improved = False

        # 1. Budgeted coordinate descent over choice groups
        for gid in ordered_groups:
            current_idx = best_choices[gid]
            for cand_idx in candidate_orders[gid]:
                if cand_idx == current_idx:
                    continue
                trial = dict(best_choices)
                trial[gid] = cand_idx
                result = _evaluate(trial)
                if result is None:
                    budget_exhausted = True
                    break
                trial_model, trial_stats = result
                if _is_strictly_faster(trial_stats, best_stats, alpha):
                    trial_model_mat = trial_model if trial_model is not None else _materialize(trial)
                    if _passes_parity(trial_model_mat, trial):
                        best_choices = trial
                        best_model = trial_model_mat
                        best_stats = trial_stats
                        current_idx = cand_idx
                        improved = True
            if budget_exhausted:
                break

        if budget_exhausted or evaluations_used >= max_evaluations:
            break

        # 2. Adjacent-site pair-swap search to resolve boundary clashes
        for group_a, group_b in resolved_pairs:
            cur_a = best_choices[group_a]
            cur_b = best_choices[group_b]
            for idx_a in candidate_orders[group_a]:
                if idx_a == cur_a:
                    continue
                for idx_b in candidate_orders[group_b]:
                    if idx_b == cur_b:
                        continue
                    trial = dict(best_choices)
                    trial[group_a] = idx_a
                    trial[group_b] = idx_b
                    result = _evaluate(trial)
                    if result is None:
                        budget_exhausted = True
                        break
                    trial_model, trial_stats = result
                    if _is_strictly_faster(trial_stats, best_stats, alpha):
                        trial_model_mat = (
                            trial_model if trial_model is not None else _materialize(trial)
                        )
                        if _passes_parity(trial_model_mat, trial):
                            best_choices = trial
                            best_model = trial_model_mat
                            best_stats = trial_stats
                            cur_a = idx_a
                            cur_b = idx_b
                            improved = True
                if budget_exhausted:
                    break
            if budget_exhausted:
                break

        if not improved:
            break

    # 3. Hard monotonicity & parity floor: emit c_star only if L(c_star) <= L(c_base)
    # and the selected graph satisfies the active parity gate.
    fell_back_to_baseline = fell_back_from_init and best_choices == c_base
    if best_choices != c_base and (
        _violates_monotonicity_floor(best_stats, baseline_stats, alpha)
        or not _is_strictly_faster(best_stats, baseline_stats, alpha)
        or not _passes_parity(best_model, best_choices)
    ):
        best_choices = dict(c_base)
        best_model = _materialize(c_base)
        best_stats = baseline_stats
        fell_back_to_baseline = True

    _check_model_safe(best_model)

    lockfile = PonnXLockfile(
        choices=dict(best_choices),
        measured_latency_ms=best_stats.p50_ms,
    )
    return Stage2ResolutionResult(
        winning_choices=dict(best_choices),
        winning_model=best_model,
        baseline_stats=baseline_stats,
        winning_stats=best_stats,
        evaluations_used=evaluations_used,
        fell_back_to_baseline=fell_back_to_baseline,
        lockfile=lockfile,
        rejected_for_parity=rejected_for_parity,
        bisect_probes_used=bisect_probes_used,
    )
