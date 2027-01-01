# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Stage-2 whole-graph boundary-aware coordinate descent, pair-swap search & monotonicity floor."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import copy
from dataclasses import dataclass, field, replace
import json
import math
from pathlib import Path
import tempfile
import time
from typing import Any
import warnings

import numpy as np
import onnx
from onnx import GraphProto, ModelProto

from markat.benchmark.oracle import (
    LatencyStats,
    RuntimeOracle,
    _inline_external_data_for_openvino,
    _is_ep_execution_error,
    compare_latencies,
    compute_latency_stats,
    iter_oracle_chain,
    unwrap_oracle,
)
from markat.benchmark.profiler_attribution import (
    CostVec,
    rank_groups_with_optional_profile,
)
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
    winning_site_overrides: dict[str, int] = field(default_factory=dict)
    dropped_trials: int = 0
    dropped_trial_reasons: list[str] = field(default_factory=list)


_unwrap_inner_oracle = unwrap_oracle


def _oracle_supports_profiling(oracle: Any) -> bool:
    from markat.benchmark.oracle import JaxXlaOracle, OrtEpOracle, TrtexecOracle

    live = unwrap_oracle(oracle)
    if bool(getattr(live, "supports_profiling", False)):
        return True
    return isinstance(live, (OrtEpOracle, TrtexecOracle, JaxXlaOracle))


def _collect_profile_trace_discarding_latency(
    oracle: Any,
    target: Any,
    input_feed: Any,
) -> Any | None:
    """Take one dedicated profiling call on the live oracle without biasing timings."""
    if not _oracle_supports_profiling(oracle):
        return None
    live = unwrap_oracle(oracle)
    prof_stats = live.benchmark(
        target,
        input_feed,
        warmup_iters=0,
        timed_iters=1,
        enable_profiling=True,
    )
    return prof_stats.profile_trace_opt


def _provider_name(entry: Any) -> str:
    if isinstance(entry, (tuple, list)) and entry:
        return str(entry[0])
    return str(entry)


def _call_oracle_benchmark(
    oracle: RuntimeOracle,
    target: Any,
    input_feed: Any,
    *,
    warmup_iters: int | None = None,
    timed_iters: int | None = None,
    enable_profiling: bool = False,
) -> LatencyStats:
    kwargs: dict[str, Any] = {"enable_profiling": enable_profiling}
    if warmup_iters is not None:
        kwargs["warmup_iters"] = warmup_iters
    if timed_iters is not None:
        kwargs["timed_iters"] = timed_iters
    return oracle.benchmark(target, input_feed, **kwargs)


def _resolve_oracle_providers(oracle: Any) -> Sequence[Any] | None:
    """Resolve target providers across ``iter_oracle_chain``; fail closed if ambiguous."""
    from markat.benchmark.oracle import MockRuntimeOracle, RemoteHilOracle, TrtexecOracle
    from markat.resolve.cache import CachedRuntimeOracle

    chain = iter_oracle_chain(oracle)
    inner = chain[-1]
    for obj in reversed(chain):
        providers = getattr(obj, "providers", None)
        if providers is not None:
            return providers
    if callable(getattr(inner, "run_outputs", None)):
        return None
    for obj in chain:
        if isinstance(obj, CachedRuntimeOracle):
            fp_ep = str(obj.fingerprint.ep_name).strip()
            if fp_ep and fp_ep != "CPUExecutionProvider":
                raise RuntimeError(
                    f"CachedRuntimeOracle fingerprint targets non-CPU EP {fp_ep!r} "
                    f"with wrapped {type(inner).__name__} lacking both 'run_outputs' and 'providers'; "
                    "refusing to fall back to CPUExecutionProvider."
                )
        ep_attr = getattr(obj, "ep_name", None)
        if isinstance(ep_attr, str) and ep_attr.strip() and ep_attr.strip() != "CPUExecutionProvider":
            raise RuntimeError(
                f"Oracle {type(obj).__name__} targets non-CPU EP {ep_attr!r} but lacks both "
                "'run_outputs' and 'providers'; refusing to fall back to CPUExecutionProvider."
            )
        backend_attr = getattr(obj, "backend", None)
        if isinstance(backend_attr, str) and backend_attr.strip().lower() not in (
            "",
            "cpu",
            "cpu_mlas",
            "mlas",
            "cpuexecutionprovider",
        ):
            raise RuntimeError(
                f"Oracle {type(obj).__name__} targets non-CPU backend {backend_attr!r} but lacks "
                "both 'run_outputs' and 'providers'; refusing to fall back to CPUExecutionProvider."
            )
    # Only explicitly CPU-bound ORT oracles (or test/mock CPU oracles) may default to CPU EP.
    if isinstance(inner, (TrtexecOracle, RemoteHilOracle)):
        raise RuntimeError(
            f"Oracle {type(inner).__name__} is not a CPU ORT oracle and lacks both "
            "'run_outputs' and 'providers'; refusing to fall back to CPUExecutionProvider."
        )
    if isinstance(inner, MockRuntimeOracle):
        return ["CPUExecutionProvider"]
    for obj in reversed(chain):
        ep_attr = getattr(obj, "ep_name", None)
        if isinstance(ep_attr, str) and ep_attr.strip() == "CPUExecutionProvider":
            return ["CPUExecutionProvider"]
        backend_attr = getattr(obj, "backend", None)
        if isinstance(backend_attr, str) and backend_attr.strip().lower() in (
            "cpu",
            "cpu_mlas",
            "mlas",
            "cpuexecutionprovider",
        ):
            return ["CPUExecutionProvider"]
    raise RuntimeError(
        f"Oracle {type(inner).__name__} is not explicitly a CPU ORT oracle and lacks both "
        "'run_outputs' and 'providers'; refusing to fall back to CPUExecutionProvider."
    )


_HEAVY_COMPUTE_OPS: frozenset[str] = frozenset(
    {
        "Conv",
        "ConvTranspose",
        "MatMul",
        "MatMulInteger",
        "QLinearConv",
        "QLinearMatMul",
        "ConvInteger",
        "Gemm",
        "Attention",
        "MultiHeadAttention",
        "LayerNormalization",
        "SimplifiedLayerNormalization",
        "BatchNormalization",
        "InstanceNormalization",
        "GroupNormalization",
        "Softmax",
        "ReduceMean",
        "ReduceSum",
    }
)


def _tensor_proto_byte_count(init: Any) -> int:
    if init.raw_data:
        return len(init.raw_data)
    if init.data_location == onnx.TensorProto.EXTERNAL:
        for entry in init.external_data:
            if entry.key == "length" and entry.value:
                try:
                    parsed_len = int(entry.value)
                    if parsed_len >= 0:
                        return parsed_len
                except ValueError:
                    break
        elem_bytes_map = {
            onnx.TensorProto.FLOAT: 4,
            onnx.TensorProto.FLOAT16: 2,
            onnx.TensorProto.BFLOAT16: 2,
            onnx.TensorProto.DOUBLE: 8,
            onnx.TensorProto.INT8: 1,
            onnx.TensorProto.UINT8: 1,
            onnx.TensorProto.INT16: 2,
            onnx.TensorProto.UINT16: 2,
            onnx.TensorProto.INT32: 4,
            onnx.TensorProto.UINT32: 4,
            onnx.TensorProto.INT64: 8,
            onnx.TensorProto.UINT64: 8,
            onnx.TensorProto.BOOL: 1,
            onnx.TensorProto.COMPLEX64: 8,
            onnx.TensorProto.COMPLEX128: 16,
        }
        elem_bytes = elem_bytes_map.get(int(init.data_type), 0)
        if elem_bytes > 0:
            numel = 1
            for d in init.dims:
                if int(d) > 0:
                    numel *= int(d)
                else:
                    numel = 0
                    break
            return numel * elem_bytes
    return int(init.ByteSize())


def _build_group_cost_vecs(
    group_ids: Sequence[str],
    stage1_result: Stage1ScreeningResult,
    graph: GraphProto,
    selected_choices: Mapping[str, int] | None = None,
    site_overrides: Mapping[str, int] | None = None,
) -> dict[str, dict[str, Any]]:
    """Build real 5-axis ``CostVec`` features per choice group for gray-box attribution.

    Uses consistent millisecond units in both ``group_stats[gid]["latency_ms"]``
    and ``CostVec.latency_ms`` (never dimensionless ``relative_latency_shares``),
    distinct non-collinear ``compute`` vs ``launch_overhead`` features, and
    extracts structure from ``selected_choices`` + ``site_overrides`` (matching
    the choice vector that produced ``profile_trace``).
    """
    compute_counts: dict[str, int] = {gid: 0 for gid in group_ids}
    node_counts: dict[str, int] = {gid: 0 for gid in group_ids}
    cast_counts: dict[str, int] = {gid: 0 for gid in group_ids}
    init_bytes: dict[str, int] = {gid: 0 for gid in group_ids}
    choice_map = (
        selected_choices if selected_choices is not None else stage1_result.winner_choices
    )
    overrides = site_overrides or {}
    for node in graph.node:
        if node.op_type != CHOICE_SITE_OP or node.domain != PONNX_DOMAIN:
            continue
        gid = next(
            (a.s.decode("utf-8") for a in node.attribute if a.name == "choice_group_id"),
            "",
        )
        if gid not in node_counts:
            continue
        sid = next(
            (a.s.decode("utf-8") for a in node.attribute if a.name == "site_id"),
            "",
        )
        cands_attr = next((a for a in node.attribute if a.name == "candidates"), None)
        if cands_attr is None or not cands_attr.graphs:
            continue
        sel = int(overrides[sid]) if sid in overrides else int(choice_map.get(gid, 0))
        sel = max(0, min(sel, len(cands_attr.graphs) - 1))
        g = cands_attr.graphs[sel]
        node_counts[gid] += len(g.node)
        compute_counts[gid] += sum(1 for n in g.node if n.op_type in _HEAVY_COMPUTE_OPS)
        cast_counts[gid] += sum(1 for n in g.node if n.op_type == "Cast")
        for init in g.initializer:
            init_bytes[gid] += _tensor_proto_byte_count(init)

    group_stats: dict[str, dict[str, Any]] = {}
    for gid in group_ids:
        cand_stats_map = stage1_result.candidate_stats.get(gid, {})
        sel_idx = int(choice_map.get(gid, 0))
        lat_ms = float(cand_stats_map[sel_idx].p50_ms) if sel_idx in cand_stats_map else 0.0
        vec = CostVec(
            compute=float(compute_counts[gid]),
            memory_bytes=float(init_bytes[gid]),
            latency_ms=lat_ms,
            launch_overhead=float(node_counts[gid]),
            fusion_penalty=float(cast_counts[gid]),
        )
        group_stats[gid] = {"latency_ms": lat_ms, "cost_vec": vec}
    return group_stats


def _paired_interleaved_accept(
    oracle: RuntimeOracle,
    base_target: Any,
    cand_target: Any,
    input_feed: Any,
    *,
    pairs: int = 3,
    warmup_iters: int | None = None,
    timed_iters: int | None = None,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[bool, LatencyStats, LatencyStats]:
    """Run interleaved ``(base, cand)`` / ``(cand, base)`` pairs to defeat drift.

    Unwraps caching wrappers (e.g. ``CachedRuntimeOracle``) so every interleaved
    pair executes a fresh uncached measurement. Returns ``(accepted, base_stats, cand_stats)``.
    Accepts strictly only when the paired median difference ``(cand - base) < 0``,
    aggregate ``p50`` is lower, and Welch's t-test confirms significance at *alpha*.
    """
    live_oracle = unwrap_oracle(oracle)
    base_samples: list[float] = []
    cand_samples: list[float] = []
    pair_diffs: list[float] = []
    pair_timed: int | None = max(1, int(timed_iters)) if timed_iters is not None else None

    for idx in range(max(1, pairs)):
        if idx % 2 == 0:
            b_s = _call_oracle_benchmark(
                live_oracle, base_target, input_feed,
                warmup_iters=warmup_iters, timed_iters=pair_timed, enable_profiling=False,
            )
            c_s = _call_oracle_benchmark(
                live_oracle, cand_target, input_feed,
                warmup_iters=warmup_iters, timed_iters=pair_timed, enable_profiling=False,
            )
        else:
            c_s = _call_oracle_benchmark(
                live_oracle, cand_target, input_feed,
                warmup_iters=warmup_iters, timed_iters=pair_timed, enable_profiling=False,
            )
            b_s = _call_oracle_benchmark(
                live_oracle, base_target, input_feed,
                warmup_iters=warmup_iters, timed_iters=pair_timed, enable_profiling=False,
            )
        pair_diffs.append(float(c_s.p50_ms - b_s.p50_ms))
        base_samples.extend(b_s.samples_ms if b_s.samples_ms else (float(b_s.p50_ms),))
        cand_samples.extend(c_s.samples_ms if c_s.samples_ms else (float(c_s.p50_ms),))

    base_stats = compute_latency_stats(base_samples, alpha=alpha, seed=seed)
    cand_stats = compute_latency_stats(cand_samples, alpha=alpha, seed=seed)
    median_diff = float(np.median(pair_diffs))
    accepted = (
        median_diff < 0.0
        and cand_stats.p50_ms < base_stats.p50_ms
        and bool(compare_latencies(base_stats, cand_stats, alpha=alpha, seed=seed).is_faster)
    )
    return accepted, base_stats, cand_stats


def _run_ort_outputs(
    model: ModelProto | Path | str,
    input_feed: Any,
    providers: Sequence[Any] | None = None,
    *,
    external_data_threshold_bytes: int = EXTERNAL_DATA_THRESHOLD_BYTES,
    session_config_entries: Mapping[str, str] | None = None,
    session_options: Any | None = None,
    is_baseline: bool = False,
) -> list[np.ndarray] | None:
    """Execute *model* once on the EXACT target ORT EP and return outputs, or ``None``.

    Never falls back to ``CPUExecutionProvider`` for a non-CPU target EP.
    Raises ``RuntimeError`` for EP/session initialization failures on non-CPU EPs
    so infrastructure faults are never disguised as candidate parity rejections.
    """
    if not isinstance(input_feed, Mapping) or not input_feed:
        if is_baseline:
            raise RuntimeError("Baseline parity execution requires a non-empty mapping input_feed.")
        return None
    eps = (
        list(providers)
        if providers and not isinstance(providers, str)
        else ["CPUExecutionProvider"]
    )
    primary_ep = _provider_name(eps[0])
    strict_eps = [eps[0]] if primary_ep != "CPUExecutionProvider" else eps
    if primary_ep == "OpenVINOExecutionProvider":
        from markat.backends.probe import maybe_add_openvino_win_libs

        maybe_add_openvino_win_libs([primary_ep])
    try:
        import onnxruntime as ort
    except Exception as exc:
        if primary_ep != "CPUExecutionProvider" or is_baseline:
            raise RuntimeError(f"onnxruntime unavailable for parity check on {primary_ep!r}: {exc}") from exc
        return None

    def _exec_session(source: str | bytes) -> list[np.ndarray] | None:
        from markat.benchmark.runner import _KNOWN_SESSION_CONFIG_KEYS

        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if (
            session_options is not None
            and hasattr(session_options, "get_session_config_entry")
            and hasattr(so, "add_session_config_entry")
        ):
            for cfg_key in _KNOWN_SESSION_CONFIG_KEYS:
                try:
                    cfg_val = session_options.get_session_config_entry(cfg_key)
                except (RuntimeError, KeyError, AttributeError, ValueError):
                    continue
                if cfg_val is not None and str(cfg_val) != "":
                    so.add_session_config_entry(cfg_key, str(cfg_val))
        if session_config_entries and hasattr(so, "add_session_config_entry"):
            for cfg_key, cfg_val in session_config_entries.items():
                so.add_session_config_entry(str(cfg_key), str(cfg_val))
        if primary_ep != "CPUExecutionProvider" and hasattr(so, "add_session_config_entry"):
            so.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
        ov_cleanup: list[Path] = []
        sess: Any = None
        try:
            try:
                source = _inline_external_data_for_openvino(
                    source, primary_ep, cleanup_paths=ov_cleanup
                )
                if primary_ep == "TensorrtExecutionProvider":
                    from markat.resolve.trt import adjust_trt_providers_for_model

                    run_eps = adjust_trt_providers_for_model(strict_eps, model)
                else:
                    run_eps = strict_eps
                sess = ort.InferenceSession(source, sess_options=so, providers=run_eps)
            except Exception as exc:
                if primary_ep != "CPUExecutionProvider" or is_baseline:
                    raise RuntimeError(
                        f"Failed to create InferenceSession on EP {primary_ep!r}: {exc}"
                    ) from exc
                return None
            active = [str(p) for p in sess.get_providers()]
            if not active or active[0] != primary_ep:
                if primary_ep != "CPUExecutionProvider" or is_baseline:
                    raise RuntimeError(
                        f"Requested target EP {primary_ep!r} is not active first (active: {active})"
                    )
                return None
            feed = {
                vi.name: np.asarray(input_feed[vi.name])
                for vi in sess.get_inputs()
                if vi.name in input_feed
            }
            if len(feed) != len(sess.get_inputs()):
                if is_baseline:
                    raise RuntimeError(
                        f"Baseline parity input mismatch: got {sorted(feed)}, "
                        f"expected {[vi.name for vi in sess.get_inputs()]}"
                    )
                return None
            try:
                return [np.asarray(out) for out in sess.run(None, feed)]
            except Exception as exc:
                if is_baseline:
                    raise RuntimeError(
                        f"Baseline model failed to execute on EP {primary_ep!r}: {exc}"
                    ) from exc
                return None
        finally:
            sess = None
            for tmp_ov in ov_cleanup:
                tmp_ov.unlink(missing_ok=True)

    if isinstance(model, (Path, str)):
        return _exec_session(str(model))

    use_external = estimate_proto_bytes(model) >= external_data_threshold_bytes
    if use_external:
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
            return _exec_session(str(tmp_onnx))

    model_bytes = model.SerializeToString()
    return _exec_session(model_bytes)


def _run_parity_outputs(
    model: ModelProto | Path | str,
    input_feed: Any,
    providers: Sequence[Any] | None = None,
    *,
    external_data_threshold_bytes: int | None = None,
    oracle: Any | None = None,
    is_baseline: bool = False,
) -> list[np.ndarray] | None:
    """Dispatch parity execution to native ``oracle.run_outputs`` when available, else strict ORT."""
    inner = unwrap_oracle(oracle) if oracle is not None else None
    run_outputs_fn = getattr(inner, "run_outputs", None) if inner is not None else None
    if callable(run_outputs_fn):
        try:
            outputs = run_outputs_fn(model, input_feed)
        except Exception as exc:
            if is_baseline:
                raise RuntimeError(f"Baseline model failed in oracle.run_outputs: {exc}") from exc
            return None
        return [np.asarray(out) for out in outputs]
    cfg_entries: dict[str, str] | None = None
    sess_opts: Any | None = None
    if oracle is not None:
        from markat.benchmark.runner import _extract_session_config_entries

        merged_cfg = _extract_session_config_entries(oracle)
        if merged_cfg:
            cfg_entries = merged_cfg
        for layer in reversed(iter_oracle_chain(oracle)):
            cand_so = getattr(layer, "session_options", None)
            if cand_so is not None:
                sess_opts = cand_so
    ort_kwargs: dict[str, Any] = {
        "providers": providers,
        "is_baseline": is_baseline,
    }
    if external_data_threshold_bytes is not None:
        ort_kwargs["external_data_threshold_bytes"] = external_data_threshold_bytes
    if cfg_entries is not None:
        ort_kwargs["session_config_entries"] = cfg_entries
    if sess_opts is not None:
        ort_kwargs["session_options"] = sess_opts
    return _run_ort_outputs(model, input_feed, **ort_kwargs)


def _outputs_pass_parity_gate(
    ref_outputs: Sequence[np.ndarray],
    cand_outputs: Sequence[np.ndarray],
    *,
    check_finite: bool = True,
    min_sqnr_db: float | None = None,
    min_cosine: float | None = None,
) -> bool:
    """Return ``True`` iff *cand_outputs* satisfy finiteness, dtype/exact checks, and floors."""
    if len(ref_outputs) != len(cand_outputs):
        return False
    for ref_arr, cand_arr in zip(ref_outputs, cand_outputs):
        ref_is_float = bool(np.issubdtype(ref_arr.dtype, np.floating))
        cand_is_float = bool(np.issubdtype(cand_arr.dtype, np.floating))
        if ref_is_float != cand_is_float:
            return False
        if not ref_is_float:
            if ref_arr.dtype != cand_arr.dtype or ref_arr.shape != cand_arr.shape:
                return False
            if not bool(np.array_equal(ref_arr, cand_arr)):
                return False
            continue
        if check_finite:
            if not bool(np.isfinite(ref_arr).all()) or not bool(np.isfinite(cand_arr).all()):
                return False
        if min_sqnr_db is None and min_cosine is None:
            continue
        r = ref_arr.astype(np.float64, copy=False).reshape(-1)
        g = cand_arr.astype(np.float64, copy=False).reshape(-1)
        if r.size != g.size:
            return False
        if not bool(np.isfinite(r).all()) or not bool(np.isfinite(g).all()):
            return False
        ref_norm = float(np.linalg.norm(r))
        diff_norm = float(np.linalg.norm(r - g))
        if min_sqnr_db is not None and diff_norm > 0.0:
            sqnr = 0.0 if ref_norm == 0.0 else float(20.0 * np.log10(ref_norm / diff_norm))
            if not math.isfinite(sqnr) or sqnr < min_sqnr_db:
                return False
        if min_cosine is not None:
            cand_norm = float(np.linalg.norm(g))
            if ref_norm > 0.0 and cand_norm > 0.0:
                cosine = float(np.dot(r, g) / (ref_norm * cand_norm))
                if not math.isfinite(cosine) or cosine < min_cosine:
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


def _extract_group_precision_map(graph: GraphProto) -> dict[str, dict[int, str]]:
    """Return ``{group_id: {candidate_idx: precision_tag}}`` from ChoiceSite metadata."""
    out: dict[str, dict[int, str]] = {}
    for node in graph.node:
        if node.op_type != CHOICE_SITE_OP or node.domain != PONNX_DOMAIN:
            continue
        group_id = next(
            (attr.s.decode("utf-8") for attr in node.attribute if attr.name == "choice_group_id"),
            "",
        )
        if not group_id or group_id in out:
            continue
        meta_attr = next(
            (attr for attr in node.attribute if attr.name == "candidate_meta_json"),
            None,
        )
        if meta_attr is None:
            continue
        g_map: dict[int, str] = {}
        for idx, raw_meta in enumerate(meta_attr.strings):
            try:
                parsed = json.loads(raw_meta.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                continue
            if isinstance(parsed, dict) and isinstance(parsed.get("precision"), str):
                g_map[idx] = parsed["precision"]
        if g_map:
            out[group_id] = g_map
    return out


def _build_fp16_bisect_fallback(
    seed: Mapping[str, int],
    c_base: Mapping[str, int],
    group_ids: Sequence[str],
    group_prec_map: Mapping[str, Mapping[int, str]],
    allowed_candidates_by_group: Mapping[str, Sequence[int]] | None,
) -> dict[str, int] | None:
    """When *seed* contains ``int8_static_qdq``, build an allowed FP16 fallback map."""
    has_int8_qdq = any(
        group_prec_map.get(gid, {}).get(int(seed.get(gid, 0))) == "int8_static_qdq"
        for gid in group_ids
    )
    if not has_int8_qdq:
        return None
    fallback: dict[str, int] = dict(c_base)
    changed_from_base = False
    differs_from_seed = False
    for gid in group_ids:
        seed_idx = int(seed.get(gid, 0))
        seed_prec = group_prec_map.get(gid, {}).get(seed_idx)
        if seed_prec != "int8_static_qdq":
            fallback[gid] = seed_idx
            if fallback[gid] != int(c_base[gid]):
                changed_from_base = True
            continue
        allowed_set = (
            {int(i) for i in allowed_candidates_by_group[gid]}
            if allowed_candidates_by_group is not None and gid in allowed_candidates_by_group
            else None
        )
        fp16_idx = next(
            (
                idx
                for idx, prec in sorted(group_prec_map.get(gid, {}).items())
                if prec == "fp16" and (allowed_set is None or idx in allowed_set)
            ),
            None,
        )
        if fp16_idx is not None:
            fallback[gid] = fp16_idx
        if fallback[gid] != int(c_base[gid]):
            changed_from_base = True
        if fallback[gid] != seed_idx:
            differs_from_seed = True
    if not changed_from_base or not differs_from_seed:
        return None
    return fallback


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


def _inspect_group_sites(graph: GraphProto) -> tuple[dict[str, list[str]], dict[str, str]]:
    """Return ``(sites_by_group, site_to_group)`` preserving graph order."""
    sites_by_group: dict[str, list[str]] = {}
    site_to_group: dict[str, str] = {}
    for node in graph.node:
        if node.op_type == CHOICE_SITE_OP and node.domain == PONNX_DOMAIN:
            group_id = next(
                (attr.s.decode("utf-8") for attr in node.attribute if attr.name == "choice_group_id"),
                "",
            )
            site_id = next(
                (attr.s.decode("utf-8") for attr in node.attribute if attr.name == "site_id"),
                "",
            )
            if group_id and site_id:
                sites_by_group.setdefault(group_id, []).append(site_id)
                site_to_group[site_id] = group_id
    return sites_by_group, site_to_group


def _canonical_site_overrides(
    choices: Mapping[str, int],
    site_overrides: Mapping[str, int] | None,
    site_to_group: Mapping[str, str],
) -> dict[str, int]:
    """Return only site overrides that differ from their group's decision."""
    if not site_overrides:
        return {}
    clean: dict[str, int] = {}
    for sid, cand_idx in site_overrides.items():
        gid = site_to_group.get(sid)
        if gid is None:
            continue
        if int(cand_idx) != int(choices.get(gid, 0)):
            clean[sid] = int(cand_idx)
    return clean


def _config_key(
    group_ids: Sequence[str],
    choices: Mapping[str, int],
    site_overrides: Mapping[str, int] | None = None,
) -> tuple[tuple[tuple[str, int], ...], tuple[tuple[str, int], ...]]:
    """Build a canonical hashable cache key for ``(choices, site_overrides)``."""
    c_key = tuple((gid, int(choices[gid])) for gid in group_ids)
    o_key = tuple(sorted((str(k), int(v)) for k, v in (site_overrides or {}).items()))
    return (c_key, o_key)


def _materialize_arg(
    choices: Mapping[str, int],
    site_overrides: Mapping[str, int] | None = None,
) -> PonnXLockfile | Mapping[str, int]:
    """Pass a lockfile when site overrides are present, or plain choices otherwise."""
    if site_overrides:
        return PonnXLockfile(choices=dict(choices), site_overrides=dict(site_overrides))
    return choices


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


def _find_parity_safe_fast_seed_with_site_overrides(
    seed: Mapping[str, int],
    c_base: Mapping[str, int],
    group_ids: Sequence[str],
    sites_by_group: Mapping[str, Sequence[str]],
    probe_parity: Callable[[dict[str, int], dict[str, int]], bool],
    *,
    max_probes: int,
    probe_cache: dict[tuple[tuple[tuple[str, int], ...], tuple[tuple[str, int], ...]], bool]
    | None = None,
) -> tuple[dict[str, int] | None, dict[str, int], int]:
    """Isolate parity-breaking outlier groups and sites via binary-split bisection.

    Precondition: *c_base* passes parity while *seed* fails parity. First runs
    group-level binary splitting when multiple groups differ from *c_base*.
    For any failing group containing ``>= 2`` ``ChoiceSite`` nodes (including
    when only a single repeated-block group is active), drills down over the
    group's individual ``site_id``s using binary splitting, keeping safe sites
    at *seed* and reverting only failing sites via ``site_overrides``.

    Strictly respects *max_probes*. Returns ``(choices_or_none, site_overrides, probes_used)``.
    """
    if max_probes <= 0:
        return None, {}, 0
    active_groups = [
        gid for gid in group_ids if int(seed.get(gid, 0)) != int(c_base[gid])
    ]
    if not active_groups:
        return None, {}, 0
    if len(active_groups) == 1 and len(sites_by_group.get(active_groups[0], ())) < 2:
        return None, {}, 0

    cache: dict[tuple[tuple[tuple[str, int], ...], tuple[tuple[str, int], ...]], bool] = (
        probe_cache if probe_cache is not None else {}
    )
    base_choices = {gid: int(c_base[gid]) for gid in group_ids}
    seed_choices = {gid: int(seed.get(gid, 0)) for gid in group_ids}
    cache[_config_key(group_ids, base_choices)] = True
    cache[_config_key(group_ids, seed_choices)] = False

    probes_used = 0
    budget_hit = False
    safe_groups: set[str] = set()
    safe_sites_by_group: dict[str, set[str]] = {}
    failing_groups: list[str] = []

    def _build_config(
        groups_subset: set[str],
        extra_site_group: str | None = None,
        extra_safe_sites: set[str] | None = None,
    ) -> tuple[dict[str, int], dict[str, int]]:
        cand_choices = {gid: int(c_base[gid]) for gid in group_ids}
        cand_overrides: dict[str, int] = {}
        for gid in groups_subset:
            cand_choices[gid] = int(seed[gid])
        for gid, kept_sites in safe_sites_by_group.items():
            if not kept_sites:
                continue
            group_sites = sites_by_group.get(gid, ())
            cand_choices[gid] = int(seed[gid])
            for sid in group_sites:
                if sid not in kept_sites:
                    cand_overrides[sid] = int(c_base[gid])
        if extra_site_group is not None and extra_safe_sites:
            group_sites = sites_by_group.get(extra_site_group, ())
            cand_choices[extra_site_group] = int(seed[extra_site_group])
            for sid in group_sites:
                if sid not in extra_safe_sites:
                    cand_overrides[sid] = int(c_base[extra_site_group])
        return cand_choices, cand_overrides

    def _probe_config(
        cand_choices: dict[str, int],
        cand_overrides: dict[str, int],
    ) -> bool | None:
        nonlocal probes_used, budget_hit
        key = _config_key(group_ids, cand_choices, cand_overrides)
        if key in cache:
            return cache[key]
        if probes_used >= max_probes:
            budget_hit = True
            return None
        probes_used += 1
        ok = bool(probe_parity(cand_choices, cand_overrides))
        cache[key] = ok
        return ok

    def _isolate_groups(suspects: list[str], known_fails: bool) -> None:
        nonlocal budget_hit
        if budget_hit or not suspects:
            return
        if not known_fails:
            cand_c, cand_o = _build_config(safe_groups | set(suspects))
            ok = _probe_config(cand_c, cand_o)
            if ok is None:
                return
            if ok:
                safe_groups.update(suspects)
                return
        if len(suspects) == 1:
            failing_groups.append(suspects[0])
            return
        mid = len(suspects) // 2
        left = suspects[:mid]
        right = suspects[mid:]
        cand_c, cand_o = _build_config(safe_groups | set(left))
        ok_left = _probe_config(cand_c, cand_o)
        if ok_left is None:
            return
        if ok_left:
            safe_groups.update(left)
            _isolate_groups(right, known_fails=True)
        else:
            _isolate_groups(left, known_fails=True)
            _isolate_groups(right, known_fails=False)

    if len(active_groups) == 1:
        failing_groups.append(active_groups[0])
    else:
        _isolate_groups(active_groups, known_fails=True)

    for gid in failing_groups:
        if budget_hit or probes_used >= max_probes:
            break
        group_sites = list(sites_by_group.get(gid, ()))
        if len(group_sites) < 2:
            continue
        local_safe: set[str] = set()

        def _isolate_sites(
            suspects: list[str],
            known_fails: bool,
            _gid: str = gid,
            _local_safe: set[str] = local_safe,
        ) -> None:
            nonlocal budget_hit
            if budget_hit or not suspects:
                return
            if not known_fails:
                cand_c, cand_o = _build_config(
                    safe_groups, _gid, _local_safe | set(suspects)
                )
                ok = _probe_config(cand_c, cand_o)
                if ok is None:
                    return
                if ok:
                    _local_safe.update(suspects)
                    return
            if len(suspects) == 1:
                return
            mid = len(suspects) // 2
            left = suspects[:mid]
            right = suspects[mid:]
            cand_c, cand_o = _build_config(
                safe_groups, _gid, _local_safe | set(left)
            )
            ok_left = _probe_config(cand_c, cand_o)
            if ok_left is None:
                return
            if ok_left:
                _local_safe.update(left)
                _isolate_sites(right, known_fails=True)
            else:
                _isolate_sites(left, known_fails=True)
                _isolate_sites(right, known_fails=False)

        _isolate_sites(group_sites, known_fails=True)
        if local_safe:
            safe_sites_by_group[gid] = local_safe

    if not safe_groups and not safe_sites_by_group:
        return None, {}, probes_used
    cand_choices, cand_overrides = _build_config(safe_groups)
    return cand_choices, cand_overrides, probes_used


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
    warmup_iters: int | None = None,
    timed_iters: int | None = None,
    seed: int = 0,
    paired_confirm_pairs: int = 3,
    time_budget_s: float | None = None,
    _clock: Callable[[], float] = time.monotonic,
) -> Stage2ResolutionResult:
    """Low-RAM Stage-2 resolution backed by zero-copy external-data sidecars."""
    working_ponnx = ponnx_model
    cached_recipe_table = read_weight_recipes(working_ponnx)
    group_ids, num_candidates, node_to_site_map, inferred_pairs = _inspect_ponnx_groups(
        working_ponnx.graph
    )
    sites_by_group, site_to_group = _inspect_group_sites(working_ponnx.graph)

    def _finalize(
        choices: Mapping[str, int],
        *,
        site_overrides: Mapping[str, int] | None = None,
        baseline_stats: LatencyStats,
        winning_stats: LatencyStats,
        evaluations_used: int,
        fell_back_to_baseline: bool,
        rejected_for_parity: int,
        bisect_probes_used: int = 0,
        dropped_trials: int = 0,
        dropped_trial_reasons: Sequence[str] = (),
    ) -> Stage2ResolutionResult:
        clean_overrides = _canonical_site_overrides(choices, site_overrides, site_to_group)
        mat_arg = _materialize_arg(choices, clean_overrides)
        if output_path is not None:
            win_model, _ = materialize_onnx(
                working_ponnx,
                mat_arg,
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
                mat_arg,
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
            site_overrides=clean_overrides,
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
            winning_site_overrides=dict(clean_overrides),
            dropped_trials=dropped_trials,
            dropped_trial_reasons=list(dropped_trial_reasons),
        )

    def _materialize_to_path(
        choices: Mapping[str, int],
        label: str,
        site_overrides: Mapping[str, int] | None = None,
    ) -> Path:
        cand_path = workspace.allocate_candidate_path(label)
        materialize_onnx(
            working_ponnx,
            _materialize_arg(choices, site_overrides),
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
            baseline_stats = _call_oracle_benchmark(
                oracle, base_path, input_feed,
                warmup_iters=warmup_iters, timed_iters=timed_iters, enable_profiling=False,
            )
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

    _FAILED_TRIAL: Any = object()
    eval_cache: dict[
        tuple[tuple[tuple[str, int], ...], tuple[tuple[str, int], ...]],
        LatencyStats | None,
    ] = {}
    deadline: float | None = (
        float(_clock()) + float(time_budget_s) if time_budget_s is not None else None
    )

    def _budget_expired() -> bool:
        return deadline is not None and float(_clock()) >= deadline

    evaluations_used = 0
    rejected_for_parity = 0
    bisect_probes_used = 0
    dropped_trials = 0
    dropped_trial_reasons: list[str] = []
    bisect_probe_cache: dict[
        tuple[tuple[tuple[str, int], ...], tuple[tuple[str, int], ...]],
        bool,
    ] = {}
    parity_enabled = check_output_finite or min_sqnr_db is not None or min_cosine is not None
    oracle_providers = _resolve_oracle_providers(oracle) if parity_enabled else None
    base_ref_outputs: list[np.ndarray] | None = None
    baseline_prec_indices = _extract_baseline_prec_indices(working_ponnx.graph)
    allowed_sets = _normalize_allowed_candidates(
        group_ids, num_candidates, allowed_candidates_by_group
    )

    def _check_parity_path(
        cand_path: Path,
        choices: Mapping[str, int],
        site_overrides: Mapping[str, int] | None = None,
    ) -> bool:
        if not parity_enabled or (choices == c_base and not site_overrides):
            return True
        if base_ref_outputs is None:
            raise RuntimeError(
                "Baseline reference outputs are unavailable for parity gating."
            )
        cand_outputs = _run_parity_outputs(
            cand_path,
            input_feed,
            providers=oracle_providers,
            external_data_threshold_bytes=external_data_threshold_bytes,
            oracle=oracle,
        )
        if cand_outputs is None:
            return False
        return _outputs_pass_parity_gate(
            base_ref_outputs,
            cand_outputs,
            check_finite=check_output_finite,
            min_sqnr_db=min_sqnr_db,
            min_cosine=min_cosine,
        )

    def _passes_parity(
        cand_path: Path,
        choices: Mapping[str, int],
        site_overrides: Mapping[str, int] | None = None,
    ) -> bool:
        nonlocal rejected_for_parity
        ok = _check_parity_path(cand_path, choices, site_overrides)
        if not ok:
            rejected_for_parity += 1
        return ok

    def _probe_parity_path(choices: dict[str, int], site_overrides: dict[str, int]) -> bool:
        probe_path = _materialize_to_path(choices, "s2_bisect", site_overrides)
        try:
            return _check_parity_path(probe_path, choices, site_overrides)
        finally:
            workspace.remove_file(probe_path)

    def _evaluate_path(
        choices: Mapping[str, int],
        label: str,
        site_overrides: Mapping[str, int] | None = None,
    ) -> tuple[Path | None, LatencyStats] | Any | None:
        nonlocal evaluations_used, dropped_trials
        clean_overrides = _canonical_site_overrides(choices, site_overrides, site_to_group)
        key = _config_key(group_ids, choices, clean_overrides)
        if key in eval_cache:
            cached = eval_cache[key]
            return _FAILED_TRIAL if cached is None else (None, cached)
        if evaluations_used >= max_evaluations:
            return None
        is_baseline_trial = choices == c_base and not clean_overrides
        if not is_baseline_trial and _budget_expired():
            return None
        cand_path = _materialize_to_path(choices, label, clean_overrides)
        try:
            stats = _call_oracle_benchmark(
                oracle, cand_path, input_feed,
                warmup_iters=warmup_iters, timed_iters=timed_iters, enable_profiling=False,
            )
        except Exception as exc:
            if is_baseline_trial or not _is_ep_execution_error(exc):
                workspace.remove_file(cand_path)
                raise
            workspace.remove_file(cand_path)
            reason = f"{label}: {type(exc).__name__}: {exc}"
            dropped_trials += 1
            dropped_trial_reasons.append(reason)
            warnings.warn(
                f"Stage-2 dropping candidate trial ({reason})",
                RuntimeWarning,
                stacklevel=2,
            )
            evaluations_used += 1
            eval_cache[key] = None
            return _FAILED_TRIAL
        evaluations_used += 1
        eval_cache[key] = stats
        return cand_path, stats

    def _accept_if_better(
        choices: Mapping[str, int],
        cand_path: Path | None,
        cand_stats: LatencyStats,
        best_stats_ref: LatencyStats,
        label: str,
        site_overrides: Mapping[str, int] | None = None,
    ) -> bool:
        if not _is_strictly_faster(cand_stats, best_stats_ref, alpha):
            if cand_path is not None:
                workspace.remove_file(cand_path)
            return False
        check_path = (
            cand_path
            if cand_path is not None
            else _materialize_to_path(choices, label, site_overrides)
        )
        try:
            return _passes_parity(check_path, choices, site_overrides)
        finally:
            workspace.remove_file(check_path)

    group_prec_map = _extract_group_precision_map(ponnx_model.graph)

    def _try_bisect_fast_seed(seed: Mapping[str, int]) -> None:
        nonlocal best_choices, best_site_overrides, best_stats, bisect_probes_used
        if not parity_enabled or base_ref_outputs is None:
            return
        remaining = max_parity_bisect_probes - bisect_probes_used
        if remaining <= 0:
            return
        bisect_base: Mapping[str, int] = c_base
        fp16_fb = _build_fp16_bisect_fallback(
            seed, c_base, group_ids, group_prec_map, allowed_candidates_by_group
        )
        if fp16_fb is not None:
            fb_key = _config_key(group_ids, fp16_fb)
            if fb_key in bisect_probe_cache:
                if bisect_probe_cache[fb_key]:
                    bisect_base = fp16_fb
            elif remaining > 1:
                bisect_probes_used += 1
                remaining -= 1
                fb_ok = bool(_probe_parity_path(dict(fp16_fb), {}))
                bisect_probe_cache[fb_key] = fb_ok
                if fb_ok:
                    bisect_base = fp16_fb
        cand, cand_overrides, used = _find_parity_safe_fast_seed_with_site_overrides(
            seed,
            bisect_base,
            group_ids,
            sites_by_group,
            _probe_parity_path,
            max_probes=remaining,
            probe_cache=bisect_probe_cache,
        )
        bisect_probes_used += used
        if cand is None and bisect_base is not c_base:
            rem_fp32 = max_parity_bisect_probes - bisect_probes_used
            if rem_fp32 > 0:
                cand, cand_overrides, used_fp32 = _find_parity_safe_fast_seed_with_site_overrides(
                    seed,
                    c_base,
                    group_ids,
                    sites_by_group,
                    _probe_parity_path,
                    max_probes=rem_fp32,
                    probe_cache=bisect_probe_cache,
                )
                bisect_probes_used += used_fp32
        if cand is None:
            return
        clean_overrides = _canonical_site_overrides(cand, cand_overrides, site_to_group)
        cand_key = _config_key(group_ids, cand, clean_overrides)
        if cand_key in eval_cache:
            return
        safe_eval = _evaluate_path(cand, "s2_bisect_win", clean_overrides)
        if safe_eval is None or safe_eval is _FAILED_TRIAL:
            return
        safe_path, safe_stats = safe_eval
        if _accept_if_better(
            cand, safe_path, safe_stats, best_stats, "s2_bisect_p", clean_overrides
        ):
            best_choices = dict(cand)
            best_site_overrides = clean_overrides
            best_stats = safe_stats

    base_eval = _evaluate_path(c_base, "s2_base")
    assert base_eval is not None
    base_path, baseline_stats = base_eval
    assert base_path is not None
    try:
        if parity_enabled:
            base_ref_outputs = _run_parity_outputs(
                base_path,
                input_feed,
                providers=oracle_providers,
                external_data_threshold_bytes=external_data_threshold_bytes,
                oracle=oracle,
                is_baseline=True,
            )
            if base_ref_outputs is None:
                raise RuntimeError(
                    "Baseline model failed to execute on the target EP for parity reference."
                )
    finally:
        workspace.remove_file(base_path)

    fell_back_from_init = False
    best_choices = dict(c_base)
    best_site_overrides: dict[str, int] = {}
    best_stats = baseline_stats
    if c_init != c_base:
        init_eval = _evaluate_path(c_init, "s2_init")
        if init_eval is None:
            return _finalize(
                c_base,
                site_overrides={},
                baseline_stats=baseline_stats,
                winning_stats=baseline_stats,
                evaluations_used=evaluations_used,
                fell_back_to_baseline=True,
                rejected_for_parity=rejected_for_parity,
                bisect_probes_used=bisect_probes_used,
                dropped_trials=dropped_trials,
                dropped_trial_reasons=dropped_trial_reasons,
            )
        if init_eval is _FAILED_TRIAL:
            fell_back_from_init = True
        else:
            init_path, init_stats = init_eval
            if _accept_if_better(c_init, init_path, init_stats, baseline_stats, "s2_init_p"):
                best_choices = dict(c_init)
                best_site_overrides = {}
                best_stats = init_stats
            else:
                fell_back_from_init = True
                if _is_strictly_faster(init_stats, baseline_stats, alpha):
                    _try_bisect_fast_seed(c_init)

    exclude_seeds_db: list[Mapping[str, int]] = [c_base, c_init]
    for norm_seed in _normalize_extra_seeds(
        group_ids,
        num_candidates,
        extra_seeds,
        exclude_seeds_db,
    ):
        exclude_seeds_db.append(norm_seed)
        seed_eval = _evaluate_path(norm_seed, "s2_xseed")
        if seed_eval is None:
            break
        if seed_eval is _FAILED_TRIAL:
            continue
        seed_path, seed_stats = seed_eval
        if _accept_if_better(norm_seed, seed_path, seed_stats, best_stats, "s2_xseed_p"):
            best_choices = dict(norm_seed)
            best_site_overrides = {}
            best_stats = seed_stats
        elif _is_strictly_faster(seed_stats, best_stats, alpha):
            _try_bisect_fast_seed(norm_seed)

    c_uniform_top: dict[str, int] = {
        gid: max(allowed_sets[gid]) if allowed_sets is not None else num_candidates[gid] - 1
        for gid in group_ids
    }
    if c_uniform_top not in exclude_seeds_db and len(group_ids) >= 2:
        exclude_seeds_db.append(c_uniform_top)
        top_eval = _evaluate_path(c_uniform_top, "s2_top")
        if top_eval is not None and top_eval is not _FAILED_TRIAL:
            top_path, top_stats = top_eval
            if _accept_if_better(c_uniform_top, top_path, top_stats, best_stats, "s2_top_p"):
                best_choices = dict(c_uniform_top)
                best_site_overrides = {}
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
        and c_uniform_base_prec not in exclude_seeds_db
    ):
        exclude_seeds_db.append(c_uniform_base_prec)
        bp_eval = _evaluate_path(c_uniform_base_prec, "s2_bprec")
        if bp_eval is not None and bp_eval is not _FAILED_TRIAL:
            bp_path, bp_stats = bp_eval
            if _accept_if_better(c_uniform_base_prec, bp_path, bp_stats, best_stats, "s2_bprec_p"):
                best_choices = dict(c_uniform_base_prec)
                best_site_overrides = {}
                best_stats = bp_stats
            elif _is_strictly_faster(bp_stats, best_stats, alpha):
                _try_bisect_fast_seed(c_uniform_base_prec)

    if best_stats.profile_trace_opt is not None:
        profile_trace = best_stats.profile_trace_opt
        trace_choices: Mapping[str, int] = best_choices
        trace_overrides: Mapping[str, int] = best_site_overrides
    else:
        profile_trace = baseline_stats.profile_trace_opt
        trace_choices = c_base
        trace_overrides = {}
    if (
        profile_trace is None
        and _oracle_supports_profiling(oracle)
        and len(group_ids) > 1
        and evaluations_used < max_evaluations
    ):
        prof_path = _materialize_to_path(c_base, "s2_prof")
        try:
            profile_trace = _collect_profile_trace_discarding_latency(
                oracle, prof_path, input_feed
            )
            trace_choices = c_base
            trace_overrides = {}
        finally:
            workspace.remove_file(prof_path)
    group_stats = _build_group_cost_vecs(
        group_ids,
        stage1_result,
        working_ponnx.graph,
        selected_choices=trace_choices,
        site_overrides=trace_overrides,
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
                has_group_overrides = any(
                    site_to_group.get(sid) == gid for sid in best_site_overrides
                )
                if cand_idx == current_idx and not has_group_overrides:
                    continue
                trial = dict(best_choices)
                trial[gid] = cand_idx
                trial_overrides = {
                    sid: val
                    for sid, val in best_site_overrides.items()
                    if site_to_group.get(sid) != gid
                }
                result = _evaluate_path(trial, f"s2_cd_{gid}_{cand_idx}", trial_overrides)
                if result is None:
                    budget_exhausted = True
                    break
                if result is _FAILED_TRIAL:
                    continue
                trial_path, trial_stats = result
                if _accept_if_better(
                    trial, trial_path, trial_stats, best_stats, "s2_cd_p", trial_overrides
                ):
                    best_choices = trial
                    best_site_overrides = _canonical_site_overrides(
                        trial, trial_overrides, site_to_group
                    )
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
                    trial_overrides = {
                        sid: val
                        for sid, val in best_site_overrides.items()
                        if site_to_group.get(sid) not in (group_a, group_b)
                    }
                    result = _evaluate_path(trial, f"s2_ps_{group_a}_{group_b}", trial_overrides)
                    if result is None:
                        budget_exhausted = True
                        break
                    if result is _FAILED_TRIAL:
                        continue
                    trial_path, trial_stats = result
                    if _accept_if_better(
                        trial, trial_path, trial_stats, best_stats, "s2_ps_p", trial_overrides
                    ):
                        best_choices = trial
                        best_site_overrides = _canonical_site_overrides(
                            trial, trial_overrides, site_to_group
                        )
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

    best_site_overrides = _canonical_site_overrides(
        best_choices, best_site_overrides, site_to_group
    )
    fell_back_to_baseline = (
        fell_back_from_init and best_choices == c_base and not best_site_overrides
    )
    if best_choices != c_base or best_site_overrides:
        floor_violated = (
            _violates_monotonicity_floor(best_stats, baseline_stats, alpha)
            or not _is_strictly_faster(best_stats, baseline_stats, alpha)
        )
        if not floor_violated:
            win_check_path = _materialize_to_path(best_choices, "s2_floor", best_site_overrides)
            base_check_path = _materialize_to_path(c_base, "s2_floor_base")
            try:
                floor_violated = not _passes_parity(
                    win_check_path, best_choices, best_site_overrides
                )
                if not floor_violated:
                    paired_ok, paired_base, paired_win = _paired_interleaved_accept(
                        oracle,
                        base_check_path,
                        win_check_path,
                        input_feed,
                        pairs=paired_confirm_pairs,
                        warmup_iters=warmup_iters,
                        timed_iters=timed_iters,
                        alpha=alpha,
                        seed=seed,
                    )
                    if paired_base.profile_trace_opt is None and baseline_stats.profile_trace_opt is not None:
                        paired_base = replace(
                            paired_base, profile_trace_opt=baseline_stats.profile_trace_opt
                        )
                    if paired_win.profile_trace_opt is None and best_stats.profile_trace_opt is not None:
                        paired_win = replace(
                            paired_win, profile_trace_opt=best_stats.profile_trace_opt
                        )
                    baseline_stats = paired_base
                    if paired_ok:
                        best_stats = paired_win
                    else:
                        floor_violated = True
            finally:
                workspace.remove_file(win_check_path)
                workspace.remove_file(base_check_path)
        if floor_violated:
            best_choices = dict(c_base)
            best_site_overrides = {}
            best_stats = baseline_stats
            fell_back_to_baseline = True

    return _finalize(
        best_choices,
        site_overrides=best_site_overrides,
        baseline_stats=baseline_stats,
        winning_stats=best_stats,
        evaluations_used=evaluations_used,
        fell_back_to_baseline=fell_back_to_baseline,
        rejected_for_parity=rejected_for_parity,
        bisect_probes_used=bisect_probes_used,
        dropped_trials=dropped_trials,
        dropped_trial_reasons=dropped_trial_reasons,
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
    warmup_iters: int | None = None,
    timed_iters: int | None = None,
    seed: int = 0,
    paired_confirm_pairs: int = 3,
    time_budget_s: float | None = None,
    _clock: Callable[[], float] = time.monotonic,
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
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be an integer, got {seed!r}")
    if warmup_iters is not None and (
        isinstance(warmup_iters, bool) or not isinstance(warmup_iters, int) or warmup_iters < 0
    ):
        raise ValueError(f"warmup_iters must be an integer >= 0, got {warmup_iters!r}")
    if timed_iters is not None and (
        isinstance(timed_iters, bool) or not isinstance(timed_iters, int) or timed_iters < 1
    ):
        raise ValueError(f"timed_iters must be an integer >= 1, got {timed_iters!r}")
    if (
        isinstance(paired_confirm_pairs, bool)
        or not isinstance(paired_confirm_pairs, int)
        or paired_confirm_pairs < 1
    ):
        raise ValueError(
            f"paired_confirm_pairs must be an integer >= 1, got {paired_confirm_pairs!r}"
        )
    if time_budget_s is not None and (
        isinstance(time_budget_s, bool)
        or not isinstance(time_budget_s, (int, float))
        or not math.isfinite(float(time_budget_s))
        or float(time_budget_s) <= 0.0
    ):
        raise ValueError(
            f"time_budget_s must be a finite positive number or None, got {time_budget_s!r}"
        )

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
            warmup_iters=warmup_iters,
            timed_iters=timed_iters,
            seed=seed,
            paired_confirm_pairs=paired_confirm_pairs,
            time_budget_s=time_budget_s,
            _clock=_clock,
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
                warmup_iters=warmup_iters,
                timed_iters=timed_iters,
                seed=seed,
                paired_confirm_pairs=paired_confirm_pairs,
                time_budget_s=time_budget_s,
                _clock=_clock,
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
    sites_by_group, site_to_group = _inspect_group_sites(working_ponnx.graph)

    if not group_ids:
        base_model, _ = materialize_onnx(
            working_ponnx,
            {},
            validate_input=False,
            check_model=True,
            recipe_table=cached_recipe_table,
            base_weights=cached_base_weights,
        )
        baseline_stats = _call_oracle_benchmark(
            oracle, base_model, input_feed,
            warmup_iters=warmup_iters, timed_iters=timed_iters, enable_profiling=False,
        )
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

    _FAILED_TRIAL: Any = object()
    eval_cache: dict[
        tuple[tuple[tuple[str, int], ...], tuple[tuple[str, int], ...]],
        LatencyStats | None,
    ] = {}
    deadline: float | None = (
        float(_clock()) + float(time_budget_s) if time_budget_s is not None else None
    )

    def _budget_expired() -> bool:
        return deadline is not None and float(_clock()) >= deadline

    evaluations_used = 0
    rejected_for_parity = 0
    bisect_probes_used = 0
    dropped_trials = 0
    dropped_trial_reasons: list[str] = []
    bisect_probe_cache: dict[
        tuple[tuple[tuple[str, int], ...], tuple[tuple[str, int], ...]],
        bool,
    ] = {}
    parity_enabled = check_output_finite or min_sqnr_db is not None or min_cosine is not None
    oracle_providers = _resolve_oracle_providers(oracle) if parity_enabled else None
    base_ref_outputs: list[np.ndarray] | None = None
    baseline_prec_indices = _extract_baseline_prec_indices(working_ponnx.graph)
    allowed_sets = _normalize_allowed_candidates(
        group_ids, num_candidates, allowed_candidates_by_group
    )

    def _materialize(
        choices: Mapping[str, int],
        site_overrides: Mapping[str, int] | None = None,
    ) -> ModelProto:
        model, _ = materialize_onnx(
            working_ponnx,
            _materialize_arg(choices, site_overrides),
            validate_input=False,
            check_model=False,
            recipe_table=cached_recipe_table,
            base_weights=cached_base_weights,
        )
        return model

    def _check_parity_mem(
        model: ModelProto,
        choices: Mapping[str, int],
        site_overrides: Mapping[str, int] | None = None,
    ) -> bool:
        if not parity_enabled or (choices == c_base and not site_overrides):
            return True
        if base_ref_outputs is None:
            raise RuntimeError(
                "Baseline reference outputs are unavailable for parity gating."
            )
        cand_outputs = _run_parity_outputs(
            model, input_feed, providers=oracle_providers, oracle=oracle
        )
        if cand_outputs is None:
            return False
        return _outputs_pass_parity_gate(
            base_ref_outputs,
            cand_outputs,
            check_finite=check_output_finite,
            min_sqnr_db=min_sqnr_db,
            min_cosine=min_cosine,
        )

    def _passes_parity(
        model: ModelProto,
        choices: Mapping[str, int],
        site_overrides: Mapping[str, int] | None = None,
    ) -> bool:
        nonlocal rejected_for_parity
        ok = _check_parity_mem(model, choices, site_overrides)
        if not ok:
            rejected_for_parity += 1
        return ok

    def _probe_parity_mem(choices: dict[str, int], site_overrides: dict[str, int]) -> bool:
        return _check_parity_mem(_materialize(choices, site_overrides), choices, site_overrides)

    def _evaluate(
        choices: Mapping[str, int],
        *,
        site_overrides: Mapping[str, int] | None = None,
        enable_profiling: bool = False,
    ) -> tuple[ModelProto | None, LatencyStats] | Any | None:
        nonlocal evaluations_used, dropped_trials
        clean_overrides = _canonical_site_overrides(choices, site_overrides, site_to_group)
        key = _config_key(group_ids, choices, clean_overrides)
        if key in eval_cache:
            cached = eval_cache[key]
            return _FAILED_TRIAL if cached is None else (None, cached)
        if evaluations_used >= max_evaluations:
            return None
        is_baseline_trial = choices == c_base and not clean_overrides
        if not is_baseline_trial and _budget_expired():
            return None
        model = _materialize(choices, clean_overrides)
        try:
            stats = _call_oracle_benchmark(
                oracle, model, input_feed,
                warmup_iters=warmup_iters, timed_iters=timed_iters, enable_profiling=enable_profiling,
            )
        except Exception as exc:
            if is_baseline_trial or not _is_ep_execution_error(exc):
                raise
            reason = f"{dict(choices)}: {type(exc).__name__}: {exc}"
            dropped_trials += 1
            dropped_trial_reasons.append(reason)
            warnings.warn(
                f"Stage-2 dropping candidate trial ({reason})",
                RuntimeWarning,
                stacklevel=2,
            )
            evaluations_used += 1
            eval_cache[key] = None
            return _FAILED_TRIAL
        evaluations_used += 1
        eval_cache[key] = stats
        return model, stats

    group_prec_map = _extract_group_precision_map(working_ponnx.graph)

    def _try_bisect_fast_seed(seed: Mapping[str, int]) -> None:
        nonlocal best_choices, best_site_overrides, best_model, best_stats, bisect_probes_used
        if not parity_enabled or base_ref_outputs is None:
            return
        remaining = max_parity_bisect_probes - bisect_probes_used
        if remaining <= 0:
            return
        bisect_base: Mapping[str, int] = c_base
        fp16_fb = _build_fp16_bisect_fallback(
            seed, c_base, group_ids, group_prec_map, allowed_candidates_by_group
        )
        if fp16_fb is not None:
            fb_key = _config_key(group_ids, fp16_fb)
            if fb_key in bisect_probe_cache:
                if bisect_probe_cache[fb_key]:
                    bisect_base = fp16_fb
            elif remaining > 1:
                bisect_probes_used += 1
                remaining -= 1
                fb_ok = bool(_probe_parity_mem(dict(fp16_fb), {}))
                bisect_probe_cache[fb_key] = fb_ok
                if fb_ok:
                    bisect_base = fp16_fb
        cand, cand_overrides, used = _find_parity_safe_fast_seed_with_site_overrides(
            seed,
            bisect_base,
            group_ids,
            sites_by_group,
            _probe_parity_mem,
            max_probes=remaining,
            probe_cache=bisect_probe_cache,
        )
        bisect_probes_used += used
        if cand is None and bisect_base is not c_base:
            rem_fp32 = max_parity_bisect_probes - bisect_probes_used
            if rem_fp32 > 0:
                cand, cand_overrides, used_fp32 = _find_parity_safe_fast_seed_with_site_overrides(
                    seed,
                    c_base,
                    group_ids,
                    sites_by_group,
                    _probe_parity_mem,
                    max_probes=rem_fp32,
                    probe_cache=bisect_probe_cache,
                )
                bisect_probes_used += used_fp32
        if cand is None:
            return
        clean_overrides = _canonical_site_overrides(cand, cand_overrides, site_to_group)
        cand_key = _config_key(group_ids, cand, clean_overrides)
        if cand_key in eval_cache:
            return
        safe_eval = _evaluate(cand, site_overrides=clean_overrides)
        if safe_eval is None or safe_eval is _FAILED_TRIAL:
            return
        safe_model, safe_stats = safe_eval
        if _is_strictly_faster(safe_stats, best_stats, alpha):
            safe_model_mat = (
                safe_model if safe_model is not None else _materialize(cand, clean_overrides)
            )
            if _passes_parity(safe_model_mat, cand, clean_overrides):
                best_choices = dict(cand)
                best_site_overrides = clean_overrides
                best_model = safe_model_mat
                best_stats = safe_stats

    base_eval = _evaluate(c_base, enable_profiling=False)
    assert base_eval is not None  # max_evaluations >= 1 guarantees baseline runs
    base_model, baseline_stats = base_eval
    assert base_model is not None
    if parity_enabled:
        base_ref_outputs = _run_parity_outputs(
            base_model, input_feed, providers=oracle_providers, oracle=oracle, is_baseline=True
        )
        if base_ref_outputs is None:
            raise RuntimeError(
                "Baseline model failed to execute on the target EP for parity reference."
            )

    fell_back_from_init = False
    best_site_overrides: dict[str, int] = {}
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
        if init_eval is _FAILED_TRIAL:
            best_choices = dict(c_base)
            best_site_overrides = {}
            best_model = base_model
            best_stats = baseline_stats
            fell_back_from_init = True
        else:
            init_model, init_stats = init_eval
            init_model_mat = init_model if init_model is not None else _materialize(c_init)
            if _is_strictly_faster(init_stats, baseline_stats, alpha) and _passes_parity(
                init_model_mat, c_init
            ):
                best_choices = dict(c_init)
                best_site_overrides = {}
                best_model = init_model_mat
                best_stats = init_stats
            else:
                best_choices = dict(c_base)
                best_site_overrides = {}
                best_model = base_model
                best_stats = baseline_stats
                fell_back_from_init = True
                if _is_strictly_faster(init_stats, baseline_stats, alpha):
                    _try_bisect_fast_seed(c_init)
    # Drop extra reference to base_model when best_model already moved on.
    del base_model

    # 1b. Evaluate optional backend-specific boundary seeds first (e.g. TRT
    # structural+precision seeds) so tight budgets never starve them behind
    # unranked baseline seeds.
    exclude_seeds_mem: list[Mapping[str, int]] = [c_base, c_init]
    for norm_seed in _normalize_extra_seeds(
        group_ids,
        num_candidates,
        extra_seeds,
        exclude_seeds_mem,
    ):
        exclude_seeds_mem.append(norm_seed)
        seed_eval = _evaluate(norm_seed)
        if seed_eval is None:
            break
        if seed_eval is _FAILED_TRIAL:
            continue
        seed_model, seed_stats = seed_eval
        if _is_strictly_faster(seed_stats, best_stats, alpha):
            seed_model_mat = seed_model if seed_model is not None else _materialize(norm_seed)
            if _passes_parity(seed_model_mat, norm_seed):
                best_choices = dict(norm_seed)
                best_site_overrides = {}
                best_model = seed_model_mat
                best_stats = seed_stats
            else:
                _try_bisect_fast_seed(norm_seed)

    # 1c. Evaluate uniform all-top-candidate seed so multi-group models can
    # eliminate internal boundary Cast round-trips in a single step.
    c_uniform_top: dict[str, int] = {
        gid: max(allowed_sets[gid]) if allowed_sets is not None else num_candidates[gid] - 1
        for gid in group_ids
    }
    if c_uniform_top not in exclude_seeds_mem and len(group_ids) >= 2:
        exclude_seeds_mem.append(c_uniform_top)
        top_eval = _evaluate(c_uniform_top)
        if top_eval is not None and top_eval is not _FAILED_TRIAL:
            top_model, top_stats = top_eval
            if _is_strictly_faster(top_stats, best_stats, alpha):
                top_model_mat = top_model if top_model is not None else _materialize(c_uniform_top)
                if _passes_parity(top_model_mat, c_uniform_top):
                    best_choices = dict(c_uniform_top)
                    best_site_overrides = {}
                    best_model = top_model_mat
                    best_stats = top_stats
                else:
                    _try_bisect_fast_seed(c_uniform_top)

    # 1d. Evaluate uniform baseline-precision seed (e.g. v1.1 all-base-FP16) so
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
        and c_uniform_base_prec not in exclude_seeds_mem
    ):
        exclude_seeds_mem.append(c_uniform_base_prec)
        bp_eval = _evaluate(c_uniform_base_prec)
        if bp_eval is not None and bp_eval is not _FAILED_TRIAL:
            bp_model, bp_stats = bp_eval
            if _is_strictly_faster(bp_stats, best_stats, alpha):
                bp_model_mat = (
                    bp_model if bp_model is not None else _materialize(c_uniform_base_prec)
                )
                if _passes_parity(bp_model_mat, c_uniform_base_prec):
                    best_choices = dict(c_uniform_base_prec)
                    best_site_overrides = {}
                    best_model = bp_model_mat
                    best_stats = bp_stats
                else:
                    _try_bisect_fast_seed(c_uniform_base_prec)

    if best_stats.profile_trace_opt is not None:
        profile_trace = best_stats.profile_trace_opt
        trace_choices: Mapping[str, int] = best_choices
        trace_overrides: Mapping[str, int] = best_site_overrides
    else:
        profile_trace = baseline_stats.profile_trace_opt
        trace_choices = c_base
        trace_overrides = {}
    if (
        profile_trace is None
        and _oracle_supports_profiling(oracle)
        and len(group_ids) > 1
        and evaluations_used < max_evaluations
    ):
        profile_trace = _collect_profile_trace_discarding_latency(
            oracle, _materialize(c_base), input_feed
        )
        trace_choices = c_base
        trace_overrides = {}
    group_stats = _build_group_cost_vecs(
        group_ids,
        stage1_result,
        working_ponnx.graph,
        selected_choices=trace_choices,
        site_overrides=trace_overrides,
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
                has_group_overrides = any(
                    site_to_group.get(sid) == gid for sid in best_site_overrides
                )
                if cand_idx == current_idx and not has_group_overrides:
                    continue
                trial = dict(best_choices)
                trial[gid] = cand_idx
                trial_overrides = {
                    sid: val
                    for sid, val in best_site_overrides.items()
                    if site_to_group.get(sid) != gid
                }
                result = _evaluate(trial, site_overrides=trial_overrides)
                if result is None:
                    budget_exhausted = True
                    break
                if result is _FAILED_TRIAL:
                    continue
                trial_model, trial_stats = result
                if _is_strictly_faster(trial_stats, best_stats, alpha):
                    trial_model_mat = (
                        trial_model
                        if trial_model is not None
                        else _materialize(trial, trial_overrides)
                    )
                    if _passes_parity(trial_model_mat, trial, trial_overrides):
                        best_choices = trial
                        best_site_overrides = _canonical_site_overrides(
                            trial, trial_overrides, site_to_group
                        )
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
                    trial_overrides = {
                        sid: val
                        for sid, val in best_site_overrides.items()
                        if site_to_group.get(sid) not in (group_a, group_b)
                    }
                    result = _evaluate(trial, site_overrides=trial_overrides)
                    if result is None:
                        budget_exhausted = True
                        break
                    if result is _FAILED_TRIAL:
                        continue
                    trial_model, trial_stats = result
                    if _is_strictly_faster(trial_stats, best_stats, alpha):
                        trial_model_mat = (
                            trial_model
                            if trial_model is not None
                            else _materialize(trial, trial_overrides)
                        )
                        if _passes_parity(trial_model_mat, trial, trial_overrides):
                            best_choices = trial
                            best_site_overrides = _canonical_site_overrides(
                                trial, trial_overrides, site_to_group
                            )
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
    best_site_overrides = _canonical_site_overrides(
        best_choices, best_site_overrides, site_to_group
    )
    fell_back_to_baseline = (
        fell_back_from_init and best_choices == c_base and not best_site_overrides
    )
    if best_choices != c_base or best_site_overrides:
        floor_violated = (
            _violates_monotonicity_floor(best_stats, baseline_stats, alpha)
            or not _is_strictly_faster(best_stats, baseline_stats, alpha)
            or not _passes_parity(best_model, best_choices, best_site_overrides)
        )
        if not floor_violated:
            paired_ok, paired_base, paired_win = _paired_interleaved_accept(
                oracle,
                _materialize(c_base),
                best_model,
                input_feed,
                pairs=paired_confirm_pairs,
                warmup_iters=warmup_iters,
                timed_iters=timed_iters,
                alpha=alpha,
                seed=seed,
            )
            if paired_base.profile_trace_opt is None and baseline_stats.profile_trace_opt is not None:
                paired_base = replace(
                    paired_base, profile_trace_opt=baseline_stats.profile_trace_opt
                )
            if paired_win.profile_trace_opt is None and best_stats.profile_trace_opt is not None:
                paired_win = replace(
                    paired_win, profile_trace_opt=best_stats.profile_trace_opt
                )
            baseline_stats = paired_base
            if paired_ok:
                best_stats = paired_win
            else:
                floor_violated = True
        if floor_violated:
            best_choices = dict(c_base)
            best_site_overrides = {}
            best_model = _materialize(c_base)
            best_stats = baseline_stats
            fell_back_to_baseline = True

    _check_model_safe(best_model)

    lockfile = PonnXLockfile(
        choices=dict(best_choices),
        site_overrides=dict(best_site_overrides),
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
        winning_site_overrides=dict(best_site_overrides),
        dropped_trials=dropped_trials,
        dropped_trial_reasons=dropped_trial_reasons,
    )
