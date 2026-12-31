# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""TensorRT EP cache configuration, candidate pruning, and boundary seeding."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
import math
from pathlib import Path
import tempfile
from typing import Any

from onnx import ModelProto

from markat.ponnx.schema import CHOICE_SITE_OP, PONNX_DOMAIN
from markat.resolve.cache import canonical_ep_name

DEFAULT_TRT_MAX_CANDIDATES_PER_GROUP = 6

_TRT_REFORMAT_PRODUCER_OPS: frozenset[str] = frozenset(
    {"Transpose", "Reshape", "Expand", "Squeeze", "Unsqueeze"}
)
_TRT_REFORMAT_CONSUMER_OPS: frozenset[str] = frozenset(
    {"MatMul", "Gemm", "Conv", "ConvTranspose"}
)
_TRT_EPILOGUE_PRODUCER_OPS: frozenset[str] = frozenset(
    {"MatMul", "Gemm", "Conv", "ConvTranspose"}
)
_TRT_EPILOGUE_CONSUMER_OPS: frozenset[str] = frozenset(
    {"Add", "Sub", "Relu", "Gelu", "Sigmoid"}
)
_TRT_UNSUPPORTED_OR_FALLBACK_OPS: frozenset[str] = frozenset(
    {
        "DynamicQuantizeLinear",
        "MatMulInteger",
        "ConvInteger",
        "QLinearConv",
        "QLinearMatMul",
        "QLinearAdd",
        "QLinearSigmoid",
        "QLinearGlobalAveragePool",
        "Scan",
        "Loop",
    }
)


def is_trt_backend(backend_or_ep: str) -> bool:
    """Return ``True`` when *backend_or_ep* resolves to ``TensorrtExecutionProvider``."""
    return canonical_ep_name(backend_or_ep) == "TensorrtExecutionProvider"


def resolve_trt_cache_dir(
    cache_dir: Path | str | None,
    trt_cache_dir: Path | str | None,
) -> tuple[Path, tempfile.TemporaryDirectory[str] | None]:
    """Return a shared TRT cache directory and optional owning temp handle."""
    if trt_cache_dir is not None:
        resolved = Path(trt_cache_dir)
        resolved.mkdir(parents=True, exist_ok=True)
        return resolved, None
    if cache_dir is not None:
        resolved = Path(cache_dir) / "trt"
        resolved.mkdir(parents=True, exist_ok=True)
        return resolved, None
    tmp = tempfile.TemporaryDirectory(
        prefix="markat_trt_cache_",
        ignore_cleanup_errors=True,
    )
    return Path(tmp.name), tmp


def build_trt_provider_options(
    cache_dir: Path | str,
    *,
    fp16_enable: bool = True,
    int8_enable: bool = False,
    engine_cache_enable: bool = True,
    timing_cache_enable: bool = True,
    extra_options: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build ONNX Runtime ``TensorrtExecutionProvider`` options with shared caches."""
    base_dir = Path(cache_dir)
    options: dict[str, Any] = {
        "trt_fp16_enable": bool(fp16_enable),
        "trt_timing_cache_enable": bool(timing_cache_enable),
        "trt_engine_cache_enable": bool(engine_cache_enable),
    }
    if int8_enable:
        options["trt_int8_enable"] = True
    if timing_cache_enable:
        timing_dir = base_dir / "timing_cache"
        timing_dir.mkdir(parents=True, exist_ok=True)
        options["trt_timing_cache_path"] = str(timing_dir)
    if engine_cache_enable:
        engine_dir = base_dir / "engine_cache"
        engine_dir.mkdir(parents=True, exist_ok=True)
        options["trt_engine_cache_path"] = str(engine_dir)
    if extra_options is not None:
        for key, value in extra_options.items():
            options[str(key)] = value
    return options


def _graph_qdq_ops(graph: Any) -> tuple[bool, bool]:
    has_q = False
    has_dq = False
    for node in graph.node:
        if node.op_type == "QuantizeLinear":
            has_q = True
        elif node.op_type == "DequantizeLinear":
            has_dq = True
        if has_q and has_dq:
            return True, True
        for attr in node.attribute:
            if attr.HasField("g"):
                sq, sdq = _graph_qdq_ops(attr.g)
                has_q = has_q or sq
                has_dq = has_dq or sdq
            for sub_g in attr.graphs:
                sq, sdq = _graph_qdq_ops(sub_g)
                has_q = has_q or sq
                has_dq = has_dq or sdq
            if has_q and has_dq:
                return True, True
    return has_q, has_dq


def onnx_has_explicit_qdq(model_or_path: ModelProto | Path | str | bytes) -> bool:
    """Return ``True`` iff *model_or_path* contains both ``QuantizeLinear`` and ``DequantizeLinear``.

    TensorRT 10 treats networks with explicit Q+DQ pairs as explicit-quantization
    graphs (no calibrator required). Setting ``trt_int8_enable=True`` on a graph
    without explicit Q+DQ enters implicit calibration mode and fails engine build.
    """
    import onnx

    if isinstance(model_or_path, ModelProto):
        model = model_or_path
    elif isinstance(model_or_path, (bytes, bytearray)):
        model = onnx.load_from_string(bytes(model_or_path))
    else:
        path = Path(model_or_path)
        if not path.is_file():
            return False
        model = onnx.load(str(path), load_external_data=False)
    has_q, has_dq = _graph_qdq_ops(model.graph)
    if has_q and has_dq:
        return True
    for func in getattr(model, "functions", ()):
        fq, fdq = _graph_qdq_ops(func)
        has_q = has_q or fq
        has_dq = has_dq or fdq
        if has_q and has_dq:
            return True
    return False


def adjust_trt_providers_for_model(
    providers: Sequence[Any],
    model_or_path: ModelProto | Path | str | bytes,
) -> list[Any]:
    """Enable ``trt_int8_enable`` per model only when explicit Q+DQ nodes are present.

    Isolates explicit-QDQ engines under ``<trt_engine_cache_path>/qdq`` so FP16
    and INT8 engines never collide while keeping ``trt_timing_cache_path`` shared.
    """
    adjusted: list[Any] = []
    cached_qdq: bool | None = None
    for entry in providers:
        if (
            isinstance(entry, (tuple, list))
            and len(entry) == 2
            and str(entry[0]) == "TensorrtExecutionProvider"
            and isinstance(entry[1], Mapping)
            and entry[1].get("trt_int8_enable")
        ):
            if cached_qdq is None:
                cached_qdq = onnx_has_explicit_qdq(model_or_path)
            opts = dict(entry[1])
            if cached_qdq:
                opts["trt_int8_enable"] = True
                raw_ec = opts.get("trt_engine_cache_path")
                if raw_ec:
                    qdq_ec = Path(str(raw_ec)) / "qdq"
                    qdq_ec.mkdir(parents=True, exist_ok=True)
                    opts["trt_engine_cache_path"] = str(qdq_ec)
            else:
                opts["trt_int8_enable"] = False
            adjusted.append(("TensorrtExecutionProvider", opts))
        else:
            adjusted.append(entry)
    return adjusted


def ponnx_has_int8_qdq_candidates(model: ModelProto) -> bool:
    """Return ``True`` if any ``ChoiceSite`` advertises ``int8_static_qdq`` or Q/DQ ops."""
    for node in model.graph.node:
        if node.op_type != CHOICE_SITE_OP or node.domain != PONNX_DOMAIN:
            continue
        meta_attr = next(
            (attr for attr in node.attribute if attr.name == "candidate_meta_json"),
            None,
        )
        if meta_attr is not None:
            for raw_meta in meta_attr.strings:
                try:
                    parsed = json.loads(raw_meta.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    continue
                if isinstance(parsed, dict) and parsed.get("precision") in (
                    "int8_static_qdq",
                    "int8_qdq",
                ):
                    return True
        cands_attr = next(
            (attr for attr in node.attribute if attr.name == "candidates"),
            None,
        )
        if cands_attr is not None:
            for cand_g in cands_attr.graphs:
                if any(n.op_type in ("QuantizeLinear", "DequantizeLinear") for n in cand_g.node):
                    return True
    return False


def _graph_has_trt_unsupported_op(graph: Any) -> bool:
    for node in graph.node:
        if node.op_type in _TRT_UNSUPPORTED_OR_FALLBACK_OPS:
            return True
        for attr in node.attribute:
            if attr.HasField("g") and _graph_has_trt_unsupported_op(attr.g):
                return True
            if attr.graphs and any(_graph_has_trt_unsupported_op(g) for g in attr.graphs):
                return True
    return False


def _has_trt_unsupported_op(model: ModelProto) -> bool:
    if _graph_has_trt_unsupported_op(model.graph):
        return True
    return any(_graph_has_trt_unsupported_op(func) for func in getattr(model, "functions", ()))


def _is_non_tanh_gelu(node: Any) -> bool:
    if node.op_type != "Gelu":
        return False
    for attr in node.attribute:
        if attr.name == "approximate":
            raw = attr.s.decode("utf-8") if isinstance(attr.s, (bytes, bytearray)) else str(attr.s)
            return raw != "tanh"
    return True


def _score_graph_trt(
    graph: Any,
    *,
    reformat_penalty: float,
    cast_penalty: float,
    epilogue_rebate: float,
    unsupported_op_penalty: float,
    erf_penalty: float = 20.0,
) -> float:
    nodes = list(graph.node)
    producer_by_tensor: dict[str, str] = {}
    consumer_count: dict[str, int] = {}
    for node in nodes:
        for out in node.output:
            if out:
                producer_by_tensor[out] = node.op_type
        for inp in node.input:
            if inp:
                consumer_count[inp] = consumer_count.get(inp, 0) + 1

    score = float(len(nodes))
    for node in nodes:
        op = node.op_type
        if op == "Cast":
            score += cast_penalty
        if op == "Erf" or _is_non_tanh_gelu(node):
            score += erf_penalty
        if op in _TRT_UNSUPPORTED_OR_FALLBACK_OPS:
            score += unsupported_op_penalty
        if op in _TRT_REFORMAT_CONSUMER_OPS:
            for inp in node.input:
                if producer_by_tensor.get(inp) in _TRT_REFORMAT_PRODUCER_OPS:
                    score += reformat_penalty
        if op in _TRT_EPILOGUE_CONSUMER_OPS:
            for inp in node.input:
                if (
                    producer_by_tensor.get(inp) in _TRT_EPILOGUE_PRODUCER_OPS
                    and consumer_count.get(inp, 0) == 1
                ):
                    score -= epilogue_rebate
        for attr in node.attribute:
            if attr.HasField("g"):
                score += _score_graph_trt(
                    attr.g,
                    reformat_penalty=reformat_penalty,
                    cast_penalty=cast_penalty,
                    epilogue_rebate=epilogue_rebate,
                    unsupported_op_penalty=unsupported_op_penalty,
                    erf_penalty=erf_penalty,
                )
            for sub_g in attr.graphs:
                score += _score_graph_trt(
                    sub_g,
                    reformat_penalty=reformat_penalty,
                    cast_penalty=cast_penalty,
                    epilogue_rebate=epilogue_rebate,
                    unsupported_op_penalty=unsupported_op_penalty,
                    erf_penalty=erf_penalty,
                )
    return score


def score_trt_candidate(
    model: ModelProto,
    *,
    prior_latency_ms: float | None = None,
    reformat_penalty: float = 2.0,
    cast_penalty: float = 1.5,
    epilogue_rebate: float = 2.0,
    unsupported_op_penalty: float = 100.0,
    erf_penalty: float = 20.0,
) -> float:
    """Return a deterministic lower-is-better structural surrogate score for TRT Myelin.

    Purely structural (node/reformat/cast/erf/fallback counts) so latency units (ms)
    are never added to dimensionless node counts. ``prior_latency_ms`` is kept
    for signature compatibility and used lexicographically inside
    :func:`prune_trt_candidates`.
    """
    _ = prior_latency_ms
    total = _score_graph_trt(
        model.graph,
        reformat_penalty=reformat_penalty,
        cast_penalty=cast_penalty,
        epilogue_rebate=epilogue_rebate,
        unsupported_op_penalty=unsupported_op_penalty,
        erf_penalty=erf_penalty,
    )
    for func in getattr(model, "functions", ()):
        total += _score_graph_trt(
            func,
            reformat_penalty=reformat_penalty,
            cast_penalty=cast_penalty,
            epilogue_rebate=epilogue_rebate,
            unsupported_op_penalty=unsupported_op_penalty,
            erf_penalty=erf_penalty,
        )
    return total


def _collect_graph_precision_signals(graph: Any) -> tuple[set[str], set[int]]:
    from onnx import TensorProto

    ops: set[str] = set()
    dtypes: set[int] = set()
    for vi in (
        *getattr(graph, "input", ()),
        *getattr(graph, "value_info", ()),
        *getattr(graph, "output", ()),
    ):
        if not hasattr(vi, "type"):
            continue
        et = vi.type.tensor_type.elem_type
        if et in (TensorProto.FLOAT16, TensorProto.BFLOAT16):
            dtypes.add(int(et))
    for init in getattr(graph, "initializer", ()):
        if init.data_type in (TensorProto.FLOAT16, TensorProto.BFLOAT16):
            dtypes.add(int(init.data_type))
    for node in graph.node:
        ops.add(node.op_type)
        if node.op_type == "Cast":
            for attr in node.attribute:
                if attr.name == "to" and attr.i in (TensorProto.FLOAT16, TensorProto.BFLOAT16):
                    dtypes.add(int(attr.i))
        for attr in node.attribute:
            if attr.HasField("g"):
                sub_ops, sub_dts = _collect_graph_precision_signals(attr.g)
                ops.update(sub_ops)
                dtypes.update(sub_dts)
            for sub_g in attr.graphs:
                sub_ops, sub_dts = _collect_graph_precision_signals(sub_g)
                ops.update(sub_ops)
                dtypes.update(sub_dts)
    return ops, dtypes


def _candidate_precision_tag(model: ModelProto, meta: Mapping[str, Any] | None = None) -> str:
    from onnx import TensorProto

    if meta is not None:
        raw = meta.get("precision")
        if isinstance(raw, str) and raw:
            return raw
    ops, dtypes = _collect_graph_precision_signals(model.graph)
    for func in getattr(model, "functions", ()):
        f_ops, f_dts = _collect_graph_precision_signals(func)
        ops.update(f_ops)
        dtypes.update(f_dts)
    if "QuantizeLinear" in ops or "DequantizeLinear" in ops:
        return "int8_static_qdq"
    if "DynamicQuantizeLinear" in ops or "MatMulInteger" in ops:
        return "int8_dynamic"
    if TensorProto.BFLOAT16 in dtypes and TensorProto.FLOAT16 not in dtypes:
        return "bf16"
    if TensorProto.FLOAT16 in dtypes:
        return "fp16"
    if "Cast" in ops:
        return "reduced_fp"
    return "fp32"


_TRT_PURE_INT_DTYPES: frozenset[int] = frozenset({6, 7, 9})  # INT32, INT64, BOOL
_TRT_HEAVY_COMPUTE_OPS: frozenset[str] = frozenset(
    {
        "MatMul",
        "Gemm",
        "Conv",
        "ConvTranspose",
        "MatMulInteger",
        "ConvInteger",
        "QLinearMatMul",
        "QLinearConv",
    }
)


def _candidate_diversity_key(
    model: ModelProto,
    meta: Mapping[str, Any] | None = None,
) -> tuple[str, bool, str]:
    prec = _candidate_precision_tag(model, meta)
    trt_struct_tag = str(meta.get("trt_structural") or "") if meta is not None else ""
    is_struct = bool(
        meta is not None
        and (
            trt_struct_tag
            or meta.get("precision_source") == "structural"
            or meta.get("dialect") == "fp32_struct"
        )
    )
    return prec, is_struct, trt_struct_tag


def _is_pure_integer_shape_model(model: ModelProto) -> bool:
    """Return ``True`` for shape/control subgraphs with only INT32/INT64/BOOL IO."""
    graph = model.graph
    init_names = {init.name for init in graph.initializer if init.name}
    act_inputs = [vi for vi in graph.input if vi.name not in init_names]
    outputs = list(graph.output)
    if not act_inputs or not outputs:
        return False
    for vi in (*act_inputs, *outputs):
        elem_type = int(vi.type.tensor_type.elem_type)
        if elem_type not in _TRT_PURE_INT_DTYPES:
            return False
    return not any(n.op_type in _TRT_HEAVY_COMPUTE_OPS for n in graph.node)


def prune_trt_candidates(
    candidates_by_group: Mapping[str, Sequence[ModelProto]],
    *,
    max_candidates_per_group: int | None = DEFAULT_TRT_MAX_CANDIDATES_PER_GROUP,
    warm_start_priors: Any | None = None,
    candidate_meta_by_group: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
) -> tuple[dict[str, list[int]], dict[str, dict[int, float]]]:
    """Rank and prune choice-group candidates using TRT structural cost before engine builds.

    Ranks lexicographically by ``(has_unsupported_op, has_no_prior, prior_ms, structural_score, idx)``
    so milliseconds are never mixed with node counts. Always retains baseline
    candidate ``0`` in every group so the monotonicity floor and parity
    reference remain intact. When pruning, preserves distinct legal precision
    families first so default ``max_candidates_per_group`` does not blindly
    drop all alternate precisions.
    """
    if max_candidates_per_group is not None and (
        isinstance(max_candidates_per_group, bool)
        or not isinstance(max_candidates_per_group, int)
        or max_candidates_per_group < 1
    ):
        raise ValueError(
            f"max_candidates_per_group must be an integer >= 1 or None, got {max_candidates_per_group!r}"
        )

    prior_lats_all = (
        getattr(warm_start_priors, "predicted_latency_ms", {})
        if warm_start_priors is not None
        else {}
    )
    allowed_indices: dict[str, list[int]] = {}
    scores_by_group: dict[str, dict[int, float]] = {}

    for group_id, cand_models in candidates_by_group.items():
        num_cands = len(cand_models)
        if num_cands == 0:
            allowed_indices[group_id] = []
            scores_by_group[group_id] = {}
            continue

        if num_cands > 1 and _is_pure_integer_shape_model(cand_models[0]):
            scores_by_group[group_id] = {idx: score_trt_candidate(cm) for idx, cm in enumerate(cand_models)}
            allowed_indices[group_id] = [0]
            continue

        group_priors = prior_lats_all.get(group_id, {})
        group_meta = (
            candidate_meta_by_group.get(group_id, ())
            if candidate_meta_by_group is not None
            else ()
        )
        group_scores: dict[int, float] = {}
        rank_keys: dict[int, tuple[int, int, float, float, int]] = {}
        for idx, cand_model in enumerate(cand_models):
            raw_prior = group_priors.get(idx)
            prior_val = (
                float(raw_prior)
                if raw_prior is not None and not isinstance(raw_prior, bool)
                else float("inf")
            )
            has_valid_prior = math.isfinite(prior_val) and prior_val > 0.0
            s_score = score_trt_candidate(cand_model)
            group_scores[idx] = s_score
            rank_keys[idx] = (
                1 if _has_trt_unsupported_op(cand_model) else 0,
                0 if has_valid_prior else 1,
                prior_val if has_valid_prior else 0.0,
                s_score,
                idx,
            )
        scores_by_group[group_id] = group_scores

        ranked = sorted(range(num_cands), key=lambda idx: rank_keys[idx])
        if max_candidates_per_group is None or num_cands <= max_candidates_per_group:
            allowed_indices[group_id] = ranked
            continue

        if max_candidates_per_group == 1:
            allowed_indices[group_id] = [0]
            continue

        kept: list[int] = [0]
        seen_keys: set[tuple[str, bool, str]] = {
            _candidate_diversity_key(
                cand_models[0], group_meta[0] if len(group_meta) > 0 else None
            )
        }
        # Pass 0: retain distinct profiler-targeted trt_structural candidates first
        # so generic e-graph fp32_struct candidates cannot evict them.
        for idx in ranked:
            if len(kept) >= max_candidates_per_group:
                break
            if idx == 0 or idx >= len(group_meta):
                continue
            if not group_meta[idx].get("trt_structural"):
                continue
            cand_key = _candidate_diversity_key(cand_models[idx], group_meta[idx])
            if cand_key not in seen_keys:
                kept.append(idx)
                seen_keys.add(cand_key)
        # Pass 1: keep the best candidate from each remaining
        # (precision_family, is_structural, trt_structural_tag) bucket.
        for idx in ranked:
            if len(kept) >= max_candidates_per_group:
                break
            if idx == 0 or idx in kept:
                continue
            cand_key = _candidate_diversity_key(
                cand_models[idx], group_meta[idx] if idx < len(group_meta) else None
            )
            if cand_key not in seen_keys:
                kept.append(idx)
                seen_keys.add(cand_key)
        # Pass 2: fill remaining slots by rank order.
        for idx in ranked:
            if len(kept) >= max_candidates_per_group:
                break
            if idx == 0 or idx in kept:
                continue
            kept.append(idx)
        allowed_indices[group_id] = kept

    return allowed_indices, scores_by_group


def _extract_precision_indices(ponnx_model: ModelProto, target_precision: str) -> dict[str, int]:
    """Return the first candidate index matching *target_precision* per choice group."""
    found: dict[str, int] = {}
    for node in ponnx_model.graph.node:
        if node.op_type != CHOICE_SITE_OP or node.domain != PONNX_DOMAIN:
            continue
        group_id = next(
            (attr.s.decode("utf-8") for attr in node.attribute if attr.name == "choice_group_id"),
            "",
        )
        if not group_id or group_id in found:
            continue
        meta_attr = next(
            (attr for attr in node.attribute if attr.name == "candidate_meta_json"),
            None,
        )
        if meta_attr is None:
            continue
        for idx, raw_meta in enumerate(meta_attr.strings):
            try:
                parsed = json.loads(raw_meta.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                continue
            if isinstance(parsed, dict) and parsed.get("precision") == target_precision:
                found[group_id] = idx
                break
    return found


def _extract_structural_precision_indices(
    ponnx_model: ModelProto,
    target_precision: str | None,
) -> dict[str, int]:
    """Return best structural-first candidate index matching *target_precision* per group."""
    found: dict[str, int] = {}
    for node in ponnx_model.graph.node:
        if node.op_type != CHOICE_SITE_OP or node.domain != PONNX_DOMAIN:
            continue
        group_id = next(
            (attr.s.decode("utf-8") for attr in node.attribute if attr.name == "choice_group_id"),
            "",
        )
        if not group_id or group_id in found:
            continue
        meta_attr = next(
            (attr for attr in node.attribute if attr.name == "candidate_meta_json"),
            None,
        )
        if meta_attr is None:
            continue
        best_struct: int | None = None
        best_trt_struct: int | None = None
        best_generic_struct: int | None = None
        best_base: int | None = None
        for idx, raw_meta in enumerate(meta_attr.strings):
            try:
                parsed = json.loads(raw_meta.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                continue
            if not isinstance(parsed, dict):
                continue
            if target_precision is None:
                if best_trt_struct is None and parsed.get("trt_structural"):
                    best_trt_struct = idx
                elif best_generic_struct is None and parsed.get("dialect") == "fp32_struct":
                    best_generic_struct = idx
                continue
            if (
                best_struct is None
                and parsed.get("precision") == target_precision
                and parsed.get("precision_source") == "structural"
            ):
                best_struct = idx
            elif (
                target_precision == "fp16"
                and best_trt_struct is None
                and parsed.get("trt_structural")
            ):
                best_trt_struct = idx
            elif best_base is None and parsed.get("precision") == target_precision:
                best_base = idx
        picked = best_struct if best_struct is not None else (
            best_trt_struct if best_trt_struct is not None else (
                best_generic_struct if best_generic_struct is not None else best_base
            )
        )
        if picked is not None:
            found[group_id] = picked
    return found


def extract_trt_boundary_seeds(
    ponnx_model: ModelProto,
    candidates_by_group: Mapping[str, Sequence[ModelProto]],
    *,
    scores_by_group: Mapping[str, Mapping[int, float]] | None = None,
    allowed_candidates_by_group: Mapping[str, Sequence[int]] | None = None,
) -> list[dict[str, int]]:
    """Build TRT-aware fusion boundary seeds for Stage-2 whole-graph resolution.

    Emits deduplicated seeds in priority order:
    1. Lowest-cost structural Myelin seed per group.
    2. Structural + ``fp16`` seed (when structural variants exist).
    3. Structural + ``int8_static_qdq`` seed (when structural variants exist).
    4. Structural FP32 seed (e.g. ``dwsplit`` / ``reparam``).
    5. Uniform baseline ``fp16`` seed.
    6. Uniform baseline ``int8_static_qdq`` seed.
    """
    if not candidates_by_group:
        return []

    seeds: list[dict[str, int]] = []
    seen: set[tuple[tuple[str, int], ...]] = set()
    ordered_groups = list(candidates_by_group.keys())

    def _add_seed(seed: dict[str, int]) -> None:
        if all(val == 0 for val in seed.values()):
            return
        key = tuple((gid, seed[gid]) for gid in ordered_groups)
        if key not in seen:
            seen.add(key)
            seeds.append(seed)

    def _filter_seed(prec_indices: Mapping[str, int]) -> dict[str, int]:
        out_seed: dict[str, int] = {}
        for gid in ordered_groups:
            candidate_idx = prec_indices.get(gid, 0)
            allowed = (
                {int(i) for i in allowed_candidates_by_group[gid]}
                if allowed_candidates_by_group is not None and gid in allowed_candidates_by_group
                else None
            )
            out_seed[gid] = (
                0 if (allowed is not None and candidate_idx not in allowed) else candidate_idx
            )
        return out_seed

    # 1. Pure trt_structural seed FIRST (e.g. dwsplit/reparam/gelu_tanh lowered
    #    directly by TRT fp16_enable=True with zero extra Cast barriers).
    s_fp32_indices = _extract_structural_precision_indices(ponnx_model, None)
    if s_fp32_indices:
        _add_seed(_filter_seed(s_fp32_indices))

    # 2. Structural + precision seeds (struct+fp16, struct+int8_static_qdq).
    for target_prec in ("fp16", "int8_static_qdq"):
        s_indices = _extract_structural_precision_indices(ponnx_model, target_prec)
        if s_indices:
            _add_seed(_filter_seed(s_indices))

    # 3. Per-group lowest TRT surrogate cost within allowed candidates.
    min_boundary_seed: dict[str, int] = {}
    for gid in ordered_groups:
        cand_models = candidates_by_group[gid]
        allowed = (
            [int(i) for i in allowed_candidates_by_group[gid]]
            if allowed_candidates_by_group is not None and gid in allowed_candidates_by_group
            else list(range(len(cand_models)))
        )
        if not allowed:
            min_boundary_seed[gid] = 0
            continue
        group_scores = (
            scores_by_group[gid]
            if scores_by_group is not None and gid in scores_by_group
            else {idx: score_trt_candidate(cand_models[idx]) for idx in allowed}
        )
        best_idx = min(allowed, key=lambda idx: (group_scores.get(idx, float("inf")), idx))
        min_boundary_seed[gid] = best_idx
    _add_seed(min_boundary_seed)

    # 4. Uniform baseline FP16 and INT8 static QDQ seeds when metadata declares them.
    for target_prec in ("fp16", "int8_static_qdq"):
        prec_indices = _extract_precision_indices(ponnx_model, target_prec)
        if prec_indices:
            _add_seed(_filter_seed(prec_indices))

    return seeds


def build_analytical_trt_stage1(
    group_ids: Sequence[str],
    allowed_candidates_by_group: Mapping[str, Sequence[int]] | None,
    trt_scores: Mapping[str, Mapping[int, float]] | None,
    candidates_by_group: Mapping[str, Sequence[ModelProto]] | None = None,
) -> Any:
    """Build a zero-engine-build analytical Stage-1 result ranked by TRT structural score.

    Avoids starving Stage-2 under TensorRT's per-engine build time budget: all
    groups start at baseline ``0`` so Stage-2 evaluates ``s2_base`` followed
    immediately by the structural-first TRT boundary seeds sharing one timing cache.
    """
    from markat.resolve.screener import Stage1ScreeningResult

    ordered = list(group_ids)
    n_groups = max(1, len(ordered))
    uniform_share = 1.0 / float(n_groups)
    winners: dict[str, int] = {}
    rankings: dict[str, list[int]] = {}
    shares: dict[str, float] = {}
    for gid in ordered:
        if allowed_candidates_by_group is not None and gid in allowed_candidates_by_group:
            pool = [int(i) for i in allowed_candidates_by_group[gid]]
        elif candidates_by_group is not None and gid in candidates_by_group:
            pool = list(range(len(candidates_by_group[gid])))
        else:
            pool = [0]
        g_scores = trt_scores.get(gid, {}) if trt_scores is not None else {}
        if g_scores:
            ranked = sorted(pool, key=lambda idx: (g_scores.get(idx, float("inf")), idx))
        else:
            ranked = pool
        winners[gid] = 0 if (0 in pool or not pool) else pool[0]
        rankings[gid] = ranked
        shares[gid] = uniform_share
    return Stage1ScreeningResult(
        winner_choices=winners,
        rankings=rankings,
        relative_latency_shares=shares,
    )
