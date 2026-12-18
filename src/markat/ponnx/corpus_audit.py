# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Corpus & real-model ``.ponnx`` parity harness and deterministic gap audit."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
import dataclasses
from dataclasses import dataclass, field
import math
import re
from typing import Any

import numpy as np
from onnx import ModelProto
import onnxruntime as ort
import torch
import torch.nn as nn

from markat.benchmark.oracle import OrtEpOracle, RuntimeOracle
from markat.config import SimplificationConfig
from markat.ponnx.exporter import export_ponnx
from markat.ponnx.schema import validate_ponnx
from markat.report import SimplificationReport
from markat.resolve.pipeline import resolve_ponnx, synthesize_ponnx_input_feed
from markat.simplifier import MarkatSimplifier

__all__ = [
    "AuditModelSpec",
    "CorpusGapReport",
    "ModelAuditResult",
    "audit_model",
    "format_gap_report_markdown",
    "run_corpus_audit",
]

_UNSUPPORTED_OP_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"Unsupported module type in baseline subgraph:\s*([A-Za-z0-9_.\-]+)"),
    re.compile(r"Unsupported call_function in baseline subgraph:\s*([A-Za-z0-9_.\-<>]+)"),
    re.compile(r"Unsupported call_method in baseline subgraph:\s*([A-Za-z0-9_.\-]+)"),
    re.compile(r"Unsupported FX op in baseline subgraph:\s*([A-Za-z0-9_.\-]+)"),
    re.compile(r"Unsupported op[:\s]+([A-Za-z0-9_.\-]+)"),
)


@dataclass(frozen=True)
class AuditModelSpec:
    """Specification for one model in a ``.ponnx`` parity & gap audit."""

    name: str
    family: str
    config_kind: str
    seed: int
    build: Callable[[], nn.Module]
    inputs: tuple[torch.Tensor, ...]
    config: SimplificationConfig
    dynamic_shapes: Any = None


@dataclass(frozen=True)
class ModelAuditResult:
    """Deterministic parity and gap-audit result for a single model."""

    name: str
    family: str
    config_kind: str
    passed: bool
    stage_reached: str
    legacy_rewrite_count: int = 0
    unified_rewrite_count: int = 0
    legacy_rules: dict[str, int] = field(default_factory=dict)
    unified_rules: dict[str, int] = field(default_factory=dict)
    missed_rewrites: tuple[str, ...] = ()
    legacy_node_count: int = 0
    unified_node_count: int = 0
    choice_site_count: int = 0
    choice_group_count: int = 0
    total_candidates: int = 0
    option0_zero_regression: bool | None = None
    ort_max_abs_diff: float | None = None
    ort_sqnr_db: float | None = None
    ort_cosine: float | None = None
    unsupported_ops: tuple[str, ...] = ()
    failure_category: str | None = None
    error_type: str | None = None
    error_message: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize this model audit result to a JSON-compatible dict."""
        return {
            "name": self.name,
            "family": self.family,
            "config_kind": self.config_kind,
            "passed": self.passed,
            "stage_reached": self.stage_reached,
            "legacy_rewrite_count": self.legacy_rewrite_count,
            "unified_rewrite_count": self.unified_rewrite_count,
            "legacy_rules": dict(self.legacy_rules),
            "unified_rules": dict(self.unified_rules),
            "missed_rewrites": list(self.missed_rewrites),
            "legacy_node_count": self.legacy_node_count,
            "unified_node_count": self.unified_node_count,
            "choice_site_count": self.choice_site_count,
            "choice_group_count": self.choice_group_count,
            "total_candidates": self.total_candidates,
            "option0_zero_regression": self.option0_zero_regression,
            "ort_max_abs_diff": self.ort_max_abs_diff,
            "ort_sqnr_db": self.ort_sqnr_db,
            "ort_cosine": self.ort_cosine,
            "unsupported_ops": list(self.unsupported_ops),
            "failure_category": self.failure_category,
            "error_type": self.error_type,
            "error_message": self.error_message,
        }


@dataclass(frozen=True)
class CorpusGapReport:
    """Aggregated deterministic gap report across a set of audited models."""

    total_models: int
    passed_models: int
    failed_models: int
    passing_models: tuple[str, ...]
    results: tuple[ModelAuditResult, ...]
    unsupported_ops: dict[str, tuple[str, ...]]
    missed_rewrites: dict[str, tuple[str, ...]]
    export_failures: dict[str, str]
    ort_parity_failures: dict[str, str]

    def to_dict(self) -> dict[str, Any]:
        """Serialize the gap report to a JSON-compatible dictionary."""
        return {
            "total_models": self.total_models,
            "passed_models": self.passed_models,
            "failed_models": self.failed_models,
            "passing_models": list(self.passing_models),
            "unsupported_ops": {k: list(v) for k, v in self.unsupported_ops.items()},
            "missed_rewrites": {k: list(v) for k, v in self.missed_rewrites.items()},
            "export_failures": dict(self.export_failures),
            "ort_parity_failures": dict(self.ort_parity_failures),
            "results": [r.to_dict() for r in self.results],
        }


def _clamp_ir_version(model: ModelProto, max_ir_version: int = 10) -> None:
    if model.ir_version == 0 or model.ir_version > max_ir_version:
        model.ir_version = max_ir_version


def _rule_counts(report: SimplificationReport) -> dict[str, int]:
    counts = Counter((ev.phase, ev.rule_name) for ev in report.rewrites)
    return {f"{phase}:{rule}": count for (phase, rule), count in sorted(counts.items())}


_LEGACY_TO_UNIFIED_RULES: dict[str, frozenset[str]] = {
    "affine_folding:conv_bn_fusion": frozenset(
        {"conv_bn_fold", "conv_bn_fold_4arg", "conv_bn_fold_no_affine"}
    ),
    "affine_folding:linear_bn_fusion": frozenset(
        {"linear_bn_fold", "linear_bn_fold_4arg", "linear_bn_fold_no_affine"}
    ),
    "affine_folding:conv_transpose_bn_fusion": frozenset(
        {
            "conv_transpose_bn_fold",
            "conv_transpose_bn_fold_4arg",
            "conv_transpose_bn_fold_no_affine",
        }
    ),
    "affine_folding:layernorm_affine_absorption": frozenset(
        {"layernorm_affine_absorption", "layernorm_affine_absorption_no_bias"}
    ),
    "affine_folding:rmsnorm_affine_absorption": frozenset(
        {"rmsnorm_affine_absorption"}
    ),
    "affine_folding:per_channel_scale_fold": frozenset(
        {
            "per_channel_scale_linear_fold",
            "per_channel_scale_conv_fold",
            "trailing_scale_linear_fold",
            "trailing_scale_conv_fold",
        }
    ),
    "affine_folding:linear_bias_offset_fold": frozenset(
        {"film_linear_bias_offset_fold", "film_affine_fold"}
    ),
    "horizontal_fusion:sibling_linear_fusion": frozenset(
        {
            "horizontal_linear_fuse",
            "horizontal_linear_bias_fuse",
            "matmul_horizontal_fuse",
            "matmul_bias_horizontal_fuse",
        }
    ),
    "horizontal_fusion:sibling_conv_fusion": frozenset(
        {
            "horizontal_conv1d_fuse",
            "horizontal_conv1d_bias_fuse",
            "horizontal_conv2d_fuse",
            "horizontal_conv2d_bias_fuse",
        }
    ),
    "canonicalize:detach_elision": frozenset({"detach_elision"}),
    "structural_attention:eager_attention_to_sdpa": frozenset(
        {"decomposed_attn_to_sdpa", "decomposed_attn_masked_to_sdpa"}
    ),
    "structural_norms:decomposed_rmsnorm_to_fused_rms_norm": frozenset(
        {"decomposed_rms_to_rms_norm"}
    ),
    "structural_rope:rope_chunk_cat_to_computed_cat": frozenset(
        {"decomposed_rope_to_rope"}
    ),
    "robotics_multistream:isomorphic_stream_batch_vectorization": frozenset(
        {
            "multistream_zipper_linear_batch",
            "multistream_zipper_linear_bias_batch",
            "multistream_zipper_conv1d_batch",
            "multistream_zipper_conv1d_bias_batch",
            "multistream_zipper_conv2d_batch",
            "multistream_zipper_conv2d_bias_batch",
            "multistream_zipper_layer_norm_batch",
            "multistream_zipper_rms_norm_batch",
            "multistream_zipper_whole_block_batch",
        }
    ),
}


def _unified_tokens(unified_rules: Mapping[str, int]) -> set[str]:
    tokens: set[str] = set()
    for key, count in unified_rules.items():
        if count <= 0:
            continue
        _, _, rule_part = key.partition(":")
        for tok in rule_part.split("+"):
            if tok:
                tokens.add(tok)
    return tokens


def _compute_missed_rewrites(
    legacy_rules: Mapping[str, int],
    unified_rules: Mapping[str, int],
) -> tuple[str, ...]:
    tokens = _unified_tokens(unified_rules)
    missed: list[str] = []
    for key, legacy_count in sorted(legacy_rules.items()):
        if unified_rules.get(key, 0) >= legacy_count:
            continue
        equiv = _LEGACY_TO_UNIFIED_RULES.get(key)
        if equiv and (tokens & equiv):
            continue
        missed.append(key)
    return tuple(missed)


def _extract_unsupported_ops(error_msg: str) -> tuple[str, ...]:
    found: list[str] = []
    for pattern in _UNSUPPORTED_OP_PATTERNS:
        for match in pattern.finditer(error_msg):
            op_name = match.group(1).strip()
            if op_name and op_name not in found:
                found.append(op_name)
    return tuple(found)


def _make_unified_config(config: SimplificationConfig) -> SimplificationConfig:
    return dataclasses.replace(
        config,
        unified_egraph_mode=True,
        algebraic=dataclasses.replace(config.algebraic, unified_egraph_mode=True),
    )


def _make_legacy_config(config: SimplificationConfig) -> SimplificationConfig:
    return dataclasses.replace(
        config,
        unified_egraph_mode=False,
        algebraic=dataclasses.replace(config.algebraic, unified_egraph_mode=False),
    )


def _build_onnx_input_feed(
    ponnx_model: ModelProto,
    inputs: tuple[torch.Tensor, ...],
) -> dict[str, np.ndarray]:
    init_names = {init.name for init in ponnx_model.graph.initializer if init.name}
    graph_inputs = [vi for vi in ponnx_model.graph.input if vi.name not in init_names]
    if len(graph_inputs) != len(inputs):
        return synthesize_ponnx_input_feed(ponnx_model)
    return {
        vi.name: tensor.detach().cpu().numpy()
        for vi, tensor in zip(graph_inputs, inputs)
    }


def _flatten_tensors(output: Any) -> list[torch.Tensor]:
    if isinstance(output, torch.Tensor):
        return [output]
    if isinstance(output, (tuple, list)):
        out: list[torch.Tensor] = []
        for item in output:
            out.extend(_flatten_tensors(item))
        return out
    return []


def _compute_sqnr_db(ref: np.ndarray, cand: np.ndarray) -> float:
    ref_f = ref.astype(np.float64).reshape(-1)
    cand_f = cand.astype(np.float64).reshape(-1)
    noise_power = float(np.sum((ref_f - cand_f) ** 2))
    signal_power = float(np.sum(ref_f**2))
    if noise_power == 0.0:
        return float("inf")
    if signal_power == 0.0:
        return float("-inf")
    return 10.0 * math.log10(signal_power / noise_power)


def _compute_cosine(ref: np.ndarray, cand: np.ndarray) -> float:
    ref_f = ref.astype(np.float64).reshape(-1)
    cand_f = cand.astype(np.float64).reshape(-1)
    ref_norm = float(np.linalg.norm(ref_f))
    cand_norm = float(np.linalg.norm(cand_f))
    if ref_norm <= 1e-12 or cand_norm <= 1e-12:
        return 1.0 if float(np.linalg.norm(ref_f - cand_f)) <= 1e-12 else 0.0
    return float(np.dot(ref_f, cand_f) / (ref_norm * cand_norm))


def _evaluate_ort_parity(
    pt_model: nn.Module,
    onnx_model: ModelProto,
    inputs: tuple[torch.Tensor, ...],
    *,
    atol: float,
    rtol: float,
    min_sqnr_db: float,
    min_cosine: float,
) -> tuple[bool, float, float, float, str | None]:
    pt_model.eval()
    with torch.no_grad():
        pt_out = pt_model(*inputs)
    pt_tensors = _flatten_tensors(pt_out)
    if not pt_tensors:
        return False, float("inf"), float("-inf"), 0.0, "PyTorch model produced no tensor outputs"

    sess = ort.InferenceSession(
        onnx_model.SerializeToString(),
        providers=["CPUExecutionProvider"],
    )
    feed = _build_onnx_input_feed(onnx_model, inputs)
    ort_outs = sess.run(None, feed)
    if len(ort_outs) != len(pt_tensors):
        return (
            False,
            float("inf"),
            float("-inf"),
            0.0,
            f"Output count mismatch: ORT={len(ort_outs)} vs PyTorch={len(pt_tensors)}",
        )

    max_abs_diff = 0.0
    worst_sqnr = float("inf")
    worst_cos = 1.0
    for pt_t, ort_arr in zip(pt_tensors, ort_outs):
        ref_arr = pt_t.detach().cpu().numpy()
        cand_arr = np.asarray(ort_arr)
        if ref_arr.shape != cand_arr.shape:
            return (
                False,
                float("inf"),
                float("-inf"),
                0.0,
                f"Shape mismatch: ORT={cand_arr.shape} vs PyTorch={ref_arr.shape}",
            )
        diff = float(np.max(np.abs(ref_arr - cand_arr))) if ref_arr.size else 0.0
        max_abs_diff = max(max_abs_diff, diff)
        worst_sqnr = min(worst_sqnr, _compute_sqnr_db(ref_arr, cand_arr))
        worst_cos = min(worst_cos, _compute_cosine(ref_arr, cand_arr))
        if not np.allclose(cand_arr, ref_arr, rtol=rtol, atol=atol):
            return (
                False,
                max_abs_diff,
                worst_sqnr,
                worst_cos,
                f"allclose failed: max_abs_diff={max_abs_diff:.6g} > atol={atol}, rtol={rtol}",
            )

    if worst_sqnr < min_sqnr_db:
        return (
            False,
            max_abs_diff,
            worst_sqnr,
            worst_cos,
            f"SQNR {worst_sqnr:.2f} dB < {min_sqnr_db:.2f} dB",
        )
    if worst_cos < min_cosine:
        return (
            False,
            max_abs_diff,
            worst_sqnr,
            worst_cos,
            f"Cosine similarity {worst_cos:.6f} < {min_cosine:.6f}",
        )
    return True, max_abs_diff, worst_sqnr, worst_cos, None


def audit_model(
    spec: AuditModelSpec,
    *,
    oracle: RuntimeOracle | None = None,
    max_k: int = 3,
    budget: int = 4,
    atol: float = 1e-3,
    rtol: float = 1e-3,
    min_sqnr_db: float = 20.0,
    min_cosine: float = 0.99,
    clamp_ir_version: int = 10,
) -> ModelAuditResult:
    """Run one model through legacy vs unified simplify, .ponnx export, resolve, and ORT parity."""
    active_oracle: RuntimeOracle = (
        oracle
        if oracle is not None
        else OrtEpOracle(
            providers=["CPUExecutionProvider"],
            adaptive_warmup=False,
            warmup_cv_threshold=0.5,
        )
    )

    legacy_cfg = _make_legacy_config(spec.config)
    unified_cfg = _make_unified_config(spec.config)

    legacy_rules: dict[str, int] = {}
    legacy_rewrite_count = 0
    legacy_node_count = 0
    try:
        torch.manual_seed(spec.seed)
        model_leg = spec.build().eval()
        gm_leg, rep_leg = MarkatSimplifier(legacy_cfg).simplify(
            model_leg,
            example_inputs=spec.inputs,
            dynamic_shapes=spec.dynamic_shapes,
        )
        legacy_rules = _rule_counts(rep_leg)
        legacy_rewrite_count = len(rep_leg.rewrites)
        legacy_node_count = len(gm_leg.graph.nodes)
    except Exception as exc:
        return ModelAuditResult(
            name=spec.name,
            family=spec.family,
            config_kind=spec.config_kind,
            passed=False,
            stage_reached="legacy_simplify",
            failure_category="simplify_failures",
            error_type=type(exc).__name__,
            error_message=str(exc),
        )

    unified_rules: dict[str, int] = {}
    unified_rewrite_count = 0
    unified_node_count = 0
    try:
        torch.manual_seed(spec.seed)
        model_uni = spec.build().eval()
        gm_uni, rep_uni = MarkatSimplifier(unified_cfg).simplify(
            model_uni,
            example_inputs=spec.inputs,
            dynamic_shapes=spec.dynamic_shapes,
        )
        unified_rules = _rule_counts(rep_uni)
        unified_rewrite_count = len(rep_uni.rewrites)
        unified_node_count = len(gm_uni.graph.nodes)
    except Exception as exc:
        return ModelAuditResult(
            name=spec.name,
            family=spec.family,
            config_kind=spec.config_kind,
            passed=False,
            stage_reached="unified_simplify",
            legacy_rewrite_count=legacy_rewrite_count,
            legacy_rules=legacy_rules,
            legacy_node_count=legacy_node_count,
            failure_category="simplify_failures",
            error_type=type(exc).__name__,
            error_message=str(exc),
        )

    missed_rewrites = _compute_missed_rewrites(legacy_rules, unified_rules)

    try:
        ponnx_model, exp_rep = export_ponnx(gm_uni, spec.inputs, max_k=max_k)
        _clamp_ir_version(ponnx_model, max_ir_version=clamp_ir_version)
        val_rep = validate_ponnx(ponnx_model, raise_on_error=True)
        assert val_rep.valid
    except Exception as exc:
        msg = str(exc)
        unsupported = _extract_unsupported_ops(msg)
        category = "unsupported_ops" if unsupported else "export_failures"
        return ModelAuditResult(
            name=spec.name,
            family=spec.family,
            config_kind=spec.config_kind,
            passed=False,
            stage_reached="export_ponnx",
            legacy_rewrite_count=legacy_rewrite_count,
            unified_rewrite_count=unified_rewrite_count,
            legacy_rules=legacy_rules,
            unified_rules=unified_rules,
            missed_rewrites=missed_rewrites,
            legacy_node_count=legacy_node_count,
            unified_node_count=unified_node_count,
            unsupported_ops=unsupported,
            failure_category=category,
            error_type=type(exc).__name__,
            error_message=msg,
        )

    try:
        feed = _build_onnx_input_feed(ponnx_model, spec.inputs)
        res = resolve_ponnx(
            ponnx_model,
            oracle=active_oracle,
            budget=budget,
            input_feed=feed,
            initial_iters=1,
            max_iters=2,
            warmup_iters=1,
            seed=spec.seed,
        )
        _clamp_ir_version(res.winning_model, max_ir_version=clamp_ir_version)
        zero_reg = (
            res.stage2_result.winning_stats.p50_ms
            <= res.stage2_result.baseline_stats.p50_ms
        )
    except Exception as exc:
        return ModelAuditResult(
            name=spec.name,
            family=spec.family,
            config_kind=spec.config_kind,
            passed=False,
            stage_reached="resolve_ponnx",
            legacy_rewrite_count=legacy_rewrite_count,
            unified_rewrite_count=unified_rewrite_count,
            legacy_rules=legacy_rules,
            unified_rules=unified_rules,
            missed_rewrites=missed_rewrites,
            legacy_node_count=legacy_node_count,
            unified_node_count=unified_node_count,
            choice_site_count=exp_rep.choice_site_count,
            choice_group_count=exp_rep.choice_group_count,
            total_candidates=exp_rep.total_candidates,
            failure_category="resolve_failures",
            error_type=type(exc).__name__,
            error_message=str(exc),
        )

    if not zero_reg:
        return ModelAuditResult(
            name=spec.name,
            family=spec.family,
            config_kind=spec.config_kind,
            passed=False,
            stage_reached="resolve_ponnx",
            legacy_rewrite_count=legacy_rewrite_count,
            unified_rewrite_count=unified_rewrite_count,
            legacy_rules=legacy_rules,
            unified_rules=unified_rules,
            missed_rewrites=missed_rewrites,
            legacy_node_count=legacy_node_count,
            unified_node_count=unified_node_count,
            choice_site_count=exp_rep.choice_site_count,
            choice_group_count=exp_rep.choice_group_count,
            total_candidates=exp_rep.total_candidates,
            option0_zero_regression=False,
            failure_category="option0_regression",
            error_type="Option0RegressionError",
            error_message=(
                f"winning p50 {res.stage2_result.winning_stats.p50_ms:.4f} ms > "
                f"baseline p50 {res.stage2_result.baseline_stats.p50_ms:.4f} ms"
            ),
        )

    try:
        torch.manual_seed(spec.seed)
        ref_model = spec.build().eval()
        ok, max_diff, sqnr_db, cos_sim, parity_err = _evaluate_ort_parity(
            ref_model,
            res.winning_model,
            spec.inputs,
            atol=atol,
            rtol=rtol,
            min_sqnr_db=min_sqnr_db,
            min_cosine=min_cosine,
        )
    except Exception as exc:
        return ModelAuditResult(
            name=spec.name,
            family=spec.family,
            config_kind=spec.config_kind,
            passed=False,
            stage_reached="ort_parity",
            legacy_rewrite_count=legacy_rewrite_count,
            unified_rewrite_count=unified_rewrite_count,
            legacy_rules=legacy_rules,
            unified_rules=unified_rules,
            missed_rewrites=missed_rewrites,
            legacy_node_count=legacy_node_count,
            unified_node_count=unified_node_count,
            choice_site_count=exp_rep.choice_site_count,
            choice_group_count=exp_rep.choice_group_count,
            total_candidates=exp_rep.total_candidates,
            option0_zero_regression=True,
            failure_category="ort_parity_failures",
            error_type=type(exc).__name__,
            error_message=str(exc),
        )

    if not ok:
        return ModelAuditResult(
            name=spec.name,
            family=spec.family,
            config_kind=spec.config_kind,
            passed=False,
            stage_reached="ort_parity",
            legacy_rewrite_count=legacy_rewrite_count,
            unified_rewrite_count=unified_rewrite_count,
            legacy_rules=legacy_rules,
            unified_rules=unified_rules,
            missed_rewrites=missed_rewrites,
            legacy_node_count=legacy_node_count,
            unified_node_count=unified_node_count,
            choice_site_count=exp_rep.choice_site_count,
            choice_group_count=exp_rep.choice_group_count,
            total_candidates=exp_rep.total_candidates,
            option0_zero_regression=True,
            ort_max_abs_diff=max_diff,
            ort_sqnr_db=sqnr_db,
            ort_cosine=cos_sim,
            failure_category="ort_parity_failures",
            error_type="OrtParityError",
            error_message=parity_err,
        )

    return ModelAuditResult(
        name=spec.name,
        family=spec.family,
        config_kind=spec.config_kind,
        passed=True,
        stage_reached="complete",
        legacy_rewrite_count=legacy_rewrite_count,
        unified_rewrite_count=unified_rewrite_count,
        legacy_rules=legacy_rules,
        unified_rules=unified_rules,
        missed_rewrites=missed_rewrites,
        legacy_node_count=legacy_node_count,
        unified_node_count=unified_node_count,
        choice_site_count=exp_rep.choice_site_count,
        choice_group_count=exp_rep.choice_group_count,
        total_candidates=exp_rep.total_candidates,
        option0_zero_regression=True,
        ort_max_abs_diff=max_diff,
        ort_sqnr_db=sqnr_db,
        ort_cosine=cos_sim,
    )


def run_corpus_audit(
    specs: Sequence[AuditModelSpec],
    *,
    oracle: RuntimeOracle | None = None,
    max_k: int = 3,
    budget: int = 4,
    atol: float = 1e-3,
    rtol: float = 1e-3,
    min_sqnr_db: float = 20.0,
    min_cosine: float = 0.99,
    clamp_ir_version: int = 10,
) -> CorpusGapReport:
    """Audit a sequence of models and aggregate deterministic gap buckets."""
    results: list[ModelAuditResult] = []
    unsupported_map: dict[str, list[str]] = defaultdict(list)
    missed_map: dict[str, list[str]] = defaultdict(list)
    export_failures: dict[str, str] = {}
    ort_parity_failures: dict[str, str] = {}
    passing: list[str] = []

    for spec in sorted(specs, key=lambda s: s.name):
        res = audit_model(
            spec,
            oracle=oracle,
            max_k=max_k,
            budget=budget,
            atol=atol,
            rtol=rtol,
            min_sqnr_db=min_sqnr_db,
            min_cosine=min_cosine,
            clamp_ir_version=clamp_ir_version,
        )
        results.append(res)
        if res.passed:
            passing.append(res.name)
        for op_name in res.unsupported_ops:
            unsupported_map[op_name].append(res.name)
        for rule_key in res.missed_rewrites:
            missed_map[rule_key].append(res.name)
        if res.failure_category in ("export_failures", "unsupported_ops"):
            export_failures[res.name] = f"{res.error_type}: {res.error_message}"
        elif res.failure_category in ("ort_parity_failures", "resolve_failures", "option0_regression"):
            ort_parity_failures[res.name] = f"{res.error_type}: {res.error_message}"

    return CorpusGapReport(
        total_models=len(results),
        passed_models=len(passing),
        failed_models=len(results) - len(passing),
        passing_models=tuple(sorted(passing)),
        results=tuple(results),
        unsupported_ops={k: tuple(sorted(v)) for k, v in sorted(unsupported_map.items())},
        missed_rewrites={k: tuple(sorted(v)) for k, v in sorted(missed_map.items())},
        export_failures=dict(sorted(export_failures.items())),
        ort_parity_failures=dict(sorted(ort_parity_failures.items())),
    )


def format_gap_report_markdown(report: CorpusGapReport) -> str:
    """Render a deterministic Markdown summary of a :class:`CorpusGapReport`."""
    lines = [
        f"# .ponnx Corpus Gap Audit ({report.passed_models}/{report.total_models} passed)",
        "",
        "## Passing Models",
        ", ".join(report.passing_models) if report.passing_models else "(none)",
        "",
        "## Unsupported Ops",
    ]
    if report.unsupported_ops:
        for op_name, models in report.unsupported_ops.items():
            lines.append(f"- `{op_name}` ({len(models)} models): {', '.join(models)}")
    else:
        lines.append("- (none)")

    lines.append("")
    lines.append("## Missed Rewrites (Unified vs Legacy)")
    if report.missed_rewrites:
        for rule_key, models in report.missed_rewrites.items():
            lines.append(f"- `{rule_key}` ({len(models)} models)")
    else:
        lines.append("- (none)")

    lines.append("")
    lines.append("## Export Failures")
    if report.export_failures:
        for name, err in report.export_failures.items():
            lines.append(f"- `{name}`: {err[:140]}")
    else:
        lines.append("- (none)")

    lines.append("")
    lines.append("## ORT / Resolve Failures")
    if report.ort_parity_failures:
        for name, err in report.ort_parity_failures.items():
            lines.append(f"- `{name}`: {err[:140]}")
    else:
        lines.append("- (none)")

    return "\n".join(lines)
