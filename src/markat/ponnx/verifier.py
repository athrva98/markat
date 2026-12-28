# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Hardware-free CPU verification for ``.ponnx`` choice-graph artifacts."""

from __future__ import annotations

import gc
import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
import tempfile
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnx import AttributeProto, GraphProto, ModelProto, TensorProto, ValueInfoProto

from markat.ponnx.external_data import (
    model_has_external_tensors,
    stream_external_tensor_to_hash,
    write_model_external_streaming,
)
from markat.ponnx.materializer import (
    EXTERNAL_DATA_THRESHOLD_BYTES,
    estimate_proto_bytes,
    materialize_onnx,
)
from markat.ponnx.schema import (
    CHOICE_SITE_OP,
    PONNX_DOMAIN,
    PONNX_VERSION,
    PONNX_VERSION_PROP,
    ValidationIssue,
    read_weight_recipes,
    validate_ponnx,
)
from markat.report import FidelityMetrics

__all__ = [
    "BranchVerificationResult",
    "PonnXVerificationReport",
    "verify_ponnx",
]

_ONNX_TO_NUMPY_DTYPE: dict[int, np.dtype[Any]] = {
    TensorProto.FLOAT: np.dtype(np.float32),
    TensorProto.FLOAT16: np.dtype(np.float16),
    TensorProto.BFLOAT16: np.dtype(np.uint16),
    TensorProto.DOUBLE: np.dtype(np.float64),
    TensorProto.INT64: np.dtype(np.int64),
    TensorProto.INT32: np.dtype(np.int32),
    TensorProto.INT16: np.dtype(np.int16),
    TensorProto.INT8: np.dtype(np.int8),
    TensorProto.UINT8: np.dtype(np.uint8),
    TensorProto.BOOL: np.dtype(np.bool_),
}


@dataclass(frozen=True)
class BranchVerificationResult:
    """Verification outcome for a single candidate branch in a choice group."""

    choice_group_id: str
    candidate_idx: int
    valid_onnx: bool
    sqnr_db: float
    max_abs_err: float
    cosine_sim: float
    passed: bool
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serialize this branch result to a JSON-compatible dictionary."""
        return {
            "choice_group_id": self.choice_group_id,
            "candidate_idx": self.candidate_idx,
            "valid_onnx": self.valid_onnx,
            "sqnr_db": self.sqnr_db,
            "max_abs_err": self.max_abs_err,
            "cosine_sim": self.cosine_sim,
            "passed": self.passed,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class PonnXVerificationReport:
    """Aggregate verification report returned by :func:`verify_ponnx`."""

    schema_valid: bool
    deterministic_hash: str
    branch_results: tuple[BranchVerificationResult, ...]
    passed: bool
    validation_issues: tuple[ValidationIssue, ...] = ()
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serialize this verification report to a JSON-compatible dictionary."""
        out: dict[str, Any] = {
            "schema_valid": self.schema_valid,
            "deterministic_hash": self.deterministic_hash,
            "passed": self.passed,
            "branch_results": [item.to_dict() for item in self.branch_results],
        }
        if self.validation_issues:
            out["validation_issues"] = [issue.format() for issue in self.validation_issues]
        if self.reason:
            out["reason"] = self.reason
        return out


def _value_info_summary(vi: ValueInfoProto) -> dict[str, Any]:
    tt = vi.type.tensor_type
    dims = [
        ("val", int(d.dim_value)) if d.HasField("dim_value") else ("param", d.dim_param)
        for d in tt.shape.dim
    ]
    return {
        "name": vi.name,
        "elem_type": int(tt.elem_type),
        "dims": dims,
    }


def _node_canonical_summary(node: onnx.NodeProto) -> dict[str, Any]:
    attrs: list[dict[str, Any]] = []
    for attr in sorted(node.attribute, key=lambda a: a.name):
        entry: dict[str, Any] = {"name": attr.name, "type": int(attr.type)}
        if attr.type == AttributeProto.FLOAT:
            entry["val"] = float(attr.f)
        elif attr.type == AttributeProto.INT:
            entry["val"] = int(attr.i)
        elif attr.type == AttributeProto.STRING:
            entry["val"] = attr.s.decode("utf-8", errors="replace")
        elif attr.type == AttributeProto.FLOATS:
            entry["val"] = [float(x) for x in attr.floats]
        elif attr.type == AttributeProto.INTS:
            entry["val"] = [int(x) for x in attr.ints]
        elif attr.type == AttributeProto.STRINGS:
            entry["val"] = [x.decode("utf-8", errors="replace") for x in attr.strings]
        elif attr.type == AttributeProto.TENSOR:
            entry["val"] = {
                "data_type": int(attr.t.data_type),
                "dims": [int(d) for d in attr.t.dims],
                "digest": hashlib.sha256(attr.t.SerializeToString()).hexdigest(),
            }
        elif attr.type == AttributeProto.GRAPH:
            entry["val"] = _graph_canonical_summary(attr.g)
        elif attr.type == AttributeProto.GRAPHS:
            entry["val"] = [_graph_canonical_summary(g) for g in attr.graphs]
        attrs.append(entry)
    return {
        "op_type": node.op_type,
        "domain": node.domain,
        "inputs": list(node.input),
        "outputs": list(node.output),
        "attrs": attrs,
    }


def _initializer_canonical_summary(
    init: TensorProto,
    *,
    base_dir: Path | None = None,
) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "name": init.name,
        "data_type": int(init.data_type),
        "dims": [int(d) for d in init.dims],
    }
    if init.data_location == TensorProto.EXTERNAL:
        summary["data_location"] = "EXTERNAL"
        if base_dir is not None:
            hasher = hashlib.sha256()
            try:
                hashed = stream_external_tensor_to_hash(hasher, init, base_dir)
            except (ValueError, OSError):
                hashed = False
            if hashed:
                summary["content_digest"] = hasher.hexdigest()
                return summary
        summary["external_data"] = sorted((e.key, e.value) for e in init.external_data)
        return summary
    summary["digest"] = hashlib.sha256(init.SerializeToString()).hexdigest()
    return summary


def _graph_canonical_summary(
    graph: GraphProto,
    *,
    base_dir: Path | None = None,
) -> dict[str, Any]:
    return {
        "inputs": [_value_info_summary(vi) for vi in graph.input],
        "outputs": [_value_info_summary(vi) for vi in graph.output],
        "initializers": [
            _initializer_canonical_summary(init, base_dir=base_dir)
            for init in sorted(graph.initializer, key=lambda t: t.name)
        ],
        "nodes": [
            _node_canonical_summary(n)
            for n in graph.node
            if not (n.domain == PONNX_DOMAIN and n.op_type == CHOICE_SITE_OP)
        ],
    }


def _collect_choice_sites(
    graph: GraphProto,
    sites: list[dict[str, Any]],
    *,
    base_dir: Path | None = None,
) -> None:
    for node in graph.node:
        if node.domain == PONNX_DOMAIN and node.op_type == CHOICE_SITE_OP:
            attrs = {attr.name: attr for attr in node.attribute}
            site_id = attrs["site_id"].s.decode("utf-8")
            group_id = attrs["choice_group_id"].s.decode("utf-8")
            candidates = list(attrs["candidates"].graphs)
            cand_summaries = [
                {
                    "node_ops": [cand_node.op_type for cand_node in cand.node],
                    "node_count": len(cand.node),
                    "graph": _graph_canonical_summary(cand, base_dir=base_dir),
                }
                for cand in candidates
            ]
            sites.append(
                {
                    "site_id": site_id,
                    "choice_group_id": group_id,
                    "candidate_count": len(candidates),
                    "candidates": cand_summaries,
                }
            )
            for cand in candidates:
                _collect_choice_sites(cand, sites, base_dir=base_dir)
        else:
            for attr in node.attribute:
                if attr.type == AttributeProto.GRAPH:
                    _collect_choice_sites(attr.g, sites, base_dir=base_dir)
                elif attr.type == AttributeProto.GRAPHS:
                    for sub_g in attr.graphs:
                        _collect_choice_sites(sub_g, sites, base_dir=base_dir)


def _compute_structural_hash(
    model: ModelProto,
    *,
    base_dir: Path | None = None,
) -> str:
    """Compute a canonical SHA-256 structural hash of a ``.ponnx`` model."""
    sites: list[dict[str, Any]] = []
    _collect_choice_sites(model.graph, sites, base_dir=base_dir)

    group_tying: dict[str, list[str]] = {}
    group_counts: dict[str, int] = {}
    for site in sites:
        gid = site["choice_group_id"]
        group_tying.setdefault(gid, []).append(site["site_id"])
        group_counts[gid] = site["candidate_count"]

    ponnx_version = PONNX_VERSION
    for prop in model.metadata_props:
        if prop.key == PONNX_VERSION_PROP:
            ponnx_version = prop.value
            break

    recipe_table = read_weight_recipes(model)
    recipe_summary = (
        {
            name: {
                "op": recipe.op,
                "inputs": list(recipe.inputs),
                "params": dict(recipe.params),
            }
            for name, recipe in sorted(recipe_table.recipes.items())
        }
        if recipe_table is not None
        else {}
    )

    payload = {
        "ponnx_version": ponnx_version,
        "outer_graph": _graph_canonical_summary(model.graph, base_dir=base_dir),
        "choice_site_count": len(sites),
        "choice_groups": {gid: group_counts[gid] for gid in sorted(group_counts)},
        "choice_group_tying": {gid: group_tying[gid] for gid in sorted(group_tying)},
        "sites": sites,
        "weight_recipes": recipe_summary,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _load_ponnx_model(
    ponnx_or_path: ModelProto | str | Path,
) -> tuple[ModelProto, Path | None]:
    if isinstance(ponnx_or_path, (str, Path)):
        path = Path(ponnx_or_path)
        return onnx.load(str(path), load_external_data=False), path.parent
    return ponnx_or_path, None


def _synthesize_input_feed(model: ModelProto) -> dict[str, np.ndarray]:
    """Synthesize deterministic inputs from outer graph ``ValueInfoProto``."""
    rng = np.random.default_rng(0)
    initializer_names = {init.name for init in model.graph.initializer}
    feed: dict[str, np.ndarray] = {}
    for vi in model.graph.input:
        if vi.name in initializer_names:
            continue
        feed[vi.name] = _synthesize_tensor_from_value_info(vi, rng)
    return feed


def _synthesize_tensor_from_value_info(
    vi: ValueInfoProto,
    rng: np.random.Generator,
) -> np.ndarray:
    tensor_type = vi.type.tensor_type
    elem_type = tensor_type.elem_type
    np_dtype = _ONNX_TO_NUMPY_DTYPE.get(elem_type)
    if np_dtype is None:
        raise ValueError(
            f"cannot synthesize input {vi.name!r}: unsupported ONNX elem_type {elem_type}"
        )

    dims: list[int] = []
    for dim in tensor_type.shape.dim:
        if dim.HasField("dim_value") and dim.dim_value > 0:
            dims.append(int(dim.dim_value))
        else:
            dims.append(1)

    if elem_type == TensorProto.BFLOAT16:
        fp32 = rng.standard_normal(dims).astype(np.float32)
        return torch.from_numpy(fp32).to(torch.bfloat16).view(torch.uint16).numpy().copy()
    if np.issubdtype(np_dtype, np.floating):
        return rng.standard_normal(dims).astype(np_dtype)
    if np_dtype == np.dtype(np.bool_):
        return rng.integers(0, 2, size=dims, dtype=np.bool_)
    if np.issubdtype(np_dtype, np.signedinteger):
        return rng.integers(-4, 4, size=dims, dtype=np_dtype)
    return rng.integers(0, 4, size=dims, dtype=np_dtype)


def _normalize_input_feed(
    input_feed: Mapping[str, np.ndarray | torch.Tensor],
) -> dict[str, np.ndarray]:
    normalized: dict[str, np.ndarray] = {}
    for name, value in input_feed.items():
        if isinstance(value, torch.Tensor):
            normalized[name] = np.ascontiguousarray(value.detach().cpu().numpy())
        else:
            normalized[name] = np.ascontiguousarray(np.asarray(value))
    return normalized


def _run_ort_cpu(
    model: ModelProto,
    feed: Mapping[str, np.ndarray],
    *,
    base_dir: Path | None = None,
) -> list[np.ndarray]:
    if model_has_external_tensors(model) or estimate_proto_bytes(model) >= EXTERNAL_DATA_THRESHOLD_BYTES:
        with tempfile.TemporaryDirectory(prefix="markat_verify_") as tmpdir:
            tmp_onnx = Path(tmpdir) / "model.onnx"
            write_model_external_streaming(model, tmp_onnx, source_dir=base_dir)
            sess: ort.InferenceSession | None = None
            try:
                sess = ort.InferenceSession(str(tmp_onnx), providers=["CPUExecutionProvider"])
                input_names = {meta.name for meta in sess.get_inputs()}
                filtered_feed = {k: v for k, v in feed.items() if k in input_names}
                raw_outputs = sess.run(None, filtered_feed)
                return [np.asarray(out) for out in raw_outputs]
            finally:
                del sess
                gc.collect()
    sess = ort.InferenceSession(
        model.SerializeToString(),
        providers=["CPUExecutionProvider"],
    )
    input_names = {meta.name for meta in sess.get_inputs()}
    filtered_feed = {k: v for k, v in feed.items() if k in input_names}
    raw_outputs = sess.run(None, filtered_feed)
    return [np.asarray(out) for out in raw_outputs]


def _compute_output_fidelity(
    ref_outputs: list[np.ndarray],
    cand_outputs: list[np.ndarray],
) -> tuple[FidelityMetrics, str]:
    if len(ref_outputs) != len(cand_outputs):
        return (
            FidelityMetrics(
                max_abs_error=float("inf"),
                cosine_similarity=0.0,
                sqnr_db=float("-inf"),
            ),
            f"output count mismatch: expected {len(ref_outputs)}, got {len(cand_outputs)}",
        )
    float_refs: list[torch.Tensor] = []
    float_cands: list[torch.Tensor] = []
    for idx, (ref_arr, cand_arr) in enumerate(zip(ref_outputs, cand_outputs)):
        if ref_arr.shape != cand_arr.shape:
            return (
                FidelityMetrics(
                    max_abs_error=float("inf"),
                    cosine_similarity=0.0,
                    sqnr_db=float("-inf"),
                ),
                f"output[{idx}] shape mismatch: expected {ref_arr.shape}, got {cand_arr.shape}",
            )
        if np.issubdtype(ref_arr.dtype, np.integer) or ref_arr.dtype == np.bool_ or np.issubdtype(cand_arr.dtype, np.integer) or cand_arr.dtype == np.bool_:
            if not np.array_equal(ref_arr, cand_arr):
                diff_arr = np.abs(ref_arr.astype(np.float64) - cand_arr.astype(np.float64))
                max_diff = float(np.max(diff_arr)) if diff_arr.size else float("inf")
                return (
                    FidelityMetrics(
                        max_abs_error=max_diff,
                        cosine_similarity=0.0,
                        sqnr_db=float("-inf"),
                    ),
                    f"output[{idx}] exact mismatch on integer/bool tensor",
                )
            continue
        if not np.isfinite(ref_arr).all() or not np.isfinite(cand_arr).all():
            return (
                FidelityMetrics(
                    max_abs_error=float("inf"),
                    cosine_similarity=0.0,
                    sqnr_db=float("-inf"),
                ),
                f"output[{idx}] contains non-finite values (NaN/Inf)",
            )
        float_refs.append(torch.from_numpy(np.ascontiguousarray(ref_arr, dtype=np.float64)).reshape(-1))
        float_cands.append(torch.from_numpy(np.ascontiguousarray(cand_arr, dtype=np.float64)).reshape(-1))

    if not float_refs:
        return FidelityMetrics(max_abs_error=0.0, cosine_similarity=1.0, sqnr_db=120.0), ""

    ref_f64 = torch.cat(float_refs)
    cand_f64 = torch.cat(float_cands)
    diff_f64 = ref_f64 - cand_f64
    max_abs = float(diff_f64.abs().max().item()) if diff_f64.numel() > 0 else 0.0
    mean_abs = float(diff_f64.abs().mean().item()) if diff_f64.numel() > 0 else 0.0
    ref_norm = float(torch.linalg.vector_norm(ref_f64).item())
    diff_norm = float(torch.linalg.vector_norm(diff_f64).item())
    cand_norm = float(torch.linalg.vector_norm(cand_f64).item())
    rel_l2 = diff_norm / max(ref_norm, 1e-12)
    if math.isnan(rel_l2):
        rel_l2 = float("inf")
    if diff_norm <= 1e-12:
        sqnr_db = 120.0
    elif ref_norm <= 1e-12:
        sqnr_db = 0.0
    else:
        ratio = ref_norm / diff_norm
        if ratio == 0.0 or not math.isfinite(ratio):
            sqnr_db = float("-inf")
            rel_l2 = float("inf")
        else:
            sqnr_db = 20.0 * math.log10(ratio)
    if ref_norm > 1e-12 and cand_norm > 1e-12:
        cos = float(torch.dot(ref_f64, cand_f64).item() / (ref_norm * cand_norm))
    else:
        cos = 1.0 if diff_norm <= 1e-12 else 0.0
    if math.isnan(cos):
        cos = 0.0
    return (
        FidelityMetrics(
            max_abs_error=max_abs,
            mean_abs_error=mean_abs,
            relative_l2_error=rel_l2,
            cosine_similarity=cos,
            sqnr_db=sqnr_db,
        ),
        "",
    )


def _check_determinism(
    expected_hash: str,
    check_determinism_against: ModelProto | str | Path,
    *,
    base_dir: Path | None = None,
) -> tuple[bool, str]:
    det_base_dir = base_dir
    if isinstance(check_determinism_against, str):
        candidate = check_determinism_against.strip().lower()
        is_hex_digest = len(candidate) == 64 and all(ch in "0123456789abcdef" for ch in candidate)
        det_path = Path(check_determinism_against)
        if not det_path.exists():
            if is_hex_digest:
                if expected_hash == candidate:
                    return True, ""
                return False, f"deterministic hash mismatch: {expected_hash} != {candidate}"
            return False, f"determinism reference file not found: {check_determinism_against}"
        det_base_dir = det_path.parent
    elif isinstance(check_determinism_against, Path):
        if not check_determinism_against.exists():
            return False, f"determinism reference file not found: {check_determinism_against}"
        det_base_dir = check_determinism_against.parent

    val_report = validate_ponnx(
        check_determinism_against, raise_on_error=False, base_dir=det_base_dir
    )
    if not val_report.valid:
        return False, f"determinism reference failed validation: {'; '.join(i.format() for i in val_report.issues)}"
    other_model, _ = _load_ponnx_model(check_determinism_against)
    other_hash = _compute_structural_hash(other_model, base_dir=det_base_dir)
    if other_hash != expected_hash:
        return False, f"deterministic hash mismatch: {expected_hash} != {other_hash}"
    return True, ""


def verify_ponnx(
    ponnx_or_path: ModelProto | str | Path,
    *,
    input_feed: Mapping[str, np.ndarray | torch.Tensor] | None = None,
    min_sqnr_db: float = 45.0,
    max_abs_err: float = 1e-3,
    min_cosine: float = 0.999,
    check_determinism_against: ModelProto | str | Path | None = None,
    base_dir: str | Path | None = None,
) -> PonnXVerificationReport:
    """Verify a ``.ponnx`` artifact on CPU without GPU hardware.

    Validates the ``.ponnx`` schema, materializes every individual branch
    ``0..K-1`` per ``choice_group_id`` via ``materialize_onnx(..., check_model=True)``,
    executes ``Option 0`` and every branch on ORT ``CPUExecutionProvider``,
    and checks numerical equivalence and structural determinism.
    """
    resolved_base = Path(base_dir) if base_dir is not None else None
    val_report = validate_ponnx(ponnx_or_path, raise_on_error=False, base_dir=resolved_base)
    if not val_report.valid:
        return PonnXVerificationReport(
            schema_valid=False,
            deterministic_hash="",
            branch_results=(),
            passed=False,
            validation_issues=val_report.issues,
            reason="; ".join(issue.format() for issue in val_report.issues),
        )

    model, loaded_dir = _load_ponnx_model(ponnx_or_path)
    effective_base_dir = resolved_base if resolved_base is not None else loaded_dir
    deterministic_hash = _compute_structural_hash(model, base_dir=effective_base_dir)

    determinism_ok = True
    det_reason = ""
    if check_determinism_against is not None:
        determinism_ok, det_reason = _check_determinism(
            deterministic_hash,
            check_determinism_against,
            base_dir=effective_base_dir,
        )

    sites: list[dict[str, Any]] = []
    _collect_choice_sites(model.graph, sites)
    group_candidates: dict[str, int] = {}
    for site in sites:
        gid = site["choice_group_id"]
        count = site["candidate_count"]
        if gid not in group_candidates:
            group_candidates[gid] = count
        elif group_candidates[gid] != count:
            return PonnXVerificationReport(
                schema_valid=True,
                deterministic_hash=deterministic_hash,
                branch_results=(),
                passed=False,
                reason=(
                    f"choice_group_id {gid!r} has mismatched candidate counts: "
                    f"{group_candidates[gid]} vs {count} at site {site['site_id']!r}"
                ),
            )

    feed = (
        _normalize_input_feed(input_feed)
        if input_feed is not None
        else _synthesize_input_feed(model)
    )

    base_choices = {gid: 0 for gid in group_candidates}
    try:
        base_onnx, _ = materialize_onnx(
            model,
            base_choices,
            base_dir=effective_base_dir,
            check_model=True,
        )
        ref_outputs = _run_ort_cpu(base_onnx, feed, base_dir=effective_base_dir)
    except Exception as exc:
        failed_results = tuple(
            BranchVerificationResult(
                choice_group_id=gid,
                candidate_idx=0,
                valid_onnx=False,
                sqnr_db=float("-inf"),
                max_abs_err=float("inf"),
                cosine_sim=0.0,
                passed=False,
                reason=f"Option 0 baseline failed: {exc}",
            )
            for gid in group_candidates
        )
        return PonnXVerificationReport(
            schema_valid=True,
            deterministic_hash=deterministic_hash,
            branch_results=failed_results,
            passed=False,
            reason=f"Option 0 baseline failed: {exc}",
        )

    branch_results: list[BranchVerificationResult] = []
    all_branches_passed = True

    for gid, count in group_candidates.items():
        for cand_idx in range(count):
            if cand_idx == 0:
                cand_outputs = ref_outputs
            else:
                choices = {g: (cand_idx if g == gid else 0) for g in group_candidates}
                try:
                    cand_onnx, _ = materialize_onnx(
                        model,
                        choices,
                        base_dir=effective_base_dir,
                        check_model=True,
                        validate_input=False,
                    )
                except Exception as exc:
                    all_branches_passed = False
                    branch_results.append(
                        BranchVerificationResult(
                            choice_group_id=gid,
                            candidate_idx=cand_idx,
                            valid_onnx=False,
                            sqnr_db=float("-inf"),
                            max_abs_err=float("inf"),
                            cosine_sim=0.0,
                            passed=False,
                            reason=f"materialization failed: {exc}",
                        )
                    )
                    continue

                try:
                    cand_outputs = _run_ort_cpu(cand_onnx, feed, base_dir=effective_base_dir)
                except Exception as exc:
                    all_branches_passed = False
                    branch_results.append(
                        BranchVerificationResult(
                            choice_group_id=gid,
                            candidate_idx=cand_idx,
                            valid_onnx=True,
                            sqnr_db=float("-inf"),
                            max_abs_err=float("inf"),
                            cosine_sim=0.0,
                            passed=False,
                            reason=f"ORT execution failed: {exc}",
                        )
                    )
                    continue

            metrics, shape_err = _compute_output_fidelity(ref_outputs, cand_outputs)
            if shape_err:
                all_branches_passed = False
                branch_results.append(
                    BranchVerificationResult(
                        choice_group_id=gid,
                        candidate_idx=cand_idx,
                        valid_onnx=True,
                        sqnr_db=metrics.sqnr_db,
                        max_abs_err=metrics.max_abs_error,
                        cosine_sim=metrics.cosine_similarity,
                        passed=False,
                        reason=shape_err,
                    )
                )
                continue

            failures: list[str] = []
            if not math.isfinite(metrics.sqnr_db) or metrics.sqnr_db < min_sqnr_db:
                failures.append(f"sqnr_db {metrics.sqnr_db:.2f} < {min_sqnr_db}")
            if not math.isfinite(metrics.max_abs_error) or metrics.max_abs_error > max_abs_err:
                failures.append(f"max_abs_err {metrics.max_abs_error:.3e} > {max_abs_err:.3e}")
            if not math.isfinite(metrics.cosine_similarity) or metrics.cosine_similarity < min_cosine:
                failures.append(f"cosine_sim {metrics.cosine_similarity:.6f} < {min_cosine}")

            branch_passed = len(failures) == 0
            if not branch_passed:
                all_branches_passed = False
            branch_results.append(
                BranchVerificationResult(
                    choice_group_id=gid,
                    candidate_idx=cand_idx,
                    valid_onnx=True,
                    sqnr_db=metrics.sqnr_db,
                    max_abs_err=metrics.max_abs_error,
                    cosine_sim=metrics.cosine_similarity,
                    passed=branch_passed,
                    reason="; ".join(failures),
                )
            )

    overall_passed = all_branches_passed and determinism_ok
    return PonnXVerificationReport(
        schema_valid=True,
        deterministic_hash=deterministic_hash,
        branch_results=tuple(branch_results),
        passed=overall_passed,
        reason=det_reason,
    )
