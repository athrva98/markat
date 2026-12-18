# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Hardware-free CPU verification for ``.ponnx`` choice-graph artifacts."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnx import AttributeProto, GraphProto, ModelProto, TensorProto, ValueInfoProto

from markat.ponnx.materializer import materialize_onnx
from markat.ponnx.schema import (
    CHOICE_SITE_OP,
    PONNX_DOMAIN,
    PONNX_VERSION,
    PONNX_VERSION_PROP,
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

    def to_dict(self) -> dict[str, Any]:
        """Serialize this verification report to a JSON-compatible dictionary."""
        return {
            "schema_valid": self.schema_valid,
            "deterministic_hash": self.deterministic_hash,
            "passed": self.passed,
            "branch_results": [item.to_dict() for item in self.branch_results],
        }


def _collect_choice_sites(
    graph: GraphProto,
    sites: list[dict[str, Any]],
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
                _collect_choice_sites(cand, sites)
        else:
            for attr in node.attribute:
                if attr.type == AttributeProto.GRAPH:
                    _collect_choice_sites(attr.g, sites)
                elif attr.type == AttributeProto.GRAPHS:
                    for sub_g in attr.graphs:
                        _collect_choice_sites(sub_g, sites)


def _compute_structural_hash(model: ModelProto) -> str:
    """Compute a canonical SHA-256 structural hash of a ``.ponnx`` model."""
    sites: list[dict[str, Any]] = []
    _collect_choice_sites(model.graph, sites)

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
            name: {"op": recipe.op, "inputs": list(recipe.inputs)}
            for name, recipe in sorted(recipe_table.recipes.items())
        }
        if recipe_table is not None
        else {}
    )

    payload = {
        "ponnx_version": ponnx_version,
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


def _run_ort_cpu(model: ModelProto, feed: Mapping[str, np.ndarray]) -> list[np.ndarray]:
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

    if not ref_outputs:
        return FidelityMetrics(max_abs_error=0.0, cosine_similarity=1.0, sqnr_db=120.0), ""

    ref_flat = torch.cat(
        [torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32)).reshape(-1) for arr in ref_outputs]
    )
    cand_flat = torch.cat(
        [torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32)).reshape(-1) for arr in cand_outputs]
    )
    return FidelityMetrics.compute(ref_flat, cand_flat), ""


def _check_determinism(
    expected_hash: str,
    check_determinism_against: ModelProto | str | Path,
) -> bool:
    if isinstance(check_determinism_against, str) and not Path(check_determinism_against).exists():
        candidate = check_determinism_against.strip().lower()
        if len(candidate) == 64 and all(ch in "0123456789abcdef" for ch in candidate):
            return expected_hash == candidate
        return False

    val_report = validate_ponnx(check_determinism_against, raise_on_error=False)
    if not val_report.valid:
        return False
    other_model, _ = _load_ponnx_model(check_determinism_against)
    return _compute_structural_hash(other_model) == expected_hash


def verify_ponnx(
    ponnx_or_path: ModelProto | str | Path,
    *,
    input_feed: Mapping[str, np.ndarray | torch.Tensor] | None = None,
    min_sqnr_db: float = 45.0,
    max_abs_err: float = 1e-3,
    min_cosine: float = 0.999,
    check_determinism_against: ModelProto | str | Path | None = None,
) -> PonnXVerificationReport:
    """Verify a ``.ponnx`` artifact on CPU without GPU hardware.

    Validates the ``.ponnx`` schema, materializes every individual branch
    ``0..K-1`` per ``choice_group_id`` via ``materialize_onnx(..., check_model=True)``,
    executes ``Option 0`` and every branch on ORT ``CPUExecutionProvider``,
    and checks numerical equivalence and structural determinism.
    """
    val_report = validate_ponnx(ponnx_or_path, raise_on_error=False)
    if not val_report.valid:
        return PonnXVerificationReport(
            schema_valid=False,
            deterministic_hash="",
            branch_results=(),
            passed=False,
        )

    model, base_dir = _load_ponnx_model(ponnx_or_path)
    deterministic_hash = _compute_structural_hash(model)

    determinism_ok = True
    if check_determinism_against is not None:
        determinism_ok = _check_determinism(deterministic_hash, check_determinism_against)

    sites: list[dict[str, Any]] = []
    _collect_choice_sites(model.graph, sites)
    group_candidates: dict[str, int] = {}
    for site in sites:
        gid = site["choice_group_id"]
        if gid not in group_candidates:
            group_candidates[gid] = site["candidate_count"]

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
            base_dir=base_dir,
            check_model=True,
        )
        ref_outputs = _run_ort_cpu(base_onnx, feed)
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
                        base_dir=base_dir,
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
                    cand_outputs = _run_ort_cpu(cand_onnx, feed)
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
    )
