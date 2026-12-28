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


def _tensor_canonical_summary(
    tensor: TensorProto,
    *,
    base_dir: Path | None = None,
) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "data_type": int(tensor.data_type),
        "dims": [int(d) for d in tensor.dims],
    }
    if tensor.name:
        summary["name"] = tensor.name
    if tensor.data_location == TensorProto.EXTERNAL:
        summary["data_location"] = "EXTERNAL"
        if base_dir is not None:
            hasher = hashlib.sha256()
            hashed = stream_external_tensor_to_hash(hasher, tensor, base_dir)
            if not hashed:
                ext_loc = next((e.value for e in tensor.external_data if e.key == "location"), "")
                raise FileNotFoundError(
                    f"Missing external data sidecar {ext_loc!r} for tensor {tensor.name!r} under {base_dir}"
                )
            summary["content_digest"] = hasher.hexdigest()
            return summary
        summary["external_data"] = sorted((e.key, e.value) for e in tensor.external_data)
        return summary
    summary["digest"] = hashlib.sha256(tensor.SerializeToString()).hexdigest()
    return summary


def _sparse_tensor_canonical_summary(
    sp: Any,
    *,
    base_dir: Path | None = None,
) -> dict[str, Any]:
    return {
        "dims": [int(d) for d in sp.dims],
        "values": _tensor_canonical_summary(sp.values, base_dir=base_dir),
        "indices": _tensor_canonical_summary(sp.indices, base_dir=base_dir),
    }


def _attribute_canonical_summary(
    attr: AttributeProto,
    *,
    base_dir: Path | None = None,
) -> dict[str, Any]:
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
        entry["val"] = _tensor_canonical_summary(attr.t, base_dir=base_dir)
    elif attr.type == AttributeProto.TENSORS:
        entry["val"] = [_tensor_canonical_summary(t, base_dir=base_dir) for t in attr.tensors]
    elif attr.type == AttributeProto.SPARSE_TENSOR:
        entry["val"] = _sparse_tensor_canonical_summary(attr.sparse_tensor, base_dir=base_dir)
    elif attr.type == AttributeProto.SPARSE_TENSORS:
        entry["val"] = [
            _sparse_tensor_canonical_summary(sp, base_dir=base_dir) for sp in attr.sparse_tensors
        ]
    elif attr.type == AttributeProto.GRAPH:
        entry["val"] = _graph_canonical_summary(attr.g, base_dir=base_dir)
    elif attr.type == AttributeProto.GRAPHS:
        entry["val"] = [_graph_canonical_summary(g, base_dir=base_dir) for g in attr.graphs]
    return entry


def _node_canonical_summary(
    node: onnx.NodeProto,
    *,
    base_dir: Path | None = None,
) -> dict[str, Any]:
    attrs = [
        _attribute_canonical_summary(attr, base_dir=base_dir)
        for attr in sorted(node.attribute, key=lambda a: a.name)
    ]
    return {
        "op_type": node.op_type,
        "domain": node.domain,
        "overload": getattr(node, "overload", ""),
        "inputs": list(node.input),
        "outputs": list(node.output),
        "attrs": attrs,
    }


def _initializer_canonical_summary(
    init: TensorProto,
    *,
    base_dir: Path | None = None,
) -> dict[str, Any]:
    summary = _tensor_canonical_summary(init, base_dir=base_dir)
    summary["name"] = init.name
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
        "sparse_initializers": [
            _sparse_tensor_canonical_summary(si, base_dir=base_dir)
            for si in sorted(graph.sparse_initializer, key=lambda s: s.values.name)
        ],
        "metadata_props": (
            sorted((p.key, p.value) for p in graph.metadata_props)
            if hasattr(graph, "metadata_props")
            else []
        ),
        "nodes": [
            _node_canonical_summary(n, base_dir=base_dir)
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


def _compute_structural_hash_and_sites(
    model: ModelProto,
    *,
    base_dir: Path | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    """Compute a canonical SHA-256 structural hash and collected choice sites."""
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

    function_summaries = [
        {
            "name": fn.name,
            "domain": fn.domain,
            "overload": getattr(fn, "overload", ""),
            "doc_string": fn.doc_string,
            "inputs": list(fn.input),
            "outputs": list(fn.output),
            "attributes": list(fn.attribute),
            "attribute_proto": (
                [
                    _attribute_canonical_summary(a, base_dir=base_dir)
                    for a in sorted(fn.attribute_proto, key=lambda attr: attr.name)
                ]
                if hasattr(fn, "attribute_proto")
                else []
            ),
            "value_info": (
                [_value_info_summary(vi) for vi in fn.value_info]
                if hasattr(fn, "value_info")
                else []
            ),
            "metadata_props": (
                sorted((p.key, p.value) for p in fn.metadata_props)
                if hasattr(fn, "metadata_props")
                else []
            ),
            "opset_import": sorted((imp.domain, int(imp.version)) for imp in fn.opset_import),
            "nodes": [_node_canonical_summary(n, base_dir=base_dir) for n in fn.node],
        }
        for fn in sorted(
            model.functions,
            key=lambda f: (f.domain, f.name, getattr(f, "overload", "")),
        )
    ]

    payload = {
        "ponnx_version": ponnx_version,
        "outer_graph": _graph_canonical_summary(model.graph, base_dir=base_dir),
        "functions": function_summaries,
        "choice_site_count": len(sites),
        "choice_groups": {gid: group_counts[gid] for gid in sorted(group_counts)},
        "choice_group_tying": {gid: group_tying[gid] for gid in sorted(group_tying)},
        "sites": sites,
        "weight_recipes": recipe_summary,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest(), sites


def _compute_structural_hash(
    model: ModelProto,
    *,
    base_dir: Path | None = None,
) -> str:
    """Compute a canonical SHA-256 structural hash of a ``.ponnx`` model."""
    digest, _ = _compute_structural_hash_and_sites(model, base_dir=base_dir)
    return digest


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
    ref_outputs: list[np.ndarray] | tuple[np.ndarray, ...],
    cand_outputs: list[np.ndarray] | tuple[np.ndarray, ...],
) -> tuple[FidelityMetrics, str]:
    bad_metrics = FidelityMetrics(
        max_abs_error=float("inf"),
        cosine_similarity=0.0,
        sqnr_db=float("-inf"),
    )
    if len(ref_outputs) != len(cand_outputs):
        return (
            bad_metrics,
            f"output count mismatch: expected {len(ref_outputs)}, got {len(cand_outputs)}",
        )
    float_refs: list[np.ndarray] = []
    float_cands: list[np.ndarray] = []
    for idx, (ref_raw, cand_raw) in enumerate(zip(ref_outputs, cand_outputs)):
        ref_arr = np.asarray(ref_raw)
        cand_arr = np.asarray(cand_raw)
        if ref_arr.shape != cand_arr.shape:
            return (
                bad_metrics,
                f"output[{idx}] shape mismatch: expected {ref_arr.shape}, got {cand_arr.shape}",
            )
        ref_is_int_bool = np.issubdtype(ref_arr.dtype, np.integer) or ref_arr.dtype == np.bool_
        cand_is_int_bool = np.issubdtype(cand_arr.dtype, np.integer) or cand_arr.dtype == np.bool_
        if ref_is_int_bool or cand_is_int_bool:
            if ref_arr.dtype != cand_arr.dtype:
                return (
                    bad_metrics,
                    f"output[{idx}] dtype mismatch on integer/bool tensor: expected {ref_arr.dtype}, got {cand_arr.dtype}",
                )
            mismatch = ref_arr != cand_arr
            if bool(np.any(mismatch)):
                if ref_arr.dtype == np.bool_:
                    max_diff = 1.0
                else:
                    r_mis = ref_arr[mismatch].tolist()
                    c_mis = cand_arr[mismatch].tolist()
                    max_diff = float(max(abs(int(a) - int(b)) for a, b in zip(r_mis, c_mis)))
                return (
                    FidelityMetrics(
                        max_abs_error=max_diff,
                        cosine_similarity=0.0,
                        sqnr_db=float("-inf"),
                    ),
                    f"output[{idx}] Exact mismatch on integer/bool tensor",
                )
            continue
        if not (
            np.issubdtype(ref_arr.dtype, np.floating)
            and np.issubdtype(cand_arr.dtype, np.floating)
        ):
            return (
                bad_metrics,
                f"output[{idx}] unsupported output dtype pair: {ref_arr.dtype} vs {cand_arr.dtype}",
            )
        if not np.isfinite(ref_arr).all() or not np.isfinite(cand_arr).all():
            return (
                bad_metrics,
                f"output[{idx}] contains Non-finite values (NaN/Inf)",
            )
        float_refs.append(np.ascontiguousarray(ref_arr, dtype=np.float64).reshape(-1))
        float_cands.append(np.ascontiguousarray(cand_arr, dtype=np.float64).reshape(-1))

    if not float_refs:
        return (
            FidelityMetrics(
                max_abs_error=0.0,
                mean_abs_error=0.0,
                relative_l2_error=0.0,
                cosine_similarity=1.0,
                sqnr_db=120.0,
            ),
            "",
        )

    ref_f64 = np.concatenate(float_refs)
    cand_f64 = np.concatenate(float_cands)
    if ref_f64.size == 0:
        return (
            FidelityMetrics(
                max_abs_error=0.0,
                mean_abs_error=0.0,
                relative_l2_error=0.0,
                cosine_similarity=1.0,
                sqnr_db=120.0,
            ),
            "",
        )
    scale = float(max(np.max(np.abs(ref_f64)), np.max(np.abs(cand_f64))))
    if not math.isfinite(scale):
        return bad_metrics, "non-finite scale in fidelity calculation"
    if scale == 0.0:
        return (
            FidelityMetrics(
                max_abs_error=0.0,
                mean_abs_error=0.0,
                relative_l2_error=0.0,
                cosine_similarity=1.0,
                sqnr_db=120.0,
            ),
            "",
        )

    r_s = ref_f64 / scale
    c_s = cand_f64 / scale
    d_s = r_s - c_s
    max_abs = float(np.max(np.abs(d_s))) * scale
    mean_abs = float(np.mean(np.abs(d_s))) * scale
    ref_norm_s = float(np.linalg.norm(r_s))
    cand_norm_s = float(np.linalg.norm(c_s))
    diff_norm_s = float(np.linalg.norm(d_s))
    if not (
        math.isfinite(ref_norm_s)
        and math.isfinite(cand_norm_s)
        and math.isfinite(diff_norm_s)
    ):
        return bad_metrics, "non-finite norm in fidelity calculation"

    if diff_norm_s == 0.0:
        rel_l2 = 0.0
        sqnr_db = 120.0
    elif ref_norm_s == 0.0:
        rel_l2 = float("inf")
        sqnr_db = 0.0
    elif diff_norm_s <= 1e-12 * ref_norm_s:
        rel_l2 = diff_norm_s / ref_norm_s
        sqnr_db = 120.0
    else:
        rel_l2 = diff_norm_s / ref_norm_s
        ratio = ref_norm_s / diff_norm_s
        if ratio <= 0.0 or not math.isfinite(ratio):
            return bad_metrics, "non-finite SQNR ratio in fidelity calculation"
        sqnr_db = 20.0 * math.log10(ratio)

    if ref_norm_s == 0.0 and cand_norm_s == 0.0:
        cos = 1.0
    elif ref_norm_s == 0.0 or cand_norm_s == 0.0:
        cos = 0.0
    else:
        cos_raw = float(np.dot(r_s, c_s)) / (ref_norm_s * cand_norm_s)
        if not math.isfinite(cos_raw):
            return bad_metrics, "non-finite cosine similarity in fidelity calculation"
        cos = max(-1.0, min(1.0, cos_raw))

    if not math.isfinite(max_abs) or not math.isfinite(mean_abs):
        return bad_metrics, "non-finite error magnitude in fidelity calculation"
    if not math.isfinite(sqnr_db):
        return bad_metrics, "non-finite SQNR in fidelity calculation"
    if not math.isfinite(cos):
        return bad_metrics, "non-finite cosine similarity in fidelity calculation"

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
        if det_path.is_dir():
            return False, f"determinism reference path is a directory, expected file: {check_determinism_against}"
        if not det_path.is_file():
            if is_hex_digest:
                if expected_hash == candidate:
                    return True, ""
                return False, f"deterministic hash mismatch: {expected_hash} != {candidate}"
            return False, f"determinism reference file not found: {check_determinism_against}"
        det_base_dir = det_path.parent
    elif isinstance(check_determinism_against, Path):
        if check_determinism_against.is_dir():
            return False, f"determinism reference path is a directory, expected file: {check_determinism_against}"
        if not check_determinism_against.is_file():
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
    deterministic_hash, sites = _compute_structural_hash_and_sites(
        model, base_dir=effective_base_dir
    )

    determinism_ok = True
    det_reason = ""
    if check_determinism_against is not None:
        determinism_ok, det_reason = _check_determinism(
            deterministic_hash,
            check_determinism_against,
            base_dir=effective_base_dir,
        )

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
