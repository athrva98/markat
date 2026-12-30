# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Resolve-time candidate legality filtering and preferred seeding driven by target YAML profiles."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
from typing import Any

from onnx import ModelProto, TensorProto, numpy_helper
import torch

from markat.backends.probe import EpProbeResult, probe_ep_capabilities
from markat.backends.profiles import TargetBackendProfile, resolve_profile
from markat.config import QuantScheme
from markat.ponnx.schema import CHOICE_SITE_OP, PONNX_DOMAIN

_CONV_OPS: frozenset[str] = frozenset({"Conv", "ConvTranspose"})
_MATMUL_OPS: frozenset[str] = frozenset({"MatMul", "Gemm"})
_DYNAMIC_QUANT_OPS: frozenset[str] = frozenset({"DynamicQuantizeLinear", "MatMulInteger"})
_QDQ_OPS: frozenset[str] = frozenset({"QuantizeLinear", "DequantizeLinear"})
_QOPERATOR_OPS: frozenset[str] = frozenset(
    {
        "QLinearConv",
        "QLinearMatMul",
        "QLinearAdd",
        "QLinearSigmoid",
        "QLinearGlobalAveragePool",
        "ConvInteger",
    }
)
_BOOL_OUTPUT_OPS: frozenset[str] = frozenset(
    {"Equal", "Less", "Greater", "LessOrEqual", "GreaterOrEqual", "IsNaN", "IsInf", "Not", "And", "Or", "Xor"}
)
_INT64_OUTPUT_OPS: frozenset[str] = frozenset({"ArgMax", "ArgMin", "Shape", "Size"})
_TRIG_OPS: frozenset[str] = frozenset({"Cos", "Sin"})
_SCAN_LOOP_OPS: frozenset[str] = frozenset({"Scan", "Loop"})
_PASSTHROUGH_TYPE_OPS: frozenset[str] = frozenset(
    {
        "Identity",
        "Relu",
        "Sigmoid",
        "Tanh",
        "Gelu",
        "LeakyRelu",
        "Clip",
        "Abs",
        "Neg",
        "Sqrt",
        "Exp",
        "Log",
        "Erf",
        "Sin",
        "Cos",
        "Softmax",
        "Reshape",
        "Transpose",
        "Flatten",
        "Squeeze",
        "Unsqueeze",
        "Slice",
        "Pad",
        "Expand",
        "Concat",
        "Split",
        "Gather",
        "Where",
        "Add",
        "Sub",
        "Mul",
        "Div",
        "Conv",
        "ConvTranspose",
        "MatMul",
        "Gemm",
        "BatchNormalization",
        "LayerNormalization",
        "SimplifiedLayerNormalization",
        "InstanceNormalization",
        "GroupNormalization",
        "MaxPool",
        "AveragePool",
        "GlobalAveragePool",
        "Resize",
        "ReduceMean",
        "ReduceSum",
        "ReduceMax",
        "Pow",
        "Max",
        "Min",
        "Tile",
    }
)
_PRECISION_TO_SCHEME: dict[str, QuantScheme] = {
    "fp16": QuantScheme.FP16,
    "bf16": QuantScheme.BF16,
    "int8_dynamic": QuantScheme.INT8_DYNAMIC,
    "int8_static_qdq": QuantScheme.INT8_STATIC_QDQ,
    "int8_qdq": QuantScheme.INT8_WEIGHT_ONLY,
}


def _extract_group_candidate_meta(ponnx_model: ModelProto) -> dict[str, list[dict[str, Any]]]:
    """Extract parsed ``candidate_meta_json`` lists keyed by ``choice_group_id``."""
    meta_by_group: dict[str, list[dict[str, Any]]] = {}
    for node in ponnx_model.graph.node:
        if node.op_type != CHOICE_SITE_OP or node.domain != PONNX_DOMAIN:
            continue
        group_id = next(
            (attr.s.decode("utf-8") for attr in node.attribute if attr.name == "choice_group_id"),
            "",
        )
        if not group_id or group_id in meta_by_group:
            continue
        meta_attr = next(
            (attr for attr in node.attribute if attr.name == "candidate_meta_json"),
            None,
        )
        if meta_attr is None:
            continue
        parsed_list: list[dict[str, Any]] = []
        for raw_meta in meta_attr.strings:
            try:
                parsed = json.loads(raw_meta.decode("utf-8"))
                parsed_list.append(parsed if isinstance(parsed, dict) else {})
            except (UnicodeDecodeError, json.JSONDecodeError):
                parsed_list.append({})
        meta_by_group[group_id] = parsed_list
    return meta_by_group


def _infer_graph_elem_types(graph: Any, outer_types: Mapping[str, int] | None = None) -> dict[str, int]:
    """Infer ONNX element types inside *graph* using a fixed-point pass."""
    elem_types: dict[str, int] = dict(outer_types) if outer_types is not None else {}
    for init in graph.initializer:
        if init.name and init.data_type != TensorProto.UNDEFINED:
            elem_types[init.name] = int(init.data_type)
    for vi in (*graph.input, *graph.value_info):
        if vi.name and vi.type.tensor_type.elem_type != TensorProto.UNDEFINED:
            elem_types[vi.name] = int(vi.type.tensor_type.elem_type)

    nodes = list(graph.node)
    max_passes = max(1, len(nodes) + 1)
    for _ in range(max_passes):
        changed = False
        for node in nodes:
            op = node.op_type
            inferred: int = TensorProto.UNDEFINED
            if op == "Cast":
                inferred = next(
                    (int(attr.i) for attr in node.attribute if attr.name == "to"),
                    TensorProto.UNDEFINED,
                )
            elif op == "Constant":
                val_attr = next((attr for attr in node.attribute if attr.name == "value"), None)
                if val_attr is not None and val_attr.t.data_type != TensorProto.UNDEFINED:
                    inferred = int(val_attr.t.data_type)
                elif any(a.name in ("value_int", "value_ints") for a in node.attribute):
                    inferred = TensorProto.INT64
                elif any(a.name in ("value_float", "value_floats") for a in node.attribute):
                    inferred = TensorProto.FLOAT
            elif op == "ConstantOfShape":
                val_attr = next((attr for attr in node.attribute if attr.name == "value"), None)
                inferred = (
                    int(val_attr.t.data_type)
                    if val_attr is not None and val_attr.t.data_type != TensorProto.UNDEFINED
                    else TensorProto.FLOAT
                )
            elif op == "DequantizeLinear":
                inferred = (
                    elem_types.get(node.input[1], TensorProto.FLOAT)
                    if len(node.input) >= 2
                    else TensorProto.FLOAT
                )
            elif op == "QuantizeLinear":
                inferred = (
                    elem_types.get(node.input[2], TensorProto.UINT8)
                    if len(node.input) >= 3 and node.input[2]
                    else TensorProto.UINT8
                )
            elif op == "DynamicQuantizeLinear":
                if len(node.output) >= 1 and node.output[0] and elem_types.get(node.output[0]) != TensorProto.UINT8:
                    elem_types[node.output[0]] = TensorProto.UINT8
                    changed = True
                if len(node.output) >= 2 and node.output[1] and elem_types.get(node.output[1]) != TensorProto.FLOAT:
                    elem_types[node.output[1]] = TensorProto.FLOAT
                    changed = True
                if len(node.output) >= 3 and node.output[2] and elem_types.get(node.output[2]) != TensorProto.UINT8:
                    elem_types[node.output[2]] = TensorProto.UINT8
                    changed = True
                continue
            elif op in ("MatMulInteger", "ConvInteger"):
                inferred = TensorProto.INT32
            elif op in _BOOL_OUTPUT_OPS:
                inferred = TensorProto.BOOL
            elif op in _INT64_OUTPUT_OPS:
                inferred = TensorProto.INT64
            elif op == "Where":
                for inp in node.input[1:3]:
                    if inp and inp in elem_types and elem_types[inp] != TensorProto.UNDEFINED:
                        inferred = elem_types[inp]
                        break
            elif op == "Gather":
                if node.input and node.input[0] in elem_types:
                    inferred = elem_types[node.input[0]]
            elif op in _PASSTHROUGH_TYPE_OPS:
                for inp in node.input:
                    if inp and inp in elem_types and elem_types[inp] != TensorProto.UNDEFINED:
                        inferred = elem_types[inp]
                        break
            if inferred != TensorProto.UNDEFINED:
                for out in node.output:
                    if out and elem_types.get(out) != inferred:
                        elem_types[out] = inferred
                        changed = True
        if not changed:
            break
    return elem_types


def _infer_tensor_elem_types(cand_model: ModelProto) -> dict[str, int]:
    """Infer ONNX element types for tensors inside a candidate subgraph."""
    return _infer_graph_elem_types(cand_model.graph)


def _node_input_elem_types(node: Any, elem_types: Mapping[str, int]) -> set[int]:
    return {
        elem_types[inp]
        for inp in node.input
        if inp and inp in elem_types and elem_types[inp] != TensorProto.UNDEFINED
    }


def _check_graph_nodes_legality(
    graph: Any,
    profile: TargetBackendProfile,
    outer_types: Mapping[str, int] | None = None,
) -> str | None:
    elem_types = _infer_graph_elem_types(graph, outer_types)
    for node in graph.node:
        op = node.op_type
        in_types = _node_input_elem_types(node, elem_types)
        if op in _DYNAMIC_QUANT_OPS and not profile.allow_dynamic_quant:
            return f"op {op} disallowed by allow_dynamic_quant=False"
        if op in _QDQ_OPS and (not profile.int8_kernels or profile.quant_format not in ("qdq", "both")):
            return f"op {op} disallowed (int8_kernels={profile.int8_kernels}, quant_format={profile.quant_format!r})"
        if (
            op in _QDQ_OPS
            and profile.qdq_symmetry.startswith("symmetric")
            and "asymmetric" not in profile.qdq_symmetry
            and TensorProto.UINT8 in in_types
        ):
            return f"UINT8 {op} disallowed by qdq_symmetry={profile.qdq_symmetry!r}"
        if op in _QOPERATOR_OPS and (
            not profile.int8_kernels or profile.quant_format not in ("qoperator", "both")
        ):
            return (
                f"op {op} disallowed (int8_kernels={profile.int8_kernels}, "
                f"quant_format={profile.quant_format!r})"
            )
        if op in _SCAN_LOOP_OPS and profile.unroll_fixed_scan:
            return f"op {op} disallowed by unroll_fixed_scan=True"

        if op in _CONV_OPS:
            if TensorProto.FLOAT16 in in_types and torch.float16 not in profile.conv_dtypes:
                return f"FLOAT16 {op} disallowed by conv_dtypes"
            if TensorProto.BFLOAT16 in in_types and torch.bfloat16 not in profile.conv_dtypes:
                return f"BFLOAT16 {op} disallowed by conv_dtypes"
        elif op in _MATMUL_OPS:
            if TensorProto.FLOAT16 in in_types and torch.float16 not in profile.matmul_dtypes:
                return f"FLOAT16 {op} disallowed by matmul_dtypes"
            if TensorProto.BFLOAT16 in in_types and torch.bfloat16 not in profile.matmul_dtypes:
                return f"BFLOAT16 {op} disallowed by matmul_dtypes"
        elif op in _TRIG_OPS:
            if TensorProto.DOUBLE in in_types and not profile.supports_fp64_trig:
                return f"DOUBLE {op} disallowed by supports_fp64_trig=False"

        if op in ("If", "Loop", "Scan"):
            for attr in node.attribute:
                if attr.name in ("then_branch", "else_branch", "body") and attr.HasField("g"):
                    sub_reason = _check_graph_nodes_legality(attr.g, profile, elem_types)
                    if sub_reason is not None:
                        return f"{op}.{attr.name}: {sub_reason}"
    return None


def _collect_local_constant_tensors(graph: Any, outer_inits: Mapping[str, Any] | None) -> dict[str, Any]:
    inits: dict[str, Any] = dict(outer_inits) if outer_inits is not None else {}
    for init in graph.initializer:
        if init.name:
            inits[init.name] = init
    for node in graph.node:
        if node.op_type == "Constant" and node.output:
            val_attr = next((a for a in node.attribute if a.name == "value"), None)
            if val_attr is not None and val_attr.HasField("t"):
                inits[node.output[0]] = val_attr.t
    return inits


def _collect_declared_tensor_shapes(
    graph: Any,
    outer_shapes: Mapping[str, tuple[int | None, ...]] | None = None,
) -> dict[str, tuple[int | None, ...]]:
    shapes: dict[str, tuple[int | None, ...]] = dict(outer_shapes) if outer_shapes is not None else {}
    for vi in (*graph.input, *graph.value_info):
        if vi.name and vi.type.HasField("tensor_type") and vi.type.tensor_type.HasField("shape"):
            dims = tuple(
                int(d.dim_value) if d.HasField("dim_value") and d.dim_value > 0 else None
                for d in vi.type.tensor_type.shape.dim
            )
            shapes[vi.name] = dims
    return shapes


def _tensor_numel(tensor: Any) -> int | None:
    try:
        arr = numpy_helper.to_array(tensor)
    except Exception:
        return None
    if tensor.dims:
        total = 1
        for d in tensor.dims:
            dim = int(d)
            if dim <= 0:
                return None
            total *= dim
        return total if total == int(arr.size) else None
    return int(arr.size)


def _graph_has_per_channel_qdq(
    graph: Any,
    outer_inits: Mapping[str, Any] | None = None,
    outer_shapes: Mapping[str, tuple[int | None, ...]] | None = None,
) -> bool:
    inits = _collect_local_constant_tensors(graph, outer_inits)
    shapes = _collect_declared_tensor_shapes(graph, outer_shapes)
    for node in graph.node:
        if node.op_type in _QDQ_OPS and len(node.input) >= 2 and node.input[1]:
            scale_name = node.input[1]
            if scale_name in inits:
                numel = _tensor_numel(inits[scale_name])
                if numel is None or numel > 1:
                    return True
            else:
                if scale_name in shapes:
                    shape = shapes[scale_name]
                    if len(shape) == 0:
                        pass
                    elif all(d is not None and d > 0 for d in shape):
                        total = 1
                        for d in shape:
                            total *= int(d)  # type: ignore[arg-type]
                        if total > 1:
                            return True
                    else:
                        return True
                else:
                    return True
        for attr in node.attribute:
            if attr.HasField("g") and _graph_has_per_channel_qdq(attr.g, inits, shapes):
                return True
            if attr.graphs and any(_graph_has_per_channel_qdq(g, inits, shapes) for g in attr.graphs):
                return True
    return False


def _graph_has_asymmetric_qdq(graph: Any, outer_inits: Mapping[str, Any] | None = None) -> bool:
    inits = _collect_local_constant_tensors(graph, outer_inits)
    for node in graph.node:
        if node.op_type in _QDQ_OPS and len(node.input) >= 3 and node.input[2]:
            zp_init = inits.get(node.input[2])
            if zp_init is None:
                return True
            try:
                zp_arr = numpy_helper.to_array(zp_init)
                if zp_arr.size > 0 and bool((zp_arr != 0).any()):
                    return True
            except Exception:
                return True
        for attr in node.attribute:
            if attr.HasField("g") and _graph_has_asymmetric_qdq(attr.g, inits):
                return True
            if attr.graphs and any(_graph_has_asymmetric_qdq(g, inits) for g in attr.graphs):
                return True
    return False


def _graph_inferred_precisions(graph: Any, outer_types: Mapping[str, int] | None = None) -> set[str]:
    elem_types = _infer_graph_elem_types(graph, outer_types)
    found: set[str] = set()
    for node in graph.node:
        op = node.op_type
        if op in _DYNAMIC_QUANT_OPS:
            found.add("int8_dynamic")
        elif op in _QDQ_OPS or op in _QOPERATOR_OPS:
            found.add("int8_static_qdq")
        elif op in _CONV_OPS or op in _MATMUL_OPS:
            in_types = _node_input_elem_types(node, elem_types)
            if TensorProto.FLOAT16 in in_types:
                found.add("fp16")
            if TensorProto.BFLOAT16 in in_types:
                found.add("bf16")
        for attr in node.attribute:
            if attr.HasField("g"):
                found.update(_graph_inferred_precisions(attr.g, elem_types))
            if attr.graphs:
                for sub_g in attr.graphs:
                    found.update(_graph_inferred_precisions(sub_g, elem_types))
    return found


def _graph_has_conv_fp16(graph: Any, outer_types: Mapping[str, int] | None = None) -> bool:
    elem_types = _infer_graph_elem_types(graph, outer_types)
    for node in graph.node:
        if node.op_type in _CONV_OPS and TensorProto.FLOAT16 in _node_input_elem_types(
            node, elem_types
        ):
            return True
        for attr in node.attribute:
            if attr.HasField("g") and _graph_has_conv_fp16(attr.g, elem_types):
                return True
            if attr.graphs and any(_graph_has_conv_fp16(g, elem_types) for g in attr.graphs):
                return True
    return False


def _check_candidate_legality(
    cand_model: ModelProto,
    meta: Mapping[str, Any],
    profile: TargetBackendProfile,
    *,
    probed_precisions: frozenset[str] | None,
    probe_res: EpProbeResult | None = None,
) -> str | None:
    """Return a rejection reason string if *cand_model* violates *profile*, else ``None``."""
    for imp in cand_model.opset_import:
        if imp.domain in ("", "ai.onnx") and imp.version > profile.opset_version:
            return (
                f"opset version {imp.version} exceeds profile opset_version "
                f"{profile.opset_version}"
            )

    raw_dialect = meta.get("qdq_dialect")
    if isinstance(raw_dialect, str) and raw_dialect and raw_dialect != profile.qdq_dialect.value:
        return f"qdq_dialect {raw_dialect!r} incompatible with profile {profile.qdq_dialect.value!r}"

    raw_sym = meta.get("qdq_symmetry")
    if isinstance(raw_sym, str) and raw_sym and raw_sym != profile.qdq_symmetry:
        return f"qdq_symmetry {raw_sym!r} incompatible with profile {profile.qdq_symmetry!r}"

    raw_prec = meta.get("precision")
    if isinstance(raw_prec, str) and raw_prec not in ("", "fp32", "base"):
        if raw_prec not in profile.ponnx_precision_candidates:
            return f"precision {raw_prec!r} not in ponnx_precision_candidates"
        mapped_scheme = _PRECISION_TO_SCHEME.get(raw_prec)
        if mapped_scheme is not None and mapped_scheme not in profile.allowed_schemes:
            return f"precision {raw_prec!r} scheme {mapped_scheme.value!r} not in allowed_schemes"
        if raw_prec in ("int8_qdq", "int8_dynamic", "int8_static_qdq") and not profile.int8_kernels:
            return f"precision {raw_prec!r} requires int8_kernels=True"
        if raw_prec == "int8_dynamic" and not profile.allow_dynamic_quant:
            return "precision 'int8_dynamic' disallowed by allow_dynamic_quant=False"
        if probed_precisions is not None:
            probe_prec_key = "int8_static_qdq" if raw_prec == "int8_qdq" else raw_prec
            if probe_prec_key not in probed_precisions:
                return f"precision {raw_prec!r} failed live probe_ep_capabilities"

    if probed_precisions is not None:
        for inferred_prec in sorted(_graph_inferred_precisions(cand_model.graph)):
            if inferred_prec not in probed_precisions:
                return f"inferred graph precision {inferred_prec!r} failed live probe_ep_capabilities"

    if probe_res is not None:
        if not probe_res.supports_conv_fp16 and _graph_has_conv_fp16(cand_model.graph):
            return "FP16 Conv/ConvTranspose failed live probe_ep_capabilities (supports_conv_fp16=False)"
        if not probe_res.supports_int8_per_channel and _graph_has_per_channel_qdq(cand_model.graph):
            return "per-channel INT8 QDQ failed live probe_ep_capabilities (supports_int8_per_channel=False)"
        if not probe_res.supports_int8_asymmetric_qdq and (
            raw_sym in ("asymmetric_static", "symmetric_weight_asymmetric_act")
            or _graph_has_asymmetric_qdq(cand_model.graph)
        ):
            return "asymmetric INT8 QDQ failed live probe_ep_capabilities (supports_int8_asymmetric_qdq=False)"

    return _check_graph_nodes_legality(cand_model.graph, profile)


def filter_candidates_for_backend(
    ponnx_model: ModelProto,
    candidates_by_group: Mapping[str, Sequence[ModelProto]],
    backend: str,
    *,
    target_profile: TargetBackendProfile | None = None,
    probe_ep: bool = False,
    provider_options: dict[str, Any] | None = None,
) -> tuple[dict[str, list[int]], dict[str, Any]]:
    """Filter choice-group candidates against declarative target YAML legality rules.

    Always retains baseline candidate ``0`` in every non-empty group so the
    monotonicity floor and parity reference remain intact.
    """
    profile = (
        resolve_profile(target_profile)
        if target_profile is not None
        else TargetBackendProfile.for_backend(backend)
    )
    probed_precisions: frozenset[str] | None = None
    probe_res: EpProbeResult | None = None
    if probe_ep:
        if provider_options is not None:
            probe_res = probe_ep_capabilities(
                profile.ep_name,
                provider_options=provider_options,
                opset_version=profile.opset_version,
            )
        else:
            probe_res = probe_ep_capabilities(
                profile.ep_name,
                opset_version=profile.opset_version,
            )
        if not probe_res.active:
            raise RuntimeError(
                f"Execution provider {profile.ep_name!r} is not active during live capability probe"
            )
        probed_precisions = frozenset(probe_res.supported_precision_candidates)

    meta_by_group = _extract_group_candidate_meta(ponnx_model)
    allowed_by_group: dict[str, list[int]] = {}
    rejected_reasons: dict[str, dict[int, str]] = {}
    total_candidates = 0
    kept_candidates = 0

    for group_id, cand_models in candidates_by_group.items():
        num_cands = len(cand_models)
        total_candidates += num_cands
        if num_cands == 0:
            allowed_by_group[group_id] = []
            continue

        group_meta = meta_by_group.get(group_id, [])
        kept: list[int] = [0]
        group_rejected: dict[int, str] = {}
        for idx in range(1, num_cands):
            meta = group_meta[idx] if idx < len(group_meta) else {}
            reason = _check_candidate_legality(
                cand_models[idx],
                meta,
                profile,
                probed_precisions=probed_precisions,
                probe_res=probe_res,
            )
            if reason is None:
                kept.append(idx)
            else:
                group_rejected[idx] = reason
        allowed_by_group[group_id] = kept
        kept_candidates += len(kept)
        if group_rejected:
            rejected_reasons[group_id] = group_rejected

    report: dict[str, Any] = {
        "target_profile_name": profile.name,
        "ep_name": profile.ep_name,
        "qdq_dialect": profile.qdq_dialect.value,
        "tile_alignment": profile.tile_alignment,
        "fmha_min_block_sparsity": profile.fmha_min_block_sparsity,
        "prefer_custom_sparse_plugin": profile.prefer_custom_sparse_plugin,
        "unroll_fixed_scan": profile.unroll_fixed_scan,
        "opset_version": profile.opset_version,
        "qdq_symmetry": profile.qdq_symmetry,
        "quant_format": profile.quant_format,
        "int8_kernels": profile.int8_kernels,
        "allow_dynamic_quant": profile.allow_dynamic_quant,
        "supports_fp64_trig": profile.supports_fp64_trig,
        "ponnx_precision_candidates": list(profile.ponnx_precision_candidates),
        "allowed_schemes": [scheme.value for scheme in profile.allowed_schemes],
        "probe_ep": bool(probe_ep),
        "probed_precisions": sorted(probed_precisions) if probed_precisions is not None else None,
        "total_candidates": total_candidates,
        "kept_candidates": kept_candidates,
        "filtered_count": total_candidates - kept_candidates,
        "rejected_reasons": rejected_reasons,
    }
    return allowed_by_group, report


def extract_backend_preferred_seeds(
    ponnx_model: ModelProto,
    candidates_by_group: Mapping[str, Sequence[ModelProto]],
    profile: TargetBackendProfile,
    allowed_candidates_by_group: Mapping[str, Sequence[int]] | None = None,
) -> list[dict[str, int]]:
    """Build uniform precision seeds ordered by ``profile.ponnx_precision_candidates``."""
    if not candidates_by_group:
        return []

    meta_by_group = _extract_group_candidate_meta(ponnx_model)
    ordered_groups = list(candidates_by_group.keys())
    seeds: list[dict[str, int]] = []
    seen: set[tuple[tuple[str, int], ...]] = set()

    for target_prec in profile.ponnx_precision_candidates:
        seed: dict[str, int] = {}
        for gid in ordered_groups:
            num_cands = len(candidates_by_group[gid])
            allowed = (
                {int(i) for i in allowed_candidates_by_group[gid]}
                if allowed_candidates_by_group is not None and gid in allowed_candidates_by_group
                else set(range(num_cands))
            )
            group_meta = meta_by_group.get(gid, [])
            best_idx = 0
            fallback_match: int | None = None
            for idx, meta in enumerate(group_meta):
                if idx not in allowed or idx >= num_cands:
                    continue
                if meta.get("precision") != target_prec:
                    continue
                if meta.get("precision_source") == "baseline":
                    best_idx = idx
                    break
                if fallback_match is None:
                    fallback_match = idx
            else:
                if fallback_match is not None:
                    best_idx = fallback_match
            seed[gid] = best_idx

        if all(val == 0 for val in seed.values()):
            continue
        key = tuple((gid, seed[gid]) for gid in ordered_groups)
        if key not in seen:
            seen.add(key)
            seeds.append(seed)
    return seeds
