# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Fidelity-gated quantization scheme choices (FP32/FP16/INT8-QDQ) as ``.ponnx`` ChoiceSites."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import math
from typing import Any

import numpy as np
import onnx
from onnx import GraphProto, ModelProto, NodeProto, TensorProto, ValueInfoProto, helper, numpy_helper
import onnxruntime as ort
import torch

from markat.config import QuantScheme, QuantizationConfig
from markat.ponnx.schema import (
    PONNX_DOMAIN,
    PONNX_OPSET_VERSION,
    PONNX_VERSION,
    PONNX_VERSION_PROP,
    make_choice_site_node,
)
from markat.quantization.protection import is_protected_module
from markat.report import FidelityMetrics, LayerQuantDecision

VALID_PONNX_PRECISIONS: frozenset[str] = frozenset({"fp32", "fp16", "int8_qdq"})
_ELIGIBLE_QUANT_OPS: frozenset[str] = frozenset({"Gemm", "MatMul", "Conv"})
_QDQ_OVERHEAD_PASSES_BY_SCHEME: dict[str, int] = {
    "fp32": 0,
    "fp16": 2,
    "int8_qdq": 3,
}
_BITS_PER_WEIGHT_BY_SCHEME: dict[str, float] = {
    "fp32": 32.0,
    "fp16": 16.0,
    "int8_qdq": 8.0,
}


@dataclass(frozen=True)
class PrecisionCandidateSpec:
    """Fidelity-verified precision candidate metadata for a ``.ponnx`` ChoiceSite."""

    scheme: str
    sqnr_db: float
    max_abs_err: float
    cosine_sim: float
    cost_vec: dict[str, float] = field(default_factory=dict)
    locked: bool = False

    def __post_init__(self) -> None:
        if self.scheme not in VALID_PONNX_PRECISIONS:
            raise ValueError(
                f"Unsupported precision scheme {self.scheme!r}; "
                f"expected one of {sorted(VALID_PONNX_PRECISIONS)}"
            )

    def to_meta_dict(self) -> dict[str, Any]:
        """Serialize to a canonical JSON-compatible dictionary for ``candidate_meta_json``."""
        meta: dict[str, Any] = {
            "scheme": self.scheme,
            "sqnr_db": float(self.sqnr_db),
            "max_abs_err": float(self.max_abs_err),
            "cosine_sim": float(self.cosine_sim),
            "cost_vec": {str(k): float(v) for k, v in self.cost_vec.items()},
        }
        if self.locked:
            meta["locked"] = True
        return meta


@dataclass(frozen=True)
class PonnXQuantChoicePlan:
    """Result of planning and annotating quantization choices on a ``.ponnx`` model."""

    model: ModelProto
    site_candidates: dict[str, tuple[PrecisionCandidateSpec, ...]]
    locked_sites: tuple[str, ...]


def _normalize_calibration_inputs(
    calibration_inputs: Sequence[Mapping[str, np.ndarray]] | Mapping[str, np.ndarray],
) -> list[dict[str, np.ndarray]]:
    if isinstance(calibration_inputs, Mapping):
        batches = [dict(calibration_inputs)]
    else:
        batches = [dict(batch) for batch in calibration_inputs]
    if not batches:
        raise ValueError("calibration_inputs must be non-empty")
    return batches


def _resolve_shared_initializers(
    fp32_subgraph: GraphProto,
    shared_initializers: Mapping[str, np.ndarray | TensorProto] | None,
) -> dict[str, TensorProto]:
    resolved: dict[str, TensorProto] = {}
    if shared_initializers is not None:
        for name, val in shared_initializers.items():
            if isinstance(val, TensorProto):
                tp = TensorProto()
                tp.CopyFrom(val)
                tp.name = name
                resolved[name] = tp
            else:
                resolved[name] = numpy_helper.from_array(np.asarray(val), name=name)
    for init in fp32_subgraph.initializer:
        resolved[init.name] = init
    return resolved


def _is_float_tensor(tp: TensorProto) -> bool:
    return tp.data_type in (TensorProto.FLOAT, TensorProto.FLOAT16, TensorProto.BFLOAT16, TensorProto.DOUBLE)


def _compute_cost_vec(
    scheme: str,
    subgraph: GraphProto,
    weight_map: Mapping[str, TensorProto],
) -> dict[str, float]:
    weight_elems = 0
    for init in weight_map.values():
        if _is_float_tensor(init):
            arr = numpy_helper.to_array(init)
            weight_elems += int(arr.size)
    bits = _BITS_PER_WEIGHT_BY_SCHEME[scheme]
    weight_bytes = float(weight_elems) * (bits / 8.0)
    return {
        "weight_bytes": weight_bytes,
        "bits_per_weight": bits,
        "qdq_overhead_passes": float(_QDQ_OVERHEAD_PASSES_BY_SCHEME[scheme]),
        "op_count": float(len(subgraph.node)),
    }


def _collect_bias_inputs(subgraph: GraphProto) -> set[str]:
    bias_names: set[str] = set()
    for node in subgraph.node:
        if node.op_type in ("Gemm", "Conv") and len(node.input) >= 3 and node.input[2]:
            bias_names.add(node.input[2])
    return bias_names


def _is_float_value_info(vi: ValueInfoProto) -> bool:
    if vi.type.WhichOneof("value") != "tensor_type":
        return False
    return vi.type.tensor_type.elem_type in (TensorProto.FLOAT, TensorProto.FLOAT16, TensorProto.BFLOAT16)


def _build_fp16_candidate(
    fp32_subgraph: GraphProto,
    weight_map: Mapping[str, TensorProto],
) -> GraphProto:
    """Build an FP16 candidate subgraph referencing shared float weights without duplicating them."""
    cast_nodes: list[NodeProto] = []
    remap: dict[str, str] = {}

    for vi in fp32_subgraph.input:
        if _is_float_value_info(vi):
            cast_name = f"{vi.name}_fp16"
            cast_nodes.append(
                helper.make_node("Cast", inputs=[vi.name], outputs=[cast_name], name=f"{vi.name}_cast_fp16", to=TensorProto.FLOAT16)
            )
            remap[vi.name] = cast_name

    for w_name, tp in weight_map.items():
        if _is_float_tensor(tp) and w_name not in remap:
            cast_name = f"{w_name}_fp16"
            cast_nodes.append(
                helper.make_node("Cast", inputs=[w_name], outputs=[cast_name], name=f"{w_name}_cast_fp16", to=TensorProto.FLOAT16)
            )
            remap[w_name] = cast_name

    out_names = {vi.name for vi in fp32_subgraph.output}
    body_nodes: list[NodeProto] = []
    for idx, orig in enumerate(fp32_subgraph.node):
        cloned = NodeProto()
        cloned.CopyFrom(orig)
        cloned.name = f"{orig.name or f'op_{idx}'}_fp16"
        for i, inp in enumerate(cloned.input):
            if inp in remap:
                cloned.input[i] = remap[inp]
        for i, out in enumerate(cloned.output):
            if out in out_names:
                cloned.output[i] = f"{out}_fp16_out"
        body_nodes.append(cloned)

    tail_casts: list[NodeProto] = []
    for vi in fp32_subgraph.output:
        if _is_float_value_info(vi):
            tail_casts.append(
                helper.make_node(
                    "Cast",
                    inputs=[f"{vi.name}_fp16_out"],
                    outputs=[vi.name],
                    name=f"{vi.name}_cast_fp32",
                    to=TensorProto.FLOAT,
                )
            )

    return helper.make_graph(
        nodes=[*cast_nodes, *body_nodes, *tail_casts],
        name=f"{fp32_subgraph.name or 'subgraph'}_fp16",
        inputs=list(fp32_subgraph.input),
        outputs=list(fp32_subgraph.output),
        initializer=[],
    )


def _symmetric_int8_scale(arr: np.ndarray) -> float:
    amax = float(np.max(np.abs(arr.astype(np.float32)))) if arr.size > 0 else 0.0
    return max(amax / 127.0, 1e-8)


def _make_qdq_pair(
    tensor_name: str,
    scale_val: float,
    qdq_inits: list[TensorProto],
    qdq_nodes: list[NodeProto],
    prefix: str,
) -> str:
    scale_name = f"{prefix}_{tensor_name}_scale"
    zp_name = f"{prefix}_{tensor_name}_zp"
    q_name = f"{prefix}_{tensor_name}_q"
    dq_name = f"{prefix}_{tensor_name}_dq"
    qdq_inits.append(numpy_helper.from_array(np.array(scale_val, dtype=np.float32), name=scale_name))
    qdq_inits.append(numpy_helper.from_array(np.array(0, dtype=np.int8), name=zp_name))
    qdq_nodes.append(
        helper.make_node("QuantizeLinear", inputs=[tensor_name, scale_name, zp_name], outputs=[q_name], name=f"{prefix}_{tensor_name}_quant")
    )
    qdq_nodes.append(
        helper.make_node("DequantizeLinear", inputs=[q_name, scale_name, zp_name], outputs=[dq_name], name=f"{prefix}_{tensor_name}_dequant")
    )
    return dq_name


def _build_int8_qdq_candidate(
    fp32_subgraph: GraphProto,
    weight_map: Mapping[str, TensorProto],
    batches: Sequence[Mapping[str, np.ndarray]],
    site_id: str,
) -> GraphProto:
    """Build an INT8-QDQ candidate subgraph referencing shared float weights without duplicating them."""
    prefix = f"qdq_{site_id}".replace(".", "_")
    bias_inputs = _collect_bias_inputs(fp32_subgraph)
    qdq_inits: list[TensorProto] = []
    qdq_nodes: list[NodeProto] = []
    remap: dict[str, str] = {}

    for vi in fp32_subgraph.input:
        if _is_float_value_info(vi) and vi.name not in bias_inputs:
            act_arrays = [np.asarray(b[vi.name], dtype=np.float32) for b in batches if vi.name in b]
            if act_arrays:
                scale_val = max(_symmetric_int8_scale(arr) for arr in act_arrays)
                remap[vi.name] = _make_qdq_pair(vi.name, scale_val, qdq_inits, qdq_nodes, prefix)

    for w_name, tp in weight_map.items():
        if _is_float_tensor(tp) and w_name not in bias_inputs and w_name not in remap:
            w_arr = numpy_helper.to_array(tp)
            scale_val = _symmetric_int8_scale(w_arr)
            remap[w_name] = _make_qdq_pair(w_name, scale_val, qdq_inits, qdq_nodes, prefix)

    body_nodes: list[NodeProto] = []
    for idx, orig in enumerate(fp32_subgraph.node):
        cloned = NodeProto()
        cloned.CopyFrom(orig)
        cloned.name = f"{orig.name or f'op_{idx}'}_int8_qdq"
        for i, inp in enumerate(cloned.input):
            if inp in remap:
                cloned.input[i] = remap[inp]
        body_nodes.append(cloned)

    return helper.make_graph(
        nodes=[*qdq_nodes, *body_nodes],
        name=f"{fp32_subgraph.name or 'subgraph'}_int8_qdq",
        inputs=list(fp32_subgraph.input),
        outputs=list(fp32_subgraph.output),
        initializer=qdq_inits,
    )


def _run_subgraph_ort(
    subgraph: GraphProto,
    shared_weights: Mapping[str, TensorProto],
    batches: Sequence[Mapping[str, np.ndarray]],
    opset_version: int = 17,
) -> list[list[np.ndarray]]:
    eval_graph = GraphProto()
    eval_graph.CopyFrom(subgraph)
    existing_inits = {init.name for init in eval_graph.initializer}
    input_names = {vi.name for vi in eval_graph.input}
    for name, tp in shared_weights.items():
        if name not in existing_inits and name not in input_names:
            eval_graph.initializer.append(tp)

    eval_model = helper.make_model(
        eval_graph,
        opset_imports=[helper.make_opsetid("", opset_version)],
        ir_version=10,
    )
    sess = ort.InferenceSession(eval_model.SerializeToString(), providers=["CPUExecutionProvider"])
    required_inputs = [inp.name for inp in sess.get_inputs()]
    outputs: list[list[np.ndarray]] = []
    for batch in batches:
        feed = {name: np.asarray(batch[name]) for name in required_inputs}
        outputs.append(list(sess.run(None, feed)))
    return outputs


def _measure_candidate_fidelity(
    ref_outputs: Sequence[Sequence[np.ndarray]],
    cand_outputs: Sequence[Sequence[np.ndarray]],
) -> FidelityMetrics:
    ref_flat = [torch.from_numpy(np.asarray(t, dtype=np.float32).reshape(-1)) for batch in ref_outputs for t in batch]
    cand_flat = [torch.from_numpy(np.asarray(t, dtype=np.float32).reshape(-1)) for batch in cand_outputs for t in batch]
    return FidelityMetrics.compute(torch.cat(ref_flat), torch.cat(cand_flat))


def _evaluate_quant_candidates(
    site_id: str,
    fp32_subgraph: GraphProto,
    calibration_inputs: Sequence[Mapping[str, np.ndarray]] | Mapping[str, np.ndarray],
    *,
    protected_patterns: Sequence[str] | None = None,
    min_sqnr_db: float = 35.0,
    min_cosine: float = 0.995,
    shared_initializers: Mapping[str, np.ndarray | TensorProto] | None = None,
    opset_version: int = 17,
) -> tuple[list[GraphProto], list[PrecisionCandidateSpec], bool]:
    if not site_id:
        raise ValueError("site_id must be a non-empty string")
    if math.isnan(min_sqnr_db):
        raise ValueError("min_sqnr_db must not be NaN")
    if not (-1.0 <= min_cosine <= 1.0):
        raise ValueError(f"min_cosine must be in [-1.0, 1.0], got {min_cosine}")

    batches = _normalize_calibration_inputs(calibration_inputs)
    weight_map = _resolve_shared_initializers(fp32_subgraph, shared_initializers)

    fp32_cost = _compute_cost_vec("fp32", fp32_subgraph, weight_map)
    is_protected = bool(protected_patterns) and is_protected_module(site_id, protected_patterns)
    if is_protected:
        fp32_graph = GraphProto()
        fp32_graph.CopyFrom(fp32_subgraph)
        fp32_graph.name = f"{fp32_subgraph.name or site_id}_fp32"
        spec = PrecisionCandidateSpec(
            scheme="fp32",
            sqnr_db=120.0,
            max_abs_err=0.0,
            cosine_sim=1.0,
            cost_vec=fp32_cost,
            locked=True,
        )
        return [fp32_graph], [spec], True

    fp32_graph = GraphProto()
    fp32_graph.CopyFrom(fp32_subgraph)
    fp32_graph.name = f"{fp32_subgraph.name or site_id}_fp32"

    ref_outputs = _run_subgraph_ort(fp32_graph, weight_map, batches, opset_version=opset_version)
    candidates: list[GraphProto] = [fp32_graph]
    specs: list[PrecisionCandidateSpec] = [
        PrecisionCandidateSpec(
            scheme="fp32",
            sqnr_db=120.0,
            max_abs_err=0.0,
            cosine_sim=1.0,
            cost_vec=fp32_cost,
        )
    ]

    fp16_graph = _build_fp16_candidate(fp32_graph, weight_map)
    fp16_outputs = _run_subgraph_ort(fp16_graph, weight_map, batches, opset_version=opset_version)
    fp16_metrics = _measure_candidate_fidelity(ref_outputs, fp16_outputs)
    if math.isfinite(fp16_metrics.sqnr_db) and fp16_metrics.sqnr_db >= min_sqnr_db and fp16_metrics.cosine_similarity >= min_cosine:
        candidates.append(fp16_graph)
        specs.append(
            PrecisionCandidateSpec(
                scheme="fp16",
                sqnr_db=fp16_metrics.sqnr_db,
                max_abs_err=fp16_metrics.max_abs_error,
                cosine_sim=fp16_metrics.cosine_similarity,
                cost_vec=_compute_cost_vec("fp16", fp16_graph, weight_map),
            )
        )

    qdq_graph = _build_int8_qdq_candidate(fp32_graph, weight_map, batches, site_id)
    qdq_outputs = _run_subgraph_ort(qdq_graph, weight_map, batches, opset_version=opset_version)
    qdq_metrics = _measure_candidate_fidelity(ref_outputs, qdq_outputs)
    if math.isfinite(qdq_metrics.sqnr_db) and qdq_metrics.sqnr_db >= min_sqnr_db and qdq_metrics.cosine_similarity >= min_cosine:
        candidates.append(qdq_graph)
        specs.append(
            PrecisionCandidateSpec(
                scheme="int8_qdq",
                sqnr_db=qdq_metrics.sqnr_db,
                max_abs_err=qdq_metrics.max_abs_error,
                cosine_sim=qdq_metrics.cosine_similarity,
                cost_vec=_compute_cost_vec("int8_qdq", qdq_graph, weight_map),
            )
        )

    return candidates, specs, False


def build_quant_choice_site(
    site_id: str,
    choice_group_id: str,
    fp32_subgraph: GraphProto,
    calibration_inputs: Sequence[Mapping[str, np.ndarray]] | Mapping[str, np.ndarray],
    *,
    protected_patterns: Sequence[str] | None = None,
    min_sqnr_db: float = 35.0,
    min_cosine: float = 0.995,
    shared_initializers: Mapping[str, np.ndarray | TensorProto] | None = None,
) -> NodeProto:
    """Build an ``ai.markat.choice::ChoiceSite`` node for FP32/FP16/INT8-QDQ precision choices.

    When ``site_id`` matches ``protected_patterns``, the site is locked to the
    FP32 baseline candidate only. Non-protected sites include ``candidates[0]``
    as the FP32 baseline followed by FP16 and/or INT8-QDQ candidates that pass
    the ``min_sqnr_db`` and ``min_cosine`` fidelity guardrails, referencing shared
    float weights without duplicating them.
    """
    if not choice_group_id:
        raise ValueError("choice_group_id must be a non-empty string")
    candidates, specs, _ = _evaluate_quant_candidates(
        site_id=site_id,
        fp32_subgraph=fp32_subgraph,
        calibration_inputs=calibration_inputs,
        protected_patterns=protected_patterns,
        min_sqnr_db=min_sqnr_db,
        min_cosine=min_cosine,
        shared_initializers=shared_initializers,
    )
    return make_choice_site_node(
        site_id=site_id,
        choice_group_id=choice_group_id,
        candidates=candidates,
        candidate_meta=[spec.to_meta_dict() for spec in specs],
        inputs=[vi.name for vi in fp32_subgraph.input],
        outputs=[vi.name for vi in fp32_subgraph.output],
        name=site_id,
    )


def _infer_model_value_info(model: ModelProto) -> dict[str, ValueInfoProto]:
    inferred = onnx.shape_inference.infer_shapes(model)
    vi_map: dict[str, ValueInfoProto] = {}
    for vi in (*inferred.graph.input, *inferred.graph.value_info, *inferred.graph.output):
        if vi.name:
            vi_map[vi.name] = vi
    return vi_map


def _collect_activations_ort(
    model: ModelProto,
    batches: Sequence[Mapping[str, np.ndarray]],
    needed_tensors: Sequence[str],
) -> list[dict[str, np.ndarray]]:
    probe_model = ModelProto()
    probe_model.CopyFrom(model)
    if probe_model.ir_version > 10 or probe_model.ir_version == 0:
        probe_model.ir_version = 10
    existing_out = {o.name for o in probe_model.graph.output}
    for name in needed_tensors:
        if name and name not in existing_out:
            probe_model.graph.output.append(helper.make_empty_tensor_value_info(name))
            existing_out.add(name)

    sess = ort.InferenceSession(probe_model.SerializeToString(), providers=["CPUExecutionProvider"])
    out_names = [o.name for o in sess.get_outputs()]
    req_inputs = [inp.name for inp in sess.get_inputs()]
    collected: list[dict[str, np.ndarray]] = []
    for batch in batches:
        feed = {name: np.asarray(batch[name]) for name in req_inputs}
        vals = sess.run(out_names, feed)
        tensor_map = dict(zip(out_names, vals))
        for name in req_inputs:
            tensor_map[name] = feed[name]
        collected.append(tensor_map)
    return collected


def _ensure_ponnx_opset_and_version(model: ModelProto) -> None:
    if not any(imp.domain == PONNX_DOMAIN for imp in model.opset_import):
        model.opset_import.append(helper.make_opsetid(PONNX_DOMAIN, PONNX_OPSET_VERSION))
    if not any(p.key == PONNX_VERSION_PROP for p in model.metadata_props):
        prop = model.metadata_props.add()
        prop.key = PONNX_VERSION_PROP
        prop.value = PONNX_VERSION


def plan_quant_ponnx_choices(
    model: ModelProto,
    calibration_inputs: Sequence[Mapping[str, np.ndarray]] | Mapping[str, np.ndarray],
    *,
    config: QuantizationConfig | None = None,
    quantization_map: Mapping[str, LayerQuantDecision] | None = None,
    protected_patterns: Sequence[str] | None = None,
    min_sqnr_db: float | None = None,
    min_cosine: float = 0.995,
) -> PonnXQuantChoicePlan:
    """Annotate eligible FP32 compute nodes in *model* with fidelity-gated ``.ponnx`` ChoiceSites.

    Integrates with ``QuantizationConfig`` and ``planner.py``'s ``quantization_map``:
    protected modules (matching ``protected_patterns`` or locked to FP32 in
    ``quantization_map``) and sites with fewer than two passing candidates stay
    as plain FP32 nodes so the resulting ``.ponnx`` model always passes
    :func:`markat.ponnx.validate_ponnx` without duplicating float weights.
    """
    batches = _normalize_calibration_inputs(calibration_inputs)
    cfg = config if config is not None else QuantizationConfig()
    patterns = tuple(protected_patterns) if protected_patterns is not None else tuple(cfg.protected_module_patterns)
    sqnr_floor = cfg.min_sqnr_db if min_sqnr_db is None else min_sqnr_db

    out_model = ModelProto()
    out_model.CopyFrom(model)
    init_map = {init.name: init for init in out_model.graph.initializer}
    vi_map = _infer_model_value_info(out_model)

    opset_version = 17
    for imp in out_model.opset_import:
        if imp.domain in ("", "ai.onnx"):
            opset_version = int(imp.version)
            break

    needed_activations: list[str] = []
    for node in out_model.graph.node:
        if node.op_type in _ELIGIBLE_QUANT_OPS:
            for inp in node.input:
                if inp and inp not in init_map:
                    needed_activations.append(inp)

    act_batches = _collect_activations_ort(out_model, batches, needed_activations) if needed_activations else batches

    site_candidates: dict[str, tuple[PrecisionCandidateSpec, ...]] = {}
    locked_sites: list[str] = []
    new_nodes: list[NodeProto] = []
    any_choice_site = False

    for idx, node in enumerate(out_model.graph.node):
        if node.op_type not in _ELIGIBLE_QUANT_OPS:
            new_nodes.append(node)
            continue

        site_id = node.name or f"{node.op_type}_{idx}"
        node_inits = {inp: init_map[inp] for inp in node.input if inp in init_map}
        if not any(_is_float_tensor(tp) for tp in node_inits.values()):
            new_nodes.append(node)
            continue

        act_inputs = [inp for inp in node.input if inp and inp not in init_map]
        sub_inputs = [
            vi_map.get(inp, helper.make_tensor_value_info(inp, TensorProto.FLOAT, None))
            for inp in act_inputs
        ]
        sub_outputs = [
            vi_map.get(out, helper.make_tensor_value_info(out, TensorProto.FLOAT, None))
            for out in node.output
            if out
        ]
        node_copy = NodeProto()
        node_copy.CopyFrom(node)
        fp32_sub = helper.make_graph([node_copy], f"{site_id}_fp32_sub", sub_inputs, sub_outputs)

        planner_decision = quantization_map.get(site_id) if quantization_map is not None else None
        is_locked = is_protected_module(site_id, patterns) or (
            planner_decision is not None
            and planner_decision.scheme == QuantScheme.FP32
            and is_protected_module(planner_decision.node_name, patterns)
        )

        effective_patterns = patterns if not is_locked else (*patterns, site_id)
        node_batches = [{inp: b[inp] for inp in act_inputs if inp in b} for b in act_batches]
        candidates, specs, locked = _evaluate_quant_candidates(
            site_id=site_id,
            fp32_subgraph=fp32_sub,
            calibration_inputs=node_batches,
            protected_patterns=effective_patterns,
            min_sqnr_db=sqnr_floor,
            min_cosine=min_cosine,
            shared_initializers=node_inits,
            opset_version=opset_version,
        )
        site_candidates[site_id] = tuple(specs)

        if locked or len(candidates) < 2:
            locked_sites.append(site_id)
            new_nodes.append(node)
            continue

        choice_node = make_choice_site_node(
            site_id=site_id,
            choice_group_id=f"quant:{site_id}",
            candidates=candidates,
            candidate_meta=[spec.to_meta_dict() for spec in specs],
            inputs=act_inputs,
            outputs=[out for out in node.output if out],
            name=site_id,
        )
        new_nodes.append(choice_node)
        any_choice_site = True

    del out_model.graph.node[:]
    out_model.graph.node.extend(new_nodes)
    if any_choice_site:
        _ensure_ponnx_opset_and_version(out_model)

    return PonnXQuantChoicePlan(
        model=out_model,
        site_candidates=site_candidates,
        locked_sites=tuple(locked_sites),
    )


def annotate_model_quant_choices(
    model: ModelProto,
    calibration_inputs: Sequence[Mapping[str, np.ndarray]] | Mapping[str, np.ndarray],
    *,
    config: QuantizationConfig | None = None,
    quantization_map: Mapping[str, LayerQuantDecision] | None = None,
    protected_patterns: Sequence[str] | None = None,
    min_sqnr_db: float | None = None,
    min_cosine: float = 0.995,
) -> ModelProto:
    """Return a ``.ponnx`` ``ModelProto`` with eligible compute nodes annotated as quantization ChoiceSites."""
    return plan_quant_ponnx_choices(
        model,
        calibration_inputs,
        config=config,
        quantization_map=quantization_map,
        protected_patterns=protected_patterns,
        min_sqnr_db=min_sqnr_db,
        min_cosine=min_cosine,
    ).model
