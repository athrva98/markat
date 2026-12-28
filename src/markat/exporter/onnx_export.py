# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Export simplified PyTorch/FX models and multi-rate Robotics/AV bundles to validated ONNX + QDQ."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
import copy
import json
from pathlib import Path
import re
import tempfile
from typing import Any, Literal, Sequence
import warnings

from google.protobuf.message import EncodeError
import numpy as np
import onnx
from onnx import helper
import onnxruntime as ort
import onnxscript
import torch
import torch.nn as nn

import markat
from markat.backends.profiles import TargetBackendProfile
from markat.exporter.dtype_gating import assert_exportable_dtypes
from markat.ir.regions import unroll_scan_regions
from markat.ir.weight_store import cow_clone
from markat.report import FidelityMetrics
from markat.robotics.loop_hoister import (
    HoistedDiffusionRollout,
    RolloutConvention,
    SceneCacheQuantization,
    _rollout_time_grid,
    _validate_rollout_convention,
    calibrate_scene_cache_quantization,
)
from markat.structure.ops import BlockSparseAttention


# ---------------------------------------------------------------------------
# Register surgical `markat::BlockSparseAttention` custom plugin op & schema
# ---------------------------------------------------------------------------
if not (hasattr(torch.ops, "markat") and hasattr(torch.ops.markat, "block_sparse_attn")):

    @torch.library.custom_op("markat::block_sparse_attn", mutates_args=())
    def _block_sparse_attn_op(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        kv_indices: torch.Tensor,
        block_q: int,
        block_kv: int,
    ) -> torch.Tensor:
        # Reference fallback execution when invoked eagerly in Python
        return torch.nn.functional.scaled_dot_product_attention(q, k, v)

    @_block_sparse_attn_op.register_fake
    def _block_sparse_attn_fake(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        kv_indices: torch.Tensor,
        block_q: int,
        block_kv: int,
    ) -> torch.Tensor:
        return torch.empty_like(q)


_MARKAT_ONNX_OPSET = onnxscript.values.Opset(domain="markat", version=1)
_BSA_OP_SCHEMA = onnx.defs.OpSchema(
    "BlockSparseAttention",
    "markat",
    1,
    inputs=[
        onnx.defs.OpSchema.FormalParameter("Q", "T"),
        onnx.defs.OpSchema.FormalParameter("K", "T"),
        onnx.defs.OpSchema.FormalParameter("V", "T"),
        onnx.defs.OpSchema.FormalParameter("kv_block_indices", "TIdx"),
    ],
    outputs=[onnx.defs.OpSchema.FormalParameter("Y", "T")],
    type_constraints=[
        ("T", ["tensor(float)", "tensor(float16)", "tensor(bfloat16)"], "Activation dtype"),
        ("TIdx", ["tensor(int64)"], "Block CSR KV indices"),
    ],
    attributes=[
        onnx.defs.OpSchema.Attribute("block_q", onnx.defs.OpSchema.AttrType.INT, "Query tile size"),
        onnx.defs.OpSchema.Attribute("block_kv", onnx.defs.OpSchema.AttrType.INT, "KV tile size"),
    ],
)
_MARKAT_BSA_ONNX_OP = onnxscript.values.Op(
    _MARKAT_ONNX_OPSET, "BlockSparseAttention", op_schema=_BSA_OP_SCHEMA
)


def _translate_markat_block_sparse_attn(
    q: Any,
    k: Any,
    v: Any,
    kv_indices: Any,
    block_q: int = 32,
    block_kv: int = 32,
) -> Any:
    return _MARKAT_BSA_ONNX_OP(q, k, v, kv_indices, block_q=block_q, block_kv=block_kv)


# ---------------------------------------------------------------------------
# MKT-1333: decomposition for aten._fused_rms_norm / aten.rms_norm
# ---------------------------------------------------------------------------
# The decomposed-RMSNorm recognizer (MKT-1325) rewrites chains to a fused
# rms_norm node. Depending on backend and torch version, capturing that node
# with torch.export produces aten.rms_norm or aten._fused_rms_norm in the
# ExportedProgram graph. The dynamo ONNX exporter on torch 2.11 has no ONNX
# function or decomposition for aten._fused_rms_norm below opset 23
# (pytorch/pytorch#168306), so export dies at translation time even though
# aten.rms_norm decomposes fine -- which is why the FX-graph probe in
# MKT-1325 (re-captured on CPU as aten.rms_norm) passed while the bundle
# path, whose graph already carried the fused op, failed.
# torch.onnx.export exposes no `decompositions` kwarg on the supported
# versions (2.13 verified by signature inspection; the 2.11 exporter trace
# in pytorch/pytorch#168306 shows the same export() surface), so Markat
# applies the decomposition to the captured ExportedProgram itself
# (ExportedProgram.run_decompositions) before handing the program to the
# exporter, and also gap-fills torch's global decomposition table so a bare
# torch.onnx.export in the same process picks the decomposition up. The
# decomposition is plain tensor ops, traceable by both paths, with exactly
# the aten kernel's semantics (verified bitwise-equal to
# aten._fused_rms_norm on torch 2.13 across fp32/fp16/bf16/fp64, with and
# without weight, eps given and None).


def _decompose_fused_rms_norm(
    input: torch.Tensor,
    normalized_shape: Sequence[int],
    weight: torch.Tensor | None,
    eps: float | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Decompose ``aten._fused_rms_norm`` to primitive ops (MKT-1333)."""
    dims_to_reduce = [input.dim() - i - 1 for i in range(len(normalized_shape))]
    computation_dtype = (
        torch.float32
        if input.dtype in (torch.float16, torch.bfloat16)
        else torch.complex64
        if input.dtype == torch.complex32
        else input.dtype
    )
    upcasted = input.to(computation_dtype)
    if eps is None:
        eps_value = (
            torch.finfo(torch.float32).eps
            if computation_dtype in (torch.float32, torch.complex64)
            else torch.finfo(torch.float64).eps
        )
    else:
        eps_value = eps
    inv_rms = torch.rsqrt(
        upcasted.pow(2).mean(dim=dims_to_reduce, keepdim=True) + eps_value
    )
    normalized = upcasted.mul(inv_rms)
    if weight is not None:
        normalized = normalized.mul(weight)
    return normalized.to(input.dtype), inv_rms


def _decompose_rms_norm(
    input: torch.Tensor,
    normalized_shape: Sequence[int],
    weight: torch.Tensor | None = None,
    eps: float | None = None,
) -> torch.Tensor:
    """Decompose ``aten.rms_norm`` (the single-output form of the fused op)."""
    return _decompose_fused_rms_norm(input, normalized_shape, weight, eps)[0]


def _fused_rms_norm_op() -> Any | None:
    """Resolve ``aten._fused_rms_norm.default``, or ``None`` where absent.

    The op was added in torch 2.8, but the supported floor is
    ``torch>=2.4.0`` and this module is imported eagerly by
    ``markat/__init__``, so resolution must never raise: callers treat
    ``None`` as "no fused RMSNorm op can appear on this torch version",
    and registration/decomposition become no-ops for the fused key.
    """
    return getattr(getattr(torch.ops.aten, "_fused_rms_norm", None), "default", None)


def _rms_norm_decomposition_table() -> dict[Any, Any]:
    """Markat's aten-to-aten decomposition table for the RMSNorm ops."""
    table: dict[Any, Any] = {torch.ops.aten.rms_norm.default: _decompose_rms_norm}
    fused_op = _fused_rms_norm_op()
    if fused_op is not None:
        table[fused_op] = _decompose_fused_rms_norm
    return table


def _ensure_fused_rms_norm_decomposition_registered() -> None:
    """Gap-fill torch's global decomposition table for the fused RMSNorm op.

    Never overwrites a torch-provided decomposition: on versions whose
    exporter already decomposes ``aten._fused_rms_norm`` natively (2.13
    verified) this is a no-op, and on versions where the entry is missing
    (2.11) the dynamo exporter's onnx-friendly decomposition table, built
    as ``default_decompositions()`` union ``decomposition_table``, picks the
    Markat decomposition up. On torch < 2.8 the op does not exist, the
    resolver returns ``None``, and registration is a no-op.
    """
    fused_op = _fused_rms_norm_op()
    if fused_op is None:
        return
    from torch._decomp import decomposition_table

    decomposition_table.setdefault(fused_op, _decompose_fused_rms_norm)


def _is_rms_norm_target(target: Any) -> bool:
    name = getattr(target, "__name__", "").split(".", 1)[0]
    return name in ("rms_norm", "_fused_rms_norm") or str(target) in (
        "aten.rms_norm",
        "aten._fused_rms_norm",
    )


def _is_fused_rms_norm_target(target: Any) -> bool:
    name = getattr(target, "__name__", "").split(".", 1)[0]
    return name == "_fused_rms_norm" or str(target) == "aten._fused_rms_norm"


def _model_contains_rms_norm(model: nn.Module, *, fused_only: bool = False) -> bool:
    """Whether a module's FX graphs (or ``nn.RMSNorm`` leaves) carry RMSNorm."""
    if not fused_only and any(isinstance(sub, nn.RMSNorm) for sub in model.modules()):
        return True
    is_target = _is_fused_rms_norm_target if fused_only else _is_rms_norm_target
    for sub in model.modules():
        if isinstance(sub, torch.fx.GraphModule) and any(
            is_target(node.target) for node in sub.graph.nodes
        ):
            return True
    return False


def _pre_decompose_rms_norm(
    model: nn.Module,
    example_inputs: tuple[Any, ...],
    dynamic_shapes: Any | None,
) -> torch.export.ExportedProgram | None:
    """Capture ``model`` and decompose its RMSNorm ops before ONNX export.

    Returns the decomposed ExportedProgram, or ``None`` to fall back to the
    plain module export path when capture/decomposition fails on a graph
    without the fused op (the exporter then tries its own capture
    strategies). When the input graph carries ``aten._fused_rms_norm`` and
    decomposition cannot be applied, raises a RuntimeError naming the op
    and the workaround instead of letting the exporter die with a
    ConversionError.
    """
    try:
        exported = torch.export.export(
            model, example_inputs, strict=False, dynamic_shapes=dynamic_shapes
        )
        return exported.run_decompositions(_rms_norm_decomposition_table())
    except Exception as exc:
        if _fused_rms_norm_op() is not None and _model_contains_rms_norm(
            model, fused_only=True
        ):
            raise RuntimeError(
                "Markat could not decompose aten._fused_rms_norm for ONNX export; "
                "the dynamo exporter has no ONNX function or decomposition for "
                "this op below opset 23 on this torch version. Workaround: "
                "export the decomposed RMSNorm form (pow -> mean -> rsqrt -> "
                f"mul chain) instead of the fused op, or upgrade torch. Original error: {type(exc).__name__}: {exc}"
            ) from exc
        return None


_ensure_fused_rms_norm_decomposition_registered()


def _dim_allows_two(dim_spec: Any) -> bool:
    """Whether a ``torch.export.Dim`` specification permits extent 2."""
    if dim_spec is torch.export.Dim.DYNAMIC or dim_spec is torch.export.Dim.AUTO:
        return True
    d_min = getattr(dim_spec, "min", None)
    d_max = getattr(dim_spec, "max", None)
    if isinstance(d_min, int) and isinstance(d_max, int):
        return d_min <= 2 <= d_max
    return False


def _expand_unit_dynamic_axes_for_export(
    model: Any,
    example_inputs: tuple[Any, ...],
    dynamic_shapes: Any | None,
) -> tuple[Any, ...]:
    """Expand unit-sized dynamic axes to 2 for ``torch.onnx.export`` tracing.

    PyTorch modules such as ``nn.MultiheadAttention`` specialize ``bsz == 1``
    when traced with a batch-1 example, which causes ``torch.export`` to lock
    the declared dynamic axis to constant ``1``. Tracing with extent ``2`` on
    unit dynamic axes that allow ``2`` avoids 0/1 specialization without
    altering the caller's ``example_inputs`` used for ORT verification.
    """
    if dynamic_shapes is None:
        return example_inputs
    if isinstance(dynamic_shapes, dict):
        if isinstance(model, torch.fx.GraphModule):
            names = [n.name for n in model.graph.nodes if n.op == "placeholder"]
        else:
            import inspect

            names = list(inspect.signature(model.forward).parameters)
        if len(names) != len(example_inputs):
            return example_inputs
        specs = [dynamic_shapes.get(name) for name in names]
    elif isinstance(dynamic_shapes, (tuple, list)):
        if len(dynamic_shapes) != len(example_inputs):
            return example_inputs
        specs = list(dynamic_shapes)
    else:
        return example_inputs

    expanded: list[Any] = []
    for arg, spec in zip(example_inputs, specs):
        if isinstance(arg, torch.Tensor) and isinstance(spec, dict):
            repeats = [1] * arg.ndim
            for axis, dim_spec in spec.items():
                if (
                    isinstance(axis, int)
                    and 0 <= axis < arg.ndim
                    and arg.shape[axis] == 1
                    and _dim_allows_two(dim_spec)
                ):
                    repeats[axis] = 2
            if any(r > 1 for r in repeats):
                arg = arg.repeat(*repeats)
        expanded.append(arg)
    return tuple(expanded)


@dataclass
class ONNXExportReport:
    """Validation, QDQ count, EP single-partition legality, and ORT parity telemetry."""

    onnx_path: Path | None
    #: Serialized artifact bytes: the on-disk ``.onnx`` plus its ``.onnx.data``
    #: sidecar when external data was written, the file size when a single-file
    #: artifact was written, or the in-memory protobuf size when no path was
    #: requested.
    model_size_bytes: int
    total_nodes: int
    #: Top-level node counts only. Ops inside ``If``/``Loop``/``Scan`` subgraphs
    #: are inspected recursively by the EP audit but are not merged here.
    op_histogram: dict[str, int] = field(default_factory=dict)
    num_quantize_nodes: int = 0
    num_dequantize_nodes: int = 0
    custom_plugin_nodes: list[str] = field(default_factory=list)
    unsupported_ep_ops: list[str] = field(default_factory=list)
    nvdla_illegal_ops: list[str] = field(default_factory=list)
    estimated_ep_partitions: int = 1
    onnx_checker_passed: bool = False
    #: Sidecar written next to the artifact (``<artifact>.data``) when weights
    #: were externalized, otherwise ``None``.
    external_data_path: Path | None = None
    ort_fidelity: FidelityMetrics | None = None
    #: Quantized-op fusion counts from the provider-optimized graph (see
    #: :func:`_audit_quantized_fusion`). Empty when the audit is not applicable
    #: (custom-domain graph, external-data artifact, or no Q/DQ nodes).
    fusion_audit: dict[str, int] = field(default_factory=dict)
    #: Elementwise ops recomputed in FP32 by the MKT-1373 bf16/float64
    #: contract (see :func:`_upcast_fp32_elementwise`); 0 when no bf16 or
    #: float64 tensor reached such an op.
    num_fp32_compute_upcasts: int = 0
    #: Candidate ops left untouched because an input dtype could not be
    #: resolved from the exported graph (never silent: also a RuntimeWarning
    #: at export time).
    num_fp32_compute_declined: int = 0
    #: Per-output ORT fidelity (MKT-1374): one entry per certified output
    #: index, in graph-output order, covering *every* exported output --
    #: never only output 0. Empty when ORT verification did not run, or
    #: when neither side produced any tensor output.
    #: ``ort_fidelity`` is the per-field worst aggregate over these entries
    #: (max of errors, min of SQNR/cosine), so existing consumers reading
    #: ``ort_fidelity`` certify all outputs without a schema change; for a
    #: single output the aggregate is that output's metrics unchanged.
    ort_fidelity_per_output: tuple[FidelityMetrics, ...] = ()
    #: Index of the worst per-output entry (lowest SQNR, then highest
    #: relative-L2, then highest max-abs error, then lowest index), or
    #: ``None`` when there are no per-output entries.
    ort_fidelity_worst_output_index: int | None = None
    #: Structural ORT-verification mismatches recorded instead of silently
    #: truncating: output-count differences, per-output shape mismatches,
    #: and outputs that cannot be converted compared as tensors. Any entry
    #: here forces the affected per-output (and therefore aggregate)
    #: fidelity to the failing sentinel.
    ort_fidelity_mismatches: tuple[str, ...] = ()
    #: Exact ONNX checker error that triggered an ``optimize=False`` retry
    #: during export, or ``None`` when no fallback occurred.
    optimize_fallback_reason: str | None = None

    @property
    def is_zero_fallback_single_partition(self) -> bool:
        return len(self.unsupported_ep_ops) == 0 and self.estimated_ep_partitions == 1

    def summary(self) -> str:
        lines = [
            "=== Markat ONNX/QDQ Export & EP Validation Report ===",
            f"Artifact Size:       {self.model_size_bytes / 1024:.2f} KB ({self.total_nodes} ONNX nodes)",
            f"QDQ Nodes:           {self.num_quantize_nodes} QuantizeLinear, {self.num_dequantize_nodes} DequantizeLinear",
            f"Custom Plugin Nodes: {self.custom_plugin_nodes if self.custom_plugin_nodes else 'None (100% standard ONNX)'}",
            f"Single-EP Partition: {'YES (0 CPU fallbacks)' if self.is_zero_fallback_single_partition else f'NO ({self.estimated_ep_partitions} partitions, unsupported={self.unsupported_ep_ops})'}",
        ]
        if self.fusion_audit:
            audit = self.fusion_audit
            lines.append(
                f"INT8 Fusion:         {audit.get('qlinear_conv', 0)} QLinearConv, "
                f"{audit.get('qlinear_matmul', 0)} QLinearMatMul, "
                f"{audit.get('qlinear_gemm', 0)} QGemm, {audit.get('qlinear_add', 0)} QLinearAdd; "
                f"{audit.get('unfused_qdq_around_quantized', 0)} unfused Q/DQ around quantized ops"
            )
        if self.external_data_path is not None:
            lines.insert(2, f"External Weights:    {self.external_data_path.name}")
        if self.num_fp32_compute_upcasts:
            lines.append(
                f"FP32-Compute Upcasts: {self.num_fp32_compute_upcasts} elementwise op(s) "
                "recomputed in FP32 (bf16/float64 contract, MKT-1373)"
            )
        if self.num_fp32_compute_declined:
            lines.append(
                f"FP32-Compute Declined: {self.num_fp32_compute_declined} op(s) left "
                "untouched (unresolved input dtype, MKT-1373)"
            )
        if self.ort_fidelity is not None:
            lines.append(
                f"ORT Parity vs Torch: SQNR={self.ort_fidelity.sqnr_db:.2f} dB, "
                f"MaxAbs={self.ort_fidelity.max_abs_error:.2e}"
            )
        if len(self.ort_fidelity_per_output) > 1:
            lines.append(
                f"ORT Outputs Certified: {len(self.ort_fidelity_per_output)} "
                f"(worst output {self.ort_fidelity_worst_output_index})"
            )
        if self.ort_fidelity_mismatches:
            lines.append(
                "ORT Fidelity Mismatches: " + "; ".join(self.ort_fidelity_mismatches)
            )
        return "\n".join(lines)


@dataclass
class MultiRateBundleReport:
    """Export report for a split Scene-Encoder (1x) + Denoising-Step (Kx) Robotics/AV bundle."""

    output_dir: Path
    scene_onnx_path: Path
    step_onnx_path: Path
    schedule_json_path: Path
    cpp_runner_header_path: Path
    scene_export_report: ONNXExportReport
    step_export_report: ONNXExportReport
    ort_rollout_fidelity: FidelityMetrics | None = None
    #: Reason ORT rollout verification was attempted under the resolved
    #: default providers and then skipped because no resolved provider was
    #: available in this ORT build (``provider_unavailable: ...``) or could
    #: execute the exported graph (``op_not_implemented: ...``, e.g. a BF16
    #: ``Mul`` on the CPU EP). ``None`` when verification ran, was disabled
    #: with ``verify_ort_rollout=False``, or was skipped for custom-domain
    #: nodes. The exported artifacts are unaffected either way.
    ort_rollout_skip_reason: str | None = None
    #: Provider names the ORT rollout verification ran under (the actual
    #: session providers on success, the attempted resolved providers on an
    #: EP-capability skip, empty when no default provider was available).
    #: ``None`` when no verification was attempted.
    ort_rollout_providers: tuple[str, ...] | None = None
    #: Calibrated scene-cache QDQ grid when compression was requested, else ``None``.
    scene_cache_quantization: SceneCacheQuantization | None = None


def _graph_attributes(node: onnx.NodeProto) -> Iterator[onnx.GraphProto]:
    """Yield the graph-valued attributes (``If``/``Loop``/``Scan`` bodies) of ``node``."""
    for attribute in node.attribute:
        if attribute.type == onnx.AttributeProto.GRAPH:
            yield attribute.g
        elif attribute.type == onnx.AttributeProto.GRAPHS:
            yield from attribute.graphs


_CONV_OPS = frozenset({"Conv", "ConvTranspose"})
_MATMUL_OPS = frozenset({"Gemm", "MatMul"})
#: Consumer ops that can fuse a preceding Q/DQ boundary into a quantized
#: kernel (``QuantizeLinear`` included: it is the next quantized module's
#: input boundary, whose own consumer then fuses through it). A shared
#: boundary is duplicated per consumer edge only when at least one consumer
#: is in this set (see :func:`_materialize_per_consumer_qdq`).
_QDQ_FUSABLE_CONSUMER_OPS = frozenset(
    {"Conv", "ConvTranspose", "MatMul", "Gemm", "QuantizeLinear"}
)


def _constant_tensor(node: onnx.NodeProto) -> onnx.TensorProto | None:
    """Return the tensor value carried by a ``Constant`` node, if any."""
    for attribute in node.attribute:
        if attribute.name == "value":
            return attribute.t
    return None


def _resolve_weight_dtype(
    node: onnx.NodeProto,
    initializers: dict[str, onnx.TensorProto],
    constants: dict[str, onnx.TensorProto],
) -> int | None:
    """Return the ONNX element type of the node's weight constant.

    ``Conv``/``ConvTranspose``/``Gemm`` carry the weight as ``input[1]``.
    ``MatMul`` is normally ``x @ W`` but a graph may place the constant weight
    first, so either constant input is accepted.
    """
    if node.op_type in _CONV_OPS or node.op_type == "Gemm":
        candidates = node.input[1:2]
    else:
        candidates = [
            name for name in node.input if name in initializers or name in constants
        ]
    for name in candidates:
        tensor = initializers.get(name)
        if tensor is not None:
            return tensor.data_type
        value = constants.get(name)
        if value is not None:
            return value.data_type
    return None


def _audit_graph_dtypes(
    graph: onnx.GraphProto,
    target_backend: TargetBackendProfile,
) -> None:
    """Reject bfloat16 weights that the module-level gate cannot see.

    The module gate recognizes Markat wrapper classes; a raw ``nn.Conv2d`` or
    ``nn.Linear`` whose parameters are bfloat16 (constructed directly or
    restored from a checkpoint) exports a graph whose weight initializers are
    bfloat16. ONNX ``Conv``/``ConvTranspose`` admit only float16/float/double,
    so bfloat16 there is always refused. A bfloat16 ``Gemm``/``MatMul`` weight
    is refused unless the resolved profile declares bfloat16 matmul support.
    Control-flow subgraphs are audited recursively.
    """
    initializers = {tensor.name: tensor for tensor in graph.initializer}
    constants: dict[str, onnx.TensorProto] = {}
    for node in graph.node:
        if node.op_type == "Constant":
            value = _constant_tensor(node)
            if value is not None:
                for output_name in node.output:
                    constants[output_name] = value

    for node in graph.node:
        if node.op_type in _CONV_OPS:
            if (
                _resolve_weight_dtype(node, initializers, constants)
                == onnx.TensorProto.BFLOAT16
            ):
                raise ValueError(
                    f"BF16 {node.op_type} is not representable in ONNX: "
                    f"Conv/ConvTranspose only allow float16/float/double, and "
                    f"{target_backend.ep_name} cannot accept it (node "
                    f"'{node.name or '<unnamed>'}')"
                )
        elif (
            node.op_type in _MATMUL_OPS
            and torch.bfloat16 not in target_backend.matmul_dtypes
            and _resolve_weight_dtype(node, initializers, constants)
            == onnx.TensorProto.BFLOAT16
        ):
            raise ValueError(
                f"BF16 {node.op_type} is not supported by {target_backend.ep_name} "
                f"(node '{node.name or '<unnamed>'}): the resolved profile does "
                "not declare bfloat16 in matmul_dtypes, and a provider without a "
                "BF16 GEMM kernel cannot execute it"
            )
        for subgraph in _graph_attributes(node):
            _audit_graph_dtypes(subgraph, target_backend)


def _audit_graph(
    graph: onnx.GraphProto,
    target_backend: TargetBackendProfile,
    unsupported: list[str],
    nvdla_illegal: list[str],
) -> tuple[int, bool, bool]:
    """Audit one graph and recurse into its subgraphs.

    Returns ``(partitions, local_unsupported, nested_unsupported)``:
    ``partitions`` counts provider transitions among this graph's own nodes,
    ``local_unsupported`` is true when one of those nodes is not on the EP, and
    ``nested_unsupported`` is true when any recursively visited subgraph
    contains an op the provider cannot run. Nested graphs are inspected for
    unsupported/NVDLA-illegal op types but do not contribute their own node
    transitions to the parent, because the parent control-flow node executes
    them as a unit.
    """
    partitions = 0
    current_on_ep: bool | None = None
    local_unsupported = False
    nested_unsupported = False

    for node in graph.node:
        is_custom_markat = node.domain == "markat"
        if is_custom_markat:
            on_ep = target_backend.prefer_custom_sparse_plugin
        else:
            on_ep = node.op_type in target_backend.supported_onnx_ops

        if not on_ep:
            local_unsupported = True
            if node.op_type not in unsupported:
                unsupported.append(node.op_type)

        if target_backend.enable_nvdla_stem_checks and not is_custom_markat:
            if node.op_type not in target_backend.nvdla_legal_ops and node.op_type not in nvdla_illegal:
                nvdla_illegal.append(node.op_type)

        if current_on_ep is None or current_on_ep != on_ep:
            partitions += 1
            current_on_ep = on_ep

        for subgraph in _graph_attributes(node):
            _, sub_local, sub_nested = _audit_graph(
                subgraph, target_backend, unsupported, nvdla_illegal
            )
            if sub_local or sub_nested:
                nested_unsupported = True

    return max(partitions, 1), local_unsupported, nested_unsupported


def _audit_ep_partitions(
    model_proto: onnx.ModelProto,
    target_backend: TargetBackendProfile | None,
) -> tuple[list[str], list[str], int]:
    """Simulate ORT's greedy EP partitioner, including control-flow subgraphs.

    Top-level provider transitions are counted exactly as before. When a
    control-flow node (``If``/``Loop``/``Scan``) carries branch/body graphs, the
    nodes inside those graphs are audited recursively: any op the provider
    cannot execute is reported in ``unsupported_ep_ops`` and makes the audit
    non-single-partition. A nested fallback adds one partition to the
    top-level count.
    """
    if target_backend is None:
        return [], [], 1

    unsupported: list[str] = []
    nvdla_illegal: list[str] = []
    partitions, _local_unsupported, nested_unsupported = _audit_graph(
        model_proto.graph, target_backend, unsupported, nvdla_illegal
    )
    if nested_unsupported:
        partitions += 1

    return unsupported, nvdla_illegal, max(partitions, 1)


#: Protobuf cannot encode a ``ModelProto`` above 2 GiB. Switch to external
#: weight data with headroom for graph metadata so an artifact never has to be
#: serialized as one oversized message.
EXTERNAL_DATA_THRESHOLD_BYTES = int(1.8 * 1024**3)
_PROTOBUF_LIMIT_BYTES = 2 * 1024**3

#: ``QLinear*``/``QGemm`` ops count as a fused quantized kernel, regardless of
#: the domain that defines them (``QGemm``/``QLinearAdd`` live in
#: ``com.microsoft``).
_FUSED_QUANT_OPS = frozenset({"QLinearConv", "QLinearMatMul", "QGemm", "QLinearAdd"})


def _empty_fusion_audit() -> dict[str, int]:
    return {
        "qlinear_conv": 0,
        "qlinear_matmul": 0,
        "qlinear_gemm": 0,
        "qlinear_add": 0,
        "quantized_conv": 0,
        "quantized_matmul": 0,
        "unfused_qdq_around_quantized": 0,
    }


def _count_quantized_fusion(graph: onnx.GraphProto) -> dict[str, int]:
    """Count fused quantized kernels and remaining Q/DQ-wrapped float ops.

    A ``Conv``/``MatMul``/``Gemm`` whose activation input is produced by a
    ``DequantizeLinear`` is a quantized op that the provider did not lower. The
    top-level graph is inspected; ops inside ``If``/``Scan`` bodies are not
    rewritten by the QDQ fusion pass and are left out.
    """
    counts = _empty_fusion_audit()
    producers: dict[str, onnx.NodeProto] = {}
    for node in graph.node:
        for output_name in node.output:
            producers[output_name] = node

    for node in graph.node:
        if node.op_type in _FUSED_QUANT_OPS:
            key = {
                "QLinearConv": "qlinear_conv",
                "QLinearMatMul": "qlinear_matmul",
                "QGemm": "qlinear_gemm",
                "QLinearAdd": "qlinear_add",
            }[node.op_type]
            counts[key] += 1
            continue
        if node.op_type not in ("Conv", "ConvTranspose", "MatMul", "Gemm"):
            continue
        if not node.input:
            continue
        producer = producers.get(node.input[0])
        if producer is None or producer.op_type != "DequantizeLinear":
            continue
        if node.op_type in ("Conv", "ConvTranspose"):
            counts["quantized_conv"] += 1
        else:
            counts["quantized_matmul"] += 1

    counts["unfused_qdq_around_quantized"] = (
        counts["quantized_conv"] + counts["quantized_matmul"]
    )
    return counts


def _audit_quantized_fusion(model_source: bytes | str) -> dict[str, int]:
    """Run the provider graph optimizer and count fused quantized kernels.

    The model is loaded with ``ORT_ENABLE_ALL`` optimizations and the optimized
    graph is written to a temporary file so the real provider lowering (QDQ
    fusion, NCHWc transforms) is what gets counted, not a structural guess.
    """
    with tempfile.TemporaryDirectory() as tmp_dir:
        optimized_path = Path(tmp_dir) / "optimized.onnx"
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.optimized_model_filepath = str(optimized_path)
        options.log_severity_level = 3
        ort.InferenceSession(
            model_source, sess_options=options, providers=["CPUExecutionProvider"]
        )
        optimized = onnx.load(str(optimized_path))
    return _count_quantized_fusion(optimized.graph)


def _param_constant_value(
    name: str,
    initializers: dict[str, onnx.TensorProto],
    constants: dict[str, onnx.NodeProto],
) -> Any | None:
    """Return the constant tensor behind ``name`` (initializer or ``Constant``)."""
    if name in initializers:
        return onnx.numpy_helper.to_array(initializers[name])
    node = constants.get(name)
    if node is not None:
        for attribute in node.attribute:
            if attribute.name == "value":
                return onnx.numpy_helper.to_array(attribute.t)
    return None


def _materialize_per_consumer_qdq(graph: onnx.GraphProto) -> int:
    """Give every consumer of a shared Q/DQ boundary its own Q/DQ pair.

    ONNX Runtime's QDQ fusion requires a ``DequantizeLinear`` to have a single
    output edge, and its common-subexpression pass merges equal quantizers that
    share an activation. A tensor consumed by two quantized ops (a ResNet block
    input feeding the main and downsampling convolutions, for example) then
    stays as float ops with unfused Q/DQ. Duplicating the pair per consumer
    edge, with the scale and zero point copied verbatim into fresh
    initializers, preserves the exact quantization grid while giving each fused
    op its own single-consumer boundary. TensorRT's documented form is one Q/DQ
    pair per quantizable input, so this is also the canonical provider shape.

    Duplication is gated on the consumers (MKT-239): it runs only when at
    least one consumer is a fusable quantized op (``Conv``/``MatMul``/``Gemm``
    or a ``QuantizeLinear`` input boundary). When every consumer is a plain
    float op, duplication is not merely useless, it is harmful: each clone
    adds another ``QuantizeLinear`` consumer to the producer op's float
    output tensor, and ONNX Runtime then refuses to fuse that producer at
    all, leaving its weight ``DequantizeLinear`` and both activation
    boundaries as runtime nodes on every inference. That is the ConvNeXt
    expand-Linear shape, whose output boundary feeds both uses of the exact
    GELU decomposition (``Div`` and ``Mul``): unconditional duplication left
    all 18 expand linears unfused (measured 2x ORT-CPU slowdown), while the
    shared pair fuses the producer and feeds both float consumers. A
    boundary feeding a quantizable consumer keeps the duplicate so that
    consumer can fuse (ResNet shared conv inputs, ConvNeXt stage-transition
    depthwise inputs); in that mixed case the trade is one unfused producer
    for the fused consumer(s), rather than every consumer staying unfused.

    Only the top-level graph is rewritten; Q/DQ inside ``If``/``Scan`` bodies is
    left untouched. Returns the number of duplicated consumer edges.
    """
    consumers: dict[str, list[tuple[onnx.NodeProto, int]]] = {}
    for node in graph.node:
        for index, name in enumerate(node.input):
            consumers.setdefault(name, []).append((node, index))

    initializers = {tensor.name: tensor for tensor in graph.initializer}
    constants: dict[str, onnx.NodeProto] = {}
    for node in graph.node:
        if node.op_type == "Constant":
            for output_name in node.output:
                constants[output_name] = node
    graph_outputs = {output.name for output in graph.output}
    quantize_producers: dict[str, onnx.NodeProto] = {
        node.output[0]: node for node in graph.node if node.op_type == "QuantizeLinear"
    }

    insert_before: dict[int, list[onnx.NodeProto]] = {}
    new_initializers: list[onnx.TensorProto] = []
    duplicated = 0
    for dequantize in list(graph.node):
        if dequantize.op_type != "DequantizeLinear":
            continue
        if not dequantize.output or dequantize.output[0] in graph_outputs:
            continue
        targets = consumers.get(dequantize.output[0], [])
        if len(targets) < 2:
            continue
        if not any(
            consumer.op_type in _QDQ_FUSABLE_CONSUMER_OPS for consumer, _ in targets
        ):
            # No consumer can fuse this boundary, so a clone would only add
            # a second QuantizeLinear consumer to the producer's float output
            # and block the producer's own fusion (MKT-239).
            continue
        quantize = (
            quantize_producers.get(dequantize.input[0]) if dequantize.input else None
        )
        for consumer, input_index in targets[1:]:
            duplicated += 1
            dq_clone = copy.deepcopy(dequantize)
            dq_clone.name = f"{dequantize.name or 'DequantizeLinear'}_edge_{duplicated}"
            dq_clone.output[0] = f"{dequantize.output[0]}_edge_{duplicated}"
            clones = [dq_clone]
            if quantize is not None:
                q_clone = copy.deepcopy(quantize)
                q_clone.name = f"{quantize.name or 'QuantizeLinear'}_edge_{duplicated}"
                q_clone.output[0] = f"{quantize.output[0]}_edge_{duplicated}"
                dq_clone.input[0] = q_clone.output[0]
                clones.insert(0, q_clone)
            for clone in clones:
                for index, label in ((1, "scale"), (2, "zero_point")):
                    if len(clone.input) <= index or not clone.input[index]:
                        continue
                    value = _param_constant_value(
                        clone.input[index], initializers, constants
                    )
                    if value is None:
                        continue
                    name = f"{clone.name}_{label}"
                    new_initializers.append(
                        onnx.numpy_helper.from_array(value, name)
                    )
                    clone.input[index] = name
            consumer.input[input_index] = dq_clone.output[0]
            insert_before.setdefault(id(consumer), []).extend(clones)

    if not insert_before:
        return 0

    ordered: list[onnx.NodeProto] = []
    for node in list(graph.node):
        ordered.extend(insert_before.get(id(node), []))
        ordered.append(node)
    graph.ClearField("node")
    graph.node.extend(ordered)
    graph.initializer.extend(new_initializers)
    return duplicated


# ---------------------------------------------------------------------------
# MKT-1373: FP32-compute contract for float elementwise ops
# ---------------------------------------------------------------------------
# Torch type promotion routinely produces small bf16/float64 "islands" in an
# otherwise fp16/fp32 graph (an fp16 timestep multiplied by an fp64 frequency
# buffer, for example). The dynamo exporter faithfully emits those dtypes into
# the following elementwise ops, but several of them cannot execute there:
#
# - At opset 19 the ONNX type constraint of Cos/Sin/Elu/Selu/Softplus/
#   Softsign/HardSigmoid/Mish/Sinh/Cosh/Asin/Acos/Atan excludes bfloat16, so a
#   bf16 tensor reaching one makes the graph spec-invalid on every EP
#   (ORT: ``INVALID_GRAPH ... Type 'tensor(bfloat16)' ... is invalid``).
# - ORT's CPU EP has no float64 kernel for Cos/Erf/LeakyRelu/Elu/Selu/
#   Softplus/Softsign/HardSigmoid/Mish/Sinh/Cosh/Asin/Acos/Atan (measured on
#   ORT 1.23.2 and 1.32.0; e.g. ``NOT_IMPLEMENTED ... Cos(7)``), and no bf16
#   kernel for the wider elementwise family (Exp/Log/Tanh/Sigmoid/Erf/Abs/
#   Neg/Reciprocal/Sqrt/Relu/LeakyRelu/Softmax/Gelu/Mul/Add/Sub/Div/Pow/
#   Max/Min).
#
# The producer-side contract enforced here: those ops never compute in bf16
# or float64. A bf16/float64 input is cast to float32, the op runs in
# float32, and the result is cast back to the promoted boundary dtype
# (torch promotion rank: float64 above bf16/fp32), so graph
# boundaries and numerics (correctly rounded at the boundary dtype) are
# preserved while the graph becomes executable on every EP. The schema-invalid
# bf16 set and the float64 set are rewritten on every profile. The remaining
# bf16 elementwise ops are rewritten only when the resolved profile declares
# no bf16 matmul support (the generic/OpenVINO CPU and QNN descriptors): an
# accelerator profile that declares bf16 matmul is taken to declare bf16
# elementwise kernels as well, and its graphs stay byte-identical. fp16/fp32
# tensors are never touched (both are schema-valid and CPU-executable), and
# Concat is exempt (bf16/float64 Concat kernels exist on the CPU EP).
#: Unary ops whose opset-19 type constraint ``T`` excludes ``tensor(bfloat16)``.
_BF16_SCHEMA_INVALID_OPS = frozenset(
    {
        "Cos",
        "Sin",
        "Elu",
        "Selu",
        "Softplus",
        "Softsign",
        "HardSigmoid",
        "Mish",
        "Sinh",
        "Cosh",
        "Asin",
        "Acos",
        "Atan",
    }
)
#: Unary ops with no ORT CPU float64 kernel (measured on ORT 1.23.2/1.32.0).
_FP64_NO_CPU_KERNEL_OPS = frozenset(
    {
        "Cos",
        "Erf",
        "LeakyRelu",
        "Elu",
        "Selu",
        "Softplus",
        "Softsign",
        "HardSigmoid",
        "Mish",
        "Sinh",
        "Cosh",
        "Asin",
        "Acos",
        "Atan",
    }
)
#: Elementwise ops with no ORT CPU bf16 kernel (measured on ORT 1.23.2/1.32.0).
_BF16_NO_CPU_KERNEL_OPS = frozenset(
    {
        "Exp",
        "Log",
        "Tanh",
        "Sigmoid",
        "Erf",
        "Abs",
        "Neg",
        "Reciprocal",
        "Sqrt",
        "Relu",
        "LeakyRelu",
        "Softmax",
        "Gelu",
        "Mul",
        "Add",
        "Sub",
        "Div",
        "Pow",
        "Max",
        "Min",
    }
)
_FP32_COMPUTE_CANDIDATE_OPS = (
    _BF16_SCHEMA_INVALID_OPS | _FP64_NO_CPU_KERNEL_OPS | _BF16_NO_CPU_KERNEL_OPS
)
#: Ops whose outputs carry their first input's element type; used to resolve
#: tensor dtypes the exporter left without ``value_info``.
_DTYPE_PRESERVING_OPS = _FP32_COMPUTE_CANDIDATE_OPS | frozenset(
    {
        "Clip",
        "Concat",
        "Identity",
        "Reshape",
        "Transpose",
        "Squeeze",
        "Unsqueeze",
        "Expand",
        "Flatten",
        "Slice",
        "Split",
        "Gather",
        "Pad",
        "Gemm",
        "MatMul",
        "Conv",
        "ConvTranspose",
        "BatchNormalization",
        "LayerNormalization",
        "InstanceNormalization",
        "GroupNormalization",
        "ReduceMean",
        "ReduceSum",
        "ReduceMax",
        "ReduceMin",
        "GlobalAveragePool",
        "GlobalMaxPool",
        "MaxPool",
        "AveragePool",
    }
)
_FP32_COMPUTE_FLOAT_ELEMS = frozenset(
    {
        onnx.TensorProto.FLOAT16,
        onnx.TensorProto.FLOAT,
        onnx.TensorProto.DOUBLE,
        onnx.TensorProto.BFLOAT16,
    }
)


def _graph_elem_types(
    graph: onnx.GraphProto, outer: dict[str, int] | None = None
) -> dict[str, int]:
    """Resolve element types from declarations, ``Cast.to``, and propagation.

    Sources, strongest first as they are seeded: outer-scope captures,
    initializers, graph inputs/outputs, ``value_info``, and ``Cast`` ``to``
    attributes. Dtype-preserving ops then propagate their first input's type
    to outputs that have no declaration yet, to a fixpoint.
    """
    elems: dict[str, int] = dict(outer or {})
    for tensor in graph.initializer:
        elems[tensor.name] = tensor.data_type
    for value in (*graph.input, *graph.output, *graph.value_info):
        if value.type.HasField("tensor_type"):
            elems[value.name] = value.type.tensor_type.elem_type
    for node in graph.node:
        if node.op_type == "Cast" and node.output:
            for attribute in node.attribute:
                if attribute.name == "to":
                    elems[node.output[0]] = attribute.i
    changed = True
    while changed:
        changed = False
        for node in graph.node:
            if node.op_type in ("If", "Loop", "Scan") and node.output:
                # Seed control-flow outputs from the body/branch graph
                # declarations: the exporter frequently leaves Loop/Scan
                # outputs without value_info. If branches are parallel
                # (same output index); Loop bodies prepend a bool condition
                # output that the Loop node does not emit; Scan emits only
                # the trailing scan outputs of its body.
                for subgraph in _graph_attributes(node):
                    sub_elems = _graph_elem_types(subgraph, elems)
                    if node.op_type == "If":
                        pairs = list(zip(node.output, subgraph.output))
                    elif node.op_type == "Loop":
                        pairs = list(
                            zip(node.output[1:], subgraph.output[1:])
                        )
                    else:
                        carried = len(subgraph.output) - len(node.output)
                        pairs = list(
                            zip(node.output, subgraph.output[max(carried, 0) :])
                        )
                    for node_output, sub_output in pairs:
                        elem = sub_elems.get(sub_output.name)
                        if elem is not None and node_output not in elems:
                            elems[node_output] = elem
                            changed = True
                continue
            if (
                node.op_type not in _DTYPE_PRESERVING_OPS
                or not node.input
                or not node.output
            ):
                continue
            float_sources = [
                elems[name]
                for name in node.input
                if name and elems.get(name) in _FP32_COMPUTE_FLOAT_ELEMS
            ]
            if not float_sources:
                continue
            # Float64 outranks every other float input under torch type
            # promotion, so a mixed bf16+float64 op's output seeds as
            # float64 (matching the cast-back choice in
            # ``_upcast_fp32_elementwise``); otherwise the first input's
            # type carries (single-input and same-T ops).
            source = (
                onnx.TensorProto.DOUBLE
                if onnx.TensorProto.DOUBLE in float_sources
                else elems.get(node.input[0])
            )
            if source is None:
                continue
            for output_name in node.output:
                if output_name not in elems:
                    elems[output_name] = source
                    changed = True
    return elems


def _upcast_fp32_elementwise(
    graph: onnx.GraphProto,
    *,
    cpu_full_family: bool,
    outer_elems: dict[str, int] | None = None,
) -> tuple[int, list[str]]:
    """Rewrite bf16/float64 elementwise compute to fp32 (MKT-1373 contract).

    See the contract comment above ``_BF16_SCHEMA_INVALID_OPS``. Returns
    ``(rewritten_op_count, declined_node_labels)``: an op is declined (left
    untouched and reported by the caller, never silently) when a candidate
    op's input element type cannot be resolved from the graph. Subgraphs in
    ``If``/``Loop``/``Scan`` attributes are rewritten recursively with
    outer-scope captures visible.
    """
    elems = _graph_elem_types(graph, outer_elems)
    taken: set[str] = set(elems)
    for node in graph.node:
        taken.update(node.input)
        taken.update(node.output)
    value_infos = {value.name: value for value in graph.value_info}

    def fresh_name(base: str) -> str:
        candidate = base
        suffix = 0
        while candidate in taken:
            suffix += 1
            candidate = f"{base}_{suffix}"
        taken.add(candidate)
        return candidate

    rewritten = 0
    declined: list[str] = []

    def fp32_value_info(name: str, source_name: str) -> None:
        source = value_infos.get(source_name)
        if source is None:
            return
        shape = [dim.dim_value for dim in source.type.tensor_type.shape.dim]
        graph.value_info.append(
            helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, shape)
        )

    ordered: list[onnx.NodeProto] = []
    for node in list(graph.node):
        for subgraph in _graph_attributes(node):
            sub_rewritten, sub_declined = _upcast_fp32_elementwise(
                subgraph, cpu_full_family=cpu_full_family, outer_elems=elems
            )
            rewritten += sub_rewritten
            declined.extend(sub_declined)
        if node.op_type not in _FP32_COMPUTE_CANDIDATE_OPS or not node.input:
            ordered.append(node)
            continue
        input_elems = [elems.get(name) if name else None for name in node.input]
        if any(
            elem is None for name, elem in zip(node.input, input_elems) if name
        ):
            declined.append(node.name or node.op_type)
            ordered.append(node)
            continue
        float_elems = [
            elem for elem in input_elems if elem in _FP32_COMPUTE_FLOAT_ELEMS
        ]
        has_bf16 = onnx.TensorProto.BFLOAT16 in float_elems
        has_double = onnx.TensorProto.DOUBLE in float_elems
        # The cast-back dtype follows torch type-promotion rank (float64
        # above bf16/fp32): a mixed bf16+float64 binary op promotes to
        # float64, so its result casts back to DOUBLE even when bf16 was
        # the dtype that triggered the rewrite. Either dtype's trigger
        # condition suffices.
        if has_double:
            output_elem = onnx.TensorProto.DOUBLE
        elif has_bf16:
            output_elem = onnx.TensorProto.BFLOAT16
        else:
            output_elem = onnx.TensorProto.FLOAT
        triggered = (
            has_double and node.op_type in _FP64_NO_CPU_KERNEL_OPS
        ) or (
            has_bf16
            and (
                node.op_type in _BF16_SCHEMA_INVALID_OPS
                or (
                    cpu_full_family
                    and node.op_type in _BF16_NO_CPU_KERNEL_OPS
                )
            )
        )
        if not triggered:
            ordered.append(node)
            continue
        base_label = node.name or f"{node.op_type}_{len(ordered)}"
        original_inputs = list(node.input)
        original_outputs = list(node.output)
        for index, (name, elem) in enumerate(zip(original_inputs, input_elems)):
            if (
                not name
                or elem == onnx.TensorProto.FLOAT
                or elem not in _FP32_COMPUTE_FLOAT_ELEMS
            ):
                continue
            f32_name = fresh_name(f"{name}_f32")
            node.input[index] = f32_name
            ordered.append(
                helper.make_node(
                    "Cast",
                    [name],
                    [f32_name],
                    name=f"markat_fp32_{base_label}_in{index}",
                    to=onnx.TensorProto.FLOAT,
                )
            )
            fp32_value_info(f32_name, name)
        for index, output_name in enumerate(original_outputs):
            node.output[index] = fresh_name(f"{output_name}_f32")
            fp32_value_info(node.output[index], output_name)
        ordered.append(node)
        for index, output_name in enumerate(original_outputs):
            ordered.append(
                helper.make_node(
                    "Cast",
                    [node.output[index]],
                    [output_name],
                    name=f"markat_fp32_{base_label}_out{index}",
                    to=output_elem,
                )
            )
        rewritten += 1
    graph.ClearField("node")
    graph.node.extend(ordered)
    if declined:
        warnings.warn(
            "MKT-1373 FP32-compute contract declined "
            f"{len(declined)} elementwise op(s) whose input dtype could not "
            f"be resolved from the exported graph: {declined}; those ops are "
            "emitted untouched and may fail on execution providers without a "
            "kernel for their dtype",
            RuntimeWarning,
            stacklevel=2,
        )
    return rewritten, declined


#: Contraction ops whose ORT CPU float16 kernel, where one exists (aarch64
#: MLAS half-precision GEMM), accumulates in float16. Measured on the same
#: float16 ``Gemm`` artifact: 73.7 dB isolated SQNR on x86-64 (promoted to
#: float32 compute) vs 58.9 dB on aarch64, ORT 1.32.0.
_HALF_ACCUMULATE_CONTRACTION_OPS = frozenset({"Gemm", "MatMul", "Conv", "ConvTranspose"})


def _promote_half_contractions_to_fp32(
    graph: onnx.GraphProto,
    outer_elems: dict[str, int] | None = None,
    taken: set[str] | None = None,
) -> int:
    """Rewrite float16 contractions in place to float32-accumulate execution.

    Each ``Gemm``/``MatMul``/``Conv``/``ConvTranspose`` with a float16 input
    becomes ``Cast(to=FLOAT)`` inputs, the op in float32, and a ``Cast`` back
    to float16 on every output. Weights and boundary dtypes are unchanged, so
    the emitted math is the float16-storage / float32-accumulate contract that
    torch CPU and tensor-core kernels implement, independent of whether the
    host's ORT CPU provider has a float16-accumulating kernel. Subgraphs are
    rewritten recursively. Returns the number of rewritten nodes.
    """
    elems = _graph_elem_types(graph, outer_elems)
    # ONNX forbids subgraph names that shadow outer-scope names, so one name
    # registry is shared across the recursion.
    taken = set() if taken is None else taken
    taken.update(elems)
    for node in graph.node:
        taken.update(node.input)
        taken.update(node.output)

    def fresh_name(base: str) -> str:
        candidate = base
        suffix = 0
        while candidate in taken:
            suffix += 1
            candidate = f"{base}_{suffix}"
        taken.add(candidate)
        return candidate

    rewritten = 0
    ordered: list[onnx.NodeProto] = []
    for node in list(graph.node):
        for subgraph in _graph_attributes(node):
            rewritten += _promote_half_contractions_to_fp32(subgraph, elems, taken)
        if node.op_type not in _HALF_ACCUMULATE_CONTRACTION_OPS or not any(
            name and elems.get(name) == onnx.TensorProto.FLOAT16 for name in node.input
        ):
            ordered.append(node)
            continue
        base_label = node.name or f"{node.op_type}_{len(ordered)}"
        for index, name in enumerate(node.input):
            if not name or elems.get(name) not in (
                onnx.TensorProto.FLOAT16,
                onnx.TensorProto.BFLOAT16,
            ):
                continue
            f32_name = fresh_name(f"{name}_f32")
            node.input[index] = f32_name
            ordered.append(
                helper.make_node(
                    "Cast",
                    [name],
                    [f32_name],
                    name=f"markat_fp32acc_{base_label}_in{index}",
                    to=onnx.TensorProto.FLOAT,
                )
            )
        original_outputs = list(node.output)
        for index, output_name in enumerate(original_outputs):
            node.output[index] = fresh_name(f"{output_name}_f32")
        ordered.append(node)
        for index, output_name in enumerate(original_outputs):
            ordered.append(
                helper.make_node(
                    "Cast",
                    [node.output[index]],
                    [output_name],
                    name=f"markat_fp32acc_{base_label}_out{index}",
                    to=onnx.TensorProto.FLOAT16,
                )
            )
        rewritten += 1
    graph.ClearField("node")
    graph.node.extend(ordered)
    return rewritten


def fp32_accumulate_execution_model(model: onnx.ModelProto) -> tuple[onnx.ModelProto, int]:
    """Return ``(model, n)``: a copy whose float16 contractions accumulate in float32.

    Used for the ORT CPU execution gate so a fidelity measurement certifies the
    artifact's float16-storage / float32-accumulate semantics on every host
    rather than the accumulation width of whichever ORT CPU kernel the host
    selects. The emitted artifact is not modified. When ``n == 0`` the input
    model is returned untouched (no copy).
    """
    probe = onnx.ModelProto()
    probe.CopyFrom(model)
    count = _promote_half_contractions_to_fp32(probe.graph)
    return (probe, count) if count else (model, 0)


def _open_fp32_accumulate_session(source: bytes | str) -> Any:
    """ORT CPU session over ``source`` (bytes or a model path) with fp32-accumulate contractions.

    A path source may reference an external-data sidecar; the sidecar is
    resolved relative to the model file, so a rewritten model is written to a
    temporary sibling of that file (initializers stay external references) and
    removed once the session has loaded it.
    """
    providers = ["CPUExecutionProvider"]
    if isinstance(source, bytes):
        promoted, count = fp32_accumulate_execution_model(onnx.load_from_string(source))
        return ort.InferenceSession(
            promoted.SerializeToString() if count else source, providers=providers
        )
    promoted, count = fp32_accumulate_execution_model(
        onnx.load(source, load_external_data=False)
    )
    if not count:
        return ort.InferenceSession(source, providers=providers)
    tmp_path = Path(source).with_name(f".markat_fp32acc_{Path(source).name}")
    try:
        onnx.save_model(promoted, str(tmp_path))
        return ort.InferenceSession(str(tmp_path), providers=providers)
    finally:
        tmp_path.unlink(missing_ok=True)


def _proto_byte_size(proto: onnx.ModelProto) -> int:
    """Return the materialized protobuf size without serializing a copy.

    ONNX's protobuf backend refuses to encode any message above 2 GiB, and
    ``ByteSize()`` encodes internally, so a model that is already over the
    limit raises ``EncodeError`` from the size probe itself. Any such model is
    necessarily above the external-data threshold, so report the protobuf
    ceiling instead of failing the probe.
    """
    try:
        return proto.ByteSize()
    except EncodeError:
        return _PROTOBUF_LIMIT_BYTES


def _extract_output_tensors(out: Any) -> list[torch.Tensor]:
    """Every tensor leaf of a torch graph output, depth-first in container
    order (dict values in insertion order) -- the order ONNX graph outputs
    are emitted in, so index ``i`` aligns with ORT output ``i``."""
    if isinstance(out, torch.Tensor):
        return [out]
    if isinstance(out, (tuple, list)):
        tensors: list[torch.Tensor] = []
        for item in out:
            tensors.extend(_extract_output_tensors(item))
        return tensors
    if isinstance(out, dict):
        dict_tensors: list[torch.Tensor] = []
        for item in out.values():
            dict_tensors.extend(_extract_output_tensors(item))
        return dict_tensors
    return []


def _ort_fidelity_failure() -> FidelityMetrics:
    """Failing sentinel for an output that could not be certified at all.

    Unbounded errors and no similarity: a structural mismatch must fail
    every downstream ``sqnr_db`` / ``relative_l2_error`` / cosine floor,
    never pass as a NaN or a vacuous perfect score.
    """
    return FidelityMetrics(
        max_abs_error=float("inf"),
        mean_abs_error=float("inf"),
        relative_l2_error=float("inf"),
        cosine_similarity=0.0,
        sqnr_db=float("-inf"),
    )


def _worst_ort_output_index(
    per_output: Sequence[FidelityMetrics],
) -> int | None:
    """Index of the worst output: lowest SQNR, then highest relative-L2,
    then highest max-abs error, then lowest index."""
    if not per_output:
        return None
    return min(
        range(len(per_output)),
        key=lambda i: (
            per_output[i].sqnr_db,
            -per_output[i].relative_l2_error,
            -per_output[i].max_abs_error,
            i,
        ),
    )


def _aggregate_ort_fidelity(
    per_output: Sequence[FidelityMetrics],
) -> FidelityMetrics | None:
    """Per-field worst aggregate over per-output fidelity entries.

    A single entry is returned unchanged, so single-output reports are
    byte-identical to computing that output's metrics directly. For
    multiple outputs the aggregate takes the worst value of every field
    (max errors, min SQNR/cosine), so one divergent later output fails
    the aggregate however large the other outputs are.
    """
    if not per_output:
        return None
    if len(per_output) == 1:
        return per_output[0]
    return FidelityMetrics(
        max_abs_error=max(m.max_abs_error for m in per_output),
        mean_abs_error=max(m.mean_abs_error for m in per_output),
        relative_l2_error=max(m.relative_l2_error for m in per_output),
        cosine_similarity=min(m.cosine_similarity for m in per_output),
        sqnr_db=min(m.sqnr_db for m in per_output),
    )


def _ort_all_output_fidelity(
    pt_tensors: Sequence[torch.Tensor],
    ort_outs: Sequence[Any],
) -> tuple[
    FidelityMetrics | None,
    tuple[FidelityMetrics, ...],
    int | None,
    tuple[str, ...],
]:
    """Certify *every* ORT output against its torch counterpart (MKT-1374).

    Returns ``(aggregate, per_output, worst_index, mismatches)`` where
    ``per_output[i]`` corresponds to output ``i`` in graph-output order.
    Output-count, shape, and dtype-conversion mismatches are recorded in
    ``mismatches`` and force the affected entries to the failing sentinel
    -- the comparison is never silently truncated to a common prefix.
    Dtype *promotion* (e.g. torch float64 vs ORT float32 with equal
    values) is not a mismatch: comparison reuses
    :meth:`FidelityMetrics.compute`, which casts both sides to float,
    exactly as the single-output path always did. When neither side
    produced any output there is nothing to certify and the aggregate is
    ``None`` with empty per-output entries, as before.
    """
    mismatches: list[str] = []
    if len(pt_tensors) != len(ort_outs):
        mismatches.append(
            f"output count mismatch: torch produced {len(pt_tensors)} tensor "
            f"output(s), ORT returned {len(ort_outs)} output(s)"
        )
    per_output: list[FidelityMetrics] = []
    for idx in range(max(len(pt_tensors), len(ort_outs))):
        if idx >= len(pt_tensors) or idx >= len(ort_outs):
            per_output.append(_ort_fidelity_failure())
            continue
        pt_t = pt_tensors[idx]
        ort_raw = ort_outs[idx]
        try:
            if isinstance(ort_raw, torch.Tensor):
                ort_t = ort_raw.detach().cpu()
            else:
                ort_t = torch.from_numpy(np.asarray(ort_raw))
        except Exception as exc:  # recorded failure, never a silent pass
            mismatches.append(
                f"output {idx}: ORT output cannot be converted to a tensor "
                f"({type(exc).__name__}: {exc})"
            )
            per_output.append(_ort_fidelity_failure())
            continue
        if tuple(pt_t.shape) != tuple(ort_t.shape):
            mismatches.append(
                f"output {idx}: shape mismatch torch={tuple(pt_t.shape)} "
                f"ORT={tuple(ort_t.shape)}"
            )
            per_output.append(_ort_fidelity_failure())
            continue
        try:
            per_output.append(
                FidelityMetrics.compute(pt_t.detach().cpu(), ort_t)
            )
        except Exception as exc:  # recorded failure, never a silent pass
            mismatches.append(
                f"output {idx}: outputs cannot be compared as float tensors "
                f"({type(exc).__name__}: {exc})"
            )
            per_output.append(_ort_fidelity_failure())
    per_output_tuple = tuple(per_output)
    return (
        _aggregate_ort_fidelity(per_output_tuple),
        per_output_tuple,
        _worst_ort_output_index(per_output_tuple),
        tuple(mismatches),
    )


def _ort_step_velocity(step_outs: Sequence[Any]) -> Any:
    """Return the single velocity output of a bundle denoise-step run.

    The rollout contract is a single tensor velocity (see
    ``HoistedDiffusionRollout.rollout_euler``, which casts it to the
    init-action dtype); any other ORT output count is a structural
    mismatch and fails loudly instead of silently certifying output 0
    (MKT-1374).
    """
    if len(step_outs) != 1:
        raise ValueError(
            f"denoise_step ORT session returned {len(step_outs)} output(s); "
            "expected exactly 1 velocity tensor"
        )
    return step_outs[0]


def export_onnx(
    model: nn.Module,
    example_inputs: tuple[Any, ...] | torch.Tensor,
    output_path: str | Path | None = None,
    target_backend: TargetBackendProfile | None = None,
    sparse_attention_mode: Literal["auto", "standard_onnx", "custom_plugin"] = "auto",
    verify_ort: bool = True,
    strict_single_partition: bool = False,
    dynamic_shapes: Any | None = None,
    external_data: bool | None = None,
    require_fused_int8: bool = False,
) -> tuple[onnx.ModelProto, ONNXExportReport]:
    """Export a simplified Markat model to ONNX (+ QDQ / surgical plugin ops) and audit EP legality.

    `dynamic_shapes` (a `torch.export.Dim` specification keyed by input name)
    is forwarded to the dynamo ONNX exporter so declared axes are serialized as
    named symbolic dimensions instead of baked static shapes. Without
    `dynamic_shapes`, an example batch larger than 1 bakes that extent into
    the graph and a `RuntimeWarning` says so: other batch sizes are then
    rejected at runtime instead of being served.

    `external_data` controls how initializer bytes are written when
    `output_path` is given:

    - `None` (default): write ``<artifact>.data`` automatically once the
      materialized protobuf would reach `EXTERNAL_DATA_THRESHOLD_BYTES`
      (1.8 GiB, below the 2 GiB protobuf ceiling). Smaller models stay in a
      single ``.onnx`` file.
    - `True`: always write initializers to the ``<artifact>.data`` sidecar.
    - `False`: always inline initializers; an artifact above 2 GiB then fails
      with the native protobuf ``EncodeError`` instead of being truncated.

    External data is only available together with `output_path`, because the
    sidecar must live next to the model. The returned `ModelProto` matches the
    written artifact: after an external-data write its initializers carry
    ``data_location=EXTERNAL`` references (and no ``raw_data``) instead of
    holding a second in-memory copy of the weights. Custom-plugin exports
    (``markat`` domain ops) do not support external data and raise
    `ValueError` when it would be used.

    Every quantized module is checked against the target capability matrix
    before ``torch.onnx.export`` runs: a bfloat16 Conv is always refused (ONNX
    admits only float16/float/double for ``Conv``), a bfloat16 Linear is refused
    on an EP without a BF16 GEMM kernel, and integer-quantized modules are
    refused on a provider that cannot consume QDQ. After export the produced
    proto is audited again at graph level, so raw ``nn.Conv2d``/``nn.Linear``
    parameters that bypass the module classes are caught before serialization.
    Unsupported combinations fail here, before the artifact is written, instead
    of inside ONNX/ORT.

    After export the provider-optimized graph is audited for fused quantized
    kernels. ``require_fused_int8=True`` turns a non-zero
    ``unfused_qdq_around_quantized`` count into a ``RuntimeError`` only when the
    resolved profile declares INT8 kernels; generic ORT CPU exports stay
    portable QDQ, report the audit without failing, and warn that fusion could
    not be enforced. A request with no quantized ops also warns. Shared
    activations feeding a quantizable consumer get one Q/DQ pair per consumer
    edge so a provider can fuse each quantized op independently; boundaries
    feeding only plain float consumers stay shared so the producer op itself
    remains fusable (MKT-239).

    The MKT-1373 FP32-compute contract is enforced on the produced graph
    before serialization: elementwise ops that are spec-invalid in bfloat16
    (opset-19 type constraints) or have no ORT CPU kernel in bfloat16/float64
    never compute in those dtypes — inputs are cast to float32, the op runs
    in float32, and outputs are cast back, preserving boundary dtypes. The
    full bf16 elementwise family (binary ops included) is rewritten only on
    profiles declaring no bf16 matmul support; fp16/fp32 graphs are never
    rewritten. Rewritten and declined counts are reported on
    ``ONNXExportReport``; a decline (unresolvable input dtype) also warns.
    """
    ex_tuple = (example_inputs,) if isinstance(example_inputs, torch.Tensor) else tuple(example_inputs)
    if not dynamic_shapes and any(
        isinstance(t, torch.Tensor) and t.ndim > 0 and t.shape[0] > 1 for t in ex_tuple
    ):
        warnings.warn(
            "export_onnx was called without dynamic_shapes, but an example input "
            "has leading dimension (batch) > 1: the exported ONNX graph is locked "
            "to the example batch shape and other batch sizes will be rejected at "
            "runtime. Pass dynamic_shapes to export a variable-batch graph.",
            RuntimeWarning,
            stacklevel=2,
        )
    # Share untouched weights with the caller; scan unrolling and plugin flags
    # mutate only the copied module tree, never the shared tensor storage.
    export_mod = cow_clone(model)
    profile = assert_exportable_dtypes(export_mod, target_backend)
    if target_backend is not None and target_backend.unroll_fixed_scan:
        # ``torch.onnx.export`` re-traces the module, so unrolling on the copy
        # keeps the caller's graph unchanged while emitting a loop-free model.
        # A scan whose xs shape metadata is missing is left alone rather than
        # raising here; the EP audit then reports ``Scan`` as unsupported.
        unroll_scan_regions(export_mod)

    has_bsa = any(isinstance(sub, BlockSparseAttention) for sub in export_mod.modules())
    use_plugin = has_bsa and (
        sparse_attention_mode == "custom_plugin"
        or (
            sparse_attention_mode == "auto"
            and target_backend is not None
            and target_backend.prefer_custom_sparse_plugin
        )
    )
    for sub in export_mod.modules():
        if isinstance(sub, BlockSparseAttention):
            sub.use_custom_plugin_op = use_plugin

    opset = target_backend.opset_version if target_backend is not None else 19
    custom_table = {
        torch.ops.markat.block_sparse_attn.default: _translate_markat_block_sparse_attn
    }

    # MKT-1333: capturing a fused rms_norm may produce
    # aten._fused_rms_norm, which the dynamo exporter cannot translate on
    # torch versions without a registered decomposition for it (2.11).
    # Decompose RMSNorm ops on the captured ExportedProgram first and hand
    # the exporter the decomposed program; the program already carries the
    # requested dynamic shapes, so they are not passed a second time. The
    # bundle exporter reaches this same call for its scene/step graphs.
    _ensure_fused_rms_norm_decomposition_registered()
    onnx_model: Any = export_mod
    onnx_dynamic_shapes = dynamic_shapes
    if _model_contains_rms_norm(export_mod):
        decomposed_model = _pre_decompose_rms_norm(export_mod, ex_tuple, dynamic_shapes)
        if decomposed_model is not None:
            onnx_model = decomposed_model
            onnx_dynamic_shapes = None

    onnx_export_inputs = _expand_unit_dynamic_axes_for_export(
        onnx_model, ex_tuple, onnx_dynamic_shapes
    )
    onnx_prog = torch.onnx.export(
        onnx_model,
        onnx_export_inputs,
        dynamo=True,
        opset_version=opset,
        external_data=False,
        optimize=not use_plugin,
        custom_translation_table=custom_table,
        dynamic_shapes=onnx_dynamic_shapes,
        verbose=False,
    )
    assert onnx_prog is not None
    proto = onnx_prog.model_proto
    optimize_fallback_reason: str | None = None
    if not use_plugin and _proto_byte_size(proto) < EXTERNAL_DATA_THRESHOLD_BYTES:
        try:
            onnx.checker.check_model(proto)
        except onnx.checker.ValidationError as val_err:
            err_msg = str(val_err)
            is_missing_initializer = bool(
                re.search(
                    r"(?:"
                    r"input '[^'\r\n]+' of node:[ \t]*(?:\r?\n)?name:[^\r\n]*OpType:[ \t]*\S+[^\r\n]*(?:\r?\n)?[ \t]*is not output of any previous nodes"
                    r"|initializer[ \t]+'[^'\r\n]+'[ \t]+(?:does not exist|is not in graph|not found)"
                    r")",
                    err_msg,
                    re.IGNORECASE,
                )
            )
            if not is_missing_initializer:
                raise
            # onnxscript's optimizer can drop shared-weight initializers or leave
            # an unreferenced node input when fusing repeated Conv+BN pairs;
            # warn loudly and retry with optimize=False.
            optimize_fallback_reason = err_msg
            warnings.warn(
                "ONNX export with optimize=True failed validation due to a missing "
                f"initializer or unreferenced node input ({err_msg}); retrying with optimize=False.",
                RuntimeWarning,
                stacklevel=2,
            )
            onnx_prog = torch.onnx.export(
                onnx_model,
                onnx_export_inputs,
                dynamo=True,
                opset_version=opset,
                external_data=False,
                optimize=False,
                custom_translation_table=custom_table,
                dynamic_shapes=onnx_dynamic_shapes,
                verbose=False,
            )
            assert onnx_prog is not None
            proto = onnx_prog.model_proto
            onnx.checker.check_model(proto)
    if use_plugin and proto.functions:
        proto = onnx.inliner.inline_local_functions(proto)

    # Ensure custom domain opset import is recorded when `markat::*` nodes exist
    has_markat_domain = any(n.domain == "markat" for n in proto.graph.node)
    if has_markat_domain and not any(op.domain == "markat" for op in proto.opset_import):
        imp = proto.opset_import.add()
        imp.domain = "markat"
        imp.version = 1

    # Graph-level dtype audit: the module gate above only recognises Markat
    # wrapper classes, so a raw nn.Conv2d/nn.Linear with bfloat16 parameters
    # (created directly or restored from a checkpoint) would otherwise reach
    # ORT and fail at load. Run on the produced proto before anything is written.
    _audit_graph_dtypes(proto.graph, profile)

    # Enforce the MKT-1373 dtype contract before serialization: bf16/float64
    # tensors must never reach elementwise ops that are spec-invalid in bf16
    # or have no CPU kernel in bf16/float64 (see ``_upcast_fp32_elementwise``).
    # This runs before per-consumer QDQ materialization so the casts consume
    # the shared tensors the exporter emitted. The full bf16 family (binary
    # ops included) is rewritten only on profiles that declare no bf16 matmul
    # support; accelerator profiles declaring bf16 matmul keep their bf16
    # elementwise compute byte-identical outside the schema-invalid set.
    num_fp32_upcasts = 0
    num_fp32_declined = 0
    if not has_markat_domain:
        num_fp32_upcasts, fp32_declined = _upcast_fp32_elementwise(
            proto.graph,
            cpu_full_family=torch.bfloat16 not in profile.matmul_dtypes,
        )
        num_fp32_declined = len(fp32_declined)

    # Give every quantizable consumer of a shared activation its own Q/DQ
    # pair before the artifact is written: runtimes require a
    # single-consumer dequantizer to fuse an op (see
    # ``_materialize_per_consumer_qdq``). Parameters are copied verbatim, so
    # the quantization grid and numerics are unchanged.
    if not has_markat_domain:
        _materialize_per_consumer_qdq(proto.graph)

    proto_bytes = _proto_byte_size(proto)
    out_path_obj: Path | None = Path(output_path) if output_path is not None else None
    write_external = (
        proto_bytes >= EXTERNAL_DATA_THRESHOLD_BYTES if external_data is None else external_data
    )
    if write_external and has_markat_domain:
        raise ValueError(
            "ONNX external data is not supported for custom-plugin exports: the markat "
            f"domain must stay in one self-contained artifact (model proto is {proto_bytes} bytes)"
        )
    if write_external and out_path_obj is None:
        raise ValueError(
            f"ONNX model proto is {proto_bytes} bytes, above the {EXTERNAL_DATA_THRESHOLD_BYTES}-byte "
            "in-memory protobuf budget; pass output_path so weights can be written to an "
            "external .data sidecar"
        )

    serialized: bytes | None = None
    external_path: Path | None = None
    if out_path_obj is not None:
        out_path_obj.parent.mkdir(parents=True, exist_ok=True)

    if write_external:
        assert out_path_obj is not None
        external_path = out_path_obj.with_name(f"{out_path_obj.name}.data")
        # onnx.save appends to the sidecar and clears ``raw_data`` on the proto
        # in place, which is what keeps a >2 GiB model from ever being encoded
        # as a single protobuf message.
        external_path.unlink(missing_ok=True)
        onnx.save(
            proto,
            out_path_obj,
            save_as_external_data=True,
            all_tensors_to_one_file=True,
            location=external_path.name,
            size_threshold=0,
        )
        model_size_bytes = out_path_obj.stat().st_size
        if external_path.exists():
            model_size_bytes += external_path.stat().st_size
        else:  # Nothing qualified for externalization (e.g. no raw initializers).
            external_path = None
    else:
        serialized = proto.SerializeToString()
        if out_path_obj is not None:
            out_path_obj.write_bytes(serialized)
        model_size_bytes = len(serialized)

    checker_ok = False
    if not has_markat_domain:
        # The checker serializes its argument internally, so a >2 GiB model is
        # checked through its artifact path, which is ONNX's documented route.
        onnx.checker.check_model(
            str(out_path_obj) if write_external and out_path_obj is not None else proto
        )
        checker_ok = True
    else:
        # Structural graph validation Passes when custom plugin opset is present
        checker_ok = len(proto.graph.node) > 0

    op_hist: dict[str, int] = {}
    custom_nodes: list[str] = []
    for n in proto.graph.node:
        key = f"{n.domain}::{n.op_type}" if n.domain else n.op_type
        op_hist[key] = op_hist.get(key, 0) + 1
        if n.domain == "markat":
            custom_nodes.append(key)

    unsupported, nvdla_illegal, partitions = _audit_ep_partitions(proto, target_backend)
    if strict_single_partition and unsupported:
        raise RuntimeError(
            f"ONNX export violated single-EP partition constraint on {target_backend.name if target_backend else 'target'}: "
            f"unsupported ops={unsupported} ({partitions} partitions)"
        )

    # Audit the provider-optimized graph for real QLinear* lowering. External
    # data is skipped: optimizing it would need a second multi-gigabyte copy,
    # and the custom ``markat`` domain cannot be executed by ORT CPU.
    fusion_audit: dict[str, int] = {}
    has_quantize_nodes = op_hist.get("QuantizeLinear", 0) > 0
    if not has_markat_domain and not write_external and has_quantize_nodes:
        assert serialized is not None
        fusion_audit = _audit_quantized_fusion(serialized)
    if require_fused_int8 and not profile.int8_kernels:
        warnings.warn(
            f"require_fused_int8 was requested on {profile.ep_name}, but the profile "
            "declares no INT8 kernels; the portable QDQ graph is exported and fusion "
            "is reported without being enforced.",
            RuntimeWarning,
            stacklevel=2,
        )
    if require_fused_int8 and profile.int8_kernels and not has_quantize_nodes:
        warnings.warn(
            f"require_fused_int8 was requested on {profile.ep_name}, but the exported "
            "graph has no QuantizeLinear nodes, so there is no quantized op to fuse.",
            RuntimeWarning,
            stacklevel=2,
        )
    if require_fused_int8 and profile.int8_kernels and has_quantize_nodes:
        if not fusion_audit:
            raise RuntimeError(
                f"require_fused_int8 cannot be verified on {profile.ep_name}: the fusion "
                "audit was skipped for this artifact (custom domain or external data)"
            )
        if fusion_audit["unfused_qdq_around_quantized"] > 0:
            raise RuntimeError(
                f"INT8 export on {profile.ep_name} left "
                f"{fusion_audit['unfused_qdq_around_quantized']} quantized Conv/MatMul op(s) "
                f"unfused ({fusion_audit['quantized_conv']} Conv, "
                f"{fusion_audit['quantized_matmul']} MatMul/Gemm; fused: "
                f"{fusion_audit['qlinear_conv']} QLinearConv, "
                f"{fusion_audit['qlinear_matmul']} QLinearMatMul, "
                f"{fusion_audit['qlinear_gemm']} QGemm)"
            )

    ort_fid: FidelityMetrics | None = None
    ort_per_output: tuple[FidelityMetrics, ...] = ()
    ort_worst_index: int | None = None
    ort_mismatches: tuple[str, ...] = ()
    if verify_ort and not has_markat_domain:
        # Verify the artifact that was written: ORT resolves the ``.onnx.data``
        # sidecar relative to the model path, not from an in-memory copy.
        session_source = (
            str(out_path_obj) if write_external and out_path_obj is not None else serialized
        )
        assert session_source is not None
        sess = _open_fp32_accumulate_session(session_source)
        ort_inputs = {
            inp_meta.name: t.detach().cpu().numpy()
            for inp_meta, t in zip(sess.get_inputs(), ex_tuple)
            if isinstance(t, torch.Tensor)
        }
        ort_outs = sess.run(None, ort_inputs)
        with torch.no_grad():
            pt_raw = export_mod(*ex_tuple)
        # MKT-1374: certify *every* exported output, not only output 0 --
        # a corrupt later output must fail the reported fidelity.
        pt_tensors = _extract_output_tensors(pt_raw)
        ort_fid, ort_per_output, ort_worst_index, ort_mismatches = (
            _ort_all_output_fidelity(pt_tensors, ort_outs)
        )

    report = ONNXExportReport(
        onnx_path=out_path_obj,
        model_size_bytes=model_size_bytes,
        total_nodes=len(proto.graph.node),
        op_histogram=op_hist,
        num_quantize_nodes=op_hist.get("QuantizeLinear", 0),
        num_dequantize_nodes=op_hist.get("DequantizeLinear", 0),
        custom_plugin_nodes=custom_nodes,
        unsupported_ep_ops=unsupported,
        nvdla_illegal_ops=nvdla_illegal,
        estimated_ep_partitions=partitions,
        onnx_checker_passed=checker_ok,
        external_data_path=external_path,
        ort_fidelity=ort_fid,
        fusion_audit=fusion_audit,
        num_fp32_compute_upcasts=num_fp32_upcasts,
        num_fp32_compute_declined=num_fp32_declined,
        ort_fidelity_per_output=ort_per_output,
        ort_fidelity_worst_output_index=ort_worst_index,
        ort_fidelity_mismatches=ort_mismatches,
        optimize_fallback_reason=optimize_fallback_reason,
    )
    return proto, report


def _generate_cpp20_runner_header(schedule: dict[str, Any]) -> str:
    """Emit an experimental C++20 static-arena multi-rate runner header for ROS 2 / AV control loops.

    Delegates to :func:`markat.robotics.cpp_runner.emit_cpp20_runner_header` so
    the C++ runtime template and schedule validation are decoupled from the
    ONNX exporter.
    """
    from markat.robotics.cpp_runner import emit_cpp20_runner_header

    return emit_cpp20_runner_header(schedule)


def _apply_scene_cache_qdq(
    scene_proto: onnx.ModelProto,
    step_proto: onnx.ModelProto,
    quantization: SceneCacheQuantization,
) -> None:
    """Rewrite the scene/step boundary so cache tensors cross it as INT8/FP8 bytes.

    `scene_encoder` gains one `QuantizeLinear` per graph output and the output
    value-info is retyped to the compact dtype; `denoise_step` gains one
    `DequantizeLinear` per scene-cache input (inputs from index 2 on, matching
    the schedule's `step_varying_inputs` + cache layout) retyping those inputs,
    with each dequantizer emitting the input's original float name so every
    existing consumer keeps its wiring. Shapes are untouched, so an INT8 cache
    is exactly 4x (2x vs FP16) the bytes of the FP32 (FP16) cache it replaces.

    Promoted constant tensors (MKT-1328) are excluded by construction: they
    are neither scene graph outputs nor step graph inputs (they are step
    initializers), so calibration counts and this index alignment cover
    only the crossed tensors -- the count assertions below fail loudly if a
    rollout still crosses a tensor it declares promoted.
    """
    count = quantization.cache_count
    if len(scene_proto.graph.output) != count:
        raise ValueError(
            f"scene encoder exposes {len(scene_proto.graph.output)} outputs but "
            f"scene-cache calibration produced {count} tensors"
        )
    if len(step_proto.graph.input) != 2 + count:
        raise ValueError(
            f"denoise_step exposes {len(step_proto.graph.input) - 2} scene-cache "
            f"inputs but calibration produced {count} tensors"
        )
    elem_type = (
        onnx.TensorProto.FLOAT8E4M3FN
        if quantization.scheme == "fp8"
        else onnx.TensorProto.INT8
    )
    if quantization.scheme == "fp8":
        # FP8 output types for QuantizeLinear/DequantizeLinear are an opset-21
        # schema extension; opset-19 runtimes reject a float8 graph output.
        for proto in (scene_proto, step_proto):
            for opset in proto.opset_import:
                if opset.domain in ("", "ai.onnx"):
                    opset.version = max(opset.version, 21)
    quantize_nodes: list[onnx.NodeProto] = []
    dequantize_nodes: list[onnx.NodeProto] = []
    for idx, scale in enumerate(quantization.scales):
        scene_output = scene_proto.graph.output[idx]
        step_input = step_proto.graph.input[2 + idx]
        scale_name = f"markat_scene_cache_scale_{idx}"
        scale_array = np.array(scale, dtype=np.float32)
        scene_proto.graph.initializer.append(
            onnx.numpy_helper.from_array(scale_array, scale_name)
        )
        step_proto.graph.initializer.append(
            onnx.numpy_helper.from_array(scale_array, scale_name)
        )
        quantize_inputs = [scene_output.name, scale_name]
        dequantize_inputs = [f"markat_scene_cache_q_{idx}", scale_name]
        if quantization.scheme != "fp8":
            zp_name = f"markat_scene_cache_zero_point_{idx}"
            zp_array = np.array(quantization.zero_points[idx], dtype=np.int8)
            scene_proto.graph.initializer.append(
                onnx.numpy_helper.from_array(zp_array, zp_name)
            )
            step_proto.graph.initializer.append(
                onnx.numpy_helper.from_array(zp_array, zp_name)
            )
            quantize_inputs.append(zp_name)
            dequantize_inputs.append(zp_name)
        quantize_kwargs: dict[str, int] = {}
        if quantization.scheme == "fp8":
            # Without a zero point, QuantizeLinear infers a uint8 output
            # unless output_dtype names the FP8 type it must emit.
            quantize_kwargs["output_dtype"] = elem_type
        quantize_nodes.append(
            helper.make_node(
                "QuantizeLinear",
                quantize_inputs,
                [f"markat_scene_cache_q_{idx}"],
                name=f"markat_scene_cache_quantize_{idx}",
                **quantize_kwargs,
            )
        )
        dequantize_nodes.append(
            helper.make_node(
                "DequantizeLinear",
                dequantize_inputs,
                [step_input.name],
                name=f"markat_scene_cache_dequantize_{idx}",
            )
        )
        scene_output.name = f"markat_scene_cache_q_{idx}"
        scene_output.type.tensor_type.elem_type = elem_type
        step_input.name = f"markat_scene_cache_q_{idx}"
        step_input.type.tensor_type.elem_type = elem_type
    scene_proto.graph.node.extend(quantize_nodes)
    ordered = dequantize_nodes + list(step_proto.graph.node)
    step_proto.graph.ClearField("node")
    step_proto.graph.node.extend(ordered)


def _ort_provider_name(provider: Any) -> str:
    """Return the provider name from a string or ``(name, options)`` spec."""
    if (
        isinstance(provider, (tuple, list))
        and provider
        and isinstance(provider[0], str)
    ):
        return provider[0]
    return str(provider)


def _resolve_ort_rollout_providers(
    target_backend: TargetBackendProfile | None,
    providers: Sequence[str | tuple[str, dict[str, Any]]] | str | None,
    available_providers: Sequence[str] | None = None,
) -> tuple[list[Any], bool]:
    """Resolve the ORT providers for the in-process rollout verification.

    Returns ``(providers_to_pass_to_ort, explicit)``. An explicit ``providers``
    argument is honored verbatim (entries, including ``(name, options)``
    tuples, are passed through unchanged); the single exception is a list in
    which *no* provider exists in this ORT build, which raises ``RuntimeError``
    instead of silently verifying under a different EP than the caller asked
    for. An empty explicit list is passed through verbatim (ORT then applies
    its own default) but still counts as explicit for failure propagation --
    pass ``None`` to get the resolved defaults described next.

    With ``providers=None`` the defaults are resolved per target profile: a
    TensorRT/CUDA profile prefers ``CUDAExecutionProvider`` when this ORT
    build provides it, and every profile falls back to
    ``CPUExecutionProvider``; candidates the build does not provide are
    filtered out via ``ort.get_available_providers()``. The returned list may
    therefore be empty (a build providing neither CUDA nor CPU), which the
    caller treats as a ``provider_unavailable`` verification skip.
    """
    available = (
        list(available_providers)
        if available_providers is not None
        else ort.get_available_providers()
    )
    if providers is not None:
        # A bare provider name is a single provider, not a sequence of
        # one-character provider names.
        explicit_providers = (
            [providers] if isinstance(providers, str) else list(providers)
        )
        if explicit_providers and not any(
            _ort_provider_name(provider) in available for provider in explicit_providers
        ):
            names = [_ort_provider_name(provider) for provider in explicit_providers]
            raise RuntimeError(
                f"ORT rollout verification provider(s) {names} not available in "
                f"this ONNX Runtime build (available providers: {available}); "
                "explicit providers were passed to export_hoisted_bundle, so "
                "verification is not silently falling back to another EP"
            )
        return explicit_providers, True

    ep_name = target_backend.ep_name if target_backend is not None else None
    profile_name = target_backend.name.lower() if target_backend is not None else ""
    candidates: list[str] = []
    if (
        ep_name in {"CUDAExecutionProvider", "TensorrtExecutionProvider"}
        or "tensorrt" in profile_name
        or "cuda" in profile_name
    ):
        candidates.append("CUDAExecutionProvider")
    candidates.append("CPUExecutionProvider")
    return [provider for provider in candidates if provider in available], False


def _classify_ort_verification_failure(exc: BaseException) -> str | None:
    """Classify an ORT verification failure as an EP-capability limitation.

    Returns ``"op_not_implemented"`` when the provider has no kernel for a
    graph op/dtype (ORT reports ``NOT_IMPLEMENTED`` / "Could not find an
    implementation") or the numpy feed handoff cannot represent a graph
    dtype (torch's "unsupported ScalarType", e.g. BF16 feeds),
    ``"provider_unavailable"`` when the requested provider
    is absent from this ORT build, and ``None`` for every other failure
    (e.g. ``INVALID_ARGUMENT`` feed mismatches), which must keep propagating
    under both default and explicit providers.
    """
    message = str(exc).lower()
    if (
        "not_implemented" in message
        or "could not find an implementation" in message
        or "unsupported scalartype" in message
        or type(exc).__name__ == "NotImplemented"
    ):
        # ``unsupported scalartype`` is torch's ``Tensor.numpy()`` refusal for
        # e.g. BF16 feeds: the numpy handoff cannot represent the graph's
        # dtype even when the EP itself could execute it.
        return "op_not_implemented"
    if "provider" in message and (
        "not available" in message
        or "not in available" in message
        or "unknown provider" in message
    ):
        return "provider_unavailable"
    return None


#: ORT session-metadata element types with a native numpy dtype. Element
#: types absent here (bfloat16 without ``ml_dtypes``, float8 variants, ...)
#: fall back to the init-action dtype in ``_numpy_dtype_for_ort_type``.
_ORT_TYPE_TO_NUMPY_DTYPE: dict[str, np.dtype] = {
    "float": np.dtype(np.float32),
    "float32": np.dtype(np.float32),
    "float16": np.dtype(np.float16),
    "double": np.dtype(np.float64),
    "float64": np.dtype(np.float64),
    "int8": np.dtype(np.int8),
    "int16": np.dtype(np.int16),
    "int32": np.dtype(np.int32),
    "int64": np.dtype(np.int64),
    "uint8": np.dtype(np.uint8),
    "uint16": np.dtype(np.uint16),
    "uint32": np.dtype(np.uint32),
    "uint64": np.dtype(np.uint64),
    "bool": np.dtype(np.bool_),
}


def _numpy_dtype_for_ort_type(type_str: str, fallback: np.dtype) -> np.dtype:
    """Parse an ORT NodeArg ``type`` string (e.g. ``tensor(float16)``) to a dtype.

    The timestep feed for bundle verification is derived from the exported
    step session's own metadata through this helper, so an FP16 (or double,
    int, ...) step graph receives a feed of its declared element type instead
    of the historical hardcoded FP32. Element types with no numpy dtype
    available in this environment (bfloat16 when ``ml_dtypes`` is absent,
    float8 variants) and unparsable type strings fall back to ``fallback``
    -- the init-action dtype, which is also the dtype the exported step
    graph's timestep input was traced with.
    """
    text = type_str.strip().lower()
    if not text.startswith("tensor(") or ")" not in text:
        return fallback
    elem_type = text[len("tensor(") : text.index(")")].strip()
    if elem_type == "bfloat16":
        try:
            import ml_dtypes
        except ImportError:
            return fallback
        return np.dtype(ml_dtypes.bfloat16)
    mapped = _ORT_TYPE_TO_NUMPY_DTYPE.get(elem_type)
    return mapped if mapped is not None else fallback


def export_hoisted_bundle(
    rollout_model: HoistedDiffusionRollout,
    init_action: torch.Tensor,
    invariant_scene_inputs: Sequence[torch.Tensor],
    output_dir: str | Path,
    target_backend: TargetBackendProfile | None = None,
    sparse_attention_mode: Literal["auto", "standard_onnx", "custom_plugin"] = "standard_onnx",
    verify_ort_rollout: bool = True,
    scene_cache_quantization: Literal["off", "int8", "fp8"] = "off",
    scene_cache_calibration_batches: Sequence[Sequence[torch.Tensor]] | None = None,
    *,
    convention: RolloutConvention | None = None,
    providers: Sequence[str | tuple[str, dict[str, Any]]] | str | None = None,
) -> MultiRateBundleReport:
    """Export a `HoistedDiffusionRollout` into `scene_encoder.onnx` + `denoise_step.onnx` + JSON schedule + C++20 header.

    `scene_cache_quantization="off"` (default) exports the float scene-cache
    boundary exactly as before. `"int8"`/`"fp8"` appends calibrated
    `QuantizeLinear` nodes to the scene graph and prepends matching
    `DequantizeLinear` nodes to the step graph (see `_apply_scene_cache_qdq`),
    so the cache tensors read by every denoise step cross the boundary as
    1-byte elements. Scales are calibrated by
    `calibrate_scene_cache_quantization` over `scene_cache_calibration_batches`
    (each batch is one tuple of invariant scene inputs); when no batches are
    given, the single `invariant_scene_inputs` example is the calibration set.
    FP8 exports bump the ONNX opset to 21 (the QuantizeLinear FP8 schema) and
    must be exported with `verify_ort_rollout=False` (see the verifier guard).

    Promoted constants (MKT-1328): when the rollout declares
    `promoted_constant_tensors`, those step-module buffers are recorded in
    the schedule under `promoted_constant_tensors` (each entry
    `step_initializer`/`shape`/`source="step_initializer"`) and appear in
    neither `scene_cache_tensors`, the runner's `kNumSceneCacheBuffers`,
    scene-cache calibration, nor the ORT verification feeds -- the step
    graph carries them as initializers. The field is additive: bundles
    without promoted constants serialize byte-identically to before, and
    legacy schedules without it remain consumable.
    The exported `ModelProto`s are rewritten in place after `export_onnx`
    writes them, and the per-graph reports are adjusted for the added nodes
    and bytes; pre-existing external-data sidecars are untouched because the
    rewrite only adds small scale/zero-point initializers.

    Rollout time convention: ``convention=None`` (default) inherits
    ``rollout_model.convention`` -- itself ``"noise_at_zero"`` unless the
    rollout was declared ``"noise_at_one"`` -- while an explicit value
    overrides it for this export only. The schedule JSON records the
    resolved ``convention`` with ``t_start``/``t_end`` and the *signed*
    ``dt``, and both the generated C++ runner and the ONNX Runtime
    verification rollout below follow those fields. The default
    ``"noise_at_zero"`` integrates ``t: 0 -> 1`` with ``dt = +1/K``;
    NOISE_AT_ONE policies (host integrator ``t: 1 -> 0``, ``dt = -1/K``)
    MUST declare ``"noise_at_one"`` here or on the rollout, otherwise the
    exported bundle silently produces wrong actions. The internal ORT
    fidelity is exact-vs-hoisted *under the declared convention* and
    cannot detect a wrong declaration -- the host integrator is the oracle.

    Verification providers: ``providers=None`` (default) resolves the ONNX
    Runtime execution providers used by the in-process verification rollout
    from the target profile -- TensorRT/CUDA profiles prefer
    ``CUDAExecutionProvider`` when this ORT build provides it, and every
    profile falls back to (or defaults to) ``CPUExecutionProvider``. An
    explicit ``providers`` sequence (or bare provider name) is passed to
    ORT verbatim.
    **The verification EP must be able to execute every op and dtype in the
    exported graphs**: verification runs in-process, so a graph containing
    e.g. a BF16 ``Mul`` (admitted by ``tensorrt_thor``) cannot be verified by
    the CPU EP, which has no BF16 kernel for it. The exported ONNX artifacts
    and the ONNX checker are provider-independent and unaffected either way.
    Under the resolved defaults such EP-capability failures -- no resolved
    provider available in this ORT build, or a graph op/dtype no resolved
    provider implements (``NOT_IMPLEMENTED`` at session creation or during
    the rollout) -- do NOT raise: verification is skipped, a ``RuntimeWarning``
    is issued, and the reason is recorded on
    ``MultiRateBundleReport.ort_rollout_skip_reason`` (with the attempted
    providers on ``ort_rollout_providers``) while the artifacts are still
    returned. When the caller passes ``providers`` explicitly, the same
    failures propagate as exceptions -- the caller asked for that EP -- as
    does a list in which no provider exists in this ORT build. Other ORT
    failures (e.g. ``INVALID_ARGUMENT``) always propagate.

    The verification rollout's timestep feed dtype is derived from the
    exported step session's input metadata for the timestep input (falling
    back to the init-action dtype for element types with no numpy dtype in
    this environment, such as bfloat16 without ``ml_dtypes``), so FP16 and
    other non-FP32 bundles verify without a dtype-mismatch rejection. FP32
    bundles are fed exactly as before.
    """
    resolved_convention = (
        _validate_rollout_convention(convention)
        if convention is not None
        else _validate_rollout_convention(
            getattr(rollout_model, "convention", "noise_at_zero")
        )
    )
    t_start, t_end, dt_signed = _rollout_time_grid(
        rollout_model.num_steps, resolved_convention
    )
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    scene_path = out_dir / "scene_encoder.onnx"
    step_path = out_dir / "denoise_step.onnx"
    sched_path = out_dir / "markat_schedule.json"
    cpp_path = out_dir / "markat_runner.hpp"

    inv_tuple = tuple(invariant_scene_inputs)
    with torch.no_grad():
        example_cache = rollout_model.encode_scene(*inv_tuple)
        bsz = init_action.shape[0]
        t0 = torch.full(
            (bsz,), t_start, dtype=init_action.dtype, device=init_action.device
        )

    # Promoted constants (MKT-1328) must resolve to denoise_step buffers:
    # they are recorded in the schedule and carried by the step graph as
    # initializers, never crossed. Fail before writing any artifact if a
    # declared name does not resolve.
    promoted_names = tuple(
        getattr(rollout_model, "promoted_constant_tensors", ()) or ()
    )
    promoted_entries: list[dict[str, Any]] = []
    if promoted_names:
        step_buffers = dict(rollout_model.denoise_step.named_buffers())
        for promoted_name in promoted_names:
            buffer = step_buffers.get(promoted_name)
            if buffer is None:
                raise ValueError(
                    f"rollout declares promoted constant {promoted_name!r} but "
                    "denoise_step has no buffer with that name; promoted "
                    "constants must be registered on the step module"
                )
            promoted_entries.append(
                {
                    "step_initializer": promoted_name,
                    "shape": list(buffer.shape),
                    "source": "step_initializer",
                }
            )

    cache_quantization: SceneCacheQuantization | None = None
    if scene_cache_quantization != "off":
        calibration_batches = scene_cache_calibration_batches or [inv_tuple]
        cache_quantization = calibrate_scene_cache_quantization(
            rollout_model, calibration_batches, scheme=scene_cache_quantization
        )

    scene_proto, scene_rep = export_onnx(
        rollout_model.scene_encoder,
        inv_tuple,
        output_path=scene_path,
        target_backend=target_backend,
        sparse_attention_mode=sparse_attention_mode,
        verify_ort=False,
    )
    step_proto, step_rep = export_onnx(
        rollout_model.denoise_step,
        (init_action, t0, *example_cache),
        output_path=step_path,
        target_backend=target_backend,
        sparse_attention_mode=sparse_attention_mode,
        verify_ort=False,
    )

    if cache_quantization is not None:
        scene_bytes_before = scene_path.stat().st_size
        step_bytes_before = step_path.stat().st_size
        _apply_scene_cache_qdq(scene_proto, step_proto, cache_quantization)
        scene_path.write_bytes(scene_proto.SerializeToString())
        step_path.write_bytes(step_proto.SerializeToString())
        scene_rep.model_size_bytes += scene_path.stat().st_size - scene_bytes_before
        step_rep.model_size_bytes += step_path.stat().st_size - step_bytes_before
        scene_rep.num_quantize_nodes += cache_quantization.cache_count
        step_rep.num_dequantize_nodes += cache_quantization.cache_count

    schedule = {
        "markat_version": markat.__version__,
        "target_backend": target_backend.name if target_backend is not None else "generic_onnx",
        "num_steps": rollout_model.num_steps,
        "dt": dt_signed,
        "convention": resolved_convention,
        "t_start": t_start,
        "t_end": t_end,
        "scene_encoder_onnx": scene_path.name,
        "denoise_step_onnx": step_path.name,
        "scene_inputs": [i.name for i in scene_proto.graph.input],
        "scene_cache_tensors": [
            {"scene_output": o.name, "step_input": step_proto.graph.input[2 + idx].name, "shape": list(t.shape)}
            for idx, (o, t) in enumerate(zip(scene_proto.graph.output, example_cache))
        ],
        "step_varying_inputs": [step_proto.graph.input[0].name, step_proto.graph.input[1].name],
        "step_output": step_proto.graph.output[0].name,
    }
    if promoted_entries:
        schedule["promoted_constant_tensors"] = promoted_entries
    if cache_quantization is not None:
        schedule["scene_cache_quantization"] = {
            "scheme": cache_quantization.scheme,
            "dtype": (
                "float8_e4m3fn"
                if cache_quantization.scheme == "fp8"
                else "int8"
            ),
            "scales": list(cache_quantization.scales),
            "zero_points": list(cache_quantization.zero_points),
            "calibration_batches": cache_quantization.calibration_batches,
        }
    sched_path.write_text(json.dumps(schedule, indent=2), encoding="utf-8")
    cpp_path.write_text(_generate_cpp20_runner_header(schedule), encoding="utf-8")

    # Full K-step Euler ODE verification running ENTIRELY inside ONNX Runtime!
    ort_rollout_fid: FidelityMetrics | None = None
    ort_rollout_skip_reason: str | None = None
    ort_rollout_providers: tuple[str, ...] | None = None
    has_custom = bool(scene_rep.custom_plugin_nodes or step_rep.custom_plugin_nodes)
    if verify_ort_rollout and not has_custom:
        if cache_quantization is not None and cache_quantization.scheme == "fp8":
            # ONNX Runtime's Python API returns FP8 outputs as uint8 numpy
            # arrays and refuses to re-feed them as float8e4m3fn inputs, so
            # the numpy handoff below cannot verify an FP8 bundle (measured
            # on ORT 1.32). The artifacts are checker-valid; verify FP8 runs
            # through a native runner, or re-export with INT8 to verify here.
            raise ValueError(
                "scene_cache_quantization='fp8' cannot be verified through the "
                "ONNX Runtime Python numpy handoff: pass verify_ort_rollout=False "
                "for FP8 bundles (or use scene_cache_quantization='int8')"
            )
        resolved_providers, providers_explicit = _resolve_ort_rollout_providers(
            target_backend, providers
        )
        resolved_provider_names = tuple(
            _ort_provider_name(provider) for provider in resolved_providers
        )
        if not providers_explicit and not resolved_providers:
            ort_rollout_skip_reason = (
                "provider_unavailable: no resolved ORT verification provider "
                "is available in this ONNX Runtime build (available providers: "
                f"{ort.get_available_providers()}); ORT rollout verification "
                "skipped, exported artifacts unaffected"
            )
            ort_rollout_providers = ()
            warnings.warn(ort_rollout_skip_reason, RuntimeWarning, stacklevel=2)
        else:
            try:
                sess_scene = ort.InferenceSession(
                    str(scene_path), providers=resolved_providers
                )
                sess_step = ort.InferenceSession(
                    str(step_path), providers=resolved_providers
                )
                ort_rollout_providers = tuple(sess_scene.get_providers())

                scene_feed = {
                    meta.name: t.detach().cpu().numpy()
                    for meta, t in zip(sess_scene.get_inputs(), inv_tuple)
                }
                ort_cache = sess_scene.run(None, scene_feed)

                dt = dt_signed
                x_np = init_action.detach().cpu().numpy().copy()
                step_in_metas = sess_step.get_inputs()
                # Derive the timestep feed dtype from the exported step
                # session's own metadata for the timestep input (index 1),
                # falling back to the init-action dtype for element types
                # with no numpy dtype in this environment. This composes
                # with the init-dtype host-contract cast below: both derive
                # from the exported graph/init instead of assuming FP32.
                t_feed_dtype = _numpy_dtype_for_ort_type(
                    step_in_metas[1].type, x_np.dtype
                )
                for k in range(rollout_model.num_steps):
                    t_np = np.full(
                        (bsz,), t_start + float(k) * dt, dtype=t_feed_dtype
                    )
                    step_feed: dict[str, Any] = {
                        step_in_metas[0].name: x_np,
                        step_in_metas[1].name: t_np,
                    }
                    # Feeds are by session-input position: crossed cache
                    # tensors align 1:1 from index 2, and promoted constants
                    # (MKT-1328) are step initializers -- absent from both
                    # the scene outputs and these inputs, so nothing to feed.
                    for c_idx, c_arr in enumerate(ort_cache):
                        step_feed[step_in_metas[2 + c_idx].name] = c_arr
                    vel_np = _ort_step_velocity(sess_step.run(None, step_feed))
                    # Host-contract cast: velocity back to the init-action
                    # dtype each step, so a mixed-dtype step graph cannot
                    # promote the state re-fed into the next step.
                    vel_np = vel_np.astype(x_np.dtype, copy=False)
                    x_np = x_np + dt * vel_np

                with torch.no_grad():
                    pt_rollout = rollout_model.rollout_euler(
                        init_action.clone(), *inv_tuple, convention=resolved_convention
                    )
                ort_rollout_fid = FidelityMetrics.compute(
                    pt_rollout.cpu(), torch.from_numpy(x_np)
                )
            except Exception as exc:
                failure_kind = _classify_ort_verification_failure(exc)
                if providers_explicit or failure_kind is None:
                    raise
                ort_rollout_skip_reason = (
                    f"{failure_kind}: ORT rollout verification skipped under "
                    f"default providers {list(resolved_provider_names)}: {exc}"
                )
                ort_rollout_providers = resolved_provider_names
                warnings.warn(ort_rollout_skip_reason, RuntimeWarning, stacklevel=2)

    return MultiRateBundleReport(
        output_dir=out_dir,
        scene_onnx_path=scene_path,
        step_onnx_path=step_path,
        schedule_json_path=sched_path,
        cpp_runner_header_path=cpp_path,
        scene_export_report=scene_rep,
        step_export_report=step_rep,
        ort_rollout_fidelity=ort_rollout_fid,
        ort_rollout_skip_reason=ort_rollout_skip_reason,
        ort_rollout_providers=ort_rollout_providers,
        scene_cache_quantization=cache_quantization,
    )
