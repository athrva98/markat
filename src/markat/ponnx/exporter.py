# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""E-graph Pareto frontier to ``.ponnx`` exporter with zero weight duplication."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
import copy
from dataclasses import dataclass, field
import json
import math
import operator
import os
from pathlib import Path
import tempfile
from typing import TYPE_CHECKING, Any
import warnings

import numpy as np
import onnx
from onnx import GraphProto, ModelProto, NodeProto, TensorProto, ValueInfoProto, helper, numpy_helper
from onnx.external_data_helper import load_external_data_for_model
import torch
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F

from markat.backends.profiles import TargetBackendProfile, resolve_profile
from markat.cost_model import RooflineCostModel, _dtype_bytes, _numel_from_shape, extract_node_shape_dtype
from markat.egraph._rs_bridge import (
    affine_fold_rule_names,
    default_egraph_threads,
    idiom_structured_rule_names,
    make_egraph,
    multistream_zipper_rule_names,
    sdpa_head_rule_names,
    standard_rule_names,
    trt_structural_rule_names,
    unified_ported_rule_names,
)
from markat.egraph.core import ClassMeta, ENode
from markat.egraph.extract import CostVec5, Island, ParetoCandidate, build_island, extract_pareto_k
from markat.frontend.ingest import ingest_model
from markat.frontend.metadata import propagate_metadata, resolve_attr
from markat.ponnx.external_data import model_has_external_tensors, write_torch_weights_external
from markat.ponnx.materializer import (
    EXTERNAL_DATA_THRESHOLD_BYTES,
    estimate_proto_bytes,
)
from markat.ponnx.schema import (
    PONNX_DOMAIN,
    PONNX_OPSET_VERSION,
    PONNX_VERSION,
    ValidationReport,
    WeightRecipe,
    WeightRecipeTable,
    attach_weight_recipes,
    make_choice_site_node,
    validate_ponnx,
)
from markat.quantization.ops import (
    HalfPrecisionConv2d,
    HalfPrecisionLinear,
    INT8WeightOnlyLinear,
    StaticINT8QDQConv2d,
    StaticINT8QDQLinear,
)
from markat.structure.ops import LowRankLinear

if TYPE_CHECKING:
    from markat.egraph.choice_partitioner import ChoiceSiteSpec

__all__ = [
    "ExportPonnXReport",
    "export_ponnx",
]

_TORCH_TO_ONNX_DTYPE: dict[torch.dtype, int] = {
    torch.float32: TensorProto.FLOAT,
    torch.float16: TensorProto.FLOAT16,
    torch.bfloat16: TensorProto.BFLOAT16,
    torch.float64: TensorProto.DOUBLE,
    torch.int64: TensorProto.INT64,
    torch.int32: TensorProto.INT32,
    torch.int16: TensorProto.INT16,
    torch.int8: TensorProto.INT8,
    torch.uint8: TensorProto.UINT8,
    torch.bool: TensorProto.BOOL,
}

_LAYOUT_COPY_OPS: frozenset[str] = frozenset({"transpose", "permute", "reshape", "contiguous", "clone"})
_ZERO_LAUNCH_OPS: frozenset[str] = frozenset({"leaf", "scalar", "w_ref"})
_SYMBOLIC_WEIGHT_RECIPE_OPS: frozenset[str] = frozenset(
    {
        "w_ref",
        "w_cat",
        "w_scale",
        "w_bias_shift",
        "w_fold_bn",
        "w_svd_u",
        "w_svd_v",
        "w_block_diag",
        "w_reshape",
        "w_transpose",
        "w_matmul",
        "w_add",
        "w_sub",
        "w_mul",
        "w_div",
        "w_neg",
        "w_dw_slice",
        "w_conv_pad_sum",
        "w_conv_add_identity",
    }
)


@dataclass(frozen=True)
class ExportPonnXReport:
    """Telemetry and validation summary produced by :func:`export_ponnx`."""

    ponnx_version: str = PONNX_VERSION
    choice_site_count: int = 0
    choice_group_count: int = 0
    total_candidates: int = 0
    weight_recipe_count: int = 0
    base_weight_count: int = 0
    base_weight_bytes: int = 0
    model_size_bytes: int = 0
    external_data_path: Path | None = None
    ponnx_path: Path | None = None
    validation_report: ValidationReport | None = None
    warm_start_priors: Any | None = None


@dataclass
class _LiftedSite:
    eg: Any
    sink_cids: list[int]
    baseline_enodes: dict[int, ENode]
    act_inputs: tuple[fx.Node, ...]
    weight_names: list[str]
    opaque_fx_nodes: dict[str, fx.Node] = field(default_factory=dict)
    modules: Mapping[str, nn.Module] = field(default_factory=dict)


@dataclass
class _SiteExportResult:
    site: ChoiceSiteSpec
    act_input_names: tuple[str, ...]
    output_names: tuple[str, ...]
    candidates: list[GraphProto]
    candidate_meta: list[dict[str, Any]]
    weight_names_used: list[str]


def _torch_dtype_to_onnx(dtype: torch.dtype | None) -> int:
    if dtype is None:
        return TensorProto.FLOAT
    return _TORCH_TO_ONNX_DTYPE.get(dtype, TensorProto.FLOAT)


def _tensor_to_proto(name: str, tensor: torch.Tensor) -> TensorProto:
    cpu_t = tensor.detach().cpu().contiguous()
    if cpu_t.dtype == torch.bfloat16:
        raw = cpu_t.view(torch.uint16).numpy().tobytes()
        tp = TensorProto()
        tp.name = name
        tp.data_type = TensorProto.BFLOAT16
        tp.dims.extend(int(d) for d in cpu_t.shape)
        tp.raw_data = raw
        return tp
    return numpy_helper.from_array(cpu_t.numpy(), name=name)


def _make_value_info(name: str, shape: tuple[Any, ...] | None, dtype: torch.dtype | None) -> ValueInfoProto:
    elem_type = _torch_dtype_to_onnx(dtype)
    if shape is None:
        vi = helper.make_tensor_value_info(name, elem_type, None)
        vi.type.tensor_type.shape.SetInParent()
        return vi
    dims: list[int | str | None] = []
    for dim in shape:
        if isinstance(dim, int) and not isinstance(dim, bool):
            dims.append(dim)
        elif isinstance(dim, str):
            dims.append(dim)
        else:
            dims.append(None)
    return helper.make_tensor_value_info(name, elem_type, dims)


def _collect_base_weights(gm: fx.GraphModule) -> dict[str, torch.Tensor]:
    weights: dict[str, torch.Tensor] = {}
    for name, param in gm.named_parameters():
        weights[name] = param.detach()
    for name, buf in gm.named_buffers():
        if name not in weights:
            weights[name] = buf.detach()
    for node in gm.graph.nodes:
        if node.op == "get_attr":
            target = str(node.target)
            if target not in weights:
                val = resolve_attr(gm, target)
                if isinstance(val, torch.Tensor):
                    weights[target] = val.detach()
    return {k: weights[k] for k in sorted(weights)}


def _write_external_data(initializers: Sequence[TensorProto], ext_path: Path) -> int:
    ext_path.parent.mkdir(parents=True, exist_ok=True)
    offset = 0
    with ext_path.open("wb") as handle:
        for init in initializers:
            if init.HasField("raw_data"):
                raw = init.raw_data
            else:
                arr = numpy_helper.to_array(init)
                raw = np.ascontiguousarray(arr).tobytes()
            length = len(raw)
            handle.write(raw)
            init.ClearField("raw_data")
            init.ClearField("float_data")
            init.ClearField("int32_data")
            init.ClearField("int64_data")
            init.ClearField("double_data")
            init.ClearField("uint64_data")
            init.data_location = TensorProto.EXTERNAL
            del init.external_data[:]
            for k, v in (
                ("location", ext_path.name),
                ("offset", str(offset)),
                ("length", str(length)),
            ):
                entry = init.external_data.add()
                entry.key = k
                entry.value = v
            offset += length
    return offset


def _node_shape_dtype(node: fx.Node) -> tuple[tuple[Any, ...] | None, torch.dtype | None]:
    shape, dtype = extract_node_shape_dtype(node)
    if dtype is None and "tensor_meta" in node.meta:
        tm = node.meta["tensor_meta"]
        dtype = getattr(tm, "dtype", None)
    return shape, dtype


_PURE_SCALAR_OPS: dict[Any, Any] = {
    operator.add: operator.add,
    operator.sub: operator.sub,
    operator.mul: operator.mul,
    operator.floordiv: operator.floordiv,
    operator.truediv: operator.truediv,
    operator.mod: operator.mod,
    operator.pow: operator.pow,
    operator.neg: operator.neg,
    operator.pos: operator.pos,
    operator.eq: operator.eq,
    operator.ne: operator.ne,
    operator.lt: operator.lt,
    operator.le: operator.le,
    operator.gt: operator.gt,
    operator.ge: operator.ge,
    int: int,
    float: float,
    len: len,
    min: min,
    max: max,
    math.sqrt: math.sqrt,
    math.prod: math.prod,
}


def _is_static_scalar_arg(val: Any) -> bool:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return True
    if isinstance(val, tuple):
        return all(_is_static_scalar_arg(v) for v in val)
    return False


def _fold_static_shape_queries(gm: fx.GraphModule) -> None:
    """Fold concrete ``x.shape`` / ``x.size(i)`` / ``getitem`` and pure scalar arithmetic."""
    changed = True
    while changed:
        changed = False
        shape_map: dict[fx.Node, tuple[int, ...]] = {}
        scalar_map: dict[fx.Node, Any] = {}
        erase_nodes: list[fx.Node] = []
        for node in list(gm.graph.nodes):
            if node.op == "call_function" and node.target is getattr and len(node.args) == 2 and node.args[1] == "shape":
                src = node.args[0]
                if isinstance(src, fx.Node):
                    sh, _ = _node_shape_dtype(src)
                    if sh is not None and all(isinstance(d, int) and not isinstance(d, bool) for d in sh):
                        shape_map[node] = tuple(int(d) for d in sh)
            elif node.op == "call_function" and node.target is getattr and len(node.args) == 2 and node.args[1] == "dtype":
                src = node.args[0]
                if isinstance(src, fx.Node):
                    _, dt = _node_shape_dtype(src)
                    if dt is not None:
                        scalar_map[node] = dt
            elif node.op == "call_function" and node.target is getattr and len(node.args) == 2 and node.args[1] == "device":
                src = node.args[0]
                if isinstance(src, fx.Node):
                    val = src.meta.get("val")
                    if isinstance(val, torch.Tensor):
                        scalar_map[node] = val.device
                    else:
                        inferred_dev = next(
                            (p.device for p in gm.parameters()),
                            next((b.device for b in gm.buffers()), None),
                        )
                        if inferred_dev is not None:
                            scalar_map[node] = inferred_dev
            elif node.op == "call_method" and node.target == "size" and not node.kwargs:
                src = node.args[0] if node.args else None
                if isinstance(src, fx.Node):
                    sh, _ = _node_shape_dtype(src)
                    if sh is not None and all(isinstance(d, int) and not isinstance(d, bool) for d in sh):
                        if len(node.args) == 1:
                            shape_map[node] = tuple(int(d) for d in sh)
                        elif len(node.args) == 2 and isinstance(node.args[1], int) and not isinstance(node.args[1], bool):
                            idx = node.args[1]
                            if -len(sh) <= idx < len(sh):
                                scalar_map[node] = int(sh[idx])
            elif node.op == "call_method" and node.target == "dim" and len(node.args) == 1 and not node.kwargs:
                src = node.args[0]
                if isinstance(src, fx.Node):
                    sh, _ = _node_shape_dtype(src)
                    if sh is not None:
                        scalar_map[node] = len(sh)
            elif node.op == "call_function" and node.target is operator.getitem and len(node.args) == 2:
                src, idx = node.args
                if isinstance(src, fx.Node) and src in shape_map:
                    src = shape_map[src]
                if isinstance(src, (tuple, list)):
                    if isinstance(idx, int) and not isinstance(idx, bool):
                        if -len(src) <= idx < len(src):
                            scalar_map[node] = src[idx]
                    elif isinstance(idx, slice):
                        sliced = tuple(src[idx])
                        if all(isinstance(d, int) and not isinstance(d, bool) for d in sliced):
                            shape_map[node] = sliced
            elif (
                node.op == "call_function"
                and node.target in _PURE_SCALAR_OPS
                and not node.kwargs
                and node.args
                and all(_is_static_scalar_arg(a) for a in node.args)
            ):
                try:
                    res = _PURE_SCALAR_OPS[node.target](*node.args)
                except (TypeError, ValueError, ZeroDivisionError):
                    res = None
                if isinstance(res, (int, float, bool)):
                    scalar_map[node] = res
            elif (
                node.op == "call_function"
                and node.target is torch._assert
                and node.args
                and node.args[0] is True
            ):
                erase_nodes.append(node)

        for node, val in scalar_map.items():
            node.replace_all_uses_with(val)
            changed = True
        for node, sh_val in shape_map.items():
            if not node.users:
                continue
            node.replace_all_uses_with(sh_val)
            changed = True
        for node in erase_nodes:
            gm.graph.erase_node(node)
            changed = True
        if changed:
            gm.graph.eliminate_dead_code()
    gm.recompile()


def _add_enode(
    eg: Any,
    enode: ENode,
    meta: ClassMeta,
    baseline_enodes: dict[int, ENode],
) -> int:
    cid = eg.add(enode, meta)
    root = eg.find(cid)
    baseline_enodes.setdefault(root, enode)
    return root


def _site_act_inputs(site: ChoiceSiteSpec) -> tuple[fx.Node, ...]:
    """Extract ordered boundary activation input nodes for *site* without lifting."""
    node_set = set(site.nodes)
    boundary_in_nodes: list[fx.Node] = []
    seen_in: set[fx.Node] = set()
    for node in site.nodes:
        for src in node.all_input_nodes:
            if src not in node_set and src not in seen_in:
                seen_in.add(src)
                boundary_in_nodes.append(src)
    return tuple(n for n in boundary_in_nodes if n.op != "get_attr")


def _is_metadata_annotated_fx(model: Any) -> bool:
    """Return True when *model* is an ``fx.GraphModule`` with complete markat metadata."""
    if not isinstance(model, fx.GraphModule):
        return False
    has_placeholder = False
    has_annotated_call = False
    for node in model.graph.nodes:
        if node.op == "placeholder":
            has_placeholder = True
            if "markat_shape" not in node.meta or "markat_dtype" not in node.meta:
                return False
        elif node.op in ("call_function", "call_method", "call_module"):
            if "markat_shape" in node.meta and "markat_dtype" in node.meta:
                has_annotated_call = True
            elif node.op == "call_module" or isinstance(node.meta.get("val"), torch.Tensor) or "val" not in node.meta:
                return False
    return has_placeholder and has_annotated_call


def _aten_op_name(target: Any) -> str | None:
    """Return the base op name when *target* is an ``aten`` op overload, else ``None``."""
    if getattr(target, "namespace", None) == "aten":
        name = getattr(target, "_opname", None)
        return str(name) if name else None
    if str(getattr(target, "_qualified_op_name", "")).startswith("aten::"):
        name = getattr(target, "__name__", None)
        return str(name) if name else None
    packet = getattr(target, "overloadpacket", None)
    if packet is not None and str(getattr(packet, "_qualified_op_name", "")).startswith("aten::"):
        name = getattr(packet, "__name__", None)
        return str(name) if name else None
    return None


def _as_int_pair(val: Any, default: int = 0) -> tuple[int, int]:
    if isinstance(val, (tuple, list)):
        if len(val) >= 2:
            return int(val[0]), int(val[1])
        if len(val) == 1:
            return int(val[0]), int(val[0])
    if isinstance(val, int) and not isinstance(val, bool):
        return int(val), int(val)
    return default, default


def _lift_site_to_egraph(
    gm: fx.GraphModule,
    site: ChoiceSiteSpec,
    base_weights: Mapping[str, torch.Tensor],
    *,
    modules: Mapping[str, nn.Module] | None = None,
) -> _LiftedSite:
    eg = make_egraph()
    baseline_enodes: dict[int, ENode] = {}
    opaque_fx_nodes: dict[str, fx.Node] = {}
    node_set = set(site.nodes)
    if modules is None:
        modules = dict(gm.named_modules())

    # Identify boundary inputs (excluding get_attr weight nodes, which become w_ref).
    boundary_in_nodes: list[fx.Node] = []
    seen_in: set[fx.Node] = set()
    for node in site.nodes:
        for src in node.all_input_nodes:
            if src not in node_set and src not in seen_in:
                seen_in.add(src)
                boundary_in_nodes.append(src)

    act_inputs = tuple(n for n in boundary_in_nodes if n.op != "get_attr")
    fx_to_cid: dict[fx.Node, int] = {}
    weight_names: list[str] = []

    def _record_weight(w_name: str, tensor: torch.Tensor) -> int:
        if w_name not in weight_names:
            weight_names.append(w_name)
        meta = ClassMeta(
            shape=tuple(int(d) for d in tensor.shape),
            dtype=tensor.dtype,
            is_const=True,
        )
        return _add_enode(eg, ENode("w_ref", (), (w_name,)), meta, baseline_enodes)

    for src in boundary_in_nodes:
        shape, dtype = _node_shape_dtype(src)
        if src.op == "get_attr":
            target = str(src.target)
            if target in base_weights:
                fx_to_cid[src] = _record_weight(target, base_weights[target])
                continue
        meta = ClassMeta(shape=shape, dtype=dtype, is_const=False)
        fx_to_cid[src] = _add_enode(eg, ENode("leaf", (), (src.name,)), meta, baseline_enodes)

    def _lift_arg(arg: Any) -> int | None:
        if isinstance(arg, fx.Node):
            return fx_to_cid.get(arg)
        if isinstance(arg, (int, float)) and not isinstance(arg, bool):
            return _add_enode(
                eg,
                ENode("scalar", (), (float(arg),)),
                ClassMeta(shape=(), dtype=torch.float32, is_const=True, scalar_val=float(arg)),
                baseline_enodes,
            )
        return None

    def _lift_unary(op_name: str, arg: Any, out_meta: ClassMeta) -> int | None:
        x_cid = _lift_arg(arg)
        return _add_enode(eg, ENode(op_name, (x_cid,)), out_meta, baseline_enodes) if x_cid is not None else None

    def _lift_binary(op_name: str, arg0: Any, arg1: Any, out_meta: ClassMeta) -> int | None:
        a_cid = _lift_arg(arg0)
        b_cid = _lift_arg(arg1)
        if a_cid is None or b_cid is None:
            return None
        return _add_enode(eg, ENode(op_name, (a_cid, b_cid)), out_meta, baseline_enodes)

    unary_module_ops: tuple[tuple[type[nn.Module], str], ...] = (
        (nn.ReLU, "relu"),
        (nn.GELU, "gelu"),
        (nn.SiLU, "silu"),
        (nn.Hardswish, "hardswish"),
        (nn.Hardsigmoid, "hardsigmoid"),
        (nn.Sigmoid, "sigmoid"),
        (nn.Tanh, "tanh"),
    )
    binary_func_ops: dict[Any, str] = {
        torch.matmul: "matmul",
        torch.mm: "matmul",
        torch.bmm: "matmul",
        operator.matmul: "matmul",
        operator.add: "add",
        torch.add: "add",
        operator.sub: "sub",
        torch.sub: "sub",
        operator.mul: "mul",
        torch.mul: "mul",
        operator.truediv: "div",
        torch.div: "div",
        operator.pow: "pow",
        torch.pow: "pow",
    }
    unary_func_ops: dict[Any, str] = {
        F.relu: "relu",
        torch.relu: "relu",
        F.gelu: "gelu",
        F.silu: "silu",
        F.hardswish: "hardswish",
        F.hardsigmoid: "hardsigmoid",
        torch.sigmoid: "sigmoid",
        F.sigmoid: "sigmoid",
        torch.tanh: "tanh",
        torch.erf: "erf",
        torch.special.erf: "erf",
        torch.sqrt: "sqrt",
        torch.rsqrt: "rsqrt",
        torch.exp: "exp",
        torch.log: "log",
        operator.neg: "neg",
        torch.neg: "neg",
    }
    aten_binary_ops: dict[str, str] = {
        "matmul": "matmul",
        "mm": "matmul",
        "bmm": "matmul",
        "add": "add",
        "sub": "sub",
        "mul": "mul",
        "div": "div",
        "pow": "pow",
    }
    aten_unary_ops: dict[str, str] = {
        "relu": "relu",
        "gelu": "gelu",
        "silu": "silu",
        "hardswish": "hardswish",
        "hardsigmoid": "hardsigmoid",
        "sigmoid": "sigmoid",
        "tanh": "tanh",
        "erf": "erf",
        "sqrt": "sqrt",
        "rsqrt": "rsqrt",
        "exp": "exp",
        "log": "log",
        "neg": "neg",
    }
    tuple_norm_nodes: set[fx.Node] = set()

    for node in site.nodes:
        shape, dtype = _node_shape_dtype(node)
        out_meta = ClassMeta(shape=shape, dtype=dtype, is_const=False)
        cid: int | None = None

        if node.op == "get_attr":
            target_str = str(node.target)
            if target_str in base_weights:
                fx_to_cid[node] = _record_weight(target_str, base_weights[target_str])
                continue

        if node.op == "call_module":
            mod = modules.get(str(node.target))
            if type(mod) is nn.Linear or (
                isinstance(mod, nn.Linear)
                and type(mod).__module__.startswith("timm.")
            ):
                x_cid = _lift_arg(node.args[0])
                w_name = f"{node.target}.weight"
                if x_cid is not None and w_name in base_weights:
                    w_cid = _record_weight(w_name, base_weights[w_name])
                    b_name = f"{node.target}.bias"
                    if mod.bias is not None and b_name in base_weights:
                        b_cid = _record_weight(b_name, base_weights[b_name])
                        cid = _add_enode(eg, ENode("linear", (x_cid, w_cid, b_cid)), out_meta, baseline_enodes)
                    else:
                        cid = _add_enode(eg, ENode("linear", (x_cid, w_cid)), out_meta, baseline_enodes)
            elif type(mod) in (nn.Conv1d, nn.Conv2d):
                x_cid = _lift_arg(node.args[0])
                w_name = f"{node.target}.weight"
                if x_cid is not None and w_name in base_weights:
                    w_cid = _record_weight(w_name, base_weights[w_name])
                    c_args: list[int] = [x_cid, w_cid]
                    b_name = f"{node.target}.bias"
                    if mod.bias is not None and b_name in base_weights:
                        c_args.append(_record_weight(b_name, base_weights[b_name]))
                    if isinstance(mod, nn.Conv1d):
                        c_op = "conv1d"
                        c_attrs: tuple[Any, ...] = (
                            int(mod.stride[0]),
                            int(mod.padding[0]) if isinstance(mod.padding, tuple) else 0,
                            int(mod.dilation[0]),
                            int(mod.groups),
                        )
                    else:
                        c_op = "conv2d"
                        c_attrs = (
                            int(mod.stride[0]),
                            int(mod.stride[1]),
                            int(mod.padding[0]) if isinstance(mod.padding, tuple) else 0,
                            int(mod.padding[1]) if isinstance(mod.padding, tuple) else 0,
                            int(mod.dilation[0]),
                            int(mod.dilation[1]),
                            int(mod.groups),
                        )
                    cid = _add_enode(eg, ENode(c_op, tuple(c_args), c_attrs), out_meta, baseline_enodes)
            elif type(mod) is nn.ConvTranspose2d:
                x_cid = _lift_arg(node.args[0])
                w_name = f"{node.target}.weight"
                if x_cid is not None and w_name in base_weights:
                    w_cid = _record_weight(w_name, base_weights[w_name])
                    ct_args: list[int] = [x_cid, w_cid]
                    b_name = f"{node.target}.bias"
                    if mod.bias is not None and b_name in base_weights:
                        ct_args.append(_record_weight(b_name, base_weights[b_name]))
                    ct_attrs = (
                        int(mod.stride[0]),
                        int(mod.stride[1]),
                        int(mod.padding[0]),
                        int(mod.padding[1]),
                        int(mod.output_padding[0]),
                        int(mod.output_padding[1]),
                        int(mod.groups),
                        int(mod.dilation[0]),
                        int(mod.dilation[1]),
                    )
                    cid = _add_enode(eg, ENode("conv_transpose2d", tuple(ct_args), ct_attrs), out_meta, baseline_enodes)
            elif type(mod) in (nn.BatchNorm1d, nn.BatchNorm2d) or (
                isinstance(mod, nn.BatchNorm2d) and hasattr(mod, "act")
            ):
                x_cid = _lift_arg(node.args[0])
                rm_name = f"{node.target}.running_mean"
                rv_name = f"{node.target}.running_var"
                if x_cid is not None and rm_name in base_weights and rv_name in base_weights:
                    bn_args = [x_cid]
                    w_name = f"{node.target}.weight"
                    b_name = f"{node.target}.bias"
                    has_w = mod.weight is not None and w_name in base_weights
                    has_b = mod.bias is not None and b_name in base_weights
                    if has_w:
                        bn_args.append(_record_weight(w_name, base_weights[w_name]))
                    if has_b:
                        bn_args.append(_record_weight(b_name, base_weights[b_name]))
                    bn_args.append(_record_weight(rm_name, base_weights[rm_name]))
                    bn_args.append(_record_weight(rv_name, base_weights[rv_name]))
                    bn_attrs = (
                        float(mod.momentum if mod.momentum is not None else 0.1),
                        float(mod.eps),
                        1,
                        int(has_w),
                        int(has_b),
                        1,
                        1,
                    )
                    bn_cid = _add_enode(eg, ENode("batch_norm", tuple(bn_args), bn_attrs), out_meta, baseline_enodes)
                    act_mod = getattr(mod, "act", None)
                    drop_mod = getattr(mod, "drop", None)
                    if act_mod is None or isinstance(act_mod, nn.Identity):
                        if drop_mod is None or isinstance(drop_mod, nn.Identity):
                            cid = bn_cid
                    elif drop_mod is None or isinstance(drop_mod, nn.Identity):
                        for cls_type, op_name in unary_module_ops:
                            if isinstance(act_mod, cls_type):
                                cid = _add_enode(eg, ENode(op_name, (bn_cid,)), out_meta, baseline_enodes)
                                break
            elif type(mod) is nn.GroupNorm:
                x_cid = _lift_arg(node.args[0])
                if x_cid is not None:
                    gn_args = [x_cid]
                    w_name = f"{node.target}.weight"
                    b_name = f"{node.target}.bias"
                    if mod.weight is not None and w_name in base_weights:
                        gn_args.append(_record_weight(w_name, base_weights[w_name]))
                    if mod.bias is not None and b_name in base_weights:
                        gn_args.append(_record_weight(b_name, base_weights[b_name]))
                    gn_attrs = (int(mod.num_groups), float(mod.eps))
                    cid = _add_enode(eg, ENode("group_norm", tuple(gn_args), gn_attrs), out_meta, baseline_enodes)
            elif isinstance(mod, (nn.Identity, nn.Dropout)):
                x_cid = _lift_arg(node.args[0]) if node.args else None
                if x_cid is not None:
                    fx_to_cid[node] = x_cid
                    continue
            elif type(mod) is nn.LayerNorm and not _is_nchw_layernorm(mod, node.args[0] if node.args else None):
                x_cid = _lift_arg(node.args[0])
                if x_cid is not None:
                    ln_args = [x_cid]
                    w_name = f"{node.target}.weight"
                    b_name = f"{node.target}.bias"
                    if mod.weight is not None and w_name in base_weights:
                        ln_args.append(_record_weight(w_name, base_weights[w_name]))
                    if mod.bias is not None and b_name in base_weights:
                        ln_args.append(_record_weight(b_name, base_weights[b_name]))
                    ln_attrs = (tuple(int(d) for d in mod.normalized_shape), float(mod.eps), 1)
                    cid = _add_enode(eg, ENode("layer_norm", tuple(ln_args), ln_attrs), out_meta, baseline_enodes)
            elif getattr(nn, "RMSNorm", None) is not None and type(mod) is nn.RMSNorm:
                x_cid = _lift_arg(node.args[0])
                if x_cid is not None:
                    rms_args = [x_cid]
                    w_name = f"{node.target}.weight"
                    if mod.weight is not None and w_name in base_weights:
                        rms_args.append(_record_weight(w_name, base_weights[w_name]))
                    rms_eps = float(mod.eps) if mod.eps is not None else 1e-6
                    rms_attrs = (tuple(int(d) for d in mod.normalized_shape), rms_eps)
                    cid = _add_enode(eg, ENode("rms_norm", tuple(rms_args), rms_attrs), out_meta, baseline_enodes)
            elif mod is not None:
                for cls_type, op_name in unary_module_ops:
                    if isinstance(mod, cls_type):
                        cid = _lift_unary(op_name, node.args[0], out_meta)
                        break

        elif node.op == "call_method":
            method = str(node.target)
            x_cid = _lift_arg(node.args[0]) if node.args else None
            if x_cid is not None:
                if method == "contiguous" and len(node.args) == 1 and not node.kwargs:
                    cid = _add_enode(eg, ENode("contiguous", (x_cid,)), out_meta, baseline_enodes)
                elif method == "clone" and len(node.args) == 1 and not node.kwargs:
                    cid = _add_enode(eg, ENode("clone", (x_cid,)), out_meta, baseline_enodes)
                elif method == "detach" and len(node.args) == 1 and not node.kwargs:
                    cid = _add_enode(eg, ENode("detach", (x_cid,)), out_meta, baseline_enodes)
                elif method == "transpose" and len(node.args) == 3 and isinstance(node.args[1], int) and isinstance(node.args[2], int):
                    cid = _add_enode(
                        eg,
                        ENode("transpose", (x_cid,), (int(node.args[1]), int(node.args[2]))),
                        out_meta,
                        baseline_enodes,
                    )
                elif method == "permute" and len(node.args) >= 2:
                    dims_arg = node.args[1] if len(node.args) == 2 and isinstance(node.args[1], (tuple, list)) else node.args[1:]
                    if all(isinstance(d, int) for d in dims_arg):
                        cid = _add_enode(
                            eg,
                            ENode("permute", (x_cid,), (tuple(int(d) for d in dims_arg),)),
                            out_meta,
                            baseline_enodes,
                        )
                elif method in ("reshape", "view") and len(node.args) >= 2:
                    sh_arg = node.args[1] if len(node.args) == 2 and isinstance(node.args[1], (tuple, list)) else node.args[1:]
                    if all(isinstance(d, int) and not isinstance(d, bool) for d in sh_arg):
                        cid = _add_enode(
                            eg,
                            ENode("reshape", (x_cid,), (tuple(int(d) for d in sh_arg),)),
                            out_meta,
                            baseline_enodes,
                        )

        elif node.op == "call_function":
            target = node.target
            aname = _aten_op_name(target)
            if aname == "_assert_tensor_metadata":
                continue
            if (
                target is operator.getitem
                and len(node.args) == 2
                and node.args[1] == 0
                and isinstance(node.args[0], fx.Node)
                and node.args[0] in tuple_norm_nodes
                and node.args[0] in fx_to_cid
            ):
                fx_to_cid[node] = fx_to_cid[node.args[0]]
                continue
            if aname == "dropout":
                is_train = bool(node.args[2]) if len(node.args) >= 3 else bool(node.kwargs.get("train", False))
                p_val = float(node.args[1]) if len(node.args) >= 2 and isinstance(node.args[1], (int, float)) else 0.0
                if not is_train or p_val == 0.0:
                    x_cid = _lift_arg(node.args[0]) if node.args else None
                    if x_cid is not None:
                        fx_to_cid[node] = x_cid
                        continue
            if aname in aten_binary_ops and len(node.args) >= 2:
                cid = _lift_binary(aten_binary_ops[aname], node.args[0], node.args[1], out_meta)
            elif aname in aten_unary_ops and node.args:
                cid = _lift_unary(aten_unary_ops[aname], node.args[0], out_meta)
            elif aname == "linear" and len(node.args) >= 2:
                x_cid = _lift_arg(node.args[0])
                w_cid = _lift_arg(node.args[1])
                if x_cid is not None and w_cid is not None:
                    b_cid = _lift_arg(node.args[2]) if len(node.args) >= 3 and node.args[2] is not None else None
                    lin_args = (x_cid, w_cid, b_cid) if b_cid is not None else (x_cid, w_cid)
                    cid = _add_enode(eg, ENode("linear", lin_args), out_meta, baseline_enodes)
            elif aname == "addmm" and len(node.args) >= 3:
                beta = node.kwargs.get("beta", 1)
                alpha = node.kwargs.get("alpha", 1)
                if beta == 1 and alpha == 1:
                    b_cid = _lift_arg(node.args[0])
                    x_cid = _lift_arg(node.args[1])
                    w_cid = _lift_arg(node.args[2])
                    if b_cid is not None and x_cid is not None and w_cid is not None:
                        mm_cid = _add_enode(eg, ENode("matmul", (x_cid, w_cid)), out_meta, baseline_enodes)
                        cid = _add_enode(eg, ENode("add", (mm_cid, b_cid)), out_meta, baseline_enodes)
            elif aname == "conv2d" and len(node.args) >= 2:
                x_cid = _lift_arg(node.args[0])
                w_cid = _lift_arg(node.args[1])
                if x_cid is not None and w_cid is not None:
                    c_args = [x_cid, w_cid]
                    if len(node.args) >= 3 and node.args[2] is not None:
                        b_cid = _lift_arg(node.args[2])
                        if b_cid is not None:
                            c_args.append(b_cid)
                    sh, sw = _as_int_pair(node.args[3] if len(node.args) >= 4 else 1, 1)
                    ph, pw = _as_int_pair(node.args[4] if len(node.args) >= 5 else 0, 0)
                    dh, dw = _as_int_pair(node.args[5] if len(node.args) >= 6 else 1, 1)
                    grp = int(node.args[6]) if len(node.args) >= 7 else 1
                    cid = _add_enode(eg, ENode("conv2d", tuple(c_args), (sh, sw, ph, pw, dh, dw, grp)), out_meta, baseline_enodes)
            elif aname == "conv1d" and len(node.args) >= 2:
                x_cid = _lift_arg(node.args[0])
                w_cid = _lift_arg(node.args[1])
                if x_cid is not None and w_cid is not None:
                    c_args = [x_cid, w_cid]
                    if len(node.args) >= 3 and node.args[2] is not None:
                        b_cid = _lift_arg(node.args[2])
                        if b_cid is not None:
                            c_args.append(b_cid)
                    st = _as_int_pair(node.args[3] if len(node.args) >= 4 else 1, 1)[0]
                    pad = _as_int_pair(node.args[4] if len(node.args) >= 5 else 0, 0)[0]
                    dil = _as_int_pair(node.args[5] if len(node.args) >= 6 else 1, 1)[0]
                    grp = int(node.args[6]) if len(node.args) >= 7 else 1
                    cid = _add_enode(eg, ENode("conv1d", tuple(c_args), (st, pad, dil, grp)), out_meta, baseline_enodes)
            elif aname in ("layer_norm", "native_layer_norm") and len(node.args) >= 2:
                x_cid = _lift_arg(node.args[0])
                ns_arg = node.args[1]
                if x_cid is not None and isinstance(ns_arg, (tuple, list)) and all(isinstance(d, int) for d in ns_arg):
                    ln_args = [x_cid]
                    if len(node.args) >= 3 and node.args[2] is not None:
                        w_cid = _lift_arg(node.args[2])
                        if w_cid is not None:
                            ln_args.append(w_cid)
                    if len(node.args) >= 4 and node.args[3] is not None:
                        b_cid = _lift_arg(node.args[3])
                        if b_cid is not None:
                            ln_args.append(b_cid)
                    eps_idx = 4 if len(node.args) >= 5 else -1
                    eps_val = float(node.args[eps_idx]) if eps_idx >= 0 and isinstance(node.args[eps_idx], (int, float)) else 1e-5
                    cid = _add_enode(
                        eg,
                        ENode("layer_norm", tuple(ln_args), (tuple(int(d) for d in ns_arg), eps_val, 1)),
                        out_meta,
                        baseline_enodes,
                    )
                    if aname == "native_layer_norm":
                        tuple_norm_nodes.add(node)
            elif aname == "rms_norm" and len(node.args) >= 2:
                x_cid = _lift_arg(node.args[0])
                ns_arg = node.args[1]
                if x_cid is not None and isinstance(ns_arg, (tuple, list)) and all(isinstance(d, int) for d in ns_arg):
                    rms_args = [x_cid]
                    if len(node.args) >= 3 and node.args[2] is not None:
                        w_cid = _lift_arg(node.args[2])
                        if w_cid is not None:
                            rms_args.append(w_cid)
                    eps_val = float(node.args[3]) if len(node.args) >= 4 and isinstance(node.args[3], (int, float)) else 1e-6
                    cid = _add_enode(
                        eg,
                        ENode("rms_norm", tuple(rms_args), (tuple(int(d) for d in ns_arg), eps_val)),
                        out_meta,
                        baseline_enodes,
                    )
            elif aname == "scaled_dot_product_attention" and len(node.args) >= 3:
                q_cid = _lift_arg(node.args[0])
                k_cid = _lift_arg(node.args[1])
                v_cid = _lift_arg(node.args[2])
                if q_cid is not None and k_cid is not None and v_cid is not None:
                    mask_arg = node.args[3] if len(node.args) >= 4 else node.kwargs.get("attn_mask")
                    is_causal = bool(node.args[5]) if len(node.args) >= 6 else bool(node.kwargs.get("is_causal", False))
                    scale_val = node.args[6] if len(node.args) >= 7 else node.kwargs.get("scale", None)
                    sdpa_args_a: tuple[int, ...] = (q_cid, k_cid, v_cid)
                    if mask_arg is not None:
                        m_cid = _lift_arg(mask_arg)
                        if m_cid is not None:
                            sdpa_args_a = (q_cid, k_cid, v_cid, m_cid)
                    sdpa_attrs_a = (is_causal, float(scale_val) if isinstance(scale_val, (int, float)) else None)
                    cid = _add_enode(eg, ENode("sdpa", sdpa_args_a, sdpa_attrs_a), out_meta, baseline_enodes)
            elif aname == "transpose" and len(node.args) == 3 and isinstance(node.args[1], int) and isinstance(node.args[2], int):
                x_cid = _lift_arg(node.args[0])
                if x_cid is not None:
                    cid = _add_enode(eg, ENode("transpose", (x_cid,), (int(node.args[1]), int(node.args[2]))), out_meta, baseline_enodes)
            elif aname == "t" and len(node.args) == 1:
                x_cid = _lift_arg(node.args[0])
                if x_cid is not None:
                    cid = _add_enode(eg, ENode("transpose", (x_cid,), (0, 1)), out_meta, baseline_enodes)
            elif aname == "permute" and len(node.args) == 2 and isinstance(node.args[1], (tuple, list)) and all(isinstance(d, int) for d in node.args[1]):
                x_cid = _lift_arg(node.args[0])
                if x_cid is not None:
                    cid = _add_enode(eg, ENode("permute", (x_cid,), (tuple(int(d) for d in node.args[1]),)), out_meta, baseline_enodes)
            elif aname in ("view", "reshape") and len(node.args) == 2 and isinstance(node.args[1], (tuple, list)) and all(isinstance(d, int) and not isinstance(d, bool) for d in node.args[1]):
                x_cid = _lift_arg(node.args[0])
                if x_cid is not None:
                    cid = _add_enode(eg, ENode("reshape", (x_cid,), (tuple(int(d) for d in node.args[1]),)), out_meta, baseline_enodes)
            elif aname in ("contiguous", "clone", "detach") and len(node.args) >= 1:
                x_cid = _lift_arg(node.args[0])
                if x_cid is not None:
                    cid = _add_enode(eg, ENode(aname, (x_cid,)), out_meta, baseline_enodes)
            elif aname == "squeeze" and len(node.args) == 2 and isinstance(node.args[1], int):
                x_cid = _lift_arg(node.args[0])
                if x_cid is not None:
                    cid = _add_enode(eg, ENode("squeeze", (x_cid,), (int(node.args[1]),)), out_meta, baseline_enodes)
            elif aname == "unsqueeze" and len(node.args) == 2 and isinstance(node.args[1], int):
                x_cid = _lift_arg(node.args[0])
                if x_cid is not None:
                    cid = _add_enode(eg, ENode("unsqueeze", (x_cid,), (int(node.args[1]),)), out_meta, baseline_enodes)
            elif aname == "cat" and len(node.args) >= 1 and isinstance(node.args[0], (list, tuple)):
                tensors_arg = node.args[0]
                dim_arg = node.args[1] if len(node.args) >= 2 else 0
                if isinstance(dim_arg, int):
                    ndim = len(shape) if shape is not None else 0
                    norm_dim = dim_arg + ndim if dim_arg < 0 and ndim > 0 else dim_arg
                    item_cids = [_lift_arg(t) for t in tensors_arg]
                    if all(c is not None for c in item_cids) and len(item_cids) >= 2:
                        cur = item_cids[0]
                        assert cur is not None
                        for nxt in item_cids[1:]:
                            assert nxt is not None
                            cur = _add_enode(eg, ENode("cat", (cur, nxt), (int(norm_dim),)), out_meta, baseline_enodes)
                        cid = cur
            elif aname == "slice" and len(node.args) >= 4:
                x_cid = _lift_arg(node.args[0])
                dim_s, start_s, end_s = node.args[1], node.args[2], node.args[3]
                step_s = node.args[4] if len(node.args) >= 5 else 1
                if (
                    x_cid is not None
                    and isinstance(dim_s, int)
                    and isinstance(start_s, int)
                    and isinstance(end_s, int)
                    and step_s == 1
                ):
                    src_shape, _ = _node_shape_dtype(node.args[0]) if isinstance(node.args[0], fx.Node) else (None, None)
                    if src_shape is not None and len(src_shape) > 0:
                        nd = len(src_shape)
                        d_norm = dim_s + nd if dim_s < 0 else dim_s
                        if 0 <= d_norm < nd and isinstance(src_shape[d_norm], int):
                            dim_len = int(src_shape[d_norm])
                            s_norm = start_s + dim_len if start_s < 0 else start_s
                            e_norm = end_s + dim_len if end_s < 0 else end_s
                            s_norm = max(0, min(s_norm, dim_len))
                            e_norm = max(s_norm, min(e_norm, dim_len))
                            cid = _add_enode(
                                eg,
                                ENode("slice", (x_cid,), (d_norm, s_norm, e_norm, False)),
                                out_meta,
                                baseline_enodes,
                            )
            elif aname == "expand" and len(node.args) >= 2 and isinstance(node.args[1], (tuple, list)) and all(isinstance(d, int) and not isinstance(d, bool) for d in node.args[1]):
                x_cid = _lift_arg(node.args[0])
                if x_cid is not None:
                    cid = _add_enode(eg, ENode("expand", (x_cid,), (tuple(int(d) for d in node.args[1]),)), out_meta, baseline_enodes)
            elif target in binary_func_ops:
                cid = _lift_binary(binary_func_ops[target], node.args[0], node.args[1], out_meta)
            elif target in unary_func_ops:
                cid = _lift_unary(unary_func_ops[target], node.args[0], out_meta)
            elif target is F.linear:
                x_arg = node.args[0] if len(node.args) > 0 else node.kwargs.get("input")
                w_arg = node.args[1] if len(node.args) > 1 else node.kwargs.get("weight")
                x_cid = _lift_arg(x_arg) if x_arg is not None else None
                w_cid = _lift_arg(w_arg) if w_arg is not None else None
                if x_cid is not None and w_cid is not None:
                    bias_arg = node.args[2] if len(node.args) > 2 else node.kwargs.get("bias")
                    b_cid = _lift_arg(bias_arg) if bias_arg is not None else None
                    lin_args = (x_cid, w_cid, b_cid) if b_cid is not None else (x_cid, w_cid)
                    cid = _add_enode(eg, ENode("linear", lin_args), out_meta, baseline_enodes)
            elif target is torch.transpose and len(node.args) == 3 and isinstance(node.args[1], int) and isinstance(node.args[2], int):
                x_cid = _lift_arg(node.args[0])
                if x_cid is not None:
                    cid = _add_enode(
                        eg,
                        ENode("transpose", (x_cid,), (int(node.args[1]), int(node.args[2]))),
                        out_meta,
                        baseline_enodes,
                    )
            elif target is torch.permute and len(node.args) == 2 and isinstance(node.args[1], (tuple, list)) and all(isinstance(d, int) for d in node.args[1]):
                x_cid = _lift_arg(node.args[0])
                if x_cid is not None:
                    cid = _add_enode(
                        eg,
                        ENode("permute", (x_cid,), (tuple(int(d) for d in node.args[1]),)),
                        out_meta,
                        baseline_enodes,
                    )
            elif target is torch.reshape and len(node.args) == 2 and isinstance(node.args[1], (tuple, list)) and all(isinstance(d, int) and not isinstance(d, bool) for d in node.args[1]):
                x_cid = _lift_arg(node.args[0])
                if x_cid is not None:
                    cid = _add_enode(
                        eg,
                        ENode("reshape", (x_cid,), (tuple(int(d) for d in node.args[1]),)),
                        out_meta,
                        baseline_enodes,
                    )
            elif target is F.scaled_dot_product_attention and len(node.args) >= 3:
                q_cid = _lift_arg(node.args[0])
                k_cid = _lift_arg(node.args[1])
                v_cid = _lift_arg(node.args[2])
                if q_cid is not None and k_cid is not None and v_cid is not None:
                    is_causal = bool(node.kwargs.get("is_causal", False))
                    scale_val = node.kwargs.get("scale", None)
                    sdpa_args: tuple[int, ...] = (q_cid, k_cid, v_cid)
                    if "attn_mask" in node.kwargs and node.kwargs["attn_mask"] is not None:
                        m_cid = _lift_arg(node.kwargs["attn_mask"])
                        if m_cid is not None:
                            sdpa_args = (q_cid, k_cid, v_cid, m_cid)
                    sdpa_attrs = (is_causal, float(scale_val) if isinstance(scale_val, (int, float)) else None)
                    cid = _add_enode(eg, ENode("sdpa", sdpa_args, sdpa_attrs), out_meta, baseline_enodes)
            elif target is torch.cat:
                tensors_arg = node.args[0] if node.args else node.kwargs.get("tensors", ())
                dim_arg = node.args[1] if len(node.args) > 1 else node.kwargs.get("dim", 0)
                if isinstance(tensors_arg, (list, tuple)) and isinstance(dim_arg, int):
                    ndim = len(shape) if shape is not None else 0
                    norm_dim = dim_arg + ndim if dim_arg < 0 and ndim > 0 else dim_arg
                    item_cids = [_lift_arg(t) for t in tensors_arg]
                    if all(c is not None for c in item_cids) and len(item_cids) >= 2:
                        cur = item_cids[0]
                        assert cur is not None
                        for nxt in item_cids[1:]:
                            assert nxt is not None
                            cur = _add_enode(eg, ENode("cat", (cur, nxt), (int(norm_dim),)), out_meta, baseline_enodes)
                        cid = cur

        if cid is None:
            child_cids = tuple(
                c for c in (_lift_arg(a) for a in node.all_input_nodes) if c is not None
            )
            opaque_fx_nodes[node.name] = node
            cid = _add_enode(eg, ENode("opaque_fx", child_cids, (node.name,)), out_meta, baseline_enodes)

        fx_to_cid[node] = cid

    sink_cids: list[int] = []
    for out_name in site.output_names:
        for node in site.nodes:
            if node.name == out_name and node in fx_to_cid:
                sink_cids.append(eg.find(fx_to_cid[node]))
                break

    return _LiftedSite(
        eg=eg,
        sink_cids=sink_cids,
        baseline_enodes=baseline_enodes,
        act_inputs=act_inputs,
        weight_names=weight_names,
        opaque_fx_nodes=opaque_fx_nodes,
        modules=modules,
    )


def _compute_island_node_costs(
    island: Island,
    eg: Any,
    cost_model: RooflineCostModel,
) -> list[CostVec5]:
    costs: list[CostVec5] = []
    for node in island.nodes:
        meta = eg.classes[island.class_ids[node.owner]].meta
        shape = meta.shape if meta.shape is not None else ()
        numel = _numel_from_shape(shape, bindings={}) or 1
        dbytes = _dtype_bytes(meta.dtype)
        act_bytes = float(numel * dbytes)
        op = node.enode.op

        if op in _ZERO_LAUNCH_OPS or op in _SYMBOLIC_WEIGHT_RECIPE_OPS:
            costs.append((0.0, act_bytes * 0.1 if op == "w_ref" else 0.0, 0.0, 0.0, 0.0))
        elif op == "slice":
            # View / split on a fused output: no compute flops or separate heavy launch.
            costs.append((0.0, act_bytes * 0.25, 0.0, 0.0, 0.0))
        elif op in _LAYOUT_COPY_OPS or op == "layout":
            if node.refs and all(
                bool(eg.classes[island.class_ids[c]].meta.is_const) for c in node.refs
            ):
                costs.append((0.0, 0.0, 0.0, 0.0, 0.0))
            else:
                costs.append((0.0, act_bytes * 2.0, 1.0, 1.0, act_bytes))
        elif op in ("flatten", "unsqueeze", "squeeze", "unflatten"):
            costs.append((0.0, act_bytes * 0.15, 0.0, 0.0, 0.0))
        elif op == "cat":
            costs.append((0.0, act_bytes * 2.0, 1.0, 0.0, act_bytes))
        elif op == "gelu":
            # Exact Erf GELU frequently induces an FP32 cast barrier on TensorRT 10.
            costs.append((float(numel), act_bytes * 2.0, 1.0, 1.0, act_bytes))
        elif op == "gelu_tanh":
            # Pure FP16-safe Tanh GELU has slightly higher FLOPs but zero cast barrier.
            costs.append((float(numel * 2), act_bytes * 2.0, 1.0, 0.0, act_bytes))
        elif op in ("matmul", "conv2d"):
            child_shapes = [
                eg.classes[island.class_ids[c]].meta.shape or ()
                for c in node.refs
            ]
            op_launches = 1.0
            layout_copies = 0.0
            if op == "matmul" and len(child_shapes) >= 2:
                flops = float(cost_model.matmul_flops(child_shapes[0], child_shapes[1]))
            elif op == "conv2d" and len(child_shapes) >= 2 and len(child_shapes[1]) == 4:
                w_out, w_cin, kh, kw = child_shapes[1]
                if all(isinstance(d, int) and d > 0 for d in (w_cin, kh, kw)):
                    flops = float(2 * numel * int(w_cin) * int(kh) * int(kw))
                else:
                    flops = float(numel * 16)
                if len(node.enode.attrs) >= 7:
                    groups = int(node.enode.attrs[6])
                    if (
                        groups >= 16
                        and isinstance(w_out, int)
                        and isinstance(w_cin, int)
                        and w_cin == 1
                        and w_out > groups
                        and w_out % groups == 0
                        and (w_out // groups) <= 8
                    ):
                        # Mirror cost.rs: TRT 10 decomposes M>1 grouped depthwise convs
                        # into G separate FP32 NCHW g1 kernel launches.
                        op_launches = float(groups)
                        layout_copies = 1.0
            else:
                flops = float(numel * 16)
            costs.append((flops, act_bytes * 2.0, op_launches, layout_copies, act_bytes))
        else:
            costs.append((float(numel), act_bytes * 2.0, 1.0, 0.0, act_bytes))
    return costs


def _build_baseline_selection(
    island: Island,
    baseline_enodes: Mapping[int, ENode],
) -> list[int | None]:
    # Build closure from island.roots following baseline_enodes.
    chosen: dict[int, int] = {}
    stack = list(island.roots)
    visited: set[int] = set()
    while stack:
        c_idx = stack.pop()
        if c_idx in visited:
            continue
        visited.add(c_idx)
        orig_cid = island.class_ids[c_idx]
        target_enode = baseline_enodes.get(orig_cid)
        picked_node_idx: int | None = None
        for n_idx in island.nodes_of[c_idx]:
            if target_enode is not None and island.nodes[n_idx].enode == target_enode:
                picked_node_idx = n_idx
                break
        if picked_node_idx is None and island.nodes_of[c_idx]:
            picked_node_idx = island.nodes_of[c_idx][0]
        if picked_node_idx is None:
            continue
        chosen[c_idx] = picked_node_idx
        for child_idx in island.nodes[picked_node_idx].refs:
            if child_idx not in visited:
                stack.append(child_idx)

    return [chosen.get(i) for i in range(island.num_classes)]


def _tuple_element_specs(node: fx.Node) -> list[tuple[tuple[int, ...], torch.dtype] | None] | None:
    """Return per-element (shape, dtype) if ``node`` produces a tuple/list containing tensors."""
    val = node.meta.get("val")
    if isinstance(val, (tuple, list)) and val and any(isinstance(v, torch.Tensor) for v in val):
        return [
            (tuple(int(d) if isinstance(d, int) else 1 for d in v.shape), v.dtype)
            if isinstance(v, torch.Tensor)
            else None
            for v in val
        ]
    tm = node.meta.get("tensor_meta")
    if isinstance(tm, (tuple, list)) and tm and any(hasattr(v, "shape") and hasattr(v, "dtype") for v in tm):
        return [
            (tuple(int(d) if isinstance(d, int) else 1 for d in v.shape), v.dtype)
            if hasattr(v, "shape") and hasattr(v, "dtype")
            else None
            for v in tm
        ]
    return None


def _call_half_precision_linear(
    x: torch.Tensor,
    qweight: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    orig_dtype = x.dtype
    x_q = x.to(dtype=qweight.dtype).float()
    w_f = qweight.float()
    b_f = bias.float() if bias is not None else None
    out = F.linear(x_q, w_f, b_f)
    return out.to(dtype=qweight.dtype).to(dtype=orig_dtype)


def _call_half_precision_conv2d(
    x: torch.Tensor,
    qweight: torch.Tensor,
    bias: torch.Tensor | None,
    stride: Any,
    padding: Any,
    dilation: Any,
    groups: int,
) -> torch.Tensor:
    orig_dtype = x.dtype
    x_q = x.to(dtype=qweight.dtype).float()
    w_f = qweight.float()
    b_f = bias.float() if bias is not None else None
    out = F.conv2d(x_q, w_f, b_f, stride=stride, padding=padding, dilation=dilation, groups=groups)
    return out.to(dtype=qweight.dtype).to(dtype=orig_dtype)


def _call_int8_weight_only_linear(
    x: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    w_deq = qweight.to(dtype=x.dtype) * scales.to(dtype=x.dtype)
    b_f = bias.to(dtype=x.dtype) if bias is not None else None
    return F.linear(x, w_deq, b_f)


def _call_static_int8_qdq_linear(
    x: torch.Tensor,
    qweight: torch.Tensor,
    w_scales: torch.Tensor,
    w_zero_points: torch.Tensor,
    bias: torch.Tensor | None,
    out_scale: torch.Tensor,
    out_zp: torch.Tensor,
    act_scale: float,
    act_zp: int,
    act_qmin: int,
    act_qmax: int,
) -> torch.Tensor:
    orig_dtype = x.dtype
    xq = torch.fake_quantize_per_tensor_affine(
        x.float(), float(act_scale), int(act_zp), act_qmin, act_qmax
    )
    w_float = qweight.float() * w_scales.unsqueeze(1)
    wq = torch.fake_quantize_per_channel_affine(
        w_float, w_scales, w_zero_points, 0, -128, 127
    )
    b_f = bias.float() if bias is not None else None
    out = F.linear(xq, wq, b_f)
    out = torch.fake_quantize_per_tensor_affine(
        out, out_scale, out_zp, act_qmin, act_qmax
    )
    return out.to(dtype=orig_dtype)


def _call_static_int8_qdq_conv2d(
    x: torch.Tensor,
    qweight: torch.Tensor,
    w_scales: torch.Tensor,
    w_zero_points: torch.Tensor,
    bias: torch.Tensor | None,
    out_scale: torch.Tensor,
    out_zp: torch.Tensor,
    act_scale: float,
    act_zp: int,
    act_qmin: int,
    act_qmax: int,
    stride: Any,
    padding: Any,
    dilation: Any,
    groups: int,
) -> torch.Tensor:
    orig_dtype = x.dtype
    xq = torch.fake_quantize_per_tensor_affine(
        x.float(), float(act_scale), int(act_zp), act_qmin, act_qmax
    )
    w_float = qweight.float() * w_scales.view(-1, 1, 1, 1)
    wq = torch.fake_quantize_per_channel_affine(
        w_float, w_scales, w_zero_points, 0, -128, 127
    )
    b_f = bias.float() if bias is not None else None
    out = F.conv2d(xq, wq, b_f, stride=stride, padding=padding, dilation=dilation, groups=groups)
    out = torch.fake_quantize_per_tensor_affine(
        out, out_scale, out_zp, act_qmin, act_qmax
    )
    return out.to(dtype=orig_dtype)


def _call_multihead_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    in_proj_weight: torch.Tensor | None,
    in_proj_bias: torch.Tensor | None,
    q_proj_weight: torch.Tensor | None,
    k_proj_weight: torch.Tensor | None,
    v_proj_weight: torch.Tensor | None,
    bias_k: torch.Tensor | None,
    bias_v: torch.Tensor | None,
    out_proj_weight: torch.Tensor,
    out_proj_bias: torch.Tensor | None,
    *,
    embed_dim: int,
    num_heads: int,
    dropout_p: float,
    add_zero_attn: bool,
    batch_first: bool,
    use_separate_proj_weight: bool,
    need_weights: bool = True,
    average_attn_weights: bool = True,
    attn_mask: torch.Tensor | None = None,
    key_padding_mask: torch.Tensor | None = None,
    is_causal: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    is_batched = query.dim() == 3
    if batch_first and is_batched:
        query = query.transpose(1, 0)
        key = key.transpose(1, 0)
        value = value.transpose(1, 0)
    attn_output, attn_weights = F.multi_head_attention_forward(
        query,
        key,
        value,
        embed_dim,
        num_heads,
        in_proj_weight,
        in_proj_bias,
        bias_k,
        bias_v,
        add_zero_attn,
        dropout_p,
        out_proj_weight,
        out_proj_bias,
        training=False,
        key_padding_mask=key_padding_mask,
        need_weights=need_weights,
        attn_mask=attn_mask,
        use_separate_proj_weight=use_separate_proj_weight,
        q_proj_weight=q_proj_weight,
        k_proj_weight=k_proj_weight,
        v_proj_weight=v_proj_weight,
        average_attn_weights=average_attn_weights,
        is_causal=is_causal,
    )
    if batch_first and is_batched:
        attn_output = attn_output.transpose(1, 0)
    return attn_output, attn_weights


def _is_nchw_layernorm(mod: nn.LayerNorm, x_arg: Any) -> bool:
    cls_name = type(mod).__name__.lower()
    if cls_name == "layernorm2d":
        return True
    if type(mod) is nn.LayerNorm:
        return False
    x_tm = x_arg.meta.get("tensor_meta") if isinstance(x_arg, fx.Node) else None
    x_shape = (
        tuple(int(d) for d in x_tm.shape)
        if x_tm is not None and hasattr(x_tm, "shape")
        else ()
    )
    return (
        len(x_shape) == 4
        and len(mod.normalized_shape) == 1
        and int(mod.normalized_shape[0]) == x_shape[1]
        and (x_shape[3] != x_shape[1] or "2d" in cls_name or "channel" in cls_name)
    )


def _extract_baseline_fx_subgraph(
    gm: fx.GraphModule,
    site: ChoiceSiteSpec,
    act_inputs: Sequence[fx.Node],
    base_weights: Mapping[str, torch.Tensor],
    *,
    modules: Mapping[str, nn.Module] | None = None,
) -> tuple[fx.GraphModule, list[str], list[torch.Tensor], list[torch.Tensor]]:
    """Build a stateless FX GraphModule for the baseline ``site.nodes``."""
    sub_graph = fx.Graph()
    sub_root = nn.Module()
    env: dict[fx.Node, Any] = {}
    act_examples: list[torch.Tensor] = []
    weight_names: list[str] = []
    weight_placeholders: dict[str, fx.Node] = {}
    weight_examples: list[torch.Tensor] = []
    if modules is None:
        modules = dict(gm.named_modules())

    for idx, act_node in enumerate(act_inputs):
        tuple_specs = _tuple_element_specs(act_node)
        if tuple_specs is not None:
            phs: list[fx.Node | None] = []
            for elem_idx, elem_spec in enumerate(tuple_specs):
                if elem_spec is None:
                    phs.append(None)
                else:
                    elem_shape, elem_dtype = elem_spec
                    ph = sub_graph.placeholder(f"act_{idx}_{elem_idx}")
                    phs.append(ph)
                    act_examples.append(torch.zeros(elem_shape, dtype=elem_dtype))
            env[act_node] = tuple(phs)
        else:
            shape, dtype = _node_shape_dtype(act_node)
            ph = sub_graph.placeholder(f"act_{idx}")
            env[act_node] = ph
            resolved_shape = tuple(int(d) if isinstance(d, int) else 1 for d in (shape or (1,)))
            act_examples.append(torch.zeros(resolved_shape, dtype=dtype or torch.float32))

    def _get_weight_ph(w_name: str) -> fx.Node:
        if w_name in weight_placeholders:
            return weight_placeholders[w_name]
        w_idx = len(weight_names)
        weight_names.append(w_name)
        ph = sub_graph.placeholder(f"w_{w_idx}")
        weight_placeholders[w_name] = ph
        t = base_weights[w_name]
        if not t.is_floating_point() and not t.is_meta:
            weight_examples.append(t.detach().cpu())
        else:
            weight_examples.append(torch.zeros(tuple(t.shape), dtype=t.dtype))
        return ph

    def _opt_weight_ph(w_name: str, attr_val: Any) -> fx.Node | None:
        if attr_val is None or w_name not in base_weights:
            return None
        return _get_weight_ph(w_name)

    for node in site.nodes:
        if node.op == "get_attr":
            target_str = str(node.target)
            if target_str in base_weights:
                env[node] = _get_weight_ph(target_str)
                continue
            attr_val = resolve_attr(gm, target_str)
            if isinstance(attr_val, fx.GraphModule):
                sub_root.add_module(target_str.replace(".", "_"), copy.deepcopy(attr_val))
                env[node] = sub_graph.get_attr(target_str.replace(".", "_"))
                continue
        for src in node.all_input_nodes:
            if src not in env and src.op == "get_attr":
                target = str(src.target)
                if target in base_weights:
                    env[src] = _get_weight_ph(target)
                else:
                    attr_val = resolve_attr(gm, target)
                    if isinstance(attr_val, fx.GraphModule):
                        safe_target = target.replace(".", "_")
                        sub_root.add_module(safe_target, copy.deepcopy(attr_val))
                        env[src] = sub_graph.get_attr(safe_target)

        if node.op == "call_module":
            mod = modules[str(node.target)]
            if type(mod) is nn.Linear or (
                isinstance(mod, nn.Linear)
                and type(mod).__module__.startswith("timm.")
            ):
                x_fx = env[node.args[0]]  # type: ignore[index]
                w_fx = _get_weight_ph(f"{node.target}.weight")
                b_fx = _opt_weight_ph(f"{node.target}.bias", mod.bias)
                env[node] = sub_graph.call_function(F.linear, (x_fx, w_fx, b_fx))
            elif isinstance(mod, nn.ReLU):
                env[node] = sub_graph.call_function(F.relu, (env[node.args[0]],))  # type: ignore[index]
            elif isinstance(mod, nn.GELU):
                env[node] = sub_graph.call_function(F.gelu, (env[node.args[0]],), {"approximate": mod.approximate})  # type: ignore[index]
            elif isinstance(mod, nn.SiLU):
                env[node] = sub_graph.call_function(F.silu, (env[node.args[0]],))  # type: ignore[index]
            elif isinstance(mod, nn.Sigmoid):
                env[node] = sub_graph.call_function(torch.sigmoid, (env[node.args[0]],))  # type: ignore[index]
            elif isinstance(mod, nn.Tanh):
                env[node] = sub_graph.call_function(torch.tanh, (env[node.args[0]],))  # type: ignore[index]
            elif isinstance(mod, nn.Hardswish):
                env[node] = sub_graph.call_function(F.hardswish, (env[node.args[0]],))  # type: ignore[index]
            elif isinstance(mod, nn.LeakyReLU):
                env[node] = sub_graph.call_function(F.leaky_relu, (env[node.args[0]], mod.negative_slope))  # type: ignore[index]
            elif isinstance(mod, (nn.Dropout, nn.Identity)):
                env[node] = env[node.args[0]]  # type: ignore[index]
            elif isinstance(mod, nn.Flatten):
                env[node] = sub_graph.call_function(torch.flatten, (env[node.args[0]], mod.start_dim, mod.end_dim))  # type: ignore[index]
            elif isinstance(mod, nn.AdaptiveAvgPool2d):
                env[node] = sub_graph.call_function(F.adaptive_avg_pool2d, (env[node.args[0]], mod.output_size))  # type: ignore[index]
            elif isinstance(mod, nn.AvgPool2d):
                env[node] = sub_graph.call_function(
                    F.avg_pool2d,
                    (env[node.args[0]], mod.kernel_size, mod.stride, mod.padding, mod.ceil_mode, mod.count_include_pad, mod.divisor_override),  # type: ignore[index]
                )
            elif isinstance(mod, nn.MaxPool2d):
                env[node] = sub_graph.call_function(
                    F.max_pool2d,
                    (env[node.args[0]], mod.kernel_size, mod.stride, mod.padding, mod.dilation, mod.ceil_mode, mod.return_indices),  # type: ignore[index]
                )
            elif isinstance(mod, nn.Conv1d):
                x_fx = env[node.args[0]]  # type: ignore[index]
                w_fx = _get_weight_ph(f"{node.target}.weight")
                b_fx = _opt_weight_ph(f"{node.target}.bias", mod.bias)
                env[node] = sub_graph.call_function(
                    F.conv1d,
                    (x_fx, w_fx, b_fx),
                    {"stride": mod.stride, "padding": mod.padding, "dilation": mod.dilation, "groups": mod.groups},
                )
            elif isinstance(mod, nn.Conv2d):
                x_fx = env[node.args[0]]  # type: ignore[index]
                w_fx = _get_weight_ph(f"{node.target}.weight")
                b_fx = _opt_weight_ph(f"{node.target}.bias", mod.bias)
                env[node] = sub_graph.call_function(
                    F.conv2d,
                    (x_fx, w_fx, b_fx),
                    {"stride": mod.stride, "padding": mod.padding, "dilation": mod.dilation, "groups": mod.groups},
                )
            elif isinstance(mod, nn.Conv3d):
                x_fx = env[node.args[0]]  # type: ignore[index]
                w_fx = _get_weight_ph(f"{node.target}.weight")
                b_fx = _opt_weight_ph(f"{node.target}.bias", mod.bias)
                env[node] = sub_graph.call_function(
                    F.conv3d,
                    (x_fx, w_fx, b_fx),
                    {"stride": mod.stride, "padding": mod.padding, "dilation": mod.dilation, "groups": mod.groups},
                )
            elif isinstance(mod, nn.ConvTranspose1d):
                x_fx = env[node.args[0]]  # type: ignore[index]
                w_fx = _get_weight_ph(f"{node.target}.weight")
                b_fx = _opt_weight_ph(f"{node.target}.bias", mod.bias)
                env[node] = sub_graph.call_function(
                    F.conv_transpose1d,
                    (x_fx, w_fx, b_fx),
                    {
                        "stride": mod.stride,
                        "padding": mod.padding,
                        "output_padding": mod.output_padding,
                        "groups": mod.groups,
                        "dilation": mod.dilation,
                    },
                )
            elif type(mod) is nn.ConvTranspose2d:
                x_fx = env[node.args[0]]  # type: ignore[index]
                w_fx = _get_weight_ph(f"{node.target}.weight")
                b_fx = _opt_weight_ph(f"{node.target}.bias", mod.bias)
                env[node] = sub_graph.call_function(
                    F.conv_transpose2d,
                    (x_fx, w_fx, b_fx),
                    {
                        "stride": mod.stride,
                        "padding": mod.padding,
                        "output_padding": mod.output_padding,
                        "groups": mod.groups,
                        "dilation": mod.dilation,
                    },
                )
            elif isinstance(mod, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
                x_fx = env[node.args[0]]  # type: ignore[index]
                w_fx = _opt_weight_ph(f"{node.target}.weight", mod.weight)
                b_fx = _opt_weight_ph(f"{node.target}.bias", mod.bias)
                rm_fx = _get_weight_ph(f"{node.target}.running_mean")
                rv_fx = _get_weight_ph(f"{node.target}.running_var")
                bn_fx = sub_graph.call_function(
                    F.batch_norm,
                    (x_fx, rm_fx, rv_fx, w_fx, b_fx),
                    {"training": False, "momentum": mod.momentum, "eps": mod.eps},
                )
                act = getattr(mod, "act", None)
                if type(mod) in (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d) or isinstance(
                    act, nn.Identity
                ):
                    env[node] = bn_fx
                elif (
                    isinstance(act, nn.Module)
                    and not list(act.parameters())
                    and not list(act.buffers())
                ):
                    safe_act = f"{str(node.target).replace('.', '_')}_act"
                    sub_root.add_module(safe_act, copy.deepcopy(act))
                    env[node] = sub_graph.call_module(safe_act, (bn_fx,))
                else:
                    raise ValueError(
                        f"Unsupported BatchNorm subclass in baseline subgraph: {type(mod).__name__}"
                    )
            elif isinstance(mod, nn.GroupNorm):
                x_fx = env[node.args[0]]  # type: ignore[index]
                w_fx = _opt_weight_ph(f"{node.target}.weight", mod.weight)
                b_fx = _opt_weight_ph(f"{node.target}.bias", mod.bias)
                env[node] = sub_graph.call_function(
                    F.group_norm,
                    (x_fx, mod.num_groups, w_fx, b_fx, mod.eps),
                )
            elif isinstance(mod, nn.LayerNorm):
                x_arg = node.args[0]
                x_fx = env[x_arg]  # type: ignore[index]
                w_fx = _opt_weight_ph(f"{node.target}.weight", mod.weight)
                b_fx = _opt_weight_ph(f"{node.target}.bias", mod.bias)
                if _is_nchw_layernorm(mod, x_arg):
                    nhwc = sub_graph.call_function(torch.permute, (x_fx, (0, 2, 3, 1)))
                    ln = sub_graph.call_function(
                        F.layer_norm,
                        (nhwc, mod.normalized_shape, w_fx, b_fx, mod.eps),
                    )
                    env[node] = sub_graph.call_function(torch.permute, (ln, (0, 3, 1, 2)))
                else:
                    env[node] = sub_graph.call_function(
                        F.layer_norm,
                        (x_fx, mod.normalized_shape, w_fx, b_fx, mod.eps),
                    )
            elif hasattr(nn, "RMSNorm") and isinstance(mod, nn.RMSNorm):
                x_fx = env[node.args[0]]  # type: ignore[index]
                w_fx = _opt_weight_ph(f"{node.target}.weight", mod.weight)
                env[node] = sub_graph.call_function(
                    F.rms_norm,
                    (x_fx, mod.normalized_shape, w_fx, mod.eps),
                )
            elif isinstance(mod, nn.MultiheadAttention):
                q_fx = env[node.args[0]]  # type: ignore[index]
                k_fx = env[node.args[1]] if len(node.args) > 1 else env[node.kwargs["key"]]  # type: ignore[index]
                v_fx = env[node.args[2]] if len(node.args) > 2 else env[node.kwargs["value"]]  # type: ignore[index]
                in_w = _opt_weight_ph(f"{node.target}.in_proj_weight", mod.in_proj_weight)
                in_b = _opt_weight_ph(f"{node.target}.in_proj_bias", mod.in_proj_bias)
                qw = _opt_weight_ph(f"{node.target}.q_proj_weight", mod.q_proj_weight)
                kw = _opt_weight_ph(f"{node.target}.k_proj_weight", mod.k_proj_weight)
                vw = _opt_weight_ph(f"{node.target}.v_proj_weight", mod.v_proj_weight)
                bk = _opt_weight_ph(f"{node.target}.bias_k", mod.bias_k)
                bv = _opt_weight_ph(f"{node.target}.bias_v", mod.bias_v)
                ow = _get_weight_ph(f"{node.target}.out_proj.weight")
                ob = _opt_weight_ph(f"{node.target}.out_proj.bias", mod.out_proj.bias)
                mha_kw: dict[str, Any] = {
                    "embed_dim": mod.embed_dim,
                    "num_heads": mod.num_heads,
                    "dropout_p": 0.0,
                    "add_zero_attn": mod.add_zero_attn,
                    "batch_first": mod.batch_first,
                    "use_separate_proj_weight": not mod._qkv_same_embed_dim,
                }
                for opt_k in ("need_weights", "average_attn_weights", "is_causal"):
                    if opt_k in node.kwargs:
                        mha_kw[opt_k] = node.kwargs[opt_k]
                if "attn_mask" in node.kwargs and node.kwargs["attn_mask"] is not None:
                    am = node.kwargs["attn_mask"]
                    mha_kw["attn_mask"] = env[am] if isinstance(am, fx.Node) else am
                if "key_padding_mask" in node.kwargs and node.kwargs["key_padding_mask"] is not None:
                    kpm = node.kwargs["key_padding_mask"]
                    mha_kw["key_padding_mask"] = env[kpm] if isinstance(kpm, fx.Node) else kpm
                env[node] = sub_graph.call_function(
                    _call_multihead_attention,
                    (q_fx, k_fx, v_fx, in_w, in_b, qw, kw, vw, bk, bv, ow, ob),
                    mha_kw,
                )
            elif isinstance(mod, HalfPrecisionLinear):
                x_fx = env[node.args[0]]  # type: ignore[index]
                qw_fx = _get_weight_ph(f"{node.target}.qweight")
                b_fx = _opt_weight_ph(f"{node.target}.bias", mod.bias)
                env[node] = sub_graph.call_function(_call_half_precision_linear, (x_fx, qw_fx, b_fx))
            elif isinstance(mod, HalfPrecisionConv2d):
                x_fx = env[node.args[0]]  # type: ignore[index]
                qw_fx = _get_weight_ph(f"{node.target}.qweight")
                b_fx = _opt_weight_ph(f"{node.target}.bias", mod.bias)
                env[node] = sub_graph.call_function(
                    _call_half_precision_conv2d,
                    (x_fx, qw_fx, b_fx, mod.stride, mod.padding, mod.dilation, int(mod.groups)),
                )
            elif isinstance(mod, INT8WeightOnlyLinear):
                x_fx = env[node.args[0]]  # type: ignore[index]
                qw_fx = _get_weight_ph(f"{node.target}.qweight")
                sc_fx = _get_weight_ph(f"{node.target}.scales")
                b_fx = _opt_weight_ph(f"{node.target}.bias", mod.bias)
                env[node] = sub_graph.call_function(_call_int8_weight_only_linear, (x_fx, qw_fx, sc_fx, b_fx))
            elif isinstance(mod, LowRankLinear):
                x_fx = env[node.args[0]]  # type: ignore[index]
                wd_fx = _get_weight_ph(f"{node.target}.proj_down.weight")
                wu_fx = _get_weight_ph(f"{node.target}.proj_up.weight")
                bu_fx = _opt_weight_ph(f"{node.target}.proj_up.bias", mod.proj_up.bias)
                h_fx = sub_graph.call_function(F.linear, (x_fx, wd_fx, None))
                env[node] = sub_graph.call_function(F.linear, (h_fx, wu_fx, bu_fx))
            elif isinstance(mod, StaticINT8QDQLinear):
                x_fx = env[node.args[0]]  # type: ignore[index]
                qw_fx = _get_weight_ph(f"{node.target}.qweight")
                ws_fx = _get_weight_ph(f"{node.target}.w_scales")
                wzp_fx = _get_weight_ph(f"{node.target}.w_zero_points")
                b_fx = _opt_weight_ph(f"{node.target}.bias", mod.bias)
                os_fx = _get_weight_ph(f"{node.target}.out_scale")
                oz_fx = _get_weight_ph(f"{node.target}.out_zp")
                env[node] = sub_graph.call_function(
                    _call_static_int8_qdq_linear,
                    (
                        x_fx,
                        qw_fx,
                        ws_fx,
                        wzp_fx,
                        b_fx,
                        os_fx,
                        oz_fx,
                        float(mod.act_scale),
                        int(mod.act_zp),
                        int(mod.act_qmin),
                        int(mod.act_qmax),
                    ),
                )
            elif isinstance(mod, StaticINT8QDQConv2d):
                x_fx = env[node.args[0]]  # type: ignore[index]
                qw_fx = _get_weight_ph(f"{node.target}.qweight")
                ws_fx = _get_weight_ph(f"{node.target}.w_scales")
                wzp_fx = _get_weight_ph(f"{node.target}.w_zero_points")
                b_fx = _opt_weight_ph(f"{node.target}.bias", mod.bias)
                os_fx = _get_weight_ph(f"{node.target}.out_scale")
                oz_fx = _get_weight_ph(f"{node.target}.out_zp")
                env[node] = sub_graph.call_function(
                    _call_static_int8_qdq_conv2d,
                    (
                        x_fx,
                        qw_fx,
                        ws_fx,
                        wzp_fx,
                        b_fx,
                        os_fx,
                        oz_fx,
                        float(mod.act_scale),
                        int(mod.act_zp),
                        int(mod.act_qmin),
                        int(mod.act_qmax),
                        mod.stride,
                        mod.padding,
                        mod.dilation,
                        int(mod.groups),
                    ),
                )
            elif not list(mod.parameters()) and not list(mod.buffers()):
                safe_name = str(node.target).replace(".", "_")
                sub_root.add_module(safe_name, copy.deepcopy(mod))
                args_fx = fx.graph.map_arg(node.args, lambda n: env[n])
                kwargs_fx = fx.graph.map_arg(node.kwargs, lambda n: env[n])
                env[node] = sub_graph.call_module(safe_name, args_fx, kwargs_fx)
            else:
                raise ValueError(f"Unsupported module type in baseline subgraph: {type(mod).__name__}")
        elif node.op == "call_function" and node.target is operator.getitem and isinstance(node.args[0], fx.Node) and isinstance(env.get(node.args[0]), tuple):
            env[node] = env[node.args[0]][int(node.args[1])]  # type: ignore[arg-type]
        elif (
            node.op == "call_function"
            and node.target is F.scaled_dot_product_attention
        ):
            raw_args = list(node.args)
            new_kw = dict(node.kwargs)
            # Strip trailing optional positional attn_mask=None (and literal is_causal)
            # so PyTorch 2.14 dynamo export does not materialize them as graph inputs.
            if len(raw_args) >= 6:
                ic_pos = raw_args[5]
                if isinstance(ic_pos, fx.Node):
                    ic_val = ic_pos.meta.get("val", ic_pos.meta.get("markat_scalar", False))
                    new_kw["is_causal"] = bool(ic_val) if isinstance(ic_val, (bool, int)) else False
                else:
                    new_kw["is_causal"] = bool(ic_pos)
                raw_args = raw_args[:5]
            if len(raw_args) >= 4:
                am_pos = raw_args[3]
                am_is_none = am_pos is None or (
                    isinstance(am_pos, fx.Node)
                    and (
                        ("val" in am_pos.meta and am_pos.meta["val"] is None)
                        or (
                            am_pos.op == "placeholder"
                            and am_pos.meta.get("markat_shape") is None
                        )
                    )
                )
                if am_is_none:
                    raw_args = raw_args[:3]
            args_fx = fx.graph.map_arg(tuple(raw_args), lambda n: env[n])
            ic_arg = new_kw.get("is_causal")
            if isinstance(ic_arg, fx.Node):
                ic_val = ic_arg.meta.get("val", ic_arg.meta.get("markat_scalar", False))
                new_kw["is_causal"] = bool(ic_val) if isinstance(ic_val, (bool, int)) else False
            elif ic_arg is None:
                new_kw["is_causal"] = False
            am_arg = new_kw.get("attn_mask")
            if isinstance(am_arg, fx.Node) and "val" in am_arg.meta and am_arg.meta["val"] is None:
                new_kw.pop("attn_mask", None)
            elif isinstance(am_arg, fx.Node) and am_arg.op == "placeholder" and am_arg.meta.get("markat_shape") is None:
                new_kw.pop("attn_mask", None)
            elif am_arg is None and "attn_mask" in new_kw:
                new_kw.pop("attn_mask", None)
            kwargs_fx = fx.graph.map_arg(new_kw, lambda n: env[n])
            env[node] = sub_graph.call_function(node.target, args_fx, kwargs_fx)
        else:
            env[node] = sub_graph.node_copy(node, lambda n: env[n])

    out_vals: list[fx.Node] = []
    for out_name in site.output_names:
        for n in site.nodes:
            if n.name == out_name:
                val = env[n]
                if isinstance(val, tuple):
                    out_vals.extend(val)
                else:
                    out_vals.append(val)
                break
    sub_graph.output(out_vals[0] if len(out_vals) == 1 else tuple(out_vals))
    sub_gm = fx.GraphModule(sub_root, sub_graph)
    sub_gm.eval()
    return sub_gm, weight_names, act_examples, weight_examples


def _is_pure_weight_expr(
    c_idx: int,
    selection: Sequence[int | None],
    island: Island,
) -> bool:
    n_idx = selection[c_idx]
    if n_idx is None:
        return False
    enode = island.nodes[n_idx].enode
    if enode.op == "w_ref":
        return True
    if enode.op == "w_bias_shift" and len(island.nodes[n_idx].refs) == 2:
        r0, r1 = island.nodes[n_idx].refs
        n0 = selection[r0]
        if n0 is not None and island.nodes[n0].enode.op == "scalar" and float(island.nodes[n0].enode.attrs[0]) == 0.0:
            return _is_pure_weight_expr(r1, selection, island)
    if enode.op in _SYMBOLIC_WEIGHT_RECIPE_OPS:
        return all(_is_pure_weight_expr(ch, selection, island) for ch in island.nodes[n_idx].refs)
    if enode.op == "cat" and island.nodes[n_idx].refs:
        return all(_is_pure_weight_expr(ch, selection, island) for ch in island.nodes[n_idx].refs)
    if enode.op in ("add", "sub", "mul", "div") and len(island.nodes[n_idx].refs) == 2:
        return all(_is_pure_weight_expr(ch, selection, island) for ch in island.nodes[n_idx].refs)
    if enode.op == "neg" and len(island.nodes[n_idx].refs) == 1:
        return _is_pure_weight_expr(island.nodes[n_idx].refs[0], selection, island)
    return False


def _materialize_candidate_fx(
    cand: ParetoCandidate,
    island: Island,
    eg: Any,
    act_inputs: Sequence[fx.Node],
    output_count: int,
    base_weights: Mapping[str, torch.Tensor],
    recipe_table: dict[str, WeightRecipe],
    group_key: str,
    cand_idx: int,
    opaque_fx_nodes: Mapping[str, fx.Node] | None = None,
    modules: Mapping[str, nn.Module] | None = None,
) -> tuple[fx.GraphModule, list[str], list[torch.Tensor], list[torch.Tensor]]:
    """Materialize a non-baseline :class:`ParetoCandidate` into a stateless FX GraphModule."""
    sub_graph = fx.Graph()
    act_map: dict[str, fx.Node] = {}
    act_examples: list[torch.Tensor] = []
    for idx, act_node in enumerate(act_inputs):
        shape, dtype = _node_shape_dtype(act_node)
        ph = sub_graph.placeholder(f"act_{idx}")
        act_map[act_node.name] = ph
        resolved_shape = tuple(int(d) if isinstance(d, int) else 1 for d in (shape or (1,)))
        act_examples.append(torch.zeros(resolved_shape, dtype=dtype or torch.float32))

    weight_names: list[str] = []
    weight_placeholders: dict[str, fx.Node] = {}
    weight_examples: list[torch.Tensor] = []
    derived_counter = 0

    def _get_weight_ph(w_name: str, shape: tuple[Any, ...] | None, dtype: torch.dtype | None) -> fx.Node:
        if w_name in weight_placeholders:
            return weight_placeholders[w_name]
        w_idx = len(weight_names)
        weight_names.append(w_name)
        ph = sub_graph.placeholder(f"w_{w_idx}")
        weight_placeholders[w_name] = ph
        if w_name in base_weights:
            t = base_weights[w_name]
            if not t.is_floating_point() and not t.is_meta:
                weight_examples.append(t.detach().cpu())
            else:
                weight_examples.append(torch.zeros(tuple(t.shape), dtype=t.dtype))
        else:
            resolved_shape = tuple(int(d) if isinstance(d, int) else 1 for d in (shape or (1,)))
            weight_examples.append(torch.zeros(resolved_shape, dtype=dtype or torch.float32))
        return ph

    def _emit_weight_recipe(c_idx: int) -> str:
        nonlocal derived_counter
        n_idx = cand.selection[c_idx]
        assert n_idx is not None
        enode = island.nodes[n_idx].enode
        if enode.op == "w_ref":
            return str(enode.attrs[0])
        refs_r = island.nodes[n_idx].refs
        if enode.op == "w_bias_shift" and len(refs_r) == 2:
            n0 = cand.selection[refs_r[0]]
            if n0 is not None and island.nodes[n0].enode.op == "scalar" and float(island.nodes[n0].enode.attrs[0]) == 0.0:
                return _emit_weight_recipe(refs_r[1])
        child_names = tuple(_emit_weight_recipe(ch) for ch in island.nodes[n_idx].refs)
        op_name = (
            "w_cat"
            if enode.op == "cat"
            else f"w_{enode.op}"
            if enode.op in ("add", "sub", "mul", "div", "neg")
            else enode.op
        )
        params: dict[str, Any] = {}
        if op_name == "w_cat" and enode.attrs:
            params["axis"] = int(enode.attrs[0])
        elif op_name == "w_reshape" and enode.attrs:
            params["shape"] = [int(d) for d in enode.attrs[0]]
        elif op_name == "w_transpose" and enode.attrs:
            params["perm"] = [int(d) for d in enode.attrs[0]]
        elif op_name in ("w_svd_u", "w_svd_v") and enode.attrs:
            params["rank"] = int(enode.attrs[0])
        elif op_name == "w_fold_bn" and enode.attrs:
            params["eps"] = float(enode.attrs[0])
            if len(enode.attrs) > 1 and isinstance(enode.attrs[1], int) and not isinstance(enode.attrs[1], bool):
                params["channel_axis"] = int(enode.attrs[1])
        elif op_name == "w_dw_slice" and len(enode.attrs) >= 2:
            params["m_idx"] = int(enode.attrs[0])
            params["mult"] = int(enode.attrs[1])
        elif op_name == "w_conv_add_identity" and enode.attrs:
            params["groups"] = int(enode.attrs[0])

        recipe = WeightRecipe(op=op_name, inputs=child_names, params=params)
        target_name = f"__ponnx_w_{group_key}_c{cand_idx}_{derived_counter}"
        derived_counter += 1
        recipe_table[target_name] = recipe
        return target_name

    emitted: dict[int, Any] = {}

    def _emit(c_idx: int) -> Any:
        if c_idx in emitted:
            return emitted[c_idx]
        n_idx = cand.selection[c_idx]
        if n_idx is None:
            raise ValueError(f"Unselected e-class {c_idx} in candidate {cand_idx}")
        enode = island.nodes[n_idx].enode
        meta = eg.classes[island.class_ids[c_idx]].meta

        if _is_pure_weight_expr(c_idx, cand.selection, island):
            w_name = _emit_weight_recipe(c_idx)
            res = _get_weight_ph(w_name, meta.shape, meta.dtype)
            emitted[c_idx] = res
            return res

        op = enode.op
        refs = island.nodes[n_idx].refs
        if op == "leaf":
            leaf_name = str(enode.attrs[0])
            if leaf_name not in act_map:
                raise ValueError(f"Unknown leaf {leaf_name!r} in candidate {cand_idx}")
            res = act_map[leaf_name]
        elif op == "scalar":
            res = float(enode.attrs[0])
        elif op == "matmul":
            res = sub_graph.call_function(torch.matmul, (_emit(refs[0]), _emit(refs[1])))
        elif op == "add":
            res = sub_graph.call_function(operator.add, (_emit(refs[0]), _emit(refs[1])))
        elif op == "sub":
            res = sub_graph.call_function(operator.sub, (_emit(refs[0]), _emit(refs[1])))
        elif op == "mul":
            res = sub_graph.call_function(operator.mul, (_emit(refs[0]), _emit(refs[1])))
        elif op == "div":
            res = sub_graph.call_function(operator.truediv, (_emit(refs[0]), _emit(refs[1])))
        elif op == "pow":
            res = sub_graph.call_function(torch.pow, (_emit(refs[0]), _emit(refs[1])))
        elif op == "sqrt":
            res = sub_graph.call_function(torch.sqrt, (_emit(refs[0]),))
        elif op == "rsqrt":
            res = sub_graph.call_function(torch.rsqrt, (_emit(refs[0]),))
        elif op == "exp":
            res = sub_graph.call_function(torch.exp, (_emit(refs[0]),))
        elif op == "log":
            res = sub_graph.call_function(torch.log, (_emit(refs[0]),))
        elif op == "relu":
            res = sub_graph.call_function(F.relu, (_emit(refs[0]),))
        elif op == "gelu":
            res = sub_graph.call_function(F.gelu, (_emit(refs[0]),))
        elif op == "gelu_tanh":
            x_v = _emit(refs[0])
            x2 = sub_graph.call_function(operator.mul, (x_v, x_v))
            x3 = sub_graph.call_function(operator.mul, (x2, x_v))
            cx3 = sub_graph.call_function(operator.mul, (x3, 0.044715))
            inner = sub_graph.call_function(operator.add, (x_v, cx3))
            scaled = sub_graph.call_function(operator.mul, (inner, 0.7978845608028654))
            th = sub_graph.call_function(torch.tanh, (scaled,))
            one_p = sub_graph.call_function(operator.add, (th, 1.0))
            half_x = sub_graph.call_function(operator.mul, (x_v, 0.5))
            res = sub_graph.call_function(operator.mul, (half_x, one_p))
        elif op == "silu":
            res = sub_graph.call_function(F.silu, (_emit(refs[0]),))
        elif op == "hardswish":
            res = sub_graph.call_function(F.hardswish, (_emit(refs[0]),))
        elif op == "hardsigmoid":
            res = sub_graph.call_function(F.hardsigmoid, (_emit(refs[0]),))
        elif op == "sigmoid":
            res = sub_graph.call_function(torch.sigmoid, (_emit(refs[0]),))
        elif op == "tanh":
            res = sub_graph.call_function(torch.tanh, (_emit(refs[0]),))
        elif op == "erf":
            res = sub_graph.call_function(torch.erf, (_emit(refs[0]),))
        elif op == "neg":
            res = sub_graph.call_function(operator.neg, (_emit(refs[0]),))
        elif op in ("contiguous", "clone", "detach"):
            res = _emit(refs[0])
        elif op == "linear":
            x_v = _emit(refs[0])
            w_v = _emit(refs[1])
            b_v = _emit(refs[2]) if len(refs) >= 3 else None
            res = sub_graph.call_function(F.linear, (x_v, w_v, b_v))
        elif op == "conv1d":
            x_v = _emit(refs[0])
            w_v = _emit(refs[1])
            b_v = _emit(refs[2]) if len(refs) >= 3 else None
            st, pad, dil, grp = (int(enode.attrs[i]) for i in range(4))
            res = sub_graph.call_function(F.conv1d, (x_v, w_v, b_v, st, pad, dil, grp))
        elif op == "conv2d":
            x_v = _emit(refs[0])
            w_v = _emit(refs[1])
            b_v = _emit(refs[2]) if len(refs) >= 3 else None
            sh, sw, ph, pw, dh, dw, grp = (int(enode.attrs[i]) for i in range(7))
            res = sub_graph.call_function(
                F.conv2d,
                (x_v, w_v, b_v, (sh, sw), (ph, pw), (dh, dw), grp),
            )
        elif op == "conv_transpose2d":
            x_v = _emit(refs[0])
            w_v = _emit(refs[1])
            b_v = _emit(refs[2]) if len(refs) >= 3 else None
            sh, sw, ph, pw, oph, opw, grp, dh, dw = (int(enode.attrs[i]) for i in range(9))
            res = sub_graph.call_function(
                F.conv_transpose2d,
                (x_v, w_v, b_v, (sh, sw), (ph, pw), (oph, opw), grp, (dh, dw)),
            )
        elif op == "batch_norm":
            mom, eps, _, has_w, has_b, _, _ = enode.attrs
            x_v = _emit(refs[0])
            pos = 1
            w_v = _emit(refs[pos]) if has_w else None
            if has_w:
                pos += 1
            b_v = _emit(refs[pos]) if has_b else None
            if has_b:
                pos += 1
            rm_v = _emit(refs[pos])
            rv_v = _emit(refs[pos + 1])
            res = sub_graph.call_function(
                F.batch_norm,
                (x_v, rm_v, rv_v, w_v, b_v),
                {"training": False, "momentum": float(mom), "eps": float(eps)},
            )
        elif op == "layer_norm":
            x_v = _emit(refs[0])
            w_v = _emit(refs[1]) if len(refs) >= 2 else None
            b_v = _emit(refs[2]) if len(refs) >= 3 else None
            norm_shape, eps = tuple(int(d) for d in enode.attrs[0]), float(enode.attrs[1])
            res = sub_graph.call_function(F.layer_norm, (x_v, norm_shape, w_v, b_v, eps))
        elif op == "rms_norm":
            x_v = _emit(refs[0])
            w_v = _emit(refs[1]) if len(refs) >= 2 else None
            norm_shape, eps = tuple(int(d) for d in enode.attrs[0]), float(enode.attrs[1])
            res = sub_graph.call_function(F.rms_norm, (x_v, norm_shape, w_v, eps))
        elif op == "group_norm":
            x_v = _emit(refs[0])
            num_groups, eps = int(enode.attrs[0]), float(enode.attrs[1])
            w_v = _emit(refs[1]) if len(refs) >= 2 else None
            b_v = _emit(refs[2]) if len(refs) >= 3 else None
            res = sub_graph.call_function(F.group_norm, (x_v, num_groups, w_v, b_v, eps))
        elif op == "sdpa":
            q_v, k_v, v_v = _emit(refs[0]), _emit(refs[1]), _emit(refs[2])
            m_v = _emit(refs[3]) if len(refs) >= 4 else None
            is_causal = bool(enode.attrs[0]) if enode.attrs else False
            scale_val = enode.attrs[1] if len(enode.attrs) >= 2 else None
            kw: dict[str, Any] = {"is_causal": is_causal}
            if scale_val not in (None, ""):
                kw["scale"] = float(scale_val)
            if m_v is None:
                res = sub_graph.call_function(F.scaled_dot_product_attention, (q_v, k_v, v_v), kw)
            else:
                res = sub_graph.call_function(F.scaled_dot_product_attention, (q_v, k_v, v_v, m_v), kw)
        elif op == "decomposed_attn":
            q_v, k_v, v_v = _emit(refs[0]), _emit(refs[1]), _emit(refs[2])
            m_v = _emit(refs[3]) if len(refs) >= 4 else None
            is_causal = bool(enode.attrs[0]) if enode.attrs else False
            scale_val = enode.attrs[1] if len(enode.attrs) >= 2 else None
            q_meta = eg.classes[island.class_ids[refs[0]]].meta
            k_meta = eg.classes[island.class_ids[refs[1]]].meta
            q_shape = q_meta.shape
            kt_v = sub_graph.call_function(torch.transpose, (k_v, -2, -1))
            scores_v = sub_graph.call_function(torch.matmul, (q_v, kt_v))
            if scale_val not in (None, ""):
                eff_scale = float(scale_val)
            else:
                if q_shape is None or not isinstance(q_shape[-1], int) or q_shape[-1] <= 0:
                    raise ValueError(f"Cannot infer head_dim scale for decomposed_attn in candidate {cand_idx}")
                eff_scale = 1.0 / (float(q_shape[-1]) ** 0.5)
            scores_v = sub_graph.call_function(operator.mul, (scores_v, eff_scale))
            if is_causal:
                k_shape = k_meta.shape
                if (
                    q_shape is None
                    or k_shape is None
                    or not isinstance(q_shape[-2], int)
                    or not isinstance(k_shape[-2], int)
                ):
                    raise ValueError(f"Cannot infer causal mask shape for decomposed_attn in candidate {cand_idx}")
                mask_dtype = q_meta.dtype if isinstance(q_meta.dtype, torch.dtype) else torch.float32
                neg_inf = sub_graph.call_function(
                    torch.full,
                    ((int(q_shape[-2]), int(k_shape[-2])), float("-inf")),
                    {"dtype": mask_dtype},
                )
                causal_mask = sub_graph.call_function(torch.triu, (neg_inf,), {"diagonal": 1})
                scores_v = sub_graph.call_function(operator.add, (scores_v, causal_mask))
            if m_v is not None:
                m_meta = eg.classes[island.class_ids[refs[3]]].meta
                if m_meta.dtype is torch.bool:
                    inv_m = sub_graph.call_function(torch.logical_not, (m_v,))
                    scores_v = sub_graph.call_method("masked_fill", (scores_v, inv_m, float("-inf")))
                else:
                    scores_v = sub_graph.call_function(operator.add, (scores_v, m_v))
            probs_v = sub_graph.call_function(F.softmax, (scores_v,), {"dim": -1})
            res = sub_graph.call_function(torch.matmul, (probs_v, v_v))
        elif op == "transpose":
            d0, d1 = int(enode.attrs[0]), int(enode.attrs[1])
            res = sub_graph.call_function(torch.transpose, (_emit(refs[0]), d0, d1))
        elif op == "permute":
            dims_tuple = tuple(int(d) for d in enode.attrs[0])
            res = sub_graph.call_function(torch.permute, (_emit(refs[0]), dims_tuple))
        elif op == "reshape":
            shape_tuple = tuple(int(d) for d in enode.attrs[0])
            res = sub_graph.call_function(torch.reshape, (_emit(refs[0]), shape_tuple))
        elif op == "flatten":
            start_d = int(enode.attrs[0]) if len(enode.attrs) >= 1 else 0
            end_d = int(enode.attrs[1]) if len(enode.attrs) >= 2 else -1
            res = sub_graph.call_function(torch.flatten, (_emit(refs[0]), start_d, end_d))
        elif op == "squeeze":
            res = sub_graph.call_function(torch.squeeze, (_emit(refs[0]), int(enode.attrs[0])))
        elif op == "unsqueeze":
            res = sub_graph.call_function(torch.unsqueeze, (_emit(refs[0]), int(enode.attrs[0])))
        elif op == "expand":
            shape_tuple = tuple(int(d) for d in enode.attrs[0])
            res = sub_graph.call_method("expand", (_emit(refs[0]), shape_tuple))
        elif op == "layout":
            from markat.egraph.pass_runner import _layout_steps
            from markat.egraph.slots import Layout

            layout = Layout.from_attrs(enode.attrs)
            if layout is None:
                raise ValueError(f"Malformed layout e-node in candidate {cand_idx}")
            cur_val = _emit(refs[0])
            for step in _layout_steps(layout):
                if step[0] == "reshape":
                    dims = step[1]
                    if not all(isinstance(d, int) and not isinstance(d, bool) for d in dims):
                        raise ValueError(f"Symbolic layout reshape dims {dims!r} unsupported in candidate {cand_idx}")
                    cur_val = sub_graph.call_function(torch.reshape, (cur_val, tuple(int(d) for d in dims)))
                elif step[0] == "permute":
                    cur_val = sub_graph.call_function(torch.permute, (cur_val, tuple(int(d) for d in step[1])))
            res = cur_val
        elif op == "opaque_fx":
            fx_name = str(enode.attrs[0]) if enode.attrs else ""
            orig_node = opaque_fx_nodes.get(fx_name) if opaque_fx_nodes else None
            if orig_node is None or orig_node.op == "call_module":
                raise ValueError(f"Unsupported e-node op 'opaque_fx' ({fx_name!r}) in candidate materialization")
            input_nodes = list(orig_node.all_input_nodes)
            if len(input_nodes) != len(refs):
                raise ValueError(
                    f"Input arity mismatch replaying opaque_fx {fx_name!r}: expected {len(input_nodes)}, got {len(refs)}"
                )
            arg_remap = {in_n: _emit(ch_cid) for in_n, ch_cid in zip(input_nodes, refs)}
            res = sub_graph.node_copy(orig_node, lambda a: arg_remap.get(a, a))
        elif op == "cat":
            axis = int(enode.attrs[0]) if enode.attrs else 0
            res = sub_graph.call_function(torch.cat, (tuple(_emit(ch) for ch in refs), axis))
        elif op == "slice":
            x_v = _emit(refs[0])
            dim_s = int(enode.attrs[0])
            start_s = int(enode.attrs[1])
            end_s = int(enode.attrs[2])
            # E-graph ``slice`` attrs are ``(axis, start, end, prunable_guard)``;
            # contiguous slices always lower to ``torch.narrow`` (matching pass_runner.py).
            res = sub_graph.call_function(torch.narrow, (x_v, dim_s, start_s, end_s - start_s))
        else:
            raise ValueError(f"Unsupported e-node op {op!r} in candidate materialization")

        emitted[c_idx] = res
        return res

    out_vals = tuple(_emit(r) for r in island.roots)
    if len(out_vals) != output_count:
        raise ValueError(f"Expected {output_count} outputs, got {len(out_vals)}")
    sub_graph.output(out_vals[0] if len(out_vals) == 1 else out_vals)
    sub_gm = fx.GraphModule(nn.Module(), sub_graph)
    sub_gm.eval()
    return sub_gm, weight_names, act_examples, weight_examples


_FP64_TRIG_OPS: frozenset[str] = frozenset({"Cos", "Sin"})
_FLOAT_ONNX_ELEMS: frozenset[int] = frozenset(
    {
        TensorProto.FLOAT16,
        TensorProto.FLOAT,
        TensorProto.DOUBLE,
        TensorProto.BFLOAT16,
    }
)
_TRIG_DTYPE_PRESERVING_OPS: frozenset[str] = frozenset(
    {
        "Cos",
        "Sin",
        "Tan",
        "Sinh",
        "Cosh",
        "Tanh",
        "Asin",
        "Acos",
        "Atan",
        "Exp",
        "Log",
        "Sqrt",
        "Abs",
        "Neg",
        "Reciprocal",
        "Relu",
        "Sigmoid",
        "Erf",
        "Add",
        "Sub",
        "Mul",
        "Div",
        "Pow",
        "Max",
        "Min",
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
        "Where",
        "ReduceMean",
        "ReduceSum",
        "ReduceMax",
        "ReduceMin",
        "MatMul",
        "Gemm",
        "Conv",
    }
)


def _constant_node_elem_type(node: NodeProto) -> int | None:
    for attr in node.attribute:
        if attr.name == "value":
            return int(attr.t.data_type)
    return None


def _cast_to_attr(node: NodeProto) -> int | None:
    if node.op_type != "Cast":
        return None
    for attr in node.attribute:
        if attr.name == "to":
            return int(attr.i)
    return None


def _graph_attr_subgraphs(node: NodeProto) -> list[GraphProto]:
    subs: list[GraphProto] = []
    for attr in node.attribute:
        if attr.HasField("g"):
            subs.append(attr.g)
        elif attr.graphs:
            subs.extend(attr.graphs)
    return subs


def _subgraph_referenced_names(graph: GraphProto) -> set[str]:
    names: set[str] = set()
    for node in graph.node:
        names.update(inp for inp in node.input if inp)
        for sub in _graph_attr_subgraphs(node):
            names.update(_subgraph_referenced_names(sub))
    return names


def _infer_graph_elem_types(
    graph: GraphProto,
    outer_elems: Mapping[str, int] | None = None,
) -> dict[str, int]:
    """Infer tensor ONNX element types from declarations, Constants, Casts, and propagation."""
    elems: dict[str, int] = dict(outer_elems or {})
    for init in graph.initializer:
        elems[init.name] = int(init.data_type)
    for vi in (*graph.input, *graph.output, *graph.value_info):
        if vi.type.HasField("tensor_type") and vi.type.tensor_type.elem_type != TensorProto.UNDEFINED:
            elems[vi.name] = int(vi.type.tensor_type.elem_type)
    for node in graph.node:
        if not node.output:
            continue
        if node.op_type == "Constant":
            dt = _constant_node_elem_type(node)
            if dt is not None:
                elems[node.output[0]] = dt
        elif node.op_type == "Cast":
            to_dt = _cast_to_attr(node)
            if to_dt is not None:
                elems[node.output[0]] = to_dt
    changed = True
    while changed:
        changed = False
        for node in graph.node:
            if node.op_type not in _TRIG_DTYPE_PRESERVING_OPS or not node.input or not node.output:
                continue
            float_sources = [
                elems[name] for name in node.input if name and elems.get(name) in _FLOAT_ONNX_ELEMS
            ]
            if not float_sources:
                continue
            source = TensorProto.DOUBLE if TensorProto.DOUBLE in float_sources else float_sources[0]
            for out in node.output:
                if out and out not in elems:
                    elems[out] = source
                    changed = True
    return elems


def _downcast_double_tensor_to_float(src_t: TensorProto) -> TensorProto:
    arr = np.asarray(numpy_helper.to_array(src_t), dtype=np.float32)
    return numpy_helper.from_array(arr, name=src_t.name)


def _downcast_fp64_trig_ops(
    graph: GraphProto,
    *,
    prefix: str = "",
    outer_elems: Mapping[str, int] | None = None,
) -> int:
    """Downcast ``DOUBLE`` inputs to ``Cos``/``Sin`` to ``FLOAT`` for targets lacking fp64 trig.

    Target-gated by ``not profile.supports_fp64_trig`` (OpenVINO EP CPU rejects
    opset-7 ``Cos`` over ``TensorProto.DOUBLE`` sinusoidal positional embeddings).
    Casts outputs back to ``DOUBLE`` unless the sole consumer in the same graph
    is ``Cast(to=FLOAT)``, in which case the redundant cast pair is elided.
    """
    elems = _infer_graph_elem_types(graph, outer_elems=outer_elems)
    rewritten = 0
    captured_by_subgraphs: set[str] = set()
    for node in graph.node:
        for sub in _graph_attr_subgraphs(node):
            captured_by_subgraphs.update(_subgraph_referenced_names(sub))
            rewritten += _downcast_fp64_trig_ops(sub, prefix=f"{prefix}_sub", outer_elems=elems)

    trig_idxs = [
        idx
        for idx, node in enumerate(graph.node)
        if node.op_type in _FP64_TRIG_OPS
        and node.input
        and node.output
        and elems.get(node.input[0]) == TensorProto.DOUBLE
    ]
    if not trig_idxs:
        return rewritten

    trig_idx_set = set(trig_idxs)
    graph_inputs = {vi.name for vi in graph.input}
    graph_outputs = {vi.name for vi in graph.output}
    consumers: dict[str, list[int]] = {}
    const_node_by_out: dict[str, int] = {}
    for idx, node in enumerate(graph.node):
        if node.op_type == "Constant" and node.output:
            const_node_by_out[node.output[0]] = idx
        for inp in node.input:
            if inp:
                consumers.setdefault(inp, []).append(idx)
    init_by_name = {init.name: init for init in graph.initializer}

    taken: set[str] = set(elems)
    taken.update(graph_inputs)
    taken.update(graph_outputs)
    for node in graph.node:
        taken.update(inp for inp in node.input if inp)
        taken.update(out for out in node.output if out)

    def _fresh(base: str) -> str:
        cand = base
        suffix = 0
        while cand in taken:
            suffix += 1
            cand = f"{base}_{suffix}"
        taken.add(cand)
        return cand

    # Downcast exclusive Constant / initializer sources in place to avoid extra Cast nodes.
    converted_sources: set[str] = set()
    stale_value_info: set[str] = set()
    for idx in trig_idxs:
        x_name = graph.node[idx].input[0]
        if x_name in converted_sources or x_name in graph_outputs or x_name in captured_by_subgraphs:
            continue
        x_consumers = consumers.get(x_name, ())
        if not all(ci in trig_idx_set for ci in x_consumers):
            continue
        const_idx = const_node_by_out.get(x_name)
        if const_idx is not None:
            for attr in graph.node[const_idx].attribute:
                if attr.name == "value" and attr.t.data_type == TensorProto.DOUBLE:
                    attr.t.CopyFrom(_downcast_double_tensor_to_float(attr.t))
                    converted_sources.add(x_name)
                    stale_value_info.add(x_name)
                    break
        elif x_name in init_by_name and x_name not in graph_inputs:
            init = init_by_name[x_name]
            if init.data_type == TensorProto.DOUBLE:
                init.CopyFrom(_downcast_double_tensor_to_float(init))
                converted_sources.add(x_name)
                stale_value_info.add(x_name)

    cast_f32_by_name: dict[str, str] = {}
    skip_idxs: set[int] = set()
    new_nodes: list[NodeProto] = []
    label_prefix = f"{prefix}_" if prefix else ""

    for idx, node in enumerate(graph.node):
        if idx in skip_idxs:
            continue
        if idx not in trig_idx_set:
            new_nodes.append(node)
            continue

        x_name = node.input[0]
        if x_name not in converted_sources:
            f32_in = cast_f32_by_name.get(x_name)
            if f32_in is None:
                f32_in = _fresh(f"{x_name}_f32")
                cast_f32_by_name[x_name] = f32_in
                new_nodes.append(
                    helper.make_node(
                        "Cast",
                        inputs=[x_name],
                        outputs=[f32_in],
                        name=f"{label_prefix}ov_fp32_{node.op_type.lower()}_in_{idx}",
                        to=TensorProto.FLOAT,
                    )
                )
            node.input[0] = f32_in

        y_name = node.output[0]
        y_consumers = consumers.get(y_name, ())
        if (
            y_name not in graph_outputs
            and y_name not in captured_by_subgraphs
            and len(y_consumers) == 1
            and _cast_to_attr(graph.node[y_consumers[0]]) == TensorProto.FLOAT
        ):
            cast_idx = y_consumers[0]
            node.output[0] = graph.node[cast_idx].output[0]
            skip_idxs.add(cast_idx)
            new_nodes.append(node)
        else:
            f32_out = _fresh(f"{y_name}_f32")
            node.output[0] = f32_out
            new_nodes.append(node)
            new_nodes.append(
                helper.make_node(
                    "Cast",
                    inputs=[f32_out],
                    outputs=[y_name],
                    name=f"{label_prefix}ov_fp64_{node.op_type.lower()}_out_{idx}",
                    to=TensorProto.DOUBLE,
                )
            )
        rewritten += 1

    graph.ClearField("node")
    graph.node.extend(new_nodes)
    if stale_value_info:
        kept_vi = [vi for vi in graph.value_info if vi.name not in stale_value_info]
        graph.ClearField("value_info")
        graph.value_info.extend(kept_vi)
    return rewritten


def _export_subgraph_to_onnx(
    cand_gm: fx.GraphModule,
    weight_names: Sequence[str],
    act_examples: Sequence[torch.Tensor],
    weight_examples: Sequence[torch.Tensor],
    opset_version: int,
    prefix: str,
    *,
    downcast_fp64_trig: bool = False,
) -> GraphProto:
    """Export a stateless candidate FX subgraph to an ONNX ``GraphProto`` with zero initializers."""
    total_example_bytes = sum(
        int(t.numel() * t.element_size()) for t in (*act_examples, *weight_examples) if isinstance(t, torch.Tensor)
    )
    use_temp_external = total_example_bytes >= EXTERNAL_DATA_THRESHOLD_BYTES
    proto: ModelProto | None = None
    try:
        if use_temp_external:
            with tempfile.TemporaryDirectory(prefix="markat_subexport_") as tmpdir:
                tmp_onnx = Path(tmpdir) / "subgraph.onnx"
                onnx_prog = torch.onnx.export(
                    cand_gm,
                    (*act_examples, *weight_examples),
                    str(tmp_onnx),
                    dynamo=True,
                    opset_version=opset_version,
                    external_data=True,
                    optimize=True,
                    verbose=False,
                )
                if onnx_prog is None:
                    raise RuntimeError(
                        f"torch.onnx.export(dynamo=True) returned None for subgraph {prefix!r}"
                    )
                proto = onnx.load(str(tmp_onnx), load_external_data=False)
                if model_has_external_tensors(proto):
                    load_external_data_for_model(proto, tmpdir)
        else:
            onnx_prog = torch.onnx.export(
                cand_gm,
                (*act_examples, *weight_examples),
                dynamo=True,
                opset_version=opset_version,
                external_data=False,
                optimize=True,
                verbose=False,
            )
            if onnx_prog is None:
                raise RuntimeError(
                    f"torch.onnx.export(dynamo=True) returned None for subgraph {prefix!r}"
                )
            proto = onnx_prog.model_proto
    except (RuntimeError, ValueError, TypeError, AssertionError, OSError) as exc:
        import io

        warnings.warn(
            f"dynamo=True ONNX export failed for subgraph {prefix!r} ({type(exc).__name__}: {exc}); "
            "falling back to legacy TorchScript exporter",
            RuntimeWarning,
            stacklevel=2,
        )
        if use_temp_external:
            with tempfile.TemporaryDirectory(prefix="markat_subexport_") as tmpdir:
                tmp_onnx = Path(tmpdir) / "subgraph.onnx"
                torch.onnx.export(
                    cand_gm,
                    (*act_examples, *weight_examples),
                    str(tmp_onnx),
                    dynamo=False,
                    opset_version=min(opset_version, 17),
                    verbose=False,
                )
                proto = onnx.load(str(tmp_onnx), load_external_data=False)
                if model_has_external_tensors(proto):
                    load_external_data_for_model(proto, tmpdir)
        else:
            buf = io.BytesIO()
            torch.onnx.export(
                cand_gm,
                (*act_examples, *weight_examples),
                buf,
                dynamo=False,
                opset_version=min(opset_version, 17),
                verbose=False,
            )
            proto = onnx.load_from_string(buf.getvalue())
    if model_has_external_tensors(proto):
        raise RuntimeError(
            f"Subgraph {prefix!r} retained external tensor data after temporary directory exit"
        )
    if proto.functions:
        proto = onnx.inliner.inline_local_functions(proto)
    g = proto.graph

    num_acts = len(act_examples)
    old_inputs = list(g.input)
    rename: dict[str, str] = {}
    new_inputs: list[ValueInfoProto] = []
    for idx, vi in enumerate(old_inputs[:num_acts]):
        new_name = f"{prefix}_in_{idx}"
        rename[vi.name] = new_name
        vi_copy = ValueInfoProto()
        vi_copy.CopyFrom(vi)
        vi_copy.name = new_name
        new_inputs.append(vi_copy)

    for idx, vi in enumerate(old_inputs[num_acts:]):
        if idx < len(weight_names):
            rename[vi.name] = weight_names[idx]

    old_outputs = list(g.output)
    out_rename: dict[str, str] = {}
    for idx, vo in enumerate(old_outputs):
        out_rename[vo.name] = f"{prefix}_out_{idx}"

    # Convert any small non-weight initializers into inline Constant nodes so cand.initializer is empty.
    const_nodes: list[NodeProto] = []
    for c_idx, init in enumerate(g.initializer):
        c_name = out_rename.get(init.name, f"{prefix}_const_{c_idx}")
        rename[init.name] = c_name
        const_node = helper.make_node(
            "Constant",
            inputs=[],
            outputs=[c_name],
            name=f"{prefix}_Constant_{c_idx}",
            value=init,
        )
        const_nodes.append(const_node)

    new_nodes: list[NodeProto] = list(const_nodes)
    for n_idx, node in enumerate(g.node):
        nc = NodeProto()
        nc.CopyFrom(node)
        nc.name = f"{prefix}_n{n_idx}"
        for i, inp in enumerate(nc.input):
            if inp in rename:
                nc.input[i] = rename[inp]
        for i, out in enumerate(nc.output):
            if not out:
                continue
            if out in out_rename:
                new_out = out_rename[out]
            else:
                new_out = f"{prefix}_v_{out}"
            rename[out] = new_out
            nc.output[i] = new_out
        new_nodes.append(nc)

    new_outputs: list[ValueInfoProto] = []
    for idx, vo in enumerate(old_outputs):
        vo_copy = ValueInfoProto()
        vo_copy.CopyFrom(vo)
        vo_copy.name = f"{prefix}_out_{idx}"
        new_outputs.append(vo_copy)

    out_graph = GraphProto()
    out_graph.name = f"{prefix}_graph"
    out_graph.input.extend(new_inputs)
    out_graph.output.extend(new_outputs)
    out_graph.node.extend(new_nodes)
    if downcast_fp64_trig:
        _downcast_fp64_trig_ops(out_graph, prefix=prefix)
    return out_graph


def _clone_and_remap_graph(
    template: GraphProto,
    weight_remap: Mapping[str, str],
    prefix: str,
) -> GraphProto:
    cloned = GraphProto()
    cloned.CopyFrom(template)
    cloned.name = f"{prefix}_graph"

    tensor_remap: dict[str, str] = dict(weight_remap)
    for idx, vi in enumerate(cloned.input):
        new_in = f"{prefix}_in_{idx}"
        tensor_remap[vi.name] = new_in
        vi.name = new_in
    for idx, vo in enumerate(cloned.output):
        new_out = f"{prefix}_out_{idx}"
        tensor_remap[vo.name] = new_out
        vo.name = new_out

    for n_idx, node in enumerate(cloned.node):
        node.name = f"{prefix}_n{n_idx}"
        for i, inp in enumerate(node.input):
            if inp in tensor_remap:
                node.input[i] = tensor_remap[inp]
        for i, out in enumerate(node.output):
            if not out:
                continue
            if out in tensor_remap:
                node.output[i] = tensor_remap[out]
            else:
                new_out = f"{prefix}_v_{n_idx}_{i}"
                tensor_remap[out] = new_out
                node.output[i] = new_out
    return cloned


def _inline_graph_into_outer(
    cand: GraphProto,
    outer_in_names: Sequence[str],
    outer_out_names: Sequence[str],
    outer_nodes: list[NodeProto],
    prefix: str,
) -> None:
    rename: dict[str, str] = {}
    for vi, outer_in in zip(cand.input, outer_in_names):
        rename[vi.name] = outer_in
    for vo, outer_out in zip(cand.output, outer_out_names):
        rename[vo.name] = outer_out

    for n_idx, node in enumerate(cand.node):
        nc = NodeProto()
        nc.CopyFrom(node)
        nc.name = f"{prefix}_inline_n{n_idx}"
        for i, inp in enumerate(nc.input):
            if inp in rename:
                nc.input[i] = rename[inp]
        for i, out in enumerate(nc.output):
            if not out:
                continue
            if out in rename:
                nc.output[i] = rename[out]
            else:
                new_out = f"{prefix}_inline_v_{n_idx}_{i}"
                rename[out] = new_out
                nc.output[i] = new_out
        outer_nodes.append(nc)


def _freeze_arg(arg: Any, node_ids: Mapping[fx.Node, int]) -> Any:
    if isinstance(arg, fx.Node):
        return ("node", node_ids.get(arg, str(arg.name)))
    if isinstance(arg, (tuple, list)):
        return ("seq", tuple(_freeze_arg(a, node_ids) for a in arg))
    if isinstance(arg, slice):
        return ("slice", arg.start, arg.stop, arg.step)
    if isinstance(arg, (int, float, bool, str, type(None), torch.dtype, torch.device)):
        return arg
    return repr(arg)


def _hash_tensor_content(tensor: torch.Tensor) -> str:
    import hashlib

    raw = tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def _buffer_content_sig(b: torch.Tensor) -> Any:
    shape = tuple(int(d) for d in b.shape)
    dtype = str(b.dtype)
    if b.is_meta:
        return ("meta", shape, dtype)
    try:
        if b.numel() > 0 and b.untyped_storage().nbytes() == 0:
            return ("meta", shape, dtype)
        return _hash_tensor_content(b)
    except RuntimeError:
        return ("meta", shape, dtype)


def _module_config_sig(
    mod: nn.Module,
    node_ids: Mapping[fx.Node, int],
    _seen: set[int] | None = None,
) -> tuple[Any, ...]:
    seen = set() if _seen is None else _seen
    mod_id = id(mod)
    if mod_id in seen:
        return (type(mod).__qualname__, "cycle")
    seen.add(mod_id)
    try:
        mod_attrs = tuple(
            sorted(
                (k, _freeze_arg(v, node_ids))
                for k, v in mod.__dict__.items()
                if not k.startswith("_")
                and isinstance(
                    v,
                    (int, float, bool, str, tuple, list, type(None), torch.dtype, torch.device),
                )
            )
        )
        param_sigs = tuple(
            sorted(
                (pname, tuple(int(d) for d in p.shape), str(p.dtype))
                for pname, p in mod.named_parameters(recurse=False)
            )
        )
        buf_sigs = tuple(
            sorted(
                (bname, tuple(int(d) for d in b.shape), str(b.dtype), _buffer_content_sig(b))
                for bname, b in mod.named_buffers(recurse=False)
            )
        )
        child_sigs = tuple(
            sorted(
                (cname, _module_config_sig(cmod, node_ids, seen))
                for cname, cmod in mod.named_children()
            )
        )
        return (type(mod).__qualname__, mod_attrs, param_sigs, buf_sigs, child_sigs)
    finally:
        seen.discard(mod_id)


def _site_structural_key(
    gm: fx.GraphModule,
    site: ChoiceSiteSpec,
    act_inputs: Sequence[fx.Node],
    base_w_names: Sequence[str],
    base_weights: Mapping[str, torch.Tensor],
    *,
    modules: Mapping[str, nn.Module] | None = None,
) -> tuple[Any, ...]:
    """Structural fingerprint for ``group_cache`` preventing cross-site aliasing."""
    node_ids: dict[fx.Node, int] = {}
    for idx, n in enumerate(act_inputs):
        node_ids[n] = -(idx + 1)
    for idx, n in enumerate(site.nodes):
        node_ids[n] = idx

    in_sig = tuple(
        (
            _node_shape_dtype(n)[0],
            str(_node_shape_dtype(n)[1]),
            tuple(_tuple_element_specs(n) or ()),
        )
        for n in act_inputs
    )
    w_sig = tuple(
        (tuple(int(d) for d in base_weights[w].shape), str(base_weights[w].dtype))
        if w in base_weights
        else ("missing",)
        for w in base_w_names
    )
    if modules is None:
        modules = dict(gm.named_modules())
    node_sigs: list[Any] = []
    for n in site.nodes:
        if n.op == "call_module":
            mod = modules[str(n.target)]
            target_sig: Any = _module_config_sig(mod, node_ids)
        elif n.op == "get_attr":
            target_name = str(n.target)
            attr_val = resolve_attr(gm, target_name)
            if isinstance(attr_val, torch.Tensor):
                is_param = isinstance(attr_val, nn.Parameter) or target_name in base_weights
                if is_param:
                    target_sig = ("param", tuple(int(d) for d in attr_val.shape), str(attr_val.dtype))
                else:
                    target_sig = (
                        "const_buf",
                        tuple(int(d) for d in attr_val.shape),
                        str(attr_val.dtype),
                        _hash_tensor_content(attr_val),
                    )
            else:
                target_sig = ("attr", _freeze_arg(attr_val, node_ids))
        else:
            target_sig = str(n.target)
        args_sig = _freeze_arg(n.args, node_ids)
        kwargs_sig = tuple(sorted((k, _freeze_arg(v, node_ids)) for k, v in n.kwargs.items()))
        node_sigs.append((n.op, target_sig, args_sig, kwargs_sig))
    return (in_sig, w_sig, tuple(node_sigs), len(site.output_names))


def _expand_node_edge_names(nodes: Sequence[fx.Node]) -> tuple[str, ...]:
    names: list[str] = []
    for n in nodes:
        specs = _tuple_element_specs(n)
        if specs is not None:
            names.extend(f"{n.name}__elem_{i}" for i, sp in enumerate(specs) if sp is not None)
        else:
            names.append(n.name)
    return tuple(names)


def _expand_output_edge_names(site: ChoiceSiteSpec) -> tuple[str, ...]:
    node_by_name = {n.name: n for n in site.nodes}
    out_nodes = [node_by_name[name] for name in site.output_names if name in node_by_name]
    return _expand_node_edge_names(out_nodes)


_UNMATERIALIZABLE_PONNX_RULES: frozenset[str] = frozenset(
    {
        "rms_norm_to_decomposed_rms",
        "rope_to_decomposed_rope",
        "batched_sin_to_sinusoidal_pe_loop",
        "sdpa_to_block_sparse_attn",
        "linear_block_diag_to_block_linear",
    }
)


def _ponnx_rule_names() -> list[str]:
    """Return deduplicated native e-graph rule suites for ``.ponnx`` export."""
    seen: set[str] = set()
    rules: list[str] = []
    for name in (
        *standard_rule_names(),
        *unified_ported_rule_names(),
        *affine_fold_rule_names(),
        *idiom_structured_rule_names(),
        *multistream_zipper_rule_names(),
        *sdpa_head_rule_names(),
        *trt_structural_rule_names(),
    ):
        if name not in seen and name not in _UNMATERIALIZABLE_PONNX_RULES:
            seen.add(name)
            rules.append(name)
    return rules


_PRECISION_COMPUTE_OPS: frozenset[str] = frozenset(
    {
        "Conv",
        "ConvTranspose",
        "MatMul",
        "Gemm",
        "Attention",
        "BatchNormalization",
        "LayerNormalization",
        "SimplifiedLayerNormalization",
    }
)
_PRECISION_UNSAFE_OPS: frozenset[str] = frozenset(
    {"If", "Loop", "Scan", "QuantizeLinear", "DequantizeLinear"}
)


_INT8_QDQ_ELIGIBLE_OPS: frozenset[str] = frozenset(
    {"Conv", "ConvTranspose", "Gemm", "MatMul"}
)


def _int8_qdq_weight_axis(node: NodeProto, weight: torch.Tensor) -> int | None:
    if node.op_type in ("Conv", "ConvTranspose"):
        return 0 if weight.ndim == 4 else None
    if node.op_type == "Gemm":
        if weight.ndim != 2:
            return None
        trans_b = 0
        for attr in node.attribute:
            if attr.name == "transB":
                trans_b = int(attr.i)
                break
        return 0 if trans_b == 1 else 1
    if node.op_type == "MatMul":
        return 1 if weight.ndim == 2 else None
    return None


def _build_whole_site_int8_qdq_candidate(
    src_graph: GraphProto,
    *,
    base_weights: Mapping[str, torch.Tensor],
    recipe_table: dict[str, WeightRecipe],
    site_recipes: dict[str, WeightRecipe],
    site_id: str,
    cand_idx: int,
) -> GraphProto | None:
    """Build a whole-site weight-only per-channel INT8 QDQ candidate graph.

    Keeps activations in FP32 so no boundary ``Cast`` round-trips are emitted,
    and feeds ``DequantizeLinear(w_q, w_scale, w_zp, axis=axis)`` into each
    eligible ``Conv`` / ``ConvTranspose`` / ``Gemm`` / ``MatMul`` node.
    """
    if not any(n.op_type in _INT8_QDQ_ELIGIBLE_OPS for n in src_graph.node):
        return None
    if any(n.op_type in _PRECISION_UNSAFE_OPS for n in src_graph.node):
        return None

    dq_cache: dict[tuple[str, int], str] = {}
    dq_nodes: list[NodeProto] = []
    body_nodes: list[NodeProto] = []
    w_counter = 0

    for n_idx, orig in enumerate(src_graph.node):
        cloned = NodeProto()
        cloned.CopyFrom(orig)
        cloned.name = f"{site_id}_c{cand_idx}_{orig.name or f'op_{n_idx}'}_int8_qdq"
        if orig.op_type in _INT8_QDQ_ELIGIBLE_OPS and len(orig.input) >= 2 and orig.input[1]:
            w_name = orig.input[1]
            t = base_weights.get(w_name)
            if t is not None and t.dtype == torch.float32:
                axis = _int8_qdq_weight_axis(orig, t)
                if axis is not None:
                    key = (w_name, axis)
                    dq_out_name = dq_cache.get(key)
                    if dq_out_name is None:
                        idx = w_counter
                        w_counter += 1
                        w_q_name = f"__ponnx_w_{site_id}_c{cand_idx}_int8_q_{idx}"
                        w_scale_name = f"__ponnx_w_{site_id}_c{cand_idx}_int8_s_{idx}"
                        zp_name = f"{site_id}_c{cand_idx}_w{idx}_int8_zp"
                        dq_out_name = f"{site_id}_c{cand_idx}_w{idx}_int8_dq_out"
                        params = {"axis": axis, "qdq_safe": True}
                        q_recipe = WeightRecipe(op="w_quant_int8", inputs=(w_name,), params=params)
                        s_recipe = WeightRecipe(op="w_quant_int8_scale", inputs=(w_name,), params=params)
                        recipe_table[w_q_name] = q_recipe
                        site_recipes[w_q_name] = q_recipe
                        recipe_table[w_scale_name] = s_recipe
                        site_recipes[w_scale_name] = s_recipe

                        num_channels = int(t.shape[axis])
                        zp_tensor = numpy_helper.from_array(
                            np.zeros((num_channels,), dtype=np.int8),
                            name=zp_name,
                        )
                        dq_nodes.append(
                            helper.make_node(
                                "Constant",
                                inputs=[],
                                outputs=[zp_name],
                                name=f"{site_id}_c{cand_idx}_w{idx}_int8_zp_const",
                                value=zp_tensor,
                            )
                        )
                        dq_nodes.append(
                            helper.make_node(
                                "DequantizeLinear",
                                inputs=[w_q_name, w_scale_name, zp_name],
                                outputs=[dq_out_name],
                                name=f"{site_id}_c{cand_idx}_w{idx}_int8_dq",
                                axis=axis,
                            )
                        )
                        dq_cache[key] = dq_out_name
                    cloned.input[1] = dq_out_name
        body_nodes.append(cloned)

    if not dq_nodes:
        return None

    return helper.make_graph(
        nodes=[*dq_nodes, *body_nodes],
        name=f"{site_id}_c{cand_idx}_int8_qdq",
        inputs=list(src_graph.input),
        outputs=list(src_graph.output),
        initializer=[],
    )


def _gemm_attr_float(node: NodeProto, name: str, default: float) -> float:
    for attr in node.attribute:
        if attr.name == name:
            return float(attr.f)
    return default


def _gemm_attr_int(node: NodeProto, name: str, default: int) -> int:
    for attr in node.attribute:
        if attr.name == name:
            return int(attr.i)
    return default


def _collect_activation_ranges(
    gm: fx.GraphModule,
    samples: Sequence[tuple[Any, ...]],
    capture_names: set[str] | None = None,
) -> tuple[dict[str, tuple[float, float]], dict[str, list[np.ndarray]]]:
    """Collect per-node finite FP32 activation ``(min, max)`` ranges and optional site-input samples."""
    ranges: dict[str, tuple[float, float]] = {}
    captured: dict[str, list[np.ndarray]] = {}

    class _RangeInterpreter(fx.Interpreter):
        def run_node(self, n: fx.Node) -> Any:
            val = super().run_node(n)
            if isinstance(val, torch.Tensor) and val.numel() > 0:
                if capture_names and n.name in capture_names:
                    captured.setdefault(n.name, []).append(val.detach().cpu().numpy())
                if val.is_floating_point():
                    det = val.detach().float()
                    if torch.isfinite(det).all():
                        lo = float(det.min().item())
                        hi = float(det.max().item())
                        prev = ranges.get(n.name)
                        ranges[n.name] = (lo, hi) if prev is None else (min(prev[0], lo), max(prev[1], hi))
            return val

    interp = _RangeInterpreter(gm)
    with torch.no_grad():
        for sample in samples:
            interp.run(*sample)
    return ranges, captured


def _collect_onnx_internal_activation_ranges(
    base_graph: GraphProto,
    act_input_names: Sequence[str],
    captured_inputs: Mapping[str, list[np.ndarray]],
    base_weights: Mapping[str, torch.Tensor],
    opset_version: int,
    recipe_table: Mapping[str, WeightRecipe] | None = None,
    capture_internal_samples: dict[str, list[np.ndarray]] | None = None,
) -> dict[str, tuple[float, float]]:
    """Measure exact ``(min, max)`` ranges for internal eligible-op activations inside ``base_graph``."""
    graph_input_names = {inp.name for inp in base_graph.input}
    known_weights = set(base_weights) | (set(recipe_table) if recipe_table else set())
    targets: list[str] = []
    seen_targets: set[str] = set()
    for node in base_graph.node:
        if node.op_type in _INT8_QDQ_ELIGIBLE_OPS and len(node.input) >= 2 and node.input[0]:
            a_name = node.input[0]
            if a_name not in graph_input_names and a_name not in known_weights and a_name not in seen_targets:
                seen_targets.add(a_name)
                targets.append(a_name)
    if not targets:
        return {}

    num_samples = min(
        (len(captured_inputs.get(outer_name, ())) for outer_name in act_input_names),
        default=0,
    )
    if num_samples <= 0:
        return {}

    import onnxruntime as ort

    probe_graph = GraphProto()
    probe_graph.CopyFrom(base_graph)
    existing_inits = {init.name for init in probe_graph.initializer}
    used_inputs = {name for node in probe_graph.node for name in node.input if name}
    recipe_eval = None
    recipe_table_obj = WeightRecipeTable(recipes=dict(recipe_table)) if recipe_table else None
    recipe_memo: dict[str, torch.Tensor] = {}
    recipe_ids: dict[str, int] = {}
    for w_name in sorted(used_inputs):
        if w_name in existing_inits:
            continue
        if w_name in base_weights:
            probe_graph.initializer.append(_tensor_to_proto(w_name, base_weights[w_name]))
        elif recipe_table_obj is not None and w_name in recipe_table_obj.recipes:
            from markat.egraph.lazy_weights import WeightRecipeEvaluator
            from markat.ponnx.materializer import _evaluate_recipe_entry

            if recipe_eval is None:
                recipe_eval = WeightRecipeEvaluator(base_weights)
            t = _evaluate_recipe_entry(
                w_name,
                recipe_table_obj,
                recipe_eval,
                recipe_memo,
                recipe_ids,
            )
            probe_graph.initializer.append(_tensor_to_proto(w_name, t))

    existing_outs = {out.name for out in probe_graph.output}
    for t_name in targets:
        if t_name not in existing_outs:
            probe_graph.output.append(helper.make_empty_tensor_value_info(t_name))

    probe_model = helper.make_model(
        probe_graph,
        ir_version=10,
        opset_imports=[helper.make_opsetid("", opset_version)],
    )
    sess = ort.InferenceSession(probe_model.SerializeToString(), providers=["CPUExecutionProvider"])
    internal_ranges: dict[str, tuple[float, float]] = {}
    local_inputs = [inp.name for inp in base_graph.input]
    local_shapes = {
        inp.name: tuple(d.dim_value for d in inp.type.tensor_type.shape.dim)
        for inp in base_graph.input
    }
    for s_idx in range(num_samples):
        feed: dict[str, np.ndarray] = {}
        for local_name, outer_name in zip(local_inputs, act_input_names):
            arr = captured_inputs[outer_name][s_idx]
            exp_shape = local_shapes.get(local_name, ())
            if (
                exp_shape
                and all(d == 1 for d in exp_shape)
                and arr.size == 1
                and arr.ndim != len(exp_shape)
            ):
                arr = np.asarray(arr).reshape(exp_shape)
            feed[local_name] = arr
        outputs = sess.run(targets, feed)
        for t_name, arr in zip(targets, outputs):
            arr_f = np.asarray(arr, dtype=np.float32)
            if capture_internal_samples is not None:
                capture_internal_samples.setdefault(t_name, []).append(arr_f)
            if arr_f.size > 0 and np.isfinite(arr_f).all():
                lo = float(arr_f.min())
                hi = float(arr_f.max())
                prev = internal_ranges.get(t_name)
                internal_ranges[t_name] = (lo, hi) if prev is None else (min(prev[0], lo), max(prev[1], hi))
    return internal_ranges


def _const_weight_transpose_map(
    src_graph: GraphProto,
    base_weights: Mapping[str, torch.Tensor],
) -> dict[str, tuple[str, list[int]]]:
    """Map ``Transpose(2d_fp32_base_weight, perm=[1, 0])`` outputs back to ``(base_weight_name, perm)``."""
    out: dict[str, tuple[str, list[int]]] = {}
    for node in src_graph.node:
        if node.op_type != "Transpose" or len(node.input) != 1 or len(node.output) != 1:
            continue
        w_name = node.input[0]
        t = base_weights.get(w_name)
        if t is None or t.dtype != torch.float32 or t.ndim != 2:
            continue
        perm: list[int] | None = None
        for attr in node.attribute:
            if attr.name == "perm":
                perm = [int(d) for d in attr.ints]
                break
        if perm is None or perm == [1, 0]:
            out[node.output[0]] = (w_name, [1, 0])
    return out


def _build_whole_site_int8_dynamic_candidate(
    src_graph: GraphProto,
    *,
    base_weights: Mapping[str, torch.Tensor],
    recipe_table: dict[str, WeightRecipe],
    site_recipes: dict[str, WeightRecipe],
    site_id: str,
    cand_idx: int,
    act_input_names: Sequence[str] = (),
    act_samples: Mapping[str, Sequence[np.ndarray]] | None = None,
    extra_outer_weights: dict[str, torch.Tensor] | None = None,
) -> GraphProto | None:
    """Build a CPU-native dynamic INT8 candidate (``DynamicQuantizeLinear + MatMulInteger``).

    Targets 2D FP32 constant-weight ``MatMul`` (including ``Transpose(w, [1, 0]) -> MatMul``
    emitted for 3D+ Transformer ``nn.Linear``) and ``Gemm`` (``alpha=1, beta=1, transA=0``).
    Transposed weights are materialized lazily via ``w_transpose`` with zero extra weight copies.
    When calibration *act_samples* show outlier channels (``max/median > 4.0``),
    SmoothQuant (``alpha=0.5``) migrates activation scale into the weight before quantization.
    """
    if not any(n.op_type in ("MatMul", "Gemm") for n in src_graph.node):
        return None
    if any(n.op_type in _PRECISION_UNSAFE_OPS for n in src_graph.node):
        return None

    transpose_map = _const_weight_transpose_map(src_graph, base_weights)
    local_to_outer_act: dict[str, str] = {
        inp.name: outer_name
        for inp, outer_name in zip(src_graph.input, act_input_names)
    }
    w_zp_name = f"{site_id}_c{cand_idx}_dyn_w_zp"
    shared_nodes: list[NodeProto] = [
        helper.make_node(
            "Constant",
            inputs=[],
            outputs=[w_zp_name],
            name=f"{site_id}_c{cand_idx}_dyn_w_zp_const",
            value=numpy_helper.from_array(np.array(0, dtype=np.int8), name=w_zp_name),
        )
    ]
    body_nodes: list[NodeProto] = []
    extra_initializers: list[TensorProto] = []
    w_counter = 0
    lowered = 0

    for n_idx, orig in enumerate(src_graph.node):
        is_gemm = orig.op_type == "Gemm"
        eligible = orig.op_type in ("MatMul", "Gemm") and len(orig.input) >= 2 and bool(orig.input[1])
        trans_b = 0
        w_name = orig.input[1] if eligible else ""
        if eligible and is_gemm:
            trans_b = _gemm_attr_int(orig, "transB", 0)
            if (
                _gemm_attr_int(orig, "transA", 0) != 0
                or abs(_gemm_attr_float(orig, "alpha", 1.0) - 1.0) > 1e-6
                or abs(_gemm_attr_float(orig, "beta", 1.0) - 1.0) > 1e-6
            ):
                eligible = False
        elif eligible and w_name in transpose_map:
            w_name, _perm = transpose_map[w_name]
            trans_b = 1
        t = base_weights.get(w_name) if eligible else None
        if eligible and (t is None or t.dtype != torch.float32 or t.ndim != 2):
            eligible = False

        if not eligible:
            cloned = NodeProto()
            cloned.CopyFrom(orig)
            cloned.name = f"{site_id}_c{cand_idx}_{orig.name or f'op_{n_idx}'}_dyn"
            body_nodes.append(cloned)
            continue

        assert t is not None
        lowered += 1
        idx = w_counter
        w_counter += 1
        a_in = orig.input[0]
        outer_a_name = local_to_outer_act.get(a_in, a_in)
        w_eff = t.transpose(0, 1).contiguous() if trans_b == 1 else t
        sq_scale: np.ndarray | None = None
        if act_samples:
            samples = act_samples.get(outer_a_name) or act_samples.get(a_in)
            if samples:
                act_max = _compute_per_channel_abs_max(samples, -1)
                if act_max is not None:
                    sq_scale = _compute_smoothquant_scales(act_max, w_eff.detach().cpu().numpy(), 0)

        if sq_scale is not None:
            inv_s = (1.0 / sq_scale).astype(np.float32)
            inv_s_name = f"{site_id}_c{cand_idx}_n{idx}_sq_inv_s"
            s_name = f"{site_id}_c{cand_idx}_n{idx}_sq_s_vec"
            a_smooth = f"{site_id}_c{cand_idx}_n{idx}_a_sq"
            if extra_outer_weights is not None:
                extra_outer_weights[inv_s_name] = torch.from_numpy(inv_s.copy())
                extra_outer_weights[s_name] = torch.from_numpy(sq_scale.astype(np.float32).copy())
            else:
                extra_initializers.append(numpy_helper.from_array(inv_s, name=inv_s_name))
                extra_initializers.append(numpy_helper.from_array(sq_scale.astype(np.float32), name=s_name))
            body_nodes.append(
                helper.make_node(
                    "Mul",
                    inputs=[a_in, inv_s_name],
                    outputs=[a_smooth],
                    name=f"{site_id}_c{cand_idx}_n{idx}_sq_mul",
                )
            )
            a_in = a_smooth
            src_w = w_name
            if trans_b == 1:
                t_name = f"__ponnx_w_{site_id}_c{cand_idx}_dyn_t_{idx}"
                t_recipe = WeightRecipe(op="w_transpose", inputs=(w_name,), params={"perm": [1, 0]})
                recipe_table[t_name] = t_recipe
                site_recipes[t_name] = t_recipe
                src_w = t_name
            sm_name = f"__ponnx_w_{site_id}_c{cand_idx}_dyn_sq_{idx}"
            sm_recipe = WeightRecipe(op="w_scale", inputs=(src_w, s_name), params={"axis": 0})
            recipe_table[sm_name] = sm_recipe
            site_recipes[sm_name] = sm_recipe
            w_q_name = f"__ponnx_w_{site_id}_c{cand_idx}_dyn_sq_q_{idx}"
            w_s_name = f"__ponnx_w_{site_id}_c{cand_idx}_dyn_sq_s_{idx}"
            params = {"axis": 1, "qdq_safe": True}
            q_recipe = WeightRecipe(op="w_quant_int8", inputs=(sm_name,), params=params)
            s_recipe = WeightRecipe(op="w_quant_int8_scale", inputs=(sm_name,), params=params)
            recipe_table[w_q_name] = q_recipe
            site_recipes[w_q_name] = q_recipe
            recipe_table[w_s_name] = s_recipe
            site_recipes[w_s_name] = s_recipe
        else:
            src_w = w_name
            if trans_b == 1:
                t_name = f"__ponnx_w_{site_id}_c{cand_idx}_dyn_t_{idx}"
                t_recipe = WeightRecipe(op="w_transpose", inputs=(w_name,), params={"perm": [1, 0]})
                recipe_table[t_name] = t_recipe
                site_recipes[t_name] = t_recipe
                src_w = t_name

            w_q_name = f"__ponnx_w_{site_id}_c{cand_idx}_dyn_q_{idx}"
            w_s_name = f"__ponnx_w_{site_id}_c{cand_idx}_dyn_s_{idx}"
            params = {"axis": 1, "qdq_safe": True}
            q_recipe = WeightRecipe(op="w_quant_int8", inputs=(src_w,), params=params)
            s_recipe = WeightRecipe(op="w_quant_int8_scale", inputs=(src_w,), params=params)
            recipe_table[w_q_name] = q_recipe
            site_recipes[w_q_name] = q_recipe
            recipe_table[w_s_name] = s_recipe
            site_recipes[w_s_name] = s_recipe

        a_q = f"{site_id}_c{cand_idx}_n{idx}_a_q"
        a_s = f"{site_id}_c{cand_idx}_n{idx}_a_s"
        a_zp = f"{site_id}_c{cand_idx}_n{idx}_a_zp"
        y_i32 = f"{site_id}_c{cand_idx}_n{idx}_y_i32"
        y_f32 = f"{site_id}_c{cand_idx}_n{idx}_y_f32"
        s_tot = f"{site_id}_c{cand_idx}_n{idx}_s_tot"
        has_bias = is_gemm and len(orig.input) >= 3 and bool(orig.input[2])
        y_scaled = f"{site_id}_c{cand_idx}_n{idx}_y_scaled" if has_bias else orig.output[0]

        body_nodes.extend(
            [
                helper.make_node(
                    "DynamicQuantizeLinear",
                    inputs=[a_in],
                    outputs=[a_q, a_s, a_zp],
                    name=f"{site_id}_c{cand_idx}_n{idx}_dql",
                ),
                helper.make_node(
                    "MatMulInteger",
                    inputs=[a_q, w_q_name, a_zp, w_zp_name],
                    outputs=[y_i32],
                    name=f"{site_id}_c{cand_idx}_n{idx}_mmi",
                ),
                helper.make_node(
                    "Cast",
                    inputs=[y_i32],
                    outputs=[y_f32],
                    name=f"{site_id}_c{cand_idx}_n{idx}_cast",
                    to=TensorProto.FLOAT,
                ),
                helper.make_node(
                    "Mul",
                    inputs=[a_s, w_s_name],
                    outputs=[s_tot],
                    name=f"{site_id}_c{cand_idx}_n{idx}_scale_mul",
                ),
                helper.make_node(
                    "Mul",
                    inputs=[y_f32, s_tot],
                    outputs=[y_scaled],
                    name=f"{site_id}_c{cand_idx}_n{idx}_out_mul",
                ),
            ]
        )
        if has_bias:
            body_nodes.append(
                helper.make_node(
                    "Add",
                    inputs=[y_scaled, orig.input[2]],
                    outputs=[orig.output[0]],
                    name=f"{site_id}_c{cand_idx}_n{idx}_bias_add",
                )
            )

    if lowered == 0:
        return None

    return helper.make_graph(
        nodes=[*shared_nodes, *body_nodes],
        name=f"{site_id}_c{cand_idx}_int8_dynamic",
        inputs=list(src_graph.input),
        outputs=list(src_graph.output),
        initializer=extra_initializers,
    )


def _build_whole_site_int8_static_qdq_candidate(
    src_graph: GraphProto,
    *,
    base_weights: Mapping[str, torch.Tensor],
    recipe_table: dict[str, WeightRecipe],
    site_recipes: dict[str, WeightRecipe],
    site_id: str,
    cand_idx: int,
    act_input_names: Sequence[str] = (),
    act_ranges: Mapping[str, tuple[float, float]] | None = None,
    qdq_symmetry: str = "symmetric_per_channel",
    act_samples: Mapping[str, Sequence[np.ndarray]] | None = None,
    extra_outer_weights: dict[str, torch.Tensor] | None = None,
) -> GraphProto | None:
    """Build a static activation + per-channel weight INT8 QDQ candidate (for OpenVINO LPT / TRT)."""
    if not any(n.op_type in _INT8_QDQ_ELIGIBLE_OPS for n in src_graph.node):
        return None
    if any(n.op_type in _PRECISION_UNSAFE_OPS for n in src_graph.node):
        return None

    transpose_map = _const_weight_transpose_map(src_graph, base_weights)
    # Map subgraph-local input names (e.g. ``g0_in_0``) back to outer FX node names
    # so calibrated activation ranges attach accurately to every site entry.
    local_to_outer_act: dict[str, str] = {
        inp.name: outer_name
        for inp, outer_name in zip(src_graph.input, act_input_names)
    }

    dq_cache: dict[tuple[str, int, tuple[int, ...] | None], str] = {}
    act_qdq_cache: dict[str, str] = {}
    dq_nodes: list[NodeProto] = []
    body_nodes: list[NodeProto] = []
    extra_initializers: list[TensorProto] = []
    w_counter = 0
    a_counter = 0
    asymmetric = qdq_symmetry in ("asymmetric_static", "symmetric_weight_asymmetric_act")

    def _compute_act_scale_zp(
        lo: float,
        hi: float,
        samples: Sequence[np.ndarray] | None = None,
    ) -> tuple[float, np.ndarray]:
        eff_lo, eff_hi = lo, hi
        if samples is not None and len(samples) >= 4:
            # Outlier-resistant 99.995% percentile activation range across multi-sample calibration.
            chunks = [
                np.abs(np.asarray(s, dtype=np.float32).ravel())
                for s in samples
                if np.asarray(s).size > 0 and np.isfinite(np.asarray(s, dtype=np.float32)).all()
            ]
            if chunks:
                flat_abs = np.concatenate(chunks)
                if flat_abs.size > 0:
                    p_abs = float(np.percentile(flat_abs, 99.995))
                    if math.isfinite(p_abs) and p_abs > 0.0:
                        eff_lo = max(eff_lo, -p_abs)
                        eff_hi = min(eff_hi, p_abs)
        if asymmetric:
            lo_a = min(eff_lo, 0.0)
            hi_a = max(eff_hi, 0.0)
            scale_val = max((hi_a - lo_a) / 255.0, 1e-8)
            zp_arr = np.array(int(np.clip(round(-lo_a / scale_val), 0, 255)), dtype=np.uint8)
        else:
            scale_val = max(max(abs(eff_lo), abs(eff_hi)) / 127.0, 1e-8)
            zp_arr = np.array(0, dtype=np.int8)
        return scale_val, zp_arr

    for n_idx, orig in enumerate(src_graph.node):
        cloned = NodeProto()
        cloned.CopyFrom(orig)
        cloned.name = f"{site_id}_c{cand_idx}_{orig.name or f'op_{n_idx}'}_sqdq"
        is_depthwise_conv = orig.op_type == "Conv" and _gemm_attr_int(orig, "group", 1) > 1
        if (
            not is_depthwise_conv
            and orig.op_type in _INT8_QDQ_ELIGIBLE_OPS
            and len(orig.input) >= 2
            and orig.input[1]
        ):
            w_input = orig.input[1]
            trans_entry = transpose_map.get(w_input) if orig.op_type == "MatMul" else None
            w_name = trans_entry[0] if trans_entry is not None else w_input
            t = base_weights.get(w_name)
            if t is not None and t.dtype == torch.float32:
                axis = 0 if trans_entry is not None else _int8_qdq_weight_axis(orig, t)
                if axis is not None:
                    a_name = orig.input[0]
                    outer_a_name = local_to_outer_act.get(a_name, a_name)
                    sq_scale: np.ndarray | None = None
                    sq_samples: Sequence[np.ndarray] | None = None
                    w_in_ch_axis = 0
                    a_ch_axis = -1
                    if act_samples:
                        sq_samples = act_samples.get(outer_a_name) or act_samples.get(a_name)
                        if sq_samples:
                            if orig.op_type == "Conv":
                                w_in_ch_axis = 1
                                a_ch_axis = 1
                            elif orig.op_type == "ConvTranspose":
                                w_in_ch_axis = 0
                                a_ch_axis = 1
                            elif trans_entry is not None:
                                w_in_ch_axis = 1
                            elif orig.op_type == "Gemm":
                                w_in_ch_axis = 1 if _gemm_attr_int(orig, "transB", 0) == 1 else 0
                            act_max = _compute_per_channel_abs_max(sq_samples, a_ch_axis)
                            if act_max is not None:
                                sq_scale = _compute_smoothquant_scales(
                                    act_max, t.detach().cpu().numpy(), w_in_ch_axis
                                )

                    if sq_scale is not None and sq_samples is not None:
                        inv_s = (1.0 / sq_scale).astype(np.float32)
                        inv_s_bcast = (
                            inv_s.reshape(1, -1, *([1] * max(t.ndim - 2, 0)))
                            if orig.op_type in ("Conv", "ConvTranspose")
                            else inv_s
                        )
                        lo_s, hi_s = float("inf"), float("-inf")
                        for sample in sq_samples:
                            arr_f = np.asarray(sample, dtype=np.float32)
                            if arr_f.size == 0 or not np.isfinite(arr_f).all():
                                continue
                            sm = arr_f * inv_s_bcast
                            if np.isfinite(sm).all():
                                lo_s = min(lo_s, float(sm.min()))
                                hi_s = max(hi_s, float(sm.max()))
                        if not (math.isfinite(lo_s) and math.isfinite(hi_s)):
                            lo_s, hi_s = (act_ranges or {}).get(outer_a_name, (-1.0, 1.0))
                        smoothed_list: list[np.ndarray] | None = None
                        if len(sq_samples) >= 4:
                            smoothed_list = [
                                np.asarray(sample, dtype=np.float32) * inv_s_bcast
                                for sample in sq_samples
                                if np.asarray(sample).size > 0
                                and np.isfinite(np.asarray(sample, dtype=np.float32)).all()
                            ]
                        a_scale_val, a_zp_arr = _compute_act_scale_zp(lo_s, hi_s, smoothed_list)

                        a_idx = a_counter
                        a_counter += 1
                        inv_s_name = f"{site_id}_c{cand_idx}_a{a_idx}_sq_inv_s"
                        s_name = f"{site_id}_c{cand_idx}_a{a_idx}_sq_s_vec"
                        a_sm_name = f"{site_id}_c{cand_idx}_a{a_idx}_sq_sm"
                        a_s_name = f"{site_id}_c{cand_idx}_a{a_idx}_s"
                        a_zp_name = f"{site_id}_c{cand_idx}_a{a_idx}_zp"
                        a_q_name = f"{site_id}_c{cand_idx}_a{a_idx}_q"
                        a_dq = f"{site_id}_c{cand_idx}_a{a_idx}_dq"
                        if extra_outer_weights is not None:
                            extra_outer_weights[inv_s_name] = torch.from_numpy(inv_s_bcast.copy())
                            extra_outer_weights[s_name] = torch.from_numpy(sq_scale.astype(np.float32).copy())
                        else:
                            extra_initializers.append(numpy_helper.from_array(inv_s_bcast, name=inv_s_name))
                            extra_initializers.append(numpy_helper.from_array(sq_scale.astype(np.float32), name=s_name))
                        body_nodes.extend(
                            [
                                helper.make_node(
                                    "Mul",
                                    inputs=[a_name, inv_s_name],
                                    outputs=[a_sm_name],
                                    name=f"{site_id}_c{cand_idx}_a{a_idx}_sq_mul",
                                ),
                                helper.make_node(
                                    "Constant",
                                    inputs=[],
                                    outputs=[a_s_name],
                                    name=f"{site_id}_c{cand_idx}_a{a_idx}_s_const",
                                    value=numpy_helper.from_array(
                                        np.array(a_scale_val, dtype=np.float32), name=a_s_name
                                    ),
                                ),
                                helper.make_node(
                                    "Constant",
                                    inputs=[],
                                    outputs=[a_zp_name],
                                    name=f"{site_id}_c{cand_idx}_a{a_idx}_zp_const",
                                    value=numpy_helper.from_array(a_zp_arr, name=a_zp_name),
                                ),
                                helper.make_node(
                                    "QuantizeLinear",
                                    inputs=[a_sm_name, a_s_name, a_zp_name],
                                    outputs=[a_q_name],
                                    name=f"{site_id}_c{cand_idx}_a{a_idx}_q_node",
                                ),
                                helper.make_node(
                                    "DequantizeLinear",
                                    inputs=[a_q_name, a_s_name, a_zp_name],
                                    outputs=[a_dq],
                                    name=f"{site_id}_c{cand_idx}_a{a_idx}_dq_node",
                                ),
                            ]
                        )
                        cloned.input[0] = a_dq

                        idx = w_counter
                        w_counter += 1
                        sm_name = f"__ponnx_w_{site_id}_c{cand_idx}_sq_{idx}"
                        sm_recipe = WeightRecipe(
                            op="w_scale",
                            inputs=(w_name, s_name),
                            params={"axis": w_in_ch_axis},
                        )
                        recipe_table[sm_name] = sm_recipe
                        site_recipes[sm_name] = sm_recipe
                        # Pre-transpose MatMul weights before quantization so DequantizeLinear
                        # feeds MatMul directly without a fusion-breaking Transpose in between.
                        if trans_entry is not None:
                            t_perm = list(trans_entry[1])
                            q_src_name = f"__ponnx_w_{site_id}_c{cand_idx}_sq_t_{idx}"
                            t_recipe = WeightRecipe(
                                op="w_transpose",
                                inputs=(sm_name,),
                                params={"perm": t_perm},
                            )
                            recipe_table[q_src_name] = t_recipe
                            site_recipes[q_src_name] = t_recipe
                            q_axis = 1
                            num_channels = int(t.shape[t_perm[1]]) if len(t_perm) > 1 else int(t.shape[axis])
                        else:
                            q_src_name = sm_name
                            q_axis = axis
                            num_channels = int(t.shape[axis])
                        w_q_name = f"__ponnx_w_{site_id}_c{cand_idx}_sq_q_{idx}"
                        w_scale_name = f"__ponnx_w_{site_id}_c{cand_idx}_sq_s_{idx}"
                        q_params = {"axis": q_axis, "qdq_safe": True}
                        q_recipe = WeightRecipe(op="w_quant_int8", inputs=(q_src_name,), params=q_params)
                        s_recipe = WeightRecipe(op="w_quant_int8_scale", inputs=(q_src_name,), params=q_params)
                        recipe_table[w_q_name] = q_recipe
                        site_recipes[w_q_name] = q_recipe
                        recipe_table[w_scale_name] = s_recipe
                        site_recipes[w_scale_name] = s_recipe
                        zp_name = f"{site_id}_c{cand_idx}_w{idx}_sqdq_zp"
                        dq_out_name = f"{site_id}_c{cand_idx}_w{idx}_sqdq_out"
                        dq_nodes.extend(
                            [
                                helper.make_node(
                                    "Constant",
                                    inputs=[],
                                    outputs=[zp_name],
                                    name=f"{site_id}_c{cand_idx}_w{idx}_sqdq_zp_const",
                                    value=numpy_helper.from_array(
                                        np.zeros((num_channels,), dtype=np.int8), name=zp_name
                                    ),
                                ),
                                helper.make_node(
                                    "DequantizeLinear",
                                    inputs=[w_q_name, w_scale_name, zp_name],
                                    outputs=[dq_out_name],
                                    name=f"{site_id}_c{cand_idx}_w{idx}_sqdq_dq",
                                    axis=q_axis,
                                ),
                            ]
                        )
                        cloned.input[1] = dq_out_name
                        body_nodes.append(cloned)
                        continue

                    # Insert calibrated activation Q/DQ pair once per activation tensor.
                    a_dq = act_qdq_cache.get(a_name)
                    if a_dq is None:
                        a_idx = a_counter
                        a_counter += 1
                        lo, hi = (act_ranges or {}).get(outer_a_name, (-1.0, 1.0))
                        raw_a_samples = (
                            (act_samples.get(outer_a_name) or act_samples.get(a_name))
                            if act_samples
                            else None
                        )
                        a_scale_val, a_zp_arr = _compute_act_scale_zp(lo, hi, raw_a_samples)
                        a_s_name = f"{site_id}_c{cand_idx}_a{a_idx}_s"
                        a_zp_name = f"{site_id}_c{cand_idx}_a{a_idx}_zp"
                        a_q_name = f"{site_id}_c{cand_idx}_a{a_idx}_q"
                        a_dq = f"{site_id}_c{cand_idx}_a{a_idx}_dq"
                        # Emit activation Q/DQ inline right before its first consumer so
                        # internal producers (e.g. LayerNormalization) stay topologically sorted.
                        body_nodes.extend(
                            [
                                helper.make_node(
                                    "Constant",
                                    inputs=[],
                                    outputs=[a_s_name],
                                    name=f"{site_id}_c{cand_idx}_a{a_idx}_s_const",
                                    value=numpy_helper.from_array(np.array(a_scale_val, dtype=np.float32), name=a_s_name),
                                ),
                                helper.make_node(
                                    "Constant",
                                    inputs=[],
                                    outputs=[a_zp_name],
                                    name=f"{site_id}_c{cand_idx}_a{a_idx}_zp_const",
                                    value=numpy_helper.from_array(a_zp_arr, name=a_zp_name),
                                ),
                                helper.make_node(
                                    "QuantizeLinear",
                                    inputs=[a_name, a_s_name, a_zp_name],
                                    outputs=[a_q_name],
                                    name=f"{site_id}_c{cand_idx}_a{a_idx}_q_node",
                                ),
                                helper.make_node(
                                    "DequantizeLinear",
                                    inputs=[a_q_name, a_s_name, a_zp_name],
                                    outputs=[a_dq],
                                    name=f"{site_id}_c{cand_idx}_a{a_idx}_dq_node",
                                ),
                            ]
                        )
                        act_qdq_cache[a_name] = a_dq
                    cloned.input[0] = a_dq

                    t_perm_key = tuple(trans_entry[1]) if trans_entry is not None else None
                    q_axis = 1 if trans_entry is not None else axis
                    key = (w_name, q_axis, t_perm_key)
                    dq_out_name = dq_cache.get(key)
                    if dq_out_name is None:
                        idx = w_counter
                        w_counter += 1
                        if trans_entry is not None:
                            t_perm = list(trans_entry[1])
                            q_src_name = f"__ponnx_w_{site_id}_c{cand_idx}_sqdq_t_{idx}"
                            t_recipe = WeightRecipe(
                                op="w_transpose",
                                inputs=(w_name,),
                                params={"perm": t_perm},
                            )
                            recipe_table[q_src_name] = t_recipe
                            site_recipes[q_src_name] = t_recipe
                            num_channels = int(t.shape[t_perm[1]]) if len(t_perm) > 1 else int(t.shape[axis])
                        else:
                            q_src_name = w_name
                            num_channels = int(t.shape[axis])
                        w_q_name = f"__ponnx_w_{site_id}_c{cand_idx}_sqdq_q_{idx}"
                        w_scale_name = f"__ponnx_w_{site_id}_c{cand_idx}_sqdq_s_{idx}"
                        zp_name = f"{site_id}_c{cand_idx}_w{idx}_sqdq_zp"
                        dq_out_name = f"{site_id}_c{cand_idx}_w{idx}_sqdq_out"
                        params = {"axis": q_axis, "qdq_safe": True}
                        q_recipe = WeightRecipe(op="w_quant_int8", inputs=(q_src_name,), params=params)
                        s_recipe = WeightRecipe(op="w_quant_int8_scale", inputs=(q_src_name,), params=params)
                        recipe_table[w_q_name] = q_recipe
                        site_recipes[w_q_name] = q_recipe
                        recipe_table[w_scale_name] = s_recipe
                        site_recipes[w_scale_name] = s_recipe

                        dq_nodes.extend(
                            [
                                helper.make_node(
                                    "Constant",
                                    inputs=[],
                                    outputs=[zp_name],
                                    name=f"{site_id}_c{cand_idx}_w{idx}_sqdq_zp_const",
                                    value=numpy_helper.from_array(np.zeros((num_channels,), dtype=np.int8), name=zp_name),
                                ),
                                helper.make_node(
                                    "DequantizeLinear",
                                    inputs=[w_q_name, w_scale_name, zp_name],
                                    outputs=[dq_out_name],
                                    name=f"{site_id}_c{cand_idx}_w{idx}_sqdq_dq",
                                    axis=q_axis,
                                ),
                            ]
                        )
                        dq_cache[key] = dq_out_name
                    cloned.input[1] = dq_out_name
        body_nodes.append(cloned)

    if not dq_nodes:
        return None

    return helper.make_graph(
        nodes=[*dq_nodes, *body_nodes],
        name=f"{site_id}_c{cand_idx}_int8_static_qdq",
        inputs=list(src_graph.input),
        outputs=list(src_graph.output),
        initializer=extra_initializers,
    )


_PURE_CONST_FOLD_OPS: frozenset[str] = frozenset(
    {
        "Add",
        "Sub",
        "Mul",
        "Div",
        "Where",
        "Equal",
        "Reshape",
        "Unsqueeze",
        "Squeeze",
        "Expand",
        "Cast",
        "Slice",
        "Concat",
        "Transpose",
    }
)
_MAX_CONST_FOLD_BYTES = 16 * 1024 * 1024
_SMOOTHQUANT_OUTLIER_RATIO = 4.0
_SMOOTHQUANT_ALPHA = 0.5


def _canon_hashable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return tuple(sorted((str(k), _canon_hashable(v)) for k, v in value.items()))
    if isinstance(value, (list, tuple)):
        return tuple(_canon_hashable(v) for v in value)
    return value


def _tensor_proto_raw_bytes(tp: TensorProto) -> bytes:
    if tp.HasField("raw_data"):
        return bytes(tp.raw_data)
    if tp.data_location == TensorProto.EXTERNAL:
        ext = tuple(sorted((e.key, e.value) for e in tp.external_data))
        return repr(ext).encode("utf-8")
    return numpy_helper.to_array(tp).tobytes()


def _canonical_graph_signature(
    graph: GraphProto,
    recipe_table: Mapping[str, WeightRecipe] | None = None,
) -> tuple[Any, ...]:
    """Return a prefix-insensitive structural signature for candidate deduplication."""
    name_map: dict[str, Any] = {vi.name: ("in", idx) for idx, vi in enumerate(graph.input)}
    init_sigs: dict[str, Any] = {}
    for init in graph.initializer:
        init_sigs[init.name] = (
            "init",
            int(init.data_type),
            tuple(int(d) for d in init.dims),
            _tensor_proto_raw_bytes(init),
        )

    def _canon_recipe(name: str, seen: frozenset[str] = frozenset()) -> Any:
        if recipe_table is None or name not in recipe_table or name in seen:
            return ("ref", name)
        rec = recipe_table[name]
        nxt_seen = seen | {name}
        return (
            "recipe",
            rec.op,
            _canon_hashable(rec.params),
            tuple(_canon_recipe(inp, nxt_seen) for inp in rec.inputs),
        )

    def _canon_name(name: str) -> Any:
        if not name:
            return ""
        if name in name_map:
            return name_map[name]
        if name in init_sigs:
            return init_sigs[name]
        return _canon_recipe(name)

    node_sigs: list[Any] = []
    for n_idx, node in enumerate(graph.node):
        canon_inputs = tuple(_canon_name(inp) for inp in node.input)
        canon_attrs: list[Any] = []
        for attr in sorted(node.attribute, key=lambda a: a.name):
            if attr.type == onnx.AttributeProto.TENSOR:
                canon_attrs.append(
                    (
                        attr.name,
                        "tensor",
                        int(attr.t.data_type),
                        tuple(int(d) for d in attr.t.dims),
                        _tensor_proto_raw_bytes(attr.t),
                    )
                )
            elif attr.type == onnx.AttributeProto.INT:
                canon_attrs.append((attr.name, "int", int(attr.i)))
            elif attr.type == onnx.AttributeProto.INTS:
                canon_attrs.append((attr.name, "ints", tuple(int(v) for v in attr.ints)))
            elif attr.type == onnx.AttributeProto.FLOAT:
                canon_attrs.append((attr.name, "float", float(attr.f)))
            elif attr.type == onnx.AttributeProto.FLOATS:
                canon_attrs.append((attr.name, "floats", tuple(float(v) for v in attr.floats)))
            elif attr.type == onnx.AttributeProto.STRING:
                canon_attrs.append((attr.name, "str", bytes(attr.s)))
            elif attr.type == onnx.AttributeProto.STRINGS:
                canon_attrs.append((attr.name, "strs", tuple(bytes(v) for v in attr.strings)))
            else:
                canon_attrs.append((attr.name, int(attr.type), attr.SerializeToString()))
        for o_idx, out in enumerate(node.output):
            if out:
                name_map[out] = ("v", n_idx, o_idx)
        node_sigs.append((node.domain, node.op_type, canon_inputs, len(node.output), tuple(canon_attrs)))

    in_types = tuple(int(vi.type.tensor_type.elem_type) for vi in graph.input)
    out_types = tuple(int(vo.type.tensor_type.elem_type) for vo in graph.output)
    out_refs = tuple(_canon_name(vo.name) for vo in graph.output)
    return (in_types, out_types, tuple(node_sigs), out_refs)


def _node_int_attr(node: NodeProto, name: str, default: int | None = None) -> int | None:
    for attr in node.attribute:
        if attr.name == name:
            return int(attr.i)
    return default


def _node_ints_attr(node: NodeProto, name: str) -> list[int] | None:
    for attr in node.attribute:
        if attr.name == name:
            return [int(v) for v in attr.ints]
    return None


def _eval_const_node(
    node: NodeProto,
    const_env: Mapping[str, np.ndarray],
    *,
    max_output_bytes: int,
) -> np.ndarray | None:
    """Evaluate a single pure-constant ONNX node in numpy within *max_output_bytes*."""
    op = node.op_type
    inputs: list[np.ndarray | None] = [
        const_env[inp] if inp else None for inp in node.input
    ]

    def _check_bytes(shape: tuple[int, ...], itemsize: int) -> bool:
        numel = math.prod(shape) if shape else 1
        return numel * itemsize <= max_output_bytes

    try:
        if op in ("Add", "Sub", "Mul", "Div", "Equal"):
            if len(inputs) < 2 or inputs[0] is None or inputs[1] is None:
                return None
            a, b = inputs[0], inputs[1]
            out_shape = np.broadcast_shapes(a.shape, b.shape)
            itemsize = max(a.dtype.itemsize, b.dtype.itemsize)
            if not _check_bytes(out_shape, itemsize):
                return None
            if op == "Add":
                res = np.add(a, b)
            elif op == "Sub":
                res = np.subtract(a, b)
            elif op == "Mul":
                res = np.multiply(a, b)
            elif op == "Div":
                if np.issubdtype(a.dtype, np.integer) and np.issubdtype(b.dtype, np.integer):
                    if np.any(b == 0):
                        return None
                    res = np.trunc(a / b).astype(a.dtype)
                else:
                    res = np.divide(a, b)
            else:
                res = np.equal(a, b)
        elif op == "Where":
            if len(inputs) < 3 or any(x is None for x in inputs[:3]):
                return None
            cond, x, y = inputs[0], inputs[1], inputs[2]
            assert cond is not None and x is not None and y is not None
            out_shape = np.broadcast_shapes(cond.shape, x.shape, y.shape)
            itemsize = max(x.dtype.itemsize, y.dtype.itemsize)
            if not _check_bytes(out_shape, itemsize):
                return None
            res = np.where(cond.astype(bool), x, y)
        elif op == "Reshape":
            if len(inputs) < 2 or inputs[0] is None or inputs[1] is None:
                return None
            data = inputs[0]
            raw_shape = [int(d) for d in np.asarray(inputs[1]).reshape(-1).tolist()]
            allowzero = _node_int_attr(node, "allowzero", 0) or 0
            if allowzero == 0:
                raw_shape = [
                    int(data.shape[i]) if d == 0 and i < data.ndim else d
                    for i, d in enumerate(raw_shape)
                ]
            res = data.reshape(tuple(raw_shape))
        elif op == "Unsqueeze":
            if not inputs or inputs[0] is None:
                return None
            data = inputs[0]
            if len(inputs) >= 2 and inputs[1] is not None:
                axes = [int(a) for a in np.asarray(inputs[1]).reshape(-1).tolist()]
            else:
                attr_axes = _node_ints_attr(node, "axes")
                if attr_axes is None:
                    return None
                axes = attr_axes
            out_rank = data.ndim + len(axes)
            norm_axes = [a + out_rank if a < 0 else a for a in axes]
            if len(set(norm_axes)) != len(norm_axes) or any(a < 0 or a >= out_rank for a in norm_axes):
                return None
            res = data
            for ax in sorted(norm_axes):
                res = np.expand_dims(res, axis=ax)
        elif op == "Squeeze":
            if not inputs or inputs[0] is None:
                return None
            data = inputs[0]
            if len(inputs) >= 2 and inputs[1] is not None:
                axes = [int(a) for a in np.asarray(inputs[1]).reshape(-1).tolist()]
            else:
                axes = _node_ints_attr(node, "axes") or []
            if axes:
                norm_axes = [a + data.ndim if a < 0 else a for a in axes]
                if len(set(norm_axes)) != len(norm_axes) or any(a < 0 or a >= data.ndim for a in norm_axes):
                    return None
                res = np.squeeze(data, axis=tuple(norm_axes))
            else:
                res = np.squeeze(data)
        elif op == "Expand":
            if len(inputs) < 2 or inputs[0] is None or inputs[1] is None:
                return None
            data = inputs[0]
            target_shape = tuple(int(d) for d in np.asarray(inputs[1]).reshape(-1).tolist())
            out_shape = np.broadcast_shapes(data.shape, target_shape)
            if not _check_bytes(out_shape, data.dtype.itemsize):
                return None
            res = np.broadcast_to(data, out_shape).copy()
        elif op == "Cast":
            if not inputs or inputs[0] is None:
                return None
            to_type = _node_int_attr(node, "to")
            if to_type is None or to_type == TensorProto.BFLOAT16:
                return None
            np_dtype = helper.tensor_dtype_to_np_dtype(to_type)
            if not _check_bytes(inputs[0].shape, np.dtype(np_dtype).itemsize):
                return None
            res = inputs[0].astype(np_dtype)
        elif op == "Slice":
            if not inputs or inputs[0] is None:
                return None
            data = inputs[0]
            if len(inputs) >= 3 and inputs[1] is not None and inputs[2] is not None:
                starts = [int(v) for v in np.asarray(inputs[1]).reshape(-1).tolist()]
                ends = [int(v) for v in np.asarray(inputs[2]).reshape(-1).tolist()]
                axes = (
                    [int(v) for v in np.asarray(inputs[3]).reshape(-1).tolist()]
                    if len(inputs) >= 4 and inputs[3] is not None
                    else list(range(len(starts)))
                )
                steps = (
                    [int(v) for v in np.asarray(inputs[4]).reshape(-1).tolist()]
                    if len(inputs) >= 5 and inputs[4] is not None
                    else [1] * len(starts)
                )
            else:
                s_attr = _node_ints_attr(node, "starts")
                e_attr = _node_ints_attr(node, "ends")
                if s_attr is None or e_attr is None:
                    return None
                starts, ends = s_attr, e_attr
                axes = _node_ints_attr(node, "axes") or list(range(len(starts)))
                steps = [1] * len(starts)
            if not (len(starts) == len(ends) == len(axes) == len(steps)):
                return None
            slices: list[slice] = [slice(None)] * data.ndim
            for start, end, axis, step in zip(starts, ends, axes, steps):
                if step == 0:
                    return None
                ax = axis + data.ndim if axis < 0 else axis
                if ax < 0 or ax >= data.ndim:
                    return None
                dim_len = data.shape[ax]
                s_val = start + dim_len if start < 0 else start
                e_val = end + dim_len if end < 0 else end
                if step > 0:
                    s_val = max(0, min(s_val, dim_len))
                    e_val = max(0, min(e_val, dim_len))
                    slices[ax] = slice(s_val, e_val, step)
                else:
                    s_val = max(-1, min(s_val, dim_len - 1))
                    e_val = max(-1, min(e_val, dim_len - 1))
                    slices[ax] = slice(s_val, None if e_val == -1 else e_val, step)
            res = np.ascontiguousarray(data[tuple(slices)])
        elif op == "Concat":
            valid_inputs = [arr for arr in inputs if arr is not None]
            if not valid_inputs or len(valid_inputs) != len(inputs):
                return None
            axis = _node_int_attr(node, "axis", 0) or 0
            ndim = valid_inputs[0].ndim
            ax = axis + ndim if axis < 0 else axis
            if ax < 0 or ax >= ndim:
                return None
            out_shape_list = list(valid_inputs[0].shape)
            out_shape_list[ax] = sum(arr.shape[ax] for arr in valid_inputs)
            if not _check_bytes(tuple(out_shape_list), valid_inputs[0].dtype.itemsize):
                return None
            res = np.concatenate(valid_inputs, axis=ax)
        elif op == "Transpose":
            if not inputs or inputs[0] is None:
                return None
            data = inputs[0]
            perm = _node_ints_attr(node, "perm")
            if perm is None:
                perm = list(reversed(range(data.ndim)))
            elif len(perm) != data.ndim:
                return None
            res = np.ascontiguousarray(np.transpose(data, axes=tuple(perm)))
        else:
            return None
    except (TypeError, ValueError, ZeroDivisionError, OverflowError):
        return None

    out_arr = np.ascontiguousarray(res)
    if out_arr.nbytes > max_output_bytes:
        return None
    return out_arr


def _fold_pure_constant_subgraphs(
    graph: GraphProto,
    *,
    max_output_bytes: int = _MAX_CONST_FOLD_BYTES,
) -> GraphProto:
    """Fold pure-constant subgraphs into static inline initializers before FP16/BF16 casting.

    Only evaluates nodes in ``_PURE_CONST_FOLD_OPS`` whose non-empty inputs all
    originate from inline initializers or inline ``Constant`` nodes (never loads
    external tensors or folds outputs exceeding *max_output_bytes*).
    """
    const_env: dict[str, np.ndarray] = {}
    for init in graph.initializer:
        if (
            init.name
            and init.data_location != TensorProto.EXTERNAL
            and init.data_type != TensorProto.BFLOAT16
        ):
            const_env[init.name] = np.array(numpy_helper.to_array(init), copy=True)

    const_node_idxs: set[int] = set()
    for idx, node in enumerate(graph.node):
        if node.op_type == "Constant" and node.domain in ("", "ai.onnx") and len(node.output) == 1 and node.output[0]:
            for attr in node.attribute:
                if (
                    attr.name == "value"
                    and attr.type == onnx.AttributeProto.TENSOR
                    and attr.t.data_location != TensorProto.EXTERNAL
                    and attr.t.data_type != TensorProto.BFLOAT16
                ):
                    const_env[node.output[0]] = np.array(numpy_helper.to_array(attr.t), copy=True)
                    const_node_idxs.add(idx)
                    break

    if not const_env:
        return graph

    graph_output_names = {vo.name for vo in graph.output if vo.name}
    folded_idxs: set[int] = set()
    folded_outputs: dict[str, np.ndarray] = {}

    changed = True
    while changed:
        changed = False
        for idx, node in enumerate(graph.node):
            if idx in folded_idxs or idx in const_node_idxs:
                continue
            if node.domain not in ("", "ai.onnx") or node.op_type not in _PURE_CONST_FOLD_OPS:
                continue
            if len(node.output) != 1 or not node.output[0]:
                continue
            out_name = node.output[0]
            if out_name in graph_output_names:
                continue
            if not all(inp in const_env for inp in node.input if inp):
                continue
            val = _eval_const_node(node, const_env, max_output_bytes=max_output_bytes)
            if val is None:
                continue
            const_env[out_name] = val
            folded_outputs[out_name] = val
            folded_idxs.add(idx)
            changed = True

    if not folded_idxs:
        return graph

    used_by_non_const: set[str] = set(graph_output_names)
    for idx, node in enumerate(graph.node):
        if idx in folded_idxs or idx in const_node_idxs:
            continue
        for inp in node.input:
            if inp:
                used_by_non_const.add(inp)

    kept_nodes = [
        node
        for idx, node in enumerate(graph.node)
        if idx not in folded_idxs
        and not (idx in const_node_idxs and node.output[0] not in used_by_non_const)
    ]

    kept_initializers: list[TensorProto] = []
    for init in graph.initializer:
        if init.data_location == TensorProto.EXTERNAL or init.name in used_by_non_const:
            init_copy = TensorProto()
            init_copy.CopyFrom(init)
            kept_initializers.append(init_copy)

    existing_init_names = {init.name for init in kept_initializers}
    for out_name, arr in folded_outputs.items():
        if out_name in used_by_non_const and out_name not in existing_init_names:
            kept_initializers.append(numpy_helper.from_array(np.ascontiguousarray(arr), name=out_name))
            existing_init_names.add(out_name)

    return helper.make_graph(
        nodes=kept_nodes,
        name=graph.name,
        inputs=list(graph.input),
        outputs=list(graph.output),
        initializer=kept_initializers,
        value_info=list(graph.value_info),
    )


def _compute_per_channel_abs_max(
    samples: Sequence[np.ndarray],
    channel_axis: int,
) -> np.ndarray | None:
    """Compute per-channel abs-max across calibration activation samples."""
    abs_max: np.ndarray | None = None
    for sample in samples:
        arr = np.asarray(sample, dtype=np.float32)
        if arr.size == 0 or arr.ndim == 0 or not np.isfinite(arr).all():
            continue
        ax = channel_axis + arr.ndim if channel_axis < 0 else channel_axis
        if ax < 0 or ax >= arr.ndim:
            continue
        reduce_axes = tuple(i for i in range(arr.ndim) if i != ax)
        ch_max = np.max(np.abs(arr), axis=reduce_axes) if reduce_axes else np.abs(arr)
        if abs_max is None:
            abs_max = ch_max.astype(np.float32, copy=True)
        elif ch_max.shape == abs_max.shape:
            abs_max = np.maximum(abs_max, ch_max)
        else:
            return None
    return abs_max


def _compute_smoothquant_scales(
    act_max: np.ndarray,
    w_arr: np.ndarray,
    w_in_ch_axis: int,
    *,
    alpha: float = _SMOOTHQUANT_ALPHA,
    outlier_ratio: float = _SMOOTHQUANT_OUTLIER_RATIO,
) -> np.ndarray | None:
    """Compute SmoothQuant (``alpha=0.5``) per-channel migration scales when outliers exist."""
    if act_max.ndim != 1 or act_max.size == 0 or w_arr.ndim < 2:
        return None
    ax = w_in_ch_axis + w_arr.ndim if w_in_ch_axis < 0 else w_in_ch_axis
    if ax < 0 or ax >= w_arr.ndim or w_arr.shape[ax] != act_max.shape[0]:
        return None
    abs_act = np.abs(act_max.astype(np.float32))
    if not np.isfinite(abs_act).all():
        return None
    med = float(np.median(abs_act))
    ratio = float(np.max(abs_act)) / max(med, 1e-8)
    if ratio <= outlier_ratio:
        return None
    reduce_axes = tuple(i for i in range(w_arr.ndim) if i != ax)
    w_max = np.max(np.abs(w_arr.astype(np.float32)), axis=reduce_axes)
    a_pow = np.power(np.maximum(abs_act, 0.0), alpha)
    w_pow = np.maximum(np.power(np.maximum(w_max, 0.0), 1.0 - alpha), 1e-5)
    s = np.clip(a_pow / w_pow, 1e-3, 1e3).astype(np.float32)
    return s if np.isfinite(s).all() else None


def _quantize_smoothed_weight_qdq_safe(
    w_torch: torch.Tensor,
    scale_vec: np.ndarray,
    w_in_ch_axis: int,
    q_axis: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply SmoothQuant scale along *w_in_ch_axis* and quantize per *q_axis* (QDQ-safe)."""
    from markat.quantization.ops import (
        _per_out_channel_qdq_weight_amax,
        _quantize_per_out_channel,
    )

    s_t = torch.from_numpy(np.ascontiguousarray(scale_vec, dtype=np.float32)).to(
        dtype=w_torch.dtype, device=w_torch.device
    )
    view_shape = [1] * w_torch.ndim
    ax = w_in_ch_axis + w_torch.ndim if w_in_ch_axis < 0 else w_in_ch_axis
    view_shape[ax] = s_t.shape[0]
    w_smoothed = w_torch * s_t.reshape(view_shape)
    w_moved = w_smoothed.movedim(q_axis, 0).contiguous() if q_axis != 0 else w_smoothed
    amax = _per_out_channel_qdq_weight_amax(w_moved)
    w_scale = (amax / 127.0).clamp(min=1e-12).to(torch.float32)
    q_moved = _quantize_per_out_channel(w_moved, w_scale, -127, 127)
    w_q = q_moved.movedim(0, q_axis).contiguous() if q_axis != 0 else q_moved
    return w_q, w_scale


def _collect_fp16_norm_fp32_subgraph(
    nodes: Sequence[NodeProto],
) -> tuple[set[int], set[str]]:
    """Identify RMSNorm variance-reduction subgraphs that must stay FP32 inside FP16 sites.

    Matches ``Pow(x, 2) -> ReduceMean -> [Add(eps)] -> Sqrt -> [Reciprocal]`` (and
    the ``Mul`` pairing ``x`` with ``Reciprocal`` when present). On LLMs such as
    SmolLM2-135M (residual peaks > 25,000), squaring ``x`` in IEEE FP16 overflows
    65,504 to ``Inf``. Returning ``(fp32_node_indices, fp32_const_outputs)`` lets
    ``_build_whole_site_precision_candidate`` fence only those ops in FP32 while
    keeping all ``MatMul``/``Conv``/``SDPA`` compute in FP16.
    """
    consumers: dict[str, list[int]] = {}
    producer_idx: dict[str, int] = {}
    for idx, node in enumerate(nodes):
        for out in node.output:
            if out:
                producer_idx[out] = idx
        for inp in node.input:
            if inp:
                consumers.setdefault(inp, []).append(idx)

    fp32_indices: set[int] = set()
    for idx, node in enumerate(nodes):
        if node.op_type != "Pow" or not node.output:
            continue
        rm_hits = [ci for ci in consumers.get(node.output[0], ()) if nodes[ci].op_type == "ReduceMean"]
        if not rm_hits:
            continue
        chain: list[int] = [idx]
        matched_norm = False
        for rm_idx in rm_hits:
            chain.append(rm_idx)
            rm_out = nodes[rm_idx].output[0] if nodes[rm_idx].output else ""
            next_nodes = consumers.get(rm_out, ())
            for nxt in next_nodes:
                if nodes[nxt].op_type == "Sqrt":
                    chain.append(nxt)
                    matched_norm = True
                    sq_out = nodes[nxt].output[0] if nodes[nxt].output else ""
                    for r_idx in consumers.get(sq_out, ()):
                        if nodes[r_idx].op_type == "Reciprocal":
                            chain.append(r_idx)
                elif nodes[nxt].op_type == "Add" and nodes[nxt].output:
                    add_out = nodes[nxt].output[0]
                    sq_hits = [
                        si for si in consumers.get(add_out, ()) if nodes[si].op_type == "Sqrt"
                    ]
                    if sq_hits:
                        chain.append(nxt)
                        matched_norm = True
                        for si in sq_hits:
                            chain.append(si)
                            sq_out = nodes[si].output[0] if nodes[si].output else ""
                            for r_idx in consumers.get(sq_out, ()):
                                if nodes[r_idx].op_type == "Reciprocal":
                                    chain.append(r_idx)
        if matched_norm:
            fp32_indices.update(chain)

    fp32_consts: set[str] = set()
    for idx in fp32_indices:
        for inp in nodes[idx].input:
            pi = producer_idx.get(inp)
            if pi is not None and nodes[pi].op_type == "Constant":
                fp32_consts.add(inp)
    return fp32_indices, fp32_consts


def _build_whole_site_precision_candidate(
    src_graph: GraphProto,
    *,
    precision: str,
    base_weights: Mapping[str, torch.Tensor],
    recipe_table: dict[str, WeightRecipe],
    site_recipes: dict[str, WeightRecipe],
    site_id: str,
    cand_idx: int,
    act_input_names: Sequence[str],
    weight_names_set: set[str],
    act_ranges: Mapping[str, tuple[float, float]] | None = None,
    qdq_symmetry: str = "symmetric_per_channel",
    act_samples: Mapping[str, Sequence[np.ndarray]] | None = None,
    extra_outer_weights: dict[str, torch.Tensor] | None = None,
) -> GraphProto | None:
    """Build a whole-site FP16, BF16, weight-only INT8 QDQ, dynamic INT8, or static INT8 QDQ candidate.

    Float weights are lowered through ``w_cast_fp16`` / ``w_cast_bf16`` or
    ``w_transpose`` / ``w_quant_int8`` / ``w_quant_int8_scale`` recipes evaluated
    once at materialization time. For FP16/BF16, pure-constant subgraphs are
    folded into static initializers before casting, and float activation inputs
    are cast once at site entry and float outputs once at site exit using canonical
    names so :func:`markat.ponnx.materializer._eliminate_redundant_cast_pairs`
    collapses boundary round-trips when adjacent sites pick the same reduced precision.
    """
    if precision == "int8_qdq":
        return _build_whole_site_int8_qdq_candidate(
            src_graph,
            base_weights=base_weights,
            recipe_table=recipe_table,
            site_recipes=site_recipes,
            site_id=site_id,
            cand_idx=cand_idx,
        )
    if precision == "int8_dynamic":
        return _build_whole_site_int8_dynamic_candidate(
            src_graph,
            base_weights=base_weights,
            recipe_table=recipe_table,
            site_recipes=site_recipes,
            site_id=site_id,
            cand_idx=cand_idx,
            act_input_names=act_input_names,
            act_samples=act_samples,
            extra_outer_weights=extra_outer_weights,
        )
    if precision == "int8_static_qdq":
        return _build_whole_site_int8_static_qdq_candidate(
            src_graph,
            base_weights=base_weights,
            recipe_table=recipe_table,
            site_recipes=site_recipes,
            site_id=site_id,
            cand_idx=cand_idx,
            act_input_names=act_input_names,
            act_ranges=act_ranges,
            qdq_symmetry=qdq_symmetry,
            act_samples=act_samples,
            extra_outer_weights=extra_outer_weights,
        )
    if precision not in ("fp16", "bf16"):
        return None
    src_graph = _fold_pure_constant_subgraphs(src_graph)
    if not any(n.op_type in _PRECISION_COMPUTE_OPS for n in src_graph.node):
        return None
    if any(n.op_type in _PRECISION_UNSAFE_OPS for n in src_graph.node):
        return None
    if precision == "bf16" and any(
        n.op_type in ("Conv", "ConvTranspose") for n in src_graph.node
    ):
        return None

    target_onnx_dtype = TensorProto.FLOAT16 if precision == "fp16" else TensorProto.BFLOAT16
    recipe_op = "w_cast_fp16" if precision == "fp16" else "w_cast_bf16"
    act_set = set(act_input_names)

    # Map input ValueInfo names, Initializers, and Constant outputs to known elem_types.
    _non_float_dtypes = frozenset(
        {
            TensorProto.BOOL,
            TensorProto.INT8,
            TensorProto.UINT8,
            TensorProto.INT16,
            TensorProto.UINT16,
            TensorProto.INT32,
            TensorProto.UINT32,
            TensorProto.INT64,
            TensorProto.UINT64,
            TensorProto.STRING,
        }
    )
    _float_multi_input_ops = frozenset({"Concat", "Add", "Sub", "Mul", "Div"})
    _float_indexed_ops: dict[str, tuple[int, ...]] = {
        "ScatterND": (0, 2),
        "ScatterElements": (0, 2),
        "Where": (1, 2),
    }
    input_elem_types = {
        vi.name: vi.type.tensor_type.elem_type for vi in src_graph.input
    }
    const_elem_types: dict[str, int] = {
        init.name: init.data_type for init in src_graph.initializer if init.name
    }
    for node in src_graph.node:
        if node.op_type == "Constant" and node.output:
            for attr in node.attribute:
                if attr.name == "value":
                    const_elem_types[node.output[0]] = attr.t.data_type
                    break
        elif node.op_type == "ConstantOfShape" and node.output:
            cos_dtype = TensorProto.FLOAT
            for attr in node.attribute:
                if attr.name == "value":
                    cos_dtype = attr.t.data_type
                    break
            const_elem_types[node.output[0]] = cos_dtype

    def _is_non_float_tensor(name: str) -> bool:
        in_et = input_elem_types.get(name)
        if in_et in _non_float_dtypes:
            return True
        if const_elem_types.get(name) in _non_float_dtypes:
            return True
        t = base_weights.get(name)
        return t is not None and t.dtype != torch.float32

    def _is_float_operand(op_type: str, idx: int) -> bool:
        if op_type in _float_multi_input_ops:
            return True
        data_idxs = _float_indexed_ops.get(op_type)
        return data_idxs is not None and idx in data_idxs

    def _cast_fp32_tensor_proto(src_t: TensorProto) -> TensorProto:
        if src_t.data_location == TensorProto.EXTERNAL:
            raise ValueError(
                f"Cannot inline-cast external TensorProto {src_t.name!r} without loading external data"
            )
        arr = numpy_helper.to_array(src_t)
        cast_t = torch.from_numpy(np.array(arr, copy=True)).to(
            torch.float16 if precision == "fp16" else torch.bfloat16
        )
        if precision == "bf16":
            raw = cast_t.view(torch.uint16).numpy().tobytes()
            return helper.make_tensor(
                name=src_t.name,
                data_type=TensorProto.BFLOAT16,
                dims=list(cast_t.shape),
                vals=raw,
                raw=True,
            )
        return numpy_helper.from_array(cast_t.numpy(), name=src_t.name)

    def _tensor_overflows_fp16(src_t: TensorProto) -> bool:
        if precision != "fp16" or src_t.data_location == TensorProto.EXTERNAL:
            return False
        if src_t.data_type != TensorProto.FLOAT:
            return False
        arr = np.asarray(numpy_helper.to_array(src_t), dtype=np.float32)
        finite = arr[np.isfinite(arr)]
        return bool(finite.size > 0 and np.any(np.abs(finite) > float(np.finfo(np.float16).max)))

    # Collect tensor names consumed directly as inputs of floating compute ops
    # (and multi-input float ops whose sibling inputs are not known non-float).
    float_compute_inputs: set[str] = set()
    for node in src_graph.node:
        if node.op_type in ("Conv", "ConvTranspose", "Gemm", "MatMul"):
            for inp in node.input:
                if inp:
                    float_compute_inputs.add(inp)
        elif node.op_type in _float_multi_input_ops:
            inputs = [inp for inp in node.input if inp]
            if not any(_is_non_float_tensor(inp) for inp in inputs):
                float_compute_inputs.update(inputs)
        elif node.op_type in _float_indexed_ops:
            data_idxs = _float_indexed_ops[node.op_type]
            inputs = [
                node.input[i] for i in data_idxs if i < len(node.input) and node.input[i]
            ]
            if not any(_is_non_float_tensor(inp) for inp in inputs):
                float_compute_inputs.update(inputs)

    # Identify float activation inputs (exclude int/bool indices).
    float_act_inputs: list[str] = []
    for vi in src_graph.input:
        if vi.name not in weight_names_set and (
            vi.type.tensor_type.elem_type == TensorProto.FLOAT
            or (
                vi.type.tensor_type.elem_type == TensorProto.UNDEFINED
                and vi.name in float_compute_inputs
            )
        ):
            float_act_inputs.append(vi.name)
    if not float_act_inputs:
        return None

    float_outputs = [
        vi.name
        for vi in src_graph.output
        if vi.type.tensor_type.elem_type == TensorProto.FLOAT
    ]
    if not float_outputs:
        return None

    remap: dict[str, str] = {}
    entry_casts: list[NodeProto] = []
    for inp_name in float_act_inputs:
        cast_out = f"{site_id}_c{cand_idx}_{inp_name}_{precision}"
        entry_casts.append(
            helper.make_node(
                "Cast",
                inputs=[inp_name],
                outputs=[cast_out],
                name=f"{site_id}_c{cand_idx}_{inp_name}_entry_cast_fp32_to_{precision}",
                to=target_onnx_dtype,
            )
        )
        remap[inp_name] = cast_out

    # Create zero-duplication weight cast recipes for float weights consumed in this site.
    w_counter = 0
    for node in src_graph.node:
        for inp in node.input:
            if not inp or inp in remap:
                continue
            if inp in weight_names_set or inp in base_weights or inp in recipe_table:
                t = base_weights.get(inp)
                if t is not None and t.dtype != torch.float32:
                    continue
                if t is None and inp not in recipe_table:
                    in_et = input_elem_types.get(inp)
                    if in_et == TensorProto.FLOAT or (
                        in_et == TensorProto.UNDEFINED and inp in float_compute_inputs
                    ):
                        cast_out = f"{site_id}_c{cand_idx}_{inp}_wcast_{precision}"
                        entry_casts.append(
                            helper.make_node(
                                "Cast",
                                inputs=[inp],
                                outputs=[cast_out],
                                name=f"{site_id}_c{cand_idx}_{inp}_wcast_fp32_to_{precision}",
                                to=target_onnx_dtype,
                            )
                        )
                        remap[inp] = cast_out
                    continue
                r_name = f"__ponnx_w_{site_id}_c{cand_idx}_{precision}_{w_counter}"
                w_counter += 1
                recipe = WeightRecipe(op=recipe_op, inputs=(inp,), params={})
                recipe_table[r_name] = recipe
                site_recipes[r_name] = recipe
                remap[inp] = r_name

    # Collect tensor names that must remain FLOAT32 (e.g., Resize roi/scales inputs,
    # RMSNorm variance-reduction constants, and FP16-overflowing constants like -1e9 masks).
    keep_fp32_names: set[str] = set()
    fp16_overflow_names: set[str] = set()
    for orig in src_graph.node:
        if orig.op_type == "Resize":
            for idx_in in (1, 2):
                if idx_in < len(orig.input) and orig.input[idx_in]:
                    keep_fp32_names.add(orig.input[idx_in])

    fp32_norm_node_idxs: set[int] = set()
    if precision == "fp16":
        fp32_norm_node_idxs, fp32_norm_consts = _collect_fp16_norm_fp32_subgraph(src_graph.node)
        keep_fp32_names.update(fp32_norm_consts)
        for init in src_graph.initializer:
            if _tensor_overflows_fp16(init):
                keep_fp32_names.add(init.name)
                fp16_overflow_names.add(init.name)
        for n_idx, orig in enumerate(src_graph.node):
            if orig.op_type in ("Constant", "ConstantOfShape"):
                for attr in orig.attribute:
                    if attr.name == "value" and attr.t.data_type == TensorProto.FLOAT and _tensor_overflows_fp16(attr.t):
                        for o in orig.output:
                            if o:
                                keep_fp32_names.add(o)
                                fp16_overflow_names.add(o)
        if fp16_overflow_names:
            for n_idx, orig in enumerate(src_graph.node):
                if orig.op_type not in ("Constant", "ConstantOfShape") and any(
                    inp in fp16_overflow_names for inp in orig.input
                ):
                    fp32_norm_node_idxs.add(n_idx)

    # Track known element types so Cast(to=FLOAT) from int/bool/double or feeding FP32 nodes stays FP32.
    _cast_preserve_source_dtypes = _non_float_dtypes | frozenset({TensorProto.DOUBLE})
    known_elem_types: dict[str, int] = dict(input_elem_types)
    known_elem_types.update(const_elem_types)
    for w_name, wt in base_weights.items():
        if w_name not in known_elem_types and wt.dtype in _TORCH_TO_ONNX_DTYPE:
            known_elem_types[w_name] = _TORCH_TO_ONNX_DTYPE[wt.dtype]
    for orig in src_graph.node:
        op = orig.op_type
        if op == "Cast" and orig.output and orig.output[0]:
            for attr in orig.attribute:
                if attr.name == "to":
                    known_elem_types[orig.output[0]] = int(attr.i)
                    break
        elif op in ("Shape", "Size", "NonZero", "ArgMax", "ArgMin", "NonMaxSuppression") and orig.output and orig.output[0]:
            known_elem_types[orig.output[0]] = TensorProto.INT64
        elif op == "TopK" and len(orig.output) > 1 and orig.output[1]:
            if orig.input and orig.input[0] in known_elem_types and orig.output[0]:
                known_elem_types[orig.output[0]] = known_elem_types[orig.input[0]]
            known_elem_types[orig.output[1]] = TensorProto.INT64
        elif op == "MaxPool":
            if orig.output and orig.output[0] and orig.input and orig.input[0] in known_elem_types:
                known_elem_types[orig.output[0]] = known_elem_types[orig.input[0]]
            if len(orig.output) > 1 and orig.output[1]:
                known_elem_types[orig.output[1]] = TensorProto.INT64
        elif op == "Dropout":
            if orig.output and orig.output[0] and orig.input and orig.input[0] in known_elem_types:
                known_elem_types[orig.output[0]] = known_elem_types[orig.input[0]]
            if len(orig.output) > 1 and orig.output[1]:
                known_elem_types[orig.output[1]] = TensorProto.BOOL
        elif op == "Unique":
            if orig.output and orig.output[0] and orig.input and orig.input[0] in known_elem_types:
                known_elem_types[orig.output[0]] = known_elem_types[orig.input[0]]
            for out_idx in (1, 2, 3):
                if len(orig.output) > out_idx and orig.output[out_idx]:
                    known_elem_types[orig.output[out_idx]] = TensorProto.INT64
        elif op in ("Equal", "Less", "Greater", "LessOrEqual", "GreaterOrEqual", "Not", "And", "Or", "Xor", "IsInf", "IsNaN") and orig.output and orig.output[0]:
            known_elem_types[orig.output[0]] = TensorProto.BOOL
        elif op == "OneHot" and orig.output and orig.output[0]:
            if len(orig.input) > 2 and orig.input[2] in known_elem_types:
                known_elem_types[orig.output[0]] = known_elem_types[orig.input[2]]
        elif op == "Multinomial" and orig.output and orig.output[0]:
            dt_attr = TensorProto.INT32
            for attr in orig.attribute:
                if attr.name == "dtype":
                    dt_attr = int(attr.i)
                    break
            known_elem_types[orig.output[0]] = dt_attr
        elif op in ("RandomNormal", "RandomUniform") and orig.output and orig.output[0]:
            dt_attr = TensorProto.FLOAT
            for attr in orig.attribute:
                if attr.name == "dtype":
                    dt_attr = int(attr.i)
                    break
            known_elem_types[orig.output[0]] = dt_attr
        elif op in ("RandomNormalLike", "RandomUniformLike") and orig.output and orig.output[0]:
            dt_attr = None
            for attr in orig.attribute:
                if attr.name == "dtype":
                    dt_attr = int(attr.i)
                    break
            if dt_attr is not None:
                known_elem_types[orig.output[0]] = dt_attr
            elif orig.input and orig.input[0] in known_elem_types:
                known_elem_types[orig.output[0]] = known_elem_types[orig.input[0]]
        elif op == "EyeLike" and orig.output and orig.output[0]:
            dt_attr = None
            for attr in orig.attribute:
                if attr.name == "dtype":
                    dt_attr = int(attr.i)
                    break
            if dt_attr is not None:
                known_elem_types[orig.output[0]] = dt_attr
            elif orig.input and orig.input[0] in known_elem_types:
                known_elem_types[orig.output[0]] = known_elem_types[orig.input[0]]
        elif op == "Range" and orig.output and orig.output[0]:
            if orig.input and orig.input[0] in known_elem_types:
                known_elem_types[orig.output[0]] = known_elem_types[orig.input[0]]
        elif op == "CastLike" and orig.output and orig.output[0]:
            if len(orig.input) > 1 and orig.input[1] in known_elem_types:
                known_elem_types[orig.output[0]] = known_elem_types[orig.input[1]]
        elif op == "StringNormalizer" and orig.output and orig.output[0]:
            known_elem_types[orig.output[0]] = TensorProto.STRING
        elif op == "ConstantOfShape" and orig.output and orig.output[0]:
            val_dt = TensorProto.FLOAT
            for attr in orig.attribute:
                if attr.name == "value":
                    val_dt = attr.t.data_type
                    break
            known_elem_types[orig.output[0]] = val_dt
        elif op == "Where" and orig.output and orig.output[0]:
            src_dt = next(
                (known_elem_types[inp] for inp in orig.input[1:3] if inp in known_elem_types),
                None,
            )
            if src_dt is not None:
                known_elem_types[orig.output[0]] = src_dt
        elif op in (
            "Identity",
            "Gather",
            "GatherElements",
            "GatherND",
            "Slice",
            "Transpose",
            "Reshape",
            "Squeeze",
            "Unsqueeze",
            "Flatten",
            "Expand",
            "Tile",
            "Concat",
            "Pad",
            "Split",
        ):
            src_dt = known_elem_types.get(orig.input[0]) if orig.input else None
            if src_dt is not None:
                for out_name in orig.output:
                    if out_name:
                        known_elem_types[out_name] = src_dt

    # Propagate FP32-promoted Range nodes and their upstream Cast / Constant /
    # ConstantOfShape inputs to a fixed point before the rewrite loop so Range
    # arguments never round-trip through FP16.
    producer_by_out: dict[str, int] = {}
    for n_idx, orig in enumerate(src_graph.node):
        for o in orig.output:
            if o:
                producer_by_out[o] = n_idx

    fp32_norm_input_names: set[str] = set()
    pre_fp32_norm_outputs: set[str] = set()
    pre_preserved_cast_outputs: set[str] = set()
    changed = True
    while changed:
        changed = False
        for n_idx in fp32_norm_node_idxs:
            for inp in src_graph.node[n_idx].input:
                if inp and inp not in fp32_norm_input_names:
                    fp32_norm_input_names.add(inp)
                    changed = True
            for o in src_graph.node[n_idx].output:
                if o and o not in pre_fp32_norm_outputs:
                    pre_fp32_norm_outputs.add(o)
                    changed = True
        for n_idx, orig in enumerate(src_graph.node):
            if orig.op_type == "Cast":
                orig_to_float = any(
                    attr.name == "to" and attr.i == TensorProto.FLOAT for attr in orig.attribute
                )
                if not orig_to_float or n_idx in fp32_norm_node_idxs:
                    continue
                feeds_fp32 = any(
                    o in keep_fp32_names or o in fp32_norm_input_names for o in orig.output
                )
                src_dt = known_elem_types.get(orig.input[0]) if orig.input else None
                src_is_non_float = src_dt in _cast_preserve_source_dtypes or (
                    bool(orig.input) and orig.input[0] in pre_fp32_norm_outputs
                )
                if feeds_fp32 or src_is_non_float:
                    for o in orig.output:
                        if o and o not in pre_preserved_cast_outputs:
                            pre_preserved_cast_outputs.add(o)
                            changed = True
            elif orig.op_type == "Range" and n_idx not in fp32_norm_node_idxs:
                if (
                    any(
                        inp in pre_fp32_norm_outputs
                        or inp in pre_preserved_cast_outputs
                        or inp in keep_fp32_names
                        for inp in orig.input
                        if inp
                    )
                    and not any(_is_non_float_tensor(inp) for inp in orig.input if inp)
                ):
                    fp32_norm_node_idxs.add(n_idx)
                    changed = True
        # Walk upstream from promoted Range nodes (and any newly kept Cast/Constant/ConstantOfShape)
        # so their FP32 argument producers stay FP32 without downcast/upcast round-tripping.
        worklist: list[str] = [
            inp
            for n_idx in fp32_norm_node_idxs
            if src_graph.node[n_idx].op_type == "Range"
            for inp in src_graph.node[n_idx].input
            if inp and not _is_non_float_tensor(inp)
        ]
        seen_up: set[str] = set()
        while worklist:
            t_name = worklist.pop()
            if t_name in seen_up:
                continue
            seen_up.add(t_name)
            p_idx = producer_by_out.get(t_name)
            if p_idx is None:
                continue
            p_node = src_graph.node[p_idx]
            if p_node.op_type in ("Constant", "ConstantOfShape"):
                if t_name not in keep_fp32_names:
                    keep_fp32_names.add(t_name)
                    changed = True
            elif p_node.op_type == "Cast":
                orig_to_float = any(
                    attr.name == "to" and attr.i == TensorProto.FLOAT for attr in p_node.attribute
                )
                if orig_to_float:
                    if t_name not in keep_fp32_names:
                        keep_fp32_names.add(t_name)
                        changed = True
                    for up_inp in p_node.input:
                        if up_inp and not _is_non_float_tensor(up_inp):
                            worklist.append(up_inp)

    # Also rewrite Constant nodes with FLOAT tensor payloads.
    out_set = set(float_outputs)
    body_nodes: list[NodeProto] = []
    fp32_const_cast_outputs: dict[str, str] = {}
    fp32_norm_outputs: set[str] = set()
    preserved_fp32_cast_outputs: set[str] = set()
    fp16_to_fp32_cache: dict[str, str] = {}
    fp32_to_fp16_cache: dict[str, str] = {}
    for n_idx, orig in enumerate(src_graph.node):
        cloned = NodeProto()
        cloned.CopyFrom(orig)
        cloned.name = f"{site_id}_c{cand_idx}_{orig.name or f'op_{n_idx}'}_{precision}"
        is_fp32_norm = n_idx in fp32_norm_node_idxs
        if cloned.op_type == "Cast":
            feeds_fp32 = any(
                o in keep_fp32_names or o in fp32_norm_input_names for o in orig.output
            )
            src_dt = known_elem_types.get(orig.input[0]) if orig.input else None
            src_is_non_float = src_dt in _cast_preserve_source_dtypes or (
                bool(orig.input) and orig.input[0] in fp32_norm_outputs
            )
            orig_to_float = any(attr.name == "to" and attr.i == TensorProto.FLOAT for attr in cloned.attribute)
            if not is_fp32_norm and not feeds_fp32 and not src_is_non_float:
                for attr in cloned.attribute:
                    if attr.name == "to" and attr.i == TensorProto.FLOAT:
                        attr.i = target_onnx_dtype
            elif not is_fp32_norm and orig_to_float:
                for o in orig.output:
                    if o:
                        preserved_fp32_cast_outputs.add(o)
        if cloned.op_type == "Constant" and not any(o in keep_fp32_names for o in orig.output):
            for attr in cloned.attribute:
                if (
                    attr.name == "value"
                    and attr.t.data_type == TensorProto.FLOAT
                    and attr.t.data_location != TensorProto.EXTERNAL
                ):
                    attr.t.CopyFrom(_cast_fp32_tensor_proto(attr.t))
        if cloned.op_type == "ConstantOfShape" and not any(
            o in keep_fp32_names for o in orig.output
        ):
            value_attr = next((attr for attr in cloned.attribute if attr.name == "value"), None)
            if value_attr is None:
                default_val = helper.make_tensor(
                    name="value",
                    data_type=TensorProto.FLOAT,
                    dims=[1],
                    vals=[0.0],
                )
                cloned.attribute.append(
                    helper.make_attribute("value", _cast_fp32_tensor_proto(default_val))
                )
            elif (
                value_attr.t.data_type == TensorProto.FLOAT
                and value_attr.t.data_location != TensorProto.EXTERNAL
            ):
                value_attr.t.CopyFrom(_cast_fp32_tensor_proto(value_attr.t))
        if is_fp32_norm:
            for i, inp in enumerate(cloned.input):
                if not inp:
                    continue
                if inp in fp32_norm_outputs or inp in preserved_fp32_cast_outputs or inp in keep_fp32_names:
                    continue
                if _is_non_float_tensor(inp):
                    continue
                if inp in remap and inp not in weight_names_set and inp not in base_weights:
                    # Original graph input is already FP32; bypass its entry cast.
                    if input_elem_types.get(inp) == TensorProto.FLOAT:
                        continue
                src_name = remap.get(inp, inp)
                up_out = fp16_to_fp32_cache.get(src_name)
                if up_out is None:
                    up_out = f"{site_id}_c{cand_idx}_{src_name}_norm_fp32"
                    fp16_to_fp32_cache[src_name] = up_out
                    body_nodes.append(
                        helper.make_node(
                            "Cast",
                            inputs=[src_name],
                            outputs=[up_out],
                            name=f"{site_id}_c{cand_idx}_{src_name}_norm_upcast_fp32",
                            to=TensorProto.FLOAT,
                        )
                    )
                cloned.input[i] = up_out
            for out in cloned.output:
                if out:
                    fp32_norm_outputs.add(out)
        else:
            for i, inp in enumerate(cloned.input):
                needs_downcast = (
                    (
                        inp in fp32_norm_outputs
                        or inp in preserved_fp32_cast_outputs
                    )
                    and cloned.op_type != "Cast"
                    and cloned.op_type != "Range"
                    and not (cloned.op_type == "Resize" and i in (1, 2))
                )
                if needs_downcast:
                    dn_out = fp32_to_fp16_cache.get(inp)
                    if dn_out is None:
                        dn_out = f"{site_id}_c{cand_idx}_{inp}_norm_{precision}"
                        fp32_to_fp16_cache[inp] = dn_out
                        body_nodes.append(
                            helper.make_node(
                                "Cast",
                                inputs=[inp],
                                outputs=[dn_out],
                                name=f"{site_id}_c{cand_idx}_{inp}_norm_downcast_{precision}",
                                to=target_onnx_dtype,
                            )
                        )
                    cloned.input[i] = dn_out
                elif inp in remap:
                    cloned.input[i] = remap[inp]
                elif (
                    _is_float_operand(cloned.op_type, i)
                    and inp in keep_fp32_names
                    and inp not in fp16_overflow_names
                    and const_elem_types.get(inp) == TensorProto.FLOAT
                ):
                    cast_out = fp32_const_cast_outputs.get(inp)
                    if cast_out is None:
                        cast_out = f"{site_id}_c{cand_idx}_{inp}_const_{precision}"
                        fp32_const_cast_outputs[inp] = cast_out
                        body_nodes.append(
                            helper.make_node(
                                "Cast",
                                inputs=[inp],
                                outputs=[cast_out],
                                name=f"{site_id}_c{cand_idx}_{inp}_const_cast_fp32_to_{precision}",
                                to=target_onnx_dtype,
                            )
                        )
                    cloned.input[i] = cast_out
        for i, out in enumerate(cloned.output):
            if out in out_set:
                fp_out = f"{site_id}_c{cand_idx}_{out}_{precision}_out"
                cloned.output[i] = fp_out
                remap[out] = fp_out
        body_nodes.append(cloned)

    exit_casts: list[NodeProto] = []
    for out_name in float_outputs:
        exit_casts.append(
            helper.make_node(
                "Cast",
                inputs=[f"{site_id}_c{cand_idx}_{out_name}_{precision}_out"],
                outputs=[out_name],
                name=f"{site_id}_c{cand_idx}_{out_name}_exit_cast_{precision}_to_fp32",
                to=TensorProto.FLOAT,
            )
        )

    new_initializers: list[TensorProto] = []
    for init in src_graph.initializer:
        if (
            init.data_type == TensorProto.FLOAT
            and init.data_location != TensorProto.EXTERNAL
            and init.name not in keep_fp32_names
        ):
            new_initializers.append(_cast_fp32_tensor_proto(init))
        else:
            init_copy = TensorProto()
            init_copy.CopyFrom(init)
            new_initializers.append(init_copy)

    return helper.make_graph(
        nodes=[*entry_casts, *body_nodes, *exit_casts],
        name=f"{site_id}_c{cand_idx}_{precision}",
        inputs=list(src_graph.input),
        outputs=list(src_graph.output),
        initializer=new_initializers,
    )


def _bind_optional_sdpa_placeholders(gm: fx.GraphModule, example_inputs: Sequence[Any]) -> None:
    """Inline trailing optional ``attn_mask``/``is_causal`` placeholders with no tensor metadata."""
    placeholders = [n for n in gm.graph.nodes if n.op == "placeholder"]
    if len(placeholders) <= len(example_inputs):
        return
    defaults: dict[str, Any] = {"attn_mask": None, "is_causal": False}
    changed = False
    for ph in list(placeholders[len(example_inputs):]):
        if ph.name not in defaults:
            continue
        sh, _ = _node_shape_dtype(ph)
        if sh is not None:
            continue
        val = defaults[ph.name]
        for user in list(ph.users):
            user.args = fx.graph.map_arg(user.args, lambda n, _ph=ph, _v=val: _v if n is _ph else n)
            user.kwargs = fx.graph.map_arg(user.kwargs, lambda n, _ph=ph, _v=val: _v if n is _ph else n)
        if not ph.users:
            gm.graph.erase_node(ph)
            changed = True
    if changed:
        gm.graph.lint()
        gm.recompile()


def _resolve_site_workers(num_workers: int | None, unique_sites: int) -> int:
    """Resolve worker count for parallel per-site Rust e-graph search."""
    if unique_sites <= 1:
        return 1
    if num_workers is not None:
        return max(1, min(int(num_workers), unique_sites))
    env_raw = os.environ.get("MARKAT_EGRAPH_THREADS", "").strip()
    if env_raw:
        try:
            parsed = int(env_raw)
            if parsed > 0:
                return max(1, min(parsed, unique_sites))
        except ValueError:
            pass
    return max(1, min(os.cpu_count() or 1, 8, unique_sites))


def _search_lifted_site(
    lifted: _LiftedSite,
    rules: list[str],
    cost_model: RooflineCostModel,
    *,
    egraph_max_iterations: int,
    egraph_node_limit: int,
    max_k: int,
    max_expansions: int,
    inner_threads: int,
) -> tuple[Island | None, list[ParetoCandidate]]:
    """Run GIL-released Rust e-graph saturation + Pareto-K extraction for one site."""
    lifted.eg.saturate(
        rules,
        max_iterations=egraph_max_iterations,
        node_limit=egraph_node_limit,
        num_threads=inner_threads,
    )
    island = build_island(lifted.eg, lambda _en, _m: 1.0, roots=lifted.sink_cids)
    if not (island.nodes and island.roots):
        return None, []
    node_costs = _compute_island_node_costs(island, lifted.eg, cost_model)
    baseline_sel = _build_baseline_selection(island, lifted.baseline_enodes)
    pareto = extract_pareto_k(
        island,
        node_costs,
        max_k=max_k,
        max_expansions=max_expansions,
        baseline_selection=baseline_sel,
        num_threads=inner_threads,
    )
    return island, pareto


def _graph_has_mutable_op(gm: fx.GraphModule) -> bool:
    """Return True if an FX graph contains any in-place mutating ``call_function`` op."""
    for node in gm.graph.nodes:
        if node.op != "call_function":
            continue
        schema = getattr(node.target, "_schema", None)
        if schema is not None and getattr(schema, "is_mutable", False):
            return True
    return False


def _functionalize_mutable_graph(gm: fx.GraphModule, ex_tuple: tuple[Any, ...]) -> fx.GraphModule:
    """Functionalize impure in-place view writes before SSA site partitioning.

    ``export_onnx`` exports unfunctionalized ``aten.copy_`` writes cleanly, and
    downstream FX passes (``idiom_diagnostics``, ``loop_hoister``) inspect those
    mutations after ``ingest_model``. Only ``export_ponnx`` splits the graph into
    independent SSA ONNX subgraphs where zero-user ``aten.copy_`` nodes are dropped.
    """
    from markat.frontend.ingest import _unwrap_exported_program

    ep = torch.export.export(gm, ex_tuple).run_decompositions({})
    return _unwrap_exported_program(ep)


def export_ponnx(
    model: nn.Module | fx.GraphModule | torch.export.ExportedProgram | torch.jit.ScriptModule,
    example_inputs: tuple[Any, ...] | torch.Tensor,
    *,
    target_profile: TargetBackendProfile | None = None,
    max_k: int = 4,
    max_expansions: int = 4096,
    external_data_path: str | Path | None = None,
    output_path: str | Path | None = None,
    egraph_max_iterations: int = 8,
    egraph_node_limit: int = 2048,
    timing_cache: Any | None = None,
    cost_surrogate: Any | None = None,
    fingerprint: Any | None = None,
    enable_precision_choices: bool = False,
    precision_choices: Sequence[str] | None = None,
    num_workers: int | None = None,
    calibration_data: Sequence[Any] | None = None,
    probe_ep: bool = False,
    portable: bool = False,
) -> tuple[ModelProto, ExportPonnXReport]:
    """Export a PyTorch model's e-graph Pareto frontier to a validated ``.ponnx`` ``ModelProto``.

    Base model weights are stored once in the outer ``graph.initializer`` (or
    in ``external_data_path`` when provided). Each fusion-clean choice site from
    :func:`markat.egraph.choice_partitioner.partition_choice_sites` with at
    least two Pareto candidates is emitted as an ``ai.markat.choice::ChoiceSite``
    node whose ``candidates[0]`` is the baseline subgraph and whose
    ``candidates[1..K-1]`` are Pareto-undominated alternatives referencing shared
    base weights and ``markat.weight_recipes``.

    When ``probe_ep=True``, export-time filtering checks the 4 precision
    families (``fp16``, ``bf16``, ``int8_dynamic``, and ``int8_qdq`` mapped from
    ``supports_int8_static_qdq``). Finer capability flags such as
    ``supports_conv_fp16``, ``supports_int8_per_channel``, and
    ``supports_int8_asymmetric_qdq`` are enforced during
    ``resolve_ponnx(..., probe_ep=True)``.
    """
    if max_k < 1:
        raise ValueError(f"max_k must be >= 1, got {max_k}")
    if max_expansions < 0:
        raise ValueError(f"max_expansions must be >= 0, got {max_expansions}")

    ex_tuple = (example_inputs,) if isinstance(example_inputs, torch.Tensor) else tuple(example_inputs)
    profile = resolve_profile(target_profile)
    if _is_metadata_annotated_fx(model):
        gm = model  # type: ignore[assignment]
    else:
        gm = ingest_model(model, ex_tuple)
        propagate_metadata(gm, ex_tuple)
    if _graph_has_mutable_op(gm):
        gm = _functionalize_mutable_graph(gm, ex_tuple)
        propagate_metadata(gm, ex_tuple)
    _fold_static_shape_queries(gm)
    _bind_optional_sdpa_placeholders(gm, ex_tuple)

    base_weights = _collect_base_weights(gm)
    from markat.egraph.choice_partitioner import partition_choice_sites

    site_specs = partition_choice_sites(gm, target_profile=profile)
    cost_model = RooflineCostModel(profile.hardware)
    rules = _ponnx_rule_names()
    recipe_table: dict[str, WeightRecipe] = {}
    extra_outer_weights: dict[str, torch.Tensor] = {}
    modules = dict(gm.named_modules())

    _portable_precisions: tuple[str, ...] = ("fp16", "bf16", "int8_dynamic", "int8_static_qdq")
    _precision_dialects: dict[str, str] = {
        "fp16": "fp16",
        "bf16": "bf16",
        "int8_dynamic": "ort_dynamic_int8",
        "int8_static_qdq": "static_qdq_int8",
        "int8_qdq": "weight_only_qdq_int8",
    }
    _struct_precision_dialects: dict[str, str] = {
        "fp16": "fp16_struct",
        "bf16": "bf16_struct",
        "int8_dynamic": "int8_dynamic_struct",
        "int8_static_qdq": "static_qdq_int8_struct",
        "int8_qdq": "weight_only_qdq_int8_struct",
    }

    effective_enable_precision = enable_precision_choices or portable
    if effective_enable_precision:
        if portable:
            merged_precs = list(_portable_precisions)
            if precision_choices is not None:
                for prec in precision_choices:
                    if prec not in merged_precs:
                        merged_precs.append(prec)
            resolved_prec_list = tuple(merged_precs)
        elif precision_choices is not None:
            resolved_prec_list = tuple(precision_choices)
        else:
            resolved_prec_list = tuple(profile.ponnx_precision_candidates)
        if probe_ep:
            from markat.backends.probe import probe_ep_capabilities

            probe_res = probe_ep_capabilities(
                profile.ep_name, opset_version=profile.opset_version
            )
            if not probe_res.active:
                diag = "; ".join(probe_res.diagnostics)
                raise RuntimeError(
                    f"EP capability probe reported {profile.ep_name!r} inactive"
                    + (f": {diag}" if diag else "")
                )
            supported_set = set(probe_res.supported_precision_candidates)
            if probe_res.supports_int8_static_qdq:
                supported_set.add("int8_qdq")
            resolved_prec_list = tuple(p for p in resolved_prec_list if p in supported_set)
    else:
        resolved_prec_list = ()

    effective_max_k = (
        max(max_k, 1 + 1 + 2 * len(resolved_prec_list)) if portable else max_k
    )
    use_static_qdq = (
        effective_max_k > 1
        and effective_enable_precision
        and ("int8_static_qdq" in resolved_prec_list)
    )
    use_smoothquant_calib = (
        effective_max_k > 1
        and effective_enable_precision
        and bool(calibration_data)
        and ("int8_dynamic" in resolved_prec_list or "int8_static_qdq" in resolved_prec_list)
    )
    use_calib_stats = use_static_qdq or use_smoothquant_calib
    act_ranges: dict[str, tuple[float, float]] | None = None
    captured_site_inputs: dict[str, list[np.ndarray]] = {}
    if use_calib_stats:
        capture_names = {name for site in site_specs for name in _expand_node_edge_names(_site_act_inputs(site))}
        calib_samples: list[tuple[Any, ...]] = [ex_tuple]
        if calibration_data:
            for item in calibration_data:
                calib_samples.append((item,) if isinstance(item, torch.Tensor) else tuple(item))
        act_ranges, captured_site_inputs = _collect_activation_ranges(gm, calib_samples, capture_names=capture_names)

    use_surrogate = (
        cost_surrogate is not None and getattr(cost_surrogate, "sample_count", 0) > 0
    )

    group_cache: dict[
        tuple[str, tuple[Any, ...]],
        tuple[list[GraphProto], list[dict[str, Any]], list[str], list[tuple[str, WeightRecipe]]],
    ] = {}
    struct_template_cache: dict[
        tuple[str, tuple[Any, ...]],
        tuple[
            GraphProto,
            dict[str, Any],
            list[tuple[GraphProto, dict[str, Any], list[float], set[str]]],
            list[str],
            list[tuple[str, WeightRecipe]],
        ],
    ] = {}
    site_results: dict[str, _SiteExportResult] = {}

    # Phase 1: Sequential FX extraction, structural grouping, and e-graph lifting.
    prepared_sites: list[tuple[Any, tuple[str, ...], tuple[str, ...], Any, list[str], tuple[Any, ...], list[Any], tuple[str, tuple[Any, ...]]]] = []
    seen_cache_keys: set[tuple[str, tuple[Any, ...]]] = set()
    lifted_by_site: dict[str, _LiftedSite] = {}
    search_jobs: list[tuple[str, _LiftedSite]] = []

    for site in site_specs:
        act_inputs = _site_act_inputs(site)
        act_input_names = _expand_node_edge_names(act_inputs)
        outer_output_names = _expand_output_edge_names(site)
        base_gm, base_w_names, act_ex, base_w_ex = _extract_baseline_fx_subgraph(
            gm, site, act_inputs, base_weights, modules=modules
        )
        cache_key = (
            site.choice_group_id,
            _site_structural_key(
                gm, site, act_inputs, base_w_names, base_weights, modules=modules
            ),
        )
        prepared_sites.append(
            (site, act_input_names, outer_output_names, base_gm, base_w_names, act_ex, base_w_ex, cache_key)
        )
        if cache_key not in seen_cache_keys:
            seen_cache_keys.add(cache_key)
            lifted = _lift_site_to_egraph(gm, site, base_weights, modules=modules)
            lifted_by_site[site.site_id] = lifted
            if effective_max_k > 1 and lifted.sink_cids:
                search_jobs.append((site.site_id, lifted))

    # Phase 2: Parallel GIL-released Rust e-graph saturation + Pareto-K search
    # across unique sites (keeping thread budget partitioned to avoid oversubscription).
    search_results: dict[str, tuple[Island | None, list[ParetoCandidate]]] = {}
    workers = _resolve_site_workers(num_workers, len(search_jobs))
    inner_threads = max(1, default_egraph_threads() // workers)
    if workers > 1 and len(search_jobs) > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                site_id: pool.submit(
                    _search_lifted_site,
                    lifted,
                    rules,
                    cost_model,
                    egraph_max_iterations=egraph_max_iterations,
                    egraph_node_limit=egraph_node_limit,
                    max_k=effective_max_k,
                    max_expansions=max_expansions,
                    inner_threads=inner_threads,
                )
                for site_id, lifted in search_jobs
            }
            for site_id, fut in futures.items():
                search_results[site_id] = fut.result()
    else:
        for site_id, lifted in search_jobs:
            search_results[site_id] = _search_lifted_site(
                lifted,
                rules,
                cost_model,
                egraph_max_iterations=egraph_max_iterations,
                egraph_node_limit=egraph_node_limit,
                max_k=effective_max_k,
                max_expansions=max_expansions,
                inner_threads=inner_threads,
            )

    # Phase 3: Sequential ONNX export, recipe registration, and group_cache remap
    # in original site order (guarantees byte-identical .ponnx output).
    for (
        site,
        act_input_names,
        outer_output_names,
        base_gm,
        base_w_names,
        act_ex,
        base_w_ex,
        cache_key,
    ) in prepared_sites:
        if not use_calib_stats and cache_key in group_cache:
            tmpl_graphs, tmpl_meta, tmpl_weights, tmpl_recipes = group_cache[cache_key]
            if len(tmpl_weights) == len(base_w_names):
                weight_remap = dict(zip(tmpl_weights, base_w_names))
                for r_idx, (tmpl_r_name, tmpl_r) in enumerate(tmpl_recipes):
                    remapped_inputs = tuple(weight_remap.get(inp, inp) for inp in tmpl_r.inputs)
                    site_r_name = f"__ponnx_w_{site.site_id}_{r_idx}"
                    recipe_table[site_r_name] = WeightRecipe(
                        op=tmpl_r.op,
                        inputs=remapped_inputs,
                        params=dict(tmpl_r.params),
                    )
                    weight_remap[tmpl_r_name] = site_r_name
                remapped_graphs = [
                    _clone_and_remap_graph(g, weight_remap, f"{site.site_id}_c{c_idx}")
                    for c_idx, g in enumerate(tmpl_graphs)
                ]
                site_results[site.site_id] = _SiteExportResult(
                    site=site,
                    act_input_names=act_input_names,
                    output_names=outer_output_names,
                    candidates=remapped_graphs,
                    candidate_meta=[dict(m) for m in tmpl_meta],
                    weight_names_used=list(base_w_names),
                )
                continue

        candidates_graphs: list[GraphProto]
        candidate_meta: list[dict[str, Any]]
        site_recipes: dict[str, WeightRecipe] = {}
        struct_graphs: list[tuple[GraphProto, list[float], set[str]]] = []
        used_struct_template = False

        if use_calib_stats and cache_key in struct_template_cache:
            (
                tmpl_base_graph,
                tmpl_base_meta,
                tmpl_struct_entries,
                tmpl_weights,
                tmpl_recipes,
            ) = struct_template_cache[cache_key]
            if len(tmpl_weights) == len(base_w_names):
                weight_remap = dict(zip(tmpl_weights, base_w_names))
                for r_idx, (tmpl_r_name, tmpl_r) in enumerate(tmpl_recipes):
                    remapped_inputs = tuple(weight_remap.get(inp, inp) for inp in tmpl_r.inputs)
                    site_r_name = f"__ponnx_w_{site.site_id}_{r_idx}"
                    remapped_recipe = WeightRecipe(
                        op=tmpl_r.op,
                        inputs=remapped_inputs,
                        params=dict(tmpl_r.params),
                    )
                    recipe_table[site_r_name] = remapped_recipe
                    site_recipes[site_r_name] = remapped_recipe
                    weight_remap[tmpl_r_name] = site_r_name
                base_graph = _clone_and_remap_graph(
                    tmpl_base_graph, weight_remap, f"{site.site_id}_c0"
                )
                candidates_graphs = [base_graph]
                candidate_meta = [dict(tmpl_base_meta)]
                for c_idx, (s_tmpl_graph, s_tmpl_meta, s_tmpl_cv, s_tmpl_weights) in enumerate(
                    tmpl_struct_entries, start=1
                ):
                    remapped_s_graph = _clone_and_remap_graph(
                        s_tmpl_graph, weight_remap, f"{site.site_id}_c{c_idx}"
                    )
                    remapped_s_weights = {weight_remap.get(w, w) for w in s_tmpl_weights}
                    candidates_graphs.append(remapped_s_graph)
                    candidate_meta.append(dict(s_tmpl_meta))
                    struct_graphs.append((remapped_s_graph, list(s_tmpl_cv), remapped_s_weights))
                used_struct_template = True

        if not used_struct_template:
            lifted = lifted_by_site.get(site.site_id)
            if lifted is None:
                lifted = _lift_site_to_egraph(gm, site, base_weights, modules=modules)

            base_graph = _export_subgraph_to_onnx(
                base_gm,
                base_w_names,
                act_ex,
                base_w_ex,
                profile.opset_version,
                f"{site.site_id}_c0",
                downcast_fp64_trig=not profile.supports_fp64_trig,
            )

            candidates_graphs = [base_graph]
            base_meta: dict[str, Any] = {
                "is_baseline": True,
                "cost_vec": [0.0, 0.0, 0.0, 0.0, 0.0],
                "exact": True,
                "expansions": 0,
            }
            if portable:
                base_meta["dialect"] = "fp32"
            candidate_meta = [base_meta]

            seen_graph_sigs: set[tuple[Any, ...]] = {
                _canonical_graph_signature(base_graph, recipe_table)
            }
            base_out_types = [o.type.tensor_type.elem_type for o in base_graph.output]
            if effective_max_k > 1 and effective_enable_precision and resolved_prec_list:
                n_prec = len(resolved_prec_list)
                if effective_max_k - 1 >= 2 * n_prec + 1:
                    struct_cap = effective_max_k - 1 - 2 * n_prec
                else:
                    struct_cap = max(0, effective_max_k - 1 - n_prec)
            else:
                struct_cap = max(0, effective_max_k - 1)

            if struct_cap > 0 and site.site_id in search_results:
                island, pareto = search_results[site.site_id]
                if island is not None and island.nodes and island.roots:
                    if pareto:
                        candidate_meta[0]["cost_vec"] = [float(x) for x in pareto[0].cost_vec]
                    alt_candidates = list(pareto[1:])
                    trt_struct_insert_idx = 0
                    if use_surrogate:
                        from markat.benchmark.profiler_attribution import CostVec as SurrogateCostVec

                    def _cand_trt_tags(c_obj: ParetoCandidate) -> tuple[str, ...]:
                        tags: list[str] = []
                        ops_used: set[str] = set()
                        for n_i in c_obj.selection:
                            if n_i is not None:
                                ops_used.add(island.nodes[n_i].enode.op)
                        if "w_dw_slice" in ops_used:
                            tags.append("grouped_depthwise_split")
                        if "w_conv_pad_sum" in ops_used or "w_conv_add_identity" in ops_used:
                            tags.append("parallel_conv_reparam")
                        if "gelu_tanh" in ops_used:
                            tags.append("gelu_erf_to_tanh")
                        return tuple(tags)

                    # Prioritize Rust e-graph candidates that eliminate TRT kernel-launch /
                    # reformat barriers (e.g. w_dw_slice, parallel conv reparam, gelu_tanh)
                    # before struct_cap truncation so even max_k=6 keeps the combined winner.
                    alt_candidates = [
                        cand
                        for _, cand in sorted(
                            enumerate(alt_candidates),
                            key=lambda item: (
                                0 if _cand_trt_tags(item[1]) else 1,
                                float(item[1].cost_vec[2]),  # op_launches
                                float(item[1].cost_vec[3]),  # layout_copies
                                -len(_cand_trt_tags(item[1])),
                                float(
                                    cost_surrogate.predict_delta(
                                        SurrogateCostVec(*item[1].cost_vec)
                                    )
                                )
                                if use_surrogate
                                else 0.0,
                                item[0],
                            ),
                        )
                    ]
                    for c_idx, cand in enumerate(alt_candidates, start=1):
                        if len(struct_graphs) >= struct_cap:
                            break
                        try:
                            cand_recipes: dict[str, WeightRecipe] = {}
                            cand_gm, cand_w_names, cand_act_ex, cand_w_ex = _materialize_candidate_fx(
                                cand,
                                island,
                                lifted.eg,
                                lifted.act_inputs,
                                len(site.output_names),
                                base_weights,
                                cand_recipes,
                                site.site_id,
                                c_idx,
                                opaque_fx_nodes=lifted.opaque_fx_nodes,
                                modules=lifted.modules,
                            )
                            cand_graph = _export_subgraph_to_onnx(
                                cand_gm,
                                cand_w_names,
                                cand_act_ex,
                                cand_w_ex,
                                profile.opset_version,
                                f"{site.site_id}_c{c_idx}",
                                downcast_fp64_trig=not profile.supports_fp64_trig,
                            )
                            cand_out_types = [o.type.tensor_type.elem_type for o in cand_graph.output]
                            if cand_out_types != base_out_types:
                                continue
                            cand_sig = _canonical_graph_signature(
                                cand_graph, {**recipe_table, **cand_recipes}
                            )
                            if cand_sig in seen_graph_sigs:
                                continue
                            seen_graph_sigs.add(cand_sig)
                            site_recipes.update(cand_recipes)
                            recipe_table.update(cand_recipes)
                            candidates_graphs.append(cand_graph)
                            cv_list = [float(x) for x in cand.cost_vec]
                            trt_tags = _cand_trt_tags(cand)
                            if trt_tags:
                                struct_graphs.insert(
                                    trt_struct_insert_idx,
                                    (cand_graph, cv_list, set(base_w_names) | set(site_recipes.keys())),
                                )
                                trt_struct_insert_idx += 1
                            else:
                                struct_graphs.append(
                                    (cand_graph, cv_list, set(base_w_names) | set(site_recipes.keys()))
                                )
                            meta_entry: dict[str, Any] = {
                                "is_baseline": False,
                                "cost_vec": cv_list,
                                "exact": bool(cand.exact) and ("gelu_erf_to_tanh" not in trt_tags),
                                "expansions": int(cand.expansions),
                            }
                            if trt_tags:
                                meta_entry["trt_structural"] = "+".join(trt_tags)
                            if portable:
                                meta_entry["dialect"] = "fp32_struct"
                            if use_surrogate:
                                from markat.benchmark.profiler_attribution import CostVec as SurrogateCostVec

                                meta_entry["surrogate_delta"] = float(
                                    cost_surrogate.predict_delta(
                                        SurrogateCostVec(*cand.cost_vec)
                                    )
                                )
                            candidate_meta.append(meta_entry)
                        except (ValueError, RuntimeError):
                            continue
            elif site.site_id in search_results:
                island, pareto = search_results[site.site_id]
                if island is not None and island.nodes and island.roots and pareto:
                    candidate_meta[0]["cost_vec"] = [float(x) for x in pareto[0].cost_vec]

            if use_calib_stats and (not struct_graphs or base_w_names == lifted.weight_names):
                tmpl_struct_list = [
                    (s_g, dict(s_m), list(s_cv), set(s_w))
                    for (s_g, s_cv, s_w), s_m in zip(struct_graphs, candidate_meta[1:])
                ]
                struct_template_cache[cache_key] = (
                    base_graph,
                    dict(candidate_meta[0]),
                    tmpl_struct_list,
                    list(base_w_names),
                    list(site_recipes.items()),
                )

        if effective_max_k > 1 and effective_enable_precision and resolved_prec_list:
            # Always emit precision candidates on base_graph first so structural
            # alternatives can never starve FP16/BF16/INT8; if slots remain and
            # a structural candidate exists, also emit precision on that variant.
            prec_sources: list[tuple[str, GraphProto, list[float], set[str]]] = [
                ("baseline", base_graph, list(candidate_meta[0]["cost_vec"]), set(base_w_names)),
            ]
            if struct_graphs:
                s_graph, s_cv, s_weights = struct_graphs[0]
                prec_sources.append(("structural", s_graph, list(s_cv), s_weights))

            for src_label, src_graph, src_cv, src_weights in prec_sources:
                if len(candidates_graphs) >= effective_max_k:
                    break
                site_act_ranges = act_ranges
                site_act_samples: dict[str, list[np.ndarray]] | None = (
                    dict(captured_site_inputs) if use_smoothquant_calib and captured_site_inputs else None
                )
                if use_calib_stats:
                    internal_samples: dict[str, list[np.ndarray]] | None = (
                        {} if use_smoothquant_calib else None
                    )
                    internal_ranges = _collect_onnx_internal_activation_ranges(
                        src_graph,
                        act_input_names,
                        captured_site_inputs,
                        {**base_weights, **extra_outer_weights},
                        profile.opset_version,
                        recipe_table=recipe_table,
                        capture_internal_samples=internal_samples,
                    )
                    if internal_ranges:
                        site_act_ranges = {**(act_ranges or {}), **internal_ranges}
                    if internal_samples:
                        site_act_samples = {**(site_act_samples or {}), **internal_samples}
                for prec in resolved_prec_list:
                    if len(candidates_graphs) >= effective_max_k:
                        break
                    c_idx = len(candidates_graphs)
                    prec_graph = _build_whole_site_precision_candidate(
                        src_graph,
                        precision=prec,
                        base_weights={**base_weights, **extra_outer_weights} if src_label == "structural" else base_weights,
                        recipe_table=recipe_table,
                        site_recipes=site_recipes,
                        site_id=site.site_id,
                        cand_idx=c_idx,
                        act_input_names=act_input_names,
                        weight_names_set=src_weights,
                        act_ranges=site_act_ranges,
                        qdq_symmetry="symmetric_per_channel" if portable else profile.qdq_symmetry,
                        act_samples=site_act_samples if prec in ("int8_dynamic", "int8_static_qdq") else None,
                        extra_outer_weights=extra_outer_weights,
                    )
                    if prec_graph is not None:
                        if prec in ("int8_qdq", "int8_dynamic", "int8_static_qdq"):
                            # INT8 weights cut weight memory traffic to ~0.25x FP32.
                            prec_cv = [src_cv[0], src_cv[1] * 0.25, src_cv[2], src_cv[3], src_cv[4] * 0.25]
                        else:
                            # Approximate 0.5x memory traffic and 0.5x compute pressure for Tensor Core/MXU.
                            prec_cv = [src_cv[0] * 0.5, src_cv[1] * 0.5, src_cv[2], src_cv[3], src_cv[4] * 0.5]
                        candidates_graphs.append(prec_graph)
                        prec_meta: dict[str, Any] = {
                            "is_baseline": False,
                            "precision": prec,
                            "precision_source": src_label,
                            "cost_vec": prec_cv,
                            "exact": True,
                            "expansions": 0,
                        }
                        if portable:
                            prec_meta["dialect"] = (
                                _struct_precision_dialects.get(prec, f"{prec}_struct")
                                if src_label == "structural"
                                else _precision_dialects.get(prec, prec)
                            )
                        candidate_meta.append(prec_meta)

        if (not used_struct_template) and (
            len(candidates_graphs) == 1 or base_w_names == lifted.weight_names
        ):
            group_cache[cache_key] = (
                candidates_graphs,
                candidate_meta,
                list(base_w_names),
                list(site_recipes.items()),
            )
        site_results[site.site_id] = _SiteExportResult(
            site=site,
            act_input_names=act_input_names,
            output_names=outer_output_names,
            candidates=candidates_graphs,
            candidate_meta=candidate_meta,
            weight_names_used=list(base_w_names),
        )

    # Assemble outer GraphProto with base initializers stored ONCE.
    outer_inputs: list[ValueInfoProto] = []
    outer_outputs: list[ValueInfoProto] = []
    for node in gm.graph.nodes:
        if node.op == "placeholder":
            sh, dt = _node_shape_dtype(node)
            outer_inputs.append(_make_value_info(node.name, sh, dt))
        elif node.op == "output":
            out_arg = node.args[0]
            out_list = list(out_arg) if isinstance(out_arg, (tuple, list)) else [out_arg]
            for item in out_list:
                if isinstance(item, fx.Node):
                    sh, dt = _node_shape_dtype(item)
                    outer_outputs.append(_make_value_info(item.name, sh, dt))

    all_outer_weights: dict[str, torch.Tensor] = {**base_weights, **extra_outer_weights}
    base_weight_bytes = sum(int(t.numel() * t.element_size()) for t in all_outer_weights.values())

    ext_path_obj: Path | None = (
        Path(external_data_path) if external_data_path is not None else None
    )
    out_path_obj: Path | None = Path(output_path) if output_path is not None else None
    if out_path_obj is not None:
        out_path_obj.parent.mkdir(parents=True, exist_ok=True)
    if (
        ext_path_obj is None
        and out_path_obj is not None
        and base_weight_bytes >= EXTERNAL_DATA_THRESHOLD_BYTES
    ):
        ext_path_obj = out_path_obj.with_name(f"{out_path_obj.name}.data")

    if ext_path_obj is not None:
        ext_location_override: str | None = None
        if out_path_obj is not None:
            try:
                rel = ext_path_obj.resolve().relative_to(out_path_obj.parent.resolve())
                ext_location_override = rel.as_posix()
            except ValueError as exc:
                raise ValueError(
                    f"external_data_path {ext_path_obj} must reside under output_path directory {out_path_obj.parent}"
                ) from exc
        base_initializers = write_torch_weights_external(all_outer_weights, ext_path_obj)
        if ext_location_override is not None:
            for tp in base_initializers:
                for entry in tp.external_data:
                    if entry.key == "location":
                        entry.value = ext_location_override
    else:
        base_initializers = [
            _tensor_to_proto(name, all_outer_weights[name]) for name in sorted(all_outer_weights)
        ]

    # Ensure every ChoiceGroup has uniform candidate menus across all its sites.
    # Sites sharing a structural choice_group_id can diverge when a precision
    # builder skips one site (e.g. depthwise Conv in int8_static_qdq). Keep
    # existing IDs untouched whenever a group is already uniform.
    def _candidate_menu_sig(meta: Sequence[Mapping[str, Any]]) -> tuple[str, ...]:
        return tuple(
            "baseline"
            if m.get("is_baseline")
            else ":".join(
                str(part)
                for part in (
                    m.get("precision", "struct"),
                    m.get("precision_source", ""),
                    m.get("dialect", ""),
                )
            )
            for m in meta
        )

    group_sigs: dict[str, set[tuple[str, ...]]] = {}
    for site in site_specs:
        res = site_results[site.site_id]
        if len(res.candidates) >= 2:
            group_sigs.setdefault(site.choice_group_id, set()).add(
                _candidate_menu_sig(res.candidate_meta)
            )

    outer_nodes: list[NodeProto] = []
    choice_site_count = 0
    total_candidates = 0
    distinct_groups: set[str] = set()

    for site in site_specs:
        res = site_results[site.site_id]
        if len(res.candidates) >= 2:
            gid = site.choice_group_id
            if len(group_sigs[gid]) > 1:
                sig = _candidate_menu_sig(res.candidate_meta)
                gid = f"{gid}__{'_'.join(sig)}"
            choice_site_count += 1
            total_candidates += len(res.candidates)
            distinct_groups.add(gid)
            outer_nodes.append(
                make_choice_site_node(
                    site_id=site.site_id,
                    choice_group_id=gid,
                    candidates=res.candidates,
                    candidate_meta=res.candidate_meta,
                    inputs=res.act_input_names,
                    outputs=res.output_names,
                )
            )
        else:
            _inline_graph_into_outer(
                res.candidates[0],
                res.act_input_names,
                res.output_names,
                outer_nodes,
                site.site_id,
            )

    outer_graph = helper.make_graph(
        nodes=outer_nodes,
        name="markat_ponnx_graph",
        inputs=outer_inputs,
        outputs=outer_outputs,
        initializer=base_initializers,
    )

    opset_imports = [helper.make_opsetid("", profile.opset_version)]
    if choice_site_count > 0:
        opset_imports.append(helper.make_opsetid(PONNX_DOMAIN, PONNX_OPSET_VERSION))

    model_proto = helper.make_model(
        outer_graph,
        producer_name="markat",
        producer_version=PONNX_VERSION,
        opset_imports=opset_imports,
    )
    table = WeightRecipeTable(recipes=recipe_table, version=PONNX_VERSION)
    attach_weight_recipes(model_proto, table)

    if out_path_obj is not None:
        if ext_path_obj is None and estimate_proto_bytes(model_proto) >= EXTERNAL_DATA_THRESHOLD_BYTES:
            ext_path_obj = out_path_obj.with_name(f"{out_path_obj.name}.data")
            _write_external_data(base_initializers, ext_path_obj)
            del model_proto.graph.initializer[:]
            model_proto.graph.initializer.extend(base_initializers)
        onnx.save_model(model_proto, str(out_path_obj))
        proto_bytes = out_path_obj.stat().st_size
    else:
        proto_bytes = estimate_proto_bytes(model_proto)

    ext_bytes = ext_path_obj.stat().st_size if ext_path_obj is not None and ext_path_obj.is_file() else 0
    val_base_dir = out_path_obj.parent if out_path_obj is not None else (ext_path_obj.parent if ext_path_obj is not None else None)
    validation = validate_ponnx(model_proto, raise_on_error=True, base_dir=val_base_dir)

    warm_start_priors: Any | None = None
    if timing_cache is not None:
        from markat.resolve.cache import HardwareFingerprint

        hw_fp = (
            fingerprint
            if fingerprint is not None
            else HardwareFingerprint.detect(ep_name=profile.name)
        )
        warm_start_priors = timing_cache.warm_start_priors(
            model_proto, hw_fp, provider_options=(), base_weights=all_outer_weights
        )

    report = ExportPonnXReport(
        ponnx_version=PONNX_VERSION,
        choice_site_count=choice_site_count,
        choice_group_count=len(distinct_groups),
        total_candidates=total_candidates,
        weight_recipe_count=len(table.recipes),
        base_weight_count=len(all_outer_weights),
        base_weight_bytes=base_weight_bytes,
        model_size_bytes=proto_bytes + ext_bytes,
        external_data_path=ext_path_obj,
        ponnx_path=out_path_obj,
        validation_report=validation,
        warm_start_priors=warm_start_priors,
    )
    return model_proto, report
