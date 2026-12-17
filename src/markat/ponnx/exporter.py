# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""E-graph Pareto frontier to ``.ponnx`` exporter with zero weight duplication."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import json
import operator
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import onnx
from onnx import GraphProto, ModelProto, NodeProto, TensorProto, ValueInfoProto, helper, numpy_helper
import torch
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F

from markat.backends.profiles import TargetBackendProfile, resolve_profile
from markat.cost_model import RooflineCostModel, _dtype_bytes, _numel_from_shape, extract_node_shape_dtype
from markat.egraph._rs_bridge import make_egraph, standard_rule_names
from markat.egraph.core import ClassMeta, ENode
from markat.egraph.extract import CostVec5, Island, ParetoCandidate, build_island, extract_pareto_k
from markat.frontend.ingest import ingest_model
from markat.frontend.metadata import propagate_metadata, resolve_attr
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
    {"w_ref", "w_cat", "w_scale", "w_bias_shift", "w_fold_bn", "w_svd_u", "w_svd_v", "w_block_diag", "w_reshape"}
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


@dataclass
class _LiftedSite:
    eg: Any
    sink_cids: list[int]
    baseline_enodes: dict[int, ENode]
    act_inputs: tuple[fx.Node, ...]
    weight_names: list[str]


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
        return helper.make_tensor_value_info(name, elem_type, None)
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


def _fold_static_shape_queries(gm: fx.GraphModule) -> None:
    """Fold concrete ``x.shape`` / ``x.size(i)`` / ``getitem`` queries to int/tuple literals."""
    shape_map: dict[fx.Node, tuple[int, ...]] = {}
    int_map: dict[fx.Node, int] = {}
    for node in list(gm.graph.nodes):
        if node.op == "call_function" and node.target is getattr and len(node.args) == 2 and node.args[1] == "shape":
            src = node.args[0]
            if isinstance(src, fx.Node):
                sh, _ = _node_shape_dtype(src)
                if sh is not None and all(isinstance(d, int) and not isinstance(d, bool) for d in sh):
                    shape_map[node] = tuple(int(d) for d in sh)
        elif node.op == "call_method" and node.target == "size" and len(node.args) == 2 and not node.kwargs:
            src, idx = node.args
            if isinstance(src, fx.Node) and isinstance(idx, int) and not isinstance(idx, bool):
                sh, _ = _node_shape_dtype(src)
                if sh is not None and all(isinstance(d, int) and not isinstance(d, bool) for d in sh):
                    if -len(sh) <= idx < len(sh):
                        int_map[node] = int(sh[idx])
        elif node.op == "call_function" and node.target is operator.getitem and len(node.args) == 2:
            src, idx = node.args
            if isinstance(src, fx.Node) and src in shape_map and isinstance(idx, int) and not isinstance(idx, bool):
                sh = shape_map[src]
                if -len(sh) <= idx < len(sh):
                    int_map[node] = sh[idx]

    for node, val in int_map.items():
        node.replace_all_uses_with(val)
    for node, sh_val in shape_map.items():
        if not node.users:
            continue
        node.replace_all_uses_with(sh_val)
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


def _lift_site_to_egraph(
    gm: fx.GraphModule,
    site: ChoiceSiteSpec,
    base_weights: Mapping[str, torch.Tensor],
) -> _LiftedSite:
    eg = make_egraph()
    baseline_enodes: dict[int, ENode] = {}
    node_set = set(site.nodes)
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
    }
    unary_func_ops: dict[Any, str] = {
        F.relu: "relu",
        torch.relu: "relu",
        F.gelu: "gelu",
        F.silu: "silu",
        torch.sigmoid: "sigmoid",
        torch.tanh: "tanh",
    }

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
            if isinstance(mod, nn.Linear):
                x_cid = _lift_arg(node.args[0])
                w_name = f"{node.target}.weight"
                if x_cid is not None and w_name in base_weights:
                    w_cid = _record_weight(w_name, base_weights[w_name])
                    w_shape = tuple(int(d) for d in base_weights[w_name].shape)
                    wt_meta = ClassMeta(shape=(w_shape[1], w_shape[0]), dtype=base_weights[w_name].dtype, is_const=True)
                    wt_cid = _add_enode(eg, ENode("transpose", (w_cid,), (1, 0)), wt_meta, baseline_enodes)
                    mm_meta = ClassMeta(shape=shape, dtype=dtype, is_const=False)
                    mm_cid = _add_enode(eg, ENode("matmul", (x_cid, wt_cid)), mm_meta, baseline_enodes)
                    b_name = f"{node.target}.bias"
                    if mod.bias is not None and b_name in base_weights:
                        b_cid = _record_weight(b_name, base_weights[b_name])
                        cid = _add_enode(eg, ENode("add", (mm_cid, b_cid)), out_meta, baseline_enodes)
                    else:
                        cid = mm_cid
            elif mod is not None:
                for cls_type, op_name in unary_module_ops:
                    if isinstance(mod, cls_type):
                        cid = _lift_unary(op_name, node.args[0], out_meta)
                        break

        elif node.op == "call_function":
            target = node.target
            if target in binary_func_ops:
                cid = _lift_binary(binary_func_ops[target], node.args[0], node.args[1], out_meta)
            elif target in unary_func_ops:
                cid = _lift_unary(unary_func_ops[target], node.args[0], out_meta)
            elif target is F.linear:
                x_cid = _lift_arg(node.args[0])
                w_cid = _lift_arg(node.args[1])
                if x_cid is not None and w_cid is not None:
                    w_meta = eg.classes[w_cid].meta
                    wt_shape = (w_meta.shape[1], w_meta.shape[0]) if w_meta.shape and len(w_meta.shape) == 2 else None
                    wt_cid = _add_enode(
                        eg,
                        ENode("transpose", (w_cid,), (1, 0)),
                        ClassMeta(shape=wt_shape, dtype=w_meta.dtype, is_const=w_meta.is_const),
                        baseline_enodes,
                    )
                    mm_cid = _add_enode(eg, ENode("matmul", (x_cid, wt_cid)), out_meta, baseline_enodes)
                    bias_arg = node.args[2] if len(node.args) > 2 else node.kwargs.get("bias")
                    b_cid = _lift_arg(bias_arg) if bias_arg is not None else None
                    cid = _add_enode(eg, ENode("add", (mm_cid, b_cid)), out_meta, baseline_enodes) if b_cid is not None else mm_cid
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
            cid = _add_enode(eg, ENode("opaque_fx", child_cids, (node.name,)), out_meta, baseline_enodes)

        fx_to_cid[node] = cid

    sink_cids: list[int] = []
    for out_name in site.output_names:
        for node in site.nodes:
            if node.name == out_name:
                sink_cids.append(eg.find(fx_to_cid[node]))
                break

    return _LiftedSite(
        eg=eg,
        sink_cids=sink_cids,
        baseline_enodes=baseline_enodes,
        act_inputs=act_inputs,
        weight_names=weight_names,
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
        numel = _numel_from_shape(shape, {}) or 1
        dbytes = _dtype_bytes(meta.dtype)
        act_bytes = float(numel * dbytes)
        op = node.enode.op

        if op in _ZERO_LAUNCH_OPS:
            costs.append((0.0, act_bytes * 0.1 if op == "w_ref" else 0.0, 0.0, 0.0, 0.0))
        elif op in _LAYOUT_COPY_OPS:
            costs.append((0.0, act_bytes * 2.0, 1.0, 1.0, act_bytes))
        elif op in ("matmul", "conv2d"):
            child_shapes = [
                eg.classes[island.class_ids[c]].meta.shape or ()
                for c in node.refs
            ]
            if op == "matmul" and len(child_shapes) >= 2:
                flops = float(cost_model.matmul_flops(child_shapes[0], child_shapes[1]))
            else:
                flops = float(numel * 16)
            costs.append((flops, act_bytes * 2.0, 1.0, 0.0, act_bytes))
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


def _extract_baseline_fx_subgraph(
    gm: fx.GraphModule,
    site: ChoiceSiteSpec,
    act_inputs: Sequence[fx.Node],
    base_weights: Mapping[str, torch.Tensor],
) -> tuple[fx.GraphModule, list[str], list[torch.Tensor], list[torch.Tensor]]:
    """Build a stateless FX GraphModule for the baseline ``site.nodes``."""
    sub_graph = fx.Graph()
    env: dict[fx.Node, fx.Node] = {}
    act_examples: list[torch.Tensor] = []
    weight_names: list[str] = []
    weight_placeholders: dict[str, fx.Node] = {}
    weight_examples: list[torch.Tensor] = []
    modules = dict(gm.named_modules())

    for idx, act_node in enumerate(act_inputs):
        shape, dtype = _node_shape_dtype(act_node)
        ph = sub_graph.placeholder(f"act_{idx}")
        env[act_node] = ph
        resolved_shape = tuple(int(d) if isinstance(d, int) else 1 for d in (shape or (1,)))
        act_examples.append(torch.empty(resolved_shape, dtype=dtype or torch.float32))

    def _get_weight_ph(w_name: str) -> fx.Node:
        if w_name in weight_placeholders:
            return weight_placeholders[w_name]
        w_idx = len(weight_names)
        weight_names.append(w_name)
        ph = sub_graph.placeholder(f"w_{w_idx}")
        weight_placeholders[w_name] = ph
        t = base_weights[w_name]
        weight_examples.append(torch.empty(tuple(t.shape), dtype=t.dtype))
        return ph

    for node in site.nodes:
        if node.op == "get_attr":
            target_str = str(node.target)
            if target_str in base_weights:
                env[node] = _get_weight_ph(target_str)
                continue
        for src in node.all_input_nodes:
            if src not in env and src.op == "get_attr":
                target = str(src.target)
                if target in base_weights:
                    env[src] = _get_weight_ph(target)

        if node.op == "call_module":
            mod = modules[str(node.target)]
            if isinstance(mod, nn.Linear):
                x_fx = env[node.args[0]]  # type: ignore[index]
                w_fx = _get_weight_ph(f"{node.target}.weight")
                b_fx = _get_weight_ph(f"{node.target}.bias") if mod.bias is not None else None
                env[node] = sub_graph.call_function(F.linear, (x_fx, w_fx, b_fx))
            elif isinstance(mod, nn.ReLU):
                env[node] = sub_graph.call_function(F.relu, (env[node.args[0]],))  # type: ignore[index]
            elif isinstance(mod, nn.GELU):
                env[node] = sub_graph.call_function(F.gelu, (env[node.args[0]],))  # type: ignore[index]
            elif isinstance(mod, nn.SiLU):
                env[node] = sub_graph.call_function(F.silu, (env[node.args[0]],))  # type: ignore[index]
            elif isinstance(mod, nn.Sigmoid):
                env[node] = sub_graph.call_function(torch.sigmoid, (env[node.args[0]],))  # type: ignore[index]
            elif isinstance(mod, nn.Tanh):
                env[node] = sub_graph.call_function(torch.tanh, (env[node.args[0]],))  # type: ignore[index]
            elif isinstance(mod, nn.Conv2d):
                x_fx = env[node.args[0]]  # type: ignore[index]
                w_fx = _get_weight_ph(f"{node.target}.weight")
                b_fx = _get_weight_ph(f"{node.target}.bias") if mod.bias is not None else None
                env[node] = sub_graph.call_function(
                    F.conv2d,
                    (x_fx, w_fx, b_fx),
                    {
                        "stride": mod.stride,
                        "padding": mod.padding,
                        "dilation": mod.dilation,
                        "groups": mod.groups,
                    },
                )
            elif isinstance(mod, nn.BatchNorm2d):
                x_fx = env[node.args[0]]  # type: ignore[index]
                w_fx = _get_weight_ph(f"{node.target}.weight") if mod.weight is not None else None
                b_fx = _get_weight_ph(f"{node.target}.bias") if mod.bias is not None else None
                rm_fx = _get_weight_ph(f"{node.target}.running_mean")
                rv_fx = _get_weight_ph(f"{node.target}.running_var")
                env[node] = sub_graph.call_function(
                    F.batch_norm,
                    (x_fx, rm_fx, rv_fx, w_fx, b_fx),
                    {"training": False, "momentum": mod.momentum, "eps": mod.eps},
                )
            elif isinstance(mod, nn.LayerNorm):
                x_fx = env[node.args[0]]  # type: ignore[index]
                w_fx = _get_weight_ph(f"{node.target}.weight") if mod.weight is not None else None
                b_fx = _get_weight_ph(f"{node.target}.bias") if mod.bias is not None else None
                env[node] = sub_graph.call_function(
                    F.layer_norm,
                    (x_fx, mod.normalized_shape, w_fx, b_fx, mod.eps),
                )
            else:
                raise ValueError(f"Unsupported module type in baseline subgraph: {type(mod).__name__}")
        else:
            env[node] = sub_graph.node_copy(node, lambda n: env[n])

    out_nodes = tuple(env[n] for out_name in site.output_names for n in site.nodes if n.name == out_name)
    sub_graph.output(out_nodes[0] if len(out_nodes) == 1 else out_nodes)
    sub_gm = fx.GraphModule(nn.Module(), sub_graph)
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
    if enode.op in _SYMBOLIC_WEIGHT_RECIPE_OPS:
        return all(_is_pure_weight_expr(ch, selection, island) for ch in island.nodes[n_idx].refs)
    if enode.op == "cat" and island.nodes[n_idx].refs:
        return all(_is_pure_weight_expr(ch, selection, island) for ch in island.nodes[n_idx].refs)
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
        act_examples.append(torch.empty(resolved_shape, dtype=dtype or torch.float32))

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
            weight_examples.append(torch.empty(tuple(t.shape), dtype=t.dtype))
        else:
            resolved_shape = tuple(int(d) if isinstance(d, int) else 1 for d in (shape or (1,)))
            weight_examples.append(torch.empty(resolved_shape, dtype=dtype or torch.float32))
        return ph

    def _emit_weight_recipe(c_idx: int) -> str:
        nonlocal derived_counter
        n_idx = cand.selection[c_idx]
        assert n_idx is not None
        enode = island.nodes[n_idx].enode
        if enode.op == "w_ref":
            return str(enode.attrs[0])
        child_names = tuple(_emit_weight_recipe(ch) for ch in island.nodes[n_idx].refs)
        op_name = "w_cat" if enode.op == "cat" else enode.op
        params: dict[str, Any] = {}
        if op_name == "w_cat" and enode.attrs:
            params["axis"] = int(enode.attrs[0])
        elif op_name == "w_reshape" and enode.attrs:
            params["shape"] = [int(d) for d in enode.attrs[0]]
        elif op_name in ("w_svd_u", "w_svd_v") and enode.attrs:
            params["rank"] = int(enode.attrs[0])
        elif op_name == "w_fold_bn" and enode.attrs:
            params["eps"] = float(enode.attrs[0])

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
        elif op == "relu":
            res = sub_graph.call_function(F.relu, (_emit(refs[0]),))
        elif op == "gelu":
            res = sub_graph.call_function(F.gelu, (_emit(refs[0]),))
        elif op == "silu":
            res = sub_graph.call_function(F.silu, (_emit(refs[0]),))
        elif op == "sigmoid":
            res = sub_graph.call_function(torch.sigmoid, (_emit(refs[0]),))
        elif op == "tanh":
            res = sub_graph.call_function(torch.tanh, (_emit(refs[0]),))
        elif op == "transpose":
            d0, d1 = int(enode.attrs[0]), int(enode.attrs[1])
            res = sub_graph.call_function(torch.transpose, (_emit(refs[0]), d0, d1))
        elif op == "reshape":
            shape_tuple = tuple(int(d) for d in enode.attrs[0])
            res = sub_graph.call_function(torch.reshape, (_emit(refs[0]), shape_tuple))
        elif op == "cat":
            axis = int(enode.attrs[0]) if enode.attrs else 0
            res = sub_graph.call_function(torch.cat, (tuple(_emit(ch) for ch in refs), axis))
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


def _export_subgraph_to_onnx(
    cand_gm: fx.GraphModule,
    act_names: Sequence[str],
    weight_names: Sequence[str],
    act_examples: Sequence[torch.Tensor],
    weight_examples: Sequence[torch.Tensor],
    opset_version: int,
    prefix: str,
) -> GraphProto:
    """Export a stateless candidate FX subgraph to an ONNX ``GraphProto`` with zero initializers."""
    onnx_prog = torch.onnx.export(
        cand_gm,
        (*act_examples, *weight_examples),
        dynamo=True,
        opset_version=opset_version,
        external_data=False,
        optimize=True,
        verbose=False,
    )
    assert onnx_prog is not None
    proto = onnx_prog.model_proto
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
        rename[vi.name] = weight_names[idx]

    # Convert any small non-weight initializers into inline Constant nodes so cand.initializer is empty.
    const_nodes: list[NodeProto] = []
    for c_idx, init in enumerate(g.initializer):
        c_name = f"{prefix}_const_{c_idx}"
        rename[init.name] = c_name
        const_node = helper.make_node(
            "Constant",
            inputs=[],
            outputs=[c_name],
            name=f"{prefix}_Constant_{c_idx}",
            value=init,
        )
        const_nodes.append(const_node)

    old_outputs = list(g.output)
    out_rename: dict[str, str] = {}
    for idx, vo in enumerate(old_outputs):
        out_rename[vo.name] = f"{prefix}_out_{idx}"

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
) -> tuple[ModelProto, ExportPonnXReport]:
    """Export a PyTorch model's e-graph Pareto frontier to a validated ``.ponnx`` ``ModelProto``.

    Base model weights are stored once in the outer ``graph.initializer`` (or
    in ``external_data_path`` when provided). Each fusion-clean choice site from
    :func:`markat.egraph.choice_partitioner.partition_choice_sites` with at
    least two Pareto candidates is emitted as an ``ai.markat.choice::ChoiceSite``
    node whose ``candidates[0]`` is the baseline subgraph and whose
    ``candidates[1..K-1]`` are Pareto-undominated alternatives referencing shared
    base weights and ``markat.weight_recipes``.
    """
    if max_k < 1:
        raise ValueError(f"max_k must be >= 1, got {max_k}")
    if max_expansions < 0:
        raise ValueError(f"max_expansions must be >= 0, got {max_expansions}")

    ex_tuple = (example_inputs,) if isinstance(example_inputs, torch.Tensor) else tuple(example_inputs)
    profile = resolve_profile(target_profile)
    gm = ingest_model(model, ex_tuple)
    propagate_metadata(gm, ex_tuple)
    _fold_static_shape_queries(gm)

    base_weights = _collect_base_weights(gm)
    from markat.egraph.choice_partitioner import partition_choice_sites

    site_specs = partition_choice_sites(gm, target_profile=profile)
    cost_model = RooflineCostModel()
    rules = standard_rule_names()
    recipe_table: dict[str, WeightRecipe] = {}

    group_cache: dict[
        str,
        tuple[list[GraphProto], list[dict[str, Any]], list[str], list[tuple[str, WeightRecipe]]],
    ] = {}
    site_results: dict[str, _SiteExportResult] = {}

    for site in site_specs:
        lifted = _lift_site_to_egraph(gm, site, base_weights)
        act_input_names = tuple(n.name for n in lifted.act_inputs)

        if site.choice_group_id in group_cache:
            tmpl_graphs, tmpl_meta, tmpl_weights, tmpl_recipes = group_cache[site.choice_group_id]
            if len(tmpl_weights) == len(lifted.weight_names):
                weight_remap = dict(zip(tmpl_weights, lifted.weight_names))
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
                    output_names=site.output_names,
                    candidates=remapped_graphs,
                    candidate_meta=[dict(m) for m in tmpl_meta],
                    weight_names_used=list(lifted.weight_names),
                )
                continue

        base_gm, base_w_names, act_ex, base_w_ex = _extract_baseline_fx_subgraph(
            gm, site, lifted.act_inputs, base_weights
        )
        base_graph = _export_subgraph_to_onnx(
            base_gm,
            act_input_names,
            base_w_names,
            act_ex,
            base_w_ex,
            profile.opset_version,
            f"{site.site_id}_c0",
        )

        candidates_graphs: list[GraphProto] = [base_graph]
        candidate_meta: list[dict[str, Any]] = [
            {"is_baseline": True, "cost_vec": [0.0, 0.0, 0.0, 0.0, 0.0], "exact": True, "expansions": 0}
        ]

        site_recipes: dict[str, WeightRecipe] = {}
        if max_k > 1 and lifted.sink_cids:
            lifted.eg.saturate(
                rules,
                max_iterations=egraph_max_iterations,
                node_limit=egraph_node_limit,
            )
            island = build_island(lifted.eg, lambda _en, _m: 1.0, roots=lifted.sink_cids)
            if island.nodes and island.roots:
                node_costs = _compute_island_node_costs(island, lifted.eg, cost_model)
                baseline_sel = _build_baseline_selection(island, lifted.baseline_enodes)
                pareto = extract_pareto_k(
                    island,
                    node_costs,
                    max_k=max_k,
                    max_expansions=max_expansions,
                    baseline_selection=baseline_sel,
                )
                if pareto:
                    candidate_meta[0]["cost_vec"] = [float(x) for x in pareto[0].cost_vec]
                for c_idx, cand in enumerate(pareto[1:], start=1):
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
                        )
                        cand_graph = _export_subgraph_to_onnx(
                            cand_gm,
                            act_input_names,
                            cand_w_names,
                            cand_act_ex,
                            cand_w_ex,
                            profile.opset_version,
                            f"{site.site_id}_c{c_idx}",
                        )
                        site_recipes.update(cand_recipes)
                        recipe_table.update(cand_recipes)
                        candidates_graphs.append(cand_graph)
                        candidate_meta.append(
                            {
                                "is_baseline": False,
                                "cost_vec": [float(x) for x in cand.cost_vec],
                                "exact": bool(cand.exact),
                                "expansions": int(cand.expansions),
                            }
                        )
                    except (ValueError, RuntimeError):
                        continue

        group_cache[site.choice_group_id] = (
            candidates_graphs,
            candidate_meta,
            list(lifted.weight_names),
            list(site_recipes.items()),
        )
        site_results[site.site_id] = _SiteExportResult(
            site=site,
            act_input_names=act_input_names,
            output_names=site.output_names,
            candidates=candidates_graphs,
            candidate_meta=candidate_meta,
            weight_names_used=list(lifted.weight_names),
        )

    # Assemble outer GraphProto with base initializers stored ONCE.
    outer_inputs: list[ValueInfoProto] = []
    for node in gm.graph.nodes:
        if node.op == "placeholder":
            sh, dt = _node_shape_dtype(node)
            outer_inputs.append(_make_value_info(node.name, sh, dt))

    outer_outputs: list[ValueInfoProto] = []
    for node in gm.graph.nodes:
        if node.op == "output":
            out_arg = node.args[0]
            out_list = list(out_arg) if isinstance(out_arg, (tuple, list)) else [out_arg]
            for item in out_list:
                if isinstance(item, fx.Node):
                    sh, dt = _node_shape_dtype(item)
                    outer_outputs.append(_make_value_info(item.name, sh, dt))

    base_initializers = [_tensor_to_proto(name, base_weights[name]) for name in sorted(base_weights)]
    base_weight_bytes = sum(int(t.numel() * t.element_size()) for t in base_weights.values())

    ext_path_obj: Path | None = None
    if external_data_path is not None:
        ext_path_obj = Path(external_data_path)
        _write_external_data(base_initializers, ext_path_obj)

    outer_nodes: list[NodeProto] = []
    choice_site_count = 0
    total_candidates = 0
    distinct_groups: set[str] = set()

    for site in site_specs:
        res = site_results[site.site_id]
        if len(res.candidates) >= 2:
            choice_site_count += 1
            total_candidates += len(res.candidates)
            distinct_groups.add(site.choice_group_id)
            outer_nodes.append(
                make_choice_site_node(
                    site_id=site.site_id,
                    choice_group_id=site.choice_group_id,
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

    out_path_obj: Path | None = None
    if output_path is not None:
        out_path_obj = Path(output_path)
        out_path_obj.parent.mkdir(parents=True, exist_ok=True)
        onnx.save_model(model_proto, str(out_path_obj))
        proto_bytes = out_path_obj.stat().st_size
    else:
        proto_bytes = len(model_proto.SerializeToString())

    ext_bytes = ext_path_obj.stat().st_size if ext_path_obj is not None and ext_path_obj.is_file() else 0
    val_base_dir = ext_path_obj.parent if ext_path_obj is not None else (out_path_obj.parent if out_path_obj is not None else None)
    validation = validate_ponnx(model_proto, raise_on_error=True, base_dir=val_base_dir)

    report = ExportPonnXReport(
        ponnx_version=PONNX_VERSION,
        choice_site_count=choice_site_count,
        choice_group_count=len(distinct_groups),
        total_candidates=total_candidates,
        weight_recipe_count=len(table.recipes),
        base_weight_count=len(base_weights),
        base_weight_bytes=base_weight_bytes,
        model_size_bytes=proto_bytes + ext_bytes,
        external_data_path=ext_path_obj,
        ponnx_path=out_path_obj,
        validation_report=validation,
    )
    return model_proto, report
