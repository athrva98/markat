# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Lift FX algebraic islands into an E-Graph, saturate, extract optimal DAG, and splice back."""

from __future__ import annotations

import math
import operator
from typing import Any

import torch
import torch.fx as fx
import torch.nn as nn

from markat.config import AlgebraicConfig, HardwareProfile
from markat.cost_model import RooflineCostModel, _dtype_bytes, _numel_from_shape, extract_node_shape_dtype
from markat.egraph.core import ClassMeta, EGraph, ENode
from markat.egraph.rules import build_standard_rules
from markat.frontend.metadata import propagate_metadata, resolve_attr
from markat.ir.ops_registry import lookup_op
from markat.report import RewriteEvent


def _is_algebraic_node(node: fx.Node, modules: dict[str, nn.Module]) -> bool:
    """Return True when `node` lifts into a canonical algebraic e-graph op.

    Function/method targets are resolved through the canonical operator
    registry (``markat.ir.ops_registry``); keyword-bearing calls, non-
    Linear modules, and cost-only descriptors (``liftable=False``) stay
    opaque, exactly as before the registry existed.
    """
    if node.op == "call_module":
        mod = modules.get(str(node.target))
        return type(mod) is nn.Linear
    if node.op not in ("call_function", "call_method"):
        return False
    if node.kwargs:
        # Avoid lifting calls with exotic kwargs
        return False
    descriptor = lookup_op(node)
    # Cost-only descriptors exist so the cost model can classify their
    # targets; the gate keeps them opaque so its accepted set is unchanged.
    return descriptor is not None and descriptor.liftable


def _make_enode_cost_fn(cost_model: RooflineCostModel):
    hw = cost_model.hw

    def cost_fn(enode: ENode, eg: EGraph) -> float:
        if enode.op in ("leaf", "scalar"):
            return 0.0

        # If all arguments belong to compile-time constant e-classes, this op will be
        # constant-folded away before inference, so its runtime inference cost is ~0!
        if enode.args and all(eg.classes[eg.find(a)].meta.is_const for a in enode.args):
            return 1e-7

        arg_metas = [eg.classes[eg.find(a)].meta for a in enode.args]
        arg_shapes = [
            tuple(int(d) if isinstance(d, int) else 64 for d in m.shape)
            if m.shape is not None
            else (64, 64)
            for m in arg_metas
        ]
        dt_bytes = _dtype_bytes(arg_metas[0].dtype if arg_metas else torch.float32)

        flops = 0.0
        mem_bytes = 0.0
        launch_us = hw.kernel_launch_overhead_us

        if enode.op == "matmul":
            s0, s1 = arg_shapes[0], arg_shapes[1]
            flops = cost_model.matmul_flops(s0, s1)
            out_s = s0[:-1] + (s1[-1],)
            mem_bytes = float(_numel_from_shape(s0) + _numel_from_shape(s1) + _numel_from_shape(out_s)) * dt_bytes
        elif enode.op in ("add", "sub", "mul", "div", "neg"):
            out_n = max((_numel_from_shape(s) for s in arg_shapes), default=64)
            flops = float(out_n)
            mem_bytes = float(sum(_numel_from_shape(s) for s in arg_shapes) + out_n) * dt_bytes
            # Slight discount for bias-add after matmul so fused Linear (matmul + bias) is favored
            if enode.op == "add" and len(arg_shapes) == 2 and len(arg_shapes[1]) == 1:
                launch_us *= 0.25
        elif enode.op in ("transpose", "permute", "reshape", "contiguous"):
            out_n = _numel_from_shape(arg_shapes[0])
            flops = 0.0
            mem_bytes = float(out_n) * dt_bytes * (0.5 if enode.op == "contiguous" else 0.2)
            launch_us *= 0.5

        compute_ms = flops / (hw.peak_tflops_fp32 * 1e9)
        mem_ms = mem_bytes / (hw.memory_bandwidth_gbps * 1e6)
        # Use work-proportional cost (compute + memory) plus a tiny op-count tiebreaker (0.01 us)
        # so equality saturation never inflates asymptotic FLOPs/parameters on low-rank bottlenecks!
        op_tiebreak_ms = 0.01 * 1e-3
        if enode.op == "add" and len(arg_shapes) == 2 and len(arg_shapes[1]) == 1:
            op_tiebreak_ms *= 0.25
        return compute_ms + mem_ms + op_tiebreak_ms

    return cost_fn


def resynthesize_linear_modules(gm: fx.GraphModule) -> int:
    """Convert `matmul(x, const_W) [+ const_b]` patterns into clean `nn.Linear` leaf modules."""
    count = 0
    existing_names = {name for name, _ in gm.named_modules()}

    def _fresh_name(base: str) -> str:
        idx = 0
        while f"{base}_{idx}" in existing_names or hasattr(gm, f"{base}_{idx}"):
            idx += 1
        name = f"{base}_{idx}"
        existing_names.add(name)
        return name

    for node in list(gm.graph.nodes):
        if node.op != "call_function" or node.target not in (torch.matmul, operator.matmul, torch.mm):
            continue
        if len(node.args) != 2:
            continue
        x_node, w_node = node.args[0], node.args[1]
        if not isinstance(x_node, fx.Node) or not isinstance(w_node, fx.Node):
            continue
        if x_node.meta.get("is_static_const", False) or w_node.op != "get_attr":
            continue

        w_tensor = resolve_attr(gm, str(w_node.target))
        if not isinstance(w_tensor, torch.Tensor) or w_tensor.ndim != 2:
            continue

        in_features, out_features = w_tensor.shape
        bias_tensor: torch.Tensor | None = None
        target_replace_node = node

        # Check if sole user is `add(matmul_out, const_1d_bias)`
        if len(node.users) == 1:
            user = next(iter(node.users))
            if (
                user.op == "call_function"
                and user.target in (operator.add, torch.add)
                and len(user.args) == 2
            ):
                other = user.args[1] if user.args[0] is node else user.args[0]
                if isinstance(other, fx.Node) and other.op == "get_attr":
                    b_cand = resolve_attr(gm, str(other.target))
                    if isinstance(b_cand, torch.Tensor) and b_cand.shape == (out_features,):
                        bias_tensor = b_cand
                        target_replace_node = user

        lin = nn.Linear(
            in_features,
            out_features,
            bias=bias_tensor is not None,
            dtype=w_tensor.dtype,
            device=w_tensor.device,
        )
        with torch.no_grad():
            lin.weight.copy_(w_tensor.t().contiguous())
            if bias_tensor is not None and lin.bias is not None:
                lin.bias.copy_(bias_tensor.contiguous())
        lin.eval()
        for p in lin.parameters():
            p.requires_grad_(False)

        mod_prefix = str(target_replace_node.meta.get("orig_module_name", "simplified_linear")).replace(".", "_")
        if mod_prefix not in existing_names and not hasattr(gm, mod_prefix):
            mod_name = mod_prefix
            existing_names.add(mod_name)
        else:
            mod_name = _fresh_name(mod_prefix)
        gm.add_submodule(mod_name, lin)
        with gm.graph.inserting_before(target_replace_node):
            call_lin = gm.graph.call_module(mod_name, (x_node,))
            call_lin.meta.update(target_replace_node.meta)
        target_replace_node.replace_all_uses_with(call_lin)
        count += 1

    if count > 0:
        gm.graph.eliminate_dead_code()
        gm.recompile()
    return count


def run_egraph_simplification(
    gm: fx.GraphModule,
    config: AlgebraicConfig,
    hardware: HardwareProfile,
    example_inputs: tuple[Any, ...] | None = None,
) -> list[RewriteEvent]:
    """Run local equality saturation over algebraic tensor subgraphs in `gm`."""
    if not config.enable_egraph:
        return []

    propagate_metadata(gm, example_inputs)
    modules = dict(gm.named_modules())
    eg = EGraph()
    fx_to_cid: dict[fx.Node, int] = {}
    cid_to_leaf_fx: dict[int, fx.Node] = {}
    algebraic_nodes: set[fx.Node] = set()

    def _lift_arg(arg: Any) -> int | None:
        if isinstance(arg, fx.Node):
            return fx_to_cid.get(arg)
        if isinstance(arg, (int, float)) and not isinstance(arg, bool):
            fval = float(arg)
            return eg.add(
                ENode("scalar", (), (fval,)),
                ClassMeta(shape=(), dtype=torch.float32, is_const=True, scalar_val=fval),
            )
        return None

    # 1. Lift FX graph into E-Graph
    linear_weight_buf_idx = 0
    for node in gm.graph.nodes:
        if node.op == "output":
            continue

        shape, dtype = extract_node_shape_dtype(node)
        is_const = bool(node.meta.get("is_static_const", node.op == "get_attr"))

        if not _is_algebraic_node(node, modules):
            scalar_val: float | None = None
            if node.op == "get_attr":
                val = resolve_attr(gm, str(node.target))
                if isinstance(val, torch.Tensor) and val.numel() == 1:
                    scalar_val = float(val.item())
            cid = eg.add(
                ENode("leaf", (), (node.name,)),
                ClassMeta(shape=shape, dtype=dtype, is_const=is_const, scalar_val=scalar_val),
            )
            fx_to_cid[node] = cid
            cid_to_leaf_fx[cid] = node
            continue

        # Algebraic node: lower to canonical E-Graph ops
        lifted_cid: int | None = None
        if node.op == "call_module":
            lin_mod = modules[str(node.target)]
            assert isinstance(lin_mod, nn.Linear)
            x_cid = _lift_arg(node.args[0])
            if x_cid is not None:
                # Register transposed weight [in, out] as a temporary buffer attribute so E-Graph can reason on it
                wt_name = f"_eg_lin_wt_{linear_weight_buf_idx}"
                linear_weight_buf_idx += 1
                wt_tensor = lin_mod.weight.detach().t().contiguous()
                gm.register_buffer(wt_name, wt_tensor)
                with gm.graph.inserting_before(node):
                    wt_fx = gm.graph.get_attr(wt_name)
                    wt_fx.meta["markat_shape"] = tuple(wt_tensor.shape)
                    wt_fx.meta["markat_dtype"] = wt_tensor.dtype
                    wt_fx.meta["is_static_const"] = True
                wt_cid = eg.add(
                    ENode("leaf", (), (wt_fx.name,)),
                    ClassMeta(shape=tuple(wt_tensor.shape), dtype=wt_tensor.dtype, is_const=True),
                )
                cid_to_leaf_fx[wt_cid] = wt_fx
                mm_cid = eg.add(
                    ENode("matmul", (x_cid, wt_cid)),
                    ClassMeta(shape=shape, dtype=dtype, is_const=is_const),
                )
                if lin_mod.bias is not None:
                    b_name = f"_eg_lin_b_{linear_weight_buf_idx}"
                    b_tensor = lin_mod.bias.detach().clone()
                    gm.register_buffer(b_name, b_tensor)
                    with gm.graph.inserting_before(node):
                        b_fx = gm.graph.get_attr(b_name)
                        b_fx.meta["markat_shape"] = tuple(b_tensor.shape)
                        b_fx.meta["markat_dtype"] = b_tensor.dtype
                        b_fx.meta["is_static_const"] = True
                    b_cid = eg.add(
                        ENode("leaf", (), (b_fx.name,)),
                        ClassMeta(shape=tuple(b_tensor.shape), dtype=b_tensor.dtype, is_const=True),
                    )
                    cid_to_leaf_fx[b_cid] = b_fx
                    lifted_cid = eg.add(
                        ENode("add", (mm_cid, b_cid)),
                        ClassMeta(shape=shape, dtype=dtype, is_const=is_const),
                    )
                else:
                    lifted_cid = mm_cid

        else:
            # Registry-driven dispatch: the lifting gate already resolved this
            # target through ``lookup_op`` (identity-keyed for call_function
            # targets, so fx-wrapped helpers whose name collides with a
            # registered method, like a free ``matmul``, stay ``None`` here and
            # opaque) and confirmed it is ``liftable``; cost-only descriptors
            # are rejected by the gate and never reach this dispatch. Lowering
            # keys on the canonical descriptor name; every
            # arity and argument-type guard is kept from the pre-registry
            # dispatch, so any non-matching call falls through to the opaque
            # leaf fallback below.
            descriptor = lookup_op(node)
            op_name = descriptor.name if descriptor is not None else None
            if op_name == "add" and len(node.args) == 2:
                c0, c1 = _lift_arg(node.args[0]), _lift_arg(node.args[1])
                if c0 is not None and c1 is not None:
                    lifted_cid = eg.add(ENode("add", (c0, c1)), ClassMeta(shape=shape, dtype=dtype, is_const=is_const))
            elif op_name == "sub" and len(node.args) == 2:
                c0, c1 = _lift_arg(node.args[0]), _lift_arg(node.args[1])
                if c0 is not None and c1 is not None:
                    lifted_cid = eg.add(ENode("sub", (c0, c1)), ClassMeta(shape=shape, dtype=dtype, is_const=is_const))
            elif op_name == "mul" and len(node.args) == 2:
                c0, c1 = _lift_arg(node.args[0]), _lift_arg(node.args[1])
                if c0 is not None and c1 is not None:
                    lifted_cid = eg.add(ENode("mul", (c0, c1)), ClassMeta(shape=shape, dtype=dtype, is_const=is_const))
            elif op_name == "div" and len(node.args) == 2:
                c0, c1 = _lift_arg(node.args[0]), _lift_arg(node.args[1])
                if c0 is not None and c1 is not None:
                    lifted_cid = eg.add(ENode("div", (c0, c1)), ClassMeta(shape=shape, dtype=dtype, is_const=is_const))
            elif op_name == "neg" and len(node.args) == 1:
                c0 = _lift_arg(node.args[0])
                if c0 is not None:
                    lifted_cid = eg.add(ENode("neg", (c0,)), ClassMeta(shape=shape, dtype=dtype, is_const=is_const))
            elif op_name in ("matmul", "mm", "bmm") and len(node.args) == 2:
                c0, c1 = _lift_arg(node.args[0]), _lift_arg(node.args[1])
                if c0 is not None and c1 is not None:
                    lifted_cid = eg.add(ENode("matmul", (c0, c1)), ClassMeta(shape=shape, dtype=dtype, is_const=is_const))
            elif op_name == "linear" and len(node.args) in (2, 3):
                c_x = _lift_arg(node.args[0])
                c_w = _lift_arg(node.args[1])
                if c_x is not None and c_w is not None:
                    w_shape = eg.classes[eg.find(c_w)].meta.shape
                    wt_shape = (w_shape[1], w_shape[0]) if w_shape and len(w_shape) == 2 else None
                    c_wt = eg.add(
                        ENode("transpose", (c_w,), (0, 1)),
                        ClassMeta(
                            shape=wt_shape,
                            dtype=dtype,
                            is_const=eg.classes[eg.find(c_w)].meta.is_const,
                        ),
                    )
                    mm_cid = eg.add(
                        ENode("matmul", (c_x, c_wt)),
                        ClassMeta(shape=shape, dtype=dtype, is_const=is_const),
                    )
                    if len(node.args) == 3 and node.args[2] is not None:
                        c_b = _lift_arg(node.args[2])
                        if c_b is not None:
                            lifted_cid = eg.add(
                                ENode("add", (mm_cid, c_b)),
                                ClassMeta(shape=shape, dtype=dtype, is_const=is_const),
                            )
                    else:
                        lifted_cid = mm_cid
            elif op_name == "transpose" and len(node.args) == 3:
                c0 = _lift_arg(node.args[0])
                if c0 is not None and isinstance(node.args[1], int) and isinstance(node.args[2], int):
                    lifted_cid = eg.add(
                        ENode("transpose", (c0,), (int(node.args[1]), int(node.args[2]))),
                        ClassMeta(shape=shape, dtype=dtype, is_const=is_const),
                    )
            elif op_name == "t" and len(node.args) == 1:
                c0 = _lift_arg(node.args[0])
                if c0 is not None:
                    lifted_cid = eg.add(
                        ENode("transpose", (c0,), (0, 1)),
                        ClassMeta(shape=shape, dtype=dtype, is_const=is_const),
                    )
            elif op_name == "permute" and len(node.args) >= 2:
                c0 = _lift_arg(node.args[0])
                raw_dims = node.args[1] if isinstance(node.args[1], (tuple, list)) else node.args[1:]
                if c0 is not None and all(isinstance(d, int) for d in raw_dims):
                    lifted_cid = eg.add(
                        ENode("permute", (c0,), (tuple(int(d) for d in raw_dims),)),
                        ClassMeta(shape=shape, dtype=dtype, is_const=is_const),
                    )
            elif op_name in ("reshape", "view") and len(node.args) >= 2:
                c0 = _lift_arg(node.args[0])
                raw_dims = node.args[1] if isinstance(node.args[1], (tuple, list)) else node.args[1:]
                if c0 is not None and all(isinstance(d, int) for d in raw_dims):
                    lifted_cid = eg.add(
                        ENode("reshape", (c0,), (tuple(int(d) for d in raw_dims),)),
                        ClassMeta(shape=shape, dtype=dtype, is_const=is_const),
                    )
            elif op_name == "contiguous" and len(node.args) == 1:
                c0 = _lift_arg(node.args[0])
                if c0 is not None:
                    lifted_cid = eg.add(
                        ENode("contiguous", (c0,)),
                        ClassMeta(shape=shape, dtype=dtype, is_const=is_const),
                    )

        if lifted_cid is None:
            # Fallback to opaque leaf if arguments couldn't be lifted
            cid = eg.add(
                ENode("leaf", (), (node.name,)),
                ClassMeta(shape=shape, dtype=dtype, is_const=is_const),
            )
            fx_to_cid[node] = cid
            cid_to_leaf_fx[cid] = node
        else:
            fx_to_cid[node] = lifted_cid
            algebraic_nodes.add(node)

    if not algebraic_nodes:
        gm.graph.eliminate_dead_code()
        gm.recompile()
        return []

    # 2. Identify sink algebraic nodes (used by non-algebraic nodes or output)
    sink_nodes: list[fx.Node] = []
    for node in gm.graph.nodes:
        if node in algebraic_nodes:
            if any(user not in algebraic_nodes for user in node.users):
                sink_nodes.append(node)

    # 3. Run Equality Saturation
    rules = build_standard_rules()
    cost_model = RooflineCostModel(hardware)
    cost_fn = _make_enode_cost_fn(cost_model)

    pre_best = eg.extract_best(cost_fn)
    pre_sink_cost = sum(pre_best[eg.find(fx_to_cid[s])][0] for s in sink_nodes)

    triggered_rules = eg.saturate(
        rules,
        max_iterations=config.egraph_max_iterations,
        node_limit=config.egraph_node_limit,
    )
    if not triggered_rules:
        # Clean up temporary buffers we added for Linear lifting
        gm.graph.eliminate_dead_code()
        _cleanup_unused_submodules_and_buffers(gm)
        gm.recompile()
        return []

    post_best = eg.extract_best(cost_fn)
    post_sink_cost = sum(post_best[eg.find(fx_to_cid[s])][0] for s in sink_nodes)

    # Only splice if equality saturation strictly improved cost or simplified an equivalence to a leaf/shorter chain
    if post_sink_cost >= pre_sink_cost - 1e-9:
        gm.graph.eliminate_dead_code()
        _cleanup_unused_submodules_and_buffers(gm)
        gm.recompile()
        return []

    # 4. Emit extracted optimal DAG back into FX graph in guaranteed topological order
    nodes_before = len([n for n in gm.graph.nodes if n.op in ("call_function", "call_method", "call_module")])
    name_to_leaf: dict[str, fx.Node] = {n.name: n for n in gm.graph.nodes}
    emitted: dict[int, Any] = {}

    def _topo_index_map() -> dict[fx.Node, int]:
        return {n: idx for idx, n in enumerate(gm.graph.nodes)}

    first_non_placeholder = next(
        (n for n in gm.graph.nodes if n.op != "placeholder"),
        next(iter(gm.graph.nodes)),
    )

    def _emit_class(cid: int) -> Any:
        rcid = eg.find(cid)
        if rcid in emitted:
            return emitted[rcid]

        _, enode = post_best[rcid]
        if enode.op == "leaf":
            leaf_node = name_to_leaf[enode.attrs[0]]
            emitted[rcid] = leaf_node
            return leaf_node
        if enode.op == "scalar":
            val = enode.attrs[0]
            emitted[rcid] = val
            return val

        child_vals = [_emit_class(a) for a in enode.args]
        idx_map = _topo_index_map()
        fx_deps = [v for v in child_vals if isinstance(v, fx.Node)]
        if fx_deps:
            anchor = max(fx_deps, key=lambda n: idx_map[n])
            insert_ctx = gm.graph.inserting_after(anchor)
        else:
            insert_ctx = gm.graph.inserting_before(first_non_placeholder)

        with insert_ctx:
            if enode.op == "add":
                fx_n = gm.graph.call_function(operator.add, (child_vals[0], child_vals[1]))
            elif enode.op == "sub":
                fx_n = gm.graph.call_function(operator.sub, (child_vals[0], child_vals[1]))
            elif enode.op == "mul":
                fx_n = gm.graph.call_function(operator.mul, (child_vals[0], child_vals[1]))
            elif enode.op == "div":
                fx_n = gm.graph.call_function(operator.truediv, (child_vals[0], child_vals[1]))
            elif enode.op == "neg":
                fx_n = gm.graph.call_function(operator.neg, (child_vals[0],))
            elif enode.op == "matmul":
                fx_n = gm.graph.call_function(torch.matmul, (child_vals[0], child_vals[1]))
            elif enode.op == "transpose":
                fx_n = gm.graph.call_function(
                    torch.transpose, (child_vals[0], enode.attrs[0], enode.attrs[1])
                )
            elif enode.op == "permute":
                fx_n = gm.graph.call_function(torch.permute, (child_vals[0], enode.attrs[0]))
            elif enode.op == "reshape":
                fx_n = gm.graph.call_function(torch.reshape, (child_vals[0], enode.attrs[0]))
            elif enode.op == "contiguous":
                fx_n = gm.graph.call_method("contiguous", (child_vals[0],))
            else:
                raise RuntimeError(f"Unknown ENode op during extraction: {enode.op}")

            ec_meta = eg.classes[rcid].meta
            fx_n.meta["markat_shape"] = ec_meta.shape
            fx_n.meta["markat_dtype"] = ec_meta.dtype
            fx_n.meta["is_static_const"] = ec_meta.is_const

        emitted[rcid] = fx_n
        return fx_n

    for sink in sink_nodes:
        replacement = _emit_class(fx_to_cid[sink])
        if replacement is sink:
            continue
        if not isinstance(replacement, fx.Node):
            # Scalar constant result: wrap in tensor buffer if sink was a tensor
            buf_name = f"_eg_scalar_out_{sink.name}"
            s_shape = sink.meta.get("markat_shape") or ()
            s_dtype = sink.meta.get("markat_dtype") or torch.float32
            gm.register_buffer(buf_name, torch.full(s_shape, float(replacement), dtype=s_dtype))
            with gm.graph.inserting_before(sink):
                replacement = gm.graph.get_attr(buf_name)

        for user in list(sink.users.keys()):
            if user not in algebraic_nodes:
                if sink.op == "call_module" and isinstance(replacement, fx.Node):
                    replacement.meta["orig_module_name"] = str(sink.target)
                user.replace_input_with(sink, replacement)

    gm.graph.eliminate_dead_code()
    gm.recompile()

    # Fold constant subtrees materialized by e-graph re-association/merging (e.g., W + A @ B)
    from markat.passes.folding import fold_constants

    fold_constants(gm)
    resynthesize_linear_modules(gm)
    _cleanup_unused_submodules_and_buffers(gm)
    gm.graph.lint()
    gm.recompile()
    propagate_metadata(gm, example_inputs)

    nodes_after = len([n for n in gm.graph.nodes if n.op in ("call_function", "call_method", "call_module")])
    return [
        RewriteEvent(
            phase="algebraic_egraph",
            rule_name="+".join(triggered_rules[:5]),
            description=(
                f"Equality saturation applied {len(triggered_rules)} rule(s) "
                f"({', '.join(triggered_rules)}), reducing subgraph cost "
                f"{pre_sink_cost * 1e3:.3f} us -> {post_sink_cost * 1e3:.3f} us"
            ),
            nodes_before=nodes_before,
            nodes_after=nodes_after,
        )
    ]


def _cleanup_unused_submodules_and_buffers(gm: fx.GraphModule) -> None:
    """Remove orphaned leaf submodules and temporary `_eg_` buffers not referenced by the graph."""
    used_modules = {str(n.target) for n in gm.graph.nodes if n.op == "call_module"}
    used_attrs = {str(n.target) for n in gm.graph.nodes if n.op == "get_attr"}

    for name, mod in list(gm.named_children()):
        # Check if `name` or any nested submodule under `name` is referenced
        if not any(u == name or u.startswith(f"{name}.") for u in used_modules | used_attrs):
            delattr(gm, name)

    for buf_name in list(gm._buffers.keys()):
        if buf_name not in used_attrs:
            del gm._buffers[buf_name]
