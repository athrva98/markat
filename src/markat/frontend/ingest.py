# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Ingest nn.Module, FX GraphModule, ExportedProgram, or ScriptModule into canonical FX."""

from __future__ import annotations

import copy
import operator
import warnings
from typing import Any

import torch
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F

from markat.ir.weight_store import cow_clone


class MarkatTracer(fx.Tracer):
    """FX Tracer that keeps structural leaf modules intact for high-level pattern analysis."""

    LEAF_TYPES = (
        nn.MultiheadAttention,
        nn.Linear,
        nn.Conv1d,
        nn.Conv2d,
        nn.Conv3d,
        nn.BatchNorm1d,
        nn.BatchNorm2d,
        nn.LayerNorm,
        nn.RMSNorm if hasattr(nn, "RMSNorm") else nn.LayerNorm,
        nn.Embedding,
    )

    def is_leaf_module(self, m: nn.Module, module_qualified_name: str) -> bool:
        if isinstance(m, self.LEAF_TYPES):
            return True
        if getattr(m, "_markat_is_leaf", False):
            return True
        return super().is_leaf_module(m, module_qualified_name)


def _translate_torchscript_static(script_mod: torch.jit.ScriptModule) -> fx.GraphModule:
    """Translate a static TorchScript graph (aten/prim ops) into an FX GraphModule."""
    root = nn.Module()
    # Copy parameters and buffers onto root module
    for name, param in script_mod.named_parameters():
        parts = name.split(".")
        curr = root
        for p in parts[:-1]:
            if not hasattr(curr, p):
                setattr(curr, p, nn.Module())
            curr = getattr(curr, p)
        curr.register_parameter(parts[-1], nn.Parameter(param.detach().clone(), requires_grad=False))

    for name, buf in script_mod.named_buffers():
        parts = name.split(".")
        curr = root
        for p in parts[:-1]:
            if not hasattr(curr, p):
                setattr(curr, p, nn.Module())
            curr = getattr(curr, p)
        curr.register_buffer(parts[-1], buf.detach().clone())

    ts_graph = script_mod.inlined_graph
    fx_graph = fx.Graph()
    val_map: dict[Any, Any] = {}
    attr_paths: dict[Any, str] = {}

    inputs = list(ts_graph.inputs())
    # First input in ScriptModule graph is `self`
    self_val = inputs[0] if inputs else None
    if self_val is not None:
        attr_paths[self_val] = ""
    for inp in inputs[1:]:
        clean_name = inp.debugName().replace(".", "_")
        if not clean_name.isidentifier():
            clean_name = f"arg_{len(val_map)}"
        val_map[inp] = fx_graph.placeholder(clean_name)

    aten_map: dict[str, Any] = {
        "aten::matmul": torch.matmul,
        "aten::mm": torch.mm,
        "aten::bmm": torch.bmm,
        "aten::linear": F.linear,
        "aten::relu": F.relu,
        "aten::gelu": F.gelu,
        "aten::silu": F.silu,
        "aten::sigmoid": torch.sigmoid,
        "aten::tanh": torch.tanh,
        "aten::softmax": torch.softmax,
        "aten::transpose": torch.transpose,
        "aten::t": torch.t,
        "aten::permute": torch.permute,
        "aten::reshape": torch.reshape,
        "aten::view": torch.reshape,
        "aten::contiguous": lambda x: x.contiguous(),
        "aten::layer_norm": F.layer_norm,
        "aten::scaled_dot_product_attention": F.scaled_dot_product_attention,
    }

    const_idx = 0
    for node in ts_graph.nodes():
        kind = node.kind()
        outs = list(node.outputs())
        ins = list(node.inputs())

        if kind == "prim::Constant":
            out = outs[0]
            val = out.toIValue()
            if isinstance(val, torch.Tensor):
                buf_name = f"_ts_const_{const_idx}"
                const_idx += 1
                root.register_buffer(buf_name, val.detach().clone())
                val_map[out] = fx_graph.get_attr(buf_name)
            else:
                val_map[out] = val
        elif kind == "prim::GetAttr":
            base = ins[0]
            attr_name = node.s("name")
            prefix = attr_paths.get(base, "")
            full_path = f"{prefix}.{attr_name}" if prefix else attr_name
            out = outs[0]
            # Check if full_path resolves to a Tensor or sub-Module
            sub = root
            for p in full_path.split("."):
                sub = getattr(sub, p)
            if isinstance(sub, (torch.Tensor, nn.Parameter)):
                val_map[out] = fx_graph.get_attr(full_path)
            else:
                attr_paths[out] = full_path
        elif kind == "prim::ListConstruct":
            val_map[outs[0]] = [val_map[i] for i in ins]
        elif kind == "prim::TupleConstruct":
            val_map[outs[0]] = tuple(val_map[i] for i in ins)
        elif kind == "prim::NumToTensor":
            val_map[outs[0]] = fx_graph.call_function(torch.as_tensor, (val_map[ins[0]],))
        elif kind in ("prim::TupleUnpack", "prim::ListUnpack"):
            src = val_map[ins[0]]
            for idx, out in enumerate(outs):
                if isinstance(src, (tuple, list)):
                    val_map[out] = src[idx]
                else:
                    val_map[out] = fx_graph.call_function(operator.getitem, (src, idx))
        elif kind in ("aten::add", "aten::add_"):
            a, b = val_map[ins[0]], val_map[ins[1]]
            alpha = val_map.get(ins[2], 1) if len(ins) > 2 else 1
            if alpha != 1:
                b = fx_graph.call_function(operator.mul, (b, alpha))
            val_map[outs[0]] = fx_graph.call_function(operator.add, (a, b))
        elif kind in ("aten::sub", "aten::sub_"):
            a, b = val_map[ins[0]], val_map[ins[1]]
            val_map[outs[0]] = fx_graph.call_function(operator.sub, (a, b))
        elif kind in ("aten::mul", "aten::mul_"):
            a, b = val_map[ins[0]], val_map[ins[1]]
            val_map[outs[0]] = fx_graph.call_function(operator.mul, (a, b))
        elif kind in ("aten::div", "aten::div_"):
            a, b = val_map[ins[0]], val_map[ins[1]]
            rounding_mode = val_map.get(ins[2]) if len(ins) > 2 else None
            if rounding_mode is None:
                val_map[outs[0]] = fx_graph.call_function(operator.truediv, (a, b))
            elif rounding_mode in ("trunc", "floor"):
                val_map[outs[0]] = fx_graph.call_function(
                    torch.div, (a, b), {"rounding_mode": rounding_mode}
                )
            else:
                raise ValueError(
                    f"Unsupported rounding_mode {rounding_mode!r} on TorchScript node {kind!r}"
                )
        elif kind == "aten::addmm":
            bias, mat1, mat2 = val_map[ins[0]], val_map[ins[1]], val_map[ins[2]]
            val_map[outs[0]] = fx_graph.call_function(torch.addmm, (bias, mat1, mat2))
        elif kind in aten_map:
            args = tuple(val_map[i] for i in ins)
            # Filter trailing None args for functions that don't take extra optional positional Nones
            if kind in ("aten::relu", "aten::sigmoid", "aten::tanh", "aten::t", "aten::contiguous"):
                args = (args[0],)
            elif kind == "aten::softmax":
                args = (args[0], args[1])
            elif kind == "aten::gelu":
                args = (args[0],) if len(args) < 2 or args[1] == "none" else (args[0], args[1])
            val_map[outs[0]] = fx_graph.call_function(aten_map[kind], args)
        else:
            # Generic fallback to torch.ops.aten
            op_name = kind.split("::")[-1]
            aten_fn = getattr(torch.ops.aten, op_name, None)
            if aten_fn is None:
                raise RuntimeError(f"Unsupported TorchScript node kind '{kind}' without example_inputs")
            args = tuple(val_map[i] for i in ins)
            val_map[outs[0]] = fx_graph.call_function(aten_fn, args)

    ret_outs = list(ts_graph.outputs())
    if len(ret_outs) == 1:
        fx_graph.output(val_map[ret_outs[0]])
    else:
        fx_graph.output(tuple(val_map[o] for o in ret_outs))

    gm = fx.GraphModule(root, fx_graph)
    gm.eval()
    return gm


_EXPORT_GUARD_ASSERT_NAMES: frozenset[str] = frozenset(
    {"_assert_scalar", "_assert_async"}
)
_EXPORT_DEAD_GUARD_OPS: frozenset[Any] = frozenset(
    {
        operator.eq,
        operator.ne,
        operator.ge,
        operator.gt,
        operator.le,
        operator.lt,
        torch.all,
        torch.any,
    }
)
_EXPORT_DEAD_GUARD_NAMES: frozenset[str] = frozenset(
    {
        "item",
        "_local_scalar_dense",
        "sym_ite",
        "eq",
        "ne",
        "ge",
        "gt",
        "le",
        "lt",
        "all",
        "any",
        "_is_all_true",
        "_is_any_true",
    }
)


def _target_op_name(target: Any) -> str:
    packet = getattr(target, "overloadpacket", target)
    name = getattr(packet, "__name__", "")
    if name:
        return str(name)
    return str(target).split(".")[-1]


def _is_export_guard_assert(target: Any) -> bool:
    return _target_op_name(target) in _EXPORT_GUARD_ASSERT_NAMES


def _is_dead_guard_node(node: fx.Node) -> bool:
    if node.op != "call_function" or node.users:
        return False
    if node.target in _EXPORT_DEAD_GUARD_OPS:
        return True
    name = _target_op_name(node.target)
    return name in _EXPORT_DEAD_GUARD_NAMES


def _unwrap_exported_program(ep: torch.export.ExportedProgram) -> fx.GraphModule:
    """Convert an `ExportedProgram` into a clean, mutable, guard-free `fx.GraphModule`."""
    ep_gm = ep.module()
    root = nn.Module()

    for name, param in ep_gm.named_parameters():
        parts = name.split(".")
        curr = root
        for p in parts[:-1]:
            if not hasattr(curr, p):
                setattr(curr, p, nn.Module())
            curr = getattr(curr, p)
        curr.register_parameter(parts[-1], nn.Parameter(param.detach(), requires_grad=False))

    for name, buf in ep_gm.named_buffers():
        parts = name.split(".")
        curr = root
        for p in parts[:-1]:
            if not hasattr(curr, p):
                setattr(curr, p, nn.Module())
            curr = getattr(curr, p)
        # Share the exported program's storage instead of duplicating state.
        # The caller still owns that storage; the returned graph is a module-tree
        # clone, not a storage clone, and must treat it as read-only.
        curr.register_buffer(parts[-1], buf.detach())

    # Lifted inline tensor constants (e.g. torch.tensor(...) inside forward())
    # live in ep.constants rather than named_parameters() or named_buffers(),
    # yet get_attr nodes in ep.module().graph target their dotted paths.
    for name, const in (getattr(ep, "constants", None) or {}).items():
        parts = name.split(".")
        curr = root
        for p in parts[:-1]:
            if not hasattr(curr, p):
                setattr(curr, p, nn.Module())
            curr = getattr(curr, p)
        if not hasattr(curr, parts[-1]):
            if isinstance(const, torch.Tensor):
                curr.register_buffer(parts[-1], const.detach(), persistent=False)
            else:
                setattr(curr, parts[-1], const)

    for name, submod in ep_gm.named_modules():
        if not name or name == "_guards_fn":
            continue
        parts = name.split(".")
        curr = root
        for p in parts[:-1]:
            if not hasattr(curr, p):
                setattr(curr, p, nn.Module())
            curr = getattr(curr, p)
        if not hasattr(curr, parts[-1]):
            setattr(curr, parts[-1], copy.deepcopy(submod))

    is_single_tensor_return = bool(
        ep.call_spec is not None
        and ep.call_spec.out_spec is not None
        and ep.call_spec.out_spec.is_leaf()
    )

    new_graph = fx.Graph()
    val_map: dict[fx.Node, fx.Node] = {}
    for node in ep_gm.graph.nodes:
        if node.op == "call_module" and str(node.target) == "_guards_fn":
            continue
        if node.op == "call_function" and _is_export_guard_assert(node.target):
            if node.users:
                raise RuntimeError(
                    f"Cannot skip data-dependent assertion node {node.name!r} "
                    f"({node.target}) with downstream users {[u.name for u in node.users]}"
                )
            continue
        if (
            node.op == "output"
            and is_single_tensor_return
            and len(node.args) == 1
            and isinstance(node.args[0], (tuple, list))
            and len(node.args[0]) == 1
        ):
            inner = node.args[0][0]
            mapped_inner = val_map[inner] if isinstance(inner, fx.Node) else inner
            val_map[node] = new_graph.output(mapped_inner)
        else:
            val_map[node] = new_graph.node_copy(node, lambda n: val_map[n])

    # Lower any surviving aten._is_all_true / aten._is_any_true nodes to torch.all / torch.any
    # so ONNX opset 17 export succeeds even on live boolean reductions.
    for node in list(new_graph.nodes):
        if node.op == "call_function":
            op_name = _target_op_name(node.target)
            if op_name == "_is_all_true":
                node.target = torch.all
            elif op_name == "_is_any_true":
                node.target = torch.any
            elif op_name == "full" and "dtype" not in node.kwargs:
                # torch.onnx.export(dynamo=True) can lower implicit integer
                # `aten.full(size, 0)` to FLOAT instead of FakeTensor's int64.
                meta_val = node.meta.get("val")
                meta_dtype = getattr(meta_val, "dtype", None)
                if isinstance(meta_dtype, torch.dtype):
                    node.kwargs = {**node.kwargs, "dtype": meta_dtype}

    # Erase dead guard assertion chains (aten.item / _local_scalar_dense / sym_ite / comparisons).
    changed = True
    while changed:
        changed = False
        for node in reversed(list(new_graph.nodes)):
            if _is_dead_guard_node(node):
                new_graph.erase_node(node)
                changed = True
    new_graph.lint()

    # Copy any surviving get_attr targets that live on ep_gm as plain Python
    # attributes (not parameters/buffers/ep.constants; emitted by torch 2.13+
    # for constant specs such as Llama masking metadata).
    for node in new_graph.nodes:
        if node.op != "get_attr":
            continue
        parts = str(node.target).split(".")
        curr_root: Any = root
        missing_on_root = False
        for p in parts:
            if not hasattr(curr_root, p):
                missing_on_root = True
                break
            curr_root = getattr(curr_root, p)
        if not missing_on_root:
            continue
        curr_ep: Any = ep_gm
        found_on_ep = True
        for p in parts:
            if not hasattr(curr_ep, p):
                found_on_ep = False
                break
            curr_ep = getattr(curr_ep, p)
        if not found_on_ep:
            continue
        curr_dst: Any = root
        for p in parts[:-1]:
            if not hasattr(curr_dst, p):
                setattr(curr_dst, p, nn.Module())
            curr_dst = getattr(curr_dst, p)
        if isinstance(curr_ep, torch.Tensor):
            curr_dst.register_buffer(parts[-1], curr_ep.detach(), persistent=False)
        else:
            setattr(curr_dst, parts[-1], curr_ep)

    gm = fx.GraphModule(root, new_graph)
    gm.eval()
    return gm


def _shorten_trace_error(trace_err: Exception) -> str:
    """First line of a trace failure, capped so the fallback warning stays one line."""
    lines = str(trace_err).strip().splitlines()
    reason = lines[0].strip() if lines else ""
    if not reason:
        reason = type(trace_err).__name__
    if len(reason) > 200:
        reason = f"{reason[:197].rstrip()}..."
    return reason


def ingest_model(
    model: nn.Module | fx.GraphModule | torch.export.ExportedProgram | torch.jit.ScriptModule,
    example_inputs: tuple[Any, ...] | None = None,
    frontend: str = "auto",
    dynamic_shapes: Any | None = None,
) -> fx.GraphModule:
    """Ingest a PyTorch model or exported program into an eval-mode FX GraphModule.

    The module tree is cloned (the caller's modules are not modified), but
    registered parameter and buffer storage is shared copy-on-write: the returned
    graph aliases the caller's tensors until a pass materializes a replacement.
    Treat the caller model as read-only for the lifetime of the returned graph;
    mutating its weights after ingestion is visible through the graph.

    `dynamic_shapes` (a `torch.export.Dim` specification) is forwarded to
    `torch.export.export` on the export and trace-fallback paths. The other
    ingestion paths (symbolic FX tracing, direct `ExportedProgram`, TorchScript,
    and a pre-traced `GraphModule`) ignore it, because they carry no export
    step to configure; the declaration is re-applied at ONNX export instead.

    `frontend` is validated against `("auto", "fx", "export")` and otherwise
    ignored for pre-exported `torch.export.ExportedProgram` and
    `torch.jit.ScriptModule` inputs.

    When symbolic tracing fails and `example_inputs` enables the
    `torch.export` fallback, a `RuntimeWarning` naming the trace failure is
    emitted once per call: the exported graph can carry `aten.*` ops the
    rewrites do not lift. An explicit `frontend="export"` does not warn.
    """
    if frontend not in ("auto", "fx", "export"):
        raise ValueError(
            f"Unsupported frontend {frontend!r}; expected one of ('auto', 'fx', 'export')."
        )

    # 1. Handle torch.export.ExportedProgram directly
    if isinstance(model, torch.export.ExportedProgram):
        return _unwrap_exported_program(model)

    # 2. Handle TorchScript ScriptModule
    if isinstance(model, torch.jit.ScriptModule):
        if example_inputs is not None:
            try:
                from torch.fx.experimental.proxy_tensor import make_fx

                with torch.no_grad():
                    gm = make_fx(model)(*example_inputs)
                gm.eval()
                return gm
            except (RuntimeError, ValueError, TypeError, AttributeError) as make_fx_err:
                warnings.warn(
                    f"make_fx failed for ScriptModule ({type(make_fx_err).__name__}: "
                    f"{_shorten_trace_error(make_fx_err)}); falling back to static TorchScript translation.",
                    RuntimeWarning,
                    stacklevel=2,
                )
        return _translate_torchscript_static(model)

    # 3. Clone regular nn.Module / fx.GraphModule so caller's model is untouched.
    #    The clone shares untouched parameter/buffer storage; passes that mutate
    #    weights in place materialize their own copy first (copy-on-write).
    cloned = cow_clone(model)
    cloned.eval()
    for p in cloned.parameters():
        p.requires_grad_(False)

    if isinstance(cloned, fx.GraphModule) and frontend != "export":
        return cloned

    # 4. Explicit torch.export path
    if frontend == "export":
        if example_inputs is None:
            raise ValueError("frontend='export' requires `example_inputs`.")
        ep = torch.export.export(
            cloned, example_inputs, strict=False, dynamic_shapes=dynamic_shapes
        )
        return _unwrap_exported_program(ep)

    # 5. Default ("auto" or "fx"): try module-preserving MarkatTracer first;
    #    only fall back to torch.export when frontend="auto".
    try:
        tracer = MarkatTracer()
        graph = tracer.trace(cloned)
        gm = fx.GraphModule(cloned, graph)
        gm.eval()
        return gm
    except Exception as trace_err:
        if frontend == "fx":
            raise RuntimeError(
                f"Symbolic tracing failed with frontend='fx' ({type(trace_err).__name__}: {trace_err})."
            ) from trace_err
        if example_inputs is not None:
            ep = torch.export.export(
                cloned, example_inputs, strict=False, dynamic_shapes=dynamic_shapes
            )
            # Exactly one warning per ingest call: this is the sole fallback
            # site, reached once regardless of how many submodules the model
            # has. stacklevel=2 points at the direct caller (e.g. simplify()).
            warnings.warn(
                f"Symbolic tracing failed ({type(trace_err).__name__}: "
                f"{_shorten_trace_error(trace_err)}); falling back to torch.export. "
                "The exported graph may contain aten.* ops that the algebraic rewrites "
                "do not lift, so some rewrites may not fire on this graph.",
                RuntimeWarning,
                stacklevel=2,
            )
            return _unwrap_exported_program(ep)
        raise RuntimeError(
            f"Symbolic tracing failed ({trace_err}) and no `example_inputs` were provided for torch.export fallback."
        ) from trace_err
