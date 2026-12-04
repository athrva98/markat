# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Propagate concrete or symbolic shapes, dtypes, and constant provenance across FX graphs."""

from __future__ import annotations

import operator
from typing import Any

import sympy
import torch
import torch.fx as fx
from torch.fx.passes.shape_prop import ShapeProp
import torch.nn as nn
import torch.nn.functional as F


def resolve_attr(gm: fx.GraphModule, target: str) -> Any:
    """Resolve a dotted attribute path on an FX GraphModule."""
    atoms = target.split(".")
    attr_itr: Any = gm
    for atom in atoms:
        attr_itr = getattr(attr_itr, atom)
    return attr_itr


def _broadcast_shapes(
    s1: tuple[Any, ...] | None, s2: tuple[Any, ...] | None
) -> tuple[Any, ...] | None:
    if s1 is None:
        return s2
    if s2 is None:
        return s1
    out: list[Any] = []
    for d1, d2 in zip(reversed(s1), reversed(s2)):
        if d1 == 1:
            out.append(d2)
        elif d2 == 1:
            out.append(d1)
        elif d1 == d2:
            out.append(d1)
        elif isinstance(d1, int) and isinstance(d2, int):
            out.append(max(d1, d2))
        else:
            out.append(d1 if not isinstance(d1, int) else d2)
    longer = s1 if len(s1) > len(s2) else s2
    diff = abs(len(s1) - len(s2))
    return tuple(longer[:diff]) + tuple(reversed(out))


def propagate_symbolic_shapes(gm: fx.GraphModule) -> None:
    """Static symbolic shape and constant-provenance propagation when example_inputs are absent."""
    modules = dict(gm.named_modules())

    # Infer minimum rank and trailing feature dimension for each placeholder across multi-hop uses
    placeholders = [n for n in gm.graph.nodes if n.op == "placeholder"]
    min_rank: dict[fx.Node, int] = {p: 2 for p in placeholders}
    last_dim_hint: dict[fx.Node, Any] = {}
    seq_dim_hint: dict[fx.Node, int] = {}

    # Check if any 2D attention mask buffer exists on the module to hint sequence length in static mode
    for _, buf in gm.named_buffers():
        if buf.ndim == 2 and buf.shape[0] == buf.shape[1] and buf.shape[0] >= 4:
            for p in placeholders:
                seq_dim_hint[p] = int(buf.shape[0])
            break

    # Trace ancestor placeholder for each node
    anc_placeholder: dict[fx.Node, fx.Node] = {p: p for p in placeholders}
    for node in gm.graph.nodes:
        if node.op in ("call_function", "call_method", "call_module"):
            for inp in node.all_input_nodes:
                if inp in anc_placeholder and node not in anc_placeholder:
                    anc_placeholder[node] = anc_placeholder[inp]

            root_p = anc_placeholder.get(node)
            if root_p is None:
                continue

            if node.op == "call_module":
                mod = modules.get(str(node.target))
                if isinstance(mod, nn.Linear) and root_p not in last_dim_hint:
                    last_dim_hint[root_p] = mod.in_features
                elif isinstance(mod, nn.LayerNorm) and len(mod.normalized_shape) == 1 and root_p not in last_dim_hint:
                    last_dim_hint[root_p] = mod.normalized_shape[0]
                elif isinstance(mod, nn.MultiheadAttention):
                    min_rank[root_p] = max(min_rank[root_p], 3)
                    if root_p not in last_dim_hint:
                        last_dim_hint[root_p] = mod.embed_dim
                elif isinstance(mod, nn.Conv2d):
                    min_rank[root_p] = max(min_rank[root_p], 4)
                    last_dim_hint[root_p] = ("conv2d", mod.in_channels)
            else:
                tname = getattr(node.target, "__name__", str(node.target))
                if tname == "transpose" and len(node.args) >= 3:
                    d0, d1 = int(node.args[1]), int(node.args[2])
                    req = max(d0 + 1 if d0 >= 0 else abs(d0), d1 + 1 if d1 >= 0 else abs(d1))
                    min_rank[root_p] = max(min_rank[root_p], req)
                elif tname == "permute" and len(node.args) >= 2:
                    dims = node.args[1] if isinstance(node.args[1], (tuple, list)) else node.args[1:]
                    min_rank[root_p] = max(min_rank[root_p], len(dims))

    placeholder_hints: dict[fx.Node, tuple[Any, ...]] = {}
    sym_idx = 0
    for p in placeholders:
        hint = last_dim_hint.get(p)
        if isinstance(hint, tuple) and hint[0] == "conv2d":
            b_sym = sympy.Symbol(f"s{sym_idx}", integer=True, positive=True)
            sym_idx += 1
            placeholder_hints[p] = (b_sym, hint[1], 64, 64)
        else:
            rk = max(min_rank[p], 3 if p in seq_dim_hint else 2)
            dims_list: list[Any] = []
            for axis in range(rk - 1):
                if axis == 1 and p in seq_dim_hint:
                    dims_list.append(seq_dim_hint[p])
                else:
                    dims_list.append(sympy.Symbol(f"s{sym_idx}", integer=True, positive=True))
                    sym_idx += 1
            if hint is not None:
                dims_list.append(hint)
            else:
                dims_list.append(sympy.Symbol(f"s{sym_idx}", integer=True, positive=True))
                sym_idx += 1
            placeholder_hints[p] = tuple(dims_list)

    for node in gm.graph.nodes:
        if node.op == "placeholder":
            if node in placeholder_hints:
                node.meta["markat_shape"] = placeholder_hints[node]
            elif "markat_shape" not in node.meta:
                s0 = sympy.Symbol(f"s{sym_idx}", integer=True, positive=True)
                s1 = sympy.Symbol(f"s{sym_idx + 1}", integer=True, positive=True)
                sym_idx += 2
                node.meta["markat_shape"] = (s0, s1)
            node.meta["markat_dtype"] = torch.float32
            node.meta["is_static_const"] = False

        elif node.op == "get_attr":
            val = resolve_attr(gm, str(node.target))
            if isinstance(val, torch.Tensor):
                node.meta["markat_shape"] = tuple(val.shape)
                node.meta["markat_dtype"] = val.dtype
            node.meta["is_static_const"] = True

        elif node.op == "call_module":
            mod = modules.get(str(node.target))
            in_nodes = [a for a in node.args if isinstance(a, fx.Node)]
            in_shape = in_nodes[0].meta.get("markat_shape") if in_nodes else None
            in_dtype = in_nodes[0].meta.get("markat_dtype", torch.float32) if in_nodes else torch.float32
            node.meta["is_static_const"] = bool(in_nodes) and all(
                n.meta.get("is_static_const", False) for n in in_nodes
            )

            if isinstance(mod, nn.Linear) and in_shape is not None:
                node.meta["markat_shape"] = tuple(in_shape[:-1]) + (mod.out_features,)
                node.meta["markat_dtype"] = mod.weight.dtype
            elif isinstance(mod, nn.Conv2d) and in_shape is not None and len(in_shape) == 4:
                b, _, h, w = in_shape
                kh, kw = mod.kernel_size
                sh, sw = mod.stride
                ph, pw = mod.padding if isinstance(mod.padding, tuple) else (mod.padding, mod.padding)
                dh, dw = mod.dilation
                hout = (h + 2 * ph - dh * (kh - 1) - 1) // sh + 1
                wout = (w + 2 * pw - dw * (kw - 1) - 1) // sw + 1
                node.meta["markat_shape"] = (b, mod.out_channels, hout, wout)
                node.meta["markat_dtype"] = mod.weight.dtype
            elif isinstance(mod, nn.MultiheadAttention) and in_shape is not None:
                node.meta["markat_shape"] = in_shape
                node.meta["markat_dtype"] = in_dtype
            else:
                node.meta["markat_shape"] = in_shape
                node.meta["markat_dtype"] = in_dtype

        elif node.op in ("call_function", "call_method"):
            in_nodes = node.all_input_nodes
            node.meta["is_static_const"] = bool(in_nodes) and all(
                n.meta.get("is_static_const", False) for n in in_nodes
            )
            tname = getattr(node.target, "__name__", str(node.target))
            s0 = in_nodes[0].meta.get("markat_shape") if len(in_nodes) >= 1 else None
            s1 = in_nodes[1].meta.get("markat_shape") if len(in_nodes) >= 2 else None
            dt0 = in_nodes[0].meta.get("markat_dtype", torch.float32) if in_nodes else torch.float32

            if node.target in (torch.matmul, torch.bmm, torch.mm, operator.matmul) or tname in (
                "matmul",
                "bmm",
                "mm",
            ):
                if s0 is not None and s1 is not None and len(s0) >= 2 and len(s1) >= 2:
                    batch = _broadcast_shapes(s0[:-2], s1[:-2]) or ()
                    node.meta["markat_shape"] = batch + (s0[-2], s1[-1])
                node.meta["markat_dtype"] = dt0
            elif node.target is F.linear or tname == "linear":
                if s0 is not None and s1 is not None:
                    node.meta["markat_shape"] = tuple(s0[:-1]) + (s1[0],)
                node.meta["markat_dtype"] = dt0
            elif tname in ("add", "sub", "mul", "truediv"):
                node.meta["markat_shape"] = _broadcast_shapes(s0, s1)
                node.meta["markat_dtype"] = dt0
            elif tname == "transpose" and s0 is not None and len(node.args) >= 3:
                d0, d1 = int(node.args[1]), int(node.args[2])
                lst = list(s0)
                if -len(lst) <= d0 < len(lst) and -len(lst) <= d1 < len(lst):
                    lst[d0], lst[d1] = lst[d1], lst[d0]
                node.meta["markat_shape"] = tuple(lst)
                node.meta["markat_dtype"] = dt0
            elif tname == "t" and s0 is not None and len(s0) == 2:
                node.meta["markat_shape"] = (s0[1], s0[0])
                node.meta["markat_dtype"] = dt0
            elif tname == "permute" and s0 is not None:
                dims = node.args[1] if isinstance(node.args[1], (tuple, list)) else node.args[1:]
                node.meta["markat_shape"] = tuple(s0[int(d)] for d in dims)
                node.meta["markat_dtype"] = dt0
            else:
                node.meta["markat_shape"] = s0
                node.meta["markat_dtype"] = dt0


def propagate_metadata(
    gm: fx.GraphModule, example_inputs: tuple[Any, ...] | None = None
) -> fx.GraphModule:
    """Run concrete ShapeProp (if example_inputs provided) and symbolic provenance annotation."""
    if example_inputs is not None:
        try:
            with torch.no_grad():
                ShapeProp(gm).propagate(*example_inputs)
            for node in gm.graph.nodes:
                tmeta = node.meta.get("tensor_meta")
                if tmeta is not None and hasattr(tmeta, "shape"):
                    node.meta["markat_shape"] = tuple(tmeta.shape)
                    node.meta["markat_dtype"] = tmeta.dtype
                elif (
                    isinstance(tmeta, (tuple, list))
                    and len(tmeta) > 0
                    and hasattr(tmeta[0], "shape")
                ):
                    node.meta["markat_shape"] = tuple(tmeta[0].shape)
                    node.meta["markat_dtype"] = tmeta[0].dtype

                if node.op == "placeholder":
                    node.meta["is_static_const"] = False
                elif node.op == "get_attr":
                    node.meta["is_static_const"] = True
                elif node.op in ("call_function", "call_method", "call_module"):
                    in_nodes = node.all_input_nodes
                    # A call_module with parameters is const only if all its inputs are const (or zero inputs)
                    node.meta["is_static_const"] = bool(in_nodes) and all(
                        n.meta.get("is_static_const", False) for n in in_nodes
                    )
            return gm
        except Exception:
            pass

    propagate_symbolic_shapes(gm)
    return gm
