# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Propagate concrete or symbolic shapes, dtypes, and constant provenance across FX graphs."""

from __future__ import annotations

import operator
from collections.abc import Mapping
from typing import Any

import sympy
import torch
import torch.fx as fx
from torch.fx.passes.shape_prop import ShapeProp
import torch.nn as nn
import torch.nn.functional as F

from markat.ir.ops_registry import GRID_SAMPLE_TARGETS, lookup_op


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


def _spatial_tuple(value: Any, rank: int) -> tuple[Any, ...]:
    """Normalise an int or a length-``rank`` sequence to a ``rank``-tuple."""
    if isinstance(value, (tuple, list)):
        return tuple(value)
    return (value,) * rank


def _conv_out_dim(size: Any, kernel: Any, stride: Any, padding: Any, dilation: Any) -> Any:
    """Single spatial dimension of a forward convolution.

    Uses exact floor division, which sympy applies to symbolic dimensions as
    ``floor(...)`` so a declared dynamic axis stays symbolic instead of being
    forced to an int.
    """
    if isinstance(padding, str):
        if padding == "same":
            if isinstance(size, int) and isinstance(stride, int):
                return -(-size // stride)
            return sympy.ceiling(sympy.sympify(size) / int(stride))
        # "valid" (the only other accepted spelling) means no padding.
        padding = 0
    return (size + 2 * padding - dilation * (kernel - 1) - 1) // stride + 1


def _conv_transpose_out_dim(
    size: Any,
    kernel: Any,
    stride: Any,
    padding: Any,
    dilation: Any,
    output_padding: Any,
) -> Any:
    """Single spatial dimension of a transposed convolution."""
    return (size - 1) * stride - 2 * padding + dilation * (kernel - 1) + output_padding + 1


def _conv_output_shape(
    mod: nn.Module, in_shape: tuple[Any, ...]
) -> tuple[Any, ...] | None:
    """Exact output shape for the supported convolution modules, or ``None``.

    ``None`` means the input rank does not match the module, so the caller
    keeps the input shape rather than fabricating one.
    """
    if isinstance(mod, nn.ConvTranspose2d):
        if len(in_shape) != 4:
            return None
        out_spatial = tuple(
            _conv_transpose_out_dim(size, kernel, stride, padding, dilation, output_padding)
            for size, kernel, stride, padding, dilation, output_padding in zip(
                in_shape[2:],
                mod.kernel_size,
                mod.stride,
                mod.padding,
                mod.dilation,
                mod.output_padding,
            )
        )
        return (in_shape[0], mod.out_channels) + out_spatial
    # Forward convolution: the caller has already selected one of Conv1d/2d/3d.
    rank = len(mod.kernel_size)
    if len(in_shape) != rank + 2:
        return None
    kernel = _spatial_tuple(mod.kernel_size, rank)
    stride = _spatial_tuple(mod.stride, rank)
    dilation = _spatial_tuple(mod.dilation, rank)
    padding = _spatial_tuple(mod.padding, rank)
    out_spatial = tuple(
        _conv_out_dim(size, k, s, p, d)
        for size, k, s, p, d in zip(in_shape[2:], kernel, stride, padding, dilation)
    )
    return (in_shape[0], mod.out_channels) + out_spatial


def _scale_dim(dim: Any, scale: Any) -> Any:
    """Resolve ``floor(dim * scale)`` for a concrete or symbolic dimension."""
    ratio = sympy.Rational(scale)
    if isinstance(dim, int):
        return int(sympy.floor(dim * ratio))
    return sympy.floor(sympy.sympify(dim) * ratio)


def _interpolate_output_shape(
    in_shape: tuple[Any, ...], size: Any, scale_factor: Any
) -> tuple[Any, ...]:
    """Exact spatial output shape for ``F.interpolate``.

    ``size`` wins over ``scale_factor`` exactly as in PyTorch. When neither is
    provided, or the rank is unsupported, the input shape is left unchanged so
    metadata propagation never invents a shape for an invalid call.
    """
    if len(in_shape) < 3:
        return tuple(in_shape)
    spatial = in_shape[2:]
    if size is not None:
        if isinstance(size, int):
            # PyTorch expands a scalar ``size`` to every spatial dimension.
            size = (size,) * len(spatial)
        try:
            new_spatial = tuple(size)
        except TypeError:
            return tuple(in_shape)
        if len(new_spatial) != len(spatial):
            return tuple(in_shape)
        return tuple(in_shape[:2]) + new_spatial
    if scale_factor is not None:
        if isinstance(scale_factor, (tuple, list)):
            scales = tuple(scale_factor)
            if len(scales) != len(spatial):
                return tuple(in_shape)
        else:
            scales = (scale_factor,) * len(spatial)
        return tuple(in_shape[:2]) + tuple(
            _scale_dim(dim, scale) for dim, scale in zip(spatial, scales)
        )
    return tuple(in_shape)


def _flatten_output_shape(
    in_shape: tuple[Any, ...], start_dim: Any, end_dim: Any
) -> tuple[Any, ...] | None:
    """Output shape of ``torch.flatten``, or ``None`` when the call is malformed.

    A contiguous run ``[start_dim, end_dim]`` of the input collapses into one
    dimension holding the product of its extents; a symbolic extent stays
    symbolic because the product is plain multiplication. ``None`` (out-of-
    range or non-integer bounds) leaves the caller on the input-shape fallback
    rather than fabricating a wrong rank.
    """
    rank = len(in_shape)
    if (
        rank == 0
        or not isinstance(start_dim, int)
        or not isinstance(end_dim, int)
        or isinstance(start_dim, bool)
        or isinstance(end_dim, bool)
    ):
        return None
    start = start_dim + rank if start_dim < 0 else start_dim
    end = end_dim + rank if end_dim < 0 else end_dim
    if start < 0 or end >= rank or start > end:
        return None
    flattened: Any = 1
    for dim in in_shape[start : end + 1]:
        flattened = flattened * dim
    return tuple(in_shape[:start]) + (flattened,) + tuple(in_shape[end + 1 :])


def _grid_sample_output_shape(
    in_shape: tuple[Any, ...], grid_shape: tuple[Any, ...] | None
) -> tuple[Any, ...]:
    """Output shape of ``F.grid_sample``, or the input shape when malformed.

    A 4-D input pairs with a 4-D grid ending in 2 coordinates and yields
    ``(N, C, H_out, W_out)``; a 5-D input pairs with a 5-D grid ending in 3
    coordinates and yields ``(N, C, D_out, H_out, W_out)``. Any other rank or
    trailing-coordinate count is left untouched rather than guessed at.
    """
    if grid_shape is not None:
        if len(in_shape) == 4 and len(grid_shape) == 4 and grid_shape[-1] == 2:
            return (in_shape[0], in_shape[1], grid_shape[1], grid_shape[2])
        if len(in_shape) == 5 and len(grid_shape) == 5 and grid_shape[-1] == 3:
            return (
                in_shape[0],
                in_shape[1],
                grid_shape[1],
                grid_shape[2],
                grid_shape[3],
            )
    return tuple(in_shape)


def _fresh_symbol(counter: list[int], reserved: set[str]) -> sympy.Symbol:
    """Return a fresh positive integer symbol not present in `reserved`."""
    while True:
        name = f"s{counter[0]}"
        counter[0] += 1
        if name not in reserved:
            return sympy.Symbol(name, integer=True, positive=True)


def _infer_placeholder_hints(
    gm: fx.GraphModule, reserved_names: set[str] | None = None
) -> dict[fx.Node, tuple[Any, ...]]:
    """Infer best-effort symbolic placeholder shapes from graph structure."""
    reserved = set(reserved_names or ())
    sym_counter = [0]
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
                descriptor = lookup_op(node)
                op_name = descriptor.name if descriptor is not None else None
                if op_name == "transpose" and len(node.args) >= 3:
                    d0, d1 = int(node.args[1]), int(node.args[2])
                    req = max(d0 + 1 if d0 >= 0 else abs(d0), d1 + 1 if d1 >= 0 else abs(d1))
                    min_rank[root_p] = max(min_rank[root_p], req)
                elif op_name == "permute" and len(node.args) >= 2:
                    dims = node.args[1] if isinstance(node.args[1], (tuple, list)) else node.args[1:]
                    min_rank[root_p] = max(min_rank[root_p], len(dims))

    placeholder_hints: dict[fx.Node, tuple[Any, ...]] = {}
    for p in placeholders:
        hint = last_dim_hint.get(p)
        if isinstance(hint, tuple) and hint[0] == "conv2d":
            b_sym = _fresh_symbol(sym_counter, reserved)
            placeholder_hints[p] = (b_sym, hint[1], 64, 64)
        else:
            rk = max(min_rank[p], 3 if p in seq_dim_hint else 2)
            dims_list: list[Any] = []
            for axis in range(rk - 1):
                if axis == 1 and p in seq_dim_hint:
                    dims_list.append(seq_dim_hint[p])
                else:
                    dims_list.append(_fresh_symbol(sym_counter, reserved))
            if hint is not None:
                dims_list.append(hint)
            else:
                dims_list.append(_fresh_symbol(sym_counter, reserved))
            placeholder_hints[p] = tuple(dims_list)
    return placeholder_hints


def _propagate_shapes_from_seeds(
    gm: fx.GraphModule,
    seed_shapes: dict[fx.Node, tuple[Any, ...]],
    *,
    placeholder_dtype_default: bool,
    preserve: frozenset[fx.Node] = frozenset(),
) -> None:
    """Propagate explicit placeholder seed shapes through the FX graph.

    Nodes in ``preserve`` already carry authoritative metadata (for example the
    exact ``tensor_meta``/``val`` recorded by ``torch.export``) and keep their
    shape and dtype; only their constant provenance is (re)computed.
    """
    modules = dict(gm.named_modules())
    reserved = {
        dim.name
        for shape in seed_shapes.values()
        for dim in shape
        if isinstance(dim, sympy.Symbol)
    }
    sym_counter = [0]

    for node in gm.graph.nodes:
        keep = node in preserve
        if node.op == "placeholder":
            if not keep:
                seed = seed_shapes.get(node)
                if seed is not None:
                    node.meta["markat_shape"] = tuple(seed)
                elif "markat_shape" not in node.meta:
                    node.meta["markat_shape"] = (
                        _fresh_symbol(sym_counter, reserved),
                        _fresh_symbol(sym_counter, reserved),
                    )
                if placeholder_dtype_default or "markat_dtype" not in node.meta:
                    node.meta["markat_dtype"] = torch.float32
            node.meta["is_static_const"] = False

        elif node.op == "get_attr":
            if not keep:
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
            if keep:
                continue

            # Registry-driven module dispatch: the call_module target resolves
            # by exact module-type identity, mirroring the lifting gate's
            # exact-``nn.Linear`` check. Module types without a descriptor
            # (and nn.LayerNorm/nn.BatchNorm*, whose shapes the old
            # isinstance chain never special-cased) keep the input shape and
            # dtype below.
            module_op = lookup_op(node, modules)
            op_name = module_op.name if module_op is not None else None
            if op_name == "linear" and in_shape is not None:
                node.meta["markat_shape"] = tuple(in_shape[:-1]) + (mod.out_features,)
                node.meta["markat_dtype"] = mod.weight.dtype
            elif op_name in ("conv1d", "conv2d", "conv3d", "conv_transpose2d") and in_shape is not None:
                conv_shape = _conv_output_shape(mod, in_shape)
                if conv_shape is not None:
                    node.meta["markat_shape"] = conv_shape
                    node.meta["markat_dtype"] = mod.weight.dtype
                else:
                    node.meta["markat_shape"] = in_shape
                    node.meta["markat_dtype"] = in_dtype
            elif op_name in ("group_norm", "instance_norm", "rms_norm") and in_shape is not None:
                node.meta["markat_shape"] = tuple(in_shape)
                weight = getattr(mod, "weight", None)
                node.meta["markat_dtype"] = weight.dtype if weight is not None else in_dtype
            elif op_name == "multihead_attention" and in_shape is not None:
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
            if keep:
                continue
            # Registry-driven dispatch: resolve the target through the
            # canonical operator registry (identity-keyed for call_function
            # targets, name-keyed for call_method names) and branch on the
            # canonical descriptor name, replacing the former
            # ``getattr(target, "__name__")`` string heuristic. Unregistered
            # targets (including elementwise method spellings such as
            # ``x.add(y)``) fall through to the keep-input-shape fallback.
            op = lookup_op(node)
            op_name = op.name if op is not None else None
            s0 = in_nodes[0].meta.get("markat_shape") if len(in_nodes) >= 1 else None
            s1 = in_nodes[1].meta.get("markat_shape") if len(in_nodes) >= 2 else None
            dt0 = in_nodes[0].meta.get("markat_dtype", torch.float32) if in_nodes else torch.float32

            if op_name in ("matmul", "mm", "bmm"):
                if s0 is not None and s1 is not None and len(s0) >= 2 and len(s1) >= 2:
                    batch = _broadcast_shapes(s0[:-2], s1[:-2]) or ()
                    node.meta["markat_shape"] = batch + (s0[-2], s1[-1])
                node.meta["markat_dtype"] = dt0
            elif op_name == "linear":
                if s0 is not None and s1 is not None:
                    node.meta["markat_shape"] = tuple(s0[:-1]) + (s1[0],)
                node.meta["markat_dtype"] = dt0
            elif op_name in ("add", "sub", "mul", "div"):
                node.meta["markat_shape"] = _broadcast_shapes(s0, s1)
                node.meta["markat_dtype"] = dt0
            elif op_name == "transpose" and s0 is not None and len(node.args) >= 3:
                d0, d1 = int(node.args[1]), int(node.args[2])
                lst = list(s0)
                if -len(lst) <= d0 < len(lst) and -len(lst) <= d1 < len(lst):
                    lst[d0], lst[d1] = lst[d1], lst[d0]
                node.meta["markat_shape"] = tuple(lst)
                node.meta["markat_dtype"] = dt0
            elif op_name == "t" and s0 is not None and len(s0) == 2:
                node.meta["markat_shape"] = (s0[1], s0[0])
                node.meta["markat_dtype"] = dt0
            elif op_name == "permute" and s0 is not None:
                dims = node.args[1] if isinstance(node.args[1], (tuple, list)) else node.args[1:]
                node.meta["markat_shape"] = tuple(s0[int(d)] for d in dims)
                node.meta["markat_dtype"] = dt0
            elif op_name == "flatten" and s0 is not None:
                start_dim = node.kwargs.get("start_dim")
                if start_dim is None and len(node.args) >= 2:
                    start_dim = node.args[1]
                end_dim = node.kwargs.get("end_dim")
                if end_dim is None and len(node.args) >= 3:
                    end_dim = node.args[2]
                flat_shape = _flatten_output_shape(
                    s0,
                    0 if start_dim is None else start_dim,
                    -1 if end_dim is None else end_dim,
                )
                node.meta["markat_shape"] = flat_shape if flat_shape is not None else s0
                node.meta["markat_dtype"] = dt0
            elif node.target is F.interpolate:
                size = node.kwargs.get("size")
                if size is None and len(node.args) >= 2:
                    size = node.args[1]
                scale_factor = node.kwargs.get("scale_factor")
                if scale_factor is None and len(node.args) >= 3:
                    scale_factor = node.args[2]
                node.meta["markat_shape"] = (
                    _interpolate_output_shape(s0, size, scale_factor)
                    if s0 is not None
                    else None
                )
                node.meta["markat_dtype"] = dt0
            elif node.target in GRID_SAMPLE_TARGETS:
                node.meta["markat_shape"] = (
                    _grid_sample_output_shape(s0, s1) if s0 is not None else None
                )
                node.meta["markat_dtype"] = dt0
            else:
                node.meta["markat_shape"] = s0
                node.meta["markat_dtype"] = dt0


def _exact_tensor_metadata(
    node: fx.Node,
) -> tuple[tuple[Any, ...], torch.dtype] | None:
    """Exact ``(shape, dtype)`` recorded by ``torch.export`` for ``node``, or ``None``."""
    tensor_meta = node.meta.get("tensor_meta")
    if tensor_meta is not None and hasattr(tensor_meta, "shape"):
        return tuple(tensor_meta.shape), tensor_meta.dtype
    val = node.meta.get("val")
    if isinstance(val, torch.Tensor):
        return tuple(val.shape), val.dtype
    return None


def _seed_exact_metadata(gm: fx.GraphModule) -> frozenset[fx.Node]:
    """Mirror exact export metadata onto ``markat_shape``/``markat_dtype``."""
    seeded: set[fx.Node] = set()
    for node in gm.graph.nodes:
        exact = _exact_tensor_metadata(node)
        if exact is None:
            continue
        shape, dtype = exact
        node.meta["markat_shape"] = shape
        node.meta["markat_dtype"] = dtype
        seeded.add(node)
    return frozenset(seeded)


def propagate_region_metadata(gm: fx.GraphModule) -> fx.GraphModule:
    """Annotate a nested higher-order region while keeping exact export shapes.

    ``torch.export`` records a concrete ``tensor_meta`` (or ``val``) on every
    node of a branch/body program. That rank is authoritative and must not be
    replaced by the symbolic rank-2 fallback, which would make downstream
    negative-dimension and layout canonicalization operate on the wrong rank.
    Symbolic propagation therefore only fills nodes without exact metadata and
    reads the exact shapes already seeded on their producers.
    """
    preserve = _seed_exact_metadata(gm)
    hints = _infer_placeholder_hints(gm)
    _propagate_shapes_from_seeds(
        gm, hints, placeholder_dtype_default=True, preserve=preserve
    )
    return gm


def propagate_symbolic_shapes(gm: fx.GraphModule) -> None:
    """Static symbolic shape and constant-provenance propagation when example_inputs are absent."""
    hints = _infer_placeholder_hints(gm)
    _propagate_shapes_from_seeds(gm, hints, placeholder_dtype_default=True)


def _dim_bound(value: Any) -> int | None:
    """Return a finite integer bound, or None for an unbounded ``Dim`` endpoint."""
    return int(value) if isinstance(value, int) else None


def _parse_dynamic_shapes(
    gm: fx.GraphModule, dynamic_shapes: Any
) -> dict[fx.Node, dict[int, tuple[str | None, int | None, int | None]]]:
    """Validate and normalise a dict-of-dicts ``dynamic_shapes`` declaration.

    Each declaration is ``(symbol_name, min_bound, max_bound)``; ``symbol_name``
    is None for a statically pinned axis (its value is carried in ``min_bound``).
    """
    if not isinstance(dynamic_shapes, Mapping):
        raise ValueError(
            "dynamic_shapes must be a dict keyed by forward-argument name, "
            "for example {'x': {0: Dim('batch', min=1, max=8)}}."
        )

    placeholders = {node.name: node for node in gm.graph.nodes if node.op == "placeholder"}
    parsed: dict[fx.Node, dict[int, tuple[str | None, int | None, int | None]]] = {}
    declared_bounds: dict[str, tuple[int | None, int | None]] = {}
    for arg_name, axis_spec in dynamic_shapes.items():
        if not isinstance(arg_name, str):
            raise ValueError(
                f"dynamic_shapes keys must be forward-argument names (str), got {arg_name!r}."
            )
        if arg_name not in placeholders:
            available = sorted(placeholders)
            raise ValueError(
                f"dynamic_shapes declares {arg_name!r}, but the graph has no matching "
                f"placeholder (available: {available})."
            )
        if not isinstance(axis_spec, Mapping):
            raise ValueError(
                f"dynamic_shapes[{arg_name!r}] must be a dict mapping axes to "
                f"torch.export.Dim or int, got {type(axis_spec).__name__}."
            )

        node = placeholders[arg_name]
        axis_map: dict[int, tuple[str | None, int | None, int | None]] = {}
        for axis, spec in axis_spec.items():
            if not isinstance(axis, int) or isinstance(axis, bool) or axis < 0:
                raise ValueError(
                    f"dynamic_shapes[{arg_name!r}] axis must be a non-negative int, got {axis!r}."
                )
            if isinstance(spec, int) and not isinstance(spec, bool):
                axis_map[axis] = (None, int(spec), None)
            elif isinstance(spec, torch.export.Dim):
                name = str(spec.__name__)
                lo = _dim_bound(spec.min)
                hi = _dim_bound(spec.max)
                if lo is not None and hi is not None and lo > hi:
                    raise ValueError(
                        f"dynamic_shapes[{arg_name!r}][{axis}] has min {lo} > max {hi}."
                    )
                previous = declared_bounds.get(name)
                if previous is not None and previous != (lo, hi):
                    raise ValueError(
                        f"dynamic_shapes uses dimension {name!r} with inconsistent "
                        f"bounds {previous} and {(lo, hi)}; a shared symbol must "
                        f"declare identical min/max bounds everywhere."
                    )
                declared_bounds[name] = (lo, hi)
                axis_map[axis] = (name, lo, hi)
            else:
                raise ValueError(
                    f"dynamic_shapes[{arg_name!r}][{axis}] must be a torch.export.Dim "
                    f"or a statically pinned int, got {spec!r}."
                )
        parsed[node] = axis_map
    return parsed


def _tensor_shape(value: Any) -> tuple[int, ...] | None:
    if isinstance(value, torch.Tensor):
        return tuple(value.shape)
    return None


def _example_shapes(
    placeholders: list[fx.Node], example_inputs: tuple[Any, ...] | None
) -> dict[fx.Node, tuple[int, ...]]:
    if example_inputs is None:
        return {}
    if isinstance(example_inputs, torch.Tensor):
        values: tuple[Any, ...] = (example_inputs,)
    else:
        try:
            values = tuple(example_inputs)
        except TypeError:
            return {}
    return {
        node: shape
        for node, value in zip(placeholders, values)
        if (shape := _tensor_shape(value)) is not None
    }


def _normalize_seed_dim(dim: Any) -> Any:
    """Resolve SymInt-like seeds to concrete ints while leaving symbols intact."""
    if isinstance(dim, int):
        return dim
    try:
        return int(dim)
    except (TypeError, ValueError):
        return dim


def _typical_value(lo: int | None, hi: int | None, example: int | None) -> int:
    """Choose the nominal value for a declared dynamic axis.

    The example-input dimension wins when it lies inside the declared interval.
    Otherwise, both finite bounds yield their integer midpoint; a single finite
    bound is used directly. Unbounded declarations fall back to 1.
    """
    if example is not None and (lo is None or example >= lo) and (hi is None or example <= hi):
        return int(example)
    if lo is not None and hi is not None:
        return (lo + hi) // 2
    if hi is not None:
        return hi
    if lo is not None:
        return lo
    return 1


def _min_optional(a: int | None, b: int | None) -> int | None:
    if a is None or b is None:
        return None
    return min(a, b)


def _max_optional(a: int | None, b: int | None) -> int | None:
    if a is None or b is None:
        return None
    return max(a, b)


def _merge_bounds(
    previous: tuple[int | None, int, int | None] | None,
    current: tuple[int | None, int, int | None],
) -> tuple[int | None, int, int | None]:
    if previous is None:
        return current
    return (
        _min_optional(previous[0], current[0]),
        previous[1],
        _max_optional(previous[2], current[2]),
    )


def _shape_prop_annotate(gm: fx.GraphModule, example_inputs: tuple[Any, ...]) -> bool:
    """Run concrete ShapeProp and mirror its results into ``markat_*`` metadata."""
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
        return True
    except Exception:
        return False


def _propagate_metadata_static(
    gm: fx.GraphModule, example_inputs: tuple[Any, ...] | None
) -> fx.GraphModule:
    if example_inputs is not None and _shape_prop_annotate(gm, example_inputs):
        return gm
    propagate_symbolic_shapes(gm)
    return gm


def _propagate_metadata_dynamic(
    gm: fx.GraphModule,
    example_inputs: tuple[Any, ...] | None,
    dynamic_shapes: Any,
) -> fx.GraphModule:
    """Symbolic propagation for a validated ``dynamic_shapes`` declaration.

    Declared axes become ``sympy.Symbol`` values and their intervals are stored
    on the placeholder and on ``gm.meta['markat_dim_bounds']``. Undeclared axes
    keep their concrete example shape (when available) or a best-effort symbol.
    """
    spec = _parse_dynamic_shapes(gm, dynamic_shapes)
    placeholders = [node for node in gm.graph.nodes if node.op == "placeholder"]
    example_shapes = _example_shapes(placeholders, example_inputs)
    # Validate declarations against the example ranks before ShapeProp mutates gm.
    for node in placeholders:
        axis_map = spec.get(node, {})
        example_shape = example_shapes.get(node)
        if example_shape is not None:
            for axis in axis_map:
                if axis >= len(example_shape):
                    raise ValueError(
                        f"dynamic_shapes declares axis {axis} for {node.name!r}, but the "
                        f"example input has rank {len(example_shape)}."
                    )

    concrete_ok = (
        example_inputs is not None and _shape_prop_annotate(gm, example_inputs)
    )

    declared_names = {
        decl[0]
        for axis_map in spec.values()
        for decl in axis_map.values()
        if decl[0] is not None
    }
    hints = _infer_placeholder_hints(gm, declared_names)
    reserved = declared_names | {
        dim.name
        for shape in hints.values()
        for dim in shape
        if isinstance(dim, sympy.Symbol)
    }
    symbol_counter = [0]

    seed_shapes: dict[fx.Node, tuple[Any, ...]] = {}
    pending_dynamic_dims: dict[fx.Node, dict[int, str]] = {}
    pending_bounds: dict[fx.Node, dict[str, tuple[int | None, int, int | None]]] = {}
    all_bounds: dict[str, tuple[int | None, int, int | None]] = {}

    for node in placeholders:
        axis_map = spec.get(node, {})
        example_shape = example_shapes.get(node)

        base = node.meta.get("markat_shape") if concrete_ok else None
        base = hints.get(node) if base is None else base
        dims = [_normalize_seed_dim(dim) for dim in (base or ())]
        if axis_map:
            while len(dims) <= max(axis_map):
                dims.append(_fresh_symbol(symbol_counter, reserved))

        dynamic_dims: dict[int, str] = {}
        placeholder_bounds: dict[str, tuple[int | None, int, int | None]] = {}
        for axis, (name, lo, hi) in sorted(axis_map.items()):
            if name is None:
                # A statically pinned int axis: keep the declaration's value.
                dims[axis] = int(lo)
                continue
            dims[axis] = sympy.Symbol(name, integer=True, positive=True)
            example_value = (
                example_shape[axis]
                if example_shape is not None and axis < len(example_shape)
                else None
            )
            merged = _merge_bounds(
                all_bounds.get(name),
                (lo, _typical_value(lo, hi, example_value), hi),
            )
            all_bounds[name] = merged
            placeholder_bounds[name] = merged
            dynamic_dims[axis] = name

        seed_shapes[node] = tuple(dims)
        pending_dynamic_dims[node] = dynamic_dims
        pending_bounds[node] = placeholder_bounds

    _propagate_shapes_from_seeds(
        gm, seed_shapes, placeholder_dtype_default=False
    )

    for node in placeholders:
        dynamic_dims = pending_dynamic_dims.get(node, {})
        bounds = pending_bounds.get(node, {})
        if dynamic_dims:
            node.meta["markat_dynamic_dims"] = dynamic_dims
        else:
            node.meta.pop("markat_dynamic_dims", None)
        if bounds:
            node.meta["markat_dim_bounds"] = bounds
        else:
            node.meta.pop("markat_dim_bounds", None)

    if all_bounds:
        gm.meta["markat_dim_bounds"] = dict(all_bounds)
    else:
        gm.meta.pop("markat_dim_bounds", None)
    return gm


def propagate_metadata(
    gm: fx.GraphModule,
    example_inputs: tuple[Any, ...] | None = None,
    dynamic_shapes: Any | None = None,
) -> fx.GraphModule:
    """Annotate shapes, dtypes, and constant provenance on an FX graph.

    With ``dynamic_shapes=None`` this keeps the historical behaviour: concrete
    ``ShapeProp`` metadata when ``example_inputs`` run successfully, otherwise
    the static symbolic-shape fallback.

    With a dict-of-dicts ``dynamic_shapes`` declaration (keys are forward
    argument names, values map axes to ``torch.export.Dim`` or statically pinned
    ints), declared axes are replaced by ``sympy.Symbol`` values and propagated
    through the graph. Each placeholder receives ``markat_dynamic_dims`` and
    ``markat_dim_bounds``; the union of all symbol bounds is mirrored on
    ``gm.meta['markat_dim_bounds']``. The nominal (``typical``) value is the
    example-input dimension when it lies inside ``[min, max]``, else the integer
    midpoint of two finite bounds, else the single finite bound, else 1.
    """
    if dynamic_shapes is None:
        return _propagate_metadata_static(gm, example_inputs)
    return _propagate_metadata_dynamic(gm, example_inputs, dynamic_shapes)
