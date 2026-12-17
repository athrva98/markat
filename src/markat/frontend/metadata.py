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

from markat.ir.ops_registry import (
    GRID_SAMPLE_TARGETS,
    lookup_module_op,
    lookup_op,
)


#: Elementwise spellings that exist only as ``Tensor`` methods. Their
#: descriptors (``add``/``sub``/``mul``/``div``) intentionally list no
#: ``method_names``: registering them would widen the lifting gate's accepted
#: set. Metadata propagation is shape-only, so it still resolves these method
#: nodes to their canonical elementwise branch through this local map.
_ELEMENTWISE_METHOD_OPS: Mapping[str, str] = {
    "add": "add",
    "sub": "sub",
    "mul": "mul",
    "div": "div",
}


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


def _resolve_dim_expr(expr: Any) -> Any:
    """Resolve an inline int, sympy dim, or ``size()``/``mul``/``floordiv`` node."""
    if isinstance(expr, bool):
        return None
    if isinstance(expr, int):
        return int(expr)
    if isinstance(expr, sympy.Basic):
        return expr
    if not isinstance(expr, fx.Node):
        return None
    if (
        expr.op == "call_method"
        and expr.target == "size"
        and not expr.kwargs
        and len(expr.args) == 2
        and isinstance(expr.args[0], fx.Node)
        and isinstance(expr.args[1], int)
        and not isinstance(expr.args[1], bool)
    ):
        src_shape = expr.args[0].meta.get("markat_shape")
        if not isinstance(src_shape, tuple) or not src_shape:
            return None
        axis = int(expr.args[1])
        if axis < 0:
            axis += len(src_shape)
        if not 0 <= axis < len(src_shape):
            return None
        return src_shape[axis]
    if expr.op == "call_function" and not expr.kwargs and len(expr.args) == 2:
        lhs = _resolve_dim_expr(expr.args[0])
        rhs = _resolve_dim_expr(expr.args[1])
        if lhs is None or rhs is None:
            return None
        if expr.target is operator.mul:
            return lhs * rhs
        if expr.target is operator.floordiv and rhs != 0:
            if isinstance(lhs, int) and isinstance(rhs, int):
                return lhs // rhs
            return sympy.sympify(lhs) / rhs
    return None


def _reshape_target_dims(node: fx.Node) -> tuple[Any, ...] | None:
    """Target dims of a ``view``/``reshape`` call, or ``None``.

    Handles ``x.view(2, 16)``, ``x.view((2, 16))``, ``torch.reshape(x, [2, -1])``,
    ATen spellings, and symbolic ``size()``/``mul``/``floordiv`` dim nodes
    emitted by symbolic layout materialisation.
    """
    raw = node.args[1] if len(node.args) >= 2 else None
    if isinstance(raw, (tuple, list)):
        items = tuple(raw)
    elif isinstance(raw, int) and not isinstance(raw, bool):
        items = (raw,) + tuple(node.args[2:])
    elif isinstance(raw, fx.Node):
        items = (raw,) + tuple(node.args[2:])
    else:
        return None
    resolved: list[Any] = []
    for item in items:
        dim = _resolve_dim_expr(item)
        if dim is None:
            return None
        resolved.append(dim)
    return tuple(resolved)


def _reshape_output_shape(
    in_shape: tuple[Any, ...], target_dims: tuple[Any, ...]
) -> tuple[Any, ...] | None:
    """Output shape of ``view``/``reshape``, or ``None`` when undecidable.

    A ``-1`` target infers the missing extent as the product of the input
    extents over the known targets; symbolic input dims stay symbolic because
    the inference is exact rational arithmetic. A non-divisible concrete
    inference would be an invalid reshape, so it returns ``None`` rather than
    fabricating a rank.
    """
    if any(
        isinstance(dim, bool) or not isinstance(dim, (int, sympy.Basic))
        for dim in target_dims
    ):
        return None
    total: Any = 1
    for dim in in_shape:
        total = total * dim
    known = 1
    infer_index = -1
    for index, dim in enumerate(target_dims):
        if dim == -1:
            if infer_index >= 0:
                return None
            infer_index = index
        else:
            known = known * dim
    target = list(target_dims)
    if infer_index >= 0:
        # A zero product of the known targets makes the inferred extent
        # undefined (``total / 0``), not zero: PyTorch raises rather than
        # broadcasting a ``0`` there, so the caller keeps the example shape
        # instead of recording a ``sympy.zoo`` dim.
        if known == 0:
            return None
        if isinstance(total, int):
            if total % known != 0:
                return None
            target[infer_index] = total // known
        else:
            target[infer_index] = sympy.sympify(total) / known
    return tuple(target)


def _sliced_dim(size: Any, bound: slice) -> Any:
    """Output extent of one sliced dimension, or ``None`` when undecidable.

    Concrete sizes resolve exactly through ``range`` semantics (negative
    bounds, clamping, and steps included). A symbolic size resolves only for
    the common ``step=1`` case with non-negative concrete bounds, where the
    extent is ``min(stop, size) - start`` over the declared symbol.
    """
    start = 0 if bound.start is None else bound.start
    stop = size if bound.stop is None else bound.stop
    step = 1 if bound.step is None else bound.step
    if isinstance(step, bool) or not isinstance(step, int) or step == 0:
        return None
    if isinstance(size, int):
        lo, hi, _ = bound.indices(size)
        return len(range(lo, hi, step))
    if start < 0 or (bound.stop is not None and stop < 0) or step != 1:
        return None
    if not isinstance(start, int) or (bound.stop is not None and not isinstance(stop, int)):
        return None
    upper = size if bound.stop is None else sympy.Min(stop, size)
    return sympy.Max(upper - start, 0)


def _getitem_output_shape(
    in_shape: tuple[Any, ...], index: Any
) -> tuple[Any, ...] | None:
    """Output shape of ``x[index]`` for slice-style indices, or ``None``.

    Slice indexing (``x[:, 1:]``, ``x[0, 2:4, ::2]``) is shape-derivable: int
    components drop their axis and slices resolve through ``range`` semantics
    for concrete sizes, or ``min(stop, size) - start`` for symbolic sizes. A
    bare-int index is deliberately NOT resolved: it is indistinguishable from
    tuple unpacking (``out, _ = multi_output_call(...)``) whose base node's
    shape already *is* the selected tensor, and the input-shape fallback keeps
    that pre-existing behaviour. Tensor indices, boolean masks, new-axis
    insertions, and ellipsis forms return ``None`` for the same fallback.
    """
    if not isinstance(in_shape, tuple):
        return None
    if isinstance(index, slice):
        index = (index,)
    if not isinstance(index, tuple) or not index:
        return None
    expanded: list[Any] = []
    for item in index:
        if item is Ellipsis:
            others = len(index) - 1
            expanded.extend([slice(None)] * max(len(in_shape) - others, 0))
        else:
            expanded.append(item)
    if any(item is None for item in expanded):
        return None
    if len(expanded) > len(in_shape):
        return None
    out: list[Any] = []
    for axis, item in enumerate(expanded):
        size = in_shape[axis]
        if isinstance(item, int) and not isinstance(item, bool):
            continue  # the indexed axis is dropped
        if isinstance(item, slice):
            extent = _sliced_dim(size, item)
            if extent is None:
                return None
            out.append(extent)
            continue
        return None
    out.extend(in_shape[len(expanded):])
    return tuple(out)


def _reduced_shape(
    in_shape: tuple[Any, ...], dim: Any, keepdim: Any
) -> tuple[Any, ...] | None:
    """Output shape of a ``mean``/``sum`` reduction, or ``None`` when undecidable."""
    rank = len(in_shape)
    if keepdim not in (True, False):
        return None
    if dim is None:
        return (1,) * rank if keepdim else ()
    try:
        dims = (dim,) if isinstance(dim, int) and not isinstance(dim, bool) else tuple(dim)
    except TypeError:
        # A bare symbolic or float ``dim`` is not iterable; PyTorch rejects it
        # at call time, so the shape is undecidable rather than a crash here.
        return None
    normalized: list[int] = []
    for dim_value in dims:
        if not isinstance(dim_value, int) or isinstance(dim_value, bool):
            return None
        axis = dim_value + rank if dim_value < 0 else dim_value
        if axis < 0 or axis >= rank:
            return None
        normalized.append(axis)
    reduced = set(normalized)
    if keepdim:
        return tuple(1 if axis in reduced else dim for axis, dim in enumerate(in_shape))
    return tuple(dim for axis, dim in enumerate(in_shape) if axis not in reduced)


def _cat_output_shape(
    in_shapes: list[tuple[Any, ...] | None], dim: Any
) -> tuple[Any, ...] | None:
    """Output shape of ``torch.cat`` along ``dim``, or ``None`` when undecidable.

    The concatenated axis sums every input's extent (a symbolic sum stays
    symbolic); every other axis must match the first input exactly, as in
    PyTorch.
    """
    if not in_shapes or any(shape is None for shape in in_shapes):
        return None
    first = in_shapes[0]
    rank = len(first)
    if dim is None:
        dim = 0
    if not isinstance(dim, int) or isinstance(dim, bool):
        return None
    axis = dim + rank if dim < 0 else dim
    if axis < 0 or axis >= rank or any(len(shape) != rank for shape in in_shapes):
        return None
    total: Any = 0
    for shape in in_shapes:
        total = total + shape[axis]
    # Every other axis must match the first input exactly, as in PyTorch;
    # a mismatch is an invalid cat the graph could not have executed.
    for shape in in_shapes[1:]:
        for other_axis, extent in enumerate(shape):
            if other_axis != axis and extent != first[other_axis]:
                return None
    out = list(first)
    out[axis] = total
    return tuple(out)


def _pool_out_dim(
    size: Any, kernel: Any, stride: Any, padding: Any, dilation: Any, ceil_mode: bool
) -> Any:
    """Single spatial dimension of a forward max/avg pool.

    Floor mode is exactly the forward-convolution arithmetic; ``ceil_mode``
    replaces the floor with a ceiling and then applies PyTorch's correction:
    a window that would start beyond the padded input is dropped, so the last
    pooling window always begins inside the (padded) image.
    """
    if not ceil_mode:
        return _conv_out_dim(size, kernel, stride, padding, dilation)
    # Pooling modules only accept numeric padding (``"same"`` is a
    # convolution-only spelling), so the ceil branch needs no string handling.
    dividend = size + 2 * padding - dilation * (kernel - 1) - 1
    if isinstance(size, int):
        out = -(-dividend // stride) + 1
        # PyTorch's ``ceil_mode`` correction (pooling_shape.cpp): with the
        # window count rounded up, the final window may start past the padded
        # input; such a window is not emitted.
        if (out - 1) * stride >= size + padding:
            out -= 1
        return out
    # The same correction in symbolic form: ``ceiled`` is ``out - 1``, so the
    # dropped window is selected by ``ceiled * stride >= size + padding``.
    ceiled = sympy.ceiling(sympy.sympify(dividend) / int(stride))
    return sympy.Piecewise(
        (ceiled + 1, ceiled * stride < size + padding),
        (ceiled, True),
    )


def _pool_output_shape(mod: nn.Module, in_shape: tuple[Any, ...]) -> tuple[Any, ...] | None:
    """Exact output shape for the supported pooling modules, or ``None``.

    ``None`` means the input rank does not match the module, so the caller
    keeps the input shape rather than fabricating one.
    """
    if isinstance(mod, (nn.MaxPool2d, nn.AvgPool2d)):
        if len(in_shape) != 4:
            return None
        kernel = _spatial_tuple(mod.kernel_size, 2)
        # A None stride means "equal to the kernel", as in PyTorch.
        stride = _spatial_tuple(mod.stride if mod.stride is not None else mod.kernel_size, 2)
        padding = _spatial_tuple(mod.padding, 2)
        dilation = _spatial_tuple(getattr(mod, "dilation", 1), 2)
        ceil_mode = bool(getattr(mod, "ceil_mode", False))
        out_spatial = tuple(
            _pool_out_dim(size, k, s, p, d, ceil_mode)
            for size, k, s, p, d in zip(in_shape[2:], kernel, stride, padding, dilation)
        )
        return (in_shape[0], in_shape[1]) + out_spatial
    if isinstance(mod, nn.AdaptiveAvgPool2d):
        if len(in_shape) != 4:
            return None
        output_size = mod.output_size
        if output_size is None:
            return tuple(in_shape)
        target = (
            (output_size, output_size) if isinstance(output_size, int) else tuple(output_size)
        )
        if len(target) != 2:
            return None
        out_hw = tuple(
            in_shape[2 + axis] if extent in (None, -1) else extent
            for axis, extent in enumerate(target)
        )
        return (in_shape[0], in_shape[1]) + out_hw
    return None


def _split_first_output_shape(
    node: fx.Node, in_shape: tuple[Any, ...], is_chunk: bool
) -> tuple[Any, ...] | None:
    """Shape of the first chunk produced by a ``split``/``chunk`` node, or ``None``.

    ``markat_shape`` records one tensor shape; for the tuple-valued split
    nodes it mirrors the first chunk, matching the ``tensor_meta[0]`` shape
    the concrete ShapeProp path records. Undecidable sizes (symbolic section
    lists, non-unit steps of exotic dims) return ``None`` so the caller keeps
    the input shape.
    """
    rank = len(in_shape)
    sizes = node.args[1] if len(node.args) >= 2 else None
    if sizes is None:
        sizes = node.kwargs.get("split_size_or_sections")
        if sizes is None and node.kwargs.get("split_size") is not None:
            sizes = node.kwargs.get("split_size")
        if sizes is None:
            sizes = node.kwargs.get("chunks")
    dim = node.kwargs.get("dim")
    if dim is None and len(node.args) >= 3:
        dim = node.args[2]
    if not isinstance(dim, int) or isinstance(dim, bool):
        dim = 0
    axis = dim + rank if dim < 0 else dim
    if axis < 0 or axis >= rank or not isinstance(sizes, int) or isinstance(sizes, bool):
        return None
    extent = in_shape[axis]
    if is_chunk:
        if isinstance(extent, int):
            return tuple(
                in_shape[:axis] + (-(-extent // sizes),) + in_shape[axis + 1 :]
            )
        chunk_extent = sympy.ceiling(sympy.sympify(extent) / sizes)
        return tuple(in_shape[:axis] + (chunk_extent,) + in_shape[axis + 1 :])
    # split with an integer size: the first chunk is the size clamped to the
    # remaining extent.
    if isinstance(extent, int):
        return tuple(in_shape[:axis] + (min(sizes, extent),) + in_shape[axis + 1 :])
    return tuple(in_shape[:axis] + (sympy.Min(sizes, extent),) + in_shape[axis + 1 :])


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
                    last_dim_hint[root_p] = ("conv", 2, mod.in_channels)
                elif isinstance(mod, (nn.Conv1d, nn.Conv3d)):
                    spatial_rank = len(mod.kernel_size)
                    min_rank[root_p] = max(min_rank[root_p], spatial_rank + 2)
                    last_dim_hint[root_p] = ("conv", spatial_rank, mod.in_channels)
                elif isinstance(mod, (nn.GroupNorm, nn.InstanceNorm2d, nn.RMSNorm)):
                    # Shape-preserving norms: constrain only rank.
                    if isinstance(mod, nn.GroupNorm):
                        min_rank[root_p] = max(min_rank[root_p], 3)
                    elif isinstance(mod, nn.InstanceNorm2d):
                        min_rank[root_p] = max(min_rank[root_p], 4)
                    # nn.RMSNorm normalizes the last dim: no rank constraint.
            else:
                descriptor = lookup_op(node)
                op_name = descriptor.name if descriptor is not None else None
                if op_name == "transpose" and len(node.args) >= 3:
                    # MKT-1357: size()-arg dims are nodes, not literals, and
                    # carry no literal rank hint -- skip them rather than
                    # int() a Node (non-literal reshape dims decline the
                    # same way in ``_reshape_target_dims``).
                    d0_raw, d1_raw = node.args[1], node.args[2]
                    if (
                        isinstance(d0_raw, int)
                        and not isinstance(d0_raw, bool)
                        and isinstance(d1_raw, int)
                        and not isinstance(d1_raw, bool)
                    ):
                        d0, d1 = int(d0_raw), int(d1_raw)
                        req = max(d0 + 1 if d0 >= 0 else abs(d0), d1 + 1 if d1 >= 0 else abs(d1))
                        min_rank[root_p] = max(min_rank[root_p], req)
                elif op_name == "permute" and len(node.args) >= 2:
                    dims = node.args[1] if isinstance(node.args[1], (tuple, list)) else node.args[1:]
                    min_rank[root_p] = max(min_rank[root_p], len(dims))

    placeholder_hints: dict[fx.Node, tuple[Any, ...]] = {}
    for p in placeholders:
        hint = last_dim_hint.get(p)
        if isinstance(hint, tuple) and hint[0] == "conv":
            # A conv input is (batch, channels, *spatial). The spatial rank
            # comes from the consuming module, so a Conv1d placeholder stays
            # 3-D and a Conv3d placeholder 5-D instead of every conv input
            # being forced to the 2-D spatial rank.
            _, spatial_rank, channels = hint
            b_sym = _fresh_symbol(sym_counter, reserved)
            placeholder_hints[p] = (b_sym, channels) + (64,) * spatial_rank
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


def _known_node_dtype(node: fx.Node) -> torch.dtype | None:
    """Authoritative dtype of a node, or ``None`` when genuinely unknown.

    Exact export metadata (``tensor_meta``/``val``) wins over the
    propagated ``markat_dtype``. A missing dtype is unknown -- never a
    manufactured float32 -- so dtype-sensitive consumers can refuse
    instead of trusting a fabricated tag (MKT-1302 round 2).
    """
    tensor_meta = node.meta.get("tensor_meta")
    if tensor_meta is not None and hasattr(tensor_meta, "dtype"):
        dtype = tensor_meta.dtype
        if isinstance(dtype, torch.dtype):
            return dtype
    if (
        isinstance(tensor_meta, (tuple, list))
        and len(tensor_meta) > 0
        and hasattr(tensor_meta[0], "dtype")
    ):
        dtype = tensor_meta[0].dtype
        if isinstance(dtype, torch.dtype):
            return dtype
    val = node.meta.get("val")
    if isinstance(val, torch.Tensor):
        return val.dtype
    dtype = node.meta.get("markat_dtype")
    return dtype if isinstance(dtype, torch.dtype) else None


def _stamp_dtype(node: fx.Node, dtype: torch.dtype | None) -> None:
    """Stamp ``markat_dtype`` when known; drop the stamp when unknown."""
    if dtype is None:
        node.meta.pop("markat_dtype", None)
    else:
        node.meta["markat_dtype"] = dtype


_BINARY_OPS = {
    "add": operator.add,
    "sub": operator.sub,
    "mul": operator.mul,
    "div": operator.truediv,
}


def _binary_operand_probe(arg: Any) -> Any | None:
    """Probe value carrying an operand's promotion semantics, or ``None``.

    Tensor operands become 0-dim probes when their shape is ``()`` (0-dim
    tensors are weak, like Python scalars) and rank-1 probes otherwise;
    Python scalars probe as themselves. Unknown dtypes probe as ``None``.
    """
    if isinstance(arg, fx.Node):
        dtype = _known_node_dtype(arg)
        if dtype is None:
            return None
        val = arg.meta.get("val")
        if isinstance(val, torch.Tensor) and val.ndim == 0:
            return torch.zeros((), dtype=dtype)
        shape = arg.meta.get("markat_shape")
        if isinstance(shape, tuple) and shape == ():
            return torch.zeros((), dtype=dtype)
        return torch.zeros((1,), dtype=dtype)
    if isinstance(arg, bool):
        return arg
    if isinstance(arg, (int, float, complex)):
        return arg
    return None


def _promoted_binary_dtype(
    op_name: str, left: Any, right: Any
) -> torch.dtype | None:
    """True torch result dtype of a binary op, computed by probing torch.

    Probing (rather than a hand table) keeps the seeder aligned with the
    runtime for every category edge: weak Python/0-dim scalars, integer
    true division promoting to the default float, bool arithmetic, and
    float16/bfloat16 absorption. Any unknown operand or probing failure
    yields ``None`` (unknown), never a fabricated dtype.
    """
    left_probe = _binary_operand_probe(left)
    right_probe = _binary_operand_probe(right)
    if left_probe is None or right_probe is None:
        return None
    try:
        result = _BINARY_OPS[op_name](left_probe, right_probe)
    except Exception:
        return None
    return result.dtype if isinstance(result, torch.Tensor) else None


def _sigmoid_result_dtype(dtype: torch.dtype | None) -> torch.dtype | None:
    """True ``torch.sigmoid`` result dtype for a known input dtype (MKT-1350).

    Sigmoid preserves floating-point and complex dtypes and promotes
    integral/bool inputs to the default float; an unknown input dtype stays
    unknown rather than inheriting a fabricated stamp.
    """
    if dtype is None:
        return None
    if dtype.is_floating_point or dtype.is_complex:
        return dtype
    return torch.get_default_dtype()


def _promoted_cat_dtype(tensors: Any) -> torch.dtype | None:
    """True torch result dtype of ``cat`` over tensor operands, or ``None``."""
    if not isinstance(tensors, (tuple, list)) or not tensors:
        return None
    probes: list[torch.Tensor] = []
    for tensor in tensors:
        if not isinstance(tensor, fx.Node):
            return None
        dtype = _known_node_dtype(tensor)
        if dtype is None:
            return None
        probes.append(torch.zeros((1,), dtype=dtype))
    try:
        return torch.cat(probes).dtype
    except Exception:
        return None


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
                known_dtype = _known_node_dtype(node)
                if known_dtype is not None:
                    node.meta["markat_dtype"] = known_dtype
                elif placeholder_dtype_default:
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
            in_dtype = _known_node_dtype(in_nodes[0]) if in_nodes else None
            node.meta["is_static_const"] = bool(in_nodes) and all(
                n.meta.get("is_static_const", False) for n in in_nodes
            )
            if keep:
                continue

            # Registry-driven module dispatch: the call_module target resolves
            # through the subclass-aware resolver (most-derived registered base
            # first) because metadata only cares about the module's shape
            # semantics. The lifting gate keeps its exact-type check: a
            # subclass of nn.Linear is shaped as a linear but stays opaque to
            # the e-graph, which has no lowering for it. Module types without a
            # descriptor keep the input shape and dtype below.
            module_op = lookup_module_op(mod)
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
                    _stamp_dtype(node, in_dtype)
            elif op_name in ("group_norm", "instance_norm", "rms_norm") and in_shape is not None:
                node.meta["markat_shape"] = tuple(in_shape)
                weight = getattr(mod, "weight", None)
                _stamp_dtype(
                    node, weight.dtype if weight is not None else in_dtype
                )
            elif op_name == "multihead_attention" and in_shape is not None:
                node.meta["markat_shape"] = in_shape
                param_dtype = (
                    next((p.dtype for p in mod.parameters()), None)
                    if mod is not None
                    else None
                )
                _stamp_dtype(node, in_dtype if in_dtype is not None else param_dtype)
            elif isinstance(mod, (nn.MaxPool2d, nn.AvgPool2d, nn.AdaptiveAvgPool2d)) and in_shape is not None:
                # Pool modules have no registry descriptor (they are not
                # separately costed), but their stride/padding arithmetic is
                # shape-derivable, so it is handled here on top of the
                # registry dispatch.
                pool_shape = _pool_output_shape(mod, in_shape)
                if pool_shape is not None:
                    node.meta["markat_shape"] = pool_shape
                    _stamp_dtype(node, in_dtype)
                else:
                    node.meta["markat_shape"] = in_shape
                    _stamp_dtype(node, in_dtype)
            else:
                node.meta["markat_shape"] = in_shape
                _stamp_dtype(node, in_dtype)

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
            # ``getattr(target, "__name__")`` string heuristic. Elementwise
            # ``Tensor`` method spellings (``x.add(y)``) have no descriptor
            # method name on purpose -- registering them would widen the
            # lifting gate -- so their broadcast shaping is restored through
            # the local spelling map. Unregistered targets fall through to the
            # keep-input-shape fallback.
            op = lookup_op(node)
            op_name = op.name if op is not None else None
            if op_name is None and node.op == "call_method" and isinstance(node.target, str):
                op_name = _ELEMENTWISE_METHOD_OPS.get(node.target)
            s0 = in_nodes[0].meta.get("markat_shape") if len(in_nodes) >= 1 else None
            s1 = in_nodes[1].meta.get("markat_shape") if len(in_nodes) >= 2 else None
            dt0 = _known_node_dtype(in_nodes[0]) if in_nodes else None

            if op_name in ("matmul", "mm", "bmm"):
                if s0 is not None and s1 is not None and len(s0) >= 2 and len(s1) >= 2:
                    batch = _broadcast_shapes(s0[:-2], s1[:-2]) or ()
                    node.meta["markat_shape"] = batch + (s0[-2], s1[-1])
                _stamp_dtype(node, dt0)
            elif op_name == "linear":
                if s0 is not None and s1 is not None:
                    node.meta["markat_shape"] = tuple(s0[:-1]) + (s1[0],)
                _stamp_dtype(node, dt0)
            elif op_name in ("add", "sub", "mul", "div"):
                node.meta["markat_shape"] = _broadcast_shapes(s0, s1)
                operands = node.args[:2] if len(node.args) >= 2 else ()
                _stamp_dtype(
                    node,
                    _promoted_binary_dtype(op_name, operands[0], operands[1])
                    if len(operands) == 2
                    else None,
                )
            elif op_name in ("relu", "gelu", "silu"):
                node.meta["markat_shape"] = s0
                _stamp_dtype(node, dt0)
            elif op_name == "sigmoid":
                # MKT-1350: unlike the other activations, sigmoid promotes
                # integral inputs, so the input dtype cannot be stamped
                # verbatim (the generic fallback would tag an int32 result
                # as int32 and license dtype-sensitive folds on a false tag).
                node.meta["markat_shape"] = s0
                _stamp_dtype(node, _sigmoid_result_dtype(dt0))
            elif op_name == "unsqueeze" and s0 is not None and len(node.args) >= 2:
                dim = node.args[1]
                if isinstance(dim, int) and not isinstance(dim, bool):
                    rank = len(s0)
                    if -(rank + 1) <= dim <= rank:
                        position = dim if dim >= 0 else rank + 1 + dim
                        node.meta["markat_shape"] = (
                            tuple(s0[:position]) + (1,) + tuple(s0[position:])
                        )
                    else:
                        node.meta["markat_shape"] = s0
                else:  # pragma: no cover - FX traces unsqueeze dims as ints
                    node.meta["markat_shape"] = s0
                _stamp_dtype(node, dt0)
            elif op_name == "squeeze" and s0 is not None:
                dims = node.args[1] if len(node.args) >= 2 else None
                shape = list(s0)
                if dims is None:
                    shape = [dim for dim in shape if dim != 1]
                else:
                    requested = dims if isinstance(dims, (tuple, list)) else (dims,)
                    rank = len(shape)
                    targets = set()
                    for dim in requested:
                        if isinstance(dim, int) and not isinstance(dim, bool) and -rank <= dim < rank:
                            position = dim % rank
                            if shape[position] == 1:
                                targets.add(position)
                    shape = [dim for index, dim in enumerate(shape) if index not in targets]
                node.meta["markat_shape"] = tuple(shape)
                _stamp_dtype(node, dt0)
            elif op_name == "unflatten" and s0 is not None and len(node.args) >= 3:
                dim = node.args[1]
                sizes = node.args[2]
                shape = list(s0)
                if (
                    isinstance(dim, int)
                    and not isinstance(dim, bool)
                    and -len(shape) <= dim < len(shape)
                    and isinstance(sizes, (tuple, list))
                    and all(isinstance(size, int) and not isinstance(size, bool) for size in sizes)
                ):
                    position = dim % len(shape)
                    resolved = [int(size) for size in sizes]
                    if -1 in resolved:
                        known = 1
                        for size in resolved:
                            if size != -1:
                                known *= size
                        if known:
                            resolved[resolved.index(-1)] = shape[position] // known
                    shape = shape[:position] + resolved + shape[position + 1 :]
                node.meta["markat_shape"] = tuple(shape)
                _stamp_dtype(node, dt0)
            elif op_name == "transpose" and s0 is not None and len(node.args) >= 3:
                # MKT-1357: only literal int dims swap here. A size()-arg dim
                # is a Node whose value this pass does not resolve, so the
                # node keeps the input-shape fallback (the reshape/view
                # precedent in ``_reshape_output_shape``'s caller); the
                # e-graph lift re-derives the swap from concrete metadata
                # or declines. int() on a Node would crash propagation.
                lst = list(s0)
                d0_raw, d1_raw = node.args[1], node.args[2]
                if (
                    isinstance(d0_raw, int)
                    and not isinstance(d0_raw, bool)
                    and isinstance(d1_raw, int)
                    and not isinstance(d1_raw, bool)
                ):
                    d0, d1 = int(d0_raw), int(d1_raw)
                    if -len(lst) <= d0 < len(lst) and -len(lst) <= d1 < len(lst):
                        lst[d0], lst[d1] = lst[d1], lst[d0]
                node.meta["markat_shape"] = tuple(lst)
                _stamp_dtype(node, dt0)
            elif op_name == "t" and s0 is not None and len(s0) == 2:
                node.meta["markat_shape"] = (s0[1], s0[0])
                _stamp_dtype(node, dt0)
            elif op_name == "permute" and s0 is not None:
                dims = node.args[1] if isinstance(node.args[1], (tuple, list)) else node.args[1:]
                if all(
                    isinstance(d, int)
                    and not isinstance(d, bool)
                    and -len(s0) <= int(d) < len(s0)
                    for d in dims
                ):
                    node.meta["markat_shape"] = tuple(s0[int(d)] for d in dims)
                else:
                    node.meta["markat_shape"] = s0
                _stamp_dtype(node, dt0)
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
                _stamp_dtype(node, dt0)
            elif op_name in ("reshape", "view") and s0 is not None:
                target_dims = _reshape_target_dims(node)
                reshape_shape = (
                    _reshape_output_shape(s0, target_dims)
                    if target_dims is not None
                    else None
                )
                node.meta["markat_shape"] = reshape_shape if reshape_shape is not None else s0
                _stamp_dtype(node, dt0)
            elif op_name == "expand" and s0 is not None:
                # MKT-1349: right-aligned broadcast sizes; -1 keeps the
                # aligned extent. Non-concrete sizes keep the input shape
                # (the symbolic fallback), matching the other branches.
                if len(node.args) == 2 and isinstance(node.args[1], (tuple, list)):
                    raw_sizes: tuple[Any, ...] = tuple(node.args[1])
                elif len(node.args) >= 2:
                    raw_sizes = tuple(node.args[1:])
                else:
                    raw_sizes = ()
                if raw_sizes and all(
                    isinstance(size, int)
                    and not isinstance(size, bool)
                    and size >= -1
                    for size in raw_sizes
                ):
                    if len(raw_sizes) < len(s0):
                        lead = tuple(s0[: len(s0) - len(raw_sizes)])
                        aligned = tuple(s0[len(s0) - len(raw_sizes) :])
                    else:
                        lead = ()
                        aligned = (1,) * (len(raw_sizes) - len(s0)) + tuple(s0)
                    node.meta["markat_shape"] = lead + tuple(
                        int(size) if int(size) != -1 else aligned[index]
                        for index, size in enumerate(raw_sizes)
                    )
                else:
                    node.meta["markat_shape"] = s0
                _stamp_dtype(node, dt0)
            elif op_name == "select" and s0 is not None:
                # MKT-1353: the output shape is the input shape minus the
                # selected axis. Only a literal-int dim in range against
                # the propagated rank stamps; every other spelling keeps
                # the input-shape fallback (the e-graph lowering declines
                # non-concrete shapes regardless).
                dim = node.args[1] if len(node.args) >= 2 else None
                if (
                    isinstance(dim, int)
                    and not isinstance(dim, bool)
                    and -len(s0) <= dim < len(s0)
                ):
                    axis = dim + len(s0) if dim < 0 else dim
                    node.meta["markat_shape"] = s0[:axis] + s0[axis + 1 :]
                else:
                    node.meta["markat_shape"] = s0
                _stamp_dtype(node, dt0)
            elif op_name == "cat" and s0 is not None:
                tensors = node.args[0] if node.args and isinstance(node.args[0], (list, tuple)) else ()
                in_shapes = [
                    n.meta.get("markat_shape") for n in tensors if isinstance(n, fx.Node)
                ]
                dim = node.kwargs.get("dim")
                if dim is None and len(node.args) >= 2:
                    dim = node.args[1]
                cat_shape = _cat_output_shape(in_shapes, dim)
                node.meta["markat_shape"] = cat_shape if cat_shape is not None else s0
                _stamp_dtype(node, _promoted_cat_dtype(tensors))
            elif op_name in ("mean", "sum") and s0 is not None:
                dim = node.kwargs.get("dim")
                if dim is None and len(node.args) >= 2:
                    dim = node.args[1]
                # keepdim may be the third positional argument
                # (``torch.sum(x, 0, True)``); only an absent keyword *and* an
                # absent positional means the ``False`` default.
                keepdim = node.kwargs.get("keepdim")
                if keepdim is None and len(node.args) >= 3:
                    keepdim = node.args[2]
                if keepdim is None:
                    keepdim = False
                reduced_shape = _reduced_shape(s0, dim, keepdim)
                node.meta["markat_shape"] = (
                    reduced_shape if reduced_shape is not None else s0
                )
                _stamp_dtype(node, dt0)
            elif op_name == "getitem" and s0 is not None and len(node.args) == 2:
                indexed_shape = _getitem_output_shape(s0, node.args[1])
                node.meta["markat_shape"] = (
                    indexed_shape if indexed_shape is not None else s0
                )
                _stamp_dtype(node, dt0)
            elif op_name in ("split", "chunk") and s0 is not None:
                first_chunk = _split_first_output_shape(node, s0, op_name == "chunk")
                node.meta["markat_shape"] = first_chunk if first_chunk is not None else s0
                _stamp_dtype(node, dt0)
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
                _stamp_dtype(node, dt0)
            elif node.target in GRID_SAMPLE_TARGETS:
                node.meta["markat_shape"] = (
                    _grid_sample_output_shape(s0, s1) if s0 is not None else None
                )
                _stamp_dtype(node, dt0)
            else:
                node.meta["markat_shape"] = s0
                _stamp_dtype(node, dt0)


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
    """Static symbolic shape and constant-provenance propagation when example_inputs are absent.

    Placeholder dtypes stay unknown unless exact metadata or an existing
    ``markat_dtype`` provides them: with no example input there is no
    honest default, and a fabricated float32 tag would let dtype-sensitive
    rewrites (MKT-1302) fire on a graph whose runtime inputs may be
    integral.
    """
    hints = _infer_placeholder_hints(gm)
    _propagate_shapes_from_seeds(gm, hints, placeholder_dtype_default=False)


def _dim_bound(value: Any) -> int | None:
    """Return a finite integer bound, or None for an unbounded ``Dim`` endpoint."""
    return int(value) if isinstance(value, int) else None


def _is_export_dim(spec: Any) -> bool:
    """Return True when ``spec`` is a ``torch.export.Dim`` across PyTorch 2.4+."""
    dim_cls = torch.export.Dim
    if isinstance(dim_cls, type) and isinstance(spec, dim_cls):
        return True
    try:
        from torch.export.dynamic_shapes import _Dim
    except ImportError:  # pragma: no cover
        return False
    return isinstance(spec, _Dim)


def _parse_dynamic_shapes(
    gm: fx.GraphModule, dynamic_shapes: Any
) -> dict[fx.Node, dict[int, tuple[str | None, int | None, int | None]]]:
    """Validate and normalise a dict-of-dicts ``dynamic_shapes`` declaration.

    Each declaration is ``(symbol_name, min_bound, max_bound)``; ``symbol_name``
    is None for a statically pinned axis (its value is carried in ``min_bound``).

    A ``None`` value marks an input that is deliberately not declared. Callers
    that split one declaration across several subgraphs must spell out every
    argument name, because ``torch.export`` rejects a partial dict; ``None`` is
    how the untouched arguments travel through that split.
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
        if axis_spec is None:
            # Explicit "not declared": the input keeps its example shape.
            continue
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
            elif _is_export_dim(spec):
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
    if not any(spec.values()):
        # Every input is explicitly undeclared (or declares no axes). Treat
        # that exactly like an absent declaration so the concrete path, which
        # also records ``is_static_const``, still runs.
        return _propagate_metadata_static(gm, example_inputs)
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
    # ShapeProp ran on real examples, so its per-node dtypes are exact.
    # Snapshot them and restore after symbolic seeding, which recomputes
    # shapes symbolically but must not overwrite a promoted result dtype
    # (e.g. int32 / 1 -> float32) with a first-operand guess.
    exact_dtypes: dict[fx.Node, torch.dtype] = {}
    if concrete_ok:
        for node in gm.graph.nodes:
            exact = _exact_tensor_metadata(node)
            if exact is not None:
                exact_dtypes[node] = exact[1]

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
    for node, dtype in exact_dtypes.items():
        node.meta["markat_dtype"] = dtype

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
    ints, or are ``None`` to leave that input undeclared), declared axes are
    replaced by ``sympy.Symbol`` values and propagated through the graph. Each
    placeholder receives ``markat_dynamic_dims`` and ``markat_dim_bounds``; the
    union of all symbol bounds is mirrored on
    ``gm.meta['markat_dim_bounds']``. The nominal (``typical``) value is the
    example-input dimension when it lies inside ``[min, max]``, else the integer
    midpoint of two finite bounds, else the single finite bound, else 1.
    """
    if dynamic_shapes is None:
        return _propagate_metadata_static(gm, example_inputs)
    return _propagate_metadata_dynamic(gm, example_inputs, dynamic_shapes)
