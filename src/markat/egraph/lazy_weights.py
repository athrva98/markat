# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Symbolic lazy weight algebra and on-demand recipe evaluator (MKT-1801).

During e-graph saturation, passes that synthesize new weights emit symbolic
weight e-nodes instead of eagerly allocating tensors. All 23 operators in
``SYMBOLIC_WEIGHT_OPS`` (mirroring ``crates/markat-egraph/src/lazy_weights.rs``)
are: ``w_ref``, ``w_cat``, ``w_scale``, ``w_bias_shift``, ``w_fold_bn``,
``w_svd_u``, ``w_svd_v``, ``w_block_diag``, ``w_reshape``, ``w_transpose``,
``w_matmul``, ``w_add``, ``w_sub``, ``w_mul``, ``w_div``, ``w_neg``,
``w_cast_fp16``, ``w_cast_bf16``, ``w_quant_int8``, ``w_quant_int8_scale``,
``w_dw_slice``, ``w_conv_pad_sum``, and ``w_conv_add_identity``.
This module provides:

1. ``SYMBOLIC_WEIGHT_OPS`` and :func:`propagate_weight_meta` — exact Python
   mirror of ``crates/markat-egraph/src/lazy_weights.rs`` for ``shape``,
   ``dtype``, ``is_const``, ``conflict``, and ``error_bound`` propagation.
2. :class:`WeightRecipeEvaluator` — deterministic, memoized materializer that
   computes concrete ``torch.Tensor`` values strictly on demand at splice or
   export time.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable, Hashable, Mapping, Sequence
from typing import Any

import torch

from markat.egraph.core import ClassMeta, ENode, _dtype_join_key

#: All symbolic weight expression operator names.
SYMBOLIC_WEIGHT_OPS: frozenset[str] = frozenset(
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
        "w_cast_fp16",
        "w_cast_bf16",
        "w_quant_int8",
        "w_quant_int8_scale",
        "w_dw_slice",
        "w_conv_pad_sum",
        "w_conv_add_identity",
    }
)


def is_symbolic_weight_op(op: str) -> bool:
    """Return ``True`` when ``op`` is a symbolic lazy weight operator."""
    return op in SYMBOLIC_WEIGHT_OPS


def _join_dtypes(metas: Sequence[ClassMeta | None]) -> tuple[Any, str | None]:
    first_dtype: Any = None
    for meta in metas:
        if meta is not None and meta.dtype is not None:
            if first_dtype is not None:
                if _dtype_join_key(first_dtype) != _dtype_join_key(meta.dtype):
                    return first_dtype, f"dtype conflict: {first_dtype} vs {meta.dtype}"
            else:
                first_dtype = meta.dtype
    return first_dtype, None


def _inherit_conflict(metas: Sequence[ClassMeta | None]) -> str | None:
    shape_conflict: str | None = None
    for meta in metas:
        if meta is not None and meta.conflict is not None:
            if meta.conflict.startswith("dtype conflict:"):
                return meta.conflict
            if shape_conflict is None:
                shape_conflict = meta.conflict
    return shape_conflict


def _max_error_bound(metas: Sequence[ClassMeta | None]) -> float:
    acc = 0.0
    for meta in metas:
        if meta is not None and meta.error_bound is not None:
            if math.isnan(meta.error_bound) or math.isnan(acc):
                return float("nan")
            acc = max(acc, meta.error_bound)
    return acc


def _is_broadcastable(small: Sequence[Any], target: Sequence[Any]) -> bool:
    if len(small) > len(target):
        return False
    offset = len(target) - len(small)
    for s_dim, t_dim in zip(small, target[offset:]):
        if s_dim == 1 and isinstance(s_dim, int) and not isinstance(s_dim, bool):
            continue
        if s_dim != t_dim:
            return False
    return True


def _set_conflict(meta: ClassMeta, reason: str) -> None:
    is_dtype = reason.startswith("dtype conflict:")
    if meta.conflict is not None and meta.conflict.startswith("dtype conflict:"):
        return
    if meta.conflict is None or is_dtype:
        meta.conflict = reason


def _is_concrete_int(dim: Any) -> bool:
    return isinstance(dim, int) and not isinstance(dim, bool)


def _propagate_w_cat(
    node: ENode, child_metas: Sequence[ClassMeta | None], out: ClassMeta
) -> None:
    if not child_metas:
        _set_conflict(out, "shape conflict: w_cat requires at least 1 operand")
        return
    if not node.attrs or not _is_concrete_int(node.attrs[0]):
        _set_conflict(out, "shape conflict: w_cat missing integer axis")
        return
    raw_axis = int(node.attrs[0])
    shapes: list[tuple[Any, ...]] = []
    for cm in child_metas:
        if cm is None or cm.shape is None:
            return
        shapes.append(tuple(cm.shape))
    ndim = len(shapes[0])
    if ndim == 0:
        _set_conflict(out, "shape conflict: w_cat cannot concatenate 0-D tensors")
        return
    axis = raw_axis + ndim if raw_axis < 0 else raw_axis
    if axis < 0 or axis >= ndim:
        _set_conflict(
            out, f"shape conflict: w_cat axis {raw_axis} out of range for {ndim}D tensor"
        )
        return
    concat_dim = 0
    symbolic_concat = False
    for idx, sh in enumerate(shapes):
        if len(sh) != ndim:
            _set_conflict(
                out, f"shape conflict: w_cat rank mismatch ({ndim} vs {len(sh)})"
            )
            return
        for d, (a, b) in enumerate(zip(shapes[0], sh)):
            if d == axis:
                continue
            if a != b:
                _set_conflict(
                    out, f"shape conflict: w_cat dim {d} mismatch at arg {idx}"
                )
                return
        if _is_concrete_int(sh[axis]):
            concat_dim += int(sh[axis])
        else:
            symbolic_concat = True
    if symbolic_concat and len(shapes) > 1:
        _set_conflict(
            out, "shape conflict: w_cat cannot sum symbolic concat dimensions"
        )
        return
    result = list(shapes[0])
    if not symbolic_concat:
        result[axis] = concat_dim
    out.shape = tuple(result)


def _propagate_w_scale(
    child_metas: Sequence[ClassMeta | None], out: ClassMeta
) -> None:
    if len(child_metas) != 2:
        _set_conflict(out, "shape conflict: w_scale requires 2 operands")
        return
    w_meta = child_metas[0]
    if w_meta is None:
        return
    out.dtype = w_meta.dtype
    if w_meta.shape is not None:
        out.shape = tuple(w_meta.shape)
        s_meta = child_metas[1]
        if s_meta is not None and s_meta.shape is not None:
            if not _is_broadcastable(s_meta.shape, w_meta.shape):
                _set_conflict(
                    out,
                    "shape conflict: w_scale scale is not broadcastable to weight",
                )


def _propagate_w_bias_shift(
    child_metas: Sequence[ClassMeta | None], out: ClassMeta
) -> None:
    if len(child_metas) != 2:
        _set_conflict(out, "shape conflict: w_bias_shift requires 2 operands")
        return
    b_err = (
        child_metas[0].error_bound
        if child_metas[0] is not None and child_metas[0].error_bound is not None
        else 0.0
    )
    d_err = (
        child_metas[1].error_bound
        if child_metas[1] is not None and child_metas[1].error_bound is not None
        else 0.0
    )
    out.error_bound = b_err + d_err
    b_meta = child_metas[0]
    if b_meta is not None and b_meta.shape is not None:
        out.shape = tuple(b_meta.shape)
        d_meta = child_metas[1]
        if d_meta is not None and d_meta.shape is not None:
            if not _is_broadcastable(d_meta.shape, b_meta.shape):
                _set_conflict(
                    out,
                    "shape conflict: w_bias_shift delta is not broadcastable to bias",
                )


def _propagate_w_dw_slice(
    node: ENode, child_metas: Sequence[ClassMeta | None], out: ClassMeta
) -> None:
    if len(child_metas) != 1:
        _set_conflict(out, "shape conflict: w_dw_slice requires 1 operand (w)")
        return
    if len(node.attrs) != 2 or not _is_concrete_int(node.attrs[0]) or not _is_concrete_int(node.attrs[1]):
        _set_conflict(out, "shape conflict: w_dw_slice requires integer (m_idx, mult) attrs")
        return
    m_idx, mult = int(node.attrs[0]), int(node.attrs[1])
    if mult < 2 or m_idx < 0 or m_idx >= mult:
        _set_conflict(out, "shape conflict: w_dw_slice invalid (m_idx, mult)")
        return
    w_meta = child_metas[0]
    if w_meta is not None and w_meta.shape is not None:
        if len(w_meta.shape) not in (1, 4):
            _set_conflict(out, "shape conflict: w_dw_slice expects 1D or 4D weight")
            return
        dim0 = w_meta.shape[0]
        if not _is_concrete_int(dim0) or int(dim0) <= 0 or int(dim0) % mult != 0:
            _set_conflict(out, "shape conflict: w_dw_slice dim 0 must be positive multiple of mult")
            return
        next_shape = list(w_meta.shape)
        next_shape[0] = int(dim0) // mult
        out.shape = tuple(next_shape)


def _propagate_w_conv_pad_sum(
    child_metas: Sequence[ClassMeta | None], out: ClassMeta
) -> None:
    if len(child_metas) != 2:
        _set_conflict(out, "shape conflict: w_conv_pad_sum requires 2 operands (w1, w2)")
        return
    w1, w2 = child_metas[0], child_metas[1]
    if w1 is None or w2 is None or w1.shape is None or w2.shape is None:
        return
    if len(w1.shape) != 4 or len(w2.shape) != 4:
        _set_conflict(out, "shape conflict: w_conv_pad_sum expects 4D weights")
        return
    if w1.shape[0] != w2.shape[0] or w1.shape[1] != w2.shape[1]:
        _set_conflict(out, "shape conflict: w_conv_pad_sum channel dimensions must match")
        return
    kh1, kw1, kh2, kw2 = w1.shape[2], w1.shape[3], w2.shape[2], w2.shape[3]
    if not all(_is_concrete_int(d) for d in (kh1, kw1, kh2, kw2)):
        _set_conflict(out, "shape conflict: w_conv_pad_sum requires concrete kernel sizes")
        return
    ikh1, ikw1, ikh2, ikw2 = int(kh1), int(kw1), int(kh2), int(kw2)
    if any(d <= 0 or d % 2 == 0 for d in (ikh1, ikw1, ikh2, ikw2)):
        _set_conflict(out, "shape conflict: w_conv_pad_sum requires positive odd kernel sizes")
        return
    out.shape = (w1.shape[0], w1.shape[1], max(ikh1, ikh2), max(ikw1, ikw2))


def _propagate_w_conv_add_identity(
    node: ENode, child_metas: Sequence[ClassMeta | None], out: ClassMeta
) -> None:
    if len(child_metas) != 1:
        _set_conflict(out, "shape conflict: w_conv_add_identity requires 1 operand (w)")
        return
    if node.attrs:
        if not _is_concrete_int(node.attrs[0]) or int(node.attrs[0]) < 1:
            _set_conflict(out, "shape conflict: w_conv_add_identity groups must be integer >= 1")
            return
        groups = int(node.attrs[0])
    else:
        groups = 1
    w_meta = child_metas[0]
    if w_meta is not None and w_meta.shape is not None:
        if len(w_meta.shape) != 4:
            _set_conflict(out, "shape conflict: w_conv_add_identity expects 4D weight")
            return
        if not all(_is_concrete_int(d) for d in w_meta.shape):
            _set_conflict(out, "shape conflict: w_conv_add_identity requires concrete shape")
            return
        out_c, in_c_per_g, kh, kw = (int(d) for d in w_meta.shape)
        if kh <= 0 or kw <= 0 or kh % 2 == 0 or kw % 2 == 0:
            _set_conflict(out, "shape conflict: w_conv_add_identity requires positive odd kernel sizes")
            return
        if out_c != in_c_per_g * groups:
            _set_conflict(out, "shape conflict: w_conv_add_identity requires out_c == in_c_per_g * groups")
            return
        out.shape = tuple(w_meta.shape)


def _propagate_w_fold_bn(
    node: ENode, child_metas: Sequence[ClassMeta | None], out: ClassMeta
) -> None:
    if len(child_metas) != 3:
        _set_conflict(
            out, "shape conflict: w_fold_bn requires 3 operands (w, gamma, var)"
        )
        return
    w_meta = child_metas[0]
    if w_meta is not None:
        out.dtype = w_meta.dtype
    if len(node.attrs) > 1:
        if not _is_concrete_int(node.attrs[1]):
            _set_conflict(
                out, "shape conflict: w_fold_bn channel_axis must be an integer"
            )
            return
        raw_axis = int(node.attrs[1])
    else:
        raw_axis = 0
    if w_meta is None or w_meta.shape is None:
        return
    if len(w_meta.shape) == 0:
        _set_conflict(out, "shape conflict: w_fold_bn weight must be at least 1D")
        return
    ndim = len(w_meta.shape)
    channel_axis = raw_axis + ndim if raw_axis < 0 else raw_axis
    if channel_axis < 0 or channel_axis >= ndim:
        _set_conflict(
            out,
            f"shape conflict: w_fold_bn channel_axis {raw_axis} out of range for {ndim}D tensor",
        )
        return
    out.shape = tuple(w_meta.shape)
    out_c = w_meta.shape[channel_axis]
    for name, param_meta in (("gamma", child_metas[1]), ("var", child_metas[2])):
        if param_meta is not None and param_meta.shape is not None:
            p_shape = param_meta.shape
            ok = len(p_shape) == 0 or (
                len(p_shape) == 1 and (p_shape[0] == 1 or p_shape[0] == out_c)
            )
            if not ok:
                _set_conflict(
                    out,
                    f"shape conflict: w_fold_bn {name} shape incompatible with out_channels",
                )
                return


def _propagate_w_svd(
    node: ENode, child_metas: Sequence[ClassMeta | None], out: ClassMeta
) -> None:
    if len(child_metas) != 1:
        _set_conflict(out, f"shape conflict: {node.op} requires 1 operand")
        return
    if not node.attrs or not _is_concrete_int(node.attrs[0]):
        _set_conflict(out, f"shape conflict: {node.op} missing integer rank")
        return
    rank = int(node.attrs[0])
    if rank <= 0:
        _set_conflict(
            out, f"shape conflict: {node.op} rank must be positive, got {rank}"
        )
        return
    base_err = (
        child_metas[0].error_bound
        if child_metas[0] is not None and child_metas[0].error_bound is not None
        else 0.0
    )
    svd_err = (
        float(node.attrs[1])
        if len(node.attrs) > 1 and isinstance(node.attrs[1], (int, float))
        else 0.0
    )
    out.error_bound = base_err + svd_err
    w_meta = child_metas[0]
    if w_meta is None or w_meta.shape is None:
        return
    w_shape = w_meta.shape
    if len(w_shape) != 2:
        _set_conflict(
            out, f"shape conflict: {node.op} requires 2D weight, got {len(w_shape)}D"
        )
        return
    m, n = w_shape
    if _is_concrete_int(m) and _is_concrete_int(n) and rank > min(int(m), int(n)):
        _set_conflict(
            out, f"shape conflict: {node.op} rank {rank} exceeds min({m}, {n})"
        )
        return
    out.shape = (m, rank) if node.op == "w_svd_u" else (rank, n)


def _propagate_w_block_diag(
    child_metas: Sequence[ClassMeta | None], out: ClassMeta
) -> None:
    if not child_metas:
        _set_conflict(
            out, "shape conflict: w_block_diag requires at least 1 operand"
        )
        return
    total_m = 0
    total_n = 0
    for idx, cm in enumerate(child_metas):
        if cm is None or cm.shape is None:
            return
        sh = cm.shape
        if len(sh) != 2:
            _set_conflict(
                out,
                f"shape conflict: w_block_diag arg {idx} must be 2D, got {len(sh)}D",
            )
            return
        if not (_is_concrete_int(sh[0]) and _is_concrete_int(sh[1])):
            _set_conflict(
                out, "shape conflict: w_block_diag requires concrete 2D shapes"
            )
            return
        total_m += int(sh[0])
        total_n += int(sh[1])
    out.shape = (total_m, total_n)


def _propagate_w_reshape(
    node: ENode, child_metas: Sequence[ClassMeta | None], out: ClassMeta
) -> None:
    if len(child_metas) != 1:
        _set_conflict(out, "shape conflict: w_reshape requires 1 operand")
        return
    if not node.attrs or not isinstance(node.attrs[0], tuple):
        _set_conflict(out, "shape conflict: w_reshape missing target shape tuple")
        return
    target: list[Any] = []
    neg_one_idx: int | None = None
    concrete_target_numel = 1
    all_concrete = True
    for idx, item in enumerate(node.attrs[0]):
        if _is_concrete_int(item):
            val = int(item)
            if val == -1:
                if neg_one_idx is not None:
                    _set_conflict(
                        out, "shape conflict: w_reshape allows at most one -1 dim"
                    )
                    return
                neg_one_idx = idx
                target.append(-1)
            elif val < 0:
                _set_conflict(
                    out, f"shape conflict: w_reshape invalid negative dim {val}"
                )
                return
            else:
                concrete_target_numel *= val
                target.append(val)
        elif isinstance(item, str):
            all_concrete = False
            target.append(item)
        else:
            _set_conflict(out, "shape conflict: w_reshape invalid shape element")
            return
    w_meta = child_metas[0]
    if w_meta is not None and w_meta.shape is not None:
        in_numel = 1
        in_concrete = True
        for dim in w_meta.shape:
            if _is_concrete_int(dim):
                in_numel *= int(dim)
            else:
                in_concrete = False
                break
        if in_concrete and all_concrete:
            if neg_one_idx is not None:
                if concrete_target_numel == 0 or in_numel % concrete_target_numel != 0:
                    _set_conflict(
                        out,
                        f"shape conflict: w_reshape cannot infer -1 for numel {in_numel}",
                    )
                    return
                target[neg_one_idx] = in_numel // concrete_target_numel
            elif in_numel != concrete_target_numel:
                _set_conflict(
                    out,
                    f"shape conflict: w_reshape numel mismatch ({in_numel} vs {concrete_target_numel})",
                )
                return
    out.shape = tuple(target)


def _broadcast_shape(a: Sequence[Any], b: Sequence[Any]) -> tuple[Any, ...] | None:
    rank = max(len(a), len(b))
    a_off = rank - len(a)
    b_off = rank - len(b)
    out: list[Any] = []
    for i in range(rank):
        da = a[i - a_off] if i >= a_off else None
        db = b[i - b_off] if i >= b_off else None
        if da is not None and db is not None:
            if da == db:
                out.append(da)
            elif _is_concrete_int(da) and int(da) == 1:
                out.append(db)
            elif _is_concrete_int(db) and int(db) == 1:
                out.append(da)
            else:
                return None
        elif da is not None:
            out.append(da)
        elif db is not None:
            out.append(db)
    return tuple(out)


def _propagate_w_transpose(
    node: ENode, child_metas: Sequence[ClassMeta | None], out: ClassMeta
) -> None:
    if len(child_metas) != 1:
        _set_conflict(out, "shape conflict: w_transpose requires 1 operand")
        return
    w_meta = child_metas[0]
    if w_meta is None:
        return
    out.dtype = w_meta.dtype
    if w_meta.shape is None:
        return
    w_shape = w_meta.shape
    ndim = len(w_shape)
    if node.attrs:
        perm_attr = node.attrs[0]
        if not isinstance(perm_attr, (tuple, list)):
            _set_conflict(
                out, "shape conflict: w_transpose perm must be a tuple of ints"
            )
            return
        if len(perm_attr) != ndim:
            _set_conflict(
                out,
                f"shape conflict: w_transpose perm length {len(perm_attr)} does not match rank {ndim}",
            )
            return
        seen: set[int] = set()
        out_shape: list[Any] = []
        for raw_axis in perm_attr:
            if not _is_concrete_int(raw_axis):
                _set_conflict(
                    out, "shape conflict: w_transpose perm elements must be ints"
                )
                return
            axis = int(raw_axis)
            norm = axis + ndim if axis < 0 else axis
            if norm < 0 or norm >= ndim:
                _set_conflict(
                    out,
                    f"shape conflict: w_transpose axis {axis} out of range for {ndim}D tensor",
                )
                return
            if norm in seen:
                _set_conflict(
                    out, f"shape conflict: w_transpose duplicate axis {norm}"
                )
                return
            seen.add(norm)
            out_shape.append(w_shape[norm])
        out.shape = tuple(out_shape)
    else:
        if ndim < 2:
            _set_conflict(
                out,
                f"shape conflict: w_transpose requires at least 2D tensor, got {ndim}D",
            )
            return
        swapped = list(w_shape)
        swapped[-2], swapped[-1] = swapped[-1], swapped[-2]
        out.shape = tuple(swapped)


def _propagate_w_matmul(
    child_metas: Sequence[ClassMeta | None], out: ClassMeta
) -> None:
    if len(child_metas) != 2:
        _set_conflict(out, "shape conflict: w_matmul requires 2 operands")
        return
    a_meta, b_meta = child_metas[0], child_metas[1]
    if a_meta is None or b_meta is None or a_meta.shape is None or b_meta.shape is None:
        return
    a, b = a_meta.shape, b_meta.shape
    na, nb = len(a), len(b)
    if na == 0 or nb == 0:
        _set_conflict(out, "shape conflict: w_matmul requires at least 1D operands")
        return
    if na == 1 and nb == 1:
        if a[0] != b[0]:
            _set_conflict(out, "shape conflict: w_matmul inner dimension mismatch")
            return
        out.shape = ()
        return
    if na == 1:
        if a[0] != b[nb - 2]:
            _set_conflict(out, "shape conflict: w_matmul inner dimension mismatch")
            return
        out.shape = tuple(b[: nb - 2]) + (b[nb - 1],)
        return
    if nb == 1:
        if a[na - 1] != b[0]:
            _set_conflict(out, "shape conflict: w_matmul inner dimension mismatch")
            return
        out.shape = tuple(a[: na - 2]) + (a[na - 2],)
        return
    if a[na - 1] != b[nb - 2]:
        _set_conflict(out, "shape conflict: w_matmul inner dimension mismatch")
        return
    batch = _broadcast_shape(a[: na - 2], b[: nb - 2])
    if batch is None:
        _set_conflict(
            out, "shape conflict: w_matmul batch dimensions are not broadcastable"
        )
        return
    out.shape = batch + (a[na - 2], b[nb - 1])


def _propagate_w_binary(
    node: ENode, child_metas: Sequence[ClassMeta | None], out: ClassMeta
) -> None:
    if len(child_metas) != 2:
        _set_conflict(out, f"shape conflict: {node.op} requires 2 operands")
        return
    a_meta, b_meta = child_metas[0], child_metas[1]
    if a_meta is not None and b_meta is not None and a_meta.shape is not None and b_meta.shape is not None:
        bcast = _broadcast_shape(a_meta.shape, b_meta.shape)
        if bcast is None:
            _set_conflict(
                out, f"shape conflict: {node.op} operands are not broadcastable"
            )
            return
        out.shape = bcast


def _propagate_w_neg(
    child_metas: Sequence[ClassMeta | None], out: ClassMeta
) -> None:
    if len(child_metas) != 1:
        _set_conflict(out, "shape conflict: w_neg requires 1 operand")
        return
    w_meta = child_metas[0]
    if w_meta is not None:
        out.dtype = w_meta.dtype
        out.shape = tuple(w_meta.shape) if w_meta.shape is not None else None


def _propagate_w_cast(
    op: str,
    target_dtype: str,
    child_metas: Sequence[ClassMeta | None],
    out: ClassMeta,
) -> None:
    if len(child_metas) != 1:
        _set_conflict(out, f"shape conflict: {op} requires 1 operand")
        return
    out.dtype = target_dtype
    w_meta = child_metas[0]
    if w_meta is not None and w_meta.shape is not None:
        out.shape = tuple(w_meta.shape)


def _propagate_w_quant_int8(
    node: ENode, child_metas: Sequence[ClassMeta | None], out: ClassMeta
) -> None:
    if len(child_metas) != 1:
        _set_conflict(out, f"shape conflict: {node.op} requires 1 operand")
        return
    is_scale = node.op == "w_quant_int8_scale"
    out.dtype = "torch.float32" if is_scale else "torch.int8"
    if node.attrs:
        if not _is_concrete_int(node.attrs[0]):
            _set_conflict(out, f"shape conflict: {node.op} axis must be an integer")
            return
        raw_axis = int(node.attrs[0])
    else:
        raw_axis = 0
    w_meta = child_metas[0]
    if w_meta is None or w_meta.shape is None:
        return
    w_shape = w_meta.shape
    ndim = len(w_shape)
    if ndim == 0:
        _set_conflict(out, f"shape conflict: {node.op} weight must be at least 1D")
        return
    norm_axis = raw_axis + ndim if raw_axis < 0 else raw_axis
    if norm_axis < 0 or norm_axis >= ndim:
        _set_conflict(
            out,
            f"shape conflict: {node.op} axis {raw_axis} out of range for {ndim}D tensor",
        )
        return
    out.shape = (w_shape[norm_axis],) if is_scale else tuple(w_shape)


def propagate_weight_meta(
    node: ENode,
    child_metas: Sequence[ClassMeta | None],
    base_meta: ClassMeta | None = None,
) -> ClassMeta:
    """Propagate ``shape``, ``dtype``, ``is_const``, ``conflict``, and
    ``error_bound`` for a symbolic weight e-node from its child classes.
    """
    if node.op == "w_ref":
        out = (
            ClassMeta(
                shape=base_meta.shape,
                dtype=base_meta.dtype,
                is_const=True,
                scalar_val=base_meta.scalar_val,
                conflict=base_meta.conflict,
                const_bounds=base_meta.const_bounds,
                interval=base_meta.interval,
                contiguity=base_meta.contiguity,
                fanout=base_meta.fanout,
                error_bound=0.0 if base_meta.error_bound is None else base_meta.error_bound,
            )
            if base_meta is not None
            else ClassMeta(is_const=True, error_bound=0.0)
        )
        return out

    dtype, dtype_conflict = _join_dtypes(child_metas)
    inherited_conflict = _inherit_conflict(child_metas)
    out = ClassMeta(
        dtype=dtype,
        is_const=bool(child_metas)
        and all(cm is not None and cm.is_const for cm in child_metas),
        conflict=dtype_conflict or inherited_conflict,
        error_bound=_max_error_bound(child_metas),
    )

    if node.op == "w_cat":
        _propagate_w_cat(node, child_metas, out)
    elif node.op == "w_scale":
        _propagate_w_scale(child_metas, out)
    elif node.op == "w_bias_shift":
        _propagate_w_bias_shift(child_metas, out)
    elif node.op == "w_fold_bn":
        _propagate_w_fold_bn(node, child_metas, out)
    elif node.op in ("w_svd_u", "w_svd_v"):
        _propagate_w_svd(node, child_metas, out)
    elif node.op == "w_block_diag":
        _propagate_w_block_diag(child_metas, out)
    elif node.op == "w_reshape":
        _propagate_w_reshape(node, child_metas, out)
    elif node.op == "w_transpose":
        _propagate_w_transpose(node, child_metas, out)
    elif node.op == "w_matmul":
        _propagate_w_matmul(child_metas, out)
    elif node.op in ("w_add", "w_sub", "w_mul", "w_div"):
        _propagate_w_binary(node, child_metas, out)
    elif node.op == "w_neg":
        _propagate_w_neg(child_metas, out)
    elif node.op == "w_cast_fp16":
        _propagate_w_cast("w_cast_fp16", "torch.float16", child_metas, out)
    elif node.op == "w_cast_bf16":
        _propagate_w_cast("w_cast_bf16", "torch.bfloat16", child_metas, out)
    elif node.op in ("w_quant_int8", "w_quant_int8_scale"):
        _propagate_w_quant_int8(node, child_metas, out)
    elif node.op == "w_dw_slice":
        _propagate_w_dw_slice(node, child_metas, out)
    elif node.op == "w_conv_pad_sum":
        _propagate_w_conv_pad_sum(child_metas, out)
    elif node.op == "w_conv_add_identity":
        _propagate_w_conv_add_identity(node, child_metas, out)

    if base_meta is not None:
        out.merge_from(base_meta)
    return out


class WeightRecipeEvaluator:
    """Deterministic on-demand evaluator for symbolic weight recipes.

    Base weights are referenced by ID (``w_ref``) and never copied or
    materialized until :meth:`evaluate_node` or :meth:`evaluate_egraph` is
    explicitly called at splice or export time.
    """

    def __init__(self, base_weights: Mapping[str, torch.Tensor]) -> None:
        self._base_weights = dict(base_weights)
        self._cache: dict[tuple[Any, ...], torch.Tensor] = {}
        self._svd_cache: dict[
            tuple[int, tuple[int, ...], str, bytes, int],
            tuple[torch.Tensor, torch.Tensor],
        ] = {}

    def clear_cache(self) -> None:
        """Clear memoized materialized tensors."""
        self._cache.clear()
        self._svd_cache.clear()

    def _svd_factors(
        self, weight: torch.Tensor, rank: int, key_id: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if weight.ndim != 2:
            raise ValueError(f"w_svd requires a 2D weight tensor, got {weight.ndim}D")
        if rank <= 0 or rank > min(weight.shape):
            raise ValueError(
                f"w_svd rank {rank} out of bounds for shape {tuple(weight.shape)}"
            )
        digest = hashlib.sha256(
            weight.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
        ).digest()
        cache_key = (key_id, tuple(weight.shape), str(weight.dtype), digest, rank)
        cached = self._svd_cache.get(cache_key)
        if cached is not None:
            return cached
        orig_dtype = weight.dtype
        u, s, vh = torch.linalg.svd(weight.float(), full_matrices=False)
        sqrt_s = torch.sqrt(s[:rank])
        u_factor = (u[:, :rank] * sqrt_s.unsqueeze(0)).to(dtype=orig_dtype)
        v_factor = (sqrt_s.unsqueeze(1) * vh[:rank, :]).to(dtype=orig_dtype)
        self._svd_cache[cache_key] = (u_factor, v_factor)
        return u_factor, v_factor

    def evaluate_node(
        self,
        node: ENode,
        eval_child: Callable[[int], torch.Tensor],
    ) -> torch.Tensor:
        """Materialize a single symbolic weight :class:`ENode`."""
        op = node.op
        if op == "w_ref":
            if not node.attrs or not isinstance(node.attrs[0], str):
                raise ValueError("w_ref requires a string weight_id attribute")
            weight_id = node.attrs[0]
            if weight_id not in self._base_weights:
                raise KeyError(f"Unknown base weight id: {weight_id!r}")
            return self._base_weights[weight_id]

        if op == "scalar":
            if not node.attrs or not isinstance(node.attrs[0], (int, float)):
                raise ValueError("scalar node requires a numeric attribute")
            return torch.tensor(node.attrs[0])

        if op == "w_cat":
            if not node.attrs or not _is_concrete_int(node.attrs[0]):
                raise ValueError("w_cat requires an integer axis attribute")
            axis = int(node.attrs[0])
            tensors = [eval_child(cid) for cid in node.args]
            if not tensors:
                raise ValueError("w_cat requires at least one operand")
            return torch.cat(tensors, dim=axis)

        if op == "w_scale":
            if len(node.args) != 2:
                raise ValueError("w_scale requires exactly 2 operands")
            w = eval_child(node.args[0])
            s = eval_child(node.args[1]).to(dtype=w.dtype, device=w.device)
            return w * s

        if op == "w_neg":
            if len(node.args) != 1:
                raise ValueError("w_neg requires exactly 1 operand")
            return -eval_child(node.args[0])

        if op == "w_bias_shift":
            if len(node.args) != 2:
                raise ValueError("w_bias_shift requires exactly 2 operands")
            b = eval_child(node.args[0])
            d = eval_child(node.args[1]).to(dtype=b.dtype, device=b.device)
            return b + d

        if op == "w_fold_bn":
            if len(node.args) != 3:
                raise ValueError("w_fold_bn requires exactly 3 operands (w, gamma, var)")
            w = eval_child(node.args[0])
            gamma = eval_child(node.args[1]).to(dtype=torch.float32, device=w.device)
            var = eval_child(node.args[2]).to(dtype=torch.float32, device=w.device)
            eps = float(node.attrs[0]) if node.attrs else 1e-5
            if len(node.attrs) > 1:
                if not _is_concrete_int(node.attrs[1]):
                    raise ValueError("w_fold_bn channel_axis must be an integer")
                raw_axis = int(node.attrs[1])
            else:
                raw_axis = 0
            channel_axis = raw_axis + w.ndim if raw_axis < 0 else raw_axis
            if channel_axis < 0 or channel_axis >= w.ndim:
                raise ValueError(
                    f"w_fold_bn channel_axis {raw_axis} out of range for {w.ndim}D weight"
                )
            scale = gamma * torch.rsqrt(var + eps)
            if scale.ndim == 1 and w.ndim > 1:
                shape = [1] * w.ndim
                shape[channel_axis] = -1
                scale = scale.view(*shape)
            return (w.float() * scale).to(dtype=w.dtype)

        if op in ("w_svd_u", "w_svd_v"):
            if len(node.args) != 1:
                raise ValueError(f"{op} requires exactly 1 operand")
            if not node.attrs or not _is_concrete_int(node.attrs[0]):
                raise ValueError(f"{op} requires an integer rank attribute")
            rank = int(node.attrs[0])
            w = eval_child(node.args[0])
            u_factor, v_factor = self._svd_factors(w, rank, node.args[0])
            return u_factor if op == "w_svd_u" else v_factor

        if op == "w_block_diag":
            if not node.args:
                raise ValueError("w_block_diag requires at least one operand")
            tensors = [eval_child(cid) for cid in node.args]
            return torch.block_diag(*tensors)

        if op == "w_reshape":
            if len(node.args) != 1:
                raise ValueError("w_reshape requires exactly 1 operand")
            if not node.attrs or not isinstance(node.attrs[0], (tuple, list)):
                raise ValueError("w_reshape requires a shape tuple attribute")
            shape = tuple(int(d) for d in node.attrs[0])
            return eval_child(node.args[0]).reshape(shape)

        if op == "w_transpose":
            if len(node.args) != 1:
                raise ValueError("w_transpose requires exactly 1 operand")
            w = eval_child(node.args[0])
            if node.attrs and isinstance(node.attrs[0], (tuple, list)):
                perm = tuple(int(d) for d in node.attrs[0])
                return w.permute(perm).contiguous()
            return w.transpose(-1, -2).contiguous()

        if op == "w_cast_fp16":
            if len(node.args) != 1:
                raise ValueError("w_cast_fp16 requires exactly 1 operand")
            return eval_child(node.args[0]).to(torch.float16)

        if op == "w_cast_bf16":
            if len(node.args) != 1:
                raise ValueError("w_cast_bf16 requires exactly 1 operand")
            return eval_child(node.args[0]).to(torch.bfloat16)

        if op in ("w_quant_int8", "w_quant_int8_scale"):
            if len(node.args) != 1:
                raise ValueError(f"{op} requires exactly 1 operand")
            from markat.quantization.ops import (
                _per_out_channel_absmax,
                _per_out_channel_qdq_weight_amax,
                _quantize_per_out_channel,
            )

            w = eval_child(node.args[0])
            if len(node.attrs) > 0:
                if not _is_concrete_int(node.attrs[0]):
                    raise ValueError(f"{op} axis must be an integer")
                axis = int(node.attrs[0])
            else:
                axis = 0
            if w.ndim == 0:
                raise ValueError(f"{op} weight must be at least 1D")
            if axis < -w.ndim or axis >= w.ndim:
                raise ValueError(
                    f"{op} axis {axis} out of range for {w.ndim}D tensor"
                )
            qdq_safe = bool(node.attrs[1]) if len(node.attrs) > 1 else True
            w_moved = w.movedim(axis, 0).contiguous() if axis != 0 else w
            amax = (
                _per_out_channel_qdq_weight_amax(w_moved)
                if qdq_safe
                else _per_out_channel_absmax(w_moved)
            )
            scale = (amax / 127.0).clamp(min=1e-12).to(torch.float32)
            if op == "w_quant_int8_scale":
                return scale
            q_moved = _quantize_per_out_channel(w_moved, scale, -127, 127)
            return q_moved.movedim(0, axis).contiguous() if axis != 0 else q_moved

        if op == "w_matmul":
            if len(node.args) != 2:
                raise ValueError("w_matmul requires exactly 2 operands")
            lhs = eval_child(node.args[0])
            rhs = eval_child(node.args[1]).to(dtype=lhs.dtype, device=lhs.device)
            return torch.matmul(lhs, rhs)

        if op in ("w_add", "w_sub", "w_mul", "w_div"):
            if len(node.args) != 2:
                raise ValueError(f"{op} requires exactly 2 operands")
            lhs = eval_child(node.args[0])
            rhs = eval_child(node.args[1])
            if op == "w_add":
                return lhs + rhs
            if op == "w_sub":
                return lhs - rhs
            if op == "w_mul":
                return lhs * rhs
            return lhs / rhs

        if op == "w_dw_slice":
            if len(node.args) != 1 or len(node.attrs) != 2:
                raise ValueError("w_dw_slice requires 1 operand and (m_idx, mult) attrs")
            m_idx, mult = int(node.attrs[0]), int(node.attrs[1])
            w = eval_child(node.args[0])
            if w.ndim not in (1, 4) or mult < 2 or m_idx < 0 or m_idx >= mult or w.shape[0] <= 0 or w.shape[0] % mult != 0:
                raise ValueError(f"w_dw_slice invalid shape {tuple(w.shape)} or (m_idx={m_idx}, mult={mult})")
            return w[m_idx::mult].detach().contiguous().clone()

        if op == "w_conv_pad_sum":
            if len(node.args) != 2:
                raise ValueError("w_conv_pad_sum requires exactly 2 operands")
            w1 = eval_child(node.args[0])
            w2 = eval_child(node.args[1]).to(dtype=w1.dtype, device=w1.device)
            if w1.ndim != 4 or w2.ndim != 4 or w1.shape[:2] != w2.shape[:2]:
                raise ValueError(f"w_conv_pad_sum incompatible shapes {tuple(w1.shape)} vs {tuple(w2.shape)}")
            kh1, kw1, kh2, kw2 = int(w1.shape[2]), int(w1.shape[3]), int(w2.shape[2]), int(w2.shape[3])
            if any(d <= 0 or d % 2 == 0 for d in (kh1, kw1, kh2, kw2)):
                raise ValueError(
                    f"w_conv_pad_sum requires positive odd kernel sizes, got {(kh1, kw1)} and {(kh2, kw2)}"
                )
            tkh = max(kh1, kh2)
            tkw = max(kw1, kw2)

            def _center_pad(t: torch.Tensor) -> torch.Tensor:
                kh, kw = int(t.shape[2]), int(t.shape[3])
                if kh == tkh and kw == tkw:
                    return t
                ph = (tkh - kh) // 2
                pw = (tkw - kw) // 2
                return torch.nn.functional.pad(t, (pw, tkw - kw - pw, ph, tkh - kh - ph))

            return (_center_pad(w1) + _center_pad(w2)).contiguous()

        if op == "w_conv_add_identity":
            if len(node.args) != 1:
                raise ValueError("w_conv_add_identity requires exactly 1 operand")
            groups = int(node.attrs[0]) if node.attrs else 1
            w = eval_child(node.args[0])
            if w.ndim != 4:
                raise ValueError(f"w_conv_add_identity expects 4D weight, got {w.ndim}D")
            out_c, in_c_per_g, kh, kw = (int(d) for d in w.shape)
            if groups < 1 or kh <= 0 or kw <= 0 or kh % 2 == 0 or kw % 2 == 0 or out_c != in_c_per_g * groups:
                raise ValueError(
                    f"w_conv_add_identity invalid kernel/groups for shape {tuple(w.shape)}, groups={groups}"
                )
            id_k = torch.zeros_like(w)
            cy, cx = kh // 2, kw // 2
            for ch in range(out_c):
                id_k[ch, ch % in_c_per_g, cy, cx] = 1.0
            return (w + id_k).contiguous()

        raise ValueError(f"Unsupported symbolic weight op: {op!r}")

    @staticmethod
    def _canonicalize_attr_value(val: Any) -> Any:
        if isinstance(val, (int, float, bool, str, bytes, type(None))):
            return (type(val).__qualname__, val)
        if isinstance(val, (tuple, list)):
            return (type(val).__qualname__, tuple(WeightRecipeEvaluator._canonicalize_attr_value(v) for v in val))
        if isinstance(val, dict):
            items = [
                (
                    WeightRecipeEvaluator._canonicalize_attr_value(k),
                    WeightRecipeEvaluator._canonicalize_attr_value(v),
                )
                for k, v in val.items()
            ]
            return ("dict", tuple(sorted(items, key=repr)))
        if isinstance(val, (set, frozenset)):
            items = [WeightRecipeEvaluator._canonicalize_attr_value(v) for v in val]
            return (type(val).__qualname__, tuple(sorted(items, key=repr)))
        try:
            hash(val)
            return (type(val).__qualname__, val)
        except TypeError:
            return (type(val).__qualname__, repr(val))

    def evaluate_egraph(
        self,
        egraph: Any,
        cid: int,
        selection: Mapping[int, ENode] | None = None,
        *,
        cache_token: Hashable | None = None,
    ) -> torch.Tensor:
        """Materialize an e-class ``cid`` from ``egraph`` on demand.

        When ``selection`` is provided, it maps canonical e-class IDs to the
        chosen :class:`ENode` (e.g. from DAG extraction); otherwise the first
        symbolic weight (or ``scalar``) node in each class is used. Results are
        cached across calls only when both ``selection`` and an explicit
        immutable ``cache_token`` are provided; otherwise memoization is
        strictly per-call.
        """
        root = egraph.find(cid)
        use_persistent_cache = selection is not None and cache_token is not None
        sel_key: tuple[Any, ...] | None = (
            tuple(
                sorted(
                    (
                        int(k),
                        v.op,
                        tuple(v.args),
                        WeightRecipeEvaluator._canonicalize_attr_value(v.attrs),
                    )
                    for k, v in selection.items()
                )
            )
            if use_persistent_cache and selection is not None
            else None
        )

        local_memo: dict[int, torch.Tensor] = {}
        tok_key: tuple[Any, ...] | None = (
            WeightRecipeEvaluator._canonicalize_attr_value(cache_token)
            if use_persistent_cache and cache_token is not None
            else None
        )
        cache_key = ("eg", tok_key, sel_key, root)
        if use_persistent_cache and cache_key in self._cache:
            return self._cache[cache_key]

        visiting: set[int] = set()

        def _eval(class_id: int) -> torch.Tensor:
            c_root = egraph.find(class_id)
            if c_root in local_memo:
                return local_memo[c_root]
            c_key = ("eg", tok_key, sel_key, c_root)
            if use_persistent_cache and c_key in self._cache:
                return self._cache[c_key]
            if c_root in visiting:
                raise ValueError(f"Cycle detected while evaluating weight class {c_root}")
            visiting.add(c_root)
            try:
                if selection is not None and c_root in selection:
                    chosen = selection[c_root]
                else:
                    cls = egraph.classes[c_root]
                    chosen = next(
                        (
                            n
                            for n in cls.nodes
                            if is_symbolic_weight_op(n.op) or n.op == "scalar"
                        ),
                        None,
                    )
                    if chosen is None:
                        raise ValueError(
                            f"E-class {c_root} contains no symbolic weight recipe node"
                        )
                tensor = self.evaluate_node(chosen, _eval)
                local_memo[c_root] = tensor
                if use_persistent_cache:
                    self._cache[c_key] = tensor
                return tensor
            finally:
                visiting.remove(c_root)

        return _eval(root)
